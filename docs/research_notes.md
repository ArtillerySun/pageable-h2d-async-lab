# Pageable H2D Host 异步传输研究笔记

## 1. 问题

目标是为普通 pageable host memory 提供下面这样的 H2D 接口：

```cpp
memcpyAsync(context, dst, src, bytes, userStream);
```

期望它同时做到：

1. 调用线程在 H2D 完成前返回；
2. `userStream` 中已有工作完成后才读取 `src`；
3. 同一 `userStream` 的下游工作等待 H2D；
4. 内部 pinned memory 有固定上限；
5. 调用者不需要了解内部 CPU worker、copy stream 或 slot；
6. 对任意合法的多 stream 依赖都不会因内部调度而死锁。

研究的核心不是 CUDA API 名字，而是这些约束在明确的资源和提交模型中能否同时
成立。

### 1.1 研究模型与结论边界

仓库直接实现并验证的是：

```text
返回前完整预提交
+ Job 提前绑定有限 fixed Lane/pinned slots
+ Lane 内 CUDA stream FIFO
+ opaque always-admit 接口
```

第 7 节的反例证明这个设计族不具备一般性的无死锁保证。它没有构成对所有
pageable H2D 异步实现的形式化不可能性证明。以下路线并未被穷尽：

- upstream ready 后再由 progress engine 分配资源；
- 使用不同的 completion token/control plane；
- 允许其他内部控制资源模型；
- 与调用者的 DAG 调度器共同管理 admission。

这些路线仍需解释 late CUDA submission、控制资源上限和 source 生命周期，但
“实现困难”不能替代“不可能”的证明。因此本文始终区分：

- **代码验证**：测试能够直接复现；
- **工程推论**：由依赖关系和 API 契约推导，但未穷尽所有架构；
- **性能观察**：只描述记录环境。

## 2. 术语

| 术语 | 含义 |
|---|---|
| pageable source | 普通 `new`、`malloc` 或容器管理的 host memory |
| pinned memory | 页锁定 host memory，可稳定作为 DMA source |
| CPU staging | CPU 用 `memcpy` 把 pageable source 搬入 pinned slot |
| user stream | 调用者传入、表达上游与下游顺序的 CUDA stream |
| worker/Lane stream | 库内部提交 H2D 的 non-blocking stream |
| Lane | 一条内部 stream 及其私有 pinned slots |
| ready | 某个 pinned slot 已由 CPU 填好 |
| consumed | GPU 已不再读取该 slot，可以复用 |
| completion | 整个 H2D 已完成 |
| Job | 一次完整的 H2D 调用 |
| admission | 返回前决定是否有足够资源接纳整个 Job |

“CPU staging 完成”和“H2D 完成”是两个不同事件。

## 3. 实际数据路径

普通离散 GPU 系统上的 pageable H2D 可以按以下模型理解：

```text
CPU reads pageable source
          |
          | memcpy
          v
temporary pinned slot
          |
          | PCIe/NVLink DMA
          v
GPU device memory
```

因此端到端吞吐同时受以下因素影响：

- CPU 内存带宽；
- NUMA 位置；
- pinned slot 数量和大小；
- H2D copy engine；
- PCIe/NVLink 带宽；
- chunk 调度与 CUDA 提交开销。

增加 CPU 线程或 CUDA stream 不是目标本身。线程和 stream 只需要足够多，
使 staging 能持续供货并让 DMA 链路保持忙碌。

## 4. 本文如何使用“host 异步”

这里只把下面的行为称为成功路径的 host 异步：

```text
调用开始
  -> 安装传输所需的顺序关系
  -> API 返回
  -> CPU staging 和 H2D 在后台继续
  -> user stream completion
```

如果 API 在内部等待：

- 上一个 Job 完成；
- pinned slot 释放；
- 一个 CPU 资源控制队列；
- 整个传输完成；

那么它可能仍使用 `cudaMemcpyAsync`，但不满足这里讨论的 host async。

“不等待 staging/H2D 完成”不等于“调用时间为常数”或“任何 CUDA API 都绝不
阻塞”。当前原型为每个 chunk 预提交多条命令，提交成本随传输大小增长。

## 5. 为什么要预提交

一个直观方案是：

1. API 只把 Job 放进 CPU 队列；
2. worker 以后等待 upstream；
3. worker 做 CPU staging；
4. worker 再调用 CUDA 提交 H2D；
5. worker 最后产生 completion。

问题是 user stream 若想在 API 返回时就等待 completion，completion 必须已经有
一个可靠的生产者。不能简单让 stream 等待“将来才会 record 的 event”：
`cudaStreamWaitEvent` 捕获的是调用当时 event 最近一次 record 的状态，之后的
record 不会追溯改变已经提交的 wait。

更一般地，正确性若依赖“某个后台线程将来一定能成功调用 CUDA”，就把进展押在了
late submission 上。CUDA 调用可能触发 lazy initialization、module loading 或
内部同步，库很难把“后台调用永远不会阻塞”作为一般性保证。这是选择预提交模型的
工程理由，不是对所有 progress-engine 架构的不可能性证明。

于是产生预提交方案：API 返回前就向 Lane stream 安装完整命令骨架。

```text
user stream: upstream -> record U ---------------------> wait C -> downstream
                             |                              ^
Lane stream:           wait U -> wait ready -> H2D -> record C
                                      ^
CPU staging:                    fill pinned slot
```

CPU worker 在 API 返回后只做普通内存复制和写 ready，不再调用 CUDA API。

## 6. fixed-lane 原型

每条 Lane 拥有：

- 一条 non-blocking CUDA stream；
- 固定数量的 pinned slots；
- 每个 slot 的 `ready/consumed` generation；
- 已排队字节数和 user-stream 粘性绑定信息。

每个 chunk 的 Lane 命令近似为：

```text
wait ready[g]
cudaMemcpyAsync(pinned_slot -> device_chunk)
write consumed[g]
```

CPU staging 任务近似为：

```text
wait consumed[g - 1]
memcpy(pageable_chunk -> pinned_slot)
write ready[g]
```

`consumed` 防止 CPU 覆盖 GPU 仍在读取的 slot，`ready` 防止 GPU 读取尚未填好的
slot。

多 Lane 的主要作用是隔离不同 user stream 的 upstream 等待，不是突破物理链路
带宽。一条 Lane 停在未满足的 upstream 时，其他 Lane 仍可能前进。

## 7. 为什么这个 fixed-lane 模型仍可能死锁

### 7.1 初始依赖图

假设有 `N` 条 Lane。先提交 `N` 个 blocker：

```text
B0, B1, ..., B(N-1)
```

每个 blocker 都等待一个尚未满足的 user-stream upstream，同时已经提前占有一条
Lane。此时所有 Lane 都被占用。

之后出现 ready Job `R`。`R` 的 H2D 完成后会执行一段下游工作，这段工作恰好写入
blocker 所需的 gate：

```text
R H2D -> write gates -> blockers become ready
```

调用者原始依赖图没有环。只要 `R` 能执行，它就会推动所有 blocker。

### 7.2 在 API 中等待 Lane

如果 `memcpyAsync(R)` 等待空闲 Lane：

```text
R call waits for a blocker to release a Lane
blocker waits for a gate
gate can only be submitted after R call returns
```

调用线程无法返回，因此不能提交写 gate 的下游工作。这是确定的停滞。

### 7.3 把 R 排到某条 Lane 后面

如果不阻塞调用线程，而是把 `R` 追加到 `B0` 所在 Lane：

```text
Lane FIFO: B0 -> R
R -> write gate -> B0
```

合并得到：

```text
B0 -> R -> write gate -> B0
```

内部 FIFO 添加了一条调用者原本没有的 `B0 -> R` 顺序边，最终形成环。

这不是普通的性能下降，也不只是队头阻塞；在这个依赖图中没有任何节点能够继续。

### 7.4 为什么增加 Lane 没有从原理上解决

把 2 条 Lane 改成 3、4 或更多，可以降低常见 workload 同时堵满所有 Lane 的概率，
但对任意有限的 `N`，都能构造 `N` 个 blocker 后再提交 ready Job。因此它改善概率，
不改变正确性边界。

动态 chunk 分配也不能消除问题。死锁发生在“Job 何时取得有限 pinned/Lane 资源”的
边界，而不是 chunk 在已经取得资源后如何均衡。

## 8. 常见修补为什么不够

### 单一 FIFO Job 队列

队首 Job 等待 upstream 时，后面的 ready Job 无法越过。若 ready Job恰好负责推动
队首 upstream，就形成环。

### 每个 user stream 一个池

user stream 数量由调用者决定，可能持续增长。每个 stream 私有 pinned pool 会使内存
和 CUDA stream 数量无上限；若再设置总上限，问题又回到 admission。

### 更多 CPU worker

当阻塞点在 CUDA upstream 或有限 Lane 归属时，增加 CPU worker 不会创造新的可用 Lane。

### 让调用线程等待资源

这可以保证资源有界，却直接放弃严格 host async；在“后续 host 提交负责释放前序资源”
的依赖中还可能阻断进展。

### 无限内部排队

Job 描述可以排队，但 pageable source 的生命周期、预提交所需的 pinned source 归属，
以及有界资源仍未解决。无限队列只是把背压隐藏起来。

## 9. admission 改变了什么

`tryMemcpyAsync` 不承诺每次调用都成功：

```cpp
if (tryMemcpyAsync(context, dst, src, bytes, stream) ==
    TransferStatus::WouldBlock) {
  // 调用者决定 fallback、重试或改变调度。
}
```

它遵守两条关键规则：

1. 只有能够预留完整 bundle 时才接纳；
2. 返回 `WouldBlock` 时不向 user stream 添加 wait 或其他工作。

因此资源不足不会在库内部新增隐藏的等待边。代价是背压成为公开接口的一部分，
调用者必须拥有安全的 fallback。

这不是“永远异步成功”的最终答案，而是把无法同时满足的约束显式化。

测试中的直接 CUDA pageable fallback 在记录环境和构造的依赖图中能够推动
blocker，但 CUDA 官方不保证 pageable `cudaMemcpyAsync` 的 host 返回行为始终
异步。因此该测试是环境内证据，不是任意依赖图的一般进展保证。

## 10. 可选工程方向

| 方向 | 保留 | 放弃或要求 |
|---|---|---|
| 阻塞 staged baseline | 任意 pageable source、资源有界、简单进展 | host 立即返回 |
| 直接 CUDA pageable copy | CUDA 自身语义 | host 返回延迟不保证 |
| 调用者提供 pinned source | 真正 DMA async、生命周期清晰 | 透明接受任意 pageable source |
| admission + fallback | 有界资源、成功路径严格 async | 每次调用必定成功 |
| 上层 owning request | 可管理生命周期和背压 | 裸指针式极简接口 |
| 特定统一内存/HMM 平台 | 可能绕过显式 staging | 平台通用性 |

成熟系统通常通过 pinned allocator、数据加载 pipeline、显式 future/request、
资源 admission 或上层调度来改变问题，而不是在一个接受任意裸指针的 `void`
函数内部同时隐藏所有约束。

## 11. 源地址生命周期

异步 API 无法通过裸指针持有源对象。调用者必须保证：

```text
src 有效且内容不变
    until
user stream 完成此次传输
```

目标地址、context 和非默认 user stream 也必须存活到完成。这个契约与普通 CUDA
异步资源生命周期一致，不应由传输池猜测。

## 12. 性能如何看

应分别记录：

- API return latency；
- H2D completion latency；
- 端到端有效带宽；
- CPU staging 时间；
- pinned memory 总量；
- Lane、slot、chunk 和 CPU worker 数量；
- natural scheduling 与 GPU-local NUMA 两种条件。

不能只比较“用了几条 stream”。当两个方案的 pinned memory、chunk、CPU affinity
或并发 Job 数不同，带宽差异不能归因于 stream 数量。

代表性数字、完整命令和环境见 [实验结果](results.md)。当前观察是：

- 资源匹配后，blocking staging 与异步原型的完成带宽通常接近；
- 异步原型的主要收益是 host 可以更早返回并与其他工作重叠；
- staging worker 达到持续供货后，继续加线程收益很小；
- 增加 Lane 对上游隔离和突发提交延迟有帮助，但不提供一般性正确性保证；
- NUMA 对 pageable staging 的影响必须单独控制和报告。

这些是实验观察方法，不应外推成所有 GPU 的固定数字。

## 13. 自动化验证

`transfer_research_tests` 包含：

- 普通数据正确性；
- user stream 顺序；
- baseline upstream source mutation；
- PTDS raw handle 碰撞以及 stream ID binding 隔离；
- 并发 host caller；
- generation 边界；
- CUDA Graph capture 拒绝；
- context 析构；
- fixed-lane 饱和依赖环；
- admission 饱和与释放；
- `WouldBlock` 后的 pageable CUDA fallback；
- 多设备 capability smoke test。

依赖环测试使用 host 可控 gate。在确认 blocker 未完成后，测试由 host 主动释放
gate，使进程能够恢复，不制造永久挂死。

## 14. 最终认识

1. `cudaMemcpyAsync` 出现在内部，不等于公开 API 具有 host 异步语义。
2. 预提交可以消除 late CUDA submission 依赖，但会要求提前确定资源归属。
3. 有限资源归属会向调用者依赖图加入内部顺序边。
4. 多 Lane 能隔离常见阻塞，但本文的有限 fixed-lane/FIFO 模型存在确定反例。
5. 在本文研究的 opaque always-admit、有界预提交模型中，可靠设计必须公开某种
   取舍：阻塞、拒绝、pinned 输入、owning request，或与上层调度器共同管理背压。
6. 发现反例不是实现失败，而是确定了接口契约的边界。
7. 本文没有证明所有 pageable H2D 异步架构都不可能。

## 15. 公开参考资料

- [CUDA Runtime API synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)
- [CUDA Driver API: Event Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html)
- [CUDA Driver API: Stream Memory Operations](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html)
- [CUDA Programming Guide: Unified and System Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html)
- [PyTorch tutorial: pinned memory and non-blocking transfers](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)
- [NVIDIA DALI performance tuning](https://docs.nvidia.com/deeplearning/dali/main-user-guide/docs/advanced_topics_performance_tuning.html)
