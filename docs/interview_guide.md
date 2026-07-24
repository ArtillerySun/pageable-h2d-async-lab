# 面试导读

这不是一份生产库使用手册，而是帮助作者在技术面试中准确讲清项目的导读。

## 1. 一句话定位

> 这是一个可执行的 CUDA 设计边界研究：我实现了 pageable H2D 的阻塞基线、
> fixed-lane host 异步原型和 admission 原型，然后用可恢复反例证明有限
> fixed-lane/FIFO 方案会给调用者依赖图加入新的环。

不要把项目描述成：

- “我实现了一个比 CUDA 更快的 memcpy”；
- “我证明了所有 pageable H2D 异步方案都不可能”；
- “这是可以直接用于生产的传输库”。

## 2. 30 秒版本

普通 pageable host memory 通常不能直接稳定供 GPU DMA 使用，需要先由 CPU
复制到 pinned staging buffer。阻塞实现简单可靠，但 host 必须等待。

我尝试在 API 返回前向内部 Lane stream 预提交完整
`wait-ready -> H2D -> consumed` 命令，使 CPU staging 和 H2D 在返回后继续，
同时保持 user stream 的前后序语义。

这个方案在普通 workload 中有效，但当有限 Lane 都被等待 upstream 的 Job 占用时，
后来的 ready Job 会被 FIFO 排到 blocker 后面。若 ready Job 的下游负责解除
blocker，就会形成确定的依赖环。

因此最终方向是显式 admission：资源充足返回 `Success`，否则不修改 user stream
并返回 `WouldBlock`，把背压交给上层处理。

## 3. 五分钟讲述顺序

### 第一步：定义真正研究的问题

不要从类名或 CUDA API 开始。先说明四个要求：

1. source 是普通 pageable 裸指针；
2. 成功路径不等待 CPU staging/H2D 完成；
3. 保持 user stream upstream/downstream 顺序；
4. 内部 pinned memory 和 Lane 数量有上限。

随后强调：项目研究的是“这些要求在返回前完整预提交、提前绑定有限 Lane、Lane
内 FIFO、每次都接纳的模型中是否安全”。

### 第二步：解释物理数据路径

```text
pageable source
    -> CPU memcpy
pinned staging slot
    -> GPU DMA
device destination
```

CPU staging 与 H2D 是两个阶段。增加线程和 stream 的目的，是持续供货和隔离等待，
不是突破 PCIe 带宽。

### 第三步：给出容易理解的基线

`BlockingBaseline::copyH2D`：

1. 在 user stream 上记录 upstream event；
2. host 等待该 event，确保 CPU 不会提前读取 `src`；
3. CPU worker 动态领取 chunk；
4. pageable -> pinned -> H2D；
5. 全部完成后返回。

它放弃 host 异步，换取简单的资源和进展关系。

### 第四步：说明最初的异步方案

```text
user stream: upstream -> record U ---------------------> wait C -> downstream
                             |                              ^
Lane stream:           wait U -> wait ready -> H2D -> record C
                                      ^
CPU staging:                    fill pinned slot
```

返回前预提交完整 CUDA 命令。返回后 CPU worker 只做普通 `memcpy` 和写 `ready`，
不再调用 CUDA，从而避免 completion 依赖未来的 CUDA submission。

### 第五步：画出反例

假设所有有限 Lane 已被 blocker 占用：

```text
Lane FIFO: B0 -> R
调用者依赖: R -> write gate -> B0
```

合并：

```text
B0 -> R -> write gate -> B0
```

增加 Lane 只能改变构造反例所需 blocker 的数量，不能消除该设计族的边界。

### 第六步：解释 admission

```cpp
const auto status =
    tryMemcpyAsync(context, dst, src, bytes, stream);
```

- `Success`：返回前预留完整 bundle 并安装全部命令；
- `WouldBlock`：不等待资源，也不向 user stream 加入任何工作；
- 上层决定 fallback、重试或改变 DAG 调度。

结论不是“异步做不到”，而是“有限资源的背压不能永远隐藏在一个必定成功的
`void` 接口里”。

## 4. 结论—代码—测试映射

| 结论 | 主要实现 | 可执行证据 | 类型 |
|---|---|---|---|
| baseline 不会在 upstream 前读取 `src` | `BlockingBaselineImpl::copyH2D` | `benchmarkBaseline` 的 upstream mutation path | 代码验证 |
| fixed-lane 返回前安装 completion | `TransferContextImpl::memcpyAsync` | stream-order、lazy-load paths | 代码验证 |
| API 返回后的 CPU staging worker 不调用 CUDA | `TransferContextImpl::startStaging` | lazy-load path | 代码验证 |
| Lane FIFO 能产生依赖环 | `acquireLane` 与 Lane stream 提交 | `testFixedLaneDependencyCycle` | 反例验证 |
| 1–4 Lane 都存在同类反例 | `TransferConfig::copy_lanes` | 1–4 Lane 循环测试 | 反例验证 |
| PTDS 裸句柄不能代表 stream 身份 | `cudaStreamGetId` binding | `testPerThreadDefaultStreamIdentity` | 代码验证 |
| 不同 PTDS 不应共享粘性 binding | stream ID map | `testPerThreadDefaultStreamsUseDistinctBindings` | 代码验证 |
| 饱和时可以无副作用拒绝 | `tryAcquireBundle` | `testAdmissionWithRealCudaFallback` | 代码验证 |
| Graph capture 被显式拒绝 | 两个接口的 capture preflight | 两个 capture rejection tests | 代码验证 |
| host 异步主要降低返回延迟 | 三条 benchmark 路径 | `docs/results.md` | 性能观察 |
| 更多 Lane 不等于更高带宽 | Lane sweep | `docs/results.md` | 性能观察 |
| 深度预提交可能遇到 driver backpressure | 大量 gated commands | `docs/results.md` 第 6 节 | 环境内观察 |

代码验证、工程推论和性能观察不要混在一起陈述。

## 5. Ready/Consumed 门铃协议

每个 pinned slot 有两个位于 mapped pinned memory 的 generation：

```text
ready[g]       CPU 已填好第 g 代数据
consumed[g]    GPU 已完成读取第 g 代数据
```

CPU：

```text
wait consumed[g - 1]
memcpy(pageable -> pinned slot)
release fence
write ready[g]
```

Lane stream：

```text
wait ready[g]
cudaMemcpyAsync(pinned slot -> device)
write consumed[g]
```

CPU 再次复用 slot 前：

```text
observe consumed[g]
acquire fence
```

需要准确说明：

- mapped pinned memory 让 CPU 与 GPU 都能访问控制字；
- `volatile` 只防止编译器把轮询优化掉，不单独提供完整同步语义；
- CPU fence 表达 host 侧读写顺序；
- CUDA Stream Memory Operations 与 Lane stream FIFO 表达 GPU 侧顺序；
- context 构造会真实 probe 一次 mapped wait/write；
- 当前代码和 A800 实测支持该协议，但这不是跨所有平台的形式化内存模型证明。

## 6. 常见面试追问

### 为什么不直接使用 pageable `cudaMemcpyAsync`？

可以使用，也是一个 fallback。但 CUDA 不保证 pageable copy 的 host 调用始终快速
返回；driver 可能同步或先做内部 staging。它不能满足“由库保证 host 返回延迟”的
目标。

### 为什么需要多个 Lane？

不是为了用更多 stream 突破 PCIe 上限，而是隔离不同 user stream 的 upstream
等待。一条 Lane 被 blocker 挡住时，其他 Lane 仍可能处理 ready Job。

### 为什么更多 Lane 仍不能解决死锁？

任何有限 `N` 都可以先用 `N` 个 blocker 占住，然后提交一个负责解除 blocker 的
ready Job。更多 Lane 改善常见概率，不改变反例结构。

### 动态 chunk 调度能解决吗？

不能解决这个反例。问题发生在 Job 取得 Lane/pinned 资源的边界；chunk 在取得
资源后如何均衡是另一个性能问题。

### 为什么不使用无限 Job 队列？

Job 描述符可以排队，但预提交所需的 pinned 资源、completion producer、source
生命周期和控制面资源仍然有界。无限队列只是隐藏背压。

### `WouldBlock` 后应该怎么办？

这取决于上层：

- 稍后重试；
- 使用 CUDA pageable fallback，并接受其 host latency 不确定；
- 使用调用者提供的 pinned source；
- 让 owning request/future 进入上层调度器。

仓库验证 admission 契约，不声称已经完成通用生产 fallback。

### source 生命周期由谁保证？

接口只接收裸指针，不持有 owner。`src`、`dst`、context 和非默认 user stream
必须存活到 stream 完成；`src` 在此之前不能被再次修改。

### 这个项目最重要的失败是什么？

最初认为“返回前预提交 + 多 Lane”可以同时获得 stream 语义和 host 异步。后来
发现预提交要求提前绑定有限资源，内部 FIFO 会向调用者 DAG 增加新边，并能形成环。

这个失败比单纯得到一个更快的 benchmark 更有价值，因为它改变了公开接口设计。

### 如果做成生产版本，还缺什么？

- 非 fail-fast 的错误传播与 failure-atomic rollback；
- OOM、取消、超时和长期公平性；
- 上层 admission/fallback 协议；
- 更多 GPU、CPU、OS 和 CUDA 版本验证；
- 对极深提交队列的独立 backpressure 控制；
- owning request 或 pinned allocator 的系统集成。

## 7. 如何现场演示

先运行正确性测试：

```bash
./scripts/run_research_validation.sh
```

分别查看三条路径：

```bash
./build/transfer_bench --backend baseline
./build/transfer_bench --backend fixed-lane
./build/transfer_bench --backend admission
```

面试现场不应制造永久死锁。仓库的依赖环测试会先确认目标 event 没有完成，再由
host 主动释放 gate，使进程恢复。

如果时间有限，只展示：

1. README 的模型边界；
2. `testFixedLaneDependencyCycle`；
3. `tryMemcpyAsync` 的 `WouldBlock` 分支；
4. `results.md` 的资源匹配表。

## 8. 简历描述

中文版本：

> 独立研究 CUDA pageable H2D 的 host 异步语义，实现阻塞 staging、
> fixed-lane 预提交与 admission 三条路径；构造并自动化复现有限 Lane/FIFO
> 引入的跨 stream 依赖环，推动接口从透明 always-admit 转向显式
> `Success/WouldBlock` 背压。

> 设计 CUDA/CPU 跨域 ready-consumed 门铃协议、PTDS stream-ID 隔离和可恢复
> 并发测试；在资源匹配、NUMA 受控条件下记录 API latency、completion latency、
> H2D 带宽与 1–4 Lane 扫描，并识别深度预提交的 driver backpressure 边界。

英文短版：

> Built an executable CUDA research case study for pageable H2D transfers,
> comparing blocking staging, pre-submitted fixed lanes, and explicit
> admission. Reproduced a cross-stream dependency cycle caused by finite FIFO
> lanes and redesigned the API around `Success/WouldBlock` backpressure.

## 9. 最后应主动承认什么

面试中主动说明以下边界会增加可信度：

- fixed-lane 是被反例推翻一般安全性的研究原型；
- admission 是接口方向，不是完整生产方案；
- CUDA 错误仍采用 fail-fast，中途提交失败不保证回滚；
- pageable fallback 只在记录环境和构造依赖图中验证；
- 性能只代表记录的 A800/EPYC/NUMA 配置；
- 项目没有证明所有 pageable H2D host 异步架构都不可能。

最合适的项目名称是：

> 可执行的 CUDA 设计边界研究
