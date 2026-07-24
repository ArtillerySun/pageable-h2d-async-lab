# pageable-h2d-async-lab

一个独立的 CUDA/C++ 研究项目，用来理解：

> 普通 pageable host memory 到 GPU 的传输，在“返回前完整预提交、有限
> fixed-lane staging 资源”的模型中，能否同时具备 host 异步返回、CUDA stream
> 顺序和一般性的进展保证？

项目不依赖任何业务框架，只依赖 CUDA Runtime、CUDA Driver API、CMake 和
C++17。代码用于验证设计边界，不是生产传输库。

## English summary

This executable CUDA/C++ case study compares three pageable H2D designs:
blocking staging, pre-submitted fixed lanes, and explicit admission control.
It demonstrates how finite FIFO lanes can add a dependency edge that turns an
otherwise acyclic multi-stream workload into a cycle. The fixed-lane prototype
reduces successful-call latency on the recorded workload, but it cannot provide
a general deadlock-freedom guarantee. The admission prototype instead returns
`WouldBlock` without modifying the user stream when bounded resources are
unavailable. The repository documents the claim boundary, reproducible tests,
hardware-specific measurements, and production limitations.

## 先看结论

pageable H2D 通常包含两段：

```text
pageable source
    |
    | CPU memcpy
    v
pinned staging buffer
    |
    | GPU DMA
    v
device destination
```

本仓库直接验证的是一种具体设计族：

1. API 返回前预提交完整 CUDA 命令骨架，不依赖后台线程稍后调用 CUDA；
2. Job 在返回前绑定有限的 Lane 和 pinned slots；
3. 每条 Lane 使用 CUDA stream FIFO；
4. API 不等待 staging/H2D 完成，并且每次调用都必须接纳。

在这个模型中，可以构造原本无环、加入内部 Lane FIFO 后成环的依赖图。因此
fixed-lane 原型不能提供一般性的无死锁保证。最清晰的两个工程选择是：

- 使用阻塞 staged copy，放弃 host 侧立即返回；
- 使用显式 admission：有资源时异步接纳，没有资源时返回 `WouldBlock`，
  且不修改 user stream。

fixed-lane 异步池在普通 workload 中可以工作，也可以降低 host API 返回延迟；
但有限 Lane 被未就绪任务占满后，内部 FIFO 顺序可能把调用者原本无环的依赖图
变成环。因此它只作为研究对象和反例平台保留。

```mermaid
flowchart LR
    B["blocker B0<br/>等待 gate"] -->|"内部 Lane FIFO 新增的顺序"| R["ready Job R"]
    R -->|"H2D 完成后的下游工作"| G["写入 gate"]
    G -->|"解除 blocker"| B
```

调用者原始依赖只有 `R -> gate -> B0`，没有环。fixed-lane 把 `R` 排在 `B0`
之后，新增 `B0 -> R`，才形成上图的闭环。

仓库没有证明“所有 pageable H2D 异步设计都不可能”。late submission progress
engine、与上层 DAG 调度器协作等模型没有被形式化排除，只在研究笔记中讨论其额外
正确性前提。完整推导见 [研究笔记](docs/research_notes.md)，实测快照见
[实验结果](docs/results.md)。

面向技术面试的 30 秒摘要、五分钟讲述、结论—测试映射和常见追问见
[面试导读](docs/interview_guide.md)。

证据分为三类：

- **代码验证**：fixed-lane 依赖环、stream 顺序、PTDS 身份、admission 饱和行为；
- **工程推论**：隐藏的有限资源必须通过阻塞、拒绝或上层调度暴露某种取舍；
- **性能观察**：只对记录的硬件、NUMA、参数和 CUDA 版本有效。

## 三条实验路径

### 1. 通用阻塞 baseline

```cpp
BlockingBaseline baseline(config);
baseline.copyH2D(dst, src, bytes, userStream);
```

`copyH2D`：

- 等待 `userStream` 中调用前已经提交的工作；
- 多个 CPU worker 动态领取 chunk；
- 将 pageable source 复制到可复用的 pinned slots；
- 从内部 non-blocking streams 提交 H2D；
- 全部传输完成后返回。

这是容易理解、容易验证的吞吐基线。它不伪装成异步 API。

### 2. fixed-lane 异步实验

```cpp
TransferContext context(config);
memcpyAsync(context, dst, src, bytes, userStream);
```

正常成功路径不等待 CPU staging 或 H2D 完成。返回前已经：

- 捕获 user stream 的 upstream；
- 在内部 Lane stream 上预提交完整命令骨架；
- 让 user stream 等待整个 H2D 的 completion。

调用者随后可以向同一 user stream 提交下游工作。函数仍需按 chunk 提交 CUDA
命令，因此不承诺常数时间或绝对不阻塞的 host latency。

这条路径不具有一般性的无死锁保证，不能直接作为生产接口。

### 3. admission 实验

```cpp
const TransferStatus status =
    tryMemcpyAsync(context, dst, src, bytes, userStream);
```

- `Success`：独占预留一个完整 bundle，安装全部 CUDA 工作后返回；
- `WouldBlock`：当前没有空闲 bundle，不修改 `userStream`；
- 调用者决定稍后重试、改走 CUDA fallback，或者采用其他策略。

这条路径通过显式背压避免在库内部等待有限资源。

## 生命周期

异步接口使用 non-owning 裸指针语义：

```text
src 和 dst 必须保持有效且不能被修改，直到 user stream 完成。
context 必须活到所有通过它提交的传输完成。
非默认 user stream 也必须存活到对应传输完成。
```

阻塞 baseline 返回时本次传输已经完成。

## 目录

```text
include/
  blocking_baseline.hpp   通用阻塞 staged-copy baseline
  transfer_context.hpp    fixed-lane 实验接口
  admission_context.hpp   Success/WouldBlock 实验接口

src/
  blocking_baseline.cpp   独立 baseline 实现
  transfer_context.cpp    fixed-lane 异步原型
  admission_context.cpp   显式 admission 原型
  main.cpp                benchmark、stream 顺序和数据校验
  research_tests.cpp      依赖环、饱和、fallback 和边界测试

docs/
  research_notes.md       研究过程、死锁推导和设计取舍
  results.md              脱敏硬件配置、命令和代表性结果
  interview_guide.md      面试讲述、证据映射和常见追问

scripts/
  run_repro.sh                 NUMA/自然调度可复现实验
  sweep_lanes.sh               1–4 Lane 扫描
  run_research_validation.sh   重复正确性测试
```

## 构建

要求：

- CMake 3.24+
- C++17 host compiler
- CUDA Toolkit 12.0+
- 支持 Stream Memory Operations 的 NVIDIA GPU/driver

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

这里只调用 CUDA host API，不需要 nvcc。context 构造时会在 mapped host word 上
实际执行一次已满足的 wait/write，探测 32-bit Stream Memory Operations；不依赖
已经 deprecated 的旧 capability attribute。

## 运行

```bash
./build/transfer_bench
```

选择单条路径：

```bash
./build/transfer_bench --backend baseline
./build/transfer_bench --backend fixed-lane
./build/transfer_bench --backend admission
```

常用参数：

```text
--device N
--bytes-mib N
--baseline-workers N
--baseline-slots N
--baseline-chunk-mib N
--fixed-staging-threads N
--fixed-lanes N
--fixed-slots-per-lane N
--fixed-chunk-mib N
--admission-staging-threads N
--admission-bundles N
--admission-slots-per-bundle N
--admission-chunk-mib N
--batch-jobs N
--warmup N
--iterations N
--backend all|baseline|fixed-lane|admission
--skip-self-tests
```

完整验证：

```bash
./scripts/run_research_validation.sh
```

默认只运行自然调度：

```bash
./scripts/run_repro.sh
```

同时运行自然调度与 GPU 本地 NUMA 对照：

```bash
MODE=both ./scripts/run_repro.sh
```

固定 workload 扫描 Lane 数：

```bash
./scripts/sweep_lanes.sh
```

NUMA 绑核只是一种受控实验条件。真实部署未必绑定 CPU 和内存；消费级 GPU
还可能报告 NUMA node `-1`，此时应使用默认的 `MODE=natural`。不能用受控结果
代替实际负载。

默认 baseline、fixed-lane 和 admission 都使用 2 个 CPU staging worker、2 个
copy 资源、每个资源 4 个 2 MiB slot，总 pinned memory 均为 16 MiB。
fixed-lane 的 copy 资源是 Lane，admission 的 copy 资源是 bundle。修改参数后，
应同时报告三条路径的线程、stream 和 pinned memory；资源不匹配的结果只能作行为
对照。

## 测试在证明什么

测试覆盖：

- H2D 数据正确性；
- baseline 在 upstream callback 修改 source 时不会读取旧值；
- user stream 的 upstream/downstream 顺序；
- 成功路径是否在传输完成前返回；
- 不同 user stream 的 Lane 隔离；
- 不同 host thread 的 PTDS 使用不同 stream ID 和 Lane binding；
- 多 host caller 并发；
- 首次 module load 出现在 API 返回之后的路径；
- 1–4 条有限 Lane 的可恢复依赖环；
- 饱和时 admission 返回 `WouldBlock`；
- 被拒绝后的 CUDA pageable fallback；
- bundle 释放与重试；
- fixed-lane/admission 对 CUDA Graph capture 的显式拒绝；
- context 析构等待 in-flight work；
- 多 GPU capability smoke test。

这些测试证明局部行为和已构造反例，不证明 fixed-lane 原型在任意依赖图中安全。

## 推荐阅读顺序

1. 本 README 的“先看结论”；
2. `docs/interview_guide.md`，用五分钟形成完整叙事；
3. `blocking_baseline.cpp`，理解 pageable staging；
4. 研究笔记第 4–7 节，理解预提交和资源依赖环；
5. `transfer_context.cpp`，把术语对应到代码；
6. `research_tests.cpp`，观察如何把死锁反例做成可恢复测试；
7. `admission_context.cpp`，理解显式背压如何改变接口契约。

## 项目状态

这是研究档案：

- baseline 可用于理解和性能参照；
- fixed-lane 实现用于实验和反例复现；
- admission 实现验证接口方向；
- CUDA 错误仍采用 fail-fast，提交中途失败不保证生产级回滚；
- 没有 OOM 注入、长期公平性保证或完整平台兼容性；
- context 析构会等待 in-flight work，若调用者永远不满足 upstream gate，析构
  也会一直等待；
- 测试中的 CUDA pageable fallback 只证明记录环境与构造依赖图上的进展，不是
  任意平台和依赖图的一般保证。

性能数字只对具体硬件、NUMA 和 workload 有效。判断设计时应优先看语义和
依赖关系，再看带宽。
