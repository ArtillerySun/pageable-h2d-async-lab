# 脱敏实验结果

本文只保存理解设计所需的硬件类别、软件版本、命令和摘要，不包含主机名、账号、
内部路径或业务数据。

## 1. 环境

记录日期：2026-07-24

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA A800 80GB PCIe |
| Driver | 610.43.02 |
| CUDA Toolkit | 12.9 |
| CPU | AMD EPYC 7513，2 sockets，128 logical CPUs |
| NUMA | 2 nodes |
| Compiler | GCC 14.3 |
| Build | CMake Release，C++17 |

设备能力测试报告：

```text
pageableAccess=0
hostPageTables=0
concurrentManaged=1
hostRegister=1
canMapHost=1
streamMemOpsProbe=pass
```

`streamMemOpsProbe` 是在 mapped host word 上真实执行一次已满足的
`cuStreamWaitValue32` 和一次 `cuStreamWriteValue32`，不是读取已经 deprecated
的旧 capability attribute。

## 2. 正确性回归

命令：

```bash
ctest --test-dir build --output-on-failure
```

结果：

```text
transfer_research_device0  Passed
transfer_bench_smoke       Passed
100% tests passed, 0 tests failed
```

研究测试额外在所有 4 张可见 GPU 上执行 admission H2D smoke test。fixed-lane
依赖环在 1–4 Lane 下均被复现，然后由 host gate 恢复。

## 3. 资源匹配的单 Job 对照

共同参数：

```text
transfer                    256 MiB
CPU staging workers         2
internal copy streams       2
slots per stream/Lane       4
chunk                       2 MiB
total pinned memory         16 MiB
warmup                      2
measured iterations         5
independent processes       3
```

受控条件：

```text
GPU-local NUMA node 0
memory bound to node 0
one logical CPU from each of physical cores 0–7
```

命令：

```bash
MODE=local RUNS=3 ./scripts/run_repro.sh \
  --device 0 \
  --bytes-mib 256 \
  --baseline-workers 2 \
  --baseline-slots 4 \
  --baseline-chunk-mib 2 \
  --fixed-staging-threads 2 \
  --fixed-lanes 2 \
  --fixed-slots-per-lane 4 \
  --fixed-chunk-mib 2 \
  --admission-staging-threads 2 \
  --admission-bundles 2 \
  --admission-slots-per-bundle 4 \
  --admission-chunk-mib 2 \
  --warmup 2 \
  --iterations 5 \
  --backend all
```

每个单元格是三个独立进程各自统计值：

| 路径 | successful-call API avg. (ms) | completion median (ms) | bandwidth median (GB/s) |
|---|---|---|---|
| blocking baseline | 11.219 / 11.379 / 11.280 | 11.260 / 11.303 / 11.242 | 23.840 / 23.749 / 23.877 |
| fixed-lane | 0.582 / 0.610 / 0.594 | 11.649 / 11.710 / 11.834 | 23.043 / 22.924 / 22.684 |
| admission | 0.638 / 0.696 / 0.670 | 12.417 / 12.365 / 12.361 | 21.619 / 21.710 / 21.717 |

跨进程中位摘要：

| 路径 | successful-call API (ms) | completion (ms) | bandwidth (GB/s) |
|---|---:|---:|---:|
| blocking baseline | 11.280 | 11.260 | 23.840 |
| fixed-lane | 0.594 | 11.710 | 22.924 |
| admission | 0.670 | 12.365 | 21.710 |

admission 的 API 数字只统计最终返回 `Success` 的那次调用，不包含此前可能发生的
`WouldBlock` 与调用者重试等待；饱和行为由独立正确性测试验证。

解释：

- fixed-lane 和 admission 的成功路径没有等待 staging/H2D 完成，因此 host
  返回显著提前；
- fixed-lane 完成带宽与 blocking baseline 接近，但没有更高；
- admission 的主要价值是饱和时可以无副作用地返回 `WouldBlock`，不是在该参数下
  追求最高带宽；
- 这些数值不能外推到其他 GPU、CPU、NUMA 或 workload。

## 4. 自然调度波动

相同参数、不设置 CPU 或内存 affinity 时，三个进程的跨进程中位摘要为：

| 路径 | successful-call API (ms) | completion (ms) | bandwidth (GB/s) |
|---|---:|---:|---:|
| blocking baseline | 21.305 | 18.624 | 14.414 |
| fixed-lane | 0.692 | 16.901 | 15.883 |
| admission | 0.709 | 30.481 | 8.807 |

单进程 bandwidth median 的跨度：

```text
blocking baseline  6.284 – 22.474 GB/s
fixed-lane          9.657 – 22.855 GB/s
admission           8.391 – 14.648 GB/s
```

这组结果用于说明 NUMA 与调度噪声，不用于给实现排名。只报告最好值会严重误导。

## 5. 1–4 Lane 扫描

workload：

```text
64 MiB × 4 user streams
2 CPU staging threads
4 slots per Lane
2 MiB chunk
GPU-local NUMA
3 independent processes
```

命令：

```bash
MODE=local RUNS=3 BUILD=0 \
BYTES_MIB=64 BATCH_JOBS=4 WARMUP=2 ITERATIONS=5 \
./scripts/sweep_lanes.sh
```

表中为三个进程结果的中位数：

| Lanes | pinned memory | batch API return | completion median | aggregate bandwidth |
|---:|---:|---:|---:|---:|
| 1 | 8 MiB | 0.624 ms | 12.275 ms | 21.869 GB/s |
| 2 | 16 MiB | 0.713 ms | 12.488 ms | 21.495 GB/s |
| 3 | 24 MiB | 0.682 ms | 16.782 ms | 15.996 GB/s |
| 4 | 32 MiB | 0.717 ms | 16.821 ms | 15.959 GB/s |

这组 workload 中，增加 Lane 没有提高 aggregate bandwidth，3–4 Lane 反而更慢。
Lane 的主要设计价值仍是隔离未满足的 upstream，而不是突破 H2D 链路上限。

该扫描同时改变了 pinned memory 总量，因此也不能解释为“纯 stream 数量实验”。

## 6. 一次额外发现：深度预提交也会遇到 driver backpressure

最初让 queued-submit self-check 直接使用 256 MiB benchmark size，并在 upstream
gate 关闭时连续预提交三个 Job。每个 Job 产生大量 wait/copy/write 命令，driver
的有限命令队列最终使 host 提交超过 45 秒仍未返回。

这不是 fixed-lane 依赖环，而是另一种有限资源：

```text
user stream 被测试 gate 挡住
+ 大量预提交命令无法退休
+ driver command queue/backpressure
-> host CUDA submission 可能阻塞
```

因此仓库不再使用“绝对立即返回”的措辞，也不声称成功路径具有有界 host latency。
正确性 self-check 固定使用最多 8 MiB；benchmark size 只用于计时。需要研究深队列
提交时，应单独设计带超时的 backpressure 实验。

## 7. 如何解读

这些结果支持：

1. blocking、fixed-lane 和 admission 在资源匹配时可以达到相近量级的 H2D 带宽；
2. host 异步路径的主要收益是更早返回，而不是更高的物理链路带宽；
3. Lane 数不是越多越好；
4. NUMA 和调度条件必须随性能数字一起报告；
5. 性能结果不改变第 7 节依赖环反例的正确性结论。

这些结果不支持：

- 所有 pageable H2D 异步架构都不可能；
- 当前 fixed-lane 或 admission 原型已经达到生产质量；
- CUDA pageable fallback 在任意依赖图中都不会阻塞；
- 某个 Lane 数是跨硬件的固定最优值。
