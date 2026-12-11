# MFlashKV 中文学习路线

这个仓库面向有开发经验、第一次接触推理基础设施的读者。目标是从 KV Cache 和存储 I/O 的基础概念出发，沿源码追踪一个 4 KiB 请求，最终能解释 MFlashKV 的设计取舍、定位常见性能问题，并回答 CUDA 和 Infra 方向的面试题。

当前源码提供加速器访问 NVMe SSD 的块 I/O 能力。课程从本地 CUDA 读路径切入，再扩展到 RoCE 和 Ascend。论文中的稀疏注意力、前瞻选择和 HBM 缓存规划会结合论文讲解，代码走读以当前仓库提供的 I/O 实现为准。

## 博客目录

系列共 **22 篇独立的中文 Markdown 博客**，正文都在学习仓库根目录下的 `docs/`。每篇围绕一个可验证的问题，配一段时序、手算例子或源码走读，最后留一道自测题。前 10 篇可以只读源码和示例，无需搭建实验环境。

### 第一部分 · 从零建立系统模型（5 篇）

| 序号与文章 | 主题 | 读完能解释什么 |
| --- | --- | --- |
| 01 · [01-kv-cache.md](docs/01-kv-cache.md) | 从一次 Token 生成理解 KV Cache | KV Cache 保存了什么，为什么逐 Token 解码需要旧 KV，怎样用层数、KV 头数、头维度和数据类型估算缓存大小。 |
| 02 · [02-sparse-attention.md](docs/02-sparse-attention.md) | 稀疏注意力为什么仍然需要存储旧 KV | 一步解码只访问部分历史时，访问集合如何随步变化，为什么读取量和保留量可以相差很大。 |
| 03 · [03-memory-and-storage.md](docs/03-memory-and-storage.md) | HBM、DRAM、SSD、PCIe 和 DMA | 画出缓冲区所在的位置，指出数据由谁搬运，分清容量、带宽和时延。 |
| 04 · [04-nvme-queues.md](docs/04-nvme-queues.md) | NVMe 入门，手算一个 4 KiB 请求 | 从 namespace 和 LBA 进入 SQ、doorbell 和 CQ，用小队列演算环回、CID 和 Phase Tag。 |
| 05 · [05-async-io.md](docs/05-async-io.md) | 异步 I/O、批处理和在途请求 | 用具体数字区分 IOPS、带宽、队列深度和在途量，画出计算与 I/O 重叠的时间线。 |

### 第二部分 · 追完一次本地 SSD 读写（5 篇）

| 序号与文章 | 主题 | 源码走读与目标 |
| --- | --- | --- |
| 06 · [06-first-local-read.md](docs/06-first-local-read.md) | 从 CUDA 示例读完一个本地 4 KiB 块 | 从 [CUDA 读示例](MFlashKV/examples/cuda/read.cc) 和 [示例公共代码](MFlashKV/examples/cuda/common.hpp) 进入，画出应用、GPU、Linux target 和 SSD 的时序。 |
| 07 · [07-iolink-and-iobatch.md](docs/07-iolink-and-iobatch.md) | IoLink、IoBatch 和每请求结果 | 对照 [公开描述符](MFlashKV/include/mflashkv/batch.hpp) 和 [API 文档](MFlashKV/API_IOLINK.md)，说明 link、请求计数、缓冲区和结果的所有权与寿命。 |
| 08 · [08-linux-target.md](docs/08-linux-target.md) | Linux target 如何交付 NVMe 队列 | 读 [target 模块](MFlashKV/target/mflashkv_target.c) 和 [本地传输](MFlashKV/target/transport_local.h)，追踪控制器、I/O 队列、暂存槽和 doorbell 如何准备与映射。 |
| 09 · [09-local-read-write.md](docs/09-local-read-write.md) | GPU 如何提交本地 NVMe 读写 | 读 [本地 link 初始化](MFlashKV/src/cuda/local_host.cc) 和 [本地设备端实现](MFlashKV/src/cuda/local.cuh)，分别标出读和写的 4 KiB 数据、SQE、CQE 与 doorbell 的流向。 |
| 10 · [10-submit-finish.md](docs/10-submit-finish.md) | 为什么有 submit 和 finish 两个阶段 | 读 [批处理 kernel](MFlashKV/src/cuda/batch_kernels.cu)，用超过单轮容量的请求演算首轮提交、后续轮次、结果对应关系和计算重叠。 |

### 第三部分 · CUDA 并发、远端传输和异构后端（7 篇）

| 序号与文章 | 主题 | 源码走读与目标 |
| --- | --- | --- |
| 11 · [11-cuda-warps-and-queues.md](docs/11-cuda-warps-and-queues.md) | warp 如何协作驱动一个 link | 对照 [CUDA 队列实现](MFlashKV/src/cuda/queue.cuh) 和 [批处理 kernel](MFlashKV/src/cuda/batch_kernels.cu)，跟踪 lane 分工、队列状态和 doorbell 更新。 |
| 12 · [12-device-memory-ordering.md](docs/12-device-memory-ordering.md) | GPU、SSD 和 NIC 之间的内存顺序 | 从 [本地 doorbell](MFlashKV/src/cuda/local.cuh) 出发，区分 warp 同步、stream 依赖和系统级内存顺序，分析设备何时能看见命令和数据。 |
| 13 · [13-cuda-graphs.md](docs/13-cuda-graphs.md) | 用 CUDA Graph 回放动态批次 | 结合 [CUDA 读示例](MFlashKV/examples/cuda/read.cc) 和 [API 文档](MFlashKV/API_IOLINK.md)，解释固定的图如何读取变化的设备端请求，以及输入和 link 何时可复用。 |
| 14 · [14-rdma-primer.md](docs/14-rdma-primer.md) | 从本地 PCIe 走向 RoCEv2 | 用一次远端读讲清 NIC、QP、MR、lkey、rkey 和 GPUDirect RDMA，并区分 NIC CQ 与 NVMe CQ。对照 [传输设计](MFlashKV/DESIGN.md) 和 [连接实现](MFlashKV/src/cuda/host.cc)。 |
| 15 · [15-roce-io-path.md](docs/15-roce-io-path.md) | GPU 如何完成一次远端 SSD 读取 | 从 [CUDA RDMA 设备端代码](MFlashKV/src/cuda/rdma.cuh) 追到 [verbs target](MFlashKV/target/transport_verbs.h)，画出远端 SQ、doorbell、NVMe 完成和暂存数据回传的顺序。 |
| 16 · [16-read-policies-and-tma.md](docs/16-read-policies-and-tma.md) | Fused、Pipelined 和本地 TMA 拷贝 | 对照 [本地实现](MFlashKV/src/cuda/local.cuh) 与 [RoCE 实现](MFlashKV/src/cuda/batch.cuh)，推演两种策略的轮询、数据搬运和读取结果的安全消费时点。 |
| 17 · [17-ascend-udma.md](docs/17-ascend-udma.md) | Ascend AIV/UDMA 如何实现同一批接口 | 读 [UDMA kernel](MFlashKV/src/ascend/queue_udma.cpp)、[队列协议](MFlashKV/src/ascend/queue_protocol.hpp) 和 [URMA target](MFlashKV/target/transport_urma.h)，对比端点、队列驱动与完成确认。 |

### 第四部分 · 回到论文、性能和系统设计（5 篇）

| 序号与文章 | 主题 | 读完能做什么 |
| --- | --- | --- |
| 18 · [18-lookahead-and-kv-layout.md](docs/18-lookahead-and-kv-layout.md) | 模型如何提前给出要读的 KV 页 | 解读 [MFlashKV 论文](MFlashKV/docs/MFlashKV-MiniMax.pdf) 中的两层前瞻、索引压缩和页对齐 KV 布局，画出选择、SSD 读取和注意力计算的时间线。 |
| 19 · [19-hbm-cache-planner.md](docs/19-hbm-cache-planner.md) | HBM 缓存池与 SSD 缺页预算 | 按 [论文](MFlashKV/docs/MFlashKV-MiniMax.pdf) 的共享精确 LRU 与 prefill 预热设计，手算一组请求的命中、淘汰和每个预取窗口的缺页量。 |
| 20 · [20-benchmarking.md](docs/20-benchmarking.md) | 从 IOPS 到 Token 延迟的性能分析 | 设计本地与远端、不同队列深度和批量的对照实验，区分 I/O 时延、吞吐、尾延迟和端到端 TPOT，并说明需要控制哪些变量。 |
| 21 · [21-errors-and-lifecycle.md](docs/21-errors-and-lifecycle.md) | 从请求失败到 link 清理 | 用超时、NVMe 状态错误和传输错误三个案例，跟踪每请求状态、link fault、后续轮次和资源释放。对照 [API 文档](MFlashKV/API_IOLINK.md) 与 [target 配置](MFlashKV/target/README.md)。 |
| 22 · [22-end-to-end-serving-design.md](docs/22-end-to-end-serving-design.md) | 为长上下文推理设计一套 KV offload | 从显存预算、命中率和前瞻窗口推导 SSD 并发需求，选择本地或远端路径，并给出验证吞吐和 P99 延迟的方案。 |

第一次阅读按 01–10 篇走通主线。准备 CUDA 面试时重点读 11–16、20–21 篇。准备 Infra 面试时重点读 08、14–15、17–22 篇。

## CUDA 开发面试题

| 题目 | 答题要点 |
| --- | --- |
| 一个 warp 驱动一个 link 时，哪些工作适合分给多个 lane，哪些队列状态应由单一 lane 更新？ | 并行填充命令、队列索引和 doorbell 的写入者、warp 内同步。 |
| 本地路径写完 SQE 就敲 doorbell，SSD 有可能读到旧命令吗？如何分析源码中的顺序保证？ | SQE 发布、系统级 fence、MMIO，区分线程之间同步与设备间可见性。 |
| `submit_batches` 和 `finish_batches` 放在不同 CUDA stream 时，如何保证依赖？中间哪些计算能与 I/O 重叠？ | 用 event 或 Graph 边传递依赖。中间计算应独立于本批读取结果。消费数据要等待 finish 并检查请求结果。 |
| 同一 CUDA Graph 如何回放不同数量的请求？回放前后哪些设备端内存可以改写？ | 设备端计数、描述符和缓冲区寿命、link 独占、结果数组的复用时点。 |
| 使用默认 Fused 策略时，目标地址已经有数据，为什么仍要等待 finish 并检查 `IoStatus`？ | 暂存槽的提前拷贝、NVMe 完成状态、失败请求及数据可消费的时点。 |
| 本地读如何利用 Hopper TMA 和 shared memory？批量增长时可能遇到什么资源瓶颈？ | 批量搬运、barrier、按请求地址分发、每个 CTA 的 shared memory 开销与 occupancy。 |
| 远端路径中，GPU 发起的 RDMA 操作完成后，怎样判断 SSD 已完成读且数据可用？ | NIC CQ、NVMe CQ 和数据回传各有独立的完成条件，结合 stream 依赖说明可见性。 |
| Host launch 返回成功，应用还是读到了错误数据。你会按什么顺序排查？ | launch 与执行结果、stream/Graph 依赖、每请求结果、link fault、地址及注册范围。 |

## Infra 开发面试题

| 题目 | 答题要点 |
| --- | --- |
| 在 MFlashKV 中，一次 4 KiB 读如何从块号变成 NVMe 请求？ | link 的起始块与范围、namespace 与 LBA、SQE 和 SSD 可访问的 DMA 暂存槽、CQE 与数据回传。 |
| NVMe 的 SQ/CQ 环回时，如何判断队列容量和新 CQE？请求数超过单轮容量时 MFlashKV 如何推进？ | head/tail、保留队列槽、Phase Tag、CID，以及首轮和后续轮次。 |
| CPU 退出逐请求的提交循环后，Linux target 和应用 host 线程还承担什么工作？ | 控制器、队列和映射的建立与释放，link 初始化，缓冲区注册及 kernel 调度。 |
| 同一个 4 KiB 请求走本地和 RoCE 时，控制信息和有效载荷各经过哪些组件？ | 本地映射和 PCIe、远端 NIC/QP/MR、两种路径的暂存槽和 doorbell。 |
| 平均完成时延为 100 µs，目标为每秒 50 万次 4 KiB 读取。大约需要多少在途请求和有效载荷带宽？ | 按稳定状态的平均值估算约 50 个在途，带宽约 2.05 GB/s。继续分析队列容量、尾延迟和协议开销。 |
| 吞吐上升但 P99 延迟变差，如何判断瓶颈在 SSD、NIC、GPU 轮询还是批处理策略？ | 控制请求分布、并发和批量，分阶段测提交、完成、回传，结合队列与设备指标交叉验证。 |
| 某一轮 wave 超时，怎样判断同批请求中哪些结果还能消费？怎样安排 link 和缓冲区的清理？ | 按请求状态判断，区分已完成和未完成轮次，检查 link fault，先结束在途使用再释放资源。 |
| 为长上下文推理选择本地 SSD 或远端 SSD 池时，需要哪些数据？前瞻窗口缩短会怎样改变预算？ | HBM 命中率、每步缺页数、可重叠时间、读取与网络尾延迟、在途量和 SSD 容量。 |

## 仓库内资料

- [MFlashKV 源码与运行说明](MFlashKV/README.md)
- [IoLink / IoBatch API 与资源所有权](MFlashKV/API_IOLINK.md)
- [传输设计与后端对照](MFlashKV/DESIGN.md)
- [Linux SSD target 配置](MFlashKV/target/README.md)
- [MFlashKV 论文 PDF](MFlashKV/docs/MFlashKV-MiniMax.pdf)
