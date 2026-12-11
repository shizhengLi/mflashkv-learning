# 14 · 从本地 PCIe 走向 RoCEv2

[上一篇·CUDA Graph](13-cuda-graphs.md) · [返回目录](../README.md#博客目录) · [下一篇·远端 SSD 读路径](15-roce-io-path.md)

在本地路径中，GPU 能直接访问 SSD 队列和门铃的映射。把 SSD 换到另一台主机后，GPU 通过两端的网卡访问这些资源。先把 RDMA 的地址、队列和完成事件分清，再看 MFlashKV 如何把它们接到 NVMe。

## 一次 RDMA Read 的两端

RDMA（Remote Direct Memory Access）允许网卡根据队列中的工作请求，在本地缓冲区和对端注册的内存区域之间搬数据。RoCEv2 把 RDMA 传输封装在以太网上的 UDP/IP 中。MFlashKV 使用 RC（Reliable Connected）类型的连接，让这次搬运属于一对已配置的端点。 [NVIDIA RoCE 文档](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-37/Network-Solutions/RDMA-over-Converged-Ethernet-RoCE/) · [MFlashKV 传输设计](../MFlashKV/DESIGN.md)

假设远端主机已在内存里准备好一张 4 KiB 页，本端需要把它取到 GPU 的应用缓冲区。准备一次 RDMA Read 时，要给网卡两个地址和两把键。

| 字段 | 示例中的含义 |
| --- | --- |
| 远端地址 | 远端已注册区域中的页起点 |
| `rkey` | 对端注册区域授予这类远端操作使用的键 |
| 本地地址 | 发起端 GPU 缓冲区中接收 4096 字节的位置 |
| `lkey` | 发起端网卡访问本地目标缓冲区时使用的键 |

内存注册得到的对象称为 MR（Memory Region）。注册为网卡建立地址范围和访问权限，`lkey` 与 `rkey` 分别用于工作请求的本地和远端字段。执行 RDMA Write 时，数据方向倒过来，本地地址代表来源，远端地址代表目的。MFlashKV 的 `IoRequest::lkey` 对应应用的 GPU 页，target 的 `rkey` 则来自端点描述。 [libibverbs 内存注册](https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html) · [请求结构](../MFlashKV/include/mflashkv/batch.hpp) · [WQE 参数](../MFlashKV/src/cuda/rdma.cuh#L18)

## 队列描述工作，完成项报告进度

| 概念 | 在远端路径里解决什么问题 |
| --- | --- |
| RNIC | 具备 RDMA 能力的网卡，执行 Read 或 Write 等工作 |
| PD（Protection Domain） | 将 QP 和 MR 放进对应的访问保护域。CUDA `IoContext` 管理本端 PD |
| QP（Queue Pair） | 网卡传输队列的连接端点。MFlashKV 为每条 RoCE link 建立专属的本端 RC QP |
| QPN / GID | QPN 标记队列对，GID 标记端点地址。示例用网卡端口的 GID 索引选择 RoCEv2 地址 |
| WQE / NIC CQE | WQE 是交给网卡的工作项。NIC CQE 用于回收已完成的网卡工作或报告错误 |

GPUDirect RDMA 解决的是网卡能否直接访问已注册的 GPU 内存。DOCA GPUNetIO 在这里还让 CUDA kernel 提交网卡工作、检查完成。Host 负责创建连接和注册资源，逐条请求的数据路径由 GPU 和网卡推进。 [GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html) · [NVIDIA GPUNetIO 说明](https://docs.nvidia.com/aerial/framework/latest/api/framework/net.html) · [CUDA 连接实现](../MFlashKV/src/cuda/host.cc)

## 在源码里找到连接和两种 CQ

1. SSD 主机的 verbs target 准备网络端点，导出 NVMe 队列、暂存区、门铃及访问这些区域所需的信息。 [target 注册](../MFlashKV/target/transport_verbs.h)
2. CUDA 端用 `create_context` 选 GPU、网卡和 GID，再用 `prepare_link` 导入端点并导出本端信息。示例交换端点文件，在 SSD 端连好之后调用 `activate_link`。 [Host 接口](../MFlashKV/API_IOLINK.md#roce-connection-and-memory) · [示例连接流程](../MFlashKV/examples/cuda/common.hpp#L49)
3. 应用用 `register_buffer` 注册实际承载读写数据的 GPU 缓冲区。每条请求的地址与 `lkey` 要覆盖同一整页，读回数据时作为本端网卡的目标。 [注册实现](../MFlashKV/src/cuda/host.cc#L354)

同一次远端 SSD 读有两个完成层次。NVMe CQE 由 SSD 写入，报告某条 NVMe 命令的结果。NIC CQE 在网卡侧报告网络工作完成，例如读回一份 NVMe CQ 快照。快照拿到了，里面的记录仍可能是上一轮留下的内容，要再检查 Phase Tag 和 CID。数据回传也有自己的网卡完成条件。 [NIC 轮询](../MFlashKV/src/cuda/rdma.cuh#L104) · [RoCE 完成处理](../MFlashKV/src/cuda/batch.cuh#L122)

## 自测

GPU 发出一个 RDMA Read，读取远端的 NVMe CQ，并收到了成功的 NIC CQE。是否可以立即使用应用的 KV 页？远端 CQ 的地址和应用页又各使用哪一种键？

<details>
<summary>参考答案</summary>

本次 NIC CQE 说明快照传输完成。还要解释快照中的 NVMe 记录，并确认所需负载的传输已完成。读取 CQ 的 WQE 使用远端 CQ 的地址和 `rkey`，本端快照缓冲区配自己的 `lkey`。后续取 KV 页时，应用页地址才和应用注册得到的 `lkey` 一起被使用。应用最终按 finish 依赖及每请求结果消费数据。

</details>
