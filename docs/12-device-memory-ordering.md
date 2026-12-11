# 12 · GPU、SSD 和 NIC 之间的内存顺序

[上一篇·warp 如何驱动队列](11-cuda-warps-and-queues.md) · [返回目录](../README.md#博客目录) · [下一篇·CUDA Graph](13-cuda-graphs.md)

NVMe 命令分两步发布。GPU 先写 SQE，再敲 SSD 的 doorbell。如果 SSD 在看到新 tail 时读到了旧 SQE，就可能取到旧块号或旧地址。要解释源码里的同步，需要明确谁在写、谁在读，以及读方凭什么知道数据已经可用。

## 本地提交里的三层顺序

| 层次 | 问题 | 源码里的手段 |
| --- | --- | --- |
| warp 内 | lane 0 敲门铃前，怎样等待其他 lane 完成写入？ | `sync(lanes)` 调用 `__syncwarp`，汇合参与者并建立 warp 内的内存顺序 |
| GPU 与 SSD 之间 | SSD 在读到新 tail 时，怎样按照发布顺序看到命令和写入数据？ | leader 在系统作用域执行 fence，随后通过 MMIO 写 doorbell，依赖已建立的 DMA 与 BAR 映射 |
| GPU 任务之间 | finish 或后续注意力 kernel 什么时候可以访问本次执行的状态与结果？ | 同一 stream 的顺序，或跨 stream 的 event / Graph 依赖 |

本地 `post_local` 在 warp 同步前让各 lane 写 SQE。写操作还会更早把应用页拷入暂存槽。汇合后 leader 执行 `nvme_doorbell`。下面用 `doorbell` 和 `tail` 标出两条 PTX 指令里的地址和值。 [本地提交代码](../MFlashKV/src/cuda/local.cuh#L20) · [warp 同步封装](../MFlashKV/src/cuda/queue.cuh#L18)

```ptx
fence.acq_rel.sys;
st.global.mmio.relaxed.sys.u32 [doorbell], tail;
```

`.sys` 指明系统作用域。`.mmio` 指向设备寄存器访问，第二条指令把 tail 写到映射后的 doorbell。`.relaxed` 描述门铃 store 本身的排序语义，前一条 fence 是这段发布顺序的一部分。对 SSD 的可见性还取决于平台提供的映射和设备顺序约定。单纯把 submit 和 finish 排到同一个 CUDA stream，并不能代替这段 kernel 内的发布过程。 [PTX 内存一致性模型](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model) · [本地地址映射](../MFlashKV/src/cuda/local_host.cc#L92)

## 从 SSD 完成到 GPU 消费

读请求完成时，SSD 写入暂存数据和完成项。CUDA 的 `finish_local` 用 `ld.acquire.sys.global.u64` 读取 CQE 的后 8 字节。这部分包括用于识别命令的字段、Phase Tag 和结果状态。Phase Tag 让软件辨认当前轮次的槽是否就绪，CID 把记录关联到请求。系统作用域的 acquire load 是完成侧的内存顺序步骤。HBM 暂存配置还要求 GPU 对传入的 peer DMA 写入提供 owner 级别的顺序能力，`open_local_link` 会在认领 QID 前检查这一属性。 [CQ 读取代码](../MFlashKV/src/cuda/local.cuh#L149) · [HBM 能力检查](../MFlashKV/src/cuda/local_host.cc#L159) · [CUDA 设备属性](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaDeviceProp.html)

本地读的数据搬运也有一段 GPU 内部交接。代码用 `cp.async.bulk` 将暂存数据搬到 shared memory，用异步 proxy fence 协调访问方式，再通过 `mbarrier` 等待这次传输完成。随后 warp 里的线程把数据拷入应用页，参与拷贝的各 warp 汇合之后，队列处理逻辑才会为确认成功的请求写入 `Success`。在默认 Fused 路径上，候选暂存槽的拷贝可能早于成功 CQE 的确认，所以应用仍要检查每请求状态。 [本地拷贝与完成处理](../MFlashKV/src/cuda/local.cuh#L65) · [PTX proxy 模型](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#proxies)

## 加入 NIC 后要再追一段发布链

RoCE 路径上，GPU 先向本地 NIC 提交 WQE（网卡执行的工作请求）。`submit_wqes` 使用 DOCA 的系统作用域提交，让 NIC 开始处理这些 WQE。然后远端 NIC 把 NVMe SQE 写到 SSD 所在主机的队列内存，并通过另一项 RDMA 操作触达 SSD 的 doorbell。 [GPU 到 NIC 的提交](../MFlashKV/src/cuda/rdma.cuh#L38)

`publish_nvme_sq` 给远端 SQ 安排一次或两次 RDMA Write，取决于是否跨过 SQ 尾部。随后排一个从远端 SQ 读回少量字节的 RDMA Read，最后排带 WQE fence 的 doorbell Write。按源码的发布约定，前一个 Read 提供 PCIe 往返，带 fence 的 Write 等它完成后才敲远端 SSD 的门铃。这条链还依赖目标端有序内存注册和 peer DMA 的可见性。NIC CQ 表达的是网卡操作的完成，SSD 是否已经执行相应 NVMe 命令仍要检查 NVMe CQ。 [RoCE 发布链](../MFlashKV/src/cuda/rdma.cuh#L127) · [RoCE 完成处理](../MFlashKV/src/cuda/batch.cuh)

## 自测

有人提议保留 `fence.acq_rel.sys`，去掉写 SQE 之后的 `sync(lanes)`。他说 lane 0 的 fence 作用域够大，其他 lane 的写入自然都能赶上门铃。这个推理漏了哪一步？若应用看到目标页内容有变化，又需要等到什么时点才可消费？

<details>
<summary>参考答案</summary>

lane 0 必须先与其他写入 SQE 的 lane 汇合。系统作用域 fence 无法替它等待尚未执行到同步点的 lane。应用应等 finish 的 stream 依赖完成，并确认对应请求是 `Success`，再使用目标页。目标页内容变化只说明发生了拷贝，Fused 策略允许这种变化出现在确认成功之前。

</details>
