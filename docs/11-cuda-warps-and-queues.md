# 11 · warp 如何协作驱动一个 link

[上一篇·submit 与 finish](10-submit-finish.md) · [返回目录](../README.md#博客目录) · [下一篇·设备间内存顺序](12-device-memory-ordering.md)

一条 link 有一对 NVMe I/O 队列，也有一份持续变化的 head、tail 和 CID 状态。CUDA 实现把一条批描述符交给一个线程块，并让其中一个 warp 负责驱动队列。这个 warp 内，32 个线程分摊请求，lane 0 则负责发布队列进度。

## 从线程块定位到 lane

线程块也叫 CTA。在 `issue<<<n, 32, 0, stream>>>` 中，grid 的第 `blockIdx.x` 个 CTA 处理第 `blockIdx.x` 个批描述符，32 个线程组成一个 warp。每个线程在 warp 内有自己的 lane 编号。源码里的 `Lanes` 记录参与掩码、当前 lane、组大小和 leader 编号。`group()` 对这里的 CUDA kernel 形成 32 lane 的组，leader 为 0。 [kernel 启动与批索引](../MFlashKV/src/cuda/batch_kernels.cu#L80) · [lane 辅助函数](../MFlashKV/src/cuda/queue.cuh#L7)

对于本地提交，`post_local` 用 `i = lanes.rank` 起步，每次加 32。因此，如果本轮发 70 条请求，下面几个 lane 各自承担这些下标。

| lane | 检查块号、写 SQE 和更新对应请求状态的下标 |
| --- | --- |
| 0 | 0、32、64 |
| 5 | 5、37、69 |
| 6 | 6、38 |
| 31 | 31、63 |

各 lane 先检查自己负责的块号。`__any_sync` 把校验结果汇总到整个 warp，发现越界时本轮停止发布。通过校验后，各 lane 写各自的 SQE 和 `Pending` 状态。`sync(lanes)` 让参与写入的 lane 汇合，再由 lane 0 敲 SQ doorbell。`submit_wave` 的 leader 随后更新 tail、下一 CID 和本轮状态，让下一个阶段接得上。 [本地提交](../MFlashKV/src/cuda/local.cuh#L26) · [轮次状态发布](../MFlashKV/src/cuda/batch_kernels.cu#L10)

本地写入还会在填 SQ 之前搬运数据。每次 `copy_page` 由 warp 合作拷贝一页，lane 分摊页内不同位置。源和目的满足 `uint4` 对齐时按向量拷贝，其余情况按字节拷贝。这里区分两套分工很有帮助，一套沿请求数组分摊 SQE，另一套沿单页内容分摊拷贝。 [`copy_page`](../MFlashKV/src/cuda/local.cuh#L9)

## 在 CQ 里并行找有效前缀

`consume_cq` 每轮让各 lane 负责一个候选 CQE，比较它的 Phase Tag 和当前位置期望的值，然后用 `__ballot_sync` 把结果聚成位掩码。假设从 CQ head 开始观察到如下快照。

| CQ 相对位置 | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Phase Tag 是否匹配 | 真 | 真 | 假 | 真 |

低四位为 `0b1011`，首个不匹配出现于位置 2，所以这次只消费位置 0 和 1。位置 3 等下次再从新 head 检查。采用连续前缀可以让 CQ head 始终落在第一个尚未消费的位置。 [有效前缀判断](../MFlashKV/src/cuda/queue.cuh#L60)

消费时，各 lane 用 CID 计算轮内请求下标，并检查 QID、SQ head 和 CID 的有效性。若同一请求在本轮重复出现，`atomicOr` 更新的 `seen` 位图会发现重复。即使两个 lane 对应不同请求，也可能在同一个 32 位字里设置不同位，因此位图更新需要保留两个 lane 的修改。最后 lane 0 汇总前进量，更新 CQ head 和 Phase Tag。一轮结束时，leader 再通过 CQ doorbell 通知控制器。 [完成身份验证和索引更新](../MFlashKV/src/cuda/queue.cuh#L70) · [CQ doorbell 更新](../MFlashKV/src/cuda/local.cuh#L183)

## 本地 finish 有 16 个 warp

本地 `finish` 的线程块大小是 512 个线程。warp 0 负责轮次和队列，另外 15 个 warp 在 `local_read_worker` 里等待数据搬运任务。发起拷贝时，warp 0 也调用 `copy_slots`，所以总共 16 个 warp 参与本地读数据的搬运，各自使用独立的 shared memory 页和 barrier。一起搬完后，由驱动队列的 warp 继续处理结果。 [finish kernel 的分支](../MFlashKV/src/cuda/batch_kernels.cu#L91) · [拷贝任务分派](../MFlashKV/src/cuda/local.cuh#L79)

这种组织方式下，一条 link 的队列状态由一个 warp 推进，不同 link 可以由不同 CTA 调度。API 因此要求同一次执行中每条 link 只出现一次，也要求每次执行独占它正在使用的 link。 [批处理调用约定](../MFlashKV/API_IOLINK.md#requests-counts-and-graph-replay)

## 自测

把同一个 `link.device` 放到两个 `IoBatch`，分别交给两个 CTA。假设两批的应用缓冲区完全独立，问题还会发生在哪里？

<details>
<summary>参考答案</summary>

两个 CTA 仍共用同一个 `DeviceLink` 和 NVMe 队列。它们可能从相同的 tail 和 CID 起点写 SQ，还可能覆盖同一暂存槽并重复消费同一条 CQE。每个 warp 内的同步只约束自身参与者。因此应把同一 link 的请求合成一个批描述符，或按依赖串行使用该 link。

</details>
