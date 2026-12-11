# 10 · 为什么有 submit 和 finish 两个阶段

[上一篇·本地 NVMe 读写](09-local-read-write.md) · [返回目录](../README.md#博客目录) · [下一篇·warp 如何驱动队列](11-cuda-warps-and-queues.md)

一个 link 的队列深度是 256，应用却交来 600 个读请求。MFlashKV 怎样在队列放不下一整批的情况下保持请求与结果的对应关系？CUDA 的 `batch_kernels.cu` 把这批工作分成两个阶段。首轮由 `submit_batches` 发布，其余工作由 `finish_batches` 接续。

## submit 把第一轮交给 SSD

CUDA 的 `submit_batches` 按批描述符个数 `n` 启动 `issue` kernel。每个线程块取一个 `batches[blockIdx.x]`，进入 `issue_link`，读设备端 count 并计算 `min(count, depth − 1)`。当 count 为零时不发请求，超出 capacity 时拒绝整批。对合法的非空批次，`submit_wave` 计算新的 SQ tail，调用后端的发布函数，并在成功发布后由 leader 保存本轮状态。 [`issue_link` 和 `submit_wave`](../MFlashKV/src/cuda/batch_kernels.cu#L10)

`SubmitState` 保存四个字段。`count` 是本轮已提交数量，`base_cid` 用于把 CQE 的 CID 还原成轮内下标，`op` 决定读写，`deadline_ns` 记录这轮的截止时间。它存在设备端 link 中，跨过 submit 和 finish 两个 kernel 的边界。队列同时保存下一次提交可用的 tail 和 CID。 [设备端状态](../MFlashKV/include/mflashkv/cuda_link.hpp#L85)

## finish 从第一轮接着跑

`finish_link` 取得保存的首轮状态。如果本轮数量是零，就无需处理。否则它重新读取设备 count 作为总请求数，`first` 从 0 开始。每次给完成函数传 `items + first` 和 `results + first`。成功完成一轮后，递增 `first`。如果有剩余请求，按相同的单轮上限提交下一段，再继续处理。这样每轮从自己的下标 0 开始，应用仍然在整个批的原下标上找到结果。 [`finish_link`](../MFlashKV/src/cuda/batch_kernels.cu#L46)

假设这是一个刚初始化的 link，深度 256，SQ tail 和下一个 CID 都从 0 起。设备 count 为 600，capacity 至少为 600，三轮都成功。

| 轮次 | 何时发出 | 应用请求和结果下标 | 本轮 CID | 发布后的 SQ tail |
| --- | --- | --- | --- | --- |
| 第一轮，255 个 | submit | 0–254 | 0–254 | `(0 + 255) % 256 = 255` |
| 第二轮，255 个 | finish 完成第一轮后 | 255–509 | 255–509 | `(255 + 255) % 256 = 254` |
| 第三轮，90 个 | finish 完成第二轮后 | 510–599 | 510–599 | `(254 + 90) % 256 = 88` |

这里应用下标和 CID 一样，是因为两者都从 0 起。如果第二轮中 CID 300 先于 CID 255 完成，`cid_slot` 会算出它在本轮的下标 `300 − 255 = 45`。传入完成函数的结果指针已经偏移了 255，因此写到应用的 `results[300]`。下一批可以接着使用新的 CID，即使应用下标又从 0 开始。 [CID 映射与结果回填](../MFlashKV/src/cuda/queue.cuh#L50)

## 重叠的窗口只覆盖首轮

```text
同一 CUDA stream     submit → 独立计算 → finish（收第 1 轮 → 发收第 2 轮 → 发收第 3 轮）
SSD                       └── 首轮请求从发布起即可推进 ──┘
```

submit 返回后，这条 stream 可以执行中间的独立工作，SSD 已经能处理首轮。后续轮次由 finish 按顺序发出，等待整批的计算需要将这些轮次也计入预算。每轮的截止时间都在发布时设置，因此把过长的独立工作放在中间也会消耗首轮的超时预算。 [批处理设计](../MFlashKV/DESIGN.md#batch-interface) · [CUDA 超时语义](../MFlashKV/API_IOLINK.md#execution-and-completion)

如果第二轮返回 NVMe 错误，当前轮已得到的逐请求结果会保留，第三轮不再发出。如果发生传输失败或超时，CUDA 给 link 置 fault，并将这一轮仍为 `Pending` 的项改为 `TransportError`，紧接着停止发新轮。第一轮的成功结果保留，尚未发布的后续项保持 `NotCompleted`。调用方通过 stream 依赖等待 finish，再按请求检查结果。 [CUDA 错误处理](../MFlashKV/src/cuda/batch_kernels.cu#L55) · [结果状态](../MFlashKV/API_IOLINK.md#per-request-results)

## 自测

深度 256 的 link 在设备端 count 为 257 时启动。为什么不能在首轮发布后，把 count 改成 255 来取消尾部的两个请求？如果希望一开始只读 255 个，应该在哪个时点修改 count？

<details>
<summary>参考答案</summary>

submit 根据 count 保存首轮计划，finish 又从同一个地址读取总数来决定是否发后续轮。count 在两阶段之间必须保持稳定，动态改写不属于取消接口。应在这次执行的 submit 开始之前，把有效 count 写成 255，并通过 stream 顺序或依赖保证更新已完成。

</details>
