# 16 · Fused、Pipelined 和本地 TMA 拷贝

[上一篇·远端 SSD 读路径](15-roce-io-path.md) · [返回目录](../README.md#博客目录) · [下一篇·Ascend UDMA](17-ascend-udma.md)

NVMe CQ 告诉 GPU 哪些读已经完成，暂存槽里是等着搬到应用页的 4 KiB 数据。CUDA 的 `finish_batches` 可以选择何时搬运暂存数据。默认的 `Fused` 把 CQ 检查与数据搬运放进同一次处理，`Pipelined` 则先确认成功，再搬运对应数据。

## 同一种策略在本地和 RoCE 怎么做

| 策略 | 本地 SSD | RoCE 远端 SSD |
| --- | --- | --- |
| `Fused` | 先抓取 CQ 快照，搬运本轮仍在等待的槽，再解释快照。已在上一轮扫描中确认完成的槽会跳过 | 把 CQ Read 和暂存数据 Read 放进同一次 NIC 提交。第一次取本轮全部页，后续取第一个到最后一个 `Pending` 槽之间的连续区间 |
| `Pipelined` | 检查 CQ 并选出成功的槽，再用 TMA 搬运这些页 | 先取 CQ 快照，按成功的槽组织数据 Read。相邻槽可以一起读取，每个槽仍有独立的本地目标地址 |

远端 Pipelined 的 `fetch_ready` 会按 NIC 队列余量组织读取窗口，等待数据窗口的 NIC 完成，再发表 `Success`。本地 Pipelined 借助 warp 的投票结果把成功槽写入列表，派发给拷贝 warp，拷贝完成后才写状态。对写请求，两种策略都只检查 NVMe CQ，有效载荷已在提交阶段送进暂存槽。 [本地实现](../MFlashKV/src/cuda/local.cuh#L139) · [RoCE 策略与窗口](../MFlashKV/src/cuda/batch.cuh#L81) · [读策略 API](../MFlashKV/API_IOLINK.md#execution-and-completion)

## 用相同的 CQ 进度手算一遍

假设一轮有六个请求，暂存槽为 0–5。第一次快照确认槽 0、2、3、5 成功，槽 1 和 4 还没完成。第二次快照确认剩余两个成功。这里的槽号指按 CID 找回的轮内请求下标。CQ 中已经发布的记录依旧按有效前缀消费。

| 路径 | 第一次搬运 | 第二次搬运 | 累计页搬运量 |
| --- | --- | --- | --- |
| 本地 Fused | 0、1、2、3、4、5 | 1、4 | 8 页，32 KiB |
| RoCE Fused | 0、1、2、3、4、5 | 1、2、3、4 | 10 页，40 KiB |
| Pipelined | 0、2、3、5 | 1、4 | 6 页，24 KiB |

RoCE Fused 在第二次读取范围的两端分别找到 1 和 4，因此也搬运中间两个已成功的页。这个例子只数暂存区到应用页的 4 KiB 搬运量，不包含 CQ、门铃、网络协议开销或本地拷贝中的额外内存访问。Fused 在远端可以把观察 CQ 和读取数据合到同一次 NIC 提交，是否省时取决于完成分布、重新搬运量和队列开销。Pipelined 为本轮新确认的成功页再组织数据读取，可以省下提前拷贝或读回失败页的字节。 [远端 Fused 取数范围](../MFlashKV/src/cuda/batch.cuh#L133) · [本地拷贝的跳过条件](../MFlashKV/src/cuda/local.cuh#L79)

## 本地 TMA 怎样搬完一页

本地 finish 的 CTA 有 16 个 warp，每个 warp 在 shared memory 有一张 4 KiB 工作页和一个 barrier。单算页数组就占 `16 × 4096 B = 64 KiB`，此外还有 barrier 和控制数据。该实现用 Hopper 的 TMA（Tensor Memory Accelerator）执行一维批量搬运。 [本地工作区](../MFlashKV/src/cuda/local.cuh#L50) · [CUDA 异步搬运文档](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/async-copies.html)

1. 队列 owner 公布本轮需要处理的槽。各 warp 按自己的编号和步长分摊槽。
2. 每个参与 warp 的 lane 0 用 `mbarrier.arrive.expect_tx` 登记要等的字节数，发出 `cp.async.bulk`，把暂存槽搬入该 warp 的 shared memory 页。
3. lane 0 等 `mbarrier` 报告完成，warp 汇合后再协作将这页散布到对应应用地址。各 warp 搬完后，队列 owner 接着处理完成状态。 [TMA 指令和跨 warp 同步](../MFlashKV/src/cuda/local.cuh#L74)

当一个 CTA 处理多个页时，同一 warp 的工作页可以反复用。增加拷贝并行度会消耗 shared memory 和线程资源，同一 SM 上能同时驻留的 CTA 数也要看这些资源的预算。仅凭 64 KiB 工作页大小无法推导端到端吞吐，还要观察 SSD、拷贝和轮询各阶段的时间。

## 自测

Fused 已把某一槽的内容拷到应用页，而下一次 NVMe CQ 显示该请求失败。应用可以把目标页视为这次读取的结果吗？改用 Pipelined 之后，应用应怎样判断能否消费？

<details>
<summary>参考答案</summary>

Fused 可以在确认结果前改写目标页，请求失败时不能消费该内容。Pipelined 用成功的 NVMe CQE 决定是否发起数据搬运。两种策略给调用者的使用条件相同，等 finish 依赖完成，再确认对应 `IoStatus.code` 为 `Success`。

</details>
