# 04 · NVMe 入门，手算一个 4 KiB 请求

[上一篇·内存与存储](03-memory-and-storage.md) · [返回目录](../README.md#博客目录) · [下一篇·异步 I/O](05-async-io.md)

上一章把一次 SSD 读取画成「填命令、敲门铃、查完成」。现在把命令和完成记录展开。跟着算一遍块号、队列下标和 CID，就能读懂 MFlashKV 如何认出某次读取已经结束。

## 从应用块号算到 LBA

NVMe 控制器通过 namespace（命名空间）提供逻辑块地址空间。命令用 `nsid` 选择 namespace，用 LBA（Logical Block Address）标记其中一个逻辑块的位置。本仓库的 target 选择 namespace 1，并从 Identify Namespace 的返回值取得每个逻辑块的字节数。MFlashKV 应用接口的块固定为 4 KiB，SSD 的逻辑块则可以更小。 [target 的 `nvme_start`](../MFlashKV/target/mflashkv_target.c) · [应用描述符](../MFlashKV/include/mflashkv/batch.hpp)

假设 link 从 namespace 的第 100 个 4 KiB 块开始，应用发起 `block_id = 7` 的读取。如果每个 LBA 占 512 字节，换算过程如下。

```text
namespace 内的 4 KiB 块号 = first_block + block_id = 100 + 7 = 107
一个 4 KiB 块包含的 LBA 数 = 4096 / 512 = 8
起始 LBA（SLBA）          = 107 × 8 = 856
命令里的 NLB              = 8 − 1 = 7
```

SSD 会读 LBA 856 到 863，共 8 个逻辑块。NVMe 的 NLB 按「数量减一」编码，`nlb = 0` 表示传输一个逻辑块。如果同一 namespace 的 LBA 大小是 4 KiB，换算变成 `slba = 107`、`nlb = 0`。源码中的 `block_command` 先加上 link 的 `first_block`，再把块号和每块的 LBA 数交给 `fill_rw`。 [CUDA 命令生成](../MFlashKV/src/cuda/queue.cuh) · [NVMe 命令结构](../MFlashKV/include/mflashkv/nvme.hpp)

这条读命令还会填入操作码、CID（命令标识）以及 `prp1`。在本地路径里，`prp1` 使用 SSD 能访问的暂存槽 DMA 地址。SSD 将 4 KiB 写入该槽，GPU 在完成阶段把页交给应用。 [本地设备端路径](../MFlashKV/src/cuda/local.cuh)

## SQ 发布命令，CQ 返回结果

| 名称 | 谁写入 | 这一侧传递什么 |
| --- | --- | --- |
| SQ（Submission Queue，提交队列） | 本地路径的 GPU | 每条 SQE 包含操作、地址范围、数据缓冲区地址与 CID |
| SQ doorbell | GPU | 更新 SQ tail，通知控制器新的命令已经发布 |
| CQ（Completion Queue，完成队列） | NVMe 控制器 | 每条 CQE 包含命令身份、完成状态和 Phase Tag 等信息 |
| CQ doorbell | GPU | 更新 CQ head，告诉控制器哪些完成记录已经消费 |

本仓库的协议结构中，一条命令是 64 字节，一条完成记录是 16 字节，4 KiB 有效载荷位于单独的暂存槽。SQ 与 CQ 各有自己的索引，完成记录在 CQ 中的位置由控制器的发布顺序决定。GPU 用 CQE 里的 CID 把结果归还给对应请求。 [NVMe 协议布局](../MFlashKV/include/mflashkv/nvme.hpp) · [CUDA 完成处理](../MFlashKV/src/cuda/queue.cuh)

## 用四格队列手算一次环回

为了容易画图，下面假设队列深度是 4。实际 target 支持的深度从 256 起。本轮开始时 SQ 为空，tail 在槽位 3。本轮三个请求依次记作 A、B、C，起始 CID 取 65534。

| 请求 | 写入 SQ 的槽号 | 分配的 CID |
| --- | --- | --- |
| A | 3 | 65534 |
| B | 0 | 0 |
| C | 1 | 1 |

SQ 的新 tail 为 `(3 + 3) % 4 = 2`，GPU 填完三条命令后写一次 SQ doorbell。队列下标按深度环回，CID 则按 65535 取模，取值为 0 到 65534。MFlashKV 每轮最多发 `depth − 1` 条，留出一格使 SQ 的空与满可以用索引区分。 [队列与 CID 辅助函数](../MFlashKV/include/mflashkv/nvme.hpp) · [每轮提交实现](../MFlashKV/src/cuda/batch_kernels.cu)

假设 CQ 的 head 也恰好在槽位 3，当前期望 Phase Tag 为 1。控制器按 C、A、B 的顺序发布完成记录。

| CQ 槽号 | 期望的 Phase Tag | 记录的 CID | 对应本轮结果下标 |
| --- | --- | --- | --- |
| 3 | 1 | 1 | 2（C） |
| 0 | 0 | 65534 | 0（A） |
| 1 | 0 | 0 | 1（B） |

CQ 环回后，期望的 Phase Tag 翻转。如果 GPU 先看到槽 3 的新记录，而槽 0 仍是上圈留下的 Phase 1，GPU 只消费槽 3，之后再从槽 0 继续。阶段位匹配让 GPU 识别就绪的队列记录，CID 让它找到原请求。例如 CID 0 在本轮的下标是 `(0 + 65535 − 65534) % 65535 = 1`。三条都消费后，CQ head 为 2，期望 Phase Tag 为 0。 [`consume_cq` 与 Phase 检查](../MFlashKV/src/cuda/queue.cuh)

## 自测

假设一个 link 的 `first_block = 12`，应用读取 `block_id = 3`，namespace 的 LBA 大小为 1 KiB。求 SLBA 和 NLB。若两个命令的 CID 分别是 20 和 21，而 CID 21 先出现在 CQ 中，应该更新哪个请求结果？

<details>
<summary>参考答案</summary>

绝对 4 KiB 块号为 15，每个 4 KiB 块覆盖 4 个 LBA，所以 SLBA 为 60，NLB 为 3。CID 21 先完成时更新第二个请求的结果，即本轮下标 1。CQ 位置和 SQ 提交顺序都无需用来猜测对应关系。

</details>
