# 09 · GPU 如何提交本地 NVMe 读写

[上一篇·Linux target](08-linux-target.md) · [返回目录](../README.md#博客目录) · [下一篇·submit 与 finish](10-submit-finish.md)

Linux target 已经交出一对 NVMe 队列，也已经给暂存槽建立映射。接下来由 CUDA kernel 把应用的 `IoRequest` 变成 NVMe 命令。本篇对照一次读和一次写，跟踪应用页、暂存槽与 SSD 之间的 4 KiB 数据流。

## 同一个暂存槽有两种地址

`open_local_link` 先导入 target 返回的队列与块范围，再认领 QID。认领成功后，`import_slots` 记录每个暂存槽的 SSD DMA 地址，`map_staging` 则建立 GPU 可访问的映射，并把 SQ、CQ、暂存区和两个 doorbell 的 CUDA 地址都写进 link。DRAM 路径通过映射和注册取得这些地址。HBM 路径通过 CUDA IPC 导入队列和暂存区，doorbell 仍来自 PCI BAR。 [link 初始化](../MFlashKV/src/cuda/local_host.cc#L123) · [地址映射](../MFlashKV/src/cuda/local_host.cc#L92)

| 字段 | 使用者 | 用途 |
| --- | --- | --- |
| `req[i].address` | GPU 和应用 | 应用提供的页地址，读时用作目的，写时用作来源 |
| `remote.memory.data.addr + i * 4096` | GPU | 暂存槽 `i` 的 CUDA 地址，由 `slot_address` 计算 |
| `remote.memory.data_dma[i]` | NVMe 控制器 | 暂存槽 `i` 的 SSD DMA 地址，由 `block_command` 填进命令的 `prp1` |

假设深度为 256，当前 SQ tail 为 255，下一个 CID 为 90。本轮只有一个请求，轮内下标 `i = 0`。它使用数据槽 0、SQ 槽 255 和 CID 90。新 tail 环回到 0，SQ doorbell 收到的值就是 0。若 link 的 `first_block = 32`，请求的 `block_id = 5`，且 LBA 大小为 512 字节，命令里的 SLBA 是 `(32 + 5) × 8 = 296`，NLB 是 7。换成写操作时，同一地址计算得到同一块，操作码和数据流向随之改变。 [命令填充](../MFlashKV/src/cuda/queue.cuh#L38) · [SQ 槽位计算](../MFlashKV/src/cuda/local.cuh#L26) · [NVMe 协议布局](../MFlashKV/include/mflashkv/nvme.hpp)

## 读请求先提交命令，数据回到应用页

1. `post_local` 检查本轮块号是否都在 link 范围内。通过后填读命令，将结果标为 `Pending`，汇合 warp，再由 leader 发布 SQ tail。
2. SSD 取到命令后，读取 namespace 对应 LBA，用 DMA 将数据放到 `prp1` 指向的暂存槽，并在 CQ 写入完成记录。
3. `finish_local` 读取 CQ，核对 Phase Tag 和 CID，并完成暂存槽到应用页的数据搬运。读成功的请求写入 `Success`。应用等 finish 依赖完成再消费数据。 [本地提交和完成](../MFlashKV/src/cuda/local.cuh) · [结果检查](../MFlashKV/API_IOLINK.md#execution-and-completion)

默认 `Fused` 会先抓取 CQ 快照，再拷贝仍在等待的槽，最后检查快照。如果快照里尚未看到成功完成，应用页上本轮提前写入的内容依然不能消费。改用 `Pipelined` 时，只有确认成功的槽才会进入本轮拷贝列表。

## 写请求先填暂存槽，再提交命令

写路径也从 `post_local` 进入。通过范围校验后，warp 对每个请求调用 `copy_page`，把应用页的 4096 字节写进对应暂存槽。随后填 SQE，标记 `Pending`，并敲 SQ doorbell。控制器根据 SQE 中的 `prp1` 从暂存槽读走数据，将它写入指定 LBA。当前实现会在写命令中设置 FUA（Force Unit Access）位。完成阶段读取 CQ 来取得结果，并更新 CQ head，无需把暂存数据拷回应用页。 [本地写入路径](../MFlashKV/src/cuda/local.cuh#L26) · [写命令控制字段](../MFlashKV/include/mflashkv/nvme.hpp) · [CUDA 写示例](../MFlashKV/examples/cuda/write.cc)

| 路径 | 4 KiB 数据流向 | SQ doorbell 之前必须完成的工作 |
| --- | --- | --- |
| 读 | SSD → 暂存槽 → 应用页 | 写好 SQE，使 SSD 知道要读哪个 LBA、数据写到哪里 |
| 写 | 应用页 → 暂存槽 → SSD | 填好暂存数据和 SQE，使 SSD 可以取走正确的字节 |

两条路径都用 SQ doorbell 通知新命令，用 CQE 报告请求状态，并在一轮 CQ 消费完后更新 CQ doorbell。读写的区别落在有效载荷的方向，以及应用数据在哪个阶段参与。

## 自测

深度为 256，SQ tail 为 255。本轮的第二个请求覆盖哪个 SQ 槽，又使用哪个数据槽？如果应用提供的是一个 `cudaMalloc` 得到的页，构造 NVMe 命令时 `prp1` 应指向哪里？

<details>
<summary>参考答案</summary>

第二个请求的轮内下标为 1，所以 SQ 槽是 `(255 + 1) % 256 = 0`，数据槽是 1。命令的 `prp1` 使用 `remote.memory.data_dma[1]`，也就是暂存槽 1 的 SSD DMA 地址。应用页由 GPU 在正确的方向上与暂存槽交换数据。

</details>
