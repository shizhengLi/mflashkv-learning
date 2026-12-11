# 15 · GPU 如何完成一次远端 SSD 读取

[上一篇·RoCE 基础](14-rdma-primer.md) · [返回目录](../README.md#博客目录) · [下一篇·读策略与 TMA](16-read-policies-and-tma.md)

假设 GPU 上的应用要读取某条远端 link 的第 7 个 4 KiB 块。NVMe 命令中的块号换算与本地路径相同。变化发生在发命令和收数据的过程中，GPU 要通过 RNIC 跨主机触达 SSD 的队列、门铃和暂存区。

## target 导出五类资源

以默认 DRAM 暂存为例，target 先建立 NVMe 队列和 SSD 可访问的 DMA 地址，再把对应资源注册给 SSD 主机上的 RNIC。下面的权限是远端 initiator 发起 RDMA 时使用的权限。 [verbs target 注册实现](../MFlashKV/target/transport_verbs.h#L115)

| 资源 | 远端操作 | 用途 |
| --- | --- | --- |
| NVMe SQ | Read、Write | 写 SQE，发布前读回少量字节 |
| NVMe CQ | Read | 取完成记录的快照 |
| 数据暂存区 | Read、Write | 取回 SSD 读出的页，或存入之后要写给 SSD 的页 |
| SQ doorbell | Write | 将新 tail 通知 SSD |
| CQ doorbell | Write | 将已消费的 head 通知 SSD |

GPU 构造 SQE 时，`prp1` 用 target 导出的 SSD DMA 地址。GPU 构造网卡 WQE 时，使用 target 给 RNIC 注册的区域地址和 `rkey`。设备和网卡各用自己的地址与权限访问同一份暂存资源。 [NVMe 命令构造](../MFlashKV/src/cuda/queue.cuh#L38) · [远端区域参数](../MFlashKV/src/cuda/rdma.cuh#L18)

## submit 发布 SQ，SSD 开始读盘

1. GPU 上的 `post_roce` 验证块范围与网卡队列余量，在本地 GPU 控制缓冲区填充 NVMe SQE，记录本轮的新 tail，并把请求标为 `Pending`。 [提交实现](../MFlashKV/src/cuda/batch.cuh#L28)
2. `publish_nvme_sq` 准备 RDMA Write，把 SQE 拷到远端 NVMe SQ。如果跨过队列末尾，前半段写到旧 tail，后半段从槽 0 再写一次。随后安排一项小的 SQ RDMA Read，再安排带 WQE fence 的 SQ doorbell Write。源码用这次读回和后续 fence 约束远端 SQE 发布与门铃的顺序。 [SQ 发布链](../MFlashKV/src/cuda/rdma.cuh#L127)
3. GPU 通知本地 RNIC 执行这些 WQE。发布链无需在 submit 中等待成功 NIC CQE。SSD 收到新 tail 后取命令，把数据写入暂存槽，并向远端 NVMe CQ 写完成项。首轮 SSD I/O 因此可以与两阶段之间的独立计算重叠。 [NIC 提交与发布](../MFlashKV/src/cuda/rdma.cuh) · [批处理设计](../MFlashKV/DESIGN.md#batch-interface)

## finish 取回 CQ 和数据

```mermaid
sequenceDiagram
    participant G as 发起端 GPU
    participant N as 发起端 RNIC
    participant T as SSD 主机 RNIC 与注册区域
    participant S as NVMe SSD
    G->>N: 发布网卡 WQE
    N->>T: 写 NVMe SQ，读回 SQ，写 SQ doorbell
    T->>S: 更新 SQ tail
    par SSD 执行 NVMe 命令
        S->>T: DMA 写暂存页，写 NVMe CQE
    and GPU 可以开始轮询
        G->>N: 排入 CQ 快照与数据读取
        N->>T: RDMA Read
        T-->>N: 返回 CQ 快照和暂存内容
        N-->>G: 写 GPU 快照和应用页，报告 NIC 完成
    end
    G->>G: 解释 NVMe CQE，更新请求结果
    G->>N: 排入 CQ doorbell 更新
```

图省略了重复轮询，采用默认的 Fused 路径来画。每次轮询先排 NVMe CQ 的 RDMA Read，再排暂存数据的 RDMA Read，然后一并提交给 RNIC。网卡把 CQ 快照放进 GPU 的控制缓冲区，并根据请求地址和 `lkey` 把暂存页搬到各自的应用缓冲区。GPU 等这组网卡工作完成后，检查 NVMe CQ 的 Phase Tag、CID 与状态。看到成功的记录，才为对应请求写入 `Success`。如果快照尚未更新，finish 会按未完成情况继续轮询。 [Fused 完成循环](../MFlashKV/src/cuda/batch.cuh#L122) · [散布到各请求地址](../MFlashKV/src/cuda/rdma.cuh)

整轮的 CQ 记录消费后，`finish_roce` 发布一个远端 CQ doorbell Write。这个确认可能按需要等待，也可能由后续有信号的网卡工作一并回收。应用侧依旧以 finish 的依赖和自身的逐请求状态来判断是否能用数据。 [CQ head 回写与等待条件](../MFlashKV/src/cuda/batch.cuh#L175) · [API 完成与诊断](../MFlashKV/API_IOLINK.md#execution-and-completion)

## 自测

远端 SQ 深度为 256，旧 tail 是 254，本轮有 4 条命令。命令会落到哪些位置？GPU 写远端 SQ、SSD 写暂存区、RNIC 向本地 GPU 交付暂存页，各使用哪一侧的地址或键？

<details>
<summary>参考答案</summary>

四条命令占槽 254、255、0、1，SQ doorbell 的新 tail 为 2。写远端 SQ 的 RDMA WQE 使用远端 SQ 的地址和 `rkey`，本地命令缓冲区配自己的 `lkey`。SSD 把数据写到 NVMe 命令 `prp1` 指定的暂存槽 DMA 地址。数据回传使用远端暂存区的地址与 `rkey`，本端页用应用 GPU 地址与 `lkey`。

</details>
