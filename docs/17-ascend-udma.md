# 17 · Ascend AIV/UDMA 如何实现同一批接口

[上一篇·读策略与 TMA](16-read-policies-and-tma.md) · [返回目录](../README.md#博客目录) · [下一篇·前瞻选择与 KV 页布局](18-lookahead-and-kv-layout.md)

把发起端从 CUDA GPU 换成 Ascend 950，同一份 `IoBatch` 描述仍然能表达一组 4 KiB 请求。变化的是谁驱动队列、怎样访问 SSD 的暂存区，以及设备用什么方式确认数据已经可见。

## 先分清 AIV、UDMA 和 URMA 端点

| 角色 | 在当前实现中的职责 |
| --- | --- |
| AIV | 运行设备端 I/O kernel。每条 link 对应一个驱动队列的 AIV worker |
| UDMA | 执行 AIV 提交的搬运工作，可以读写 target 导出的内存段 |
| CPU 侧 URMA 端点 | 位于同一主机，供 NPU 侧建立传输关系并访问 target 的导出区域 |
| Linux target 与 NVMe SSD | target 管理控制器、队列、门铃与 DRAM 暂存槽。SSD 执行 NVMe 命令 |

这条路径的 target 用 UBCORE 注册 SQ、CQ、数据区和门铃，并导出段地址、EID、token 等信息。Host 的 `ascend::open_link` 导入端点、建立 CPU 与 NPU 侧连接资源，并把专用 UDMA 队列和 NVMe 几何信息存进设备端 link。应用传入 ACLSHMEM 注册的对称 HBM 作为 link 存储和 I/O 缓冲区，请求 `lkey` 置零，传输凭据在 link 里。 [Ascend AI Core 架构](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_0008.html) · [URMA 段导出](../MFlashKV/target/transport_urma.h) · [Ascend 连接约定](../MFlashKV/API_IOLINK.md#connection-and-memory) · [连接实现](../MFlashKV/src/ascend/link.cc#L214)

示例里启动两个 ACLSHMEM rank。rank 0 打开 link 并进行块 I/O，rank 1 配合运行时初始化、对称分配和清理。跟踪一次请求时，沿 rank 0 的 `open_link`、submit 和 finish 即可。 [示例的 rank 分工](../MFlashKV/examples/ascend/block_io.hpp)

## 一次发布涉及两层队列

```text
AIV 调用 publish
  → 在 UDMA 队列提交搬运工作
  → 写 target 的 NVMe SQ，读回最后一个 SQE 的首字，再写 NVMe SQ doorbell
  → SSD 取 NVMe 命令，将读回的页写入 DRAM 暂存区
  → SSD 向 NVMe CQ 报告结果
```

`udma_submit_kernel` 以 block index 取得批描述符，读取设备端 count，然后进入 `protocol::submit`。后者按深度 256、每轮最多 255 条的规则切出首轮，用 `publish` 填 NVMe 命令，再通过 `UdmaTransfers` 写 SQ、读回最后一个 SQE 的首字、敲门铃。写请求会先把 HBM 的输入页搬进 DRAM 暂存槽。当前实现会等待各控制传输组的本地 UDMA 完成，然后把队列状态留给 finish。等到 UDMA 的门铃写完成后，SSD 的读命令仍可能在执行。 [UDMA 提交与队列完成](../MFlashKV/src/ascend/queue_udma.cpp#L35) · [NVMe 发布协议](../MFlashKV/src/ascend/queue_protocol.hpp)

## 完成时先认出 NVMe 成功，再等页到齐

`protocol::retire` 按当前 CQ head 读快照。它在队列环回边界前截断本次读取，这样同一快照中的候选槽可以用同一个期望 Phase Tag 检查。代码用 CID 找回请求，将 NVMe 成功且需要回传的页收集起来。映射回各请求地址后，`read_pages` 为每个页准备一个 UDMA WQE，仅最后一项要求生成完成记录，等到该组完成并处理本地缓存后再发布 `Success`。 [NVMe CQ 消费](../MFlashKV/src/ascend/queue_protocol.hpp) · [UDMA 批量读页](../MFlashKV/src/ascend/queue_udma.cpp#L79)

这里有两类轮询。UDMA 传输在自己的 CQ 中等待工作项完成，`submit_and_wait` 有固定的重试上限。NVMe 快照读回后，Phase Tag 若仍不匹配，则记一次 stale poll，单轮受 `LinkOptions::max_polls` 限制。即使每次 UDMA 搬运快照都成功，SSD 的命令也可能迟迟没完成。 [UDMA CQ 等待](../MFlashKV/src/ascend/queue_udma.cpp#L35) · [Ascend 完成约定](../MFlashKV/API_IOLINK.md#execution-and-completion-1)

| 对照 | CUDA 本地 | CUDA RoCE | Ascend UDMA |
| --- | --- | --- | --- |
| 队列驱动者 | warp，直接访问 CUDA 映射 | warp，驱动 RNIC RC QP | AIV worker，驱动专用 UDMA 队列 |
| SSD 端暂存 | DRAM 或 HBM | DRAM 或 HBM | DRAM |
| 读页交付 | GPU 从暂存槽拷到应用页 | RNIC 读远端暂存区到 GPU 页 | UDMA 成组读成功的槽到 NPU 页 |
| 应用完成依赖 | CUDA stream / graph 依赖 | CUDA stream / graph 依赖 | ACL stream 或图依赖 |

三个路径都按请求下标写 `IoStatus`。调用方安排 submit 与 finish 的依赖，等待本轮完成，再消费成功的数据。 [共享批接口](../MFlashKV/DESIGN.md#batch-interface)

## 自测

一次 NVMe CQ 快照由 UDMA 成功读回，其中两个 CID 已成功完成。两个应用页此时就绪了吗？按代码下一步会发生什么？

<details>
<summary>参考答案</summary>

此时成功传输的是 CQ 快照。AIV 用 CID 找到两个暂存槽和各自的应用页地址，再提交两个 UDMA 数据搬运工作，等待这一组的完成，完成本地缓存处理后记录两个请求的 `Success`。应用等 finish 依赖完成再使用这两页。

</details>
