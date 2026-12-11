# 21 · 从请求失败到 link 清理

[上一篇·性能分析](20-benchmarking.md) · [返回目录](../README.md#博客目录) · [下一篇·端到端设计](22-end-to-end-serving-design.md)

MFlashKV 的一次调用可能已经成功入队，某些请求也可能已读回，但整条 link 仍发生了故障。诊断时应该分开看 Host 调用和运行时状态、每请求结果，以及 link 的传输状态。清理顺序由哪些资源仍可能被 GPU、网卡和 SSD 使用决定。

## 先找到报错层级

| 观察点 | 能确定什么 | 接着核对什么 |
| --- | --- | --- |
| Host API 返回值 | 调用是否接受提交或捕获 | 检查入参、kernel 入队和 Graph capture/launch 的结果 |
| CUDA 或 ACL 同步结果 | 设备运行时是否成功推进到依赖点 | 同步成功后查看每请求状态 |
| `IoStatus` | 哪次请求可消费，哪次失败或没发出 | `NvmeError` 时保留 `nvme_sct` 和 `nvme_sc` |
| CUDA `DeviceLink::state.fault` | link 是否因完成阶段的传输故障停止推进 | 配合 CQ、doorbell、RDMA 操作和失败计数定位 |

Host API 返回 0 只说明入队成功。若 capture 失败，先结束 capture 并弃用该图。若普通调用只成功入队一半，或者运行时执行失败，暂停使用相关 link，把描述符、缓冲区和注册保留到清理完成。 [CUDA 诊断与清理约定](../MFlashKV/API_IOLINK.md#cleanup-and-diagnostics)

## 三类失败怎样影响同一批

假设一个 CUDA link 有三轮请求，首轮全部成功，问题出现在第二轮。submit 阶段已经给尚未发出的第三轮初始化了 `NotCompleted`。

| 第二轮的现象 | 第二轮结果 | 接下来的状态 |
| --- | --- | --- |
| 等待 CQ 或 NIC 完成超时 | 已记录的成功结果保留，尚为 `Pending` 的项转为 `TransportError` | 标记 link fault，停止发第三轮 |
| SSD CQE 明确返回 NVMe 错误，传输正常 | 用 `NvmeError` 记录错误请求及 SCT/SC。仍收完此轮，合法的成功项保留 | 本轮汇总为 NVMe 失败，跳过第三轮。这一路径本身不会将 CUDA link 的传输 fault 置位 |
| NIC 返回错误，或 CQE 的 QID、CID、SQ head 等校验失败 | 完成处理返回 `TransportError`，尚为 `Pending` 的项被标记为传输失败 | 标记 link fault，停止发第三轮 |

三种情况下，第一轮已经记录的成功状态仍在，第三轮保持 `NotCompleted`，其他 link 的结果独立。超时从每一轮命令发布时开始，首轮还要算 submit 到 finish 之间的间隔。排查时记录当时的轮次、设备 count、容量、超时预算和 CUDA 依赖，才能判断延迟来自 SSD、NIC 还是调度。 [CUDA 批完成与错误传播](../MFlashKV/src/cuda/batch_kernels.cu#L46) · [CQE 校验](../MFlashKV/src/cuda/queue.cuh#L50) · [超时约定](../MFlashKV/API_IOLINK.md#execution-and-completion)

还有一种容易漏掉的情况。RoCE 的 CQ head 回写会在请求结果写好之后才发布。如果这次确认在需要等待时失败，整轮会报告传输故障，已写入的逐请求结果可能仍是 `Success`。所以判断某页是否可消费时看完成依赖和本请求状态，判断下一批还能否走这条 link 时还要查链路健康。对于 Fused，目标地址字节变化也不能代替上述判断。 [RoCE CQ head 回写](../MFlashKV/src/cuda/batch.cuh#L175) · [CUDA 完成语义](../MFlashKV/API_IOLINK.md#execution-and-completion)

## 按下一位资源使用者决定释放顺序

```text
停止新提交 → 结束 stream 和 Graph 对 link 的使用 → 关闭相应后端
  → 释放调用方的设备描述符与缓冲区 → 所有 initiator 结束后再停止 SSD target
```

| 后端 | 应用关闭入口 | 关闭时保留哪些依赖 |
| --- | --- | --- |
| CUDA 本地 | 对每条本地 link 调用 `close_link` | 库同步 GPU，关闭 CUDA 注册、映射及 target 文件。调用方缓冲区保持有效至成功关闭 |
| CUDA RoCE | 调用 `close_context` | 库隔离该 context 下的 NIC QP，同步 GPU，再释放 link 和 MR。成功之后，该 context 原先给出的句柄失效 |
| Ascend UDMA | 对 link 调用 `ascend::close_link` | 先结束 ACL/Graph 使用，成功关闭后再释放注册的对称 HBM 和运行时。返回 `-EIO` 时保留分配并重试余下的 CPU URMA 清理 |

CUDA 与 Ascend 的 `kProcessExitRequired` 对应 `-EOWNERDEAD`。它代表当前进程内的清理无法继续完成，需要保留相关资源直到进程退出，再重启恢复。其他可重试的关闭错误也应先保留引用着的内存，再重试清理。CUDA 混合了本地与 RoCE 批时，两类资源分别按各自的关闭入口处理。 [本地关闭](../MFlashKV/src/cuda/local_host.cc#L201) · [CUDA RoCE 清理约定](../MFlashKV/API_IOLINK.md#cleanup-and-diagnostics) · [Ascend 关闭](../MFlashKV/src/ascend/link.cc#L249)

SSD target 的 STOP 是另一层。仍有本地映射或认领时，模块会拒绝 STOP。它要先结束传输侧访问、关闭控制器并检查待完成的 PCI 事务，再回收 SSD 仍可能 DMA 到的页。如果 STOP 失败，模块保留对应的资源供恢复和重试。做故障分析时，把「某页已成功」「某条 link 已关闭」「控制器已停止」分别记录。 [内核 `target_stop`](../MFlashKV/target/mflashkv_target.c#L493) · [target 配置](../MFlashKV/target/README.md)

## 自测

某个 RoCE 读批的首轮都写了 `Success`，随后 CQ head 确认报告传输错误，CUDA 同步返回成功。哪些数据按接口可消费？还能用原 link 再发一批读取吗？

<details>
<summary>参考答案</summary>

等待 finish 依赖完成后，按本轮逐请求结果消费成功的页。确认故障使 link 进入 fault，后续批不能继续用这条 link。先停止提交并结束引用，再按 RoCE context 的生命周期关闭，缓冲区和注册保留到清理完成。

</details>
