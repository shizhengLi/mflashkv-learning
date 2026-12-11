# 07 · IoLink、IoBatch 和每请求结果

[上一篇·CUDA 本地读示例](06-first-local-read.md) · [返回目录](../README.md#博客目录) · [下一篇·Linux target](08-linux-target.md)

上篇的示例只有一条请求。真实调用可能同时拥有多个 NVMe 队列，每个队列的待办页数不同。要把示例扩展到这种情况，先分清 link 描述「走哪条路径」，批描述「这次走多少请求」，请求描述「哪一块和哪块内存」。

## 四个结构怎样连起来

CUDA 和 Ascend 各自提供 Host 侧的 `IoLink`，它连接一个 NVMe I/O 队列对。其中的 `link.device` 是设备端句柄，供双方共用的 `IoBatch` 引用。调用哪个后端的提交 API，描述符中的 link 就必须属于哪个后端。 [传输设计](../MFlashKV/DESIGN.md) · [公开类型](../MFlashKV/include/mflashkv/batch.hpp) · [API 的请求布局](../MFlashKV/API_IOLINK.md#requests-counts-and-graph-replay)

| 结构 | 关键成员 | 调用方看到的含义 |
| --- | --- | --- |
| `IoLink` | `device`、连接信息 | 一条可重复执行批次的 I/O 路径，含队列对和可访问块范围 |
| `IoBatch` | `link`、`requests`、`results` | 一条 link 在本次执行中的请求视图和结果数组 |
| `RequestView` | `items`、`count`、`capacity` | 前两者指向设备端请求数组和实际请求数，`capacity` 说明数组能容纳多少项 |
| `IoRequest` | `block_id`、`address`、`lkey` | 相对块号、一个 4 KiB 设备缓冲区地址、后端所需的注册键 |

对读取而言，`address` 指向目的页。对写入而言，它指向源页。CUDA RoCE 使用覆盖整页的缓冲区注册及其 `lkey`。CUDA 本地和 Ascend 请求将该字段置 0，Ascend 的传输凭据由 link 提供。批中的多个请求可以指向不同的设备缓冲区。 [后端内存约定](../MFlashKV/API_IOLINK.md)

## 两条 link，三种计数

假设应用已经打开 A、B 两条 CUDA 本地 link。准备两个 `IoBatch`，在 Host 填好下面的描述符，再复制到连续的设备数组。伪代码中的 `a_*` 和 `b_*` 都是各自的设备端指针。

```cpp
mflashkv::IoBatch batches[] = {
    {link_a.device, {a_items, a_count, 4}, a_results},
    {link_b.device, {b_items, b_count, 8}, b_results},
};
```

同时将设备端的 `*a_count` 设置为 3，`*b_count` 设置为 0。调用方以 `n = 2` 提交并完成设备数组。此次执行有两条批描述符、三个实际请求，A 的容量为 4，B 的容量为 8。B 因计数为 0 保持空闲，它的旧结果槽也不能当成本次完成结果。同一次执行里每条 link 只出现一次，并由该次执行独占。 [计数和 graph 回放规则](../MFlashKV/API_IOLINK.md#requests-counts-and-graph-replay)

结果数组和请求数组并行，`a_results[2]` 对应 `a_items[2]`。当前 `IoStatus` 的大小和对齐均为 64 字节。A 的结果数组需至少 256 字节，B 需至少 512 字节。即使 B 本轮无请求，容量仍描述这块数组的可用范围，应用可以留着供下一次回放复用。 [描述符大小与布局](../MFlashKV/include/mflashkv/batch.hpp)

## 从数组下标追回每页的结果

| 状态 | 何时看到 | 调用方如何理解 |
| --- | --- | --- |
| `Pending` | 已提交且等待结果 | 请求处在执行过程 |
| `Success` | 请求成功，finish 建立数据就绪依赖 | 完成对应 stream 依赖后可以消费读数据 |
| `NvmeError` | SSD 返回错误 | 可查看 `nvme_sct` 和 `nvme_sc` |
| `TransportError` | 传输失败、超时、无效 CQE 或 link 已故障 | 结合 link 状态排查 |
| `NotCompleted` | 尚未发布、未完成，或在前一轮失败后被跳过 | 没有可消费的读结果 |

以 CUDA 批为例，第一轮成功但第二轮遇到 NVMe 错误时，第一轮的成功状态会保留。第三轮若因此未提交，对应条目仍为 `NotCompleted`。其他 link 的请求有各自的结果。处理一批读请求时，先等待完成依赖，再按本轮的有效请求数逐项检查。 [状态说明](../MFlashKV/API_IOLINK.md#per-request-results) · [CUDA 分轮错误处理](../MFlashKV/src/cuda/batch_kernels.cu)

## 一次执行要把哪些内存保住

- 应用分配并持有设备端批描述符、请求、计数、结果和有效载荷。队列处理期间，描述符、请求、计数与写源数据保持稳定，关联缓冲区及注册也要持续有效。
- 执行完并按依赖取得结果后，才可改计数、换请求地址或复用目标页。图回放可以更新设备内存里的内容。若上一轮结果还要使用，应在下一轮覆盖结果数组前消费或保存。
- 本地 link 的库负责维护 CUDA 注册、target 映射和文件引用。清理前结束对 link 的 stream 与 Graph 使用。关闭 link 成功后，再释放与其执行相关的应用缓冲区。 [资源寿命与清理](../MFlashKV/API_IOLINK.md#cleanup-and-diagnostics)

如果想把一次读取换成读取另一块，可以更新请求的 `block_id` 后再提交。当已提交批次仍在执行时，修改同一个计数或描述符会让 submit 和 finish 观察到不同内容。每次回放都要把输入更新放在该次执行之前，把输入复用放在该次执行完成之后。

## 自测

一个 link 准备了 8 个请求和 8 个结果槽，执行前意外将设备端 count 写成 11。CUDA 会发出前 8 项再丢掉其余 3 项吗？另一条 link 在同批中有合法的 count，它的成功结果还能消费吗？

<details>
<summary>参考答案</summary>

这个 link 的整批请求会被拒绝，结果写入最多覆盖已有的 8 个槽。另一条合法 link 独立执行，finish 依赖完成后的 `Success` 结果可照常消费。写入前校验 count 与 capacity 可以及早发现这类错误。

</details>
