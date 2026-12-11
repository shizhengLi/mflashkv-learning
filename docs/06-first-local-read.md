# 06 · 从 CUDA 示例读完一个本地 4 KiB 块

[上一篇·异步 I/O](05-async-io.md) · [返回目录](../README.md#博客目录) · [下一篇·IoLink 与 IoBatch](07-iolink-and-iobatch.md)

前几篇读到的块号、队列和暂存槽，现在都能在一个小程序里找到。沿着 CUDA 示例的 `--local` 分支走一遍，目标是从输入地址追到最终写出的二进制文件，并判断中途哪一步才算读成功。

## 从入口找到三个对象

本地模式的参数是 `--local GPU INDEX QID BLOCK_ID OUTPUT_FILE`。其中 `GPU` 选 CUDA 设备，`INDEX` 选 target 配置里的 SSD 控制器，`QID` 选该控制器的 NVMe I/O 队列对。`BLOCK_ID` 是相对于本 link 起点的 4 KiB 块号。示例沿用起点为 0 的默认值，读取 namespace 1 的相应块，最后将恰好 4096 字节写到 `OUTPUT_FILE`。 [CUDA 读示例](../MFlashKV/examples/cuda/read.cc) · [本地 link 选项](../MFlashKV/include/mflashkv/cuda.hpp) · [示例说明](../MFlashKV/README.md#local-ssd)

在 `Session::open` 里，先认出这三个对象。 [示例公共代码](../MFlashKV/examples/cuda/common.hpp)

| 对象 | 所在位置 | 内容 |
| --- | --- | --- |
| `session.link` | Host | 本地连接句柄。内部的 `link.device` 指向 GPU 可访问的 link 描述符，描述队列、槽位和运行状态 |
| `session.page` | GPU | `cudaMalloc` 分配的 4096 字节应用目标缓冲区 |
| `session.device` | GPU | `Input` 的设备端副本，里面有 `IoRequest`、计数、`IoStatus` 和 `IoBatch` |

`input.request` 存入块号和 `page` 地址，`input.count = 1` 表示有一个请求，`input.batch` 里的指针都指向 GPU 可访问的对象。Host 构造这些字段后，把整个 `Input` 按 stream 顺序拷到设备端。以后 kernel 可以从 `&device->batch` 找到请求和结果的位置。

## 追踪一次本地读取

```mermaid
sequenceDiagram
    participant A as 应用 Host
    participant T as Linux target
    participant G as GPU
    participant S as NVMe SSD

    A->>T: open_local_link 查询并认领 QID，建立映射
    A->>G: 在 stream 中复制 Input
    A->>G: 启动含 submit 和 finish 的 CUDA Graph
    G->>S: 填 SQ 并写 SQ doorbell
    S->>S: 读取指定 LBA
    S-->>G: 向暂存槽写数据，向 CQ 写完成记录
    G->>G: 处理完成并交付到 session.page
    G-->>A: 复制 IoStatus，stream 同步返回
    A->>A: 确认 Success 后复制 4096 字节并保存文件
```

图中的 SSD 到 GPU 是逻辑上的结果交付。在默认 DRAM 路径中，SSD 的直接写入目标为 target 暂存槽和 CQ。GPU 通过映射访问这些区域，再把数据拷到自己的 `session.page`。 [本地读取实现](../MFlashKV/src/cuda/local.cuh)

打开 link 时，`open_local_link` 通过 target 文件查询并认领 QID。它把队列、数据槽与 doorbell 映射为 GPU 可访问地址，然后将这些信息写入 `DeviceLink`。应用从句柄拿到 `link.device` 交给批处理即可。 [本地连接实现](../MFlashKV/src/cuda/local_host.cc)

`read.cc` 传给 `run_graph` 的回调很短，先调用 `submit_batches(batch, 1, stream, Operation::Read)`，成功后再调用 `finish_batches(batch, 1, stream)`。这两个 `1` 是批描述符的个数。实际 I/O 请求数保存在设备端 `Input::count` 中，这个示例也恰好为 1。 [读入口](../MFlashKV/examples/cuda/read.cc) · [批描述符](../MFlashKV/include/mflashkv/batch.hpp)

## 返回成功有三个检查点

1. **检查提交与图构建。** `Session::run_graph` 先捕获两个 kernel，再实例化并启动 CUDA Graph。capture 记录的是将来要执行的操作。图启动后，相应的 GPU kernel 才开始发布和回收 NVMe 请求。
2. **检查 stream 与请求结果。** 示例将 `IoStatus` 的设备端副本拷回 Host，等待 stream 完成，再检查状态是否为 `IoCode::Success`。这一步把 CUDA 运行结果与 SSD I/O 结果都纳入判断。
3. **导出并清理。** `read.cc` 将成功读回的 `session.page` 从 GPU 拷到 Host 的 `block` 数组，写入二进制文件。`Session::close` 销毁图对象、关闭本地 link，再释放 stream 和应用缓冲区。 [执行与清理代码](../MFlashKV/examples/cuda/common.hpp) · [文件输出](../MFlashKV/examples/cuda/read.cc)

最后这次 Device-to-Host 拷贝服务于示例的文件输出。如果调用者是 GPU 上的注意力计算，可以沿 stream 或图的依赖，在确认页可用后直接使用设备缓冲区。 [CUDA API 的完成约定](../MFlashKV/API_IOLINK.md#execution-and-completion)

## 自测

假设图已成功启动，stream 同步也返回成功，但 `IoStatus.code` 是 `NvmeError`。沿着这段示例检查，程序会在哪一步失败？此时它是否会将 `session.page` 拷回 Host 并保存？

<details>
<summary>参考答案</summary>

`run_graph` 同步后检查到状态并非 `Success`，随即抛出异常。控制流进入 `read.cc` 的异常分支，然后清理 session。保存文件的代码位于 `run_graph` 成功返回之后，所以这次不会执行数据拷回与保存。

</details>
