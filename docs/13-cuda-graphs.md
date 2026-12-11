# 13 · 用 CUDA Graph 回放动态批次

[上一篇·设备间内存顺序](12-device-memory-ordering.md) · [返回目录](../README.md#博客目录) · [下一篇·RoCE 基础](14-rdma-primer.md)

应用每次解码要读的历史页都可能不同。MFlashKV 仍然可以让同一张 CUDA Graph 重复执行 submit 和 finish。它捕获的是 kernel 及其依赖，其中一个参数指向设备端的批描述符。每次回放开始前，应用可以用这块设备内存提供新的请求。

## 示例如何把两次 kernel 启动变成一张图

`Session::open` 创建 stream，把 `Input` 拷到 GPU。其中 `IoBatch` 指向同一设备端结构里的 `IoRequest`、`count` 与 `IoStatus`。随后 `read.cc` 把先 submit、再 finish 的回调交给 `Session::run_graph`。 [读示例](../MFlashKV/examples/cuda/read.cc) · [设备端描述符初始化](../MFlashKV/examples/cuda/common.hpp#L84)

| 阶段 | 示例的动作 |
| --- | --- |
| Capture | 在同一 stream 上调用 `cudaStreamBeginCapture`，记录 submit 和 finish，再用 `cudaStreamEndCapture` 取得图 |
| Instantiate | 用 `cudaGraphInstantiate` 得到可执行图 `cudaGraphExec_t` |
| Launch | 用 `cudaGraphLaunch` 把执行排到 stream 上 |
| 等待并消费结果 | 在同一 stream 排入结果拷贝，等待 stream 同步，再判断每请求状态 |

示例只启动一次图。扩展到重复回放时，应用可以保留已经实例化的图，在每轮 launch 前按依赖写入新输入。这样每轮仍有 GPU kernel 和 SSD 命令执行，省掉的是重复捕获、实例化和逐个向 CUDA 提交图内任务的 Host 工作。 [示例的 capture 与 launch](../MFlashKV/examples/cuda/common.hpp#L108) · [CUDA Graph 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

## 图记录指针，kernel 读取指针里的内容

假设捕获时调用 `submit_batches(d_batches, 2, stream, Operation::Read)`，然后调用 `finish_batches(d_batches, 2, stream)`。图节点保留作为 kernel 参数的 `d_batches` 指针。发射配置同样随节点记录，grid 中有两个 CTA，各自读取一个设备端 `IoBatch`。操作类型 `Read` 是 issue kernel 的参数，finish 的读策略也在调用时决定采用哪个 kernel 实例。 [CUDA 启动代码](../MFlashKV/src/cuda/batch_kernels.cu#L133)

| 这张图保持的内容 | 每次回放前可更新的设备内存内容 |
| --- | --- |
| 两个 kernel 节点、依赖、grid 中的两个批描述符位置 | 各批中指向的设备端 count 及其值，以及请求数组的内容 |
| 作为节点参数的 `d_batches` 指针值 | 它指向的批描述符内容。若改其中的指针，下一轮需要有效的设备地址和足够容量 |
| 已捕获的读操作与 finish 策略 | 请求内的块号、每个 4 KiB 目标页地址，以及后端要求的注册信息 |

举例说，两个批位置一直分给 link A 和 B，它们的容量都为 128，队列深度都为 256。应用在每次 launch 前写入下面的 count，再填写本轮有效的请求项。

| 回放 | A 的设备端 count | B 的设备端 count | 本轮结果 |
| --- | --- | --- | --- |
| 第 1 次 | 3 | 0 | A 读取 3 页，B 空闲 |
| 第 2 次 | 1 | 128 | A 读取 1 页，B 读取 128 页 |
| 第 3 次 | 0 | 0 | 图仍启动两个 kernel，两条 link 都没有 NVMe 请求 |

这里每次节点的 grid 大小都一样。对空闲批，提交和完成逻辑观察到零请求后会走空路径，旧结果槽保留的内容不属于本次执行。如需增加图能启动的批描述符数，要改变 launch 配置，例如重新捕获相应节点或使用受支持的 Graph 更新接口。 [设备端计数与 graph 回放约定](../MFlashKV/API_IOLINK.md#requests-counts-and-graph-replay) · [CUDA Graph 参数更新](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

## 用 stream 划定输入和输出的寿命

```text
同一 stream
写入输入 A → launch 图 → 读取或保存 A 的结果 → 写入输入 B → launch 同一张图
```

1. **先完成输入更新。** 将拷贝或生成请求的 kernel 排在图 launch 前。同一 stream 可以表达这个顺序。如果生产者在其他 stream，先记录 event，再让执行图的 stream 等待该 event。
2. **执行期间保留资源。** 保持描述符、计数和写源数据稳定，保留缓冲区与注册。每次执行对所用 link 有独占使用权。即使两张图的请求数组不同，只要共用同一个 link，也需要串行推进它的队列状态。
3. **先消费状态，再复用输出。** 等待对应的 finish 依赖，检查本轮有效范围内的 `IoStatus`，再消费成功读回的页。需要保留结果时，在下一轮覆盖数组之前复制或保存。收尾时，先结束 stream 对 link 的使用并清理图引用，再关闭 link 和释放缓冲区。 [批描述符寿命](../MFlashKV/API_IOLINK.md#requests-counts-and-graph-replay) · [清理规则](../MFlashKV/API_IOLINK.md#cleanup-and-diagnostics) · [CUDA Graph 与跨 stream 依赖](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

## 自测

图捕获时参数为 `d_batches`、`n = 2`、`Operation::Read`。回放前，Host 把本地变量 `n` 改成 3，同时把第二条 link 的设备端 count 改成 40。假设容量足够、两条 link 都正常，此次回放会观察到哪些变化？

<details>
<summary>参考答案</summary>

图依旧按捕获的 launch 配置处理两个批描述符。只改 Host 上的 `n` 不会更改已经实例化的节点。只要 count 更新在回放前完成，第二个批对应的 kernel 就会在 `d_batches` 指向的设备内存里读到 40，并执行这 40 条请求。图记录的操作仍是读。

</details>
