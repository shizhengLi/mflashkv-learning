# 08 · Linux target 如何交付 NVMe 队列

[上一篇·IoLink 与 IoBatch](07-iolink-and-iobatch.md) · [返回目录](../README.md#博客目录) · [下一篇·本地 NVMe 读写](09-local-read-write.md)

第 06 篇的 GPU kernel 可以写 SQ、敲 doorbell 和读 CQ。这些地址最初来自哪里？本篇跟踪 Linux target 从识别 PCIe 设备到交出本地 link 的全过程，着重读默认的 DRAM 暂存路径。

## 控制面先接手 SSD

`mflashkv_target.ko` 在 SSD 所在主机运行。模块独占接管选定的 NVMe 控制器，并通过 `/dev/mflashkv_target` 提供管理接口。当该控制器由 target 管理时，Linux 原生 NVMe 驱动不再经由它提供常规块设备访问。这样 target 可以自行配置控制器与队列，并决定哪些资源交给 initiator，也就是发起 I/O 的一端。 [上游运行说明](../MFlashKV/README.md#ssd-access-while-the-target-module-is-active)

沿着 `target_init → nvme_start` 走，源码做了三组工作。 [target 实现](../MFlashKV/target/mflashkv_target.c)

1. **定位设备并检查能力。** 根据 BDF 找到 PCIe 设备。BDF 是 PCI 地址，形如 `0000:03:00.0`，包含域、总线、设备和功能号。target 启用设备内存、占用并映射 BAR0、读取控制器能力，检查页面大小、队列深度和命令集等条件。BAR 是 PCI 设备寄存器等资源对主机呈现的地址窗口。
2. **建立管理队列并识别 SSD。** target 停止控制器，给管理 SQ/CQ 准备 DMA 内存，设置管理队列寄存器，再使控制器进入就绪状态。随后用管理命令读取控制器序列号、namespace 1 的逻辑块格式与容量，并检查可用 I/O 队列数量。
3. **为每个 QID 建立 I/O 队列。** DRAM 路径先分配队列内存和暂存槽。`create_io_queues` 用管理队列先发送 Create I/O CQ，再发送 Create I/O SQ，并让 SQ 关联该 CQ。程序运行中，管理命令与 GPU 发出的数据读写分属不同队列。

`admin_submit` 是这条控制路径中的同步操作。它在 CPU 上填管理 SQ 和写 doorbell，等到管理 CQ 出现匹配 CID 的完成。队列交给本地 GPU 后，普通读写由 GPU 在对应 I/O 队列上推进。管理队列的存在解释了 CPU 参与初始化与 GPU 驱动逐请求 I/O 可以同时成立。

## 一对深度为 256 的队列长什么样

DRAM 路径下，每个 QID 拥有一段队列内存和一组暂存槽。控制器接受队列区域对应的 DMA 地址。GPU 看到同一批资源在 CUDA 侧的映射地址。用深度 256 计算各部分逻辑大小。 [`nvme_start` 与 `alloc_dram`](../MFlashKV/target/mflashkv_target.c)

| 部分 | 大小 | 地址怎样使用 |
| --- | --- | --- |
| SQ | `256 × 64 B = 16 KiB` | GPU 在映射里写命令，SSD 经 DMA 地址取命令 |
| CQ | `256 × 16 B = 4 KiB` | SSD 写完成，GPU 从映射里读取 |
| 暂存数据 | `256 × 4 KiB = 1 MiB` | 槽位的 SSD DMA 地址进入 I/O 命令，GPU 按槽位定位暂存数据 |
| SQ/CQ doorbell | 两个 32 位寄存器，按 PCI BAR 页映射 | GPU 写入当前 SQ tail 或 CQ head |

队列区域按 SQ 后接 CQ 排布，逻辑长度为 20 KiB。数据区域可以按多个内核内存块分配。target 对各块建立 SSD DMA 映射，并导出逐槽的 `data_dma[]`，所以命令不用假定所有槽位的 SSD DMA 地址都落在同一段连续范围内。用户态映射按顺序拼接这些页，在 CUDA 侧仍可以用 `data.addr + i × 4096` 定位逻辑槽位 `i`。这里算的是区域的有效长度，底层分配还有自己的对齐和粒度。 [DRAM 分配与导出](../MFlashKV/target/mflashkv_target.c) · [本地数据映射](../MFlashKV/target/transport_local.h) · [设备端槽位寻址](../MFlashKV/src/cuda/local.cuh)

doorbell 来自控制器寄存器。驱动根据控制器报告的 stride 和 QID 定位两个寄存器，并以非缓存方式映射相应的 BAR 页。返回给用户态的 `sqdb.addr` 和 `cqdb.addr` 是映射内偏移。整个 BAR 页的范围可能覆盖相邻 QID 的寄存器，因此这个接口面向受信任的 initiator，管理调用检查 `CAP_SYS_RAWIO`。 [`local_sqdb`、`local_mmap`](../MFlashKV/target/transport_local.h) · [target 配置](../MFlashKV/target/README.md#cuda--local)

## 查询、认领和映射是三步

打开本地 link 的过程连接了用户态 CUDA 库和内核模块。 [用户态连接实现](../MFlashKV/src/cuda/local_host.cc) · [本地 UAPI](../MFlashKV/include/mflashkv/local_uapi.h)

| 操作 | 内核提供什么 | 用户态做什么 |
| --- | --- | --- |
| `MFLASHKV_LOCAL_QUERY` | QID、队列深度、namespace 范围等几何信息，HBM 路径还给出拥有者的 GPU UUID | 导入并校验参数，检查本次选的块范围与 GPU 能力 |
| `MFLASHKV_LOCAL_CLAIM` | 把一个可用 QID 绑定到该打开的文件，返回当前暂存槽地址和门铃偏移 | 收下实际使用的端点信息 |
| `mmap` 与 CUDA 注册 | 通过预定义文件偏移选择 doorbell、队列或数据区域 | 用 `cudaHostRegister` 注册映射，再通过 `cudaHostGetDevicePointer` 取得设备指针 |

前两步分开，让调用方能在消耗 QID 前发现配置问题。映射完成后，用户态把队列指针、地址范围和初始状态写入设备端 `DeviceLink`。第 06 篇里 batch 引用的 `link.device` 就指向它。看 HBM 路径时，doorbell 仍来自 BAR，队列和槽由 HBM helper 提供，CUDA 侧通过 IPC 导入。GPU UUID 和写入顺序能力在认领前校验。 [本地连接及 HBM 分支](../MFlashKV/src/cuda/local_host.cc) · [设备端 link 布局](../MFlashKV/include/mflashkv/cuda_link.hpp)

## 关闭 link 后，target 还要停住 SSD

本地 `close_link` 等待 GPU 使用结束，注销 CUDA 映射，解除用户态映射并关闭 target 文件。映射本身也持有文件引用。最后一个文件引用释放时，内核清除 local claim，并把 QID 标记为已退役。下次连接从重新初始化后的队列开始，GPU 和控制器才能从一致的 head、tail 与 Phase Tag 推进。 [用户态关闭](../MFlashKV/src/cuda/local_host.cc) · [内核 `target_release`](../MFlashKV/target/mflashkv_target.c)

target 的 STOP 在仍有本地认领时返回 `-EBUSY`。能继续时，它会先停住控制器并确认待完成的 PCI 事务，再解除 DMA 映射、回收队列和暂存内存。如果设备尚不能安全停止，代码会保留仍可能被硬件访问的资源。释放顺序的依据很直接，设备只要还可能按照旧 DMA 地址访问内存，那块内存就必须继续有效。 [`target_stop`](../MFlashKV/target/mflashkv_target.c) · [关闭约定](../MFlashKV/API_IOLINK.md#cleanup-and-diagnostics)

## 自测

GPU 已经结束了本批读取，应用直接调用了 `close(fd)`，但没有解除队列 `mmap`。从源码看，为什么此时 target 的 STOP 仍可能返回 `-EBUSY`？内核在哪一步才清除 local claim？

<details>
<summary>参考答案</summary>

活着的 VMA，即进程的虚拟内存映射区域，仍然持有原文件的引用。关闭用户态文件描述符后，映射还在，最后一个文件引用尚未释放。`target_release` 还没运行，所以 `local_claimed` 仍可能为真，STOP 会拒绝停住控制器。关闭链路应先结束 GPU 对映射的使用，再注销 CUDA 注册并解除映射，最后关闭文件。

</details>
