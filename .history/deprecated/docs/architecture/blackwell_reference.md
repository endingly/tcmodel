# Blackwell B200 参考规格与阅读索引

2026-12-15 · 数据中心 B200，计算能力 10.0，SM100 · 研究范围为单 GPU 和单 SM

先确定对标对象，再分配资源。**本工程的一条 FP16 流水线是 8 个 DP16 组成的计算阵列。它的 384 GFLOP/s 峰值只表示工程配置下的算术上限。** 比较 B200 时，优先用同精度、同稀疏度的每 SM 每拍操作数，再分别换算频率。

| 想回答的问题 | 阅读位置 |
|---|---|
| 一块 GPU 需要多少计算和数据供给能力 | [整卡架构](gpgpu_architecture.md) |
| 一个 SM 内有哪些资源和共享关系 | [SM 架构](sm_architecture.md) |
| 数据放在哪，何时分配和释放 | [存储层次](memory_hierarchy.md) |
| 一条 MMA 如何执行，哪些部分已建模 | [Tensor Core 架构](tensor_core_architecture.md) |
| 算力扩展后，哪个接口会先饱和 | [带宽预算](bandwidth_budget.md) |
| 指令能否同时驻留，下一轮验证什么 | [资源预算](resource_budget.md) |

## 证据和决策分开记录

| 标签 | 含义 | 使用条件 |
|---|---|---|
| Published | 公开规格 | 注明产品、作用域与原始文档。不同 SKU 的数据各自保留 |
| Derived | 算术推导 | 明列输入、单位和适用前提。输入变更时重算 |
| Assumed | 工程假设 | 说明采用理由、适用配置和替代值 |
| Experimental | 实验候选或观测 | 记录模型、配置、计时边界和结果位置 |

“冻结参考”只固定比较基准。工程默认值以[配置工厂](../../model/cmodel/src/mma_config.cpp)为准。文档中新增的系统方案和超出已有实验证据的外推均**待独立 A 审计**。既有实验的审计结论只覆盖其原始范围。

## B200 规格表

以下为 Published，另标 Derived 的格子含单位换算。容量按 KiB = 1024 B，速率按 GB/s = 10⁹ B/s。厂商标称的 GB、TB 保留原单位。

| 作用域 | 参考值 | 来源及边界 |
|---|---|---|
| GPU | 两颗计算裸片，片间互连标称 10 TB/s | [Blackwell 架构概述](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)及[技术简报](https://resources.nvidia.com/en-us-blackwell-architecture)，不据此推断片内拓扑 |
| HGX B200 中完整 GPU | 148 个启用 SM | [NVIDIA MLOPart 示例](https://developer.nvidia.com/blog/?p=110639)，未开启分区。其他产品需重新核对 |
| SM 并发上限 | 64 warp、32 CTA、每 warp 32 线程，Derived 为 2048 线程 | [Blackwell 调优指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)、[CUDA 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)。三种限制同时生效 |
| SM 寄存器 | 65,536 个 32 bit 寄存器，Derived 为 256 KiB。每线程最多 255 个 | [寄存器和驻留上限](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy) |
| SM 统一存储 | L1、纹理与共享内存合计 256 KiB。SMEM 最大 228 KiB，单 CTA 最多 227 KiB | [统一缓存划分](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#unified-shared-memory-l1-texture-cache)，CUDA 每 CTA 保留 1 KiB |
| SM Tensor Memory | 每 SM 256 KiB。SM100 的 CTA 可见 128 行 × 512 列 × 32 bit | [CUTLASS 代际对比](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/rubin_support.html)、[PTX ISA §9.7.18.1](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)。按 CTA 可见的地址范围不能乘以 CTA 数 |
| CTA cluster | 可移植上限 8 CTA，B200 显式选择时可达 16 CTA | [线程块集群](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#thread-block-clusters)。实际数量取决于资源占用 |
| 稠密 FP16 MMA | 单 CTA、非权重驻留模式，M 为 64 或 128，N 为 8～256 的 8 倍数，K 为 16 | [PTX ISA 表 48](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-kind-shapes)。其他模式见[形状表](../tcgen05_fp16_shapes.md) |

## 遇到资料差异时如何取值

- 指令合法性和可见行为查 PTX。分配、预留及启动限制查 CUDA。产品峰值查相应平台规格及脚注。软件库和公开研究可以补充交叉检查。
- [调优指南 §1.4.2](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#memory-system)把 126 MB L2 写在 GB200 名下。这里保留 B200 的 L2 容量待核查，不从相邻产品直接移植。
- 256 KiB 全部给 SMEM 是本工程的研究假设。B200 对照用 228 KiB，再单列 CUDA 预留。配置变更记录见[容量实验](../tcgen05_smem_capacity.md)。
- 更新参考值时同时记录 SKU、来源版本、旧值和新值，并复算两份预算。旧实验继续按原指纹解释。
