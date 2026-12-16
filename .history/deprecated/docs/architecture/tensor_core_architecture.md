# Tensor Core 的指令、计算路径与峰值

[参考规格与索引](blackwell_reference.md) · [SM 架构](sm_architecture.md) · [带宽预算](bandwidth_budget.md)

## 对外可见的语义

Published，[PTX ISA 表 48](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-kind-shapes)给出 `tcgen05.mma.kind::f16` 的合法组合。工程覆盖单 CTA、稠密、非 `.ws`、A/B 为 FP16、累加与输出为 FP32 的子集。M 取 64 或 128，N 从 8 到 256、步长 8，K 固定为 16，共 64 种形状。更长的 K 通过多次 K16 累加表达。双 CTA、稀疏、权重驻留及 FP16 累加的范围另见[形状对照](../tcgen05_fp16_shapes.md)。

[功能模型](../fmodel.md)独立计算结构结果与精确参考。结构路径精确归约 16 个乘积，先舍入到 36 位浮点根，再加入 FP32 C 并写回 FP32。精确参考将 C 一起纳入精确求和，用于量化舍入误差。该舍入点是工程选择。尚无依据声明与 B200 逐位一致。

## 一条指令如何执行

1. [控制器](../../model/cmodel/src/tcgen05_controller.cpp)检查形状、依赖、SMEM 和 TMEM。接受整条指令后，内部按 M16N8K16 块派发。M128N256K16 含 256 个内部块。
2. [收集器](../../model/cmodel/src/operand_collector.cpp)按 8×8 输出面板读 A/B，向 4 行、2 列广播。一个内部块有两个面板。M16N8K16 只出现在内部调度中。
3. [原生 DP16](../../model/cmodel/src/dp_pipeline.cpp)每次接收 16 对 FP16 操作数。工程采用 85 位定点行、延迟进位传播和固定 CPA。一次 4×2 满发形成 8 个点积。
4. [根表与最终化](../root9_tmem.md)按 DP 固定归属，每个 bank 深 9。根与 C 配对，经过最终化和 FP32 加法，提交 D，等待写确认。
5. 对同一累加链，下一步复用原分配。开启分段交接后，满足依赖的段可提前开始。末步结果按[时序契约](../cmodel_timing.md)返回。

## 工程默认值和实验点

| 参数 | tcgen05_fp16() 工厂 | 512 bit 研究点 |
|---|---|---|
| 每条流水的 DP 数、根槽 | 8、72 | 相同 |
| 内部块上下文、整指令槽 | 7、7 | 6、2 |
| 本地帧数 | 34/DP | 35/DP |
| A/B 布局与请求顺序 | K 分片，物理升序 | K-major，交错或 SW32，物理升序 |
| 每侧 A/B 读配额 | 32 字/拍 | 16 字/拍 |
| 提前调度、分段交接、延后交接 | 关闭 | 三者开启 |
| SMEM 总容量 | 256 KiB/SM | 历史长链 128 KiB/SM，新容量实验分别对照 |
| TMEM | 单流水可用 256 KiB | 双流水共享 256 KiB，各限 128 KiB |

默认配置见[字段定义](../../model/cmodel/include/mma_config.hpp)和[工厂](../../model/cmodel/src/mma_config.cpp)。实验设置见[双流水驱动](../../model/cmodel/examples/tcgen05_smem_study.cpp)。独立配置的默认值不能拼接成已测量的组合。

## 等频对标如何计算

Derived，按稠密 FP16、乘加计 2 FLOP、每个 DP16 每拍接收一次点积。工程峰值为 `8 × 16 × 2 = 256 FLOP/拍`。1.5 GHz 是统一换算频率。

| 对象 | FLOP/拍 | 1.5 GHz 下的换算值 | 证据 |
|---|---:|---:|---|
| 一条工程流水 | 256 | 384 GFLOP/s | 由阵列推导 |
| 两条工程流水 | 512 | 768 GFLOP/s | 算术上限，已有[双流水实验](../tcgen05_shared.md) |
| 四条工程流水 | 1,024 | 1.536 TFLOP/s | 线性外推，未计共享冲突 |
| B200 每 SM 参考 | 8,192 | 12.288 TFLOP/s | Assumed，采用下述二级资料做等频比较 |
| B200 按四等份折算 | 2,048 | 3.072 TFLOP/s | Derived，算术均分，物理发射边界未确认 |

[Cornell 的第五代 Tensor Core 教学资料](https://cvw.cac.cornell.edu/gpu-architecture/horizon-gpus-blackwell-b200/tensor_cores_fifth_gen)给出每 SM 4,096 次稠密 FP16 FMA/拍。这里仅采用每拍参考值。该页使用的整卡 160 SM 与 [NVIDIA 的 HGX B200 148 SM 示例](https://developer.nvidia.com/blog/?p=110639)有差异，整卡规格以对应产品为准。此参照没有解决累加精度、指令变体及频率差异，仍需同指令实测。

**按这一参照，四条现有工程流水合计达到每 SM 目标的 1/8。** 若完全依赖等宽 DP16，算术等效需求为 256 个 DP16/SM。这个数字只表达工作量，不规定复制 32 条流水。应联动评估面板复用、数据通路宽度和 C/D 更新频率。

复核目标时，固定 GPU SKU、SM 数、实际时钟和功耗模式，使用单 CTA 稠密 FP16 输入、FP32 累加分别跑独立流与依赖链。记录指令形状、有效 SM 数、每 SM 周期与完成次数，按 `Σ(2MNK) / Σ活跃 SM 周期` 报告，同时给出含空闲 SM 的整卡结果。保留启动、排空、TMA 与结果导出边界。
