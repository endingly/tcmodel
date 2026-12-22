# 八流水 FP16 与 B200 的 MAC 口径审计

> **历史八流水口径。** 本文的“当前”对应[旧四区各两路的版本](../.history/deprecated/fp16-sm8/README.md)。现行 [Fp16Sm](cmodel_timing.md) 每区八路，M128 时合计 32 路。四个等效算力单元与独立命令上下文的区别见[前端审计](tc_scheduler.md)。

2026-12-17 · 基点 `e32dcef` 及工作树的均分尾列主线 · 架构 A `/root` · 独立 A `/root/audit_b200_mac` 只读复核通过，由架构 A 代录

**八条流水合计每拍 1,024 个稠密 FP16 乘积，达到 B200 单个 Tensor Core 的平均等效峰值，约为 SM 级峰值的四分之一。** [原目标记录](../.agent_idea/tmem-shared-mma.md#L70)与[历史设计](../.history/deprecated/docs/architecture/tensor_core_architecture.md#L34)均明确区分了两级目标。Fp16Sm 体现一套 SM 级共享存储与调度范围。该实例中只放置了一组八流水计算资源，四个分区均已计入本组。

## 统一单位与证据

按稠密 FP16 输入、FP32 累加，矩阵乘加工作量为 MNK 个等效 MAC、2MNK FLOP。1.5 GHz 仅作等频换算。MAC 统计乘积对输出的贡献，DP16 内部共享归约，没有逐乘积独立舍入的假设。参见 [NVIDIA 浮点运算计数](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/)。

| 对象 | DP16 等效数 | MAC/拍 | FLOP/拍 | 1.5 GHz 下 TFLOP/s |
|---|---:|---:|---:|---:|
| 工程一条流水 | 8 | 128 | 256 | 0.384 |
| 工程一个分区 | 16 | 256 | 512 | 0.768 |
| 工程八条流水 | 64 | 1,024 | 2,048 | 3.072 |
| B200 每个 Tensor Core 平均折算 | 64 | 1,024 | 2,048 | 3.072 |
| B200 整个 SM 参考 | 256 | 4,096 | 8,192 | 12.288 |

- [SM 调度](../.history/deprecated/fp16-sm8/model/cmodel/src/fp16_sm.cpp)有四个 StreamCore，[每个分区](../.history/deprecated/fp16-sm8/model/cmodel/src/stream_job.hpp)两路，每路每拍最多发射一个 4×2×16 批次。[阵列](../model/cmodel/src/resident_fp16.hpp#L147)每批八个点积，[乘法级](../model/cmodel/src/dp16.cpp#L100)在同一拍模拟两组各八个乘积。双行压缩表示、八拍延迟和在途批数都不再乘入吞吐。
- [NVIDIA CUDA 12.9 §18.9](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html#compute-capability-10-x)列出每个 10.x SM 有四个第五代 Tensor Core。[Cornell 教学资料](https://cvw.cac.cornell.edu/gpu-architecture/horizon-gpus-blackwell-b200/tensor_cores_fifth_gen)给出每个核心每拍 1,024 FP16 FMA。仅采用其每拍参考值，整卡不使用该页的 160 SM。
- [B200 微基准表 13、14](https://arxiv.org/pdf/2612.19167#page=23)报告原生稠密 tcgen05.mma、FP16 输入和 FP32 累加，148 SM 的实测为 2,234 TFLOP/s。[表 68](https://arxiv.org/pdf/2612.19167#page=59)以核内时钟归一，两台 B200 上为每 SM 每拍 8,157、8,166 FLOP，均接近 8,192。采用实测核内频率，避免将 NVML 报告的 1,965 MHz 与约 1,845 MHz 的执行时钟混用。这里不计结构化稀疏加倍，也不使用旧 mma.sync 路径。
- 除以四是等效吞吐折算。上述证据不提供 B200 物理乘法器实例数、内部工作频率和独立发射边界。工程资源同样按 cmodel 可同时接收的乘积数计，未做 RTL 综合、ASAP7 时序或本地 GPU 实测。

## 交叉检查与扩展约束

[当前默认数据](experiments/single_fp16/sm_columns.csv)首行 M128N256K32 有 1,048,576 次 MAC，八路满发共 1,024 拍，恰为 1,024 MAC/拍。单条 K16 的 524,288 次 MAC 用 512 个满发拍。两条指令含初始装填、同址间隔及末写确认用 1,078 拍，实得 2.918 TFLOP/s，为八流水自身峰值的 94.99%。

若改为整个 SM 的算术目标，同一条 K16 的理想用时缩至 128 拍，需要 32 条现宽流水的等效并行量。当前每条指令 A/B 物理读取 48 KiB，128 B/拍至少占 384 拍，目标 128 拍最多允许读 16 KiB，A/B 各取一次共 12 KiB。首步加载或后续累加时，C 和 D 各 128 KiB，128 拍需各 1,024 B/拍。[当前 MMA 端口](../.history/deprecated/fp16-sm8/model/cmodel/include/mma_config.hpp)每分区每方向 16 字，四分区合计各 256 B/拍。容量、端口及复用必须分别预算。直接复制四组不能保证四倍吞吐。

复跑默认模型，163 行与归档逐字节相符。逐行检查 `d_B / 4 × 16 = M × N × K` 以及 `ack_GFLOPs = 3 × M × N × K / ack`，后者按 CSV 的输出精度比较。

```bash
B=out/sm8-history
"$B/model/cmodel/sm_study" > "$B/mac-replay.csv"
cmp "$B/mac-replay.csv" docs/experiments/single_fp16/sm_columns.csv
```
