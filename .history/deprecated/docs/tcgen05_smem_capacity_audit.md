# FP16 每 SM 共享内存容量独立审计

2026-12-15 · 架构 A `/root` · 独立审计 A `/root/audit_smem_capacity`

审计范围为工作区 `16ddbd0` 上本轮 [tcgen05 容量变更](tcgen05_smem_capacity.md)，含未跟踪的双流水实现和实验程序。依据为[时序契约](cmodel_timing.md)、[功能寻址契约](fmodel.md)、[原始布局实验](tcgen05_smem.md)与[本次源码及程序指纹](experiments/tcgen05_smem_capacity/provenance.json)。

## 设计初审

**通过。** 研究配置按用户要求将每 SM 可用于 A/B 的总量设为 256 KiB。按 [NVIDIA Blackwell 调优指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#unified-shared-memory-l1-texture-cache)，B200 的 256 KiB 是 L1、纹理缓存和共享内存的合计。最大 SMEM 划分为 228 KiB，每个 CTA 还有 1 KiB 的 CUDA 预留，单 CTA 上限为 227 KiB。本轮 228 KiB 对照只模拟划分容量，未扣除 CTA 预留。

两条流水静态均分总量，地址从各自的 0 开始。这样能单独比较容量对 A/B 双驻留和交接的影响。两侧无法借用彼此的闲置空间，原有两套 32 bank 接口独立工作。跨侧 SMEM bank 竞争、动态分区、缓存和 TMA 均不在本轮范围内。TMEM 仍有独立的容量和仲裁。

## 落地复审

**通过。** [配置](../model/cmodel/src/mma_config.cpp)在分区前限制 tcgen05 顶层总容量为 256 KiB，旧 `fp16_root9()` 仍为 64 KiB。[双流水](../model/cmodel/src/dual_mma_pipeline.cpp)先校验总量能均分为两个整字分区，再为两侧各传入一半。原有自定义容量测试已按 SM 总量设置。未改变数值路径、每侧读写配额、bank 服务规则或 TMEM 容量。

- 独立探针将额度设为 0、131076、262148、262152 B。空容量、均分后不足整字对齐及超出总量的配置均被拒绝。
- 另用 K-major SW128、每侧 12 个整指令槽压测实际分配，双侧同时填充，64 拍时核验准入数量和占用，带在途任务复位后重放，错开输出反压。每个输入取 FP16 的 ±1 和 ±2，FP32 的 C 用小整数。逐元素整数点积参考、标签、退休及复位检查均通过。下表中各形状的 K 为 16，列出每侧前缀，形状后的倍数表示指令条数。

| SM 总量（B） | 流水数 | 每侧可同时驻留的指令 | 每侧实际峰值（B） |
|---:|---:|---|---:|
| 131072 | 2 | M128N32 × 2，M128N64 × 1 | 65536 |
| 196600 | 2 | M128N64 × 3 | 73728 |
| 196608 | 2 | M128N64 × 4 | 98304 |
| 233472 | 2 | M128N32 × 5，M64N48 × 1 | 116736 |
| 262144 | 2 | M128N32 × 4，M128N64 × 2 | 131072 |
| 262144 | 1 | M128N32 × 8，M128N64 × 4 | 262144 |

单流水独立验证满容量的 12 条指令及输出。探针初版用 M128N96 凑满 256 KiB 时，TMEM 按 128 列计费，提前触及列配额。改用表中的 32 列和 64 列组合后，SMEM 和 TMEM 同时达到目标上限。保留该观察，避免把列配额造成的停顿归因于 SMEM。

## 实验复算

核对[扫描脚本](../scripts/study_tcgen05_smem.py)和[原始数据](experiments/tcgen05_smem_capacity/capacity.csv)，独立调用[测量程序](../model/cmodel/examples/tcgen05_smem_study.cpp)重放全部 10 组。256 KiB 用例省略可选容量参数，128 KiB 用例还与[原先短筛](experiments/tcgen05_smem/screen.csv)的全部共有字段比对。逐侧原始计数、公共窗口、峰值、提前调度、链交接及合计吞吐均一致。独立重算的源文件、程序和数据 SHA-256 与实验指纹一致。另运行[指令切换脚本](../scripts/study_tcgen05_switch.py)的 late 策略、4 步 1R1W 用例，确认每侧正确读出分区上限 131072 B 和占用峰值 24576 B。完整回归日志 `out/smem/cap_all.log` 显示 237 项全部通过。

双 M128N256K16 均按物理升序读取，每侧 16 字/拍，每 DP 35 帧，TMEM 采用 1R1W。双方先完成 4 条，再测 4 条。按 1.5 GHz、乘加计两次操作和驻留算力口径换算，单侧每条退休贡献 1,572,864 除以窗口拍数的 GFLOP/s。

| A/B | 每侧分区 | 每侧驻留峰值 | 每侧提前调度 / 链交接次数 | 窗口拍数 | 单侧退休 GFLOP/s |
|---|---|---:|---:|---:|---:|
| k32/k32 | 全部五档 | 24 KiB | 1 / 3 | 16416 | 383.2515 |
| k128/k128 | 64 KiB、96 KiB 减 4 B | 48 KiB | 0 / 0 | 17336 | 362.9128 |
| k128/k128 | 96、114、128 KiB | 96 KiB | 1 / 3 | 17099 | 367.9429 |

对 SW128，SM 总量从 196600 B 到 196608 B 恰好跨过双驻留边界。此后继续增大容量对本负载没有额外收益。SW32 在旧容量下就能双驻留。这些结果只支持当前驻留模型和窗口，无法据此推出真实芯片的带宽、频率、面积或为其他客户端预留的空间。

从仓库根目录复现主表时可将输出放入独立目录。

```bash
python3 scripts/study_tcgen05_smem.py out/fp16_root9/build/model/cmodel/tcgen05_smem_study \
    --capacity-study --jobs 10 --out out/smem/capacity_replay
```
