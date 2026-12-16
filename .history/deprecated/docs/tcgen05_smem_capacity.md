# 单 SM 的 FP16 共享内存容量

2026-12-15 · [原始数据](experiments/tcgen05_smem_capacity/capacity.csv) · [源码与结果指纹](experiments/tcgen05_smem_capacity/provenance.json) · [独立审计](tcgen05_smem_capacity_audit.md)

**整指令研究配置默认每 SM 256 KiB SMEM，双流水各 128 KiB。** 在本轮双 M128N256K16 测试中，K128 布局可以同时驻留本步和下一步的 A/B。K32 已经能双驻留，扩容不改变其计时结果。

## 研究预算与 B200 口径

[NVIDIA Blackwell 调优指南 §1.4.2.3](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#unified-shared-memory-l1-texture-cache)给出的 B200 每 SM 统一 L1、纹理缓存和共享内存总容量为 256 KiB。可划给 SMEM 的最大容量为 228 KiB。CUDA 为每个线程块保留 1 KiB，[单线程块上限](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)为 227 KiB。

| 模型配置 | 每 SM 的 SMEM | 双流水每侧 | 适用范围 |
|---|---:|---:|---|
| 研究默认值 | 256 KiB | 128 KiB | 按指定预算，全部容量可用于 A/B |
| B200 最大划分量对照 | 228 KiB | 114 KiB | 比较 SM 级容量，未模拟 CUDA 预留、单 CTA 限额或缓存 |
| 旧双流水 | 128 KiB | 64 KiB | 重放[原布局实验](tcgen05_smem.md) |

[配置工厂](../model/cmodel/src/mma_config.cpp)仅调整 `tcgen05_fp16()`。顶层 `shared.capacity` 按字节传入，超过 256 KiB 会被拒绝。单流水使用全部预算。重放旧单流水时应显式传 65,536 B。[双流水](../model/cmodel/src/dual_mma_pipeline.cpp)在构造时检查总量为 8 B 的正整数倍，再将容量均分给两份原有的 BankedMemory。原先手工设置每侧容量的调用方需要改传两侧之和。可通过 `smem_bytes_per_client()` 查询分区容量。

每侧仍独立分配、独立寻址和仲裁，局部地址从零开始。分区间不借用空间，也未引入跨流水 SMEM bank 竞争。每侧 32 bank、读写配额、时延和队列均沿用输入配置。SMEM 容量与 TMEM 策略互相独立。本实验两侧共享原有的 256 KiB TMEM，每侧最多 128 KiB。其他流水配置的默认容量、数值语义、RTL 均未变。

## 双驻留边界

两侧同步启动，每侧 8 个 DP16、每 DP 35 帧、6 个内部块上下文、2 个整指令槽。A/B 均为 K-major，以物理地址升序读取，每侧 16 个 32 位字/拍。TMEM 用 1R1W。每链 4 步，双方各预热 4 条后共同计时 4 条，再排空并核对结果和资源守恒。按 1.5 GHz、乘加计 2 FLOP 换算单侧退休吞吐。A/B 驻留装载、C 初始化、收齐 D 写确认后的校验快照不计拍。

| 布局 | 每 SM 容量 | 每侧 A/B 峰值 | 每侧提前调度 / 同链交接次数 | 窗口周期 | 单侧 GFLOP/s |
|---|---:|---:|---:|---:|---:|
| K32 | 全部五档 | 24 KiB | 1 / 3 | 16,416 | 383.2515 |
| K128 | 128 KiB | 48 KiB | 0 / 0 | 17,336 | 362.9128 |
| K128 | 192 KiB 减 8 B | 48 KiB | 0 / 0 | 17,336 | 362.9128 |
| K128 | 192 KiB | 96 KiB | 1 / 3 | 17,099 | 367.9429 |
| K128 | 228 KiB | 96 KiB | 1 / 3 | 17,099 | 367.9429 |
| K128 | 256 KiB | 96 KiB | 1 / 3 | 17,099 | 367.9429 |

K128 预留完整布局原子，每份 A 占 16 KiB，B 占 32 KiB。每侧恰好 96 KiB 时能双驻留，每侧少一个 32 位字时失去重叠。扩容恢复提前调度和同链交接，窗口缩短 237 拍。K128 仍有 1,417 次广播根缺数，K32 为 46 次，容量不能解释全部差距。228 与 256 KiB 的相同结果只适用于本次指令槽数、布局和工作负载。

## 复现

在仓库根目录使用已有 Release 构建目录。以下输出写入临时目录，保留历史数据。

```bash
cmake --build out/fp16_root9/build -j10
ctest --test-dir out/fp16_root9/build -j8 --output-on-failure
python3 scripts/study_tcgen05_smem.py out/fp16_root9/build/model/cmodel/tcgen05_smem_study \
    --capacity-study --jobs 10 --out out/smem/capacity
```

[驱动](../model/cmodel/examples/tcgen05_smem_study.cpp)最后一个可选位置参数为每 SM 字节数，缺省取研究配置。CSV 的 `smem_bytes` 和 `partition_bytes` 分别表示总量和每侧上限。[脚本](../scripts/study_tcgen05_smem.py)的普通布局扫描可以加 `--smem-kib 128`、`--smem-kib 228` 或 `--smem-kib 256`，与十组边界实验选项 `--capacity-study` 互斥。

完整 Release 回归通过 237 项，含整除、地址上界、恰好可驻留、每侧少一个字、预取复位和混合指令测试。另以旧双流水预算重放 legacy、K32、K128 和 MN128/MN64 四组历史短筛，原始列均一致。未重跑完整布局扫描或跨形状性能验证。
