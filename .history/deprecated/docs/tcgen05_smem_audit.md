# 单 CTA FP16 的 SMEM 布局与读序独立审计

2026-12-15 · 架构 A 为 `/root`，独立审计 A 为 `/root/audit_smem`。范围为相对 `16ddbd0` 的本轮[规范布局实验](tcgen05_smem.md)，含未跟踪的模型、实验程序、脚本和数据。复审依据为[功能契约](fmodel.md)、[时序契约](cmodel_timing.md)与[供给压力基线](tcgen05_pressure.md)。

## 设计初审

**通过。** 软件或编译器选择矩阵主维、存储位置和合法 swizzle，硬件按描述符解释地址。收集器还要决定请求顺序。保留原 `k_slice` 对照、固定物理升序与 B 置换的交叉实验，可以分辨在特定布局上改读序带来的增益。同一物理升序在不同布局上对应不同的逻辑顺序，跨布局差异不能全归因于 bank 冲突。

- 对照 [PTX 规范布局](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-canonical-layouts)和 [CUDA TMA 相位规则](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#swizzle-pattern-pointer-offset-computation)，本次 swizzle 模板的起点按 128 B 对齐。令 `W` 为 32、64 或 128 B，`u` 为置换前的绝对字节地址。以 `u ^ (((u >> 7) & (W/16 - 1)) << 4)` 为独立判据，可防止两端共用同一地址函数而掩盖基址相位重复计入的问题。
- [PTX 表 65](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-layout-organization-valid-comb-type-size-majorness-swizzle)对 K-major 的概述较宽。[表 67](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-layout-swizzling)及 [CuTe SM100 描述符构造](https://github.com/NVIDIA/cutlass/blob/main/include/cute/arch/mma_sm100_desc.hpp#L769-L777)支持保守选择。编码 1 的 32 B 原子仅作置换测试，不开通这条 FP16 路径。
- 按整原子收取填充。M128N256K16 的 `k128/k128` 单份 A+B 为 16+32 KiB，64 KiB SMEM 放不下两份。该组合的切换开销包含驻留限制。每侧 C/D 仍占 128 KiB，双侧合用 256 KiB TMEM。

## 实现复审

**首轮需修改，修复后通过。** 初版接受 `start=0x40000`，编码会置 bit 14。按 [PTX 表 49 编码公式](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-descriptor)及 [CuTe SM100 字段](https://github.com/NVIDIA/cutlass/blob/main/include/cute/arch/mma_sm100_desc.hpp#L99-L112)，本目标三个相对地址字段各使用 14 个有效位，单位 16 B。[修复后的实现](../model/fmodel/src/smem.cpp)已对起点、LBO、SBO 统一限幅。复测 `0x3fff0` 通过，`0x40000`、bit 14/30 等非法编码被拒绝。

- 独立枚举两种主维、四种模式、8～256 的全部 8 倍数外维、八个基址相位，共 2,048 个实例和 4,325,376 个 FP16 坐标。逐个核对描述符、绝对地址、字节容量与唯一性。另核对 16,384 个编码 1 置换字节。全部通过。工程内可复核[地址回归](../model/fmodel/test/smem_tests.cpp)。
- [控制器](../model/cmodel/src/tcgen05_controller.cpp)按整矩阵起址与内部块原点寻址，普通、提前调度与预取使用一致的 A 占用。[收集器](../model/cmodel/src/operand_collector.cpp)只对 B 的 64 字完整请求表做固定置换。枚举所有下标恰好覆盖 0～63，字地址及其返回路由一并移动。
- 独立运行 32 组双客户端混合尺寸用例，两侧先后覆盖 M64/M128、N8/24/136/248/256，含同标签、两步链、首步覆盖或加 C、错峰、反压和在途复位。以小整数精确计算逐元素核对最终 FP32，检查中间步无 D、读写守恒及分配释放。另跑 24 组预取，覆盖 1～3 个额外面板，核对命中及数值。均通过。探针位于工作区 `out/smem_audit/`，工程内保留[混合驻留和预取回归](../model/cmodel/test/tcgen05_shared_tests.cpp)。

## 实验复审

**通过。** 复核[筛选脚本](../scripts/study_tcgen05_smem.py)、[测量程序](../model/cmodel/examples/tcgen05_smem_study.cpp)和[测量窗口](../model/cmodel/examples/tcgen05_stream.hpp)。按假定 1.5 GHz、每乘加 2 FLOP 计算，单侧发射与退休吞吐分别为 `3 × products / cycles` 和 `3 × 128 × 256 × 16 × retired / cycles`。两侧各退休至少 4 条后共同起计，双方达到目标退休量后共同停止，排空仍检查结果。初始化、导出和排空不计入窗口。

核对[短筛](experiments/tcgen05_smem/screen.csv)全部 260 行与[长链](experiments/tcgen05_smem/long.csv)全部 20 行的参数覆盖、选优、计数换算、A/B 填充及单份或双份峰值、TMEM 容量与读宽上限。重算[来源记录](experiments/tcgen05_smem/provenance.json)中的源码、可执行文件与 CSV 指纹，抽取短筛和长链各 4 组独立重放，逐侧计数一致。

**反例与边界。** 35 帧、`sorted` 的短筛有 5 组规范布局并列。按容量和缺数计数选出 `k32/k32`。独立补测不做 XOR 的 K-major interleaved，结果如下。均为 16 字/拍、16 步、16 条测量窗口，吞吐为每侧 GFLOP/s。

| TMEM 端口 | 帧 | A/B | 窗口拍数 | 退休吞吐 | 缺数计数 |
|---|---:|---|---:|---:|---:|
| 1R1W | 34 | k0/k0 | 67,615 | 372.1929 | 8,248 |
| 1R1W | 35 | k0/k0 | 65,568 | 383.8126 | 60 |
| 1R1W | 35 | k0/k32 | 65,568 | 383.8126 | 58 |
| 1R1W | 35 | k32/k0 | 65,568 | 383.8126 | 48 |
| 1R1W | 35 | k32/k32 | 65,568 | 383.8126 | 46 |
| 1RW | 34 | k0/k0 | 67,608 | 372.2315 | 8,258 |
| 1RW | 35 | k0/k0 | 65,569 | 383.8067 | 60 |
| 1RW | 35 | k32/k32 | 65,569 | 383.8067 | 46 |

在构建目录按下列命令复核。原始补测输出在工作区 `out/smem_audit/k*.csv`。

```bash
for ports in 1r1w 1rw; do
  for frames in 34 35; do
    model/cmodel/tcgen05_smem_study k0 k0 sorted "$frames" "$ports" 16 16 16
  done
done
model/cmodel/tcgen05_smem_study k0 k32 sorted 35 1r1w 16 16 16
model/cmodel/tcgen05_smem_study k32 k0 sorted 35 1r1w 16 16 16
```

35 帧下 `k0/k0` 和 `k32/k32` 的退休吞吐相同。1R1W 下两者发射计数相差 64 个乘积，符合窗口边界一部分在途工作的差别。该尺寸的高吞吐无需额外 B 置换，也无需以 XOR 为前提。短筛不能证明某一布局在所有尺寸、链长和竞争负载下最优。模型尚未计入真实 TMA、地址生成和返回路由的面积与时序，不能据此判定物理成本或 B200 内部实现。

## 34 帧读宽补测复审

**通过。** [逐字读宽扫描](experiments/tcgen05_smem/widths.csv)共 72 组，覆盖两种布局、两种 TMEM 端口下的 34 帧 16～32 字，以及 35 帧 16 字。重算文件 SHA-256 为 `3040aecc14eb6f45bba3625755b1d531e7bee50c29cf7392f51322bc38cdd8de`。这份补测独立于原 20 组长链的指纹记录。交叉核对 6 组重叠数据与 8 组独立复跑的计数，均一致。另核查当前构建的 231 项 CTest 全部通过。

下表汇总 34 帧 `sorted` 的逐侧范围。读宽为本侧 A+B 合计每拍的 32 位字数，吞吐单位为 GFLOP/s。

| A/B | TMEM | 低档字数 | 低档退休 | 高档字数 | 高档退休 |
|---|---|---:|---:|---:|---:|
| k0/k0 | 1R1W | 16～19 | 372.1929 | 20～32 | 383.8126 |
| k0/k0 | 1RW | 16～19 | 372.1544～372.2315 | 20～32 | 383.8009～383.8419 |
| k32/k32 | 1R1W | 16～18 | 372.1929 | 19～32 | 383.8126～383.8536 |
| k32/k32 | 1RW | 16～18 | 372.1764 | 19～32 | 383.7950～383.8067 |

高档全部单侧发射为 383.7980～383.8126。34 帧下 `k32/k32` 进入高档所需的最小扫描读宽为 19 字（608 bit），比 `k0/k0` 少 1 字。35 帧下两者 16 字（512 bit）已到同一档。读宽同时改变收集器请求、接收及 SMEM 接入、授权和返回配额。用满配额的拍不会把剩余排队请求计入 bank 冲突。跨读宽的冲突计数需结合实际读量和缺数计数解读。没有综合或物理结果可支持在额外一帧和增宽接口之间判定面积优劣。
