# Blackwell tcgen05 的 FP16 MMA 指令形状

**FP16 稠密 MMA 每条指令固定 K=16，2:4 结构化稀疏 MMA 固定逻辑 K=32。** 本工程的[单 CTA 整指令模型](tcgen05_shape.md)使用原生 DP16 计算单个输出元素。更长的稠密点积需要多条指令累加。

## 单条指令允许的 M×N×K

按 [NVIDIA PTX ISA 9.5 §9.7.18.2.1 表 48](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-kind-shapes) 整理，仅列 `.kind::f16` 中 A、B 均为 FP16 的组合。累加与输出可选 FP16 或 FP32，两种精度的形状相同。A、B 的逻辑尺寸分别为 M×K、K×N，输出为 M×N。表内 M 和 N 可在同一行内自由组合，范围含两端。

| 指令 | CTA 组大小 | M | N | 逻辑 K |
|---|---:|---|---|---:|
| `tcgen05.mma` | 1 | 64、128 | 8～256，步长 8 | 16 |
| `tcgen05.mma` | 2 | 128、256 | 16～256，步长 16 | 16 |
| `tcgen05.mma.sp` | 1 | 64、128 | 8～256，步长 8 | 32 |
| `tcgen05.mma.sp` | 2 | 128、256 | 16～256，步长 16 | 32 |
| `tcgen05.mma.ws` | 1 | 32、64、128 | 64、128、256 | 16 |
| `tcgen05.mma.ws.sp` | 1 | 32、64、128 | 64、128 | 32 |

- CTA 组大小为 2 时，表中给出两个 CTA 协作完成的整体形状。例如 `256×16×16` 合法，`256×8×16` 不合法。
- `.ws` 是权重驻留卷积变体，仅支持单 CTA。M=32 只出现在该变体中，稀疏形式还排除了 N=256。
- [稀疏矩阵 A](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-sparse-matrices) 沿 K 每 4 项保留 2 项。逻辑 K=32 时，每行存 16 个 FP16 值及对应的位置元数据，B 仍有 32 行。不能用这条指令直接计算任意稠密 K=32。

## 与工程模型的对应关系

| 对照场景 | 按本工程的计算粒度拆分 |
|---|---|
| 单 CTA 稠密 `64×8×16` | 沿 M 拆成 4 个 `16×8×16` 子块，每个输出执行 1 次 DP16。 |
| 同一输出块的稠密 K=32 | 串接 2 条 K=16 指令，第二条使用第一条的累加结果。 |
| 同一输出块的稠密 K=64 | 串接 4 条 K=16 指令。对照 FP32 累加时，每步都保留 FP32 的结果边界。 |

本工程的 [`evaluate_mma`](../model/fmodel/src/fmodel.cpp) 接受 M=1～16、N=1～8、K=1～64。`16×8×16` 是模型子块。整指令使用 `evaluate_tcgen05_fp16` 和 `MmaPipelineConfig::tcgen05_fp16()`。拆分和时序是本工程的实现假设，不能据此推断 B200 内部的 DP 数量或执行拍数。

做数值对照时，应分开记录 [K=16 链式累加](fp16_phase4e.md) 与 [F 路径的全 K 归约](dp8_dual_row.md)。后者在末组才形成 36 位浮点根并加 FP32 C，舍入位置不同，即使乘积相同，结果也可能不同。

[sf-tensor/tcgen05 的矩阵接口](https://github.com/sf-tensor/tcgen05/blob/master/tcgen05_model/simulator.py) 按逻辑矩阵计算并检查维度匹配，不校验 PTX 指令的 M、N 枚举。判断单条指令能否表示某个形状，应以上表为准。
