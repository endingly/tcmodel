# Blackwell 的 CUDA Core 与 Tensor Core 数据类型、累加器及指令形状

本页按 **PTX ISA 9.5** 整理 Blackwell 的乘加、点积与矩阵乘累加。工程对标的 **B200 稠密 FP16 `tcgen05.mma` 每条 K=16**，FP16 和 FP32 累加具有相同形状。

各类型的公开峰值、每拍乘积数和证据范围见[Blackwell 多精度算力目标](../../../docs/blackwell_compute_targets.md)。同一输入格式经不同指令族执行时，峰值可能不同。

[目标架构](#blackwell-的目标架构) · [CC](#cc-逐线程乘加与点积) · [TC 的 tcgen05](#tc-的-tcgen05-指令) · [TC 的 warp MMA](#tc-的-warp-级指令) · [块缩放](#块缩放的附加类型约束) · [FP16 速查表](#单条指令允许的-mnk) · [工程边界](#与工程模型的对应关系)

- **CC** 指 CUDA Core 一侧的逐线程算术接口，**TC** 指 Tensor Core 相关的协作矩阵指令。计算能力写作 SM 版本。PTX 定义可见操作，不能据此确定物理执行单元、原生指令条数、吞吐或内部位宽。
- 对于 `D = A × B + C`，矩阵形状依次为 A 的 M×K、B 的 K×N、C 与 D 的 M×N。表中 **C/D** 同列表示二者类型相同，例外用 C→D 明列。形状均为一条 PTX 指令的逻辑范围，稀疏 K 按压缩前计。库级分块、整条 GEMM 的 K 和工程内部发射粒度另计。
- 表内 `8:8:256` 表示从 8 到 256，步长 8，含两端。花括号内只可取列出的值。形状与类型通过检查后，仍须满足目标架构、布局、对齐、描述符、寄存器片段与元数据约束。

## Blackwell 的目标架构

按 [NVCC 的架构分组](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)、[GPU 型号表](https://developer.nvidia.com/cuda/gpus)和 [CUDA 编程指南的 TC 输入类型表](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-tensor-core-data-types-per-compute-capability)交叉整理。五组均列出 **TF32、BF16、FP16、FP8、FP6、FP4、INT8**。指南仅在 10.0 额外列出 FP64 TC，五组均未列出 INT4 TC。普通 FP64 逐线程运算仍然可用。

| SM 版本 | 代表产品 | 低精度矩阵指令入口 | 需要区分的能力 |
|---|---|---|---|
| 10.0 | B200、GB200 | `tcgen05` 及 warp 级 MMA | 有 `tcgen05` 的 `.kind::i8`，FP64 走 warp 指令 |
| 10.3 | B300、GB300 | `tcgen05` 及 warp 级 MMA | 增加特定 FP4 稠密 K96，INT8 走 warp 指令 |
| 11.0 | Jetson T5000 | `tcgen05` 及 warp 级 MMA | 有 `tcgen05` 的 `.kind::i8`，旧 PTX 称 sm_101 |
| 12.0 | GeForce RTX 50、RTX PRO Blackwell | warp 级 MMA，含低位宽扩展 | 无 `tcgen05` |
| 12.1 | GB10（DGX Spark） | warp 级 MMA，含低位宽扩展 | 无 `tcgen05` |

架构后缀 `a` 限定具体架构，`f` 表示[同族兼容范围](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-family-specific-compatibility)。下文只取 Blackwell 的交集，`sm_100f` 覆盖 10.0、10.3，`sm_110f` 覆盖 11.0，`sm_120f` 覆盖 12.0、12.1。通用目标如 `sm_100` 不自动启用专属特性。[Hopper 的 WGMMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma)和 Rubin 的 `sm_107` 扩展均排除。

## CC 逐线程乘加与点积

CC 没有硬件规定的矩阵 tile。下表的 ×2、×4 表示同一线程内的独立分量，只有 `dp2a`、`dp4a` 把多对乘积累加到同一个标量。除末行外各组 Blackwell 均可用。

| PTX 操作 | A、B | C/D | 每线程结果 |
|---|---|---|---|
| [浮点 FMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-fma) | 同型 FP32、FP64 或 FP32×2 | 与输入同型 | 1 或 2 个 |
| [半精度 FMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#half-precision-floating-point-instructions-fma) | 同型 FP16、BF16 或其 ×2 形式 | 与输入同型 | 1 或 2 个 |
| [混合精度 FMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#mixed-precision-floating-point-instructions-fma) | FP16×FP16 或 BF16×BF16 | FP32 | 1 个 |
| [整数 mad](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-mad) | 同型 S/U16、S/U32、S/U64 | `.lo/.hi` 同型，`.wide` 仅 16→32、32→64，符号性不变 | 1 个 |
| [mad24](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-mad24) | 同型 S32 或 U32，乘法用低 24 位 | 同型 32 位 | 1 个 |
| [dp2a](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp2a) | A 两个 16 位，B 取高或低半字中的两个 8 位 | 均无符号时 U32，否则 S32 | 长度 2 的点积加 C |
| [dp4a](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a) | A、B 各四个 8 位，符号性分别选择 | 均无符号时 U32，否则 S32 | 长度 4 的点积加 C |
| [低精度四路 FMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#alternate-floating-point-instructions-fma)，仅 `sm_100a/103a` | FP8、FP6、FP4 或 UE8M0 的 ×4 形式，FP4 可紧凑或填充 | E4M3×4 或 E5M2×4 | 4 个独立结果 |

以下采用 [PTX 浮点编码](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#alternate-floating-point-data-formats)。**FP8** 包括 E4M3、E5M2，**FP6** 包括 E2M3、E3M2，**FP4** 指 E2M1。表内 **F** 指这五种编码的集合。TF32 用于矩阵乘数，FP32 作为累加器不等于 TC 支持一般 FP32×FP32。仅转换、装载、位运算或用作缩放因子的格式不自动获得乘加形状。

## TC 的 tcgen05 指令

适用于 10.0、10.3、11.0。先按 [PTX 表 48](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-kind-shapes) 取类型和逻辑 K，再按下表取同类指令的 M、N，并应用[目标限制](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-shape-target-isa-note)。累加器与输出共用 TMEM 中的 D，禁用输入 D 时省去旧值。块缩放因子有单独的类型。

| `.kind::` | A、B 元素 | 输入 D / 输出 D | 稠密 K | 稀疏 K | M、N 规则 |
|---|---|---|---|---|---|
| `f16` | FP16 × FP16 | FP16 或 FP32 | 16 | 32 | 普通或 WS |
| `f16` | BF16 × BF16 | FP32 | 16 | 32 | 普通或 WS |
| `tf32` | TF32 × TF32 | FP32 | 8 | 16 | 普通或 WS |
| `f8f6f4` | 稠密 F × F，稀疏 FP8 × FP8，其他稀疏组合见版本说明 | FP16 或 FP32 | 32 | 64 | 普通或 WS |
| `i8` | S8/U8 × S8/U8 | S32 | 32 | 64 | 整数或 WS |
| `mxf8f6f4` | F × F，块缩放 | FP32 | 32 | 64 | 块缩放 |
| `mxf4` | E2M1 × E2M1，块缩放 | FP32 | 64，另有 96 | 128 | 块缩放 |
| `mxf4nvf4` | E2M1 × E2M1，块缩放 | FP32 | 64，另有 96 | 128 | 块缩放 |

| 模式 | CTA 组 1 的 M | CTA 组 1 的 N | CTA 组 2 的 M | CTA 组 2 的 N |
|---|---|---|---|---|
| 普通，稠密和稀疏 | 64、128 | 8:8:256 | 128、256 | 16:16:256 |
| 整数，稠密和稀疏 | 64、128 | 8、16、24 及 32:16:256 | 128、256 | 32:32:256 |
| WS 稠密 | 32、64、128 | 64、128、256 | 不支持 | 不支持 |
| WS 稀疏 | 32、64、128 | 64、128 | 不支持 | 不支持 |
| 块缩放，稠密 K32 或 K64 | 128 | 8:8:256 | 128、256 | 16:16:256 |
| 块缩放，稀疏或稠密 K96 | 128 | 8:8:256 | 256 | 16:16:256 |

以 **B200 单 CTA、稠密、非 WS、M128N256** 为例，同一个输出块在 TF32 下每条覆盖 K8，FP16/BF16 覆盖 K16，`i8`、`f8f6f4`、`mxf8f6f4` 覆盖 K32，`mxf4`、`mxf4nvf4` 覆盖 K64。若改成 M64N256，三种块缩放指令全部排除。若改成 M128N40，整数指令排除。可见只按元素位宽选 K 会遗漏 M、N 的限制。

- [普通指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma)和[稀疏指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-sp)的 `i8` 仅限 `sm_100a`、`sm_110a`。稀疏 `mxf4` 与 `mxf4nvf4` 限 `sm_100a/103a/110a`。稠密 K96 在 Blackwell 仅限 `sm_103a`，不能推出稀疏 K192。表 48 中仅供 `sm_107f` 的更大 K、`ti16` 与 UE5M3 均不纳入。
- [WS](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-ws) 和 [WS 稀疏](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-ws-sp) 只有单 CTA。整数目标限制仍生效。所有块缩放行均无 WS。
- [描述符](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-descriptors)分别编码 A、B。[NVIDIA CuTe 的 `MmaF16BF16Op`](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_tcgen05.html)列出两种同型配对。PTX 表 48 在 FP32 累加行合列 FP16、BF16，本表不据此承诺混合 FP16×BF16 可执行。
- 对非缩放 `f8f6f4`，PTX 9.5 表 48 在合并的类型栏注明 K=64 仅 E4M3/E5M2，同时还列有其他架构的稠密 K64。[PTX 9.0 表](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#tcgen05-kind-shapes)的稀疏 K64 明列五种输入。两版交集为 FP8×FP8，FP6/FP4 稀疏组合保留版本差异标记，待目标验证。该注记不在 `mxf8f6f4` 行。
- [稀疏 A](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-sparse-matrices)存 M×(K/2) 个值及元数据，B 仍为 K×N。TF32 采用 1:2，`mxf4` 和 `mxf4nvf4` 在 Blackwell 使用 v0 成对 4:8，其余上述类型为 2:4。

## TC 的 warp 级指令

### mma.sync 与 mma.sp

按 [稠密 mma](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) 与 [稀疏 mma](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-sparse-mma) 的指令语法整理。以下通用形状与 `tcgen05` 的 CTA 组无关。`16×8×{8,16}` 代表两种独立形状。横线表示该接口没有列出对应形式。

| A、B | C/D | 稠密 M×N×K | 稀疏 M×N×K |
|---|---|---|---|
| FP16 × FP16 | FP16 或 FP32 | 16×8×{8,16} | 16×8×{16,32} |
| FP16 × FP16 | FP16→FP16、FP16→FP32、FP32→FP32 | 8×8×4 | — |
| BF16 × BF16 | FP32 | 16×8×{8,16} | 16×8×{16,32} |
| TF32 × TF32 | FP32 | 16×8×{4,8} | 16×8×{8,16} |
| FP8 × FP8 | FP32 | 16×8×{16,32} | 16×8×64 |
| FP8 × FP8 | FP16 | 16×8×{16,32} | 见 12.x 扩展 |
| S8/U8 × S8/U8 | S32 | 8×8×16、16×8×{16,32} | 16×8×{32,64} |
| FP64 × FP64 | FP64 | 8×8×4、16×8×{4,8,16} | — |
| S4/U4 × S4/U4，兼容语法 | S32 | 8×8×32、16×8×{32,64} | 16×8×{64,128} |
| B1 × B1，AND/XOR 后 popcount | S32 | 8×8×128、16×8×{128,256} | — |

FP8 的 E4M3/E5M2 及整数的符号性可分别为 A、B 选择。FP64 行以 10.0 为原生 TC 对标范围。INT4 和 B1 保留为兼容指令对照，不能据此给 Blackwell 增列原生 INT4 或二值 TC 峰值。B1 的运算语义也不同于整数乘法。

**12.x 扩展** 使用 `sm_120f` 族或对应的专属目标。下列稀疏形式用 `mma.sp::ordered_metadata`，其中稀疏 `mxf4`、`mxf4nvf4` 需要 `sm_120a` 或 `sm_121a`。

| `.kind::` | A、B | C/D | 稠密 M×N×K | 稀疏 M×N×K |
|---|---|---|---|---|
| `f8f6f4` | F × F | FP16 或 FP32 | 16×8×32 | 16×8×64 |
| `mxf8f6f4` | F × F | FP32 | 16×8×32 | 16×8×64 |
| `mxf4` | E2M1 × E2M1 | FP32 | 16×8×64 | 16×8×128 |
| `mxf4nvf4` | E2M1 × E2M1 | FP32 | 16×8×64 | 16×8×128 |

**稀疏 FP8 K32 的文档差异。** PTX 9.5 的稀疏目标说明提到 sm_120 的 K32，但语法段给出 K64。用 CUDA 13.5 的 `ptxas` V13.5.79 对 `sm_100a/103a/110a/120a/121a` 做汇编检查，E4M3×E5M2 的 K32 在五个目标上均被拒绝，表中暂不收录。K64 配 FP32 均通过，配 FP16 和有序元数据只在两个 12.x 目标通过。此检查不执行 GPU 内核，也不能验证运行时寄存器中的 `tcgen05` 描述符。

可用 `ptxas -arch=sm_120a check.ptx -o check.cubin` 复核下面的 K64 正例。对照时把 K 改成 32，同时将 A、B 各缩为两个寄存器。切换架构时同步修改 `.target` 与命令行。

```ptx
.version 9.5
.target sm_120a
.address_size 64
.visible .entry test() {
    .reg .b32 %r<64>;
    mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.e4m3.e5m2.f32
        {%r0,%r1,%r2,%r3}, {%r0,%r1,%r2,%r3}, {%r0,%r1,%r2,%r3},
        {%r0,%r1,%r2,%r3}, %r30, 0;
    ret;
}
```

### wmma.mma

[PTX WMMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-wmma-mma) 给出另一组 warp 协作形状，均为稠密。这里按 PTX 接口整理，具体语言绑定可能只暴露子集。FP64、INT4 和 B1 沿用上面的硬件能力边界。

| A、B | C→D | M×N×K |
|---|---|---|
| FP16 × FP16 | C、D 各自选 FP16 或 FP32 | 16×16×16、8×32×16、32×8×16 |
| BF16 × BF16 | FP32→FP32 | 16×16×16、8×32×16、32×8×16 |
| 同为 S8 或同为 U8 | S32→S32 | 16×16×16、8×32×16、32×8×16 |
| TF32 × TF32 | FP32→FP32 | 16×16×8 |
| FP64 × FP64 | FP64→FP64 | 8×8×4 |
| 同为 S4 或同为 U4 | S32→S32 | 8×8×32 |
| B1 × B1，AND/XOR 后 popcount | S32→S32 | 8×8×128 |

## 块缩放的附加类型约束

相同 E2M1 输入可出现在多个 `.kind` 中。比如 B200 的非缩放 `f8f6f4` 稠密 K32 可配 FP16 或 FP32 累加，`mxf4` 稠密 K64 需要缩放且仅配 FP32。选择形状时还要确定[tcgen05 缩放格式](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-scale-valid-comb-detail)、[因子矩阵大小](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-scale-valid-comb)和 [warp MMA 缩放向量](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#mma-scaling-kind-type-valid-combination)。

| `.kind::` | A/B 缩放因子类型 | tcgen05 分块修饰符 | 12.x warp MMA 的 `.scale_vec::` |
|---|---|---|---|
| `mxf8f6f4` | UE8M0 | `.block32` | 1X |
| `mxf4` | UE8M0 | `.block32` | 2X |
| `mxf4nvf4` | UE8M0 | `.block32` 或 `.block16` | 2X 或 4X |
| `mxf4nvf4` | UE4M3 | `.block32` 或 `.block16` | 4X |

`tcgen05` 的 `.block16/.block32` 面向 `sm_100f/110f` 族，旧 `.scale_vec::1X/2X/4X` 拼写限 `sm_100a`。以稠密 K96 为例，`.block32` 下 A、B 的缩放矩阵分别为 M×3、3×N，`.block16` 下为 M×6、6×N。缩放因子不占用 C/D 的类型字段。

## 单条指令允许的 M×N×K

此处仅针对 **Blackwell 的 FP16 tcgen05**。按 [NVIDIA PTX ISA 9.5 §9.7.18.2.1 表 48](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-kind-shapes) 整理，仅列 `.kind::f16` 中 A、B 均为 FP16 的组合。累加与输出可选 FP16 或 FP32，两种精度的形状相同。A、B 的逻辑尺寸分别为 M×K、K×N，输出为 M×N。表内 M 和 N 可在同一行内自由组合，范围含两端。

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

当前[功能模型](../../../docs/fmodel.md)的 `evaluate_fp16_sm` 和[周期模型](../../../docs/cmodel_timing.md)的共同执行范围为单 CTA、稠密 FP16 SS、FP32 累加，M 为 64 或 128，N 为 8:8:256，单指令 K16。描述符可译码的范围更大。单流水每批 4×2×16，对应 8 个 DP16。以 64×8×16 为例，共有 64 个这样的批次，分派到几条流水由工程调度决定。`16×8×16` 是合法的 warp 级 `mma.sync`，不在 `tcgen05.mma` 的整指令形状内。

### 历史模型对照

以下沿用[旧单 CTA 模型](tcgen05_shape.md)的拆法，供复现实验。

| 对照场景 | 按旧模型的计算粒度拆分 |
|---|---|
| 单 CTA 稠密 `64×8×16` | 沿 M 拆成 4 个 `16×8×16` 子块，每个输出执行 1 次 DP16。 |
| 同一输出块的稠密 K=32 | 串接 2 条 K=16 指令，第二条使用第一条的累加结果。 |
| 同一输出块的稠密 K=64 | 串接 4 条 K=16 指令。对照 FP32 累加时，每步都保留 FP32 的结果边界。 |

旧模型的 [`evaluate_mma`](../model/fmodel/src/fmodel.cpp) 接受 M=1～16、N=1～8、K=1～64。`16×8×16` 是模型子块。整指令使用 `evaluate_tcgen05_fp16` 和 `MmaPipelineConfig::tcgen05_fp16()`。拆分和时序是本工程的实现假设，不能据此推断 B200 内部的 DP 数量或执行拍数。

做数值对照时，应分开记录 [K=16 链式累加](fp16_phase4e.md) 与 [F 路径的全 K 归约](dp8_dual_row.md)。后者在末组才形成 36 位浮点根并加 FP32 C，舍入位置不同，即使乘积相同，结果也可能不同。

[sf-tensor/tcgen05 的矩阵接口](https://github.com/sf-tensor/tcgen05/blob/master/tcgen05_model/simulator.py) 按逻辑矩阵计算并检查维度匹配，不校验 PTX 指令的 M、N 枚举。判断单条指令能否表示某个形状，应按指令族查阅对应的 PTX 表。
