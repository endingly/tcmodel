# 多精度稠密 MMA 的单输出数值契约

[数值原理索引](math/README.md) · [输入格式](math/representation/formats.md) · [块缩放](math/scaling/contract.md) · [验证口径](math/verification.md)

[公开接口](../model/fmodel/include/tensor_core/dp16/tc_dot.hpp) · [实现](../model/fmodel/src/tensor_core/dp16/tc_dot.cpp) · [FP16 主线](fmodel.md) · [各精度算力目标总表](blackwell_compute_targets.md#多精度-dp16-算力目标总表) · [独立审计](experiments/multiprecision_audit.md)

本阶段给多精度 DP16 建立算术对照。一次 `evaluate_tc_dot(desc, operands)` 计算一条稠密指令的一个输出点，K 取自 [sm_100a 描述符](../model/fmodel/include/tc_frontend/descriptor/tc_idesc.hpp)。逻辑 K 可以大于 16。将来按几段乘、在哪里压缩、保留多少位，都可与同一结果对照。这里没有时钟、端口、吞吐或物理面积结论。十拍 cmodel 的执行范围仍为稠密 FP16 SS、FP32 累加。

## 输入与结果

- 传入可编码的 `TcInstructionDescriptor`，包括 M、N。A 行和 B 列已完成寻址、解包及转置，按逻辑 K 排列，各长 K。每个元素占一个 `uint32_t` 的低位，未使用的高位必须为零。S8 传八位补码。TF32 采用已量化的 FP32 位图，低 13 位必须为零。模型不代做输入转换。
- `c` 是当前输出点的旧 D，编码与目标相同。省略时覆盖。显式传入正零会参与零符号判定。块缩放的两侧因子已经按 ID 从存储中选出，按 K 组依次给出。长度决定块大小，禁止省略一侧或用短向量循环填充。
- `reference` 是本条指令末端舍入或整数溢出处理后的位图。FP16 结果在低 16 位。`fp16_baseline` 仅在 FP16×FP16→FP32 且输入 D 未移位或移位为零时返回现有主线结果。该字段为空时尚未定义对应的硬件候选精度。
- 多条指令要分别反馈各路径自己的结果。例如两条 K16 组成 K32，第二条的 C 取第一条已经舍入的 D。比较整链时，若两条路径的首步结果不同，第二步要用不同的 C 分别调用。
- 非法编码、稀疏描述符、长度或缩放不匹配抛出 `std::invalid_argument`。这里只校验描述符可编码性和算术输入。地址、CTA、合法 tile、禁写、收集器、WS 和稀疏展开由上层负责。调用成功不改变[前端译码器](../model/fmodel/src/tc_frontend/decoder/tc_decoder.cpp)的可执行集合。

| kind | A、B | K | C/D | 每侧因子 | 对照配置数 |
|---|---|---:|---|---|---:|
| f16 | FP16 × FP16 | 16 | FP16 或 FP32 | 无 | 2 |
| f16 | BF16 × BF16 | 16 | FP32 | 无 | 1 |
| f16 | FP16 × BF16 或反向，仅探索 | 16 | FP32 | 无 | 2 |
| tf32 | TF32 × TF32 | 8 | FP32 | 无 | 1 |
| f8f6f4 | 各自选 E4M3、E5M2、E2M3、E3M2、E2M1 | 32 | FP16 或 FP32 | 无 | 50 |
| mxf8f6f4 | 同上 | 32 | FP32 | 1 个 UE8M0 | 25 |
| mxf4 | E2M1 × E2M1 | 64 | FP32 | 2 个 UE8M0 | 1 |
| mxf4nvf4 | E2M1 × E2M1 | 64 | FP32 | 2 或 4 个 UE8M0，或 4 个 UE4M3 | 3 |
| i8 | 各自选 S8、U8 | 32 | S32 | 无 | 4 |

表中 89 组是测试覆盖数。依据 [PTX 9.5 形状](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-kind-shapes)和[缩放表及目标注释](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-scale-valid-comb-detail)，每侧 1、2、4 个因子分别覆盖 K32 的一组、K64 的两组或四组，四组时两侧 ID 都为零。两种 FP16/BF16 混合配对只利用两个独立的描述符字段做数值实验，未验证硬件可用性。各组合均未做 B200 逐位对拍。

## 与算力目标的对应关系

后续乘法分段与 CSA 方案按[各精度算力目标总表](blackwell_compute_targets.md#多精度-dp16-算力目标总表)验收。每次 `evaluate_tc_dot` 对应一个完整点积。每条流水线每拍需要完成 8 个这样的输出。K8、K16、K32、K64 分别对应每路每拍 64、128、256、512 个 MAC。即使输入都是 E2M1，K32 与 K64 也要分档计量。块缩放和 C/D 转换的代价计入实际拍数，算力分子只计矩阵乘加。

## 数值约定

[PTX 的类型定义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#alternate-floating-point-data-formats)与[指令语义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma)约束输入及操作。TF32 位图、累加顺序、保留次正规数、统一 NaN 和下述精确舍入是本项目的参考约定。PTX 没有给出可据此还原硅上内部规约树的逐位算法。

1. `decode_tc_float` 与 `decode_tc_scale` 将有限值还原为符号、整数有效数和二进制指数。FP16、BF16、TF32、FP32、E5M2 区分无穷与 NaN。E4M3 的两个 NaN 编码是 `0x7f`、`0xff`，最大有限值 448。E2M3、E3M2、E2M1 的全部编码均为有限值，最大值分别为 7.5、28、6。
2. UE4M3 占低七位，最高填充位必须为零，`0x7f` 表示 NaN。UE8M0 的 `0xff` 表示 NaN，其余为 2 的整数次幂，指数等于编码减 127。`0x00` 表示 2⁻¹²⁷，见 [OCP MX 表 7](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf#page=14)。
3. 按 `negate_a/b` 翻转符号。块内每项为 `A[k] × B[k] × scale_a[g] × scale_b[g]`，未缩放时两因子视为 1。精确求和，若有 C，再加 `C × 2^(-s)`。可选的 `scale_input_d` 仅在 f16、tf32 允许，s 为 0 至 15，缺省为零。
4. 浮点参考只在该指令末端向目标格式做一次最近偶数舍入（RNE）。FP16 输出直接舍入，避免先过 FP32 的双重舍入。有限溢出按 RNE 进入同号无穷。保留渐进下溢及下溢零的符号。精确抵消得正零，所有参与项均为负零时得负零。NaN、零乘无穷、异号无穷相加输出正号规范 NaN，FP16 为 `0x7e00`，FP32 为 `0x7fc00000`。
5. FP16 主线另从加入 C 前的点积生成 1/8/27 根，调用原有 `finish_partial`。整数用有符号 64 位完成点积与 C 相加，仅在最终结果按 `saturate` 选择夹到 S32 上下界或保留低 32 位。

### 为什么需要两种结果

K16 中令前两项为 1×1 和 2⁻²⁴×2⁻²⁴，其余为零，C 为 −1。精确结果为 2⁻⁴⁸（FP32 位图 `0x27800000`）。主线先把 1 + 2⁻⁴⁸ 舍入成 36 位根的 1，加 C 后得到正零。后续替换 CSA 时，FP16 主线的门槛是与 `fp16_baseline` 逐位相同，同时将相对 `reference` 的抵消误差单列。

E5M2 双端带 UE8M0 的最小非零项为 (2⁻¹⁶ × 2⁻¹²⁷)²，即 2⁻²⁸⁶。32 项同号最大有限输入的和最高位可到 2²⁹⁰。本参考使用 10 个 64 位字保存绝对值，最低位权为 2⁻²⁸⁸，最高为 2³⁵¹。原 FP16 路径保留 5 个字与 2⁻¹⁴⁹ 的最低位权。软件宽度仅用于精确对照。下一阶段应分别衡量乘法器分段、对齐窗口和跨块缩放的截位误差与代价。

## 复现与验收

在仓库根目录执行以下命令可独立验证 fmodel。

```bash
cmake -S . -B out/numeric-fmodel -G Ninja -DTCMODEL_BUILD_CMODEL=OFF -DTCMODEL_SOFTFLOAT_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build out/numeric-fmodel -j8
ctest --test-dir out/numeric-fmodel --output-on-failure
ctest --test-dir out/numeric-fmodel -R '^tc_dot_oracle$' -V
```

- [定向测试](../model/fmodel/test/tensor_core/dp16/tc_dot_tests.cpp)检查中点、下溢、溢出、异常、异号无穷、跨块抵消、饱和与回绕、非法输入等。另以 64 组 8×8×32 随机矩阵逐点比较原 `evaluate_fp16`，共 4,096 个两步输出。
- [独立有理数对照](../model/fmodel/test/tensor_core/dp16/test_tc_dot.py)用 Python Fraction 求和、二分搜索目标格式相邻值并比较距离。种子 20261218，每组 64 个有限输入向量，共 5,696 个，均通过。特殊值和符号零由定向测试单列。
- 2026-12-18 的独立 Release 构建通过 6/6。现有含 SystemC 与 SoftFloat 的 Release 构建运行 `cmake --build out/single-main -j10` 和 `ctest --test-dir out/single-main -j8 --output-on-failure`，通过 22/22。另在仅构建 fmodel 的 Debug 配置加入 `-fsanitize=undefined -fno-sanitize-recover=all -D_GLIBCXX_ASSERTIONS`，两项 `tc_dot` 测试均通过。
