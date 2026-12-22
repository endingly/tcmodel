# 多精度点积数值契约独立审计

架构 A 为 `/root`，独立审计 A 为 `/root/audit_numeric`。审计方只维护本记录。

## 设计评审 · 2026-12-18 16:13 +08:00

**结论为通过。** 审计对象为架构 A 提交的稠密单指令、单输出参考方案。基线为 `e32dcef` 加当前工作区的[算力目标](../blackwell_compute_targets.md)、[FP16 功能契约](../fmodel.md)、[描述符](../../model/fmodel/src/tc_frontend/descriptor/tc_idesc.cpp)及[指令译码](../../model/fmodel/src/tc_frontend/decoder/tc_decoder.cpp)。本阶段只审查方案，落地与验证证据另行复审。

输入按逻辑 K 展开，块因子已经选出。计算限于 fmodel 的 `tensor_core/dp16`。保持前端合法性判断、周期执行范围与原 FP16 接口不变。此处无计时边界或频率假设，不据此判断十拍路径、资源预算或 B200 硬件的逐位结果。

### 依据与待复核项

- 核对 PTX ISA 9.5 [类型与形状](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-kind-shapes)、[编码](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#alternate-floating-point-data-formats)及[指令语义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions)。本地副本 `out/blackwell-isa/isa.html` 的 SHA-256 为 `02c041303e0cf1b458672f5f85a4b0b3b126f1ac4833d18d32d1dbe5eff53844`。按 sm_100a 验收 K8、16、32、64。描述符能分别编码 FP16、BF16，不能单凭这点承诺硬件支持混合配对。TF32 内部布局由实现定义。次正规数、NaN 规范化、一次最近偶数舍入与整数末端溢出规则要明确为本模型契约。可选输入 D 记作 C，按 `C × 2^(-s)` 参与求值的立即数仅适用于 f16、tf32，范围为 0 到 15。
- [PTX 表 68、69 及目标注释](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-scale-valid-comb-detail)限定双侧因子数量。mxf8f6f4 各一个，mxf4 各两个，mxf4nvf4 的 UE8M0 各两个或四个。sm_100a 上 UE4M3 只能各四个，高位填零。四因子时两侧 ID 均须为零。[OCP MX 表 7](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf#page=14)给出 UE8M0 的零编码数值为 2⁻¹²⁷，`0xff` 为 NaN。
- 旧 FP16 精确累加器的最低位是 2⁻¹⁴⁹。E5M2 最小非零值乘最小缩放因子为 2⁻¹⁴³，两侧相乘可到 2⁻²⁸⁶。反过来，32 个最大有限 E5M2 的平方再各乘双端最大 UE8M0，和的最高位在 2²⁹⁰。复用旧范围或先转 FP32 都可能丢失有限抵消结果。
- 双路径有可观察差异。K16 前两项为 FP16 编码 `0x3c00 × 0x3c00` 和 `0x0400 × 0x0200`，其余为正零，C 为 FP32 的 −1。精确结果是 2⁻²⁹，即 `0x31000000`。主线先将 1 + 2⁻²⁹ 舍入为 28 位有效数的 1，加 C 后为正零。应各自核验这两条语义。
- 实施复审关注独立数值对照、特殊值、符号零、半途值、跨块抵消、整数饱和与回绕、非法编码及因子长度。检查 fmodel 独立构建、安装后消费者与原 FP16 主线回归。

## 实施复审 · 2026-12-18 16:19 +08:00

**结论为通过。** 复审范围包括[单输出契约](../multiprecision_dot.md)、[公开接口](../../model/fmodel/include/tensor_core/dp16/tc_dot.hpp)、[计算实现](../../model/fmodel/src/tensor_core/dp16/tc_dot.cpp)、[整数模板](../../model/fmodel/src/tensor_core/dp16/exact_sum.hpp)、原 `fmodel.cpp` 的抽取差异、CMake 接入、安装包消费者及两份测试。审阅版 `tc_dot.cpp`、`exact_sum.hpp` 和整改后 `tc_dot_tests.cpp` 的 SHA-256 前 12 位依次为 `0778a87b6d80`、`59c4696e4c15`、`284242b51443`。

- 原 5 字累加器的指数基准仍为 −149。新 10 字累加器覆盖 −288 到 351，包含上述极值，逐项有效数乘积最多 22 位。检查了非规格化的固定舍入位、向最小正规数进位、最大有限值上溢、全负零和混合无穷。整数最大点积绝对值不超过 32 × 255²，加入 S32 初值仍在有符号 64 位内。仅在末端裁剪或取低 32 位。
- **发现并解决一项测试问题。** 初版跨块抵消测试传入两组因子，正负段起点分别为 0 和 16，都属于首个 block32。架构 A 将负段移到 32，令两组分别贡献 16 × 2²⁵⁴ 与 −32 × 2²⁵³，并增加独立首块会溢出的断言。审计方核对修改，复跑 `ctest --test-dir out/single-main -R '^tc_dot(_oracle)?$' -V`，两项均通过。[独立有理数参考](../../model/fmodel/test/tensor_core/dp16/test_tc_dot.py)使用种子 20261218，89 组共 5,696 个有限向量。另有[定向测试](../../model/fmodel/test/tensor_core/dp16/tc_dot_tests.cpp)对照旧矩阵入口的 4,096 个两步输出。
- 审计方另以 `tc_dot_tests --vectors` 做临时逐编码核查。首项为待查值乘正一，其余项为负零乘正一，覆盖写 FP32。用 Python `struct`、位图移位或低精度指数公式独立还原期望值，将 NaN 统一成 `0x7fc00000`。FP16 和 BF16 各 65,536 种、TF32 低 13 位全零的 524,288 种、五类窄浮点的 656 种全部通过。另用四组因子、仅首项为 1 × 1、首个 A 因子遍历待查值、其余因子均为 1，UE4M3 的 128 种与 UE8M0 的 256 种均通过。此项只穷举单个编码和乘一结果。
- 另复核设计阶段的 2⁻²⁹ 残差。TF32 的 2⁻¹³⁶ × 2⁻¹⁴ 与右移 15 位的最小 FP32 正次正规 C 相加，结果为 `0x00000001`。K64 两组 UE8M0 指数分别为 (127, 126) 与 (126, 127)，前后各 32 个乘积为 +1 与 −1，加最小 FP32 正次正规 C 同样得到 `0x00000001`。三例均符合预期。
- 整改前审计方复跑 `ctest --test-dir out/numeric-fmodel --output-on-failure -j 3`，关闭 cmodel 和 SoftFloat 的 6 项均通过，包含构建树、安装迁移及嵌入子项目消费者。整改后复核架构方的 `out/numeric-only.log`、`out/numeric-full.log` 和 `out/numeric-ubsan.log`，独立构建通过 6/6，完整回归通过 22/22，含原 FP16、SoftFloat 和周期模型。UBSan 下两项点积测试均通过。未对 B200 实测、稀疏数值、地址映射、混合配对硬件支持或多精度流水时序作结论。
