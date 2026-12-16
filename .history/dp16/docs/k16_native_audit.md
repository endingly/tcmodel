# 固定 K16 原生 DP16 与 DP8 空间配对独立审计

2026-12-14，架构 A `/root`，独立审计 A `/root/audit_native16`。**结论为通过，范围限于可选的 FP16 K16 周期模型实验。** 默认配置、跨指令数值语义和物理设计均未在本次评审中定稿。

## 评审范围与复核

基于[前次设计审计](k16_dp8_pairing_review.md)，核对[算术树](../model/cmodel/src/dp_k16.cpp)、[逐拍预算](../../deprecated/model/cmodel/src/dp_pipeline.cpp)、[准入](../../deprecated/model/cmodel/src/mma_scheduler.cpp)、双面板、[最终化](../../deprecated/model/cmodel/src/hierarchical_reduction.cpp)、[资源口径](../../deprecated/model/cmodel/examples/mma_resource_budget.hpp)及[实验驱动](../scripts/study_fp16_k16.py)。版本见[指纹](experiments/k16_native/manifest.json)，审计时程序 SHA-256 前 16 位为 `ea3e9dab30297d5f`。

- 在独立临时目录复跑[完整 44 组](experiments/k16_native/results.csv)，CSV 和指纹文件均逐字节一致。8 项 K16 专项 CTest 通过。另以 23 项独立参数组合复跑阶段 M、主候选、帧数、广播、端口和四步累加链对照。
- 另用临时 C++ 探针独立解码 FP16 为以 2⁻²⁴ 为单位的整数，在有符号 128 位中计算 16 项乘积和，独立实现 28 位有效数字 RNE 和异常编码，比较压缩后的带权合并值、四个分类标志及三拍最终化后的 36 位根。四个子集各 65,536 组，依次覆盖最大幅值所有符号掩码、遍历半精度位型并与最小次正规或最大有限数相乘、非负有限数随机对及全位型随机对。两种树各试 85、87 位，共 1,048,576 次比较，未见失配。随机部分用 `std::mt19937` 种子 18434。此探针仅用于本轮交叉检查，未加入常设回归。
- 85 位有符号范围足够覆盖 16 个有限 FP16 乘积之和。两行在模 2⁸⁵ 下合并后再符号扩展到 87 位，保留原有规格化与 RNE36 根。此界限只适用于单个 K16 点积，链中的 FP32 D 每步均经历舍入。

复核命令如下，需使用已构建的同一程序。

```bash
build=/tmp/tcmodel_arch_review
audit=$(mktemp -d)
ctest --test-dir "$build" -R k16 -j8 --output-on-failure
python3 -B scripts/study_fp16_k16.py "$build/model/cmodel/mma_study" --jobs 8 --out "$audit"
cmp docs/experiments/k16_native/results.csv "$audit/results.csv"
cmp docs/experiments/k16_native/manifest.json "$audit/manifest.json"
```

## 结论边界

1. 以 1.5 GHz 假设、C/D 驻留和写确认后快照不计拍为准，预热 512 条，统计 1,024 条，尾随 64 条。两个新增主配置的 16,368 拍中各有 2,046 次组首派发，观测到的前后间隔均为 8 拍。有效发射均为 384 GFLOP/s，P99 均为 111 拍。窗口退休的 384.375 来自在途请求跨越边界。串行准入降至 341.33，广播根宽度减半降至 192，均符合上限推导。
2. 由 16×24 调整为 8×48 保留总帧数。逻辑配对一并握手，每组的两半共用同一标签和面板寿命。每请求共享读取仍为 1,024 B，满发广播根注入由 128 增至 192 B/拍。两种新结构采用相同调度和后端，阶段 M 另有组序策略和反馈通路差异。以 85 位计，原生树省去每引擎 4×85+4 位，八个引擎合计省 344 B，与私有数据从 13,365 降至 13,021 B 相符。
3. 初审发现操作数总容量沿用旧公式、局部产品加法器和可用根表容量需要单列。复审核实面板容量为 3×512 B，导出含 128 路 22 位产品 CPA 及 80 个可用根表项。预算仍计入全部 160 项。每集群两路输入且只映射两个根 bank，增至四路 CPA 或 C 在主负载中有闲置。C 路数同时改变 D 通道划分。
4. 原生树减少一个算术寄存级，常规满发 P99 未下降。八步链交错宽度 1 时，阶段 M、配对和原生分别为 95.44、84.45、85.48 GFLOP/s。驱动的交错宽度表示分组发射顺序，组末可与下一组重叠。低交错场景仍有回退风险。
5. 预算衡量逻辑数据与控制字段。产品局部 CPA、移位和集中负号修正的组合延迟、原生树末拍三层压缩、跨线负载、控制复制、双面板读口及布线仍需物理验证。[阶段 O](../../deprecated/docs/dp8_timing_feedback.md) 的有限数网表不覆盖本轮两条完整路径。未验证多精度、跨指令前递和时间配对。
