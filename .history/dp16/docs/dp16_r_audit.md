# 阶段 R 独立审计

2026-12-14，架构 A `/root`，独立审计 A `/root/audit_dp16_r`。评审范围包括 [DP16 五级模型](../model/cmodel/src/dp_k16.cpp)、[最终化流水](../../deprecated/model/cmodel/src/deferred_cpa.hpp)、[根表及仲裁](../../deprecated/model/cmodel/src/hierarchical_reduction.cpp)、[研究预设](../../deprecated/model/cmodel/src/mma_config.cpp)、[资源估计](../../deprecated/model/cmodel/examples/mma_resource_budget.hpp)和[阶段 R 报告](dp16_r.md)。以[实验清单](experiments/dp16_r/cmodel.json)中源码指纹为准。

**通过，限于固定 K16 的周期模型和已测条件。** 建议把五拍 DP16、三拍最终化、两拍 C 加法、每集群两路 CPA 和两路 C 加法、8×8 根表保留为研究候选。原预设仍使用 16×10。C 加法入口直接求值，内部运算切分与真实寄存容量未验证。两拍最终化的组合时序、芯片实际工作频率、面积功耗、共享 TMEM 争用、多流水及跨子块解除依赖均未验证。本次未运行 RTL。

## 设计与实现复核

- 五级均为一个弹性槽。满流水停顿时逐级保持标签和有效行，恢复时可同时输入和输出。S1 清空已用输入，S3 起清除掩码外的数据，S4 改由行对携带结果。只读观测沿用实际就绪计算。按阶段 Q 复制与压缩口径复算，含输入每路 2,948 数据位，和 C++ 的完整逻辑行宽应分开看。
- 最终化每拍先提交，再向下游逐级移动，最后判断入口。四拍切分的低段寄存 43 位和、1 位进位、两路 42 位操作数和 4 位分类。高段相加后取模，完整 85 位结果再扩展符号。两拍路径仍保持同一次 RNE。每集群两路、共八路时，2/3/4 拍的寄存数据分别为 1,000/1,304/2,360 位，每级另计 29 位控制。初审发现资源注释仍固定写成三拍，已复核修订。
- 独立临时 C++ 驱动以 128 位整数计算模和、绝对值及 28 位有效数，以除法商余判断 RNE。种子 1317，每种组合 262,144 对行，含跨段进位、模回绕、正负抵消、各有效位的半程及相邻值、分类组合和持续反压。85 位两、三、四拍和 87 位三拍共 1,048,576 次，数值、输出身份、顺序及在途数一致。
- 旧根表每集群四个 bank 只用前两个。压缩后每集群两个，所属 DP 直接索引，每 bank 仍各有一路根写入、C 请求、C 响应和就绪候选。另测 54 组等深度成对配置，覆盖 M16N8、M13N5、M1N1，16 步、交错 5、11 条链含尾组，首步覆盖或累加，最终化 2～4 拍。每集群 CPA/C 端口与 bank 深度分别取 1/4/10、2/1/1、4/2/3。30 组有打包停顿，所有 8/16 bank 对照的逐请求时间表逐字节一致，父请求完成均早于后继接收。帧、读写及标签计数守恒。

## 数据与边界

- 独立复跑[扫描脚本](../scripts/study_dp16_r.py)的 242 组，结果与清单逐字节一致。另以 Q 的 `early34` 显式参数和 R 预设各跑八档交错，每档 1,600 项，全部统计字段和逐请求时序相同。核对 Q 的 120 组回归输出与旧归档一致。独立复跑 16 个 K16 测试全部通过，完整回归日志 196/196 通过。该构建未开启 SoftFloat 对照。
- 1.5 GHz 为换算假设。发射按 1,024 条命令的退休窗口中实际发射的乘积计，最多每拍 128 个。退休口径的 384.19 GFLOP/s 含跨窗口在途量变化。单链为八步一组，组际可以重叠。TMEM 驻留并等待 D 写确认，校验导出不计拍。
- 固定三拍最终化、两拍 C 加法且 II=1，8×8 根表相对 16×10 的私有数据少 864 B，其中去闲置 bank 省 720 B，深度 10 降至 8 再省 144 B。控制估计少 2,533 位。独立流的 C 读延迟为 2/3/4 拍时，实测满发所需最小深度分别为 7/8/9。延迟四拍、深八时仅 341.33 GFLOP/s。C 加法 II=2 时每集群两个 C 端口仅达 192，四个恢复 384。这些条件限制了候选适用范围。

## 可复跑项

```bash
B=/tmp/tcmodel_arch_review
ctest --test-dir "$B" -R k16 --output-on-failure
python3 -B scripts/study_dp16_r.py "$B/model/cmodel/mma_study" --jobs 9 --out /tmp/audit16r/final
cmp /tmp/audit16r/final/results.csv docs/experiments/dp16_r/results.csv
cmp /tmp/audit16r/final/cmodel.json docs/experiments/dp16_r/cmodel.json
```

清单二进制指纹要求同一构建。额外算术及压力驱动在临时目录内，常设测试见[最终化单测](../../deprecated/model/cmodel/test/finalizer_tests.cpp)和[MMA 回归](../../deprecated/model/cmodel/test/mma_pipeline_tests.cpp)。
