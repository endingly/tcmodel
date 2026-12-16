# 阶段 Q 独立审计

2026-12-14，架构 A `/root`，独立审计 A `/root/audit_dp16_q`。**通过，限于有限 FP16 的寄存输入到双行输出网表、可选 K16 周期模型和本轮实验条件。** 未批准替换默认配置、完整 FP16 流水线或物理签核。

## 网表与数值

- 独立核对[网表生成器](../rtl/experiment/dp16.py)、[扫描驱动](../rtl/experiment/study_dp16.py)、[102 条时序记录](experiments/dp16_q/summary.csv)与[34 份仿真记录](experiments/dp16_q/verification.csv)。逐份检查网表 SHA-256、单元面积及各级寄存数量，对每档线负载核查寄存器起止级和最差建立裕量。另以 Yosys 读入 Liberty，展平后直接统计 `pair`、`native`、`dual_extra`、`x2_r13` 四份网表，面积分别为 43,738.380、42,062.314、60,746.952 和 41,711.992 µm²。四项都与扫描一致。
- `native` 到 `carry` 只改变两层行序，两个慢 Sum 直接寄存到下一级。两倍线负载下 S3 建立裕量从 −20.384 提升至 +11.141 ps。`x2_r13` 再调整控制寄存器的复制与驱动，S3 到 +12.236 ps，全局最小为 S1 的 +11.942 ps。两倍线负载下有 13 例满足建立时间。`x2_r13` 在全局裕量并列最优的一组中面积最小。只要求正裕量时，`x2_r15` 面积更小，裕量为 +1.524 ps。
- 每份仿真日志均为 339,569 组连续输入通过，仿真与测量的网表指纹一致。除[常设交叉测试](../rtl/experiment/cross_dp16.cpp)外，另用独立临时 C++ 驱动直接链接两份 Verilator 归档和[算术实现](../model/cmodel/src/dp_k16.cpp)，对 `carry`、`x2_r13` 各比较 131,072 组原始 85 位 Sum 和 Carry。包括最大有限数全部 65,536 个符号掩码、2,048 组带符号零与次正规数探针及随机有限数，种子 1451，两条总线分别逐位一致。寄存器输入采样到输出更新相隔四个边沿间隔，周期模型含入口共五级。
- 这些证据未覆盖特殊值分类的门级实现、弹性握手、最终 CPA、规格化、C 加法、TMEM、布局布线、多角或时钟树。不能将局部建立裕量推广到完整系统。手工实例化的副本须在后续实现中防止合并，输入复制对上游负载的影响需另测。

## 预算与提前派发

- 初审指出 `dp_replica_bits` 与入口副本混用，粗移位选择端数量未体现控制复制。复审确认[统计导出](../../deprecated/model/cmodel/examples/mma_study.cpp)已修正。`x2_r13` 的 S0 在 512 位输入外增加 64 位，S1～S4 分别为 800、904、488、168 位，共 2,936 个触发器。按 S2 的 D 端分组，600 个单份、64 个三份、16 个七份，已含额外 224 个控制副本，单个控制源的选择端数上限按三段取 22、25、13 中的最大值。[周期预算](../../deprecated/model/cmodel/examples/mma_resource_budget.hpp)另为 S2～S4 各加四位分类，输入副本只计一次。旧原生模型省略控制和输入复制，跨口径数据差额不能视为行序重排的成本。
- [调度器](../../deprecated/model/cmodel/src/mma_scheduler.cpp)仍对整个输出组扣除信用。提前派发检查当前子块请求已发且该块所有确认已返回，整组确认收齐后才结束准入。首个可派发时刻的 `admitted` 在提前模式指首子块确认完成。[请求管理器](../../deprecated/model/cmodel/src/mma_request_manager.cpp)保留前一步全部 D 写确认到齐后才允许接收下一步的约束。
- 复跑三个新增 CTest，均通过。另以临时驱动核对 36 组提前派发压力配置，含 16×8、13×5、1×1 输出，8 或 48 帧、8 或 16 元素广播、4 或 12 个操作数描述符、每集群 CPA/C 为 1/2 或 2/1、4 或 16 步累加。逐步确认父请求完成早于后继接收，检查帧、CPA、TMEM 和写标签计数守恒，均通过。
- 在独立目录复跑[120 组周期实验](../scripts/study_dp16_q.py)，[结果](experiments/dp16_q/chains.csv)和[指纹](experiments/dp16_q/cmodel.json)均逐字节一致。按一条链排列时，原生算术重排不改变周期，提前派发使发射从 85.48 提升到 101.76 GFLOP/s。两个相邻依赖步骤的完成间隔均值从 81 降至 67.8571 拍，其中首个可派发时刻提前七拍。交错数表示驱动排列宽度，允许尾组和新组重叠。34～40 帧与 48 帧的对应记录仅模式名、帧数和控制预算不同。34 是本扫描的满发下界，不能保证其他负载、端口和反压条件下同样充分。

## 复核命令

在已有的 Release 构建和已生成的阶段 Q 网表上执行。

```bash
B=/tmp/tcmodel_arch_review
ctest --test-dir "$B" -R 'k16_(carry|early)' --output-on-failure
python3 -B scripts/study_dp16_q.py "$B/model/cmodel/mma_study" --out out/q_audit --jobs 5
cmp out/q_audit/chains.csv docs/experiments/dp16_q/chains.csv
for name in pair native dual_extra x2_r13; do
  yosys -p "read_liberty -lib out/dp8_area/Nangate45_typ.lib; read_verilog out/dp16_q/$name/dp16.v; hierarchy -top dp16; flatten; stat -liberty out/dp8_area/Nangate45_typ.lib"
done
```
