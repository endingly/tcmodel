# FP16 单流水迁移独立审计

> 2026-12-17 归档说明　本文的接口、默认值和命令对应[迁移前的工作树](../.history/deprecated/fp16-sm8/README.md)。当前入口见[周期契约](cmodel_timing.md)。

2026-12-16 · 架构 A `/root` · 独立审计 A `/root/single_migration_audit` · 基点 `16ddbd0` 加交接时的未提交修改。

## 初审

**通过，限封闭单流水作业的迁移和旧模型隔离。** 审阅[交接稿](../.agent_idea/fp16-single-pipeline-handoff.md)、[原单流水契约](../.history/deprecated/docs/single_fp16.md)、[数值契约](../.history/deprecated/docs/fmodel.md)、[时序契约](../.history/deprecated/docs/cmodel_timing.md)及实际源文件。迁移前和迁移后从[旧快照](../.history/deprecated/)取[清单](../.history/deprecated/docs/experiments/dp16_lza/native_manifest.json)内的 16 项 SHA-256 均匹配。重构后的源码应按新版本验证，旧清单保留作为交接证据。

- 保持 S0～S3 后的两种硬件边界。方案 C 将末级压缩、CPA 和前导零预测放在同一拍，十拍基线保留单独 S4。不能用留有 S4 的历史缩级实现代替方案 C。
- 只有整份作业承诺、输出块固定归属且中间结果不可见时才能省掉中间写回。按 K16 分步舍入，覆盖首步保留负零。末步要为八路结果保留出口信用，逐字收齐写确认后才能换块。输出停收时保留结果及 TMEM 分配。
- 独立单流水的 8 字整批读返回假设依赖独占分区和地址布局。旧多流水路径的写可见性、受压返回和逐步退休不能由此推出。

## 实现复核

检查 [fmodel](../.history/deprecated/fp16-sm8/model/fmodel/src/fmodel.cpp)、[数组](../.history/deprecated/fp16-sm8/model/cmodel/src/resident_fp16.hpp)、[驻留调度](../.history/deprecated/model/cmodel/src/resident_single/resident_run.hpp)、[完整作业](../.history/deprecated/fp16-sm8/model/cmodel/src/fp16_pipeline.cpp)和存储路径。fmodel 直接遍历输出坐标，逐步独立求 16 个乘积的精确和，先舍入 36 位根再做 FP32 加法。cmodel 的两个最终化路径分别使用联合预测器和独立 S4、CPA、规格化、根舍入。两条路径共享 FP32 加法，因此加测了独立数值参考，避免只对比共用代码。

独立临时夹具位于 `out/single_migration_audit/`。其中 `oracle.py` 采用 Python 任意精度整数以 2⁻²⁴ 为 FP16 格点，乘积累加后保留 28 位有效数，再移到 2⁻¹⁴⁹ 的 FP32 格点与初始或上一版本相加并舍入。单独处理 NaN、无穷和两种符号零。`probe.cpp` 通过公共握手驱动周期模型，按每拍实际发射队列检查延迟，同时检查整份响应、SMEM/TMEM 字数、块计数、提交与确认次序。

| 独立回放 | 方案 C | 十拍基线 |
|---|---:|---:|
| 完整作业数 | 70 | 70 |
| 逐字检查的 FP32 结果 | 27,328 | 27,328 |
| 逐拍检查的 4×2 批次 | 31,776 | 31,776 |
| 每批发射至 FP32 结果 | 8 拍 | 10 拍 |
| 每份作业从接收到末确认的拍号差之和 | 43,367 | 43,673 |

两路共用相同输入，每路 153 个驻留块，累计差 306 拍。输入覆盖 M、N 四档的全部 16 种组合、重复 tag、初始 C 和覆盖、混合尾块、8×8×8192 及 32×32×2048 两个容量上限样本。额外注入 10 个时点的在途或输出停收复位，每个完整响应保持 13 拍后才接收。检查了非零 step、多个外部 steps、TMEM A 和复制 A 均不合法。反例包括三段 2²⁴、1、−2²⁴ 逐步舍入为零，根舍入中点及刚越过中点、相反无穷、零乘无穷、负零、极小数和非规范 NaN。一个容量样本让所有 65,536 种 FP16 编码均作为 A 输入出现，未穷举乘数对。

另用独立夹具 `array.cpp` 直接驱动阵列。遍历 8×8、8×16、16×8、16×16 两种首步方式和两种切分，每次连续 23 个 K16 步，分别保持满发、每三拍空一拍、每七拍空一拍。48 组共 19,872 批，检查逐拍累加器读行、版本、输出值和批次号。含初始 C 或上一版本时，八拍和十拍分别在发射后第 5、7 拍读本地行，结果分别在第 8、10 拍出现。覆盖首步不读。

两种 Release 驱动输出均与[八拍](../.history/deprecated/docs/experiments/dp16_lza/native_c.csv)和[十拍](../.history/deprecated/docs/experiments/dp16_lza/native_baseline.csv)原始 CSV 逐字节相同。另建启用 UBSan 的 GCC 构建，5 项非包测试含 SoftFloat 参考均通过，以上 70 份作业两路复测也通过。SoftFloat 测试只独立核查转换、乘法及 FP32 加法原语。

## 废弃路径和协同推演

对照旧模型的历史回放 `out/migration/old.csv` 和 `old.trace` 与[先前阶段 C 主表](../.history/deprecated/docs/experiments/ab_stripe/sweep.csv)的 control/long、cast2 数据。297 项共有字段及轨迹 SHA-256 相同，预热 4 条后测 32 条的 16,384 拍均发射 64 个 DP16。该数据只证明旧路径可复现。旧目录中的指令级逐步退休、独立 DP 反压与多种研究配置均不能视为新流水特性。

独立用坐标集合计数，复算[协同映射](experiments/single_fp16/mapping.csv)中全部 64 行、每行 14 项指标。满宽 M128N256K16 未共享时读 131,072 B，分区间共享 B、分区内共享 A 时读 49,152 B，SMEM 128 B/拍下的下界分别为 1,024、384 拍。若也写入 12,288 B 则后者为 480 拍。同步情况下两路以相同次序访问相差 16 列的 TMEM，可每个同向批次均撞 bank。交换右路相邻列对能消除满宽同步冲突，但错一拍仍有 256 组冲突，M128 余 24 列的同步末波也有 16 组冲突。交换要同步调整 B 消费、C 与 D 的坐标。上述是单方向的地址集合重叠，不能直接换算为阻塞拍数。

按 SMEM 字地址逐一枚举每个向量覆盖的八个 bank。满宽数据在原顺序的 512 个请求拍都发生同拍冲突，四行组内轮转后无冲突，仍需 512 个读请求拍。若沿用旧搬运器每次 128 B 写入独占一拍的规则，还需 96 拍。要利用先读 B 时空闲的 bank，需要验证读写并发注入和分组写入。480 拍只给出吞吐下界。

## 交付复审

独立在 `out/single_migration_audit/build` 以 GCC Release、SystemC C++20 和 SoftFloat 构建。7 项回归全部通过，含纯功能包和周期包外部消费、迁移安装后重建、关闭 cmodel 以及不提供 SystemC 时的依赖检查。主构建只编译封闭作业、DP16 共用运算、两种最终化和实际 SMEM/TMEM 存储依赖。公开头文件不再暴露旧协作引擎，保留来源及分步字段用于拒绝不受支持的旧请求。工程原地构建目录可能残留上个版本的可执行文件，不能凭这些旧产物判断当前构建目标。历史模型需使用独立构建目录。

另核对了根目录入口、功能与周期契约、单流水实测、方案 C 边界、协同推演及历史构建说明。检查时主线和归档入口内的本地引用均可解析。按[回放程序](../.history/deprecated/replay_long.py)选取[原搬运主表](../.history/deprecated/docs/experiments/ab_transport/sweep.csv)中 control/long/cast，独立读取 `out/migration/previous/old-long.csv` 与 `old-long.trace`。全部 297 个字段相同，轨迹摘要一致，窗口 16,384 拍、全程 19,513 拍。八路推演表中的 M64N24 两路宽度不同，同序和交换后均有 8/16 组同向冲突，交换后右路晚一拍为 4/16。

**终审通过，限方案 C 和十拍单流水的迁移、旧代码隔离及[八路协同静态分析](single_cooperation.md)。** 新八路方案尚待真实共享存储下的周期验证。1.5 GHz 为吞吐换算假设，本次未重做 RTL 或物理时序验证。临时审计夹具只用于独立复核。未修改被审实现或暂存区。
