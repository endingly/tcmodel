# 八流水 FP16 操作数前端简化与 TMEM A 接入

> 2026-12-16 · 主树迁移补记。下文保留交接时的语境，旧命令在[归档目录](../.history/deprecated/README.md)运行。现行实现见[单流水契约](../docs/single_fp16.md)，新八路的边界见[协同分析](../docs/single_cooperation.md)。

日期 2026-12-16 · 来源 用户与 Codex 侧聊 · 状态 A～E 已完成研究与独立复审，保留实验候选 · 优先级 高

## 背景与目标

承接 [A/B 块缓冲与分布式复用](ab-operand-reuse.md)。本轮想回答两个问题。固定 K16 的规则访问能省去多少逐行仲裁和逐叶缓冲？A 改从 TMEM 读取时，在哪一级并入现有通路最合算？

先比较静态供数、反压粒度和广播组织，各自独立测量，再组合有效方案。维持八流水满宽稳态 3,072 GFLOP/s，探索将每 SM 供数存储压到 **24～28 KiB** 的可行性。此范围是研究目标。存储、端口、逻辑和布线要分开核算。

## 已知约束与成本

- [指令语义](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/mma_docs/tcgen05_programming.html)允许 FP16 `tcgen05.mma` 的 A 来自 SMEM 或 TMEM，B 来自 SMEM，FP32 C/D 驻留 TMEM。下文分别称 A/B 同取 SMEM 为 SS、A 取 TMEM 且 B 取 SMEM 为 TS。Global Memory 可经 [TMA](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-c-programming-guide/index.html#asynchronous-data-copies-using-the-tensor-memory-accelerator-tma) 搬入 SMEM，[PTX 的 tcgen05.cp](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) 可从 SMEM 异步复制至 TMEM。当前范围不设直接从 Global Memory 取数的 MMA 接口。以下内部组织均为本工程候选。
- [调度基线](../.history/deprecated/docs/tcgen05_chain_head.md)每 SM 有四个分区，每分区两条 4×2 DP16 流水。满宽 32×32×16 取数块有 A、B 各 1,024 B，八流水满发用 16 拍。若每块内各行只从源读取一次，平均每拍需要两行 A 和两行 B，每行 32 B，合计 128 B/拍。这个平均值已用满模型的 SMEM 读配额，不能保证逐拍无冲突。按[现有复用方式](../.history/deprecated/docs/ab_operand_reuse.md)，多播后目的端实际需接收 320 B/拍。
- [默认供数预算](../.history/deprecated/docs/ab_capacity.md)约 39.56 KiB，含三块预取 6 KiB、分区 A 3 KiB、B 面板 6 KiB、返回载荷 2 KiB、[广播载荷](../.history/deprecated/docs/ab_shared_tree.md) 20 KiB 及其余控制和入口。另用 [parallel + ring9](../.history/deprecated/docs/ab_b_rows.md) 作精简对照，约 37.34 KiB。若其他部分不变，达到 28 KiB 还需净省约 9.34 KiB。每轮都计入新增控制和在途载荷，避免重复计算此前节省的空间。
- [分层仲裁估算](../.history/deprecated/docs/ab_feasibility.md)涉及 16 个队首、8 个块 bank、120 个比较选择节点及最多 256 个年龄计数器。即使存储收益有限，缩短选择路径和减少跨分区连线也值得单独评估。

## 候选方案与实验顺序

| 阶段 | 单独改变的结构 | 首要判断依据 |
|---|---|---|
| A | 固定相位供数，保留原返回与广播 | 逐拍可服务性、冲突与停顿传播 |
| B | 比较独立 DP、整条流水、整分区三种反压粒度，再测试固定延迟广播 | 节省的载荷与局部停顿扩大后的吞吐代价 |
| C | 比较整块暂存、按条带就绪、直接填充本地槽 | 源块租期、重复存储及端口冲突 |
| D | 接入 TMEM A，对照共享块和分区旁路 | C/D 驻留量、TMEM 争用和局部写带宽 |
| E | 单列 TMA 和 Global Memory 搬运实验 | 稳态驻留算力与端到端吞吐的差距 |

### A　从固定访问顺序生成请求

先在 [块仲裁器](../.history/deprecated/model/cmodel/src/operand_fabric.hpp)旁记录现有每拍源行、bank、目标掩码和接收信用。由块号、分区、列组与相位生成一张满宽 16 拍供数表，显式检查同时填块与读块的端口限制。换槽、窄 N 和尾块需生成有效掩码。对照全局停相位、分区独立推进、保留原动态仲裁三种策略。

优先验证最简单的全体接收后推进。若单个慢目标拖住其余分区，再试保存剩余接收者掩码，已接收者不能重复写入，最后一个目标接收前不得释放源行。统计重读、补发、相位恢复和等待，核算由此增加的状态。禁止用预录轨迹驱动被测模型。

### B　重新决定在哪里吸收反压

保持 A 一播二、B 一播四。先沿用现有树，仅改变允许发射的条件，测出各粒度造成的空拍。再比较现有双项弹性树与入口预留信用、逐级寄存、末端有限缓冲的固定延迟树。发射前保证所有目标到达时有位置，并覆盖信用返回延迟。A/B 路径延迟不同，须按同一批次配对，停顿期间在途数据不能丢失或重复。

复用[同父互补停收、异父错峰](../.history/deprecated/docs/ab_multileaf.md)反例。分别报告硬件正常运行产生的反压与人为暂停的压力结果，尤其检查一个 DP 停收会阻塞多少无关流水。若统一反压代价过高，保留叶端弹性，先简化中间级。

### C　缩短重复驻留的时间

当前整块收齐才派发。按[容量研究](../.history/deprecated/docs/ab_capacity.md)，满宽装填和交付分别至少 16 拍，另有调度与寄存延迟，原时序下双槽无法持续每 16 拍供应一块。先保留三槽，比较按条带提前分发和直接写入已预留本地槽。只有源块租期缩短后才重测双槽。若调度顺序改变，重新核查 `ring9` 的有序释放条件和行信用峰值。

### D　统一操作数格式，比较两处汇合点

SMEM 与 TMEM 各自处理地址映射、端口仲裁和返回组装。向下游交付统一的 K16 行，携带目标分区、块与行身份、代次及完成状态。B 仍走 SMEM。比较两条 TS 路径。

1. **共享块汇合**。两种来源都填入[现有预取块](../.history/deprecated/model/cmodel/src/cooperative_mma.cpp)，复用分发逻辑。验证 A/B 乱序到达、写 bank 冲突和等待慢侧造成的占槽。
2. **分区旁路**。按实际 TMEM A 布局验证分区对应关系，经来源选择器直接填入[分区 A 本地槽](../.history/deprecated/model/cmodel/src/local_a_ports.hpp)。若需要跨分区搬运，计入连线、缓存和延迟。B 单独推进时仍须保留同一指令、块和面板的配对条件。

保持模型 SMEM、TMEM 各 256 KiB/SM，TMEM A 与 C/D、第三方共享真实读口和分配器。M128N256 的一份 FP32 C/D 占 128 KiB，两份已占满 TMEM。即使 M128K16 的 A 原始数据仅 4 KiB，也要按布局和分配粒度计费。分别测同驻留量下的读口开销，以及允许自然分配时双驻留退化的代价。单列 A 已驻留与需要先复制到 TMEM 的场景。

## 验证和决策

- 先在 [cmodel](../.history/deprecated/docs/cmodel_timing.md) 做显式开关，保持原默认及算术路径。新布局和功能存储归 [fmodel](../.history/deprecated/docs/fmodel.md)。同一输入逐元素核对 FP32 结果，检查标签守恒、尾块、连续切换、带压复位、代次回绕、排空与前进性。
- 以 M128N256K16 独立长测为锚点，预热退休 4 条后测 32 条，1.5 GHz 假设、每乘加 2 FLOP。目标窗口 16,384 拍，发射与退休均达峰值。另报含启动、尾部及第三方排空的全程周期。驻留口径沿用 C 初始化、末步 D 写确认后快照校验及导出不计拍的约定。运行期读写和竞争全部计拍。
- 回放[原 142 组](../.history/deprecated/docs/experiments/ab_b_rows/sweep.csv)和[补充 27 组](../.history/deprecated/docs/experiments/ab_b_rows/probe.csv)，覆盖短链、M64/M128、窄 N、尾块、慢收集器、叶端错峰及第三方 TMEM 竞争。保留逐拍发射、逐条退休、最差退化和触发输入。TS 另加 SS/TS 交替及 A 的生产者尚未完成的用例。
- 各阶段分列数据位、控制位、读写口、选择器、扇出、重读和阻塞原因。同步报告第三方服务量及最长等待，防止用挤占其他客户端换取峰值。计数仅供结构比较，物理面积、频率与功耗留待后续验证。候选进入主线前需独立 A 评审。

## 2026-12-16 阶段 A 前置观测

来源为 Codex 架构 A `/root` 的[固定相位核查](../.history/deprecated/docs/ab_frontend_phases.md)。独立 A `/root/audit_pressure` 已复核原始观测。静态候选待实现、待独立审计。

- 无人为停收时，全部 64 种独立流的 B 读都是整组四播。48 种形状完整匹配块内相位表。其余 16 种均有 24 列尾块，导致两条流水工作量不对称，跨块重叠还会影响后续完整块。
- 建议把固定的块内有序读取、跨块是否允许重叠、慢目标是否允许补发分开验证。先测统一停相位的最简对照，再按两组 B 目的流水独立推进，保留每组内四个分区的多播，核对 A 槽和 B 面板的不同步就绪。禁止为处理例外再完整并联一套原仲裁器并假设可省逻辑。
- 阶段 B 优先考察单条 4×2 流水内的批次信用与共享输入。固定其他结构时，即使移除全部树内部存储，根入口和 DP 输入两端的双项载荷仍有 11 KiB，超过 28 KiB 目标留给广播的 10.796 KiB。

## 2026-12-16 · Codex 架构 A `/root` · 阶段 A 回放

[四种调度对照](../.history/deprecated/docs/ab_phase.md)在 185 组上均正确排空。全局固定相位能保持满宽峰值，每行 B 只读一次，但单驻留 M64N8 窗口增加 8.56%，余 24 列中 14/16 变慢。分区独立推进会打散 B 多播，最差窗口增加 48.82%。保留动态默认与 ring9 对照，global 留待组合验证。相位仅净省约 139～147 B，后续按[阶段表](../.history/deprecated/docs/fp16_operand_frontend.md)优先查广播两端的载荷和信用。

## 2026-12-16 · Codex 架构 A `/root` · 阶段 B 结果

[独立复审通过](../.history/deprecated/docs/ab_issue_audit.md)，限[显式候选和敏感性实验](../.history/deprecated/docs/ab_issue.md)。保留独立 DP 发射。整流水门控在互补停收下会使窗口由 1,664 增至 4,992 拍，整分区门控还会放大 24 列尾块不平衡。动态 ring9 加 A2/B3 固定延迟、末端 D4/5 可将供数存储降至 30.33 KiB，27 组自然输入的窗口和全程拍数均不变。但压力下 B 同拍四地址读实际出现，需计独立选择器和扇出。缩短一跳的 D3/4 在 15 组抽测中达到 27.31 KiB 和满宽峰值，保留其压力反例和物理时序假设。阶段 C 先按原弹性树隔离块交付，再与固定延迟组合。

## 2026-12-16 · 用户与 Codex 侧聊 · 单流水衍生提案

[单流水内部优化](fp16-single-pipeline.md)单列提前读 C、阵列输入与解码共享两条路线，建议由另一位负责人在独立工作树中分别验证再组合。与本研究衔接时保留独立 DP 发射，统一核算广播末端、拼接槽和 DP 输入寄存的存储与端口。

## 2026-12-16 · Codex 架构 A `/root` · 阶段 C 结果

[阶段 C](../.history/deprecated/docs/ab_stripe.md)完成 1,624 次正式回放、6,296 块逐行核查及 150 次行环加深复测。[独立 A 复审通过](../.history/deprecated/docs/ab_stripe_audit.md)，限显式实验。保留默认。单独提前派发仍未跑满双槽。将 A 直填已预留的本地槽，B 由奇偶组各自四播，可使满宽窗口内源块租期稳定在 32 拍、发射和退休均为 3,072 GFLOP/s。cast2 为下一阶段取数对照。组合固定延迟的 cast_fixed2 估算 24.954～26.335 KiB，余 24 列 16 组均较 whole3 快，但 B 叶端互补停收最差慢 19.71%，加深 B 环到 11 行未消除这一反例。阶段 D 应保留两种广播对照，分别统计新增来源的返回组装、端口、同块等待与真实占用。

## 2026-12-16 · Codex 架构 A `/root` · 阶段 D 结果

[阶段 D 研究](../.history/deprecated/docs/ab_tmem_a.md)和[独立复审](../.history/deprecated/docs/ab_tmem_a_audit.md)完成。仅当 A 已在 TMEM 或确有复用需求时考虑 TS，优先分区旁路。M128N256 独立 32 条原 SS 16,384 拍，SS 预留同样的 A 区后为 18,208 拍，TS 驻留为 18,112 拍。四步链加持续第三方读写则是 4,210 和 4,702 拍，第三方读服务量也下降。加深到 8 行可改善竞争样本，但超预算。4 行配固定广播的专用化估算为 27.975 KiB，离上限只剩 207 bit。四分区并发复制在 19 项定向输入均有改善，保留为实验。阶段 E 将 A/B 搬运与包含 C 初值、最终 D 的全程计时分开列出。

## 2026-12-16 · Codex 架构 A `/root` · 阶段 E 与五阶段结论

[外部搬运对照](../.history/deprecated/docs/ab_transport.md)共 810 次，[独立 A 终审通过](../.history/deprecated/docs/ab_transport_audit.md)。在 1.5 GHz、128 B/拍、64 拍附加延迟及 64 个在途扇区假设下，满宽 SS 驻留、A/B 搬入、全量独立指令分别为 3,072、2,586.95、620.70 GFLOP/s。16 步链全量可达 2,143.96 GFLOP/s。仅 A/B 时受 SMEM 共享读写限制。全量时需要同时考察 C/D 传输、链边界屏障及有限信用。

[总评](../.history/deprecated/docs/fp16_operand_frontend.md)建议保留独立 DP 发射，双槽 A 直填和分组 B 四播作为后续吞吐对照。固定广播能实现 24～28 KiB 的 SS 供数预算，但需保留互补停收反例。兼容 TS 时仅专用化估算仍在预算内。搬运器另外计费。工程默认不变。后续可优先隔离按块 C 就绪、按块 D 读回及减少 SMEM 重读三个因素，沿用同一批输入及三种计时边界。
