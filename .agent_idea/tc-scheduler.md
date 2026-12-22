# 将 Tensor Core 微操作调度器建模为独立硬件模块

> **当前状态 · 两阶段已采纳，逐条入口默认四项。** 2026-12-17。见[前端放置对照](../docs/tc_scheduler.md)与[独立审计](../docs/tc_scheduler_audit.md)。

日期 2026-12-17 · 来源 用户提出的 TC 内部调度器与控制逻辑聚合方案，Codex 整理 · 状态 已采纳

## 背景与目标

一条大形状 MMA 需要分多拍送入阵列。谁负责拆解指令、决定各分区下一拍可以预约什么、跟踪已经承诺的发射和最终写回？当前 [Fp16Sm](../model/cmodel/include/fp16_sm.hpp) 的这些决策分布在作业、供数、流水和确认逻辑里。建议在 cmodel 中显式实例化一个有时钟、复位、端口和私有状态的 `TcScheduler`，使这部分硬件可以单独驱动、观测、估算成本，后续再评估物理布局。

[PTX 发射粒度](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity)与[流水指令的顺序规则](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions)约束程序可见行为。[NVIDIA 专利 US20260161413A1](https://patents.google.com/patent/US20260161413A1/en) 的异步操作队列提供了设计参考。三者均不足以确定 B200 内部的模块划分、队列深度或微操作格式。下文是本工程候选。

## 实例与职责

每个 `Fp16Sm` 实例化一个具名的 `TcScheduler : sc_core::sc_module` 子模块。内部含一个共享命令控制器和四份可独立推进的分区控制状态。共享端生成分区范围、列对上限、有效流水掩码和操作数基址。每区按需生成下一条微操作，保留本区的预约、发射、发送及退休位置。控制归属统一，四区无需每拍同步前进。

| 现有位置 | 由调度器唯一维护的决策或状态 | 留在原单元的职责 |
| --- | --- | --- |
| [Fp16Sm::Impl、SmJob::tick](../.history/deprecated/tc_scheduler/fp16_sm.cpp) | 命令上下文、形状展开、分区进度、完成汇合 | 外部请求适配、存储分配与导入、快照和响应握手 |
| [WideFeed](../.history/deprecated/tc_scheduler/sm_feed.hpp) | A/B 预取顺序、槽位归属、消费者进度及释放许可 | SMEM 传输、数据到齐反馈、本地数据槽和广播 |
| [Slice::reserve、advance、send_d](../.history/deprecated/tc_scheduler/fp16_sm.cpp) 与 [CWindow](../model/cmodel/src/operand_window.hpp) | C 预约与到期发射、D 信用和发送许可、停顿原因 | C 返回数据及有效位、[DP16 阵列](../model/cmodel/src/resident_fp16.hpp)、D 数据队列和实际传输 |
| [Retirement](../.history/deprecated/tc_scheduler/fp16_sm.cpp) | 确认计数、连续退休位置、跨步放行 | [TMEM](../model/cmodel/src/tensor_memory.cpp) 内部 bank 仲裁、存储与写确认生成 |

模块边界只传递描述符、索引、控制和事件。命令入口使用 valid/ready 握手。每区输入包括槽就绪、端口可用量、停顿、数据消费及写确认标签，输出包括预取和释放许可、C 请求、带批号与流水掩码的发射信号、D 发送许可。发射沿由先前预约确定。完成端返回命令标签，接受前保持稳定。A/B/C/D 数据直接走原数据通路。每份计数或指针只有一个写入者，统计和去重断言只旁观。

## 一条指令如何展开

以[当前 32 路配置](../docs/cmodel_timing.md)的 M128N256K16 为例，每个分区负责 32 行，连续处理 128 个列对。建议一个分区微操作驱动八条 M4N2K16 流水，覆盖 M32N2K16。四区满发时每拍并行发射四个分区微操作，理想发射段为 128 拍，不含装填和排空。全指令共 512 个分区微操作，可由四个列对游标生成，无需预存 4096 条单流水操作。

- 第 t 拍检查 A/B、跨步依赖、C 窗口、相应端口和 D 信用，预约成功即保留 D 空间。首步覆盖可省 C 读。第 t+3 拍必须发射，后续暂停只能阻止新预约。第 t+8 拍取 C，第 t+11 拍产出 D。D 成功发送时归还数据信用，收到写确认后再推进退休。
- 同址、同形状、按序的 K16 链沿用各区八组确认窗口。若已连续退休 r 组，只允许预约绝对批号 `b < r + N/2`。例如第一步的列对 0 已退休，本区即可尝试预约第二步的列对 0。其余列对仍可在途。共享 B 槽仍须等最慢消费者释放。
- 最后一组发射后继续保留未完成写回所需的标签和计数。全部参与分区退休后才报告该命令完成。上述依赖规则限于现有同址链，异形、部分地址重叠及多来源命令需另定规则。

## 分阶段验证

1. **先抽取模块，保持逐拍等价。** 保留现有整链请求与默认参数。按原时序定义沿前可见状态、当拍决策和沿后更新，避免 SystemC 进程顺序或新增信号平白引入一拍。用模拟端口独立驱动调度器，再用 [SM 回归](../model/cmodel/examples/sm_study.cpp) 对照抽取前后的逐区预约、发射、D 发送、确认、退休和总拍数。对照 [fmodel](../docs/fmodel.md) 检查 FP32 位结果。独立八拍及十拍单流水入口保持原契约。
2. **再研究逐条 K16 提交。** 单独增加可选命令源，比较仅当前命令、当前加下一条上下文及 4/8 项有界 FIFO。只允许使用已握手的描述符，队满反压，初版按序。对比连续到达、延迟到达和突发提交，量化整链预知对预取、跨步空泡和队列占用的影响。先验证同址链，再判断是否需要更通用的记分牌。

定向覆盖 M64 掩码、首步覆盖、单区慢消费、列对缺最后一个确认字、D 停发、预约后暂停、响应停收和在途复位。检查无重复发射、无信用透支、无提前复用及无取消后完成。保留[多流水瓶颈研究](fp16-multipipeline-bottlenecks.md)中的并发写退化作为对照。

预期收益是可以独立验证调度策略，量化命令供给与执行端各自引入的停顿。主要风险是跨区信号扇出、组合反馈和重复保存状态。分别列出描述符、标签、指针、计数器位数与跨区控制线，数据缓存单列。第一阶段以行为等价为验收条件，第二阶段另报吞吐和成本。模块划分本身不构成提速或物理时序达标的证据。

## 2026-12-17 · 架构 A `/root` · 前端位置与独立推进

保留一个 SM 级 `TcScheduler` 作为逻辑边界。共享命令控制放在上游发射端与取数、分区展开之间。每个分区的本地控制靠近八条流水和 TMEM 端口，独立维护预约、到期发射、D 发送与连续确认前缀。各区只上报消费与完成事件，逐字确认和到期控制留在本区。单份作业描述并不要求四区同拍发射同一个列号。

[176 组回放](../docs/experiments/tc_scheduler/comparison.csv)中，44 组出现同拍不同批号。强制同步预约有 35 组推迟第二步首发，消费进度额外延迟一拍则有 47 组推迟退休。[定向反例](../docs/experiments/tc_scheduler/summary.csv)覆盖轮换暂停、四个不同列号、同拍多组写确认。先按原整链契约抽取并核对每拍事件，后续另测逐 K16 提交及队列深度。本轮未改默认模型。

## 2026-12-17 · 架构 A `/root` · 第一阶段已采纳

[前端](../docs/tc_frontend.md)采用一份组合译码、共享命令控制和四份本地发射控制。原始指令入口可独立驱动，整链适配器复用同一调度器。控制票据按区共用，各路数据留在执行端。[逐拍回放](../docs/experiments/tc_scheduler/trace.md)包含 253 次执行，预约、发射、发送、确认、退休和事务均与抽取前一致。详见[调度复审](../docs/tc_scheduler_audit.md)和[描述符审计](../docs/tc_descriptor_audit.md)。

第二阶段研究逐 K16 重叠提交与轻量记分牌。本阶段仍只有一份上下文，保留整链的跨步预取能力，不在原始指令入口预知后续指令。

## 2026-12-17 · 架构 A `/root` · 第二阶段实验完成

[逐条提交实验](../docs/tc_stream.md)使用显式选项，保留默认串行及整链入口。只有同形状、同 D、后续加载 C 的原始 K16 可在同一窗口重叠。每区仍靠连续确认前缀保证读后续 C 的安全，共享[记分牌](../model/cmodel/include/tc_frontend/scoreboard/tc_scoreboard.hpp)负责按序持有基址、汇合与释放标签。

连续八步的 64 个形状中，2 项有 24 个比整链慢，3、4、8 项均追平整链。建议将 3 项作为最小容量对照，保留 4 项评估非二次幂寻址和停收代价。迟到的下一条指令无法由更深队列弥补。后续可单独比较已完成标签与描述符分开排队，观察响应停收时能否早点释放槽位。见[归档](../docs/experiments/tc_scheduler/stream.csv)与[独立审计](../docs/tc_stream_audit.md)。

## 2026-12-17 · 架构 A `/root` · 四项窗口进入主线

[逐条提交](../docs/tc_stream.md)默认四项，三项作为容量对照，零项显式保留旧入口，整链契约不变。[独立审计](../docs/tc_stream_audit.md)核查了提前提交、响应停收和窗口复用。上游迟到与完成响应停收均为人为注入，列为集成验证条件。暂缓独立响应 FIFO，等真实接收端的反压造成可复现的阵列空拍再评估。

## 2026-12-17 · 用户提出，Codex 整理 · 多线程发射来源与 commit 归属

**待验证，待独立 A 审计。** 接入多个 Shader 发射来源时，轻量记分牌需要同时回答两个问题。下一条 MMA 何时能读同址 C？某次 `tcgen05.commit` 应等待哪些操作完成？

[PTX 发射粒度](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity)允许单 CTA 中任一线程发起完整 MMA。软件可固定一个线程，也可在选定的 warp 内用 [`elect.sync`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync) 选举。选举不会转移已发起操作的归属。按 [PTX 同线程跟踪规则](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions-implicit)，普通 `tcgen05.commit` 跟踪执行该指令的线程此前发起的适用异步操作。公开语义未规定必须采用哪种硬件记分牌。

- **发射来源。** Shader 在指令握手时提供逻辑线程标识，可用 CTA 实例、warp、lane 和上下文代次编码。用户响应 tag 可以重复，不能充当线程标识。首版可在[四项窗口](../docs/tc_stream.md)共享一份来源标识，减少逐项存储和比较成本，代价是切换来源时需要排空。
- **数据依赖。** 仅允许同一来源沿用[当前同形状、同 D、后续读 C 的追加条件](../model/cmodel/src/tc_frontend/scoreboard/tc_scoreboard.cpp)和本区连续退休前缀。跨线程即使同址也不能自动续链。首版保守串行，程序仍须满足 PTX 跨线程同步要求。不同来源也不能绕过对重叠 TMEM 区域的冲突检查。
- **完成归属。** 对普通 MMA 完成通知，按来源记录已发起序号和连续完成位置。`commit` 锁存本线程此前的序号上界及目标 mbarrier，达到上界后通知一次。其他线程和本线程后发的 MMA 均不计入本次范围。按四区实际退休更新完成位置，不能以宿主响应握手替代。跟踪状态须跨窗口排空保留，避免换源、槽位复用或迟到的 `commit` 丢失归属。
- **验证。** 让同一 warp 的 lane 3 发 MMA，lane 7 执行 `commit`，确认后者不能代收前者的完成。再测同一线程在两条 MMA 之间插入 `commit`，拖延第二条的写确认，第一条完成后应能独立通知。覆盖跨 warp 同 lane、重复 tag、换源同址、响应停收、复位与 CTA 槽位复用。对照现有单来源逐拍结果，另报来源状态位数和切换空拍。
