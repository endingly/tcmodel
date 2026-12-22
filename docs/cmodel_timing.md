# FP16 周期模型契约

[分级数值原理](math/README.md) · [对齐与位权](math/reduction/alignment.md) · [尺度读包与预约](math/scaling/service.md)

当前提供单 SM 的 32 流水驻留作业入口和独立单流水入口。两者默认使用[十拍切分](tc_ten_cycle.md)，构建时可用 `TCMODEL_FP16_EIGHT_CYCLE=ON` 选择八拍对照。两个入口共享算术实现，按各自的存储时序发射。单 SM 由[译码与调度前端](tc_frontend.md)统一管理，每区共用一份预约票据，各路保留独立的 C 数据行。

[多精度算力目标总表](blackwell_compute_targets.md#多精度-dp16-算力目标总表) · [单流水硬件图](fp16_lane.md) · [独立入口实测](single_fp16.md) · [功能语义](fmodel.md) · [SystemC 接口](../model/cmodel/include/fp16_pipeline.hpp) · [驱动](../model/cmodel/examples/fp16_study.cpp)

显式设置 `TCMODEL_TC_EARLY12=ON` 可构建[十二拍多精度 SM 研究候选](../.history/dp16/docs/dp16_early12.md)，与八拍开关互斥。该配置扩展原始指令入口，采用 F+5 提前接收 C、F+12 产出 D、每区 D15；独立单流水仍默认十拍。以下默认时限与资源描述不套用于此候选。

[块缩放阶段 A](../.history/dp16/docs/dp16_scale_shadow.md)只在十二拍测试驱动中并联尺度供数与时序代理。如需真实 K32 单块执行，显式开启 `TCMODEL_TC_MX32=ON`（包含十二拍）。在原始指令提交前用 [set_scale_allocations](../model/cmodel/include/sm/tc_sm_datapath.hpp) 绑定两侧预初始化、只读的整列句柄，在响应握手前保持有效。A1 在预约前与 C 分时读取尺度；F+5、F+12 不变。详见[阶段 B 数值、周期和局部 STA](../.history/dp16/docs/dp16_mx32.md)。

[阶段 C 双块候选](../.history/dp16/docs/dp16_mx64.md)用 `TCMODEL_TC_MX64=ON` 启用，包含 MX32 能力。K64 E2M1 以两个 block32 独立缩放，S6～S7 进行双块合并和抵消恢复，仍于 F+12 产生 D。每步每行 A 或每列 B 仍按一个 32 位尺度字读取，ID 选其中相邻两个字节。

[四块 UE8M0 周期候选](../.history/dp16/docs/dp16_r78_sm.md)用 `TCMODEL_TC_R78=ON` 启用，包含双块能力。A1 原字的四个字节按 K 顺序全部使用。D12n 从 F+5 收到的同批 C 生成第五项，在 F+12 产生 D；不重复加 C。指令族相同但组数改变时须排空换窗。此配置不开放 UE4M3。周期验证与 [ASAP7 局部图](../.history/dp16/docs/dp16_r78_hw.md)是不同证据。

[D.2-A 周期候选](../.history/dp16/docs/dp16_ue4_sm.md)用 `TCMODEL_TC_UE4=ON` 启用，包含 R78。四组 UE4M3 与 UE8M0 可同窗，按每步描述符及每批票据解释尺度。S6 形成四个块乘积的双行，S7 各自做 [20 位 CPA](math/four-block/ue4-products.md) 和细移，S8～D 共用 D12n。C 仍于 F+5 返回、F+7 复核，D 在 F+12 入队。只读尺度的非法高填充位在对应预约时报错，晚发现时不回滚先前批次。

## 物理时序评估基准

**本工程的物理时序评估统一采用 ASAP7 标准单元库。** 单流水和多流水方案均按此基准进行综合映射和静态时序分析（STA）。报告中注明所用库版本、工艺角、电压、温度、时钟约束及布线寄生参数的处理方式。

周期模型按 1.5 GHz（周期约 666.7 ps）换算吞吐。能否达到该频率以 ASAP7 下的时序分析结果为准。[历史 Nangate45 实验](../.history/deprecated/docs/dp16_lza.md)仅保留作对照。

## 单流水请求和退休

每个 `Fp16Pipeline` 同时接收一份封闭作业。请求使用 `MmaRequest`，在功能合法性要求之外只接受 `a_source=smem`、`step=0`、`steps=1`。保留的 chain_id 不用于调度。空闲且请求合法时 in_ready 为真。上升沿 valid 与 ready 同时有效才传输。等待接收时上游需保持请求，提交非法有效请求会报告 SystemC 错误。

接收沿保存矩阵，按 K16 步初始化 SMEM 中的 A 行与 B 列，并按需初始化 TMEM 的 C。作业按行优先遍历至多 16×16 的块，完成本块全部 K 才切换。每一个 K16 都写回 TMEM，收齐本步 D 的逐字写确认才能在该块继续或换块。整份作业完成时导出 TMEM 只读快照作为响应，保留形状与 tag。初始化及快照导出均不计拍。输出停收时保持响应和 TMEM 分配直到握手。退休后的下一上升沿才能接收新作业。高电平复位屏蔽握手，在上升沿清空在途状态和统计，不回送已取消的结果。

## 单流水发射契约

[流式内核](../model/cmodel/src/single_stream.hpp)使用 SMEM 双槽预取，先 B 后 A。四行 A 和两列 B 齐备、D 有空信用、C 读满足时限时才发射。每路每拍至多一批 4×2×16，四行 A 在同一行组内复用。八拍对照在发射前至少两拍请求 C，发射后第 5 拍取 C，第 6 拍 FP32 加法，第 8 拍产出 D。十拍主线可在发射沿请求 C，第 7 拍取 C，第 8 拍加法，第 10 拍产出 D。覆盖模式只省去首步 C。收齐该切片全部 D 确认后下一沿才可读下一步 C。整个过程只保存一次性 C、待发送 D 及控制状态。

单流水自带存储，只用第零分区，按至多 16×16 分块。`statistics()` 的计数累计到复位，时间戳跟踪最近一次请求，复位解除首拍为 0。统计从接收沿到末次确认，另列响应握手时间。独立实例不共享存储。

## 单 SM 的 32 条流水

[公共入口](../model/cmodel/include/fp16_sm.hpp) · [调度实现](../model/cmodel/src/tc_frontend/scheduler/tc_scheduler.cpp) · [供数](../model/cmodel/src/sm/sm_feed.hpp) · [示例和回归](../model/cmodel/examples/sm_study.cpp) · [独立复核](fp16_sm32_audit.md)

`Fp16Sm("sm", smem, tmem)` 一次握手提交一份同址 SS 作业，独占一个 SMEM 客户端和每区的 TMEM 端口 0，存储和计算共用时钟与复位。只接受 `step=0, steps=1, a_source=smem`，整链 K 是正的 16 倍数，N 为 8～256、步长 8，A+B 不超过 256 KiB。接收沿分配并导入 A、B 与可选 C。分配管理器须唯一，容量不足时拉低 in_ready。最后一组按序退休后释放 SMEM，读取 D 快照，响应握手才释放 TMEM。复位取消整份请求，所有通道和分配同时复位。没有跨外部请求的在途重叠。

每区八条十拍流水，每路八个 DP16，单拍输出覆盖 4 行 × 2 列。分区 p 负责 M/4 行，按列对递增。M128 时使用全部 32 路。M64 时只使能各区前四路，逻辑行 `16p+r` 映射到 TMEM 的 `32p+r`，仍按整列分配。分配宽度为覆盖 N 的最小二次幂，至少 32 列。

- **SMEM** 每 SM 256 KiB，默认 32 个 4 B bank，合计 128 B/拍。每步按 A 行、B 列存放。各区保留 32 行 A 与 12 对 B，64 B 广播级把 B 送入四区。最慢消费者释放 B。四区均已将首对对应的 A 锁入 S0 后可预取下一步 A。入口积压超过 32 字时，本作业改为当前步 B 请求发完再预取 A。
- **TMEM** 每 SM 256 KiB，四区各 32 个 256×64 bit bank。映射为 `(local_lane ^ ((column >> 1) << 2)) & 31`。MMA 和 warp 各有一读，共享一个按 bank 轮询的写口。队首相邻同分配的互补半字可合并。先提交到期写，再采样读。授权至到期三拍，每个客户端每方向 256 个逻辑字的内部信用，接口每方向每拍上限 64 字。MMA 返回通道至少 128 字。端口 1 可接 [TmemWarpPort](../model/cmodel/include/tmem_warp.hpp)。这些是工程假设。
- **预约** 每区用 11 拍预约历史驱动八路共享使能，保留 9 份 C 预约信用和 13 份整组 D 信用。分区统一控制两行 C 与十三行 D，各路保留 256 bit 切片。同沿复用 C 行时，所有流水先锁存旧值，再回填新批。第 t 拍预约 C 并扣 D 信用，t+1 发射，t+2 在 bank 采样，t+6 接收 C，t+8 取 C，t+11 产出 D。D 发送后归还信用。八拍对照在 t+3 发射。十拍主线把四区最小发射游标延后两拍再给 A/B 回收逻辑，正常推进时两者均最早在 t+4 回收。覆盖仅省首步 C。分区 p 的暂停输入占 5 位，最低三位任一置位阻止新预约，第 3 位暂停 D 确认回收，第 4 位暂停 D 发送。已预约的发射和 C 返回照常推进。
- **跨步依赖** 每区独立跟踪 8 组未退休列对。M128 每组 64 个确认字，M64 每组 32 个。只有队头收齐才推进，每拍最多一组。绝对批号 b 从零开始，已退休 r 组时只允许预约 `b < r + N/2`。无局部累加、转发或跨步合并舍入。
- **净载荷** 满配 A、B、C、D 分别 4、3、2、13 KiB，合计 22 KiB。另计广播 64 B 和 S0 共 6 KiB。尚未计入通道、标签、控制或算术寄存器。每区 8 个 7 位确认计数器，四区共 224 bit。模型的去重位图和统计记录只用于验证。

详见[分区共享控制与 C2](tc_lane.md)。满宽的[阵列寄存与运算单元预算](tc_array_budget.md)已包含 S0。[供数压力对照](tc_supply.md)另列接口数据容量、并发读写与跨步预取保护的实验，默认仍按整窗保持保护。

### 逐条 K16 提交

原始描述符入口 `TcFrontend("frontend")` 默认使用[四项同址 K16 指令窗口](tc_stream.md)。也可显式指定深度 1、2、3、4、8，容量计至逐条响应握手。深度 0 保留旧串行行为。各区只使用沿前已经接受的指令。四区对一步都按序退休后产生该步响应，后继可能已写回部分列。调用方需等全部同址指令完成再读取最终矩阵。`Fp16Sm` 仍使用整链接口。

### 计时和复核

`cycles/accepted/retired` 累计到复位，`accept/retire` 为最近作业的全局握手拍。每条 K16 的 `first/last/ack` 以接收沿为 0，分别统计最早发射、最晚发射和四区全部按序退休。每个分区的 `booked/issued/sent/retired` 依次表示累计预约、发射、D 发送和按序退休的列对数。`issue_cycles[i]` 记录恰有 i 路发射的拍数，`max_full_run` 只统计 32 路持续满发。M64 可看 `issue_cycles[16]`。

M128N256 无竞争时，K16、32、48、336 分别为 184、312、440、2744 拍。K32 第二步首发为第 168 拍（八拍对照为第 170 拍），第一步直至第 184 拍才全部退休。按 1.5 GHz、每 MAC 两次运算，理论上限 12,288 GFLOP/s，实测模型吞吐用 `3MNK/ack` 换算。初始化、校验导出、响应停收、TMA 和外存耗时不计。持续 SMEM 争用与并发独立 128 KiB TMEM 写使 K32 分别升至 409 和 391 拍。

```bash
./out/build/linux-gcc-release/model/cmodel/sm_study
python3 scripts/check_fp16_sm.py ./out/build/linux-gcc-release/model/cmodel/sm_study
```

[回放脚本](../scripts/check_fp16_sm.py)从[原始数据](experiments/tmem_bandwidth/tmem_chain.csv)选择 `chain=3,ports=1` 的 176 个作业，对照 10 项时序、流量和资源指标。十拍按实际发射时间提前两拍核对，八拍构建须加 `--eight`。示例对每个作业逐字核对 FP32。旧 `Fp16Partition`、八流水 `Fp16SmConfig`、TS 时序与其他端口实验移至[独立归档](../.history/deprecated/fp16-sm8/README.md)，旧实验和反例见[跨步报告](tmem_chain.md)。
