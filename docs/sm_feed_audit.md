# 八流水默认切换及 SMEM 装填独立审计

> 2026-12-17 归档说明　本文的接口、默认值和命令对应[迁移前的工作树](../.history/deprecated/fp16-sm8/README.md)。当前入口见[周期契约](cmodel_timing.md)。

2026-12-17 · 架构 A `/root` · 独立审计 A `/root/audit_smem_feed` · 基点 `e32dcef` 及[均分尾列候选](sm_tail_audit.md)工作树。

## 设计初审

**通过。** 支持将均分尾列设为八路默认，保留先 B 后 A 的原供数顺序。另四种装填作为候选比较。维持八拍算术、逐 K16 根值和 FP32 舍入、每路 8 个 C 信用与 3 行 C 数据及 16 行 D 数据、每 SM 12 KiB A/B 双槽、SMEM 和 TMEM 各 256 KiB。所有供数模式使用同一组地址。每拍 SMEM 最多读取 32 个 32 位字，每个目标 A、B0、B1 的写口各允许一条向量的全部或部分字。转发、指令队列和局部累加均未引入。

- [功能存储](../.history/deprecated/fp16-sm8/model/fmodel/src/tmem.cpp)的整条 K16 接口按显式布局读写，运算独立遍历逻辑矩阵。分工和周期参数仅由[周期实现](../.history/deprecated/fp16-sm8/model/cmodel/src/fp16_sm.cpp)负责。
- 需要检查 24 列时外侧两组与中间 8 列的 B 路由，以及外部客户端打散返回后 B 分发级的实际接收量。评审发现原实现仅检查单槽单目标写口，两个槽可同时有返回。例如单 bank 热点下，M64N112K32 的 striped 曾在一拍接收 17 个 B 字。另测 M64N40K48 的 packed 在六个轮转热点和混合反压下接收 19 字。按原广播净数据预算需修改。
- 架构 A 已为所有广播模式加入每拍 16 个带标签字的接收上限，并在队头反压。此处 64 B 指数据位，分字标签、路由和布线另计，可能涉及多条向量的碎片。单播对照保留 32 个字。非法策略枚举及配对装填与不兼容尾块或单播组合均在配置时拒绝。

## 实施复审

**通过。** 复核含 `packed_tail` 的五组实现。修复后的广播模式满足上述约束。独立复跑[新默认 163 行](experiments/single_fp16/sm_columns.csv)、[原 fixed 163 行](experiments/single_fp16/sm.csv)、[尾块对照 1,002 行](experiments/single_fp16/sm_tail.csv)和[装填 940 行](experiments/single_fp16/sm_feed.csv)，与归档逐字节一致。按 1.5 GHz、接收至末次 D 确认复算装填表各行的吞吐和请求拍数、A/B 实际读取字节数及 B 本地写量。与上次均分列实验重合的串行组也逐项核对。

1. 对五种调度各 64 个 K32 形状直接采集 SMEM 请求，使用非零、随形状变化的 4 B 对齐基址，独立按实际字节地址检查 bank、分区、列范围、K 步和目标写口。320 个作业共 126,336 个有效请求拍、3,225,600 字，无遗漏、重复或同拍 bank 冲突。打包面板每拍恰好使用 32 个字。此项检查无外部争用下的请求生成。
2. 对功能存储另测 M64 连续、四分区低半区和高半区，以及 M128，覆盖所有 N。采用非零分配基址、可用时设置列偏移、随机保护字以及含特殊值的输入。每例先覆盖再累加两次，按旧 16×8 功能接口分块求参考，整分配 384 次比对均通过。另有 768 次越界、非法半区或非法 N 调用均拒绝，分配内容不变。
3. 独立压力驱动覆盖五种策略、64 个 M/N、整指令或逐面板排空，共 640 个 K48 作业。外部 SMEM 每拍尝试读六个字，bank 为 `(3*j + 7*floor(t/31)) % 32`，j 从 0 到 5。四个 warp 另对独立 TMEM 区域并读或并写，四个分区施加错峰暂停。复核 1,920 个 K16 边界的 C/D 字数和全分配快照，包括未用 lane 和补齐列。所有结果与按逻辑坐标切分的 16×8 功能参考一致，B 广播级峰值不超过 16 字。功能参考共用算术内核，此处检验存储映射、调度及边界。快照仅供校验。

## 性能判断和反例

- 无竞争、首步加载、K32 下，paired 和 packed_tail 相对 serial 各有 27 个形状缩短、37 个持平，未观察到退化。packed_tail 相对 paired 有 19 个缩短、44 个持平、1 个退化。M64N16K32 用 79 拍，paired 为 78 拍。单独提早首发或减少装填拍数无法保证末确认也提前。
- M128N256K32 全打包由 1,024 个请求拍降到 768 个请求拍，最终仍是 1,078 拍，第一次发射由第 25 拍提前至第 11 拍。八路满发总拍数从 1,024 变为 1,017。满宽收益不能按请求拍数差计算。
- SMEM bank 0 持续争用时，packed_tail 相对 serial 为 46 胜、16 平、2 负。M64N136 与 M128N136 分别多用 2、8 拍。独立混合压力下，整指令排空的 packed_tail 相对 serial 为 9 胜、42 平、13 负，M128N200K48 的末确认由 4,124 推迟至 4,184 拍。压力输入不代表日常分布。
- 支持将 packed_tail 作为优先候选，同时保留 paired 作为较简单的对照。上述证据未覆盖 TMA、真实软件请求时序、任意共享流量、ASAP7 下的逻辑面积或广播网络物理时序。

## 复现

独立驱动及修前反例记录置于本地 `out/sm-feed-audit/`。仓库内[实验驱动](../.history/deprecated/fp16-sm8/model/cmodel/examples/sm_study.cpp)可按下列命令重跑归档。

```bash
B=out/single-main
D=docs/experiments/single_fp16
cmake --build "$B" --target sm_study
"$B/model/cmodel/sm_study" > "$B/audit-main.csv"
"$B/model/cmodel/sm_study" --fixed > "$B/audit-fixed.csv"
"$B/model/cmodel/sm_study" --tail > "$B/audit-tail.csv"
"$B/model/cmodel/sm_study" --feed > "$B/audit-feed.csv"
cmp "$B/audit-main.csv" "$D/sm_columns.csv"
cmp "$B/audit-fixed.csv" "$D/sm.csv"
cmp "$B/audit-tail.csv" "$D/sm_tail.csv"
cmp "$B/audit-feed.csv" "$D/sm_feed.csv"
```
