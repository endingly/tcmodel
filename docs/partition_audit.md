# 单分区双 FP16 流水独立审计

> 2026-12-17 归档说明　本文的接口、默认值和命令对应[迁移前的工作树](../.history/deprecated/fp16-sm8/README.md)。当前入口见[周期契约](cmodel_timing.md)。

2026-12-16 · 架构 A `/root` · 独立审计 A `/root/partition_review` · 基点 `e32dcef` 加工作树中的双流水实现。

**实施复审通过。** 已核对[分区实测报告](dual_partition.md)中的满宽和跨块计时表、共享 A 反例、三种列对顺序以及第三方竞争统计。范围为一份封闭作业在一个分区内沿 N 分工、共享 A、独立发射、C/D 共用一个 MMA 端口，以及显式 AB+C 预取实验。既有单流水仍可单独构建运行。四分区并发、外部搬运、ASAP7 物理时序均不在此结论内。

## 初审与复核

[设计提案](../.agent_idea/fp16-dual-partition.md)在初审时明确按当前四行组首行计算列对置换。独立枚举 630 个区域和 −16 至 16 拍偏移，检查每个输出恰好访问一次、每批八个 bank 各不相同。旧同序 N32 晚一拍的冲突数原记成 31/31，已改为 0/31。新置换在请求序号差模四为二时仍有冲突。P1 晚两拍，连续流 N32 有 30/30 组重叠冲突，N24 有 16/16。真实仲裁会改变相位，例如 N32、K16、加载 C、P1 延后两拍发射的 row 实验只有一次 D 发送冲突。

- 核查[发射与返回](../.history/deprecated/fp16-sm8/model/cmodel/src/fp16_partition.cpp)、[供数](../.history/deprecated/fp16-sm8/model/cmodel/src/partition_feed.hpp)、[阵列](../.history/deprecated/fp16-sm8/model/cmodel/src/resident_fp16.hpp)和[分区仲裁](../.history/deprecated/fp16-sm8/model/cmodel/src/tensor_memory.cpp)。组内顺序零触发四行 A 采样，B、C 和 D 用同一置换列。A 槽等有效消费者全部完成后再用。N24 的两路扫描速度不同，同槽异行组须轮询。
- 端口 0 每方向每拍注入至多 16 字，返回可跨批。读响应按路、批次、字号、块及分配代次组装，每路每拍每个字号只写一次，碰撞保留 FIFO 后缀。末步按批预留出口，送写后释放队列信用，按字收齐标签确认后才换块。端口 1 的第三方使用另一份分配。
- AB+C 允许本块初值收齐、发射游标进入末步后请求下一块 C。K16 时请求可早于本块首发。本地累加器每行在本块该行末步结果产生后的下一拍起才可装入新 C。两路全部确认后才切换计算。M32N32K16 加载 C 时，单预取 A/B 和排空对照同为 168 拍，AB+C 为 130 拍，块间空拍从 52 缩到 14。数据来自[主表](experiments/dual_partition/sweep.csv)，计到末次写确认。
- 每分区输入 3 KiB、累加 2 KiB、出口 1 KiB、两路各八批 C 组装 0.5 KiB，共 6.5 KiB。另需队列、信用、标签、掩码、仲裁和阵列寄存器。M16N32 的 2 KiB 原位结果占用全 SM 的 32 列预留 16 KiB。该测试入口假设唯一作业分配者，不能据此推断多分区共享分配的并发正确性。

## 独立执行

GCC 15.2 Release、SystemC C++20、SoftFloat 配置的 8 项回归全部通过，包含两个包测试。两种单流水的七行结果各与[八拍](experiments/dp16_lza/native_c.csv)、[十拍](experiments/dp16_lza/native_baseline.csv)历史 CSV 字节相同。独立运行[研究驱动](../.history/deprecated/fp16-sm8/model/cmodel/examples/partition_study.cpp)的四个分区编号，每次一分区，各 246 行，全部与主表相同，SHA-256 为 `bb797bdd7cc43f0b68da8c2b43d8f2111d6ab458d0f1d7c917dfeed96d3b814b`。逐行复算 A/B 及 C/D 字节数、发射和确认吞吐、末结果与退休时刻。1.5 GHz 只用于换算。

另编写独立临时夹具，以任意精度整数求每个 K16 的精确点积，按最近偶数保留 28 位有效数，再将根与初值或上步结果在 FP32 最小格点相加并舍入。逐字核对 fmodel 与实际握手输出，按每路发射队列逐拍核对 t+8 返回。六种环境各 206 份作业，合计 1,236 份、629,760 个 FP32 元素、349,632 个 4×2 批次。Release 和开启 UBSan、libstdc++ 断言的构建各完整执行一次，结果一致。

输入覆盖 M16/32、N8/16/24/32、覆盖与累加、根舍入中点、逐步抵消、特殊值和满容量。每种环境在 18 个时点注入复位，完整作业均使用相同外部 tag，响应保持九拍后接收。检查整片 TMEM 占用时的入口阻塞、在途切换配置的拒绝、组装深度 1/2/4/7/8/16/32、不同错峰和暂停。两组另有第三方每方向每拍尝试注入 19 字，分别完成每方向 1,300,094 和 1,302,602 字。两组将 SMEM 读和 TMEM MMA 宽度降至 7 字，加长访问延迟，其中一组进一步把分区 0 的读返回通道缩到 3 字。均无丢失、结果错误或超时。有限压力测试不证明任意负载下无饥饿。

## 追加反例

用研究驱动的 `Bench(2)` 和 `make_request(32, n, k, true)`，取 N=8/16/24/32，K=16 到 128 步长 16，skew=0，peer 和 pressure 各取 0/1，逐次复位。对每个组合调用 `Bench::run`，依次测默认 AB、AB+C、AB+C 复制 A、AB+C 锁步、AB+C 深度 16。除指定开关外均沿用分区默认配置。共 128 组、640 次。见[追加扫描原表](experiments/dual_partition/audit.csv)及[回放脚本](experiments/dual_partition/audit.py)。

- 相比 AB，AB+C 到末确认有 120 组缩短、8 组相同。AB+C 下深度 16 相比 8 没有改善。主表 M32N32K32 加载 C 时，深度 4 需要 231 拍，深度 8 需要 194 拍。
- 复制 A 只在 M32N32K128、pressure=1 的两组有收益，第三方开关均从 919 降至 915 拍。共享 A 省 1 KiB，但存在性能代价。锁步在 32 组更慢。主表中前 160 拍互补停收，独立发射到末确认 369 拍，锁步 430 拍。
- 主表强制 C 返回与 D 确认停收时，端口累计阻塞 114 次。第三方最大连续无授权间隔为零仍可有单字延迟，例如该负载的最长第三方响应时间为 17 拍。长期稳态两路连续满发的 768 GFLOP/s 不能代表整个作业的完成速率。

## 复现

回放脚本仅在临时目录替换研究驱动的负载集合，保留原握手、时钟、流量检查和 CSV 导出。需要已构建的 Release 静态库和 C++20 SystemC。用实际路径替换下列示例，脚本逐字节对比追加扫描原表，已复跑通过。

```bash
B=out/partition-audit/build
S=/tmp/tcmodel_systemc20_install
python3 -B docs/experiments/dual_partition/audit.py "$B" "$S" --output "$B/audit-replay.csv"
```

临时整数参考、独立握手测试和日志保留在本机 `out/partition-audit/`。主表可在启用 cmodel 的构建完成后运行 `model/cmodel/partition_study 0` 至 `model/cmodel/partition_study 3` 分别重建。审计未修改被审文件和 Git 暂存区。
