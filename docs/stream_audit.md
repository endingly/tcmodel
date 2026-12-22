# FP16 流式回写与 TMEM 独立审计

> 2026-12-17 归档说明　本文的接口、默认值和命令对应[迁移前的工作树](../.history/deprecated/fp16-sm8/README.md)。当前入口见[周期契约](cmodel_timing.md)。

2026-12-16 · 架构 A `/root` · 独立审计 A `/root/audit_stream` · 基点 `e32dcef` 加当前工作树。

## 设计初审

**通过，限每个切片逐 K16 写回、等同址全部 D 确认的方案。** 已检查[原始需求](../.agent_idea/tmem-bandwidth.md)、[原预约实验](guaranteed_c.md)、[单流水计算](../.history/deprecated/fp16-sm8/model/cmodel/src/resident_fp16.hpp)、[通道](../.history/deprecated/fp16-sm8/model/cmodel/include/pipeline_channel.hpp)与 [TMEM](../.history/deprecated/fp16-sm8/model/cmodel/src/tensor_memory.cpp)。本阶段的依据不覆盖多分区共同执行一条 MMA、跨步转发、任意停收已预约的 C，或 ASAP7 下的物理时序。

### C 信用与实际数据行

每路顺序送出和发射，每拍各至多一批。发送第 b 批请求的沿为 t，严格在 t+5 到达，t+6 可读。申请时只分配预约元数据。写入数据行时须确认上一代已在前一拍或更早取走。

| 计算阵列 | 最少提前拍 | 申请前未发射数上限 | 数据行 | 上一代的最迟发射 | 上一代的最迟取走 |
|---|---:|---:|---:|---:|---:|
| 八拍 | 2 | 2 | 3 | b−3 在 t−1 | t+4 |
| 十拍 | 0 | 1 | 4 | b−4 在 t−3 | t+4 |

八个信用覆盖从 t 到 t+7 的连续占用。两条路径最早在 t+7 读取 C，保留一拍余量。按任意请求停顿、任意发射停顿逐拍枚举单路状态。每个未消费批次记录请求年龄（六及以上合并）和到取走的剩余拍数（含未发射态），从空状态遍历所有合法的一拍转移至不再出现新状态。八拍和十拍分别遍历 1220 和 3566 个状态，无同一行读写冲突或提前取数。在其他约束不变时各减一行，第 7 拍和第 8 拍分别可触发覆盖。只放宽一批未发射数也会失效。无固定服务时应以未取走的批数限制预取，用完整有效位放行。

D 端不保证未来一定可送出。每次非弹性计算发射前都要有足够的确定存储容纳其结果。若发射决策先于同拍写请求送出，连续发射的无竞争下限为阵列延迟加两拍。即使正常运行 D 队列仅见一批，也不能据此缩减任意反压时的保底容量。

### TMEM 证据与限制

- 两客户端共用 1R1W 分区，MMA 口每方向 16 字，读 bank 优先，连续两拍不重复同组。须核查低五位异或、相邻列奇偶分半、同拍无重复 bank。单独枚举了 511 种起始列，每对相邻列和 32 个局部 lane 的 64 个字均落在不同 bank。接入、返回轮询与旧预约的假设一致。固定两拍 bank 延迟下，连续发出 16 字至少需该方向 48 项内部预留、请求和返回各 32 项。若寄存器路径要达每拍 64 字，相应数字为 192、128 和 128。
- [PTX ISA §9.7.18](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)规定逻辑二维地址与 warp 访问范围。核查非打包 `.32x32b` 的 32 个 lane、每 lane 的寄存器顺序、列界、失效分配及非法请求的写入原子性。硬件 bank 数、优先权和内部访问延迟属于工程假设。
- [公开微基准表 11](https://arxiv.org/pdf/2612.19167#page=21)的 33.18 加传输拍数拟合寄存器依赖读间隔，已含地址相关开销。整数近似应避免重复计入基础延迟，也不应套在 MMA 的 C 端口。[表 73](https://arxiv.org/pdf/2612.19167#page=60)记录 B200 的特定编译版本下 x64 和 x128 间隔约 76 和 108 拍，均比拟合高约 10.8 拍。宽指令需注明这一偏差。每拍 256 B 的拟合也不能证明读写可同时各达该速率。

## 实施复审

2026-12-16 · 架构 A `/root` · 独立审计 A `/root/audit_stream` · **通过，限上述流式主线与非打包 .32x32b 模型范围。**

- [共享发射逻辑](../.history/deprecated/fp16-sm8/model/cmodel/src/stream_job.hpp)和[供数](../.history/deprecated/fp16-sm8/model/cmodel/src/partition_feed.hpp)由[单流水](../.history/deprecated/fp16-sm8/model/cmodel/src/fp16_pipeline.cpp)及[分区](../.history/deprecated/fp16-sm8/model/cmodel/src/fp16_partition.cpp)使用。检查了按切片生成的行列偏移、标签、A 广播、初次覆盖、读点、写信用和逐字确认。实际行在响应到达时占用。失去[固定读保证](../.history/deprecated/fp16-sm8/model/cmodel/src/tensor_memory.cpp)时，发射检查 C 整批有效，并按数据行限制未消费读数。压力位 2 只阻止新预约，已预约的正常返回持续接收。
- 使用 `out/single-main/model/cmodel/` 的 Release 产物独立复跑[默认](experiments/tmem_bandwidth/stream.csv)、[32 bank](experiments/tmem_bandwidth/stream32.csv)、[来源轮询](experiments/tmem_bandwidth/stream_rr.csv)、[慢读](experiments/tmem_bandwidth/stream_slow.csv)与[寄存器搬运](experiments/tmem_bandwidth/warp.csv)五组。分别以 `stream_study full`、`--bank32`、`--rr`、`--slow`、`--warp` 后接分区号 0～3，各分区输出与各自归档逐字节一致。`fp16_study` 默认及 `--baseline` 也与[八拍](experiments/tmem_bandwidth/single.csv)、[十拍](experiments/tmem_bandwidth/single10.csv)一致。按元素数和 K16 步数重算了 520 个分区样本与 14 个单流水样本的 C/D 流量及 1.5 GHz 末确认吞吐。
- 补充夹具在第 3 分区运行 600 例 M32、N8/16/24/32、三步 K16，覆盖 1/2/7/8/32 个 C 信用、3/4 行 C、2/10/16 行 D、第三方读或写、初步覆盖或累加及混合压力。五种配置分别为默认、32 bank 读优先且 pending=48、默认降至 pending=47、读延迟三拍、32 bank 线性映射共享 1RW。每完成一个 16 行 K16 切片，仅读取被测 TMEM 的该区域，独立调用功能参考更新预期值。共 3600 次中间快照逐字相同，最终握手及流量检查通过。
- [功能接口](../.history/deprecated/fp16-sm8/model/fmodel/src/tmem.cpp)和[寄存器端](../.history/deprecated/fp16-sm8/model/cmodel/src/tmem_warp.cpp)另用非零分配基址、warp 2、不同列偏移、x1～x128 覆盖 8 条写与 165 条读。带返回压力及中途复位，重启后 173 条命令的标签、返回数据和最终整块快照均通过。读间隔按首个操作进入端口至完成可见测量，x1/x16/x32/x64/x128 分别为 34/41/49/76/108 拍。持续独立流实测上限与单次依赖延迟分开计量。模型未刻画 TMEM 内部真实布线、寄存器文件端口及容量、完整 PTX 同步协议或各编译器生成的地址依赖。维护在途操作的模拟向量不应计入物理 TMEM 容量。
