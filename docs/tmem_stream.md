# TMEM 主线与 B200 公开数据校准

> 2026-12-17 归档说明　本文的接口、默认值和命令对应[迁移前的工作树](../.history/deprecated/fp16-sm8/README.md)。当前入口见[周期契约](cmodel_timing.md)。

2026-12-16 · [周期契约](cmodel_timing.md) · [功能接口](fmodel.md) · [实现](../.history/deprecated/fp16-sm8/model/cmodel/src/stream_job.hpp) · [实验驱动](../.history/deprecated/fp16-sm8/model/cmodel/examples/stream_study.cpp) · [独立审计](stream_audit.md)

八拍单流水和单分区双流水默认每个 K16 都从 TMEM 读 C、向同址写 D。覆盖首步省读。对当前内部切片先收齐全部 D 确认，下一拍才可继续。没有私有累加器、D→C 转发或跨请求 scoreboard。十拍单流水保留为同条件对照。

## 公开依据和工程假设

| 依据 | 可以据此建模的行为 | 未据此推断的内容 |
|---|---|---|
| NVIDIA [Blackwell 技术白皮书 V2.1 第 8 页](https://dam-cdn.nvd.orangelogic.com/AssetLink/gl2l4l4812s5fw0p614s6i8bv6mi3vx5.pdf#page=8) | 第五代 Tensor Core 的架构背景与数据类型 | 内部 bank 数、MMA 读 C 延迟和写回队列 |
| [PTX ISA §9.7.18.1](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)、[B200 微基准 §IV.A](https://arxiv.org/pdf/2512.02189#page=4) | sm_100a/f 的 CTA 逻辑视图为 128 lane × 512 列 × 32 bit，工程使用每 SM 256 KiB 共享容量，整列分配粒度为 32 列 | 四个区块是否在芯片上对应四块独立 SRAM |
| [PTX 寄存器访问限制](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-tensor-memory-ld-st-access-restrictions)、[访问排序](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions) | 同一 warpgroup 的 warp 0～3 各能访问连续 32 个 lane。同 warp 的 MMA 在 CTA 组规模、累加器地址与形状相同时具备相应的读写顺序保证 | PTX 没有要求每个内部切片都排空。这里的全确认是保守实现选择，程序不能依靠任意时刻的显式 ld 观察 MMA 进度 |
| [Dissecting NVIDIA Blackwell 表 11](https://arxiv.org/pdf/2612.19167#page=21)、[表 73](https://arxiv.org/pdf/2612.19167#page=60) | 显式寄存器搬运按每子分区 256 B/拍的拟合上限建模，依赖读间隔按指令宽度校准 | 不能把该速率当作 MMA 专用读口宽度，也不能推定能同时读写各 256 B/拍 |
| [同文表 17](https://arxiv.org/pdf/2612.19167#page=27) | 并发搬运与 MMA 会互相影响，需保留共享资源竞争 | 表中是不同 warp 数和指令组合的整 SM 结果，本文没有拟合其全部降速比例 |

### 功能和时序分界

[fmodel](../.history/deprecated/fp16-sm8/model/fmodel/src/tmem.cpp)负责整列分配、二维寻址、原始字读写、单步 K16 累加以及非打包 `.32x32b.xN` 的寄存器排列。cmodel 按实时时钟发送每一个字，始终检查分配、分区和地址。MMA 和显式搬运使用同一个功能存储。读值在 bank 授权沿采样。写在授权两拍后提交，同拍读可见新值。写确认停收不会推迟已经到期的提交。见[同址读写反例](experiments/tmem_bandwidth/visibility.csv)。该读写顺序是模型定义。

[默认构造](../.history/deprecated/fp16-sm8/model/cmodel/include/tensor_memory.hpp)选择 `TensorMemoryConfig::blackwell()`。每 SM 四个分区，分区内以 64 个 32 位 1R1W bank 实现吞吐上限。使用列奇偶选上下半区，低五位取 `(local_lane XOR (column << 2)) & 31`。两相邻列和 32 个 lane 可同时覆盖 64 个 bank。原 32 bank 配置通过显式传入 `TensorMemoryConfig{}` 保留。两种配置的总容量均为 256 KiB。64 bank、列映射、两拍阵列延迟和仲裁均是工程假设。

- MMA 独占端口 0，读写各最多 16 字/拍。显式搬运用端口 1。分区每方向接入、授权和返回分别不超过 bank 数。接入、返回和写授权按来源轮询，读授权优先 MMA。MMA 读每拍每路至多一批，同拍互斥并避开上一拍已用的低位 bank 组，保留第三方服务机会。
- 每客户端每方向内部候选和在途合计 192 字，请求及响应通道各 128 项。三代 64 字才能覆盖持续满宽的阵列等待。通道释放的名额到下拍才可重用。阵列内的存储成本与事务队列成本单列。
- 保证读 C 的条件为指定映射、独占空闲的 MMA 入口、双端不超过两个来源、1R1W、MMA 读宽至少 16 字、内部至少 48 项、读响应通道至少 32 项、固定两拍读延迟、持续收取已预约数据。两个来源还需要 MMA 读优先。检查见 [fixed_mma_reads](../.history/deprecated/fp16-sm8/model/cmodel/src/tensor_memory.cpp)。其他配置会按实际 C 行限制在途请求，等八个字到齐才允许计算，吞吐会降低。

### 显式 warp 搬运

[TmemWarpPort](../.history/deprecated/fp16-sm8/model/cmodel/src/tmem_warp.cpp)按指令顺序返回。空载荷是读，写载荷按寄存器序号再按线程排列。每拍至多传两个完整列的字数。相同方向的独立操作允许重叠，换方向前排空。调用者要保持分配并处理跨引擎依赖。读从引擎接收请求至结果在输出通道可见计时，含数组返回和指令固定项。写确认只模拟事务完成。

| .xN | 搬运字节 | B200 公开依赖读间隔（拍） | 模型读（拍） | 模型写确认（拍） |
|---:|---:|---:|---:|---:|
| 1 | 128 | 34.179 | 34 | 6 |
| 2 | 256 | 插值 | 34 | 6 |
| 4 | 512 | 35.178 | 35 | 7 |
| 8 | 1024 | 插值 | 37 | 9 |
| 16 | 2048 | 41.177 | 41 | 13 |
| 32 | 4096 | 49.175 | 49 | 21 |
| 64 | 8192 | 76.01 | 76 | 37 |
| 128 | 16384 | 108.01 | 108 | 69 |

[周期实测](experiments/tmem_bandwidth/warp.csv)采用表 11 的 33.18 拍固定项取整加上 `ceil(bytes/256)`。表 73 的 B200、nvcc 13.1 在 .x64 和 .x128 多约 10.8 拍，单独加 11 拍。基础读已包含 5 拍请求到回收和 1 拍结果通道，回收后仅补 28 或 39 拍。拥塞另计。独立流测量最后 31 个完成间隔，.x1 每拍 128 B，其余达到 256 B/拍的传输上限。这个生成器没有模拟真实 warp 的指令发射和寄存器依赖，不能将上限当作实机单 warp 持续吞吐。

引擎有 40 个在途操作描述和各 8 个输入输出项，用于分离数据传输与依赖读时延。模拟器按操作保存寄存器映像，若 40 项均为 .x128，描述中的载荷最多为 640 KiB。这里没有据此增配 TMEM，也没有建立物理寄存器文件容量或端口预算。尚未覆盖打包、其他 fragment 形状、完整的 wait/fence/mbarrier、跨 CTA 协议和多分区共同发射。

## 预约与物理行分离

每批 8 个 FP32，32 B。下表以 C 请求成功发出为 t，列出最早沿。C 占用请求信用时不覆盖旧数据，真正写入物理行时核对归属。C 取数与 36 位根锁存在同拍，随后做 FP32 加法。

| 事件 | 八拍 | 十拍 |
|---|---:|---:|
| 申请 C | t | t |
| 计算发射并保留 D 信用 | t+2 | t |
| C 接入 / 授权 | t+1 / t+2 | t+1 / t+2 |
| 返回到达 / 可读 | t+5 / t+6 | t+5 / t+6 |
| 取 C / 释放 C 信用 | t+7 / t+8 | t+7 / t+8 |
| 出 D / 送往 TMEM | t+10 / t+11 | t+10 / t+11 |
| D 提交 / 确认 | t+15 / t+16 | t+15 / t+16 |

八拍每路 8 个请求信用，3 个 256 bit 数据行。申请批 b 前必须有空信用且已送出但未发射的批数小于 3。若 b≥3，旧批 b−3 最迟在 t−1 发射，至迟于 t+4 完成取数，t+5 可写新行。十拍保留 4 个数据行，未发射数小于 2，保证 b−4 最晚 t−3 发射，也在 t+4 取完。发射和新预约均可暂停，已经预约的返回不能被拒收。任意停收会破坏时限，见[故障注入](guaranteed_c.md)。

D 每路默认 16 个信用和 16 个物理行。发射前保留，成功进入写请求通道才归还，之后逐字跟踪确认。正常连续发射的最小信用为阵列延迟加 2，原因是出结果后下一拍才可送出，信用又要到下一拍才能被发射使用。统计的 D 信用峰值按拍末计，八拍稳态可为 9，配置 9 仍会缺信用。任意写反压时非弹性阵列内所有结果都必须有落点。

默认每路 C/D 数据为 96+512=608 B，双流水合计 1,216 B，较 [8 行 C 的预约原型](guaranteed_c.md)减少 320 B。十拍每路为 640 B。不计 A/B 面板、输入保持寄存器、状态位、标签、通道和阵列寄存器。

## 性能与回归

按 1.5 GHz，每次乘加 2 FLOP。计时从接收至末次 D 确认，包含 A/B 装填与各步排空，排除宿主初始化、只读快照、响应端停收和第三方最后排空。SMEM 与 TMEM 各 256 KiB。每行测一个分区。M16N32 只表示内部分区切片。未做 RTL、ASAP7 时序或整 SM 吞吐验证。

| M16N32，加载 C，128 步 | MMA 确认拍数 | GFLOP/s | 窗口内第三方授权字数 |
|---|---:|---:|---:|
| 64 bank，无竞争 | 6166 | 510.17 | 0 |
| 64 bank，持续 .x16 读 | 6166 | 510.17 | 304320 |
| 64 bank，持续 .x16 写 | 6277 | 501.15 | 310276 |
| 32 bank，读优先，持续 .x16 读 | 6166 | 510.17 | 131696 |
| 32 bank，读优先，持续 .x16 写 | 6168 | 510.01 | 131752 |

[64 bank 主表](experiments/tmem_bandwidth/stream.csv)与[32 bank 读优先对照](experiments/tmem_bandwidth/stream32.csv)中，端口 1 通过不同列持续发起合法的 warp 事务。更宽的阵列还增大了第三方可施加的实际压力。写侧仍按来源轮询，因此宽配置下 MMA 末确认有时更晚。每个 K16 连续双发 32 拍，无竞争时两步间隔 16 拍。128 步共 4,096 个双发拍，尚未摊薄同址确认开销。另有[原轮询](experiments/tmem_bandwidth/stream_rr.csv)和[四拍读延迟](experiments/tmem_bandwidth/stream_slow.csv)两个保守回退对照。后两者的计时同时包含改为等 C 的成本。

在 16 步、无外部搬运、3 行 C 下，D 深度 8/9/10/12/16 的正常确认拍数分别为 886/838/790/790/790。周期混合压力下分别为 2870/2680/2680/2499/2004，D 满 16 行的样本真实存在。固定 D 为 16，C 从 3 增到 4 或 8 行均为正常 790 拍，压力下从 2004 降到 1916 拍。主线取满速所需的最小 C 存储，保留 `c_rows=4` 的压力对照。相位相关的差距不宜推广到所有程序。

每表 130 个完成作业。peer=0/1/2 对应无竞争、显式读、显式写。stress=1 分别按 23、29、19、31、100 拍周期暂停左右发射、C 预约、D 确认、D 发送，并使用任意输入位型。gap 为两次相邻步或切片之间的最大发射空拍。early 计发射时 C 还未到齐的批数。min_slack 为从可读到实际读取的最小拍数，无读记 −1。peak 指单路水位。peer_words 在末确认采样，peer_max_age 含排空。另测在途复位、结果端反压与逐作业 fmodel 位级一致性。

## 复现

```bash
B=out/single-main
C="$B/model/cmodel"
D=docs/experiments/tmem_bandwidth
cmake --build "$B"
ctest --test-dir "$B" --output-on-failure
for pair in full:stream --bank32:stream32 --rr:stream_rr --slow:stream_slow --warp:warp; do
  "$C/stream_study" "${pair%:*}" 0 > "$B/${pair#*:}.csv"
  cmp "$B/${pair#*:}.csv" "$D/${pair#*:}.csv"
done
```

单流水的[八拍](experiments/tmem_bandwidth/single.csv)与[十拍](experiments/tmem_bandwidth/single10.csv)由 [fp16_study](../.history/deprecated/fp16-sm8/model/cmodel/examples/fp16_study.cpp) 产生。旧双流水实验显式启用 `resident_control`。复审范围见[审计记录](stream_audit.md)。
