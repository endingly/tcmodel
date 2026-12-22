# FP16 Tensor Core 前端的职责与放置

2026-12-17 · 架构 A `/root` · [原始提案](../.agent_idea/tc-scheduler.md) · [独立设计审计](tc_scheduler_audit.md) · [现行契约](cmodel_timing.md)

**建议每 SM 设一个命令前端，在每个计算分区放一个本地发射控制器。** 在 SystemC 中可把二者组合成一个可独立驱动的 `TcScheduler`，内部为一份共享控制和四份独立推进的分区控制。下文保留抽取前的放置对照。第一阶段已完成[模块实现](tc_frontend.md)与[逐拍复审](tc_scheduler_audit.md)。

## 先确定四个 TC 的含义

[旧八流水口径](b200_fp16_mac.md)以整个 SM 的四区各两路折算一个 TC。当前 [SmJob](../model/cmodel/src/sm/tc_sm_datapath.cpp) 已有四区，每区 M128 时八路，每路每拍八个 DP16，合计 4,096 MAC/拍。每区 1,024 MAC/拍，工程上可把一区作为一个 TC 的等效算力单元。M64 只启用每区低四路。1.5 GHz 时，单区与全 SM 的满宽上限分别为 3,072 和 12,288 GFLOP/s。当前仍只有一个整链请求上下文。

[NVIDIA CUDA 12.9 §18.9](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html#compute-capability-10-x)给出每 SM 四个第五代 Tensor Core 和四个 warp scheduler。[PTX 的发射粒度](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity)规定单线程可启动整个 MMA。[同线程流水配对](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions)包含前次写 D、后次同形状读作 C 的顺序约束。以上不能推断 B200 内部存在四条独立 MMA 命令队列、调度器的具体位置或物理 TC 与 TMEM 的绑定。这里的分区映射是工程选择。

## 建议的边界

```text
   上游发射端 / 当前驻留作业适配器
                │ 已接收的描述符
       SM 共享命令控制与完成汇合 ─── 共享 SMEM 请求计划、B 广播与回收
                │ 形状、基址、有效掩码                ↑ 消费进度
       ┌────────┼─────────┬─────────┐
     区 0      区 1      区 2      区 3     每区独立预约、发射、D 发送、退休
       │         │         │         │
     各区本地 A/B 槽、八路阵列、C/D 数据、对应 TMEM 分区
```

共享命令端位于上游指令发射之后、SMEM 取数与四区展开之前。物理布局优先靠近共享取数和广播入口。本地控制放在各自的操作数槽、阵列 S0 和 TMEM 端口 0 旁。信号跨区的优先级低于本区固定拍数的 C 请求与发射。芯片位置和线长需要另做布局与 ASAP7 时序验证。

| 状态或决定 | 唯一维护者 | 接口约束 |
|---|---|---|
| 接收完整矩阵、分配、校验快照、输出停收 | 现有 Fp16Sm 适配器 | 把基址和描述符交给命令端，保留分配代次直到响应握手 |
| 当前指令链、列对上限、有效路掩码、四区完成汇合 | 共享命令端 | M128 为 0xff，M64 为 0x0f。最后一个分区按序退休后才完成 |
| A 预取、B12 代次、最慢消费者与复用许可 | 共享供数控制 | 每区上报真实发射消费。用前一沿进度决定取数，已预约未消费的 B 仍被占用 |
| `booked/issued/sent/next`、C 票据和 D 信用、确认计数 | 四份本地控制 | 每拍可同时新预约、执行三拍前的发射、送 D、收确认并推进退休。每类事件独立有效 |
| 真实传输、返回字掩码、运算和数据队列 | 供数、阵列、C/D 数据通路与存储 | 不把向量或逐字确认总线引到共享命令端。bank 仲裁留在 TMEM |

[WideFeed](../.history/deprecated/tc_scheduler/sm_feed.hpp) 的 `consumed` 和 `Slice::issued` 在抽取前同时推进。现以本区 issued 作为唯一消费进度。共享端可按事件维护各区未消费数量，避免再维护第二份可独立更新的绝对游标。四区内各自八路的 C 预约元数据可按区共用，前提是有效路锁步且能断言一致。[CWindow](../model/cmodel/src/operand_window.hpp) 的逐字掩码和数据仍须按路保留。本轮保留原数据和容量，分区共用票据的逐拍对照已完成。

### 选择依据

- **完整前端复制四份**。M128N256K16 的 A 是 4 KiB，B 是 8 KiB。按行切分，四区分别读取本区 A 和整份 B 要 36 KiB，在 128 B/拍下至少占 288 拍。只读一次 B 共 12 KiB，最低 96 拍，才能在稳态 128 拍发射段内摊销。四份前端也可以共享 B 合并器，此时仍需协调代次、广播与回收，当前单命令上下文没有提供四份独立取指的收益。
- **单一全局发射游标**。每步共 512 个分区微操作。若只发行一个 M32N2K16 微操作每拍，至少需要 512 拍。一次广播相同列号可满足同步满发，无法表达四区不同批号。中央四路并行决定也可实现原行为，但需集中传递实时信用、暂停和就绪信息。没有布局证据证明这会更省面积。
- **共享命令与四区局部发射**。每区每拍按需展开一个微操作，四区可同时发不同列对。只共享工作描述、A/B 计划与最后完成。独立推进受 B12 约束，单区长期停顿最终会反压其他区。它不提供四个独立作业上下文。

### 时序与控制成本

1. 先取沿前快照。共享端以旧消费进度决定本拍 SMEM 请求。各区以旧前缀、信用、A/B 代次及端口空间决定预约和 D 发送。不得同拍借用刚退回的 D 信用或刚返回的 B。
2. t 预约即扣 D 信用。覆盖首步也须保留到期发射事件。[十拍主线](tc_ten_cycle.md)在 t+1 发射，八拍对照在 t+3 发射，均不可取消，t+6 收 C，t+8 用 C，t+11 产出 D。发送成功归还信用，确认收齐后按序退休，每区最多一组/拍。不能用 D 发送代替确认。
3. 子模块在沿前产生组合许可，沿上只提交各自私有状态。避免两个 posedge 进程通过新写入的 `sc_signal` 期待同沿传输。最后确认可驱动本沿完成汇合，完成标签保持至接收。另加一级寄存需要单独计拍。确认汇合不能回馈本沿新预约。

当前 SS 上限为 `steps=floor(8192/(M+N))`，枚举合法形状得绝对列对数最大 3,224（M64N248，26 步），四个含终值游标各 12 bit 足够。以下是可行编码的局部预算，未综合。

| 项目 | 编码示例 | 说明 |
|---|---:|---|
| 共享作业描述 | 34 bit + 64 bit 用户 tag | M 1、N/8−1 5、步数 7、覆盖 1、SMEM 字基址 16、TMEM 的 32 列块号 4。假定 A/B 按当前格式紧邻，句柄与代次由适配器持有 |
| 四区的四个游标 | 192 bit | 4×4×12。按序发射可用差值计算 D 占用 |
| 四区确认计数 | 224 bit | 4×8×7。本地按标签分组，每拍至多接收 64 个逻辑字。去重位图是模型断言 |
| 消费返回与汇合 | 各 4 个事件位/拍 | 单上下文下每区一位消费、一位完成，完成状态保持。若采用未消费计数，四区各 4 bit 表示 0～12 |

还需计算预取游标、代次、到期有效位、C 窗口、返回路由及控制扇出。表内多项已有等价状态，不能全算作新增面积。A/B/C/D 净数据 23 KiB、广播 64 B 与 S0 共 6 KiB 单列。

## 隔离对照

对 [176 组基准](experiments/tmem_bandwidth/tmem_chain.csv) 的 `chain=3,ports=1` 子集做三次回放。只在临时副本应用[观测与对照补丁](experiments/tc_scheduler/probe.patch)。基线逐项核对原有 10 项指标。三种模式都由现有示例逐字校验 FP32、事务和容量。计时从接收后第一拍至四区按序退休，含启动和排空。以下为 cmodel 结果。

| 相对独立预约 | 作业退休相同 / 更慢 | 最大延长 | 第二步首发推迟 | 固定搬运双方完成推迟 |
|---|---:|---:|---:|---:|
| 仅强制四区同拍预约 | 174 / 2 | 14 拍 | 35 / 172，最多 44 拍 | 0 / 84 |
| 仅把最慢消费进度延后一拍送给供数端 | 129 / 47 | 59 拍 | 84 / 172，最多 3 拍 | 14 / 84 |

[逐作业结果](experiments/tc_scheduler/comparison.csv)中 `partial` 为只有部分区发射的拍数，`different` 为同拍发射多个不同批号的拍数，`skew` 为最大已发射进度差，`ack_groups` 为一分区一拍收取的最多不同确认组数。独立预约时，46 组出现部分区发射，44 组同拍出现不同批号，进度最大相差 12 对。同步预约只约束新预约，D 和退休仍独立。延迟模式同时影响步推进、A 回收与 B 槽释放。最差 59 拍来自 N8 的 60 步链，N256 的 117 组最多延长 3 拍。小形状仅作反例。两个限制均不等同于共享前端的必然代价。

[定向反例](experiments/tc_scheduler/summary.csv)揭示了平均吞吐掩盖的协议问题。M128N256K32 每拍轮流禁止一区新预约，四区从无同拍全开，现有模型仍在 398 拍完成。严格要求同时许可会一直等。错开发射起点后，第 51 拍可同时发出批号 9、6、3、0。拥塞时不能把 64 个确认字假设为单个列对，单 bank 写压力下实测同一区一拍收到三个批号。保留八组窗口和本地分组计数。

## 分阶段验收

第一步已抽取时钟化前端，保留整链接口和两个单流水入口。原始描述符可逐条驱动单上下文。驻留链的[253 次逐拍对照](experiments/tc_scheduler/trace.md)通过。

第二步已完成[逐 K16 描述符的重叠接收对照](tc_stream.md)，比较 1、2、3、4、8 项窗口。仅在描述符握手后预取，测量失去整链预知后的空拍。只有需要多份并行作业、异形或部分地址重叠时，再决定是否引入多上下文和地址依赖跟踪。当前前缀条件限同址同形状链。

## 复现

以下在仓库根目录使用已安装的 C++20 SystemC。将 CMAKE_PREFIX_PATH 指向其安装前缀，使用空的临时目录。补丁只应用于副本。

```bash
D=$(mktemp -d)
P=docs/experiments/tc_scheduler
mkdir "$D/src"
cp -a CMakeLists.txt model cmake "$D/src/"
cp .history/deprecated/tc_scheduler/{fp16_sm.cpp,sm_feed.hpp} "$D/src/model/cmodel/src/"
patch --batch --fuzz=0 -d "$D/src" -p1 < "$P/probe.patch"
cp "$P/cases.cpp" "$D/src/"
printf '\nadd_executable(tc_cases cases.cpp)\ntarget_link_libraries(tc_cases PRIVATE tcmodel::cmodel)\n' >> "$D/src/CMakeLists.txt"
cmake -S "$D/src" -B "$D/build" -G Ninja -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/build" --target sm_study tc_cases
unset TC_LOCK TC_LAG
"$D/build/tc_cases" > "$D/summary.csv" 2> "$D/cycles.log"
cmp "$D/summary.csv" "$P/summary.csv"
python3 scripts/audit_tc_scheduler.py "$D/build/model/cmodel/sm_study" --directory "$D/results"
```

[定向驱动](experiments/tc_scheduler/cases.cpp)的逐拍日志含观测器的 PROBE 行。仅取 CSV 时去掉这些行及 SystemC 启动信息。[回放脚本](../scripts/audit_tc_scheduler.py)依赖 Python 3.10 或更高版本。
