# FP16 单流水交接：方案 C 主线与多流水接入边界

> **当前状态 · 已完成交接**　2026-12-17 更新。原提案和阶段结论保留，现行范围见文末。

> 2026-12-16 · 主树迁移补记。下文保留交接时的语境，旧命令在[归档目录](../.history/deprecated/README.md)运行。现行实现见[单流水契约](../docs/single_fp16.md)，新八路的边界见[协同分析](../docs/single_cooperation.md)。

2026-12-16 · 来源：用户与 Codex `/root` 本次会话 · 接手方：主工作树多流水协同负责人

**交接结论。** 单流水 `Fp16Pipeline` 已采用方案 C，八路 DP16 锁步，每批从发射到 FP32 结果固定 8 拍。满宽按 16×16 输出块驻留，连续完成该块全部 K16 步，只有末步写 TMEM。十拍基线仍可显式运行。用户将后续多流水协同交给主工作树负责人。本次没有替换 `CooperativeMma` 的 worker、共享存储、分发或退休协议。

**接手时先确认作业边界。** 单流水能省掉中间 TMEM 往返，依赖同一流水连续持有同一输出块，且外部不观察中间版本。现有协作入口能逐步提交和确认 K16。两者的完成条件不同，不能把一次本地更新直接当作共享 TMEM 写确认。

## 1. 从哪里开始

主工作树为 `/root/code/tcmodel`，分支 `main`，交接时 HEAD 为 `16ddbd0f5747bfa85e444bf49d6d9d8597928bf8`。**有效版本包含未提交和未跟踪文件**，仅检出 HEAD 会缺少本轮实现。已有大量其他工作的暂存改动。本次没有提交、推送或重置索引。请结合 `git status --short`、暂存与非暂存差异，以及[原生版本指纹](../.history/deprecated/docs/experiments/dp16_lza/native_manifest.json)核对交接版本。交接时清单内 16 个文件的 SHA-256 均匹配。

| 主树位置 | 本轮变更与接入用途 |
|---|---|
| [公共头文件](../.history/deprecated/model/cmodel/include/fp16_pipeline.hpp) · [顶层实现](../.history/deprecated/model/cmodel/src/fp16_pipeline.cpp) | 新增单流水 SystemC 模块、作业合法性检查、矩阵打包、块遍历、确认与响应保持、统计和波形。看 `legal`、`accept`、`start_tile`、`advance`。 |
| [调度和存储](../.history/deprecated/model/cmodel/src/resident_run.hpp) | `ComputeRun<Datapath>` 管理 A/B 槽、读写事务、发射、在途信用和写确认。正式参数为 `Path::local`、出口 16 批、每拍 8 个 32 位字、双槽、`Feed::b_first`。 |
| [阵列与累加器](../.history/deprecated/model/cmodel/src/resident_fp16.hpp) · [方案 C](../.history/deprecated/model/cmodel/src/dp16_lza.hpp) | `Array`、`Accumulator`、`Joint` 和 `Legacy`。复用[原生 DP16 算术](../.history/deprecated/model/cmodel/src/dp16.cpp)，把末级压缩与 CPA、LZA 合拍。独立 `DpPipeline` 仍有 S4。 |
| [构建注册](../.history/deprecated/model/cmodel/CMakeLists.txt) · [驱动](../.history/deprecated/model/cmodel/examples/fp16_study.cpp) · [边界测试](../.history/deprecated/model/cmodel/test/dp16_lza_tests.cpp) | `tcmodel::cmodel` 导出公共入口。驱动按 8×8 子矩阵、逐 K16 步构造 fmodel 参考。原生测试还直接检查 8×8 满发反馈和预测修正。 |
| [RTL 及联合检查](../.history/deprecated/rtl/experiment/lza) · [数据目录](../.history/deprecated/docs/experiments/dp16_lza) | 独立 CMake 实验。含单路后段、八路结构封装、Verilator 探针、预测界递推、综合和 STA 脚本。生产 cmodel 无需这些工具。 |
| [周期契约](../.history/deprecated/docs/cmodel_timing.md) · [单流水报告](../.history/deprecated/docs/single_fp16.md) · [最终化报告](../.history/deprecated/docs/dp16_lza.md) | 当前时序、资源口径、测试和审计证据。讨论沿革见[单流水提案](fp16-single-pipeline.md)与[方案 A/C](dp16-cpa-lza.md)，早期候选以末尾采纳记录为准。 |

## 2. 已采纳的单流水结构

```text
完整作业握手 → SMEM 驻留 A/B → 双输入槽，B 优先，当前批次齐备即发射
                                         ↓
                     S0 输入保持 → S1 乘法 → S2 细移 → S3 六行
                                         ↓
                       末级 CSA + 85 位 CPA + LZA（1 拍）
                                         ↓
                         规格化、校正、36 位根 RNE（1 拍）
                                         ↓
  可选初始 C → 本地 FP32 累加器 ──────→ 8 路 FP32 加法（2 拍）
                    ↑                              │
                    └──────── 中间 K16 步 ──────────┤
                                                   ↓ 末步
                                  输出 FIFO → TMEM D → 逐字确认
                                                   ↓
                                      下一输出块或整作业响应
```

- **准入。** 一次 `MmaRequest` 提供行主序 A、B 及可选初始 C。M、N 分别为 8、16、24、32，K 为正的 16 倍数，$2K(M+N)\leq262144$ 字节。只支持 SMEM 来源的 A、`step=0`、`steps=1`。覆盖写首步 C 为空，累加模式 C 有 $MN$ 个 FP32。内部 K16 步数为 $K/16$。整份作业独占至响应握手，非法请求不握手。同步复位丢弃在途状态。
- **分块与发射。** 按行优先依次处理最多 16×16 的块，24 的边缘裁成 8。每个 K16 步按四行、两列产生一个 $4\times2$ 批次，先遍历列对。四行 A 进入 S0 后保持至本行组结束，满宽复用八批。B 每批更新两列。八路同拍启动并全程锁步，$II=1$ 是供数及信用充足时的能力。阵列内部没有逐 DP 的弹性广播树、拼接 FIFO 或动态根表。共享预解码和 B 局部副本只讨论过，未作为独立物理优化验证。
- **数值。** 每个坐标的 16 个乘积先在 $2^{-48}$ 格点精确求和。Carry 已带列权，合并后按 85 位补码解释。方案 C 在 S3 后只寄存模和、分类和一个 7 位预测位置，下一拍修正最多一位并舍入。每步先得 36 位根，再与前一步 FP32 部分和相加且舍入为 FP32。覆盖首步按单输入舍入，保留负零语义。不得把整条 K 链融合成一次高精度舍入。见[功能契约](../.history/deprecated/docs/fmodel.md)。
- **本地依赖。** 初始 C 需要时先读齐当前块。此后同坐标的 C 就是该块前一 K16 步的 FP32 D。发射沿 $t$，$t+5$ 读本地行并核对版本，$t+6$ 进入加法，$t+8$ 输出。8×8 块最快八拍重访，允许前一步写回与新一步发射同沿，实际读更晚。该特例依赖严格顺序和无内部停顿。十拍对照对应 $t+7/8/10$。私有实验参数 `Array(6)` 仍保留 S4，要选择真实方案 C 用 `Fp16Finalization::cpa_lza`。
- **出口。** 末步发射之前预留 FIFO 位置，写请求送出后归还数据信用。标签跟踪至 TMEM 确认。当前块所有输出字确认后才换块，最后一块完成后保持 `MmaResponse` 及分配至握手。统计区分 `last_result`、`last_commit`、`last_ack`、`retire_cycle`，外部 tag 可重复。

## 3. 为什么做这些取舍

| 本次问题 | 结果与适用范围 |
|---|---|
| 提前读 C 能否掩盖等待 | 旧 `fp16-root9` 单路预试验在 CPA 入口预留 C，发射到写确认从 27 降为 24 拍，八步单链 137.30 → 145.85 GFLOP/s。突发竞争起点 2、4、30 出现新空拍。后来用户限定封闭作业，转向块内驻留。当前主线不按每个 K16 步预取 C。 |
| 锁步的代价 | 原[协作发射实验](../.history/deprecated/docs/ab_issue.md)的 `issue8` 只门控 S0，保留分布式队列。27 组自然输入最差窗口增加 0.21%，DP0/DP4 的 B 端口互补停收曾使窗口从 1,664 增至 4,992 拍。该压力点不直接对应新阵列，应在仍存在的接口上重新施压。 |
| 块内驻留是否有效 | 旧十拍原型 M16N8K4096、首步覆盖、供数上限 128 B/拍，逐步写回并重叠读取需 4,377 拍，本地驻留需 4,122 拍。TMEM 累加读写由 255.5 KiB 降到 512 B。供数降至 32 B/拍时两者均为 6,180 拍，节流量不保证缩短周期。 |
| 形状和供数 | 旧十拍 M32N32K2048、16×16 驻留、32 B/拍，整槽齐备双缓冲有 756 个块内空拍，A 优先逐批就绪有 28 个，B 优先逐批就绪为零。三槽整槽方案也满发，但多用 1 KiB。当前默认双槽 B 优先。 |
| 输入还能否压缩 | 旧十拍下，16 行 A 环保留两份 B，在 20 组中均与原周期持平，满宽输入载荷从 2,048 B 降至 1,536 B。12 行降至 1,408 B，但 M16N8K128 加载 C 从 216 增至 218 拍。**两者均未启用**，八拍及共享竞争下需重测。 |
| 方案 C 是否值得 | [综合结果](../.history/deprecated/docs/experiments/dp16_lza/synth.csv)中，从 S3 之后至根值的八路数据触发器由 2,680 降至 1,056，净省 1,624 位（203 B），局部下降 60.60%。含共同控制为 2,736 → 1,084 位。A 只省 248 个数据位。主要收益来自取消 S4，LZA 额外占每路 7 位。45 nm 映射下三者均未达到 1.5 GHz，C 单路最差建立裕量约 −2.66 ns。不可据此声称整条流水面积或功耗也下降 60.60%。 |

早期 42 组驻留、213 组形状、268 组缩级及 A 环数据在本机独立树 `/tmp/tcmodel-fp16-single-16ddbd0/docs/experiments/resident_fp16/` 下的 `results.csv`、`shapes.csv`、`micro.csv`。对应驱动为该树的 `resident_fp16_study`，另有 `docs/fp16_single_review.md` 记录最早的提前读 C 预试验。这些本机文件可能被清理，复现当前默认路径请用主树。独立树与主树的请求类型、协作实验及默认切分不同，不要整目录覆盖。

## 4. 主树验收基准与复现

假设 1.5 GHz，乘加计 2 FLOP。满发 $8\times16\times2\times1.5=384$ GFLOP/s。下表从整作业接收沿计至末次 D 写确认，包含实际运行期 SMEM/TMEM 访问、块间切换和排空。宿主预装、打包和只读导出不计拍。响应始终可接收时，最后确认的下一拍退休。数据源为[原生方案 C](../.history/deprecated/docs/experiments/dp16_lza/native_c.csv)和[十拍基线](../.history/deprecated/docs/experiments/dp16_lza/native_baseline.csv)。

| 作业 | 默认确认 / 退休拍 | 十拍确认 / 退休拍 | 默认 SMEM 读 | 默认 TMEM 读 / 写 |
|---|---:|---:|---:|---:|
| M16N16K16 覆盖 | 70 / 71 | 72 / 73 | 1 KiB | 0 / 1 KiB |
| M16N16K4096 覆盖 | 8,230 / 8,231 | 8,232 / 8,233 | 256 KiB | 0 / 1 KiB |
| M16N16K4096 加载 C | 8,243 / 8,244 | 8,245 / 8,246 | 256 KiB | 1 / 1 KiB |
| M32N32K2048 覆盖，四块 | 16,536 / 16,537 | 16,544 / 16,545 | 512 KiB | 0 / 4 KiB |

K4096 覆盖的首末发射均为第 25 至 8,216 拍，连续 8,192 批，按确认窗口为 382.23 GFLOP/s。每个驻留块少两拍排空，稳态算术峰值不变。四块样本的 512 KiB 包含跨块重读，输入实际占用仍为 256 KiB。

从主树根目录运行。已有 `out/single-main` 为 GCC 15.2 Release、C++20 SystemC 构建。若需重新配置，按本机安装位置替换前缀。此构建关闭 SoftFloat，另有单独参考构建。

```bash
B=out/single-main
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DTCMODEL_BUILD_CMODEL=ON -DTCMODEL_SOFTFLOAT_TESTS=OFF \
  -DCMAKE_PREFIX_PATH=/tmp/tcmodel_systemc20_install
cmake --build "$B" --target fp16_study dp16_lza_tests -j4
ctest --test-dir "$B" -R '^(fp16_single(_baseline)?|dp16_lza)$' --output-on-failure
"$B/model/cmodel/fp16_study" > "$B/native_c.csv"
"$B/model/cmodel/fp16_study" --baseline > "$B/native_baseline.csv"
cmp "$B/native_c.csv" docs/experiments/dp16_lza/native_c.csv
cmp "$B/native_baseline.csv" docs/experiments/dp16_lza/native_baseline.csv
python3 -B rtl/experiment/lza/verify.py
```

交接前已通过 401 项回归、2 项包测试，另跑 SoftFloat 参考、UBSan 边界检查和 2 项 Verilator 联合测试。原生与 RTL 的 102,067 组六行输入对照、20 组方案 C 共 144,256 个 FP32 结果通过。上面的 Python 命令检查存档自洽性，重跑 RTL 和综合见[复现步骤](../.history/deprecated/docs/dp16_lza.md)。架构 A 为 `/root`，原主线由 `/root/single_audit`、方案 C 由 `/root/lza_audit` 独立复审通过。[审计记录](../.history/deprecated/docs/single_fp16.md)仅覆盖对应单流水版本。

## 5. 留给多流水负责人的接入问题

下列是建议的核查顺序，未改变协作默认配置。先读[协作顶层](../.history/deprecated/model/cmodel/src/cooperative_mma.cpp)中的 `Worker`、`Progress`、块派发和确认逻辑，以及[前端五阶段结论](../.history/deprecated/docs/fp16_operand_frontend.md)。旧协作主线按 K16 指令管理共享分配和同坐标依赖，原有独立发射及 `cast2` 等实验值得保留为对照。

1. **先确定输出所有权与可见性。** 明确哪些链能在发射前承诺完整 K 范围、固定输出坐标归属和无中间观察。仅在满足条件时跳过中间写回。若支持逐步退休、外部读取、抢占或迁移，需另定刷新、交接或保留原路径的规则。核查链 ID、分配代次、坐标、K 步和释放时机，防止旧写确认污染新任务。
2. **重用算术，重新接入共享存储。** 当前 `Fp16Pipeline::Impl` 自建 SMEM/TMEM，固定使用分区 0、端口 0。直接复制八个顶层会复制存储预算。可从 `ComputeRun::tick` 的 `MemoryLinks`、`TmemPort` 或更下层 `Array::tick` 划分接口。尤其检查 `service()` 对八字同批返回的假设，多个客户端、跨 bank 乱序和返回反压下需验证分组或显式重组。保留逐字写确认和已发射批次的出口信用。
3. **区分源读、分发和局部复用。** 每个完整 $m\times n$ 驻留块每 K16 步读取 $32(m+n)$ 字节并发射 $mn/8$ 批，满发平均需要 $256(1/m+1/n)$ B/拍。16×16 每路 32 B/拍，八路无共享时合计 256 B/拍，超过当前 SMEM 128 B/拍读配额。至少需要平均两倍源数据复用或等效调整，仍须逐拍核 bank、扇出和慢目标。单流水 3.5 KiB 只含输入 2 KiB、累加 1 KiB、输出 512 B，不可直接与旧前端 24～28 KiB/SM 目标对比。
4. **重新建立协作验收口径。** 先核单路等价，再测满宽、窄 N、余 24 列、跨块尾部、链间切换、单路停收、第三方 TMEM 争用、乱序、复位及排空。旧 M128N256K16 的预热 4 条、测 32 条退休窗口为 16,384 拍目标。改成封闭作业后按相同有效 FLOP 和完成边界比较，分列发射、退休、首尾排空、第三方服务与最长等待。区分驻留、A/B 搬入和完整 C/D 搬运，参考[外部搬运研究](../.history/deprecated/docs/ab_transport.md)。多流水方案另行[独立 A 审计](../.agents/orchestration.md)。

## 2026-12-17 · 架构 A `/root` · 主线整理

八拍默认与十拍对照已保留，32 流水复用八拍算术。多路按列对前缀跨步，单路仍在片内逐 K16 排空。见[现行单路入口](../model/cmodel/include/fp16_pipeline.hpp)。

当前边界见[周期契约](../docs/cmodel_timing.md)与[迁移复审](../docs/fp16_sm32_audit.md)。
