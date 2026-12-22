# 四项主线阵列与供数压力独立审计

2026-12-17 · 架构 A `/root` · 独立审计 A `/root/audit_residency`。基于 `e32dcef` 后的[四项主线](tc_stream_audit.md)工作树，复审[阵列预算](tc_array_budget.md)、[端口研究](tc_supply.md)及[归档](experiments/tc_scheduler/supply.csv)。

**通过。** 目前证据支持保留默认的整窗保护，将按步重查 `step` 列为优先复验候选。此次只在临时副本修改保护判据。尚无复杂压力下的普遍无损保证，也没有将候选调整为默认值。

## 算术和数据容量

- [阵列](../model/cmodel/src/resident_fp16.hpp)每路 4 行乘 2 列，每拍 8 个 DP16。四区各八路，共 4,096 个乘积。按每 MAC 两次运算、1.5 GHz 计，满发峰值 12,288 GFLOP/s。两次按字节并行的八项乘法调用同属一拍。[Dadda 接线](../model/cmodel/src/dp_dual_row.cpp)为每乘法器 121 个部分积位、80 个全加器和 10 个半加器。末列未溢出，输出为 41 根非常零候选线。
- 对照[压缩顺序](../model/cmodel/src/dp16.cpp)和[联合 CPA/LZA](../model/cmodel/src/dp16_lza.hpp)复跑[预算脚本](../scripts/check_tc_array_budget.py)。另外用确定性随机位向量交叉检查 S3 的常零与同源关系。16 行各自把 bit80～84 绑定到同一源，补偿行只留低 5 位，按原行序执行三层异或与多数逻辑。六行各有 81、81、83、81、81、81 种非零向量，共 488 种。随机检查用于发现接线差异，合并的依据是相同布尔表达式，未求最少位数。
- 单路 S0 占 1,536 位。每个 DP16 的 S1、S2、S3、联合级、根、C 操作数和两级结果合计 `816 + 644 + 514 + 96 + 36 + 32 + 64 = 2202` 位。S1、S3 分别扣 16、22 位，按 `32 × (1536 + 8 × 每点积位数)` 得 612,864 和 603,136 位。覆盖首步不读 C，但通用阵列仍配齐 C 寄存。两级结果各以 FP32 宽度计，实际加法中间位宽未定。
- A/B/C/D 的 23 KiB 加单级 64 B 广播，与阵列相加得到 97.875 或 96.6875 KiB。S0 的 6 KiB 只计一次。另列的 4.5 KiB 是 MMA 的 SMEM 返回及四区 TMEM 读返回、写请求通道的最大有效载荷。存储内部预留、地址和控制、四项命令槽、去重断言及潜在布线副本不包含在这些数据位中。SMEM、TMEM 各为 256 KiB。上述位数不能替代 ASAP7 面积与时序分析。

## 口径与交叉检查

1. [驱动](../model/cmodel/examples/tc_frontend/tc_stream_study.cpp)使用连续提交、常开响应、首步加载 C。M128N256 八步从接受沿 0 到末退休 1,080 拍，SMEM 主动读取 96 KiB，TMEM 的 C 读和 D 写各 1 MiB，平均为 91.02、970.90、970.90 B/拍。若仅按 1,024 个满发拍折算，三者分别为 96、1,024、1,024 B/拍。SMEM 的 128 B/拍是共享端口上限。四行 A 满拍读取，两个半组不平衡时可以只补两行。
2. [旁路](../model/cmodel/examples/tc_frontend/supply_peers.hpp)反复读独立的同一个 128 B SMEM 块。每次尝试若入口不足，则等下一次尝试。TMEM 每区读或写另一份分配的 16 个 32×16 片段，合计 128 KiB。每区每方向的授权数乘二与逻辑字数相符，普通独立地址的列对在本负载全部合并。每项策略各有 21 组读和空载配对，共 105 对的 MMA 末退休均相同。未覆盖半字、奇列和同址依赖。
3. 逐键重算 5 组策略各 129 例，645 行无重复。每组均有 29 例未观测到主入口积压超过 32 字，这些用例各策略全部记录相同。设理想发射拍数 `F = steps × N/2`。所有行均满足 `4 × full + partial ≤ 4F ≤ 4 × full + 3 × partial`。无部分发射的 642 行还满足 `ab + dep + credit = 4 × (last − 3 − F)`，即每区从第 1 拍到末次预约的未发预约拍数之和。原实验首轮要求所有区始终同步，被关闭保护的三个实例推翻。改按实际使能数验证后，N128、每四拍一次共 256 次读时，TMEM 空载、读、写分别有 6、6、4 个部分发射拍。
4. 全表 `dep=0`、`credit=d_full`、`ack_full=0`，实际 C、D 数据峰值最多 2、7 行。D 的 13 份预约信用包括尚未产出的结果。写发送等待与预约等待可以重叠。失去的 bank 授权、分区等待拍、整 SM 空拍三者不可相加。输出停收、信用或数据行缩减后的安全性无法据此推出。

## 反例和优先级

| 场景 | 复核结果 |
|---|---|
| M128N256 八步，SMEM 第 2 拍起读 1 KiB | 入口第 3 拍超过阈值，旁路第 21 拍结束。主线首发晚 16 拍，另有步内 1 拍、步间 223 拍，末退休增加 240 拍。`step` 保持首条退休为 201，末退休从 1,320 降至 1,128 拍。 |
| SMEM 读 16 KiB 与 TMEM 写同时在第 96 拍开始 | `step` 末退休从 1,398 降至 1,237，但是 SMEM 旁路从 283 延至 285。TMEM 旁路仍在 358 结束。 |
| TMEM 写从第 1,024 拍开始，无 SMEM 竞争 | 主线末发 1,096，末退休 1,130，相距 34 拍。相对空载，发射晚 31 拍，排空再多 19 拍。全体结束取三端最后响应的最大值，为 1,209 拍。 |
| 两种压力均从第 2 拍开始，SMEM 读取 128 KiB | 主线 MMA 末退休 1,606，最后响应 1,607。两路 SMEM 合计至少需要 1,792 个授权拍，旁路到第 1,797 拍才结束。只比较 MMA 会漏掉后段服务时间。 |

与主线配对后，`step` 首条退休 129 例相同，末退休和全体完成均为 66 例更快、63 例持平，最大改善 608 拍。`empty` 和 `level` 虽各有 88 例缩短末退休，但首条最坏分别多 11、18 拍。关闭保护最坏多 60 拍，且有 10 例末退休变慢。以上是给定样本的计数。分区错峰、重复突发、迟到、输出停收及复位仍需专门覆盖，暂不作实机发生概率推断。

## 复现范围

独立执行 `python3 -B scripts/check_tc_array_budget.py`。另按归档反序，在同一进程复跑全部 129 组主线，核对全部输出字段，验证跨例复位。临时候选审查[生成脚本](../scripts/check_tc_supply.py)、逐行数据与集成方重跑日志，未独立编译候选。集成方 645 行重跑、原指令窗口 6,902 步比对和 19 项 CTest 均通过。

```bash
python3 -B - <<'PY'
import csv, subprocess
binary = "out/single-main/model/cmodel/examples/tc_frontend/tc_stream_study"
with open("docs/experiments/tc_scheduler/supply.csv") as f:
    rows = [r for r in csv.DictReader(f) if r.pop("policy") == "window"][::-1]
source = "".join(" ".join(list(r.values())[:8]) + "\n" for r in rows)
result = subprocess.check_output([binary, "--supply"], text=True, input=source)
assert len(rows) == 129 and rows == list(csv.DictReader(result.splitlines()))
PY
```
