# 分区共享控制与 C2 独立审计

2026-12-17 · 架构 A `/root` · 独立审计 A `/root/audit_residency`。审计范围为 `e32dcef` 后[四项主线](tc_stream_audit.md)的[分区共享控制改动](tc_lane.md)。基线采用[历史逐拍摘要](experiments/tc_scheduler/trace.csv)及原三行 C 配置。

## 设计初审

**通过。** 安全条件是每区每拍至多一次按序预约，加载 C 的批次在预约后第 6 拍完整返回、第 8 拍确定读取，预约后不允许暂停或取消单个算术级。复位须同时撤销发射、存储、已占用行和完成状态。四区保持独立。八路共享只适用于本区同拍启用的切片，M64 只访问前四路。

1. 预约沿 t 对应发射 t+3，算术八级覆盖 t+4～t+11。沿前 11 拍历史足以导出全部使能。t+11 与 t 在循环表中同槽，必须先导出旧批号再写新预约。C 信用在 t+8 读取后归还，连续预约时当沿释放前的峰值是 9，历史延长不增加信用。覆盖首步保留发射和产出，省略 C 请求、读取与加法输入。
2. 批 b 与 b+2 的预约至少相差两拍，所以同一物理行下一次写入最早与旧批读取同沿。所有切片必须先取旧值。若中间少一次预约，同沿返回的是 b+1，写入另一行。若没有新批返回，只释放旧行。一行无法同时容纳连续两次返回。两行是当前固定时序和存储契约下的最少行数。改成同址读新值的存储、改变 C 延迟或引入算术级独立反压都须重新分析。
3. D 按 `sent ≤ produced ≤ booked` 推进，`produced − sent ≤ booked − sent ≤ 13`。若已产出未发送的行数为 13，就没有未产出的预约能在本沿再写。已发送未退休的八组确认有独立窗口。D 发送的数据只能来自沿前队头，最早 t+12 发送，不能用本沿发送的信用增加预约。

## 实施复审

**通过。** [发射控制器](../model/cmodel/src/tensor_core/issue_controller/tc_issue_controller.cpp)先读取 11 个历史位置需要的批号，再覆盖最老一项。[数据通路](../model/cmodel/src/sm/tc_sm_datapath.cpp)在本区循环前生成一次 `ArrayControl`，各路仅使用共享使能。先读取旧 D 队头，再确定 C 行与待产出的 D 行，各路按从后向前的次序推进。全部切片采样 C 后才执行返回回填。[分区数据行](../model/cmodel/src/tensor_core/fp16_partition.hpp)按绝对批号低位选择 C 行，D 读写分别取 `sent` 与 `produced` 对 13 的余数。C 检查返回身份、掩码和到达时间。D 保持整批有序，发送与生产分开记账。

[独立流水](../model/cmodel/src/single_stream.hpp)保留本地批号延迟线和原 C/D 调度。[算术实现](../model/cmodel/src/resident_fp16.hpp)共享数据级和舍入实现，八拍路径在发射后第 5 拍读取 C，第 8 拍产出。十拍路径分别为第 7 与第 10 拍。本次没有把分区的 C2 同沿复用契约施加到独立流水。

### 反例与复算

独立读取第一阶段留存的 253 份原始轨迹，逐份核对归档 SHA-256，以预约和实际发送重建 C2、D13。下列计数按分区拍累计，事件之间有重合。轨迹用于检验旧负载施加的时序约束，本次控制器内部使能另由定向测试核查。

| 历史事件 | 分区拍 |
|---|---:|
| C 同沿读写，返回批号比读取批号大 2，复用同一行 | 188,320 |
| C 同沿读写，批号差 1，访问两行 | 84,871 |
| 读 C 且本沿没有 C 返回 | 6,430 |
| 11 拍前已有预约且本沿也预约 | 187,001 |
| 旧 D 发送与新 D 产出同沿 | 265,400 |
| 沿后 D 队列占满 13 行 | 2,981 |

按[记录布局](experiments/tc_scheduler/trace.hpp)复算时，从接收下一沿计时，逐区记录 `booked` 增量及该拍 C 请求是否非空。先移除八拍前加载 C 的批号，再按六拍前的预约回填，禁止覆盖未读取的行。用十一拍前的预约增加 D 产出数，减去当前累计 `sent` 得到沿后占用。两种占用的运行峰值逐沿等于原 `peak_c_rows` 和 `peak_d_rows`。正常完成时均已排空，六次复位允许取消在途工作。以上数据也否定了“同沿 C 批号总相差 2”的原测试假设。新测试覆盖两种差值。

独立复跑[分区控制](../model/cmodel/test/tensor_core/issue_controller/tc_issue_controller_tests.cpp)、[五种流式深度](../model/cmodel/test/tc_frontend/stream/tc_stream_tests.cpp)、单路八拍和十拍及 SM 自测，全部通过。流式测试以实际发射历史核对每区八级批号和气泡，覆盖单区停写、错峰、C 复用、D 满、确认缺字、覆盖首步、复位与重启。复看集成方最终日志，19 项 CTest、6,902 步原始指令、645 行供数对照和 253 次驻留执行的 146,733 个时钟沿均通过。逐拍脚本的两侧共用当前算术实现，另由原始摘要和 fmodel 位值校验约束结果。

```bash
b=out/single-main/model/cmodel
"$b/src/tensor_core/issue_controller/issue_controller_tests/tc_issue_controller_tests"
for d in 1 2 3 4 8
do
  "$b/test/tc_frontend/stream/tc_stream_tests" "$d" || exit 1
done
"$b/fp16_study" --test
"$b/fp16_study" --test --baseline
"$b/sm_study" --test
```

需要重新生成原始帧时，按[逐拍说明](experiments/tc_scheduler/trace.md)运行脚本并用 `--directory` 指定空目录。

### 成本与边界

按 M128 配齐，每 SM 的 C 数据节省 `4 × 8 × 32 B = 1 KiB`。A/B/C/D 共 22 KiB，广播另计 64 B。[算术数据](tc_array_budget.md)含 S0，合计 96.875 KiB，合并已识别的冗余位后为 95.6875 KiB。11 项历史按 12 位批号及一位有效计 572 bit，比旧九项多 104 bit，四区累计产出游标另计 48 bit。移除仿真标签的数量不能直接折算为物理节省。每 SM 的 SMEM、TMEM 各 256 KiB，B12、D13 及四项指令窗口不变。

未验证非固定 C 到达、禁用同行读写的存储宏或单路独立停顿。按 1.5 GHz 折算的吞吐口径不变。共享使能扇出、模 13 行选择和同沿旧值采样仍需 ASAP7 物理评估。
