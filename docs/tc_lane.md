# 分区共享控制和两行 C 寄存器

> 本文记录八拍版本。现行[十拍主线](tc_ten_cycle.md)提前两拍发射，保持 A/B 回收及 C/D 时刻。复现八拍数据请使用八拍构建，回放、逐步和供数脚本加 `--eight`。

2026-12-17 · 架构 A `/root` · [周期契约](cmodel_timing.md) · [前端](tc_frontend.md) · [阵列预算](tc_array_budget.md) · [独立审计通过](tc_lane_audit.md)

四个分区各用一套发射控制，每区最多八条 M4N2K16 流水。分区内各路使用相同的批号、发射沿和 C/D 行号。不同分区的进度可以不同。此次调整覆盖 `TcSmDatapath` 执行的原始指令和整链入口，目标是消除重复控制并节省每 SM 1 KiB 的 C 数据。没有改变 FP16 乘法、精确规约、36 位根与分步 FP32 舍入，也没有修改上游指令放行。

## 谁保存什么

| 所在位置 | 状态和动作 |
|---|---|
| [本区发射控制器](../model/cmodel/src/tensor_core/issue_controller/tc_issue_controller.cpp) | 沿前保留过去 11 拍的预约历史，每拍一个绝对批号或空泡。从预约算起第 3 拍发射，第 4～11 拍对应发射后的八级。C 仍只有 9 份预约信用，尾段不再占 C 信用 |
| [分区数据端](../model/cmodel/src/tensor_core/fp16_partition.hpp) | 两行 C 和十三行 D，每行最多八个 256 bit 切片。C 以批号低位选行。D 的累计产出数是写游标，沿前 sent 是读游标，物理行号取模 13。各路共用进出队动作 |
| [SM 连接](../model/cmodel/src/sm/tc_sm_datapath.cpp) | 先发送已就绪的旧 D，再从共享行取旧 C，每区将批号译成一份使能供各路使用，所有切片都采样后才接收新 C。M64 只使用前四个切片 |
| [算术流水](../model/cmodel/src/resident_fp16.hpp) | `ArrayData<JointTail>` 只保留数据。按有效使能推进各级，气泡不覆盖下一个有效结果。覆盖首步不取 C。第 5 拍同时锁存根和可选 C，第 6 拍做加法，第 8 拍产 D，均相对发射沿 |
| 独立单流水 | `Fp16Pipeline` 没有分区调度器，仍由本地 `Array` 延迟批号，复用同一算术实现。独立八拍与十拍的 C 请求策略、数据行数与 D 队列保持原契约 |

`TcIssueAction::stages[i]` 表示本沿前第 i+1 拍发射的批号或空泡。它是预约历史的观测输出，不需要另存八份批号。每拍向各路传递一份组合使能。D 发送采用沿前就绪和信用，产出的新 D 最早下一拍可发。若停发，在途结果仍按约定落到已预留的槽，最多 13 行。D 发送受阻、确认停收和暂停预约互相独立。

## C2 的必要条件

以预约沿为 t，C 在 t+6 接收，t+8 被根级取走。连续预约的批号 b、b+1、b+2 在 t+6、t+7、t+8 依次返回。行号按批号模 2 循环。

| 沿 | 读取的旧值 | 接收的新值 | 沿后两行，假定 b 为偶数 |
|---|---|---|---|
| t+6 | 空 | b | b，空 |
| t+7 | 空 | b+1 | b，b+1 |
| t+8 | b | b+2 | b+2，b+1 |
| t+9 | b+1 | b+3 | b+2，b+3 |

每区每拍至多预约一次，同一行最早隔两拍复用。两次预约之间若有一拍气泡，同沿取走 b 并接收 b+1，读写落在不同行。测试初版要求批号总差 2，区 1 周期性暂停推翻了这个假设。现在分别检查差 1 和差 2 的情况。C 槽保留批号、到达时间与逐字掩码作断言，检查迟到、覆盖和重复返回。全部 C 都按固定延迟返回，尚无迟到恢复机制。

**物理要求是同沿先读旧值再写新值。** 每个切片可用两行触发器，沿前选出旧值驱动 C 操作数寄存器，沿后更新新值。禁止同址读写或返回新值的存储宏不能直接替换，需保留第三行或另行验证。此前 C3 的峰值统计也只有两行，因为统计在消费后更新。只看峰值不足以证明能缩容。

## 资源和保留项

| 每 SM，按 M128 配齐 | 原配置 | 本轮 |
|---|---:|---:|
| A、B、C、D | 4 + 3 + 3 + 13 KiB | 4 + 3 + 2 + 13 KiB |
| 队列加 64 B 广播 | 23.0625 KiB | 22.0625 KiB |
| 再加算术字段，含 S0 | 97.875 KiB | 96.875 KiB |
| 若合并已识别的常零及同源位 | 96.6875 KiB | 95.6875 KiB |

每条启用流水的 C 从 96 B 降至 64 B。按 32 路均摊 A/B，单路数据字段从 3,130 B 降至 3,098 B，未计 64 B 广播。SMEM 与 TMEM 各 256 KiB，MMA 主要接口数据通道容量另计 4.5 KiB。B12、S0 的 A/B 副本、D13、八组写确认窗口和四项指令窗口均保留。D 队列控制统一不会缩减数据容量。两路共享 B 输入、S2 细移调整与 D 弹性反压仍为后续研究项。

按 12 bit 批号加一位有效估计，四区预约历史由 468 bit 变为 572 bit。每区另计一个 12 bit 的产出游标，共 48 bit。各区的八条流水不再各自保存八级批号。旧模型部分字段本可在综合时共用，故不把移除的宿主对象或仿真标签当作额外的确定节省。上述数据口径不含控制、去重断言、扇出和布线。未在 ASAP7 下做面积或时序验证。

## 验证入口

- [分区测试](../model/cmodel/test/tensor_core/issue_controller/tc_issue_controller_tests.cpp)检查暂停、确认补洞、复位后尾级清空。[流式测试](../model/cmodel/test/tc_frontend/stream/tc_stream_tests.cpp)从实际发射沿独立重建每区八级历史，检查 M64、M128 的同行读旧写新、异行读写、停写至 D13 满、错峰、复位、窗口重启及 FP32 最终位值。
- [整链逐拍比较](../scripts/check_tc_frontend_trace.py)对照归档的旧控制与事务摘要。新旧运行使用同一份算术实现，固定摘要和 fmodel 另行校验。原始描述符场景对照[逐步数据](experiments/tc_scheduler/stream.csv)和[供数实验](experiments/tc_scheduler/supply.csv)。

```bash
b=out/single-main
cmake --build "$b" -j8
ctest --test-dir "$b" --output-on-failure -j7
exe="$b/model/cmodel/examples/tc_frontend/tc_stream_study"
python3 scripts/check_tc_stream.py "$exe" -j7
export CMAKE_PREFIX_PATH=/tmp/tcmodel_systemc20_install
python3 scripts/check_tc_supply.py "$exe" -j10
python3 scripts/check_tc_frontend_trace.py -j10
```

临时构建需将 CMAKE_PREFIX_PATH 指向本地的 C++20 SystemC 安装。

本轮 CTest 19/19 通过。整链 253 例共 146,733 个上升沿，逐字匹配归档。逐条入口 6,902 个 K16 步和供数对照 645 行均与原归档一致。M128N256、连续八步、加载 C、无竞争仍为 1,080 拍，含 1,024 拍连续满发。按 1.5 GHz 和每 MAC 两次运算，首条接收沿至末条按序退休为 11,651 GFLOP/s。初始化、末尾只读快照和外存搬运不计拍，末响应再加一拍。
