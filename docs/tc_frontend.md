# 单 SM 的 Tensor Core 译码与调度前端

2026-12-17 · 架构 A `/root` · [设计依据](tc_scheduler.md) · [时序复审](tc_scheduler_audit.md) · [译码复审](tc_descriptor_audit.md) · [逐拍证据](experiments/tc_scheduler/trace.md)

一个 SM 实例化一个 [TcFrontend](../model/cmodel/include/tc_frontend/tc_frontend.hpp)。上游提交一次，四个 Tensor Core 各自决定本区的下一次预约。每区驱动八条 M4N2K16 流水。M128N256K16 每区连续处理 128 个列对，整条指令合计 512 个分区微操作，满发段最短 128 拍。M64 每区掩码为 `0x0f`，M128 为 `0xff`。分区和物理位置是本工程的建模选择。

下文以默认 FP16 描述。可选的 [MX32 十二拍候选](../.history/dp16/docs/dp16_mx32.md)仍用同一原始指令入口。缩放命令在接收沿锁存尺度地址与 ID，响应握手沿释放；同窗保持输入类型和目的不变，每步允许改变尺度地址、ID 与取负。[MX64 候选](../.history/dp16/docs/dp16_mx64.md)另允许两块 UE8M0，使用同一入口。改变缩放输入类型、切换缩放模式或更换缩放指令族时先排空。原有 FP16 驻留链不接受尺度操作数。

[R78 候选](../.history/dp16/docs/dp16_r78_sm.md)另允许 mxf4nvf4 四块 UE8M0。窗口比较译码后的尺度组数，不依赖修饰符的具体拼法。block16 与 4X 可同窗，2X 和 4X 即使同一指令族也须切窗。尺度类型由执行能力、伴随绑定与 S1 数据检查约束。

## 两种入口与独立驱动

| 入口 | 输入 | 存储及完成 |
|---|---|---|
| [Fp16Sm](../model/cmodel/src/fp16_sm.cpp) | 原 `MmaRequest`，整链一次握手，内部适配成 `TcResidentChain` | 接收时自动分配，按步线性打包。末拍写确认后释放 SMEM、导出 FP32 快照，响应握手释放 TMEM |
| [TcFrontend](../model/cmodel/src/tc_frontend/tc_frontend.cpp) 连接 [TcSmDatapath](../model/cmodel/include/sm/tc_sm_datapath.hpp) | `TcCommand{raw, tag}`，单条 sm_100a 指令 | 使用调用方预置的 SW32 及 TMEM 整列分配。返回 `TcResponse{tag, status}`。调用方可保留分配供下一条使用 |
| 独立端口 | [TcDecoder](../model/cmodel/include/tc_frontend/decoder/tc_decoder.hpp) 输出 `TcDecodedCommand`，可单独连接 [TcScheduler](../model/cmodel/include/tc_frontend/scheduler/tc_scheduler.hpp) | 通过 `TcExecutionIf` 模拟供数、D 数据及确认，见[独立测试](../model/cmodel/test/tc_frontend/tc_frontend_tests.cpp) |

整链适配器保留原有任意四字节对齐的驻留基址。它与原始指令共用命令展开、调度和运算，只有输入校验、寻址和宿主导入导出不同。[逐条 K16 窗口](tc_stream.md)默认四项。兼容指令共享一份形状和 D 绑定，按握手顺序保存 A/B 基址和响应标签。上游可连续提交，窗口满时仍须独立接收已完成的响应。旧串行入口显式指定深度 0，自定义执行端要支持追加则需实现 `TcExecutionIf::extend`。整链输入仍独占前端，可在相邻 K16 之间提前预取、按已退休前缀重叠发射。

原始入口的最小命令示例使用 SMEM 字节地址 256 和 8192，D 在句柄 h 的首列。调用前需要完成存储预留、A/B 打包和端口绑定。完整驱动见[真实阵列测试](../model/cmodel/test/sm/tc_sm_raw_tests.cpp)。

```cpp
data.set_allocation(h);
auto raw = tcmodel::make_fp16_ss(128, 256, 256, 8192, {0, h.base}, false);
input.write(tcmodel::TcCommand{raw, 7});
```

握手后可以改变输入。合法性与执行能力由[功能译码器](fmodel.md#tcgen05-指令与描述符)区分。非法或仅支持译码的指令也会产生带标签的状态响应，期间不启动数据通路。执行端绑定错误（失效句柄、覆盖不足、A/B 未驻留）属于测试台契约错误，会抛出异常。每个输入矩阵的完整跨度须在一份有效 SMEM 分配内。原始端点在响应握手前保留分配，存储和前端共同复位会取消全部在途工作。复位后需要重新绑定分配。

## 上升沿如何推进

[调度器](../model/cmodel/src/tc_frontend/scheduler/tc_scheduler.cpp)是控制状态的唯一时钟驱动者。组合译码在输入变化后收敛，valid 和 ready 同时有效的上升沿锁存。子模块通过同一沿上的方法调用推进私有状态。独立反馈和动作端口采用同步事务接口，时序边界在 `sample` 与 `apply` 之间。每拍先冻结四区进度、就绪和确认，再一次性提交。存储请求仍经过原来的寄存通道。

1. [命令控制](../model/cmodel/src/tc_frontend/command_controller/tc_command_controller.cpp)锁存形状、覆盖开关和标签。只对原始指令保留 SW32 的 A/B 基址和 D 列，完整译码结果不进入预约队列。每区行起点为 `p × M/4`，绝对批号 b 对应步号 `b / (N/2)` 和起始列 `2 × (b % (N/2))`。
2. [供数控制](../model/cmodel/src/tc_frontend/operand_controller/tc_operand_controller.cpp)将四区沿前 issued 最小值延后两拍（八拍对照直接使用），控制 B12 槽和 A 代次。一次产生至多四个 32 B 行请求。只有四区都采样了当前首对，且释放游标已推进，才可复写 A。[数据端](../model/cmodel/src/sm/sm_feed.hpp)保留逐字掩码、向量、单级广播和写口冲突。
3. 四份[本地发射控制](../model/cmodel/src/tensor_core/issue_controller/tc_issue_controller.cpp)各自维护 booked、issued、sent、retired 和 11 拍预约历史。C 信用上限仍为 9。t 预约并预留 D，t+1 必发（八拍为 t+3），t+6 收 C，t+8 读 C，t+11 产 D，最早 t+12 发送。覆盖首步保留发射票据，省去 C。[分区共享控制](tc_lane.md)按两行 C 循环。相同行下一次最早在 t+8 返回，本沿先读旧值再锁存新值。暂停新预约不撤销已承诺的发射。
4. 当拍确认只推进沿后前缀。本区允许多批确认混合到达，最多连续退休一组。四区都退休到终点才由[完成端](../model/cmodel/src/tc_frontend/completion/tc_completion.cpp)保持响应，直到上游接收。沿前暂停位和通道宽度详见[周期契约](cmodel_timing.md)。

## 资源与验证

| 项目 | 建模口径 |
|---|---|
| 指令输入 | 原始 SS 的 A/B 各 64 bit、idesc 32 bit、D 地址 32 bit、输入 D 开关 1 bit、四个 32 bit 禁写掩码，另有形式修饰和 64 bit 用户标签 |
| 有效命令 | 驻留链可用[原预算](tc_scheduler.md)的 34 bit 加标签。SW32 单步可用 A/B 各 10 bit、D 偶列 8 bit、M 1 bit、N 5 bit、覆盖 1 bit。两种格式再加选择和有效位 |
| 四区局部状态 | 四游标共 192 bit。11 拍预约历史按有效位加 12 bit 批号计，合计 572 bit。四区另计 D 产出游标共 48 bit。C 占用共 16 bit，八组确认计数共 224 bit。D 信用由 booked 与 sent 之差给出 |
| 供数和跨区信号 | 供数的步号和 A 代次各 7 bit，两个半拍指针各 6 bit，B 游标 12 bit，守护位 1 bit。四区各反馈 12 bit 发射位置和一位完成。十拍新增两份 12 bit 最小游标。每区五位暂停。每拍最多四个行索引及其步号，另有 A 回收和 B 开槽控制 |
| 数据端 | 满配 A/B/C/D 共 22 KiB，另计 64 B 广播和 6 KiB S0。每 SM 的 SMEM、TMEM 各 256 KiB。每区每方向上限 64 个逻辑字，确认标签由本区处理 |

上表为可选编码的分项估计。时间戳、去重断言、C++ 对象尺寸、宿主矩阵和统计向量不作为物理寄存器成本。尚未计全槽标签、端口布线、比较器、复位与扇出。物理时序仍需 ASAP7 评估。

[十拍主线](tc_ten_cycle.md)先独立校验发射提前两拍，再对齐该游标和八拍对照。原八拍[逐拍对照](experiments/tc_scheduler/trace.csv)覆盖 176 个回放、37 个定向反例、40 个自测，共 146,733 个上升沿、74,589,632 条受观察的事务。247 次正常完成并校验 FP32 位结果，6 次在途复位取消。新旧模型逐字一致。该证据限于整链入口。单步 SW32 用 M64N24 和 M128N248 验证非零基址、覆盖后两次同址累加、未选区域和响应停收。独立端口测试另覆盖轮换暂停、等待命令隔离、完成停收复位。

```bash
cmake --build out/single-main -j8
ctest --test-dir out/single-main --output-on-failure -j6
CMAKE_PREFIX_PATH=/tmp/tcmodel_systemc20_install python3 scripts/check_tc_frontend_trace.py --ten -j 8
```

[独立审计探针](experiments/tc_scheduler/descriptor_audit.cpp)已随归档保存。复跑时保留断言。

```bash
c++ -std=c++20 -O2 -Iout/single-main/include/fmodel/0 docs/experiments/tc_scheduler/descriptor_audit.cpp out/single-main/libtcmodel_fmodel.a -o out/single-main/descriptor_audit
out/single-main/descriptor_audit
```

上例使用本机已配置的 Release 目录和 C++20 SystemC。按 1.5 GHz 估算满宽单区 3,072 GFLOP/s，全 SM 12,288 GFLOP/s。驻留链 M128N256K32 无竞争时从接收至末次按序退休仍为 312 拍，初始化和快照导出不计拍。[轻量记分牌](tc_stream.md)只允许同址累加链重叠，跨地址依赖仍按序隔离。
