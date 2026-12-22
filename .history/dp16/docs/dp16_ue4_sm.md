# D.2-A：UE4M3 接入十二拍 SM

2026-12-22 · [独立审计通过](dp16_ue4_sm_audit.md) · [ASAP7 局部比选](dp16_ue4_hw.md) · [SM 用例](../model/cmodel/test/sm/ue4/ue4.cpp) · [对照脚本](../scripts/study_ue4_sm.py) · [原始数据](experiments/ue4_sm/)

**四块 UE4M3 与四块 UE8M0 可以在同一个指令窗口内逐步切换。** 两者取相同数量的完整尺度字，用相同的 C 返回和 D 写回时限。实测无需为这种换型排空或增加读槽。双块与四块互换仍切窗。以下结果来自实际 SystemC SM 数据路径，不是只测数学函数或单元图，也不是芯片实测。

## 接口和分级实现

- 显式 `TCMODEL_TC_UE4=ON` 自动包含 [R78](dp16_r78_sm.md)。仅在[新能力集](../../../model/fmodel/src/tc_frontend/decoder/tc_decoder.cpp)增加单 CTA、稠密 K-major SW32 SS、M128、N8～256 步长 8、K64、mxf4nvf4 E2M1 × E2M1、FP32 C/D、block16 或 4X、两侧 ID 为 0 的 UE4M3。旧能力集和默认十拍不变。逐项乘尺度的 [fmodel 参考](../../../model/fmodel/src/tensor_core/dp16/tc_dot.cpp)不依赖本次周期算法。
- [指令槽](../../../model/cmodel/include/tc_frontend/decoder/tc_decoder.hpp)随步保存类型。[记分牌](../../../model/cmodel/src/tc_frontend/scoreboard/tc_scoreboard.cpp)仍限制族、输入、D、几何形状、组数及后继须加载 C。仅本候选 SM 允许[伴随窗口](../../../model/cmodel/src/tensor_core/scale_feed/scale_feed.cpp)在同形四块间换型。保存的授权、步号和每步真实布局不被首条类型覆盖。只读、预初始化、四副本和完成握手前授权有效的假设不变。
- R 沿[按实际步号选择控制](../../../model/cmodel/src/sm/tc_sm_datapath.cpp)，F 沿发射。[阵列](../../../model/cmodel/src/tensor_core/early12/array.cpp)在 S1 校验类型、批号、组数，按类型标记 NaN。S2～S5 的[尺度支路](../../../model/cmodel/src/tensor_core/early12/ue4.cpp)依次解码与收集两种负零判据、四个 $4\times4$ 无符号部分积压缩及指数求和、完成 8 位尺度积、锁存。主树仍形成四个偏置槽。NaN 在周期模型随 S1 标记，局部单元图在 S2 分类；二者都保留到相同结果沿。
- F+5 返回 C。S6 据 C 生成[六段基准](../../../docs/math/four-block/ue4-grid.md)，每个块与尺度积产生八行部分积并压成两行；S7 做四个[独立 20 位 CPA](../../../docs/math/four-block/ue4-products.md)，再解释符号、细移并复核 C。S8～S12 共用 [D12n](../../../model/cmodel/src/tensor_core/early12/rank78.cpp) 的粗移、补偿、加 C、头部恢复和最终 RNE，F+12 入 D 队列。无额外乘积舍入。C2、9 份 C 信用、D15 及 SMEM/TMEM 容量和端口均未改变。

## 同窗换型和吞吐

[逐组首末拍](experiments/ue4_sm/timing.csv)中 `4`、`8` 表示 UE4M3、UE8M0 而非组数。序列按字符串循环。`4` 是纯 UE4M3，`84` 每步交替，`4884` 让两个物理槽都在复用时换型。三种序列分别与 D.1 [原发射记录](experiments/r78_sm/peaks.csv)和[原读包记录](experiments/r78_sm/interval.csv)逐字段一致。

| M128N256K64 步数 | SFB 基列 | 首 F / 末 F | 末确认 / 响应 | 每区 SF 包 / C 返回包 | 稳态步距 | SM TFLOP/s |
|---:|---|---|---|---|---:|---:|
| 8 | 偶 | 40 / 1,093 | 1,112 / 1,113 | 40 / 1,024 | 133 | 45.262 |
| 21 | 偶 | 40 / 2,822 | 2,841 / 2,842 | 105 / 2,688 | 133 | 46.505 |
| 21 | 奇 | 40 / 2,841 | 2,860 / 2,861 | 126 / 2,688 | 134 | 46.196 |

四槽窗口，每步读 C、无跨步尺度命中、无其他客户端。首指令握手为 0，计至最后写确认，响应另列；不计预初始化和只读导出。按 1.5 GHz、每 MAC 两次运算换算，不额外计尺度乘法。每步有 128 拍四区满发，第二步首发距离第一步 128 拍，此后各步多 5 或 6 拍，正好对应[尺度读包与 C 共用读槽](../../../docs/math/scaling/service.md)。满发峰值 49.152 TFLOP/s 与表中计入装填、尾部和争用的吞吐不是同一口径。

## 压力及数值验证

- [反压](experiments/ue4_sm/stress.csv)：N256、八步 `8448`，分区分别暂停新预约、D 发送和写确认，并停收响应；最大发射与退休差 12、27 个列对批次，末确认/响应 1,646/1,647。N40 八步 `4884` 在深度 0、1 为八个窗口，在 2、3、4、8 为一个窗口。另在第 4、45、167、512 拍取消并联动复位；不计为完成作业。
- [第三方竞争](experiments/ue4_sm/warp.csv)：八步 `4884`，从第 260 拍向每区独立授权发 4,096 字读或写。[共用驱动](../model/cmodel/test/sm/mx_warp_bench.hpp)检查返回、写后快照和请求计数。旁路读末确认 1,112；旁路写 1,166。每区丢失 2,048 次 MMA 写授权，64 拍信用等待中 10 拍被预取利用。该访问相位下净增 54 拍，与 D.1 同。
- [覆盖](experiments/ue4_sm/coverage.csv)：六档深度共 72 个完成作业，含混合格式及双块换窗对照。逐步核对 6,792,192 个 D 请求字的地址、授权、标签和数值；其中 UE4M3 为 4,489,216 个字、四块 UE8M0 为 2,300,928 个字、双块 UE8M0 为 2,048 个字。终态另核 1,036,288 个字及未选列。每步以自身上一条已舍入 D 作为参考输入。[公共驱动](../model/cmodel/test/sm/mx_bench.hpp)还检查各分区的预约、发射、C 返回、C 复核和 D 入队相对拍号、TMEM 包计数及排空。
- 全部 32 个 N、两侧取负、同和异符号零尺度、尺度 NaN 优先、无穷 C、FP32 全指数域、正负极值和负块截断反例均通过。[双槽换型手算](../../../docs/math/scaling/layout.md)及[跨步中点](../../../docs/math/four-block/ue4-grid.md)分别针对串代和误用未舍入反馈。
- [非法填充](experiments/ue4_sm/invalid.csv)：跳过参考求值，分别污染末行 SFA、末列 SFB 的最后一个字节。真实 [extract](../../../model/fmodel/src/tensor_core/scale_feed/tc_scale_layout.cpp) 在第 39、166 拍拒绝。观察器在执行前累计的四区 fire 动作为 0、508（包括异常当沿），不是已完成或已写回数。这是数据内容违反模型输入契约，不是描述符错误；晚到坏字不保证原子回滚。[独立探针](dp16_ue4_sm_audit.md#附加独立探针)在末列报错时已观察到 28,672 个 MMA 写字获准；另用相同物理尺度地址重复换型，核对了 577,536 个逐步写回字。

## 复现和边界

```bash
cmake -S . -B out/tc-ue4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/tmp/tcmodel_systemc20_install \
  -Dsoftfloat_DIR="$PWD/out/build/linux-gcc-debug/vcpkg_installed/x64-linux/share/softfloat" \
  -DTCMODEL_TC_UE4=ON
cmake --build out/tc-ue4 -j8
ctest --test-dir out/tc-ue4 -j8 --output-on-failure
python3 -B .history/dp16/scripts/study_ue4_sm.py out/tc-ue4/model/cmodel/ue4/tc_ue4
python3 -B .history/dp16/scripts/study_r78_sm.py out/tc-ue4/model/cmodel/r78/tc_r78
```

脚本默认比对，加 `--save` 写归档。Release 新候选 50/50，原 R78 42/42、MX64 36/36、MX32 30/30、EARLY12 24/24、默认十拍及八拍各 22/22。对新候选另以 `-D_GLIBCXX_ASSERTIONS -fsanitize=undefined -fno-sanitize-recover=all` 构建，八个 `ue4_sm_` 用例通过。未模拟尺度生产者改写，未改生产 RTL、重跑物理实现或将局部 ASAP7 时序解释为全 SM 签核。
