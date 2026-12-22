# 十拍 FP16 提前发射与 A/B 槽位回收

2026-12-18 · 已采纳为 cmodel 默认 · 独立 A `/root/audit_ten` 初审及修正后复审通过 · [周期契约](cmodel_timing.md) · [算力目标](blackwell_compute_targets.md)

**32 路 SM 把发射从预约后第 3 拍提前至第 1 拍，给算术尾段多两拍。** C/D 时刻、信用、访存和完成握手保持八拍节奏。M128N256、连续 8 条 K16、加载 C、无竞争时，满发区间从第 42～1,065 拍变为第 40～1,063 拍，仍连续 1,024 拍。首条接收沿为 0，末条四区在第 1,080 拍退休，响应在第 1,081 拍握手。1.5 GHz 下满发 12.288 TFLOP/s，计至退休 11.651 TFLOP/s。初始化、导出、TMA 和外存搬运不计拍。

## 每批如何推进

以各区预约沿 R 为基准。[时序常量](../model/cmodel/include/tensor_core/fp16_timing.hpp)在构建时固定，调度器与[算术阵列](../model/cmodel/src/resident_fp16.hpp)采用同一切分。每拍可预约一批，暂停不撤销已承诺的发射。覆盖首步不读 C。

| 事件 | 八拍对照 | 十拍主线 |
|---|---|---|
| A/B 就绪、前驱确认、预留 D 与可选 C | R | R |
| 发射并锁存输入 | R+3 | R+1 |
| 乘法、对齐、S3 六行 | R+4～6 | R+2～4 |
| 四区都已消费后最早允许复用 A/B | R+4 | R+4 |
| TMEM 采样 C、接收 C | R+2、R+6 | R+2、R+6 |
| 最终化 | R+7 联合 CSA/CPA/LZA，R+8 校正及根舍入 | R+5 末级 CSA，R+6 CPA，R+7 规格化，R+8 根舍入 |
| 锁存 36 位根和可选 C | R+8 | R+8 |
| FP32 加法入口、产出 D、最早发送 D | R+9、R+11、R+12 | R+9、R+11、R+12 |

分区仍为 C2、D13、C 信用 9、写确认窗口 8、预约历史 11 拍。C 行同沿先读旧值再写新值。输入保持寄存器 S0、A/B 队列和两种 256 KiB 存储均未扩容。K16 精确规约、36 位根和逐步 FP32 舍入沿用[现有契约](fmodel.md)。

独立 [Fp16Pipeline](single_fp16.md)也默认十拍，保留本地 C4 和原本的按块排空策略。独立入口没有分区预约提前量，M16N16K16 从 70 拍增至 72 拍，M16N16K4096 从 12,310 增至 12,312 拍。不能用 32 路的等时结果代替独立入口的实测。

## 直接提前回收为什么失败

第一版将算术发射和槽位释放一起提前。四区最小发射游标更早推进，改变了 SMEM 请求和旁路读的相撞时刻。MMA 请求积压超过 32 字后，现有供数逻辑在整个窗口内限制下一步 A 的预取。短干扰可能影响之后多条指令。

[112 个相位反例](experiments/tc_scheduler/release.csv)覆盖 M128、N128/192/256、连续八步、8 或 128 拍 SMEM 旁路读、并发 TMEM 写或空闲。立即回收有 48 例快、51 例平、13 例慢，最好快 2 拍，最坏慢 192 拍。以下取 N256、8 拍旁路读，表内数值为末条退休拍。

| 旁路起始拍 | TMEM 旁路 | 八拍 | 十拍立即回收 | 十拍延后回收 |
|---:|---|---:|---:|---:|
| 155 | 空闲 | 1,080 | 1,272 | 1,080 |
| 156 | 空闲 | 1,082 | 1,272 | 1,082 |
| 158 | 写 | 1,208 | 1,384 | 1,208 |

最终在 [A/B 供数控制器](../model/cmodel/src/tc_frontend/operand_controller/tc_operand_controller.cpp)将沿前四区最小 issued 游标延后两拍，用于槽回收和下一步预取。每个工作拍都推进，包括暂停和气泡，复位或新窗口清零。这样保留真实发射时间与旧供数顺序，避免在关键路径上重新计算各区未到期票据数。第 155 拍反例中，立即回收在第 171 拍首次触发积压保护，修正后未触发。112 例修正后均仅发射字段提前两拍。

## 代价与验收

按[八拍阵列字段预算](tc_array_budget.md)计，每个 DP16 的 96 bit 联合级替换为 174 bit 双行及分类、89 bit CPA 结果及分类、38 bit 未舍入根及 guard/sticky。85 位结果的符号扩展不重复计入。净增 205 bit/DP16，即每路 205 B、全 SM 6.40625 KiB。按原合并口径，算术字段从 73.625 增到 80.03125 KiB，含队列和广播从 95.6875 增到 102.09375 KiB。另计共享回收游标 2×12 bit。未扣新双行的潜在常零位，未计控制扇出和布线。S0～S3 切分不变，尚未用 ASAP7 验证 666.7 ps 周期。

| 对照 | 检查结果 |
|---|---|
| 两种 Release 构建 | CTest 各 20/20，含安装包、SoftFloat、独立流水与分区用例 |
| [逐拍对照](experiments/tc_scheduler/trace.csv) | 176 个回放、37 个定向反例、40 个自测共 146,733 个沿。核对十拍 issued 等于上一沿 booked 后，仅将 issued 对齐两拍，其他字段和访存事务逐字一致。含 6 次在途复位 |
| [逐条指令](experiments/tc_scheduler/stream.csv) | 135 组、7 种窗口配置、6,902 个 K16 步，仅 first、last 提前两拍 |
| [供数压力](experiments/tc_scheduler/supply.csv) | 5 种策略、645 行，仅 first、last_first、last 提前两拍 |

上表链接保留八拍原始归档。独立 A 发现立即回收的相位反例，修正后独立复测 112 组、核验两版发射分别跟随前一拍和前三拍预约，并复核逐拍记录。审计范围仅限固定 FP16 切分。多精度的最大指数、分段乘法和缩放尚未建模。

## 复现

使用仓库依赖，临时构建也需能找到 C++20 SystemC。以本地已安装的前缀和 SoftFloat 配置目录为例。

```bash
export CMAKE_PREFIX_PATH=/tmp/tcmodel_systemc20_install
sf="$PWD/out/build/linux-gcc-debug/vcpkg_installed/x64-linux/share/softfloat"
cmake -G Ninja -S . -B out/single-main -DCMAKE_BUILD_TYPE=Release -Dsoftfloat_DIR="$sf" -DTCMODEL_FP16_EIGHT_CYCLE=OFF
cmake -G Ninja -S . -B out/eight-ref -DCMAKE_BUILD_TYPE=Release -Dsoftfloat_DIR="$sf" -DTCMODEL_FP16_EIGHT_CYCLE=ON
for b in out/single-main out/eight-ref; do
  cmake --build "$b" -j8
  ctest --test-dir "$b" --output-on-failure -j8
done
exe=model/cmodel/examples/tc_frontend/tc_stream_study
python3 scripts/check_tc_stream.py out/single-main/$exe -j7
python3 scripts/check_tc_supply.py out/single-main/$exe -j8
python3 scripts/check_tc_release.py out/eight-ref/$exe out/single-main/$exe -j8
python3 scripts/check_tc_frontend_trace.py --ten -j8
```

独立消费者通过 `tcmodel::cmodel` 继承构建切分，切换版本后须重新编译。独立单流水可显式选择 `--eight` 或 `--baseline`。八拍构建调用逐步、供数和整链回放脚本时加 `--eight`。逐拍脚本省略 `--ten` 时复核历史八拍调度器抽取。
