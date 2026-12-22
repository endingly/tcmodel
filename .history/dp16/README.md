# DP16 实验归档

按原理查阅：[多精度与块缩放数学索引](../../docs/math/README.md)。下表按研究阶段保留实现、数据与审计。

当前单元的实现见[原生 DP16](../../model/cmodel/src/dp16.cpp)，接口与计时见[周期模型契约](../../docs/cmodel_timing.md)。默认构建无需本目录。这里保存历史候选、实验驱动、原始数据和审计记录。历史文档中的命令和指纹保留当时的路径和配置，当前复现方式见下文。

## 研究记录

| 主题 | 入口 |
|---|---|
| 四块 UE4M3 SM 集成 | [D.2-A 同窗换型](docs/dp16_ue4_sm.md)、[独立审计](docs/dp16_ue4_sm_audit.md)、[数据](docs/experiments/ue4_sm/) |
| 四块 UE4M3 局部硬件评估 | [独立 CPA 与部分积注入](docs/dp16_ue4_hw.md)、[独立审计](docs/dp16_ue4_hw_audit.md)、[分级数据](docs/experiments/ue4_hw/) |
| 四块 UE4M3 数学阶段 D.2 | [共用 52 列网格](docs/dp16_ue4_math.md)、[独立复审](docs/dp16_ue4_math_audit.md)、[数据](docs/experiments/ue4_math/) |
| 四块 UE8M0 SM 集成 | [真实十二拍执行](docs/dp16_r78_sm.md)、[独立复审](docs/dp16_r78_sm_audit.md)、[数据](docs/experiments/r78_sm/) |
| 四块 R78 局部硬件评估 | [独立与共享后端](docs/dp16_r78_hw.md)、[独立复审](docs/dp16_r78_hw_audit.md)、[分级数据](docs/experiments/r78_hw/) |
| 四块 UE8M0 数学阶段 D.1 | [R78 位权压缩](docs/dp16_mx4_math.md)、[独立复审](docs/dp16_mx4_math_audit.md)、[数据](docs/experiments/mx4_math/) |
| 十二拍块缩放阶段 C | [K64 双块合并](docs/dp16_mx64.md)、[独立复审](docs/dp16_mx64_audit.md)、[数据](docs/experiments/mx64/) |
| 十二拍块缩放阶段 B | [K32 真实执行](docs/dp16_mx32.md)、[独立复审](docs/dp16_mx32_audit.md)、[数据](docs/experiments/mx32/) |
| 十二拍块缩放供数阶段 A | [影子验证](docs/dp16_scale_shadow.md)、[实施审计](docs/dp16_scale_shadow_audit.md)、[原始数据](docs/experiments/scale_shadow/) |
| 十二拍块缩放供数入口（设计） | [A1 分时预取与时序](docs/dp16_scale_feed.md)、[独立评审](docs/dp16_scale_feed_audit.md) |
| 十二拍多精度 SM 联合验证 | [集成与精度门槛](docs/dp16_early12.md)、[独立审计](docs/dp16_early12_audit.md)、[数据](docs/experiments/early12/) |
| 无块缩放 S8 至 D | [切分与调度](docs/dp16_accumulate.md)、[独立审计](docs/dp16_accumulate_audit.md)、[数据](docs/experiments/accumulate/) |
| 无块缩放 S6、S7 | [规格化和舍入](docs/dp16_finalize.md)、[独立评审](docs/dp16_finalize_audit.md)、[供数计划](../../.agent_idea/tc-block-scale.md) |
| 全格式共享 S2～S5 | [结构与首轮结果](docs/dp16_unified.md)、[独立审计](docs/dp16_unified_audit.md)、[数据](docs/experiments/unified/) |
| BF16、TF32 动态对齐 | [窗口与共享接线](docs/dp16_window.md)、[独立审计](docs/dp16_window_audit.md)、[数据](docs/experiments/max_align/) |
| 多精度 S2～S4 对齐与规约 | [首轮方案](docs/dp16_s2_s4.md)、[独立审计](docs/dp16_s2_s4_audit.md)、[数据](docs/experiments/s2_s4/) |
| 多精度 S0/S1 面积优化 | [研究结论](docs/dp16_unpack_area.md)、[独立审计](docs/dp16_unpack_area_audit.md)、[数据](docs/experiments/unpack_area/) |
| 多精度解包与整数符号 | [研究结论](docs/dp16_unpack.md)、[独立审计](docs/dp16_unpack_audit.md)、[数据](docs/experiments/unpack/) |
| S0 压缩与 A 驻留 | [接线与时序](docs/dp16_s0_hold.md)、[独立审计](docs/dp16_s0_hold_audit.md)、[数据](docs/experiments/s0_hold/) |
| B-group 控制提前与本地化 | [跨拍与共享结果](docs/dp16_group_control.md)、[独立审计](docs/dp16_group_control_audit.md)、[数据](docs/experiments/group_control/) |
| 乘法级动态移位 | [ASAP7 面积及时序对照](docs/dp16_shift.md)、[独立审计](docs/dp16_shift_audit.md)、[基线数据](docs/experiments/multiplier_b/shift8.csv) |
| 九子阵列多精度乘法器 B | [接线与计数](docs/dp16_multiplier_b.md)、[独立审计](docs/dp16_multiplier_b_audit.md)、[数据](docs/experiments/multiplier_b/cost.csv) |
| 压缩寄存与多格式复用 | [实验与复现](docs/dp16_reuse.md)、[独立审计](docs/dp16_reuse_audit.md)、[数据](docs/experiments/reuse/) |
| 设计取舍与图示 | [决策记录](ideas/fp16-k16-dp8-pairing.md)、[DP16](figures/dp16.svg)、[FP16 流水](figures/fp16_pipeline.svg) |
| 两个 DP8 拼接与原生 DP16 | [配对评审](docs/k16_dp8_pairing_review.md)、[原生方案](docs/k16_native.md)、[审计](docs/k16_native_audit.md) |
| Q 行序与提前派发 | [报告](docs/dp16_q.md)、[审计](docs/dp16_q_audit.md) |
| R 弹性级与最终化 | [报告](docs/dp16_r.md)、[审计](docs/dp16_r_audit.md) |
| S 子块依赖与 TMEM 竞争 | [报告](docs/dp16_s.md)、[审计](docs/dp16_s_audit.md) |
| 基线迁移 | [独立审计](docs/baseline_audit.md)、[逐级比较](model/cmodel/test/compare_dp16.cpp) |

[原始结果](docs/experiments/)保留提交时的 CSV 和配置指纹。[历史模型](model/cmodel/src/dp_k16.cpp)与[对照测试](model/cmodel/tests.cmake)只在显式打开历史构建时编译。手工探针放在 [scripts/probes](scripts/probes/)。[旧 RTL 实验](rtl/experiment/)仅为存档，本次迁移未实现或运行 RTL。

## 复现 cmodel 实验

在仓库根目录执行，使用[归档工程](../deprecated/README.md)作为构建源。将 SystemC 前缀改为本地兼容 C++20 的安装目录。原生 85 位默认使用进位优先行序，旧行序由对照脚本显式传入 `--k16-carry-first 0`。87 位及拼接对照也需要历史构建。

```bash
D=.history/dp16
SC=/tmp/tcmodel_systemc20_install
cmake -S .history/deprecated -B "$D/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$SC" -DTCMODEL_BUILD_CMODEL=ON \
  -DTCMODEL_DP16_HISTORY=ON -DTCMODEL_SOFTFLOAT_TESTS=OFF
cmake --build "$D/build" -j8
ctest --test-dir "$D/build" -R '^(dp_k16|mma_k16|dp16_)' --output-on-failure
E="$D/build/model/cmodel/mma_study"
python3 -B "$D/scripts/check_fp16_k16_pairing.py" "$D/build" \
  --output-dir "$D/out/replay/k16_pair_review" --systemc-prefix "$SC"
python3 -B "$D/scripts/study_fp16_k16.py" "$E"
python3 -B "$D/scripts/study_dp16_q.py" "$E"
python3 -B "$D/scripts/study_dp16_r.py" "$E"
python3 -B "$D/scripts/study_dp16_s.py" "$E"
python3 -B "$D/scripts/study_dp16_s_depth.py" "$E"
```

回放数据位于 `out/replay/`。其中 `k16` 对应原始结果的 `k16_native`，`dp16_chain` 对应 `dp16_q`，其他目录同名。迁移核验覆盖七份 CSV 共 780 行数据。构建目录 `build/` 与本地输出 `out/` 由 Git 忽略，已有本地中间文件也保留在 `out/` 下。
