# DP16 实验归档

当前单元的实现见[原生 DP16](../../model/cmodel/src/dp16.cpp)，接口与计时见[周期模型契约](../../docs/cmodel_timing.md)。默认构建无需本目录。这里保存历史候选、实验驱动、原始数据和审计记录。历史文档中的命令和指纹保留当时的路径和配置，当前复现方式见下文。

## 研究记录

| 主题 | 入口 |
|---|---|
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
