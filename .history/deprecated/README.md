# 历史模型独立构建

这里保留 2026-12-16 单流水迁移前的工作树模型、脚本、实验和报告，包括当时未提交的工作。旧 CooperativeMma、逐 K16 退休协议、通用 MMA、DP8 和独立 DP16 均在这里。目录内文档的“主线”按当时版本解释。[当前入口](../../README.md)使用另一套构建与安装目录，不能混用同名的头文件和库。

## 回放八流水

从仓库根运行，使用 C++20 SystemC、Ninja 和 Python。可用 CMake 前缀路径指向已安装的 SystemC，如下所示。也可在本目录使用 VCPKG_ROOT 和 linux-gcc-release 预设，改用对应的构建目录。

```bash
A=.history/deprecated
B=out/migration/previous
cmake -S "$A" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTCMODEL_SOFTFLOAT_TESTS=OFF -DCMAKE_PREFIX_PATH=/tmp/tcmodel_systemc20_install
cmake --build "$B" --target tcgen05_chain_head_study
python3 "$A/replay_long.py" "$B"
```

[回放程序](replay_long.py)运行 M128N256K16、预热 4 条、测 32 条、cast、深度 2/3/3/16/4/4，对照[原表](docs/experiments/ab_transport/sweep.csv)中 control/long/cast 的全部 297 个驱动字段和逐拍轨迹 SHA-256。期望窗口 16,384 拍，整段 19,513 拍。生成的 old-long.csv 和 old-long.trace 留在构建目录。其余历史入口见[前端阶段报告](docs/fp16_operand_frontend.md)和[旧周期契约](docs/cmodel_timing.md)。旧 DP16 实验仍在仓库的 .history/dp16，通过相对符号链接复用。

[交接清单](docs/experiments/dp16_lza/native_manifest.json)按本目录计算。检查历史证据可在本目录执行 `python3 -B rtl/experiment/lza/verify.py`。

## 包含早期 DP16 对照的历史回归

以下命令另建启用 TCMODEL_DP16_HISTORY 的 Release 目录。这里关闭 SoftFloat，主线单独启用该参考。早期脚本的公共依赖位于本快照的 scripts 下，输出仍在独立目录。完整的 DP16 研究索引见[早期归档](../dp16/README.md)。

```bash
B=out/migration/dp16-history
cmake -S .history/deprecated -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTCMODEL_DP16_HISTORY=ON -DTCMODEL_SOFTFLOAT_TESTS=OFF \
  -DCMAKE_PREFIX_PATH=/tmp/tcmodel_systemc20_install
cmake --build "$B" -j12
ctest --test-dir "$B" -j14 --output-on-failure
python3 -B .history/dp16/scripts/study_fp16_k16.py "$B/model/cmodel/mma_study" \
  --out out/migration/k16 --jobs 6
cmp out/migration/k16/results.csv .history/dp16/docs/experiments/k16_native/results.csv
```
