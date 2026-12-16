# tcmodel

当前主线只构建 FP16 封闭作业的[功能模型](docs/fmodel.md)和[单流水周期模型](docs/cmodel_timing.md)。`tcmodel::Fp16Pipeline` 默认采用方案 C 八拍，构造时指定 `tcmodel::Fp16Finalization::baseline` 可切换到十拍。两者每步完成一次 K16 点积及 FP32 反馈，整份作业仅返回最终 D。

[单流水实测](docs/single_fp16.md) · [独立审计](docs/single_migration_audit.md) · [八流水协同分析](docs/single_cooperation.md) · [旧模型回放](.history/deprecated/README.md)

## 构建和验证

设置 VCPKG_ROOT，使用 CMake 预设、Ninja、GCC 和 Python。仅构建功能模型可设 `-DTCMODEL_BUILD_CMODEL=OFF`。

```bash
cmake --preset linux-gcc-release
cmake --build --preset linux-gcc-release
ctest --preset linux-gcc-release
B=out/build/linux-gcc-release
"$B/model/cmodel/fp16_study" > "$B/native_c.csv"
"$B/model/cmodel/fp16_study" --baseline > "$B/native_baseline.csv"
cmp "$B/native_c.csv" docs/experiments/dp16_lza/native_c.csv
cmp "$B/native_baseline.csv" docs/experiments/dp16_lza/native_baseline.csv
```

C++20 调用方分别链接 `tcmodel::fmodel`、`tcmodel::cmodel`。旧通用接口、CooperativeMma、其他算术候选、相关脚本与 RTL 实验保存在独立的 [.history/deprecated](.history/deprecated/README.md)，不参加主线构建或安装。切换版本请使用干净的安装前缀，避免混入旧头文件。
