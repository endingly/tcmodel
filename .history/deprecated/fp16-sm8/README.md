# 八流水与 32 流水实验归档

2026-12-17 保存切换默认入口前的完整可构建版本。包含单分区双流水、八流水、TS、TMEM 各端口和延迟对照、跨步调度实验及配套脚本。这里保留独立的公共头、fmodel、依赖配置和测试，避免新旧 ABI 互相影响。根项目不会编译、安装或导出此目录。

在这里运行旧命令，预设仍需配置 VCPKG_ROOT。原始数据保留在[项目实验目录](../../../docs/experiments/)，脚本已按归档位置调整数据查找路径。可用以下命令在仓库根目录另建构建树，复现[原报告](../../../docs/tmem_chain.md)。生成结果写入 out，不覆盖基准。

```bash
archive=.history/deprecated/fp16-sm8
cmake -S "$archive" -B out/sm8-history -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build out/sm8-history
ctest --test-dir out/sm8-history --output-on-failure
python3 "$archive/scripts/run_tmem_chain.py" --run out/sm8-history/model/cmodel/tmem_service --directory out/sm8-replay
```

当前接口见[周期契约](../../../docs/cmodel_timing.md)。更早的 CooperativeMma 和 DP8 版本见[上一级归档](../README.md)。
