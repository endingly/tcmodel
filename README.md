# tcmodel

tcmodel 是一个用 C++20 和 SystemC 开发的张量计算架构研究项目，用于验证 FP16 矩阵乘法与 FP32 累加的数值结果，评估流水线调度和存储访问对吞吐的影响。

## 项目结构

- [model/fmodel/](model/fmodel/) 提供功能模型，计算数值参考结果。
- [model/cmodel/](model/cmodel/) 提供周期模型，模拟流水线、共享存储和张量存储。
- [scripts/](scripts/) 存放实验与分析脚本。
- [docs/](docs/) 存放模型说明、实验报告和数据。

## 编译与测试

在 Linux 上安装支持 C++20 的 GCC、CMake 3.25 或更高版本、Ninja、Python 3 和 vcpkg。将 `VCPKG_ROOT` 设为 vcpkg 根目录，在项目根目录执行以下命令。

```bash
cmake --preset linux-gcc-release
cmake --build --preset linux-gcc-release
ctest --preset linux-gcc-release
```

## 使用

运行单 SM 与单流水线示例，查看 CSV 格式的周期数、访存量和吞吐数据。

```bash
./out/build/linux-gcc-release/model/cmodel/sm_study
./out/build/linux-gcc-release/model/cmodel/fp16_study
```

在 CMake 项目中使用时，按需链接 [功能模型](docs/fmodel.md) `tcmodel::fmodel` 或 [周期模型](docs/cmodel_timing.md) `tcmodel::cmodel`。
