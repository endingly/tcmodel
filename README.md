# tcmodel

FP16 Dot-Product／MMA 的 C++20 功能模型。首版提供位精确的数值计算和阶段数据，不模拟周期、发射间隔、反压或物理 Engine 数量。

- FP16 输入，FP32 的 C 输入及 D 输出，行优先矩阵布局。
- DP4／DP8／DP16；`1≤M≤16`、`1≤N≤8`、`1≤K≤64`。
- 精确求和后一次舍入的参考路径，以及每个 FP32 加法节点均舍入的结构路径。
- 查看 FP16 解码、完整乘积、DP 内归约、跨 DP 归约和最后加入 C 的阶段数据。
- 自有 C++ 代码采用中文 Doxygen 注释，Python 测试采用中文文档字符串。

## 构建与测试

使用 GCC、Ninja、CMake 3.25 或更新版本，以及 Python 3.11 或更新版本。依赖采用 vcpkg manifest 模式，baseline 与相邻的 `ptx_frontend` 一致。工程只提供 GCC presets。

```bash
export VCPKG_ROOT=/path/to/vcpkg
cmake --preset linux-gcc-debug
cmake --build --preset linux-gcc-debug
ctest --preset linux-gcc-debug
```

Release 构建使用 `linux-gcc-release`，上述三个命令的 preset 名称相应替换即可。

核心库没有第三方依赖。默认测试启用 SoftFloat 3e；通过 `ports/softfloat` overlay port 管理下载、源码 SHA512、编译、安装及许可证，配置阶段自动选用 manifest 的 `softfloat-tests` feature。该 port 仅提供测试需要的 FP16 转换和 FP32 加法、乘法子集，目前支持 Linux x64。

离线或仅构建核心时，可关闭 SoftFloat 对照，不需要 vcpkg：

```bash
cmake -S . -B build -G Ninja -DTCMODEL_SOFTFLOAT_TESTS=OFF -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

关闭全部测试时加上 `-DBUILD_TESTING=OFF`，构建核心和示例不需要 Python。

## 示例

```bash
out/build/linux-gcc-debug/tcmodel_demo --m 1 --n 1 --k 5 --dp 8 --trace 0 0
out/build/linux-gcc-debug/tcmodel_demo --m 3 --n 5 --k 17 --dp 16 --json --no-trace
```

默认参数是 `m16n8k16`、DP4，并追踪 `D[0,0]`。内置输入重复四项乘积 `[2^24, 1, -2^24, 1]`：每组的精确和为 2，FP32 平衡树结果为 1。因此默认输出元素的精确结果为 8（`0x41000000`），结构结果为 4（`0x40800000`）。两条路径的差异用于精度分析，不作为结构路径的功能错误。

`--input 文件` 可读入自己的矩阵。文件依次包含 `M×K` 个 A、`K×N` 个 B、`M×N` 个 C，全部为行优先的十六进制原始位编码，用空白分隔；`0x` 前缀可省略，不接受多余元素。

例如 `m1n1k4`：

```text
6c00 3c00 ec00 3c00
6c00 3c00 6c00 3c00
00000000
```

```bash
out/build/linux-gcc-debug/tcmodel_demo --m 1 --n 1 --k 4 --input input.txt --json
```

JSON 提供 `shape`、`dp_width`、`exact`、`structural` 和 `trace`。位编码以十六进制字符串表示，Inf／NaN 不会产生非法 JSON 数字。错误输入输出中文诊断，退出码为 2。

## C++ 接口

链接 CMake target `tcmodel::fmodel`，包含 `<tcmodel/fmodel/fmodel.hpp>`：

```cpp
#include <array>
#include <tcmodel/fmodel/fmodel.hpp>

int main() {
    const std::array<tcmodel::Fp16Bits, 4> a{0x6c00, 0x3c00, 0xec00, 0x3c00};
    const std::array<tcmodel::Fp16Bits, 4> b{0x6c00, 0x3c00, 0x6c00, 0x3c00};
    const auto dot = tcmodel::evaluate_dot(a, b, 0, {.dp_width = 4, .trace = true});
    return dot.exact == 0x40000000 && dot.structural == 0x3f800000 ? 0 : 1;
}
```

`evaluate_mma` 接收 A／B／C 的 `std::span` 和 `MmaConfig`；结果包含两组行优先 FP32 编码。`trace_element` 指定唯一追踪元素，默认关闭。`evaluate_dot` 可单独开启追踪，坐标为 `(0,0)`。输入尺寸、元素数量、DP 宽度和追踪坐标均进行检查，非法配置抛出 `std::invalid_argument`。

独立数值函数包括 `decode_fp16`、`decode_fp32`、`fp16_to_fp32`、`multiply_fp16`、`add_fp32` 和 `reduce_fp32`。阶段接口和字段说明见头文件的中文 Doxygen 注释；详细数值契约见 [功能模型说明](docs/fmodel.md)。

## 头文件注册与安装包

源码头文件平铺在 `model/fmodel/include/fmodel.hpp`，不重复项目名或模块名目录。`cmake/register_headers.cmake` 在构建目录创建命名空间路径的符号链接，因此源码消费者和安装包消费者都使用 `<tcmodel/fmodel/fmodel.hpp>`。

```bash
cmake --install out/build/linux-gcc-release --prefix /path/to/tcmodel-install
```

独立消费者通过安装前缀或构建目录查找包，无需手动配置头文件路径：

```cmake
find_package(tcmodel 0.1 CONFIG REQUIRED COMPONENTS fmodel)
target_link_libraries(my_target PRIVATE tcmodel::fmodel)
```

安装包支持迁移，不携带源码目录、构建目录或 SoftFloat 测试依赖。设置 `CMAKE_PREFIX_PATH` 为安装前缀，或设置 `tcmodel_DIR` 为构建目录／安装包配置目录。也可使用 `add_subdirectory` 接入源码。

`register_headers.cmake`、`install_project_targets.cmake` 和通用包配置模板由相邻 `ptx_frontend` 的模块提取并适配，去除了 PTX 专用资源和路径。原模块的 MIT 许可证保留在 `cmake/LICENSE.ptx_frontend`。

## 测试与目录

所有功能模型测试位于 `model/fmodel/test`，由 CTest 执行：

| 测试 | 核验内容 |
|---|---|
| `fmodel` | 数值边界、阶段重放、K=1～64、DP 宽度不变量、MMA 映射及非法输入 |
| `exact_fraction_oracle` | Python Fraction 独立计算完整点积、平衡树及 FP32 加法 |
| `demo_cli` | CLI、矩阵文件、JSON 拓扑及独立 MMA 对照 |
| `cmake_package` | 构建目录导出、安装迁移、组件校验及 `add_subdirectory` 消费者 |
| `softfloat_reference` | 穷举 65,536 种 FP16 编码；边界与固定种子的百万次 FP32 加法、十万次乘法对照 |

`model/fmodel/include` 平铺公共头文件，`model/fmodel/src` 实现计算及示例，`cmake` 存放头文件注册及安装导出模块。`model/cmodel`、`rtl` 和根目录的 `python` 为后续工作保留。
