# 模型目录规则

在 `model/fmodel/` 和 `model/cmodel/` 中，先确定器件归属，再按子模块划分目录。同一器件的功能语义与周期行为使用相同的相对路径。只在有对应实现的模型中建目录。多份相同器件共用一份代码，由上层实例化。

例如，SM 共享前端的描述符和译码归入 `tc_frontend/descriptor/` 和 `tc_frontend/decoder/`，共享调度归入 `tc_frontend/scheduler/`，每个 Tensor Core 本地的发射控制归入 `tensor_core/issue_controller/`。协议字段和合法性检查放在 fmodel，SystemC 端口、时钟和控制状态放在 cmodel。cmodel 可以调用 fmodel。

## 文件归属

- `include/<器件>/<子模块>/` 只放公开头文件。器件整体的公开接口直接放在 `include/<器件>/`。
- `src/<器件>/<子模块>/` 与公开目录对应，存放实现及私有头文件。私有实现细节只在源码树中使用。
- `test/<器件>/<子模块>/` 存放对应的单元测试。跨模块集成测试放在负责组合这些模块的上层器件目录。

使用者通过完整安装路径引用公开接口，例如 `#include <tcmodel/cmodel/tc_frontend/tc_frontend.hpp>`。构建树和安装包保持相同的目录层级。既有平铺入口随所属器件逐步迁移，保留原公开路径和调用方式，必要时在旧路径放转发头。

## 构建与验证

父目录用 `add_subdirectory` 接入器件。器件和独立子模块在各自的 `src` 子目录用 `CMakeLists.txt` 和 `target_sources(... PRIVATE ...)` 显式登记源文件，沿用 `tcmodel_fmodel` 或 `tcmodel_cmodel`。测试仅在 `BUILD_TESTING` 开启时接入。

新增或迁移公开接口时，验证构建树与安装后消费者都能通过导出目标编译和链接。可运行 `ctest --test-dir <构建目录> -R '^(cmake_package|cmodel_package)$' --output-on-failure`。仅构建 fmodel 时也应能独立使用其公开接口。
