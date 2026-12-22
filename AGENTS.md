# tcmodel 工程协作指南

本指南适用于整个仓库。开始工作时先阅读与任务相关的模型契约，检查当前工作区改动，保留用户及其他 agent 尚未提交的工作。

## 工程边界

- 在对话回复和项目文档中书写公式时，遵循 [Markdown 公式渲染规则](.agent/markdown-math.md)。
- 优化思路只要涉及数值原理，就须按[数值原理归档规则](.agent/numerical-principles.md)同步维护 [docs/math/](docs/math/README.md) 下的独立专题和索引，包括尚未实施的方案。
- 修改根目录 `README.md` 时遵循 [README 维护规则](.agent/readme.md)。
- 在 fmodel 和 cmodel 中新增或迁移代码时，按[模型目录规则](.agent/model-layout.md)以物理器件及其子模块划分路径。
- [功能模型](docs/fmodel.md)位于 `model/fmodel/`，负责数值语义、参考结果和功能存储。保持它独立于 SystemC 时序和流水状态。
- [周期模型](docs/cmodel_timing.md)位于 `model/cmodel/`，负责流水、握手、调度和资源建模。可以调用 fmodel 的功能实现。调整微架构时，明确区分数值变化与周期变化。
- `scripts/` 存放实验与分析脚本，`docs/` 记录研究结论，`docs/experiments/` 保存可复核的数据。实验候选与默认配置分开记录。
- 当前工作以体系结构研究为主。除非任务明确涉及 RTL，优先在 fmodel 和 cmodel 中验证。注明频率假设、计时边界和预算口径，区分模型估计与物理实现结果。

## Agent 协作与独立审计

分派任务和评审架构改进时遵循 [Agent 协作与编排规则](.agents/orchestration.md)。架构 A 负责总体设计和集成，可并行调度多个 B 分方向实现。每个 B 可调度多个 C 协助扫描、测试、整理结果和执行已授权的 Git 提交。

架构改进由未参与该项设计或实施的独立 A 评审。架构 A 不得自审。缺少独立审计时，将方案标记为“待独立 A 审计”，保留相关证据与分歧。

## 想法共享

所有 agent 都可以将工程想法写入 [`.agent_idea/`](.agent_idea/)，每个独立主题一份 Markdown 文件。提出新方案前先查阅相关记录，已有主题可追加带日期和来源的反馈。记录时写清背景、取舍和验证方法，区分待验证提案与已采纳决策。

详见[工程想法共享规则](.agents/ideas.md)。示例见 [DP8 最终进位传播加法器选型](.agent_idea/dp8-final-cpa.md)。

## 构建与验证

优先复用已有构建目录。使用仓库的 [CMake 预设](CMakePresets.json) 时，先确认 `VCPKG_ROOT` 指向 vcpkg，且已安装 CMake、Ninja、GCC 和 Python。Release 预设的常用命令如下。

```bash
cmake --preset linux-gcc-release
cmake --build --preset linux-gcc-release
ctest --preset linux-gcc-release
```

- 数值调整覆盖舍入边界、特殊值、抵消及独立参考对照。流水调整覆盖正常发射、反压、复位、尾组和标签守恒。
- 运行与改动相关的测试，记录未启用的验证项。实验报告注明配置、复现命令和数据来源。纯文档改动检查相对链接与格式即可。
