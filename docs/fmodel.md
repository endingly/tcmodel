# FP16 功能模型

[公共接口](../model/fmodel/include/fmodel.hpp) · [实现](../model/fmodel/src/fmodel.cpp) · [功能存储](../model/fmodel/include/tmem.hpp) · [周期契约](cmodel_timing.md)

`tcmodel::evaluate_fp16(shape, a, b, c, mode)` 接收完整行主序矩阵，返回行主序 FP32 位编码。A 为 M×K，B 为 K×N，元素是 FP16 原始 16 位。默认 accumulate 要求 M×N 个 FP32 初始值，overwrite 要求 C 为空。M、N 各取 8、16、24、32，K 是正的 16 倍数，2K(M+N) 不超过 256 KiB。可先用 `valid_fp16_operands` 检查。非法输入抛出 `std::invalid_argument`。

对每个输出坐标依次计算 K16 步，直接用整数求 16 个乘积之和。每一步先按最近偶数舍入至 36 位根（符号 1、指数 8、尾数 27，正常数含隐藏位共 28 位有效数），再与初值或上一步 FP32 精确相加并按最近偶数舍入至 FP32。覆盖首步直接把根舍入至 FP32，保留全负零点积的负号。分步舍入是可观察的数值约束。例如三步根依次为 2²⁴、1、−2²⁴ 时，覆盖结果为零。

保留次正规数。NaN、零乘无穷以及正负无穷抵消均产生规范 NaN，FP32 编码为 `0x7fc00000`。有限非零值精确抵消得到正零。fmodel 独立于 SystemC、批次顺序与队列状态。周期模型调用同一根值与 FP32 的加法语义，根值生成由各路径实现。SoftFloat 对照覆盖基本转换、乘法及 FP32 加法，另见[独立整作业审计](single_migration_audit.md)。

旧通用功能接口和研究配置可在[历史模型](../.history/deprecated/docs/fmodel.md)中查阅。
