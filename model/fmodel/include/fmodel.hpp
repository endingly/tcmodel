#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

/** @file fmodel.hpp
 *  @brief FP16 点积与矩阵乘加的位精确功能模型及阶段追踪接口。
 *  @note 所有数值接口均接收原始位编码；内部计算不依赖宿主浮点环境。
 */
namespace tcmodel {

using Fp16Bits                          = std::uint16_t;  ///< FP16 的原始位编码。
using Fp32Bits                          = std::uint32_t;  ///< FP32 的原始位编码。
inline constexpr Fp32Bits canonical_nan = 0x7fc00000U;    ///< 统一的正号 quiet NaN。

/** @brief 浮点位编码的数值分类。 */
enum class FloatClass { zero, subnormal, normal, infinity, nan };

/** @brief 浮点解码结果；有限值等于 (-1)^sign × significand × 2^exponent。 */
struct DecodedFloat {
  std::uint32_t bits{};            ///< 保留输入的原始编码，包括 NaN 载荷。
  unsigned      bit_width{};       ///< 输入编码宽度，取 16 或 32。
  bool          sign{};            ///< 符号位，负数为真。
  FloatClass    classification{};  ///< 数值分类。
  std::uint32_t significand{};     ///< 有限数的整数尾数，规格化数包含隐藏位。
  int           exponent{};        ///< 整数尾数对应的二进制缩放指数；特殊值置零。
};

/** @brief FP16 乘法的完整乘积；有限非零乘积可被 FP32 精确表示。 */
struct Product {
  bool          sign{};            ///< 乘积符号；零值保留异或得到的符号。
  FloatClass    classification{};  ///< 乘积分类；0×Inf 为 NaN。
  std::uint32_t significand{};     ///< 完整整数乘积尾数，最多 22 位。
  int           exponent{};        ///< 完整尾数对应的二进制缩放指数。
  Fp32Bits      bits{};            ///< 乘积对应的 FP32 编码，NaN 统一规范化。
};

/** @brief 功能阶段标识，不表示周期或寄存器边界。 */
enum class Stage { decode_a, decode_b, decode_c, multiply, reduce_dp, reduce_partials, accumulate };
/** @brief 阶段节点执行的操作；forward 不执行浮点加法。 */
enum class Operation { decode, multiply, add, forward };

/** @brief 追踪中的位编码值。 */
struct BitValue {
  std::uint32_t bits{};       ///< 原始位编码。
  unsigned      bit_width{};  ///< 编码宽度，取 16 或 32。
};

/** @brief 输出矩阵中的元素坐标。 */
struct Coordinate {
  std::size_t row{};     ///< 从零开始的行坐标。
  std::size_t column{};  ///< 从零开始的列坐标。
};

/** @brief 结构计算路径的一个阶段节点；编号等于节点在追踪数组中的下标。 */
struct TraceNode {
  std::size_t                 id{};          ///< 本次点积内唯一的节点编号。
  Stage                       stage{};       ///< 节点所属的逻辑阶段。
  Operation                   operation{};   ///< 节点执行的操作。
  Coordinate                  coordinate{};  ///< 本节点对应的输出矩阵元素。
  std::optional<std::size_t>  k_index;       ///< 输入或乘积对应的 K 下标。
  std::optional<std::size_t>  group;         ///< DP 分组下标；跨组归约时为空。
  std::size_t                 level{};       ///< 当前归约阶段内从零开始的树层级。
  std::vector<std::size_t>    parents;       ///< 输入来源节点编号，按操作数顺序排列。
  std::vector<BitValue>       inputs;        ///< 节点输入的位编码。
  BitValue                    output{};      ///< 节点输出的位编码。
  std::optional<DecodedFloat> decoded;       ///< 解码阶段的字段信息。
  std::optional<Product>      product;       ///< 乘法阶段的完整乘积信息。
};

/** @brief 单个点积的结构配置。 */
struct DotConfig {
  std::size_t dp_width{4};   ///< DP 分组宽度，只允许 4、8、16。
  bool        trace{false};  ///< 是否记录结构路径的全部有效阶段节点。
};

/** @brief 一个点积的两条数值路径及可选追踪结果。 */
struct DotResult {
  Fp32Bits               exact{};       ///< 精确求和并在最后一次 RNE 舍入的结果。
  Fp32Bits               structural{};  ///< 平衡 FP32 加法树归约后再加入 C 的结果。
  std::vector<TraceNode> trace;         ///< 结构路径追踪；关闭追踪时为空。
};

/** @brief 矩阵乘加的逻辑尺寸。 */
struct Shape {
  std::size_t m{16};  ///< 输出行数，范围为 1～16。
  std::size_t n{8};   ///< 输出列数，范围为 1～8。
  std::size_t k{16};  ///< 点积长度，范围为 1～64。
};

/** @brief MMA 的逻辑分组与追踪配置。 */
struct MmaConfig {
  Shape                     shape{};        ///< 本次计算的矩阵尺寸。
  std::size_t               dp_width{4};    ///< DP 分组宽度，只允许 4、8、16。
  std::optional<Coordinate> trace_element;  ///< 需要追踪的唯一输出元素；空值关闭追踪。
};

/** @brief 按行优先排列的 MMA 结果。 */
struct MmaResult {
  Shape                  shape{};     ///< 输出对应的矩阵尺寸。
  std::vector<Fp32Bits>  exact;       ///< 各输出元素的精确参考结果。
  std::vector<Fp32Bits>  structural;  ///< 各输出元素的结构计算结果。
  std::vector<TraceNode> trace;       ///< 所选输出元素的结构路径追踪。
};

/** @brief 解码 FP16 原始位编码。
 *  @param bits FP16 编码。
 *  @return 符号、分类、整数尾数及二进制缩放指数。
 */
[[nodiscard]] DecodedFloat decode_fp16(Fp16Bits bits);
/** @brief 解码 FP32 原始位编码。
 *  @param bits FP32 编码。
 *  @return 符号、分类、整数尾数及二进制缩放指数。
 */
[[nodiscard]] DecodedFloat decode_fp32(Fp32Bits bits);
/** @brief 将 FP16 精确转换为 FP32；NaN 输出统一为规范 quiet NaN。
 *  @param bits FP16 编码。
 *  @return FP32 编码；保留零值符号及非规格化输入的数值。
 */
[[nodiscard]] Fp32Bits fp16_to_fp32(Fp16Bits bits);
/** @brief 计算两个 FP16 的完整乘积。
 *  @param a 第一个 FP16 操作数。
 *  @param b 第二个 FP16 操作数。
 *  @return 完整整数尾数、指数以及精确的 FP32 编码；0×Inf 输出 NaN。
 */
[[nodiscard]] Product multiply_fp16(Fp16Bits a, Fp16Bits b);
/** @brief 以 RNE 计算一次 FP32 加法，保留非规格化数并统一 NaN 编码。
 *  @param a 第一个 FP32 操作数。
 *  @param b 第二个 FP32 操作数。
 *  @return FP32 结果；精确抵消为正零，两个负零之和为负零。
 */
[[nodiscard]] Fp32Bits add_fp32(Fp32Bits a, Fp32Bits b);
/** @brief 按相邻项配对执行平衡 FP32 树归约，每个加法节点均采用 RNE。
 *  @param values 按 K 顺序排列的 1～64 个 FP32 编码。
 *  @return 树根的 FP32 编码；无效补齐项直接旁路。
 *  @throws std::invalid_argument 输入为空或长度超过 64。
 */
[[nodiscard]] Fp32Bits reduce_fp32(std::span<const Fp32Bits> values);
/** @brief 计算 C＋Σ(A×B) 的精确路径和结构路径。
 *  @param a 长度为 1～64 的 FP16 向量。
 *  @param b 与 a 等长的 FP16 向量。
 *  @param c 最后加入的 FP32 累加输入。
 *  @param config DP 分组宽度及追踪开关。
 *  @return 两条数值路径的结果及可选阶段追踪。
 *  @throws std::invalid_argument 长度或 DP 宽度不合法。
 *  @note 单个点积的追踪坐标固定为 (0,0)。
 */
[[nodiscard]] DotResult evaluate_dot(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                                     Fp32Bits c, DotConfig config = {});
/** @brief 按行优先布局计算 D＝AB＋C，逐个输出元素拆分为 DP 任务。
 *  @param a 大小为 M×K 的 FP16 矩阵。
 *  @param b 大小为 K×N 的 FP16 矩阵。
 *  @param c 大小为 M×N 的 FP32 矩阵。
 *  @param config Shape、DP 宽度及可选追踪坐标。
 *  @return 两条路径的矩阵结果及所选元素的追踪。
 *  @throws std::invalid_argument 尺寸、数组长度、DP 宽度或追踪坐标不合法。
 */
[[nodiscard]] MmaResult evaluate_mma(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                                     std::span<const Fp32Bits> c, MmaConfig config = {});
/** @brief 返回阶段对应的稳定文本名称。
 *  @param stage 功能阶段。
 *  @return 用于追踪导出的名称。
 */
[[nodiscard]] const char* stage_name(Stage stage);
/** @brief 返回操作对应的稳定文本名称。
 *  @param operation 节点操作。
 *  @return 用于追踪导出的名称。
 */
[[nodiscard]] const char* operation_name(Operation operation);
/** @brief 返回浮点分类对应的稳定文本名称。
 *  @param classification 数值分类。
 *  @return 用于追踪导出的名称。
 */
[[nodiscard]] const char* class_name(FloatClass classification);

}  // namespace tcmodel
