#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

/** @file fmodel.hpp
 *  @brief FP16 封闭作业的位精确功能模型。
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
  unsigned      bit_width{};       ///< 输入编码宽度（TF32 取 32 位容器宽度）。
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

using PartialBits = std::uint64_t;
/** @brief 矩阵乘加的逻辑尺寸。 */
struct Shape {
  std::size_t m{16};  ///< 输出行数。
  std::size_t n{8};   ///< 输出列数。
  std::size_t k{16};  ///< 点积长度，正的 16 倍数。
};

enum class AccumulatorMode { accumulate, overwrite };

inline constexpr std::size_t fp16_smem_bytes = 256 * 1024;
[[nodiscard]] DecodedFloat   decode_fp16(Fp16Bits);
[[nodiscard]] DecodedFloat   decode_fp32(Fp32Bits);
[[nodiscard]] Fp32Bits       fp16_to_fp32(Fp16Bits);
[[nodiscard]] Product        multiply_fp16(Fp16Bits, Fp16Bits);
[[nodiscard]] Fp32Bits       add_fp32(Fp32Bits, Fp32Bits);
/// 36 位根与可选 FP32 累加值相加，按最近偶数舍入至 FP32。
[[nodiscard]] Fp32Bits finish_partial(PartialBits root, std::optional<Fp32Bits> c);
/// 把 2^-48 格点的 85 位有符号补码转换成 36 位根。
[[nodiscard]] PartialBits normalize_dp16(std::uint64_t low, std::uint32_t upper);
[[nodiscard]] bool valid_fp16_operands(Shape shape, std::span<const Fp16Bits> a,
                                       std::span<const Fp16Bits> b, std::span<const Fp32Bits> c,
                                       AccumulatorMode mode) noexcept;
/// 行主序完整作业。每个 K16 步独立形成根并舍入 FP32，不观察中间版本。
[[nodiscard]] std::vector<Fp32Bits> evaluate_fp16(
    Shape shape, std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
    std::span<const Fp32Bits> c, AccumulatorMode mode = AccumulatorMode::accumulate);
/// SM 参考模型支持已驻留的 smem、tmem，预留的 copy_to_tmem 不可执行。
enum class OperandSource { smem, tmem, copy_to_tmem };
[[nodiscard]] bool valid_fp16_sm_operands(Shape shape, std::span<const Fp16Bits> a,
                                          std::span<const Fp16Bits> b, std::span<const Fp32Bits> c,
                                          AccumulatorMode mode,
                                          OperandSource   source = OperandSource::smem) noexcept;
/// M64/128，N8..256，K 表示同址 K16 指令链的总规约长度。每个 K16 步独立形成根并舍入 FP32，不观察中间版本。
[[nodiscard]] std::vector<Fp32Bits> evaluate_fp16_sm(
    Shape shape, std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
    std::span<const Fp32Bits> c, AccumulatorMode mode = AccumulatorMode::accumulate,
    OperandSource source = OperandSource::smem);
}
