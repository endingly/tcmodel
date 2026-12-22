#include "tensor_core/dp16/exact_sum.hpp"
#include "tcmodel/fmodel/fmodel.hpp"
#include "tcmodel/fmodel/tmem.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <utility>

namespace tcmodel {
namespace {

constexpr Fp32Bits sign_mask         = 0x80000000U;
constexpr Fp32Bits positive_infinity = 0x7f800000U;

// 保留 FP16 主线的 320 位累加范围，最低位为 FP32 最小非规格化值。
using Magnitude = detail::Magnitude<5, -149>;
using SignedMagnitude = detail::SignedMagnitude<Magnitude>;

/** @brief 对精确整数执行一次 FP32 最近偶数舍入；非规格化结果直接精确编码。 */
Fp32Bits round_fp32(const SignedMagnitude& value, bool negative_zero = false) {
  int highest = value.magnitude.highest_bit();
  if (highest < 0)
    return negative_zero ? sign_mask : 0;
  const auto sign = value.sign ? sign_mask : 0;
  if (highest < 23)
    return sign | static_cast<Fp32Bits>(value.magnitude.shifted(0));
  const auto shift       = static_cast<unsigned>(highest - 23);
  auto       significand = value.magnitude.shifted(shift);
  if (shift != 0 && value.magnitude.bit(shift - 1) &&
      (value.magnitude.any_below(shift - 1) || (significand & 1U) != 0)) {
    ++significand;
    if (significand == 0x1000000U) {
      significand >>= 1;
      ++highest;
    }
  }
  const auto exponent = static_cast<unsigned>(highest - 22);
  if (exponent >= 255)
    return sign | positive_infinity;
  return sign | (exponent << 23) | static_cast<Fp32Bits>(significand & 0x7fffffU);
}

/** @brief 根据有限数的整数尾数与指数生成 FP32 编码。 */
Fp32Bits encode_finite(std::uint32_t significand, int exponent, bool sign) {
  SignedMagnitude value;
  value.add(Magnitude::term(significand, exponent), sign);
  return round_fp32(value, sign && significand == 0);
}

PartialBits round_partial(const SignedMagnitude& x, unsigned g, bool negative_zero);

/** @brief 仅累加本步的 16 个完整乘积。 */
PartialBits rounded_sum(std::span<const Product> products) {
  constexpr unsigned g = 4;
  SignedMagnitude    value;
  bool               nan               = false;
  bool               positive_inf      = false;
  bool               negative_inf      = false;
  bool               all_negative_zero = true;
  const auto         add = [&](FloatClass classification, bool sign, std::uint32_t significand,
                       int exponent) {
    if (classification == FloatClass::nan)
      nan = true;
    else if (classification == FloatClass::infinity) {
      (sign ? negative_inf : positive_inf) = true;
    } else {
      value.add(Magnitude::term(significand, exponent), sign);
    }
    all_negative_zero = all_negative_zero && classification == FloatClass::zero && sign;
  };
  for (const auto& product : products) {
    add(product.classification, product.sign, product.significand, product.exponent);
  }
  if (nan || (positive_inf && negative_inf))
    return PartialBits(canonical_nan) << g;
  if (positive_inf || negative_inf)
    return PartialBits(positive_infinity | (negative_inf ? sign_mask : 0)) << g;
  return round_partial(value, g, all_negative_zero);
}

// 仅处理 FP16 乘积及其部分和。最小非零值为 2^-48，故不需要扩展格式的非规格化通路。
PartialBits round_partial(const SignedMagnitude& x, unsigned g, bool negative_zero) {
  if (!g)
    return round_fp32(x, negative_zero);
  int top = x.magnitude.highest_bit();
  if (top < 0)
    return PartialBits(negative_zero ? sign_mask : 0) << g;
  const unsigned frac = 23 + g;
  if (top < 101)
    throw std::invalid_argument("部分和低于 FP16 乘积范围");
  auto shift = static_cast<unsigned>(top) - frac;
  auto sig   = x.magnitude.shifted(shift);
  if (x.magnitude.bit(shift - 1) && (x.magnitude.any_below(shift - 1) || (sig & 1)))
    ++sig;
  if (sig == (PartialBits{2} << frac)) {
    sig >>= 1;
    ++top;
  }
  const auto sign = PartialBits(x.sign ? sign_mask : 0) << g;
  if (top >= 277)
    return sign | (PartialBits(positive_infinity) << g);
  return sign | (PartialBits(top - 22) << frac) | (sig & ((PartialBits{1} << frac) - 1));
}

Fp32Bits combine_partial(PartialBits a, Fp32Bits b) {
  constexpr unsigned ga = 4, gb = 0;
  auto               left  = decode_fp32(static_cast<Fp32Bits>(a >> ga));
  auto               right = decode_fp32(static_cast<Fp32Bits>(b >> gb));
  if (left.classification == FloatClass::nan || right.classification == FloatClass::nan ||
      left.classification == FloatClass::infinity || right.classification == FloatClass::infinity)
    return add_fp32(left.bits, right.bits);
  SignedMagnitude x;
  auto            put = [&](const DecodedFloat& v, PartialBits bits, unsigned extra) {
    if (!v.significand)
      return;
    if (v.exponent - static_cast<int>(extra) < -149)
      throw std::invalid_argument("部分和指数越界");
    auto sig = (PartialBits(v.significand) << extra) | (bits & ((PartialBits{1} << extra) - 1));
    x.add(Magnitude::term(sig, v.exponent - static_cast<int>(extra)), v.sign);
  };
  put(left, a, ga);
  put(right, b, gb);
  return round_fp32(x, !left.significand && !right.significand && left.sign && right.sign);
}
}
Fp32Bits finish_partial(PartialBits root, std::optional<Fp32Bits> c) {
  // -0 是保留两个零符号的加法单位元。覆盖也要把扩展根舍入到 FP32。
  return combine_partial(root, c.value_or(sign_mask));
}

PartialBits normalize_dp16(std::uint64_t low, std::uint32_t upper) {
  constexpr unsigned width = 85, guard_bits = 4;
  const auto         mask     = (1U << (width - 64)) - 1;
  const bool         negative = (upper & (1U << (width - 65))) != 0;
  const auto         high     = (negative ? 0U - upper - (low != 0) : upper) & mask;
  SignedMagnitude    value;
  value.add(Magnitude::term(negative ? 0 - low : low, -48), negative);
  value.add(Magnitude::term(high, 16), negative);
  return round_partial(value, guard_bits, false);
}

DecodedFloat decode_fp16(Fp16Bits bits) {
  DecodedFloat value;
  value.bits          = bits;
  value.bit_width     = 16;
  value.sign          = (bits & 0x8000U) != 0;
  const auto exponent = (bits >> 10) & 0x1fU;
  const auto fraction = bits & 0x3ffU;
  if (exponent == 31)
    value.classification = fraction != 0 ? FloatClass::nan : FloatClass::infinity;
  else {
    value.significand    = exponent != 0 ? 0x400U | fraction : fraction;
    value.exponent       = exponent != 0 ? static_cast<int>(exponent) - 25 : -24;
    value.classification = exponent != 0
                               ? FloatClass::normal
                               : (fraction != 0 ? FloatClass::subnormal : FloatClass::zero);
  }
  return value;
}

DecodedFloat decode_fp32(Fp32Bits bits) {
  DecodedFloat value;
  value.bits          = bits;
  value.bit_width     = 32;
  value.sign          = (bits & sign_mask) != 0;
  const auto exponent = (bits >> 23) & 0xffU;
  const auto fraction = bits & 0x7fffffU;
  if (exponent == 255)
    value.classification = fraction != 0 ? FloatClass::nan : FloatClass::infinity;
  else {
    value.significand    = exponent != 0 ? 0x800000U | fraction : fraction;
    value.exponent       = exponent != 0 ? static_cast<int>(exponent) - 150 : -149;
    value.classification = exponent != 0
                               ? FloatClass::normal
                               : (fraction != 0 ? FloatClass::subnormal : FloatClass::zero);
  }
  return value;
}

Fp32Bits fp16_to_fp32(Fp16Bits bits) {
  const auto value = decode_fp16(bits);
  if (value.classification == FloatClass::nan)
    return canonical_nan;
  if (value.classification == FloatClass::infinity)
    return positive_infinity | (value.sign ? sign_mask : 0);
  return encode_finite(value.significand, value.exponent, value.sign);
}

Product multiply_fp16(Fp16Bits a, Fp16Bits b) {
  const auto left  = decode_fp16(a);
  const auto right = decode_fp16(b);
  Product    result;
  result.sign          = left.sign != right.sign;
  const bool left_inf  = left.classification == FloatClass::infinity;
  const bool right_inf = right.classification == FloatClass::infinity;
  if (left.classification == FloatClass::nan || right.classification == FloatClass::nan ||
      (left_inf && right.classification == FloatClass::zero) ||
      (right_inf && left.classification == FloatClass::zero)) {
    result.classification = FloatClass::nan;
    result.bits           = canonical_nan;
  } else if (left_inf || right_inf) {
    result.classification = FloatClass::infinity;
    result.bits           = positive_infinity | (result.sign ? sign_mask : 0);
  } else {
    result.significand    = left.significand * right.significand;
    result.exponent       = left.exponent + right.exponent;
    result.classification = result.significand != 0 ? FloatClass::normal : FloatClass::zero;
    result.bits           = encode_finite(result.significand, result.exponent, result.sign);
  }
  return result;
}

Fp32Bits add_fp32(Fp32Bits a, Fp32Bits b) {
  const auto left  = decode_fp32(a);
  const auto right = decode_fp32(b);
  if (left.classification == FloatClass::nan || right.classification == FloatClass::nan)
    return canonical_nan;
  if (left.classification == FloatClass::infinity || right.classification == FloatClass::infinity) {
    if (left.classification == FloatClass::infinity &&
        right.classification == FloatClass::infinity && left.sign != right.sign)
      return canonical_nan;
    return left.classification == FloatClass::infinity ? a : b;
  }
  SignedMagnitude value;
  value.add(Magnitude::term(left.significand, left.exponent), left.sign);
  value.add(Magnitude::term(right.significand, right.exponent), right.sign);
  return round_fp32(value, left.classification == FloatClass::zero && left.sign &&
                               right.classification == FloatClass::zero && right.sign);
}

bool valid_fp16_operands(Shape shape, std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                         std::span<const Fp32Bits> c, AccumulatorMode mode) noexcept {
  const auto [m, n, k] = shape;
  // 先验证维度再求下标或字节数，避免 size_t 回绕。
  if (!m || !n || m > 32 || n > 32 || m % 8 || n % 8 || !k || k % 16 ||
      k > fp16_smem_bytes / 2 / (m + n))
    return false;
  return a.size() == m * k && b.size() == k * n &&
         (mode == AccumulatorMode::overwrite
              ? c.empty()
              : mode == AccumulatorMode::accumulate && c.size() == m * n);
}

bool valid_fp16_sm_operands(Shape shape, std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                            std::span<const Fp32Bits> c, AccumulatorMode mode,
                            OperandSource source) noexcept {
  const auto [m, n, k] = shape;
  if ((m != 64 && m != 128) || !n || n > 256 || n % 8 || !k || k % 16 ||
      (source != OperandSource::smem && source != OperandSource::tmem) ||
      k > fp16_smem_bytes / 2 / (source == OperandSource::tmem ? n : m + n))
    return false;
  // TS 的 A 和 C/D 分开按整列分配。每行每个 K16 使用 8 个打包字。
  if (source == OperandSource::tmem &&
      std::max(TmemGeometry::granule, std::bit_ceil(n)) +
              std::max(TmemGeometry::granule, std::bit_ceil(k / 2)) >
          TmemGeometry::columns)
    return false;
  return a.size() == m * k && b.size() == n * k &&
         (mode == AccumulatorMode::overwrite
              ? c.empty()
              : mode == AccumulatorMode::accumulate && c.size() == m * n);
}
static std::vector<Fp32Bits> evaluate_dense(Shape shape, std::span<const Fp16Bits> a,
                                            std::span<const Fp16Bits> b,
                                            std::span<const Fp32Bits> c, AccumulatorMode mode) {
  const auto [m, n, k] = shape;
  std::vector<Fp32Bits> d(m * n);
  // 直接遍历输出坐标，不共享周期模型的分块、地址生成或锁步控制。
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      std::optional<Fp32Bits> acc;
      if (mode == AccumulatorMode::accumulate)
        acc = c[i * n + j];
      for (std::size_t base = 0; base < k; base += 16) {
        std::array<Product, 16> products;
        for (std::size_t t = 0; t < 16; ++t)
          products[t] = multiply_fp16(a[i * k + base + t], b[(base + t) * n + j]);
        acc = finish_partial(rounded_sum(products), acc);
      }
      d[i * n + j] = *acc;
    }
  return d;
}
std::vector<Fp32Bits> evaluate_fp16(Shape shape, std::span<const Fp16Bits> a,
                                    std::span<const Fp16Bits> b, std::span<const Fp32Bits> c,
                                    AccumulatorMode mode) {
  if (!valid_fp16_operands(shape, a, b, c, mode))
    throw std::invalid_argument("非法 FP16 作业尺寸、输入长度或累加方式");
  return evaluate_dense(shape, a, b, c, mode);
}
std::vector<Fp32Bits> evaluate_fp16_sm(Shape shape, std::span<const Fp16Bits> a,
                                       std::span<const Fp16Bits> b, std::span<const Fp32Bits> c,
                                       AccumulatorMode mode, OperandSource source) {
  if (!valid_fp16_sm_operands(shape, a, b, c, mode, source))
    throw std::invalid_argument("非法 FP16 作业尺寸、输入长度或累加方式");
  return evaluate_dense(shape, a, b, c, mode);
}
}
