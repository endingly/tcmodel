#include <tcmodel/fmodel/tensor_core/dp16/tc_dot.hpp>

#include "exact_sum.hpp"

#include <limits>
#include <stdexcept>

namespace tcmodel {
namespace {

enum class Specials { ieee, last_nan, finite };

DecodedFloat unpack(std::uint32_t bits, unsigned width, unsigned fraction, int bias,
                    Specials special) {
  if (bits >> width)
    throw std::invalid_argument("nonzero padding in TC element");
  const unsigned sign     = 1U << (width - 1);
  const unsigned field    = (bits & (sign - 1)) >> fraction;
  const unsigned mantissa = bits & ((1U << fraction) - 1);
  DecodedFloat   x{bits, width, (bits & sign) != 0};
  if (special == Specials::ieee && field == (sign >> fraction) - 1) {
    x.classification = mantissa ? FloatClass::nan : FloatClass::infinity;
  } else if (special == Specials::last_nan && (bits & (sign - 1)) == sign - 1) {
    x.classification = FloatClass::nan;
  } else {
    x.significand = field ? (1U << fraction) | mantissa : mantissa;
    x.exponent    = static_cast<int>(std::max(1U, field)) - bias - static_cast<int>(fraction);
    x.classification =
        field ? FloatClass::normal : (mantissa ? FloatClass::subnormal : FloatClass::zero);
  }
  return x;
}

void validate(const TcInstructionDescriptor& d, const TcDotOperands& op) {
  (void)d.encode();
  if (d.sparse || op.a.size() != d.k() || op.b.size() != d.k())
    throw std::invalid_argument("expected one dense instruction K");
  if (op.scale_input_d &&
      (*op.scale_input_d > 15 || (d.kind != TcKind::f16 && d.kind != TcKind::tf32)))
    throw std::invalid_argument("invalid scale-input-d");
  const auto count = op.scale_a.size();
  if (count != op.scale_b.size())
    throw std::invalid_argument("scale vector lengths differ");
  if (d.kind == TcKind::mxf4nvf4 && count == 4 && !d.scale_a_id && !d.scale_b_id)
    return;
  if (count != (d.kind == TcKind::mxf8f6f4 ? 1U
                : d.block_scaled()         ? 2U
                                           : 0U) ||
      d.scale_type == TcScaleType::ue4m3)
    throw std::invalid_argument("invalid sm_100a scale vector");
}

std::int64_t byte(TcType type, std::uint32_t bits) {
  if (bits > 255)
    throw std::invalid_argument("nonzero padding in integer element");
  return static_cast<std::int64_t>(bits) - (type == TcType::s8 && bits >= 128 ? 256 : 0);
}

std::uint32_t integer_dot(const TcInstructionDescriptor& d, const TcDotOperands& op) {
  std::int64_t sum = std::bit_cast<std::int32_t>(op.c.value_or(0));
  for (std::size_t i = 0; i < d.k(); ++i)
    sum += byte(d.a_type, op.a[i]) * byte(d.b_type, op.b[i]);
  if (d.saturate)
    sum = std::clamp<std::int64_t>(sum, std::numeric_limits<std::int32_t>::min(),
                                   std::numeric_limits<std::int32_t>::max());
  return static_cast<std::uint32_t>(sum);
}

// 最小非零项 (2^-16 × 2^-127)^2。最大项 < (2^16 × 2^127)^2，K ≤ 64。
// 参考计算保留 [−288,351] 的二进制位。这里的字数不计入硬件预算。
constexpr int base = -288;
using Wide         = detail::Magnitude<10, base>;

struct DotSum {
  detail::SignedMagnitude<Wide> sum;
  bool                          nan{}, pos_inf{}, neg_inf{}, all_negative_zero{true};

  void add(const DecodedFloat& x) {
    all_negative_zero &= x.classification == FloatClass::zero && x.sign;
    if (x.classification == FloatClass::nan)
      nan = true;
    else if (x.classification == FloatClass::infinity)
      (x.sign ? neg_inf : pos_inf) = true;
    else if (x.significand)
      sum.add(Wide::term(x.significand, x.exponent), x.sign);
  }

  // FP16、FP32 与 FP16 主线的 1/8/27 根。非规格化先固定最低指数，直接对目标精度舍入。
  std::uint64_t round(unsigned fraction, int bias) const {
    const auto sign_bit = std::uint64_t{2 * (bias + 1U)} << fraction;
    const auto inf      = std::uint64_t{2 * bias + 1U} << fraction;
    if (nan || (pos_inf && neg_inf))
      return inf | (std::uint64_t{1} << (fraction - 1));
    if (pos_inf || neg_inf)
      return neg_inf ? sign_bit | inf : inf;
    const auto& mag = sum.magnitude;
    if (mag.zero())
      return all_negative_zero ? sign_bit : 0;
    const auto sign     = sum.sign ? sign_bit : 0;
    const int  exponent = std::max(1 - bias, mag.highest_bit() + base);
    if (exponent > bias)
      return sign | inf;
    const auto shift = static_cast<unsigned>(exponent - base) - fraction;
    auto       sig   = mag.shifted(shift);
    if (mag.bit(shift - 1) && (mag.any_below(shift - 1) || (sig & 1)))
      ++sig;
    // 隐含位与舍入进位一起加到指数域，覆盖最小规格化与溢出边界。
    return sign | ((static_cast<std::uint64_t>(exponent + bias - 1) << fraction) + sig);
  }
};

// 完整乘积的尾数最多 22 位。只有低位格式使用块缩放。
DecodedFloat multiply(DecodedFloat a, const DecodedFloat& b) {
  a.sign ^= b.sign;
  const bool inf =
      a.classification == FloatClass::infinity || b.classification == FloatClass::infinity;
  const bool zero = a.classification == FloatClass::zero || b.classification == FloatClass::zero;
  if (a.classification == FloatClass::nan || b.classification == FloatClass::nan || (inf && zero))
    a.classification = FloatClass::nan;
  else if (inf)
    a.classification = FloatClass::infinity;
  else {
    a.classification = zero ? FloatClass::zero : FloatClass::normal;
    a.significand *= b.significand;
    a.exponent += b.exponent;
  }
  return a;
}

}  // namespace

DecodedFloat decode_tc_float(TcType type, std::uint32_t bits) {
  switch (type) {
    case TcType::f32:
      return decode_fp32(bits);
    case TcType::f16:
      if (bits > 0xffff)
        throw std::invalid_argument("nonzero padding in FP16");
      return decode_fp16(static_cast<Fp16Bits>(bits));
    case TcType::tf32: {
      if (bits & 0x1fff)
        throw std::invalid_argument("TF32 requires a prequantized FP32 image");
      auto x = decode_fp32(bits);
      if (x.significand) {
        x.significand >>= 13;
        x.exponent += 13;
      }
      return x;
    }
    case TcType::bf16:
      return unpack(bits, 16, 7, 127, Specials::ieee);
    case TcType::e4m3:
      return unpack(bits, 8, 3, 7, Specials::last_nan);
    case TcType::e5m2:
      return unpack(bits, 8, 2, 15, Specials::ieee);
    case TcType::e2m3:
      return unpack(bits, 6, 3, 1, Specials::finite);
    case TcType::e3m2:
      return unpack(bits, 6, 2, 3, Specials::finite);
    case TcType::e2m1:
      return unpack(bits, 4, 1, 1, Specials::finite);
    default:
      throw std::invalid_argument("expected floating-point type");
  }
}

DecodedFloat decode_tc_scale(TcScaleType type, std::uint8_t bits) {
  if (type == TcScaleType::ue4m3 && bits < 128) {
    auto x      = decode_tc_float(TcType::e4m3, bits);
    x.bit_width = 7;
    return x;
  }
  if (type == TcScaleType::ue8m0) {
    if (bits == 255)
      return {bits, 8, false, FloatClass::nan};
    return {bits, 8, false, FloatClass::normal, 1, static_cast<int>(bits) - 127};
  }
  throw std::invalid_argument("invalid TC scale");
}

TcDotResult evaluate_tc_dot(const TcInstructionDescriptor& d, const TcDotOperands& op) {
  validate(d, op);
  if (d.kind == TcKind::i8)
    return {integer_dot(d, op)};

  DotSum sum;
  for (std::size_t i = 0; i < d.k(); ++i) {
    auto term = multiply(decode_tc_float(d.a_type, op.a[i]), decode_tc_float(d.b_type, op.b[i]));
    term.sign ^= d.negate_a != d.negate_b;
    if (d.block_scaled()) {
      const auto group = i / (d.k() / op.scale_a.size());
      term             = multiply(term, decode_tc_scale(d.scale_type, op.scale_a[group]));
      term             = multiply(term, decode_tc_scale(d.scale_type, op.scale_b[group]));
    }
    sum.add(term);
  }
  TcDotResult result;
  const auto  shift = op.scale_input_d.value_or(0);
  if (d.a_type == TcType::f16 && d.b_type == TcType::f16 && d.d_type == TcType::f32 && !shift)
    result.fp16_baseline = finish_partial(sum.round(27, 127), op.c);
  if (op.c) {
    auto c = decode_tc_float(d.d_type, *op.c);
    c.exponent -= static_cast<int>(shift);
    sum.add(c);
  }
  result.reference =
      static_cast<std::uint32_t>(d.d_type == TcType::f16 ? sum.round(10, 15) : sum.round(23, 127));
  return result;
}
}  // namespace tcmodel
