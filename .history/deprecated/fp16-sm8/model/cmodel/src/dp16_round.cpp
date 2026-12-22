#include <bit>
#include "dp_stage.hpp"
namespace tcmodel {
namespace {
constexpr WideWord mask87{~std::uint64_t{}, (1U << 23) - 1};
WideWord complement(WideWord value, WideWord mask) {
  return {~value.low & mask.low, ~value.high & mask.high};
}

WideWord propagate(WideWord a, WideWord b, WideWord mask) {
  const auto low = a.low + b.low;
  return {low & mask.low, (a.high + b.high + (low < a.low)) & mask.high};
}

Fp32Bits special_value(const CarrySavePair& flags) {
  if (flags.nan || (flags.pos_inf && flags.neg_inf))
    return canonical_nan;
  if (flags.pos_inf || flags.neg_inf)
    return flags.neg_inf ? 0xff800000U : 0x7f800000U;
  return flags.all_neg_zero ? 0x80000000U : 0;
}

}

WideWord cpa87(const CarrySavePair& pair) {
  return propagate(pair.sum, pair.carry, mask87);
}

PartialBits round_csa87(WideWord value, const CarrySavePair& flags) {
  if (const auto special = special_value(flags))
    return PartialBits(special) << 4;
  return normalize_dp16(value.low, value.high);
}

namespace {
WideNormalized normalize_csa(WideWord x, WideWord mask, const CarrySavePair& flags, int scale,
                             unsigned guard_bits) {
  if (const auto special = special_value(flags))
    return {PartialBits(special) << guard_bits};
  if (!x.low && !x.high)
    return {};
  const bool sign = mask.high ? (x.high & std::bit_floor(mask.high)) != 0
                              : (x.low & std::bit_floor(mask.low)) != 0;
  if (sign)
    x = propagate(complement(x, mask), {1, 0}, mask);
  const int      top   = x.high ? 63 + static_cast<int>(std::bit_width(x.high))
                                : static_cast<int>(std::bit_width(x.low)) - 1;
  const int      frac  = 23 + static_cast<int>(guard_bits);
  const int      shift = top - frac;  // 84 位→24 位和 87 位→28 位最多右移 60 位。
  WideNormalized out;
  auto           significand = x.low;
  if (shift > 0) {
    const auto half = std::uint64_t{1} << (shift - 1);
    out.guard       = (x.low & half) != 0;
    out.sticky      = (x.low & (half - 1)) != 0;
    significand     = (x.low >> shift) | (PartialBits(x.high) << (64 - shift));
  } else
    significand <<= -shift;
  const auto exponent = static_cast<PartialBits>(top + scale + 127);
  out.unrounded       = (PartialBits(sign) << (31 + guard_bits)) | (exponent << frac) |
                  (significand & ((PartialBits{1} << frac) - 1));
  return out;
}

}

WideNormalized normalize_csa87(WideWord value, const CarrySavePair& flags) {
  return normalize_csa(value, mask87, flags, -48, 4);
}

PartialBits pack_csa87(WideNormalized value) {
  return value.unrounded + (value.guard && (value.sticky || (value.unrounded & 1)));
}
}
