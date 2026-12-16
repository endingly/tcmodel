#pragma once

#include <bit>
#include <cstdint>
#include "deferred_cpa.hpp"
#include "dp_stage.hpp"

namespace tcmodel::resident {

// 方案 C 的第一个寄存边界。与 rtl/experiment/lza/tail.sv 的 KIND=2 一致。
// 85 位模和、4 个分类位和 7 位预测位置，末级 CSA 的两行不跨拍。
struct PredictedSum {
  WideWord                 sum;
  detail::Finalizer::Flags flags;
  unsigned                 position;
};

constexpr std::uint32_t mask_hi85 = (1u << 21) - 1;

// E+ = P xor ((~K)<<1), E- = (~P) xor (G<<1)。仅编码预测标记，不在 CPA 和上做 LZD。
inline unsigned marker_position(WideWord bits) {
  const auto hi = bits.high & mask_hi85;
  if (hi)
    return 63u + std::bit_width(hi);
  return bits.low ? static_cast<unsigned>(std::bit_width(bits.low) - 1) : 0u;
}

inline PredictedSum anticipate(const CarrySavePair& pair) {
  const auto&    x = pair.sum;
  const auto&    y = pair.carry;
  const WideWord p{x.low ^ y.low, x.high ^ y.high};
  const auto     either = x.low | y.low, both = x.low & y.low;
  const auto     pos =
      marker_position({p.low ^ (either << 1),
                       p.high ^ (((x.high | y.high) << 1) | static_cast<unsigned>(either >> 63))});
  const auto neg =
      marker_position({~p.low ^ (both << 1),
                       ~p.high ^ (((x.high & y.high) << 1) | static_cast<unsigned>(both >> 63))});
  // Carry 已带列权。低 85 位与 85 位前缀 CPA 等价。
  auto sum = cpa87(pair);
  sum.high &= mask_hi85;
  return {sum,
          {pair.nan, pair.pos_inf, pair.neg_inf, pair.all_neg_zero},
          (sum.high & (1u << 20)) ? neg : pos};
}

inline PredictedSum compress_and_predict(dp_detail::Register six) {
  dp_detail::execute_dp16(six, {dp_detail::Unit::reduce, 1});
  return anticipate(six.pair);
}

// 第二个寄存边界。把预测位移至 bit84，实际最高位只可能落在 83、84、85。
inline PartialBits correct_and_round(const PredictedSum& v) {
  const auto& f = v.flags;
  if (f.nan || (f.pos && f.neg))
    return PartialBits{canonical_nan} << 4;
  if (f.pos || f.neg)
    return PartialBits{f.neg ? 0xff800000u : 0x7f800000u} << 4;
  if (f.neg_zero)
    return PartialBits{1} << 35;
  if (!v.sum.low && !v.sum.high)
    return 0;
  const bool negative = (v.sum.high & (1u << 20)) != 0;
  auto       mag      = v.sum;
  if (negative) {
    mag.low  = 0 - mag.low;
    mag.high = (~mag.high + unsigned(mag.low == 0)) & mask_hi85;
  }
  const unsigned shift = 84 - v.position;
  // 对齐后保留 86 位。按预测误差从 55～57 中选 guard，更低位归入 sticky。
  const std::uint64_t lo = shift >= 64 ? 0 : mag.low << shift;
  const std::uint64_t hi =
      shift >= 64 ? mag.low << (shift - 64)
                  : (std::uint64_t{mag.high} << shift) | (shift ? mag.low >> (64 - shift) : 0);
  const unsigned high = (hi >> 21) & 1u;
  const unsigned low  = !(hi >> 20);
  const unsigned top  = v.position + high - low;
  // 实际隐藏位在 83..85，guard 在 55..57，其余低位取或。
  const unsigned guard       = 56 + high - low;
  const auto     significand = (hi << (63 - guard)) | (lo >> (guard + 1));
  const auto     unrounded   = (PartialBits{negative} << 35) | (PartialBits{top + 79} << 27) |
                         (significand & ((1u << 27) - 1));
  return pack_csa87(
      {unrounded, bool((lo >> guard) & 1), bool(lo & ((std::uint64_t{1} << guard) - 1))});
}

}  // namespace tcmodel::resident
