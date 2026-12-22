#pragma once
#include "mx4_rank.hpp"

// D.2 数学候选：把四块看成共用 52 列预算的虚拟大项，物理上仍为四个独立加数。
// 这里没有周期、乘法器映射或吞吐假设。
namespace tcmodel::dp_detail::mx4 {
struct SmallBlock {
  int      sum;
  bool     negative_zero, all_negative;
  unsigned a, b;
};
struct SmallScale {
  int      magnitude;
  unsigned shift;
};
inline SmallScale decode_ue4(unsigned value) {
  if (value >= 128)
    throw std::invalid_argument("UE4M3 填充位非法");
  const auto e = value >> 3;
  return {int((e ? 8u : 0u) + (value & 7)), std::max(1u, e) - 1};
}

inline Result ue4_grid(const std::array<SmallBlock, 4>& input,
                       std::optional<std::uint32_t>     initial) {
  const auto c       = initial.value_or(0x80000000u);
  const int  field   = int((c >> 23) & 255);
  const int  ec      = std::max(field, 1) - 150;
  const int  sig     = int(c & 0x7fffff) + (field ? (1 << 23) : 0);
  const bool c_first = ec < -20;
  const int  ac      = c_first ? ec : std::max(-20, ec - 52);
  const int  ab      = c_first ? std::max(ec, -46) : -20;
  Packet     packet;
  for (int j = 0; j < 6; ++j)
    packet.base[j] = (c_first ? j < 2 : j >= 4) ? ac : ab;
  packet.sum         = I{c >> 31 ? -sig : sig} * (I{1} << (ec - ac));
  bool nan           = (c & 0x7fffffff) > 0x7f800000;
  bool negative_zero = c == 0x80000000u;
  for (const auto& block : input) {
    if (block.sum < -2304 || block.sum > 2304)
      throw std::invalid_argument("UE4M3 块和越界");
    const auto a = decode_ue4(block.a), b = decode_ue4(block.b);
    if (block.a == 127 || block.b == 127) {
      nan = true;
      continue;
    }
    const int scale = a.magnitude * b.magnitude;
    negative_zero &= scale ? block.negative_zero : block.all_negative;
    const int      product = block.sum * scale;
    const unsigned shift   = unsigned(-20 - ab) + a.shift + b.shift;
    if (shift > 54 || product < -518400 || product > 518400)
      throw std::logic_error("UE4M3 宽度错误");
    packet.sum += I{product} * (I{1} << shift);
  }
  if (nan)
    return {{}, 0x7fc00000u};
  if (field == 255)
    return {{}, c};
  if (packet.sum <= -(I{1} << 77) || packet.sum >= (I{1} << 77))
    throw std::logic_error("UE4M3 压缩和越界");
  return {packet, finish(packet, negative_zero)};
}
}
