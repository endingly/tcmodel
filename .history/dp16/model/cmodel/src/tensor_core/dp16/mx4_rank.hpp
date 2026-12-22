#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

// D.1 的数学候选；没有寄存器切分、吞吐或时序假设。
namespace tcmodel::dp_detail::mx4 {
using U                    = __uint128_t;
using I                    = __int128_t;
constexpr unsigned segment = 13;
struct Block {
  int value, exponent;
};
struct Prepared {
  std::array<Block, 4> blocks;
  std::array<int, 4>   prefix;
  bool                 nan{}, negative_zero{true};
};
struct Packet {
  I                  sum{};
  std::array<int, 6> base{};
};

// S5 原图的四个 16 位偏置槽。每对尺度按 A 低字节、B 高字节排列。
inline Prepared prepare(std::uint64_t slots, std::uint64_t scales, unsigned negative_zero) {
  Prepared p;
  for (unsigned i = 0; i < 4; ++i) {
    const int x = int((slots >> (16 * i)) & 65535) - 8192;
    const int a = (scales >> (16 * i)) & 255, b = (scales >> (16 * i + 8)) & 255;
    if (x < -2304 || x > 2304 || (x && ((negative_zero >> i) & 1)))
      throw std::invalid_argument("非法单块或负零标志");
    p.nan |= a == 255 || b == 255;
    p.negative_zero &= ((negative_zero >> i) & 1) != 0;
    p.blocks[i] = {x, a + b - 256};
  }
  // 4 输入排序网络：相同尺度不依赖原相对次序。
  auto order = [&](unsigned a, unsigned b) {
    if (p.blocks[a].exponent > p.blocks[b].exponent)
      std::swap(p.blocks[a], p.blocks[b]);
  };
  order(0, 1);
  order(2, 3);
  order(0, 2);
  order(1, 3);
  order(1, 2);
  for (int j = 0; j < 4; ++j) {
    const int candidate = p.blocks[j].exponent - 13 * j;
    p.prefix[j]         = j ? std::max(p.prefix[j - 1], candidate) : candidate;
  }
  return p;
}

// C 仅插入一次，占两个相邻区段。前缀最大值在 C 之前已独立求出。
inline Packet insert(const Prepared& p, std::uint32_t c) {
  const int field = (c >> 23) & 255;
  const int ec    = std::max(1, field) - 150;
  const int mag   = int(c & 0x7fffff) | (field ? (1 << 23) : 0);
  const int z     = c >> 31 ? -mag : mag;
  int       m     = 0;
  for (const auto& v : p.blocks)
    m += v.exponent <= ec;
  int ac = ec - 13 * m;
  if (m)
    ac = std::max(ac, p.prefix[m - 1]);
  Packet result;
  auto   add = [&](int v, int shift, int bound) {
    if (shift < 0 || shift > bound)
      throw std::logic_error("R78 移位越界");
    result.sum += static_cast<I>(v) * (I{1} << shift);
  };
  result.base[m] = result.base[m + 1] = ac;
  add(z, ec - ac, 13 * m);
  for (int j = 0; j < 4; ++j) {
    const int slot    = j < m ? j : j + 2;
    const int base    = j < m ? p.prefix[j] : std::max(ac, p.prefix[j] - 26);
    result.base[slot] = base;
    add(p.blocks[j].value, p.blocks[j].exponent - base, slot * 13);
  }
  if (result.sum <= -(I{1} << 77) || result.sum >= (I{1} << 77) ||
      !std::is_sorted(result.base.begin(), result.base.end()))
    throw std::logic_error("R78 前缀或范围错误");
  return result;
}

// 只读前 25 位及余下非零信息。空档重复不构造宽于 78 位的中间尾数。
inline std::uint32_t finish(const Packet& p, bool negative_zero) {
  if (!p.sum)
    return negative_zero ? 0x80000000u : 0;
  const auto sign = p.sum < 0 ? 0x80000000u : 0u;
  const U    x    = p.sum < 0 ? U(-p.sum) : U(p.sum);
  const auto high = static_cast<std::uint64_t>(x >> 64);
  int        i =
      high ? 127 - std::countl_zero(high) : 63 - std::countl_zero(static_cast<std::uint64_t>(x));
  // 首个 1 在分界前一位时，上方的复制位同样是 1。
  const int e = i + p.base[(i + 1) / segment];
  if (e > 127)
    return sign | 0x7f800000u;
  if (e < -150)
    return sign;
  unsigned top = 0, used = 0;
  bool     sticky = false;
  for (; i >= 0 && used < 25; --i) {
    const unsigned j   = (i + 1) / segment;
    unsigned       run = 1;
    if ((i + 1) % segment == 0)
      run += p.base[j] - p.base[j - 1];
    const unsigned take = std::min(25 - used, run);
    top <<= take;
    if ((x >> i) & 1) {
      top |= (1u << take) - 1;
      sticky |= run > take;
    }
    used += take;
  }
  if (i >= 0)
    sticky |= (x & ((U{1} << (i + 1)) - 1)) != 0;
  top <<= 25 - used;
  const int      shift = std::max(1, -125 - e);
  unsigned       mant  = top >> shift;
  const unsigned half  = 1u << (shift - 1);
  sticky |= (top & (half - 1)) != 0;
  if ((top & half) && (sticky || (mant & 1)))
    ++mant;
  const unsigned code = (static_cast<unsigned>(std::max(-126, e) + 126) << 23) + mant;
  return sign | code;
}

struct Result {
  Packet        packet{};
  std::uint32_t d{};
};
inline Result evaluate(const Prepared& p, std::optional<std::uint32_t> input) {
  const auto c = input.value_or(0x80000000u);
  if (p.nan || (c & 0x7fffffffu) > 0x7f800000u)
    return {{}, 0x7fc00000u};
  if ((c & 0x7fffffffu) == 0x7f800000u)
    return {{}, c};
  const auto packet = insert(p, c);
  return {packet, finish(packet, p.negative_zero && c == 0x80000000u)};
}
}
