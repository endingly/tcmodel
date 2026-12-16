#include "dp_stage.hpp"

#include <algorithm>
#include <bit>

namespace tcmodel {
DpPipelineConfig DpPipelineConfig::fp16_dp16() {
  DpPipelineConfig c;
  c.dp_width    = 16;
  c.k16_bits    = 85;
  c.carry_first = c.native16 = true;
  c.topology                 = DpTopology::fixed_csa;
  c.reduction                = {DpReduction::deferred, 4};
  return c;
}
}

namespace tcmodel::dp_detail {
namespace {
using Row = WideWord;
struct Two {
  Row s, c;
};

// Carry 已含列权。所有压缩在同一模环内进行，不对单行做符号扩展。
Two compress(Row a, Row b, Row c, unsigned mask) {
  auto majority = [](auto x, auto y, auto z) {
    return (x & y) | ((x ^ y) & z);
  };
  const auto lo = majority(a.low, b.low, c.low);
  const auto hi = majority(a.high, b.high, c.high);
  return {{a.low ^ b.low ^ c.low, (a.high ^ b.high ^ c.high) & mask},
          {lo << 1, ((hi << 1) | static_cast<unsigned>(lo >> 63)) & mask}};
}

void fine(Register& v) {
  v.pair.all_neg_zero = true;
  for (auto& word : v.values) {
    const auto     u = word & 0x1fffffU, w = (word >> 21) & 0x1fffffU;
    const unsigned shift = static_cast<unsigned>((word >> 46) & 15) * 4 +
                           static_cast<unsigned>(std::countr_zero((word >> 42) & 15));
    const bool neg = (word >> 50) != 0;
    v.pair.nan |= shift == 63;
    v.pair.pos_inf |= shift == 62 && !neg;
    v.pair.neg_inf |= shift == 62 && neg;
    v.pair.all_neg_zero &= shift <= 58 && !u && !w && neg;
    // 局部 CPA 后 22 位乘积最多细移 15 位，保留粗移位和符号。
    word = shift > 58 ? 0
                      : ((u + w) << (shift & 15)) | (std::uint64_t{shift >> 4} << 37) |
                            (std::uint64_t{neg} << 39);
  }
}

Row aligned(std::uint64_t word, unsigned mask, Row& correction) {
  const auto x = word & ((std::uint64_t{1} << 37) - 1);
  const auto d = ((word >> 37) & 3) * 16;
  Row        r{x << d, d ? static_cast<unsigned>(x >> (64 - d)) : 0U};
  if (word >> 39) {
    r.low = ~r.low;
    r.high ^= mask;
    ++correction.low;
  }
  return r;
}

// 一行集中补偿。17→12→8→6 与 6→4→3→2 各占一级，层内不传播进位。
void native_tree(Register& v, std::size_t level, unsigned mask) {
  std::array<Row, 17> rows{};
  unsigned            count = level ? 6 : 17;
  if (!level) {
    for (unsigned i = 0; i < 16; ++i)
      rows[i] = aligned(v.values[i], mask, rows[16]);
  } else {
    for (unsigned i = 0; i < 6; ++i)
      rows[i] = {v.values[i], v.upper[i]};
  }
  for (unsigned depth = 0; depth < 3; ++depth) {
    // x2_r13 行序。第二层把 Sum 与 Carry 分开，
    // 最晚到达的两行 Sum 直接寄存，避免贯穿 S3 的三层求和。
    if (!level && depth) {
      constexpr unsigned second[]{0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11};
      constexpr unsigned third[]{1, 3, 4, 5, 7, 6, 0, 2};
      const auto         previous = rows;
      for (unsigned i = 0; i < count; ++i)
        rows[i] = previous[depth == 1 ? second[i] : third[i]];
    }
    unsigned src = 0, dst = 0;
    for (; src + 2 < count; src += 3) {
      const auto two = compress(rows[src], rows[src + 1], rows[src + 2], mask);
      rows[dst++]    = two.s;
      rows[dst++]    = two.c;
    }
    while (src < count)
      rows[dst++] = rows[src++];
    count = dst;
  }
  if (level) {
    v.pair.sum   = rows[0];
    v.pair.carry = rows[1];
    v.values.fill(0);
    v.upper.fill(0);
  } else {
    for (unsigned i = 0; i < count; ++i) {
      v.values[i] = rows[i].low;
      v.upper[i]  = rows[i].high;
    }
  }
  v.mask = level ? 3 : 63;
}

}

void execute_dp16(Register& v, const Step& step) {
  constexpr unsigned mask = (1U << 21) - 1;
  if (step.unit == Unit::multiply) {
    // multiply_dual 用一个字节并行仿真八个独立乘法器，分两次调用不引入归约边界。
    for (unsigned h = 0; h < 2; ++h) {
      Register half;
      half.request.active_lanes = 8;
      std::copy_n(v.request.a.begin() + 8 * h, 8, half.request.a.begin());
      std::copy_n(v.request.b.begin() + 8 * h, 8, half.request.b.begin());
      multiply_dual(half);
      std::copy_n(half.values.begin(), 8, v.values.begin() + 8 * h);
    }
    // 乘法完成后只有标记和乘积编码继续前进。
    const auto tag         = v.request.tag;
    v.request              = {};
    v.request.active_lanes = 0;
    v.request.tag          = tag;
  } else if (step.unit == Unit::align) {
    fine(v);
  } else {
    native_tree(v, step.level, mask);
    // S3 只保留六行。S4 直接使用 pair，所有中间行清零。
    if (!step.level) {
      std::fill(v.values.begin() + 6, v.values.end(), 0);
      std::fill(v.upper.begin() + 6, v.upper.end(), 0);
    }
  }
}
}
