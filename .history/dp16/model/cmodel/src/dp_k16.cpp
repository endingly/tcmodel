#include "dp_stage.hpp"

#include <algorithm>
#include <bit>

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
void native_tree(Register& v, std::size_t level, unsigned mask, bool carry_first) {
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
    // 对应 rtl/experiment/dp16.py。第二层把 Sum 与 Carry 分开，
    // 最晚到达的两行 Sum 直接寄存，避免贯穿 S3 的三层求和。
    if (carry_first && !level && depth) {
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

void three_rows(Register& v, unsigned half, unsigned mask) {
  std::array<Row, 9> rows{};
  constexpr unsigned order[]{1, 3, 0, 5, 6, 2, 7, 4};
  for (unsigned i = 0; i < 8; ++i) {
    const auto word = v.values[8 * half + order[i]];
    rows[i]         = aligned(word, mask, rows[8]);
  }
  // 与实验网表 reduce_tail 的 9→6→4→3 行序一致。
  auto csa = [&](Row x, Row y, Row z) {
    return compress(x, y, z, mask);
  };
  const auto x = csa(rows[0], rows[1], rows[2]), y = csa(rows[3], rows[4], rows[5]),
             z = csa(rows[6], rows[7], rows[8]);
  const auto a = csa(x.s, y.s, z.s), b = csa(x.c, y.c, z.c);
  const auto last = csa(b.s, b.c, a.c);
  unsigned   j    = 3 * half;
  for (auto r : {last.c, a.s, last.s}) {
    v.values[j]  = r.low;
    v.upper[j++] = r.high;
  }
}
}

void execute_k16(Register& v, const Step& step, unsigned bits, bool native16, bool carry_first) {
  const auto mask = (1U << (bits - 64)) - 1;
  auto       row  = [&](unsigned i) {
    return Row{v.values[i], v.upper[i]};
  };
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
  } else if (native16) {
    native_tree(v, step.level, mask, carry_first);
  } else if (step.level == 0) {
    three_rows(v, 0, mask);
    three_rows(v, 1, mask);
    v.mask = 0x3f;
  } else if (step.level == 1) {
    for (unsigned i = 0; i < 2; ++i) {
      const auto pair     = compress(row(3 * i), row(3 * i + 1), row(3 * i + 2), mask);
      v.values[2 * i]     = pair.s.low;
      v.upper[2 * i]      = pair.s.high;
      v.values[2 * i + 1] = pair.c.low;
      v.upper[2 * i + 1]  = pair.c.high;
    }
    v.mask = 15;
  } else {
    const auto a      = compress(row(0), row(1), row(2), mask);
    const auto result = compress(a.s, a.c, row(3), mask);
    v.pair.sum        = result.s;
    v.pair.carry      = result.c;
    v.values.fill(0);
    v.upper.fill(0);
    v.mask = 3;
  }
  // S3 起用 mask 表示有效行，余下位置不再保留已消费的乘积。
  if (step.unit == Unit::reduce) {
    const auto count = std::popcount(v.mask);
    std::fill(v.values.begin() + count, v.values.end(), 0);
    std::fill(v.upper.begin() + count, v.upper.end(), 0);
  }
}

std::vector<unsigned> historical_stage_bits(const DpPipelineConfig& c) {
  // S1 为双行乘积和移位、符号编码，未引入 P 的输入寄存副本。
  const unsigned row = 2 * c.k16_bits + 4;
  // 按实际跨级数据域保守计满行宽，分类在 S2 合并。
  std::vector<unsigned> stages{16 * 51, 16 * 40 + 4, 6 * c.k16_bits + 4};
  if (!c.native16)
    stages.push_back(4 * c.k16_bits + 4);
  stages.push_back(row);
  return stages;
}
}
