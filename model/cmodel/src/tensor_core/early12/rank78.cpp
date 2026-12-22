#include <bit>
#include "array.hpp"

namespace tcmodel::resident {
namespace {
using U            = __uint128_t;
constexpr U mask78 = (U{1} << 78) - 1;
constexpr U mask87 = (U{1} << 87) - 1;

// 每行已带列权，输出的进位行最低位为零。
std::pair<U, U> compress78(U a, U b, U c) {
  return {a ^ b ^ c, (((a & b) | ((a ^ b) & c)) << 1) & mask78};
}

unsigned low_bits(unsigned width) {
  return (1u << width) - 1;
}

unsigned fill_right(unsigned word, unsigned bit, unsigned count, unsigned width) {
  const unsigned shift = std::min(count, width);
  return (word >> shift) | (bit ? low_bits(shift) << (width - shift) : 0);
}
}

// S3：四个指数两两比较，同指数按原顺序破平局，不能以块值排序。
void Early12Array::Rank78::order(const Fine& f) {
  for (unsigned i = 0; i < 4; ++i) {
    unsigned rank = 0;
    for (unsigned j = 0; j < 4; ++j)
      rank += f.block_sums[j] < f.block_sums[i] || (f.block_sums[j] == f.block_sums[i] && j < i);
    s3.index[rank]    = i;
    s3.exponent[rank] = static_cast<int>(f.block_sums[i]) - 256;
  }
}

void Early12Array::Rank78::candidates() {
  s4.order = s3;
  for (int j = 0; j < 4; ++j)
    s4.values[j] = s3.exponent[j] - 13 * j;
}

void Early12Array::Rank78::prefix() {
  s5 = s4;
  for (unsigned j = 1; j < 4; ++j)
    s5.values[j] = std::max(s5.values[j], s5.values[j - 1]);
}

// S6：C 只占一路加数，保留两个 13 位段的预算。覆盖时 C 是无贡献的 -0。
void Early12Array::Rank78::insert(const Rows<1>& slots, Tail& t) {
  check(!(slots.words[0] >> 64), "R78 槽间进位越界");
  const int ec = std::max(1, t.ec) - 150;
  s6.prefix    = s5;
  s6.rank      = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const auto slot  = slots.words[0] >> (16 * s5.order.index[i]);
    const int  value = static_cast<int>(slot & 65535) - 8192;
    check(value >= -2304 && value <= 2304, "R78 块内规约溢出");
    s6.blocks[i] = value;
    s6.rank += s5.order.exponent[i] <= ec;
  }
  s6.c_base = ec - 13 * static_cast<int>(s6.rank);
  if (s6.rank)
    s6.c_base = std::max(s6.c_base, s5.values[s6.rank - 1]);
  t.ec = ec;
}

// 与普通算术共用 C 返回及最终舍入接口。每个上升沿由阵列从后向前更新。
void Early12Array::Rank78::advance(unsigned stage, Tail& t) {
  switch (stage) {
    case 7: {
      const auto m = s6.rank;
      s7.base[m] = s7.base[m + 1] = s6.c_base;
      const int cp                = t.ec - s6.c_base;
      check(cp >= 0 && cp <= 52, "R78 C 移位越界");
      t.c_shift = static_cast<unsigned>(cp);
      for (unsigned j = 0; j < 4; ++j) {
        const unsigned pos    = j < m ? j : j + 2;
        const int      prefix = s6.prefix.values[j];
        const int      base   = j < m ? prefix : std::max(prefix - 26, s6.c_base);
        const int      shift  = s6.prefix.order.exponent[j] - base;
        check(shift >= 0 && shift <= static_cast<int>(13 * pos), "R78 块移位越界");
        s7.base[pos] = base;
        s7.fine[j]   = s6.blocks[j] * (1 << (shift & 7));
        s7.coarse[j] = static_cast<unsigned>(shift) & ~7u;
      }
      break;
    }
    case 8: {
      std::array<U, 4> terms;
      for (unsigned j = 0; j < 4; ++j)
        terms[j] = (static_cast<U>(s7.fine[j]) << s7.coarse[j]) & mask78;
      const auto [a, b] = compress78(terms[0], terms[1], terms[2]);
      const auto [x, y] = compress78(a, b, terms[3]);
      // 预加 -2，下一拍不用对进位行作宽增量。
      const auto [sum, carry] = compress78(x, y, mask78 - 1);
      t.root                  = sum;
      s8.carry                = carry;
      t.c                     = ((t.c_sign ? -t.c : t.c) << 62) & mask87;
      t.c_shift               = 62 - t.c_shift;
      for (int j = 0; j < 6; ++j) {
        const int gap = j ? s7.base[j] - s7.base[j - 1] : 0;
        check(gap >= 0, "R78 位权不单调");
        s8.top[j] = s7.base[j] + 13 * j + 11;
        s8.gap[j] = static_cast<unsigned>(std::min(31, gap));
      }
      break;
    }
    case 9: {
      // 对齐前最低 62 列恒零。只在 R78 模式取算术右移的原值，不取 jam。
      U aligned = t.c >> t.c_shift;
      if (t.c >> 86)
        aligned |= mask87 ^ (mask87 >> t.c_shift);
      const auto [u, v] = compress78(t.root, s8.carry, aligned & mask78);
      t.root            = u;
      t.c               = v ^ (mask78 - 1);
      s9                = s8;
      break;
    }
    case 10: {
      // V0=0，Y=(2^78-2)-V，因此 U-Y 还原带 C 的和。
      const auto ab = (t.root - t.c) & mask78;
      const auto ba = (t.c - t.root) & mask78;
      t.sign        = bool(ab >> 77);
      t.root        = t.sign ? ba : ab;
      check(!(t.root >> 77), "R78 幅值溢出");
      if (!t.root)
        t.sign = t.flags.negative_zero && t.c_sign;
      s10 = s9;
      break;
    }
    case 11:
      restore(t);
      break;
    default:
      throw std::logic_error("非法 R78 流水级");
  }
}

// S11：与 D12n 并行头部图等价，只求最高非零组的候选。bit -1 是虚拟零。
void Early12Array::Rank78::restore(Tail& t) const {
  if (!t.root)
    return;
  const U digits = t.root << 1;
  auto    group  = [&](int j) {
    return j < 0 ? 0u : static_cast<unsigned>((digits >> (13 * j)) & 8191);
  };
  int j = 5;
  while (j && !group(j))
    --j;
  const unsigned cur = group(j), prev = group(j - 1), low = group(j - 2);
  const unsigned d = s10.gap[j], both = d + (j ? s10.gap[j - 1] : 0);
  const auto     second = fill_right(low >> 2, prev & 1, both - d, 11);
  const auto     below  = fill_right((prev << 11) | second, cur & 1, d, 24);
  // 距当前组最低位超过 24 的所有非零位（包括重复段末位）进入 sticky。
  const bool sticky = (j >= 3 && (digits & ((U{1} << (13 * (j - 2))) - 1))) ||
                      (low & low_bits(std::min(13u, both + 2))) || ((prev & 1) && both >= 12) ||
                      (d >= 13 && (prev & ~1u & low_bits(std::min(13u, d - 11)))) ||
                      ((cur & 1) && d >= 25);
  const U        head  = (U{cur} << 25) | (U{below} << 1) | U{sticky};
  const int      lz    = 13 - static_cast<int>(std::bit_width(cur));
  const int      z     = s10.top[j] + 126;
  const unsigned shift = static_cast<unsigned>(std::max(0, 25 + std::min(lz, z)));
  t.exponent           = std::max(0, z - lz);
  t.root               = head << (25 + (shift & 32));
  t.root_shift         = shift & 31;
}
}
