#pragma once
#include <bit>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include "dp_stage.hpp"

namespace tcmodel::dp_detail::reuse {
inline void require(bool ok, const char* why) {
  if (!ok)
    throw std::logic_error(why);
}
constexpr std::uint64_t ones(unsigned n) {
  return (std::uint64_t{1} << n) - 1;
}

// 整次构建运行选定一种硬件切分。host 字宽不计入数据位。
struct Layout {
  unsigned exponent, fine;
  unsigned magnitude() const { return 22 + (1u << fine) - 1; }
  unsigned inf() const { return (1u << exponent) - 2; }
  unsigned s1_bits() const { return 41 + exponent + 1; }
  unsigned s2_bits() const { return magnitude() + exponent - fine + 1; }

  // 两行之和保留 22 位。第二行第 0 列恒零。相对指数码与特殊值不再使用低位独热。
  std::uint64_t pack(std::uint64_t u, std::uint64_t v, unsigned code, bool sign) const {
    require(!(v & 1) && u <= ones(21) && v <= ones(21), "unexpected Dadda rows");
    require(code <= (exponent == 6 ? 58u : 506u) || code == inf() || code == inf() + 1,
            "invalid exponent");
    return u | (v << 20) | (std::uint64_t{code} << 41) | (std::uint64_t{sign} << (41 + exponent));
  }
  std::uint64_t from_fp16(std::uint64_t raw) const {
    const auto low = (raw >> 42) & 15;
    require(std::has_single_bit(low), "invalid one-hot");
    unsigned code = unsigned((raw >> 46) & 15) * 4 + unsigned(std::countr_zero(low));
    if (code >= 62)
      code = inf() + (code - 62);
    return pack(raw & ones(21), (raw >> 21) & ones(21), code, (raw >> 50) != 0);
  }
  unsigned code(std::uint64_t w) const { return unsigned((w >> 41) & ones(exponent)); }
  void align(Register& r) const {
    r.pair              = {};
    r.pair.all_neg_zero = true;
    for (auto& w : r.values) {
      require(w <= ones(s1_bits()), "S1 overflow");
      const auto product = (w & ones(21)) + ((w >> 20) & (ones(21) - 1));
      const auto e       = code(w);
      const bool neg     = w >> (41 + exponent);
      r.pair.nan |= e == inf() + 1;
      r.pair.pos_inf |= e == inf() && !neg;
      r.pair.neg_inf |= e == inf() && neg;
      r.pair.all_neg_zero &= e < inf() && !product && neg;
      w = e >= inf() ? 0
                     : (product << (e & ones(fine))) | (std::uint64_t{e >> fine} << magnitude()) |
                           (std::uint64_t{neg} << (s2_bits() - 1));
      require(w <= ones(s2_bits()), "S2 overflow");
    }
  }
  unsigned coarse(std::uint64_t w) const {
    return unsigned((w >> magnitude()) & ones(exponent - fine)) << fine;
  }
  // 实验的宽指数重放在 S3 入口移除窗口基址。基址低 fine 位必须为零。
  // 用实际细移后幅值检查最高有效位，禁止静默截去高位。
  std::uint64_t local(std::uint64_t w, unsigned base) const {
    require(!(base & ones(fine)) && coarse(w) >= base, "unaligned base");
    return w - (std::uint64_t{base >> fine} << magnitude());
  }
  WideWord expand(std::uint64_t w, unsigned mask, WideWord& correction) const {
    const auto     x = w & ones(magnitude());
    const unsigned d = coarse(w);
    require(d <= 58 && std::bit_width(x) + d <= 80, "outside local 85-bit tree");
    WideWord row{x << d, d ? unsigned(x >> (64 - d)) : 0u};
    if (w >> (s2_bits() - 1)) {
      row.low = ~row.low;
      row.high ^= mask;
      ++correction.low;
    }
    return row;
  }
};

inline const Layout layout = [] {
  const auto*      env = std::getenv("TC_DP16_LAYOUT");
  std::string_view s   = env ? env : "92";
  require(s.size() == 2 && (s[0] == '6' || s[0] == '9') && s[1] >= '0' && s[1] <= '4', "layout");
  return Layout{unsigned(s[0] - '0'), unsigned(s[1] - '0')};
}();

// x2_r13 专用。只对完全落在 bit0..79 的乘积成立。低端补零，高端复制保留的最高位。
constexpr unsigned lo[] = {1, 2, 0, 3, 0, 0}, hi[] = {81, 82, 82, 83, 80, 80};
inline void restore(Register& r) {
  for (unsigned i = 0; i < 6; ++i) {
    const auto     x    = r.values[i];
    const unsigned n    = hi[i] - 63;
    const auto     high = (r.upper[i] << lo[i]) | (lo[i] ? unsigned(x >> (64 - lo[i])) : 0u);
    r.values[i]         = x << lo[i];
    r.upper[i]          = high | ((high >> (n - 1)) ? unsigned(ones(21) ^ ones(n)) : 0);
  }
}
inline void compact(Register& r) {
  for (unsigned i = 0; i < 6; ++i) {
    const auto     h = r.upper[i];
    const unsigned n = hi[i] - 63;
    require(
        !(r.values[i] & ones(lo[i])) && (h >> (n - 1)) == (((h >> (n - 1)) & 1) ? ones(22 - n) : 0),
        "S3 alias mismatch");
    r.values[i] = (r.values[i] >> lo[i]) | (lo[i] ? std::uint64_t{h} << (64 - lo[i]) : 0);
    r.upper[i]  = unsigned(h & ones(n)) >> lo[i];
  }
}
}
