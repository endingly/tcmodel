#pragma once

#include <tcmodel/fmodel/tc_frontend/descriptor/tc_idesc.hpp>
#include "resident_s0.hpp"

namespace tcmodel::dp_detail::multiplier_b {

struct Format {
  unsigned exponent, fraction, count;
  int      base;
};

constexpr Format format(TcType t, Mode mode) {
  using enum TcType;
  if (mode == Mode::pairs && t == e2m1)
    return {2, 1, 4, 2};
  if (mode == Mode::bytes && (t == s8 || t == u8))
    return {0, 0, 2, 0};
  if (mode == Mode::wide) {
    if (t == f16)
      return {5, 10, 1, 25};
    if (t == bf16)
      return {8, 7, 1, 134};
    if (t == tf32)
      return {8, 10, 1, 137};
  }
  if (mode == Mode::nibbles) {
    if (t == e4m3)
      return {4, 3, 2, 10};
    if (t == e5m2)
      return {5, 2, 2, 17};
    if (t == e2m3)
      return {2, 3, 2, 4};
    if (t == e3m2)
      return {3, 2, 2, 5};
    if (t == e2m1)
      return {2, 1, 2, 2};
  }
  throw std::invalid_argument("unsupported S0 packing");
}

// S0: 16 位幅值输入，11 位指数包，4+4+2+2 个分类/符号位。
// 宽模式用指数低 8 位，K32 取两段 6 位，K64 取四段 3 位，各段最高进位留给 S1。
struct Fields {
  unsigned magnitude{}, e{}, sign{}, zero{}, inf{}, nan{};
  std::uint64_t bits() const {
    return magnitude | (std::uint64_t(e) << 16) | (std::uint64_t(sign) << 27) |
           (std::uint64_t(zero) << 31) | (std::uint64_t(inf) << 35) | (std::uint64_t(nan) << 37);
  }
};

// 上游已检查 TF32 低 13 位和窄格式槽内填充位。只接收原始逻辑元素。
inline Fields unpack(TcType type, Mode mode, unsigned raw, bool negate, bool correction) {
  auto [eb, fb, n, base] = format(type, mode);
  Fields out;
  for (unsigned i = 0; i < n; ++i) {
    if (!eb) {
      const unsigned byte     = (raw >> (8 * i)) & 255;
      const bool     negative = type == TcType::s8 && byte >= 128;
      out.sign |= unsigned(negative) << i;
      out.zero |= unsigned(!byte) << i;
      out.magnitude |= ((negative && !correction) ? 256 - byte : byte) << (8 * i);
      continue;
    }
    const unsigned x    = type == TcType::tf32 ? raw >> 13 : raw >> (i * 16 / n);
    const unsigned mask = (1U << eb) - 1, exp = (x >> fb) & mask, frac = x & ((1U << fb) - 1);
    const bool     ieee    = mode == Mode::wide || type == TcType::e5m2;
    const bool     special = exp == mask && (ieee || (type == TcType::e4m3 && frac == 7));
    const unsigned sig     = special ? 0 : frac | (unsigned(exp != 0) << fb);
    out.magnitude |= sig << (i * (n == 2 ? 4 : 2));
    out.e |= (exp ? exp : 1) << (i * 12 / n);
    out.sign |= (((x >> (eb + fb)) & 1) ^ unsigned(negate)) << i;
    out.zero |= unsigned(!exp && !frac) << i;
    out.inf |= unsigned(special && !frac) << i;
    out.nan |= unsigned(special && frac) << i;
  }
  return out;
}

// 两个符号域对应的负权部分积被翻转后，每个乘积多出的常量。
constexpr int bias(bool sa, bool sb) {
  return (int(sa) + int(sb)) * 16256 + (sa != sb ? 16384 : 0);
}

// S1 比 S0 多一位指数，最高半字节的指数进位占第 11 位。
struct ProductMetadata {
  unsigned e{}, sign{}, zero{}, inf{}, nan{};
  std::uint32_t bits() const { return e | (sign << 12) | (zero << 16) | (inf << 20) | (nan << 22); }
};
inline ProductMetadata product_metadata(Fields a, Fields b) {
  ProductMetadata p;
  p.e    = a.e + b.e;
  p.sign = a.sign ^ b.sign;
  p.nan  = a.nan | b.nan | (a.zero & b.inf) | (a.inf & b.zero);
  p.inf  = (a.inf | b.inf) & ~p.nan;
  p.zero = (a.zero | b.zero) & ~p.nan;
  return p;
}

struct RawFormat {
  TcType a{TcType::f16}, b{TcType::f16};
  Mode   mode{Mode::wide};
  bool   negate_a{}, negate_b{};
  bool operator==(const RawFormat&) const = default;
};

// 观察点在 F 和 F+1。两种整数策略由构建实例固定，不在同一指令内切换。
class RawS0 {
 public:
  explicit RawS0(bool correction = false) : correction_(correction) {}
  struct Frame {
    ResidentS0::Frame                              ports;
    RawFormat                                      config;
    std::array<std::array<ProductMetadata, 16>, 8> products;
    unsigned positions() const { return config.a == TcType::tf32 ? 8 : 16; }
    int exponent_base() const {
      return format(config.a, config.mode).base + format(config.b, config.mode).base;
    }
  };
  std::optional<Frame> tick(std::uint64_t tag, RawFormat config, bool head, const ResidentS0::A* a,
                            const ResidentS0::B* b) {
    if (!b && (head || a))
      throw std::invalid_argument("missing B");
    if (b) {
      if (bool(a) != head || (!head && config != current_) ||
          (config.a == TcType::tf32) != (config.b == TcType::tf32) ||
          (config.mode == Mode::bytes && (config.negate_a || config.negate_b)))
        throw std::invalid_argument("unexpected operand change");
      (void)format(config.a, config.mode);
      (void)format(config.b, config.mode);
    }
    auto decode = [&](const auto& input, auto& out, auto& meta, TcType type, bool negate) {
      for (unsigned row = 0; row < input.size(); ++row)
        for (unsigned k = 0; k < 16; ++k) {
          Fields x;
          if (type != TcType::tf32 || k < 8) {
            unsigned raw = input[row][k];
            if (type == TcType::tf32)
              raw |= unsigned(input[row][k + 8]) << 16;
            x = unpack(type, config.mode, raw, negate, correction_);
          }
          out[row][k]  = static_cast<std::uint16_t>(x.magnitude);
          x.magnitude  = 0;
          meta[row][k] = x;
        }
    };
    ResidentS0::A ma;
    ResidentS0::B mb;
    decltype(a_)  next_a;
    decltype(b_)  next_b;
    if (head)
      decode(*a, ma, next_a, config.a, config.negate_a);
    if (b)
      decode(*b, mb, next_b, config.b, config.negate_b);
    const auto ports = stage_.tick(tag, config.mode, head, a ? &ma : nullptr, b ? &mb : nullptr);
    std::optional<Frame> out;
    if (ports) {
      out.emplace();
      out->config = *current_;
      out->ports  = *ports;
      for (unsigned i = 0; i < 8; ++i)
        for (unsigned k = 0; k < 16; ++k)
          out->products[i][k] = product_metadata(a_[i / 2][k], b_[i % 2][k]);
    }
    if (head) {
      a_       = next_a;
      current_ = config;
    }
    if (b)
      b_ = next_b;
    return out;
  }
  void reset() {
    stage_.reset();
    current_.reset();
  }

 private:
  ResidentS0                            stage_;
  std::optional<RawFormat>              current_;
  std::array<std::array<Fields, 16>, 4> a_{};
  std::array<std::array<Fields, 16>, 2> b_{};
  bool                                  correction_;
};
}  // namespace tcmodel::dp_detail::multiplier_b
