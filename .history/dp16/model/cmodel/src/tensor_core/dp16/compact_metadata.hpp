#pragma once

#include "raw_unpack.hpp"

namespace tcmodel::dp_detail::multiplier_b {

// 每乘数的 S0 信息：E[10:0]、符号[3:0]、Z[3:0]、I[1:0]。
// 低两组的 (Z,I) 编码为 00 有限非零，10 零，01 无穷，11 NaN。
constexpr unsigned compact_operand(Fields x) {
  return x.e | (x.sign << 11) | ((x.zero | x.nan) << 15) | ((x.inf | x.nan) << 19);
}

// 指数段预留进位位。跨段不会串进位，最终第 11 列由最高段保留。
constexpr unsigned compact_product(unsigned a, unsigned b) {
  const auto e = (a & 2047) + (b & 2047);
  return e | (((a ^ b) & (15U << 11)) << 1) | (((a | b) & (63U << 15)) << 1);
}

// group 模式按结果、列、行紧排。每个位置一个字，格式标签随本批另存。
struct CompactS1 {
  std::uint64_t word{};
  static constexpr unsigned width(Mode mode) {
    switch (mode) {
      case Mode::wide:
        return 42;
      case Mode::bytes:
        return 60;
      case Mode::nibbles:
        return 26;
      case Mode::pairs:
        return 16;
    }
    throw std::invalid_argument("invalid mode");
  }
  static constexpr std::uint64_t mask(Mode m) { return (std::uint64_t{1} << width(m)) - 1; }

  static constexpr CompactS1 pack(Mode m, std::uint64_t rows, unsigned meta) {
    const std::uint64_t shared =
        (meta & 4095) | (((meta >> 14) & 3) << 12) | (((meta >> 18) & 15) << 14);
    const std::uint64_t common = ((meta >> 12) & 3) | (((meta >> 16) & 3) << 2);
    if (m == Mode::bytes && shared)
      throw std::logic_error("byte mode cannot carry floating metadata");
    return {(rows & mask(m)) | (shared << 42) | (common << 60)};
  }
  constexpr std::uint64_t rows(Mode m) const { return word & mask(m); }
  constexpr ProductMetadata expand(Mode m) const {
    const unsigned t = m == Mode::bytes ? 0 : unsigned((word >> 42) & 0x3ffff);
    const unsigned z = unsigned(word >> 62) | ((t >> 14 & 3) << 2);
    const unsigned i = t >> 16;
    return {t & 4095, unsigned(word >> 60 & 3) | ((t >> 12 & 3) << 2), z & ~i, i & ~z, z & i};
  }
};
}  // namespace tcmodel::dp_detail::multiplier_b
