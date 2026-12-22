#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace tcmodel::detail {

/// 低位权重为 2^Base。调用方保证非零项及部分和在 Words 个字内。
template <std::size_t Words, int Base>
struct Magnitude {
  std::array<std::uint64_t, Words> words{};  ///< 低位在前的 64 位字。

  /** @brief 将最多 64 位的整数尾数放入指定二进制位置。 */
  static Magnitude term(std::uint64_t significand, int exponent) {
    Magnitude  result;
    const auto shift   = static_cast<unsigned>(exponent - Base);
    const auto word    = shift / 64;
    const auto offset  = shift % 64;
    result.words[word] = static_cast<std::uint64_t>(significand) << offset;
    if (offset != 0 && word + 1 < result.words.size()) {
      result.words[word + 1] = static_cast<std::uint64_t>(significand) >> (64 - offset);
    }
    return result;
  }

  /** @brief 判断整数是否为零。 */
  bool zero() const {
    return std::all_of(words.begin(), words.end(), [](auto word) { return word == 0; });
  }

  /** @brief 比较两个整数的大小。 */
  int compare(const Magnitude& other) const {
    for (std::size_t i = words.size(); i-- > 0;) {
      if (words[i] != other.words[i])
        return words[i] > other.words[i] ? 1 : -1;
    }
    return 0;
  }

  /** @brief 精确相加；调用者保证结果可被 所选位宽容纳。 */
  void add(const Magnitude& other) {
    bool carry = false;
    for (std::size_t i = 0; i < words.size(); ++i) {
      const auto sum         = words[i] + other.words[i];
      const bool first_carry = sum < words[i];
      const auto result      = sum + static_cast<std::uint64_t>(carry);
      carry                  = first_carry || result < sum;
      words[i]               = result;
    }
  }

  /** @brief 精确相减；调用者保证当前值不小于减数。 */
  void subtract(const Magnitude& other) {
    bool borrow = false;
    for (std::size_t i = 0; i < words.size(); ++i) {
      const auto difference   = words[i] - other.words[i];
      const bool first_borrow = words[i] < other.words[i];
      const auto result       = difference - static_cast<std::uint64_t>(borrow);
      borrow                  = first_borrow || difference < static_cast<std::uint64_t>(borrow);
      words[i]                = result;
    }
  }

  /** @brief 返回最高有效位下标；零值返回 -1。 */
  int highest_bit() const {
    for (std::size_t i = words.size(); i-- > 0;) {
      if (words[i] != 0) {
        return static_cast<int>(i * 64 + 63) - std::countl_zero(words[i]);
      }
    }
    return -1;
  }

  /** @brief 读取某一位。 */
  bool bit(unsigned index) const { return ((words[index / 64] >> (index % 64)) & 1U) != 0; }

  /** @brief 判断低 count 位是否包含非零位，用于舍入粘滞位。 */
  bool any_below(unsigned count) const {
    for (unsigned i = 0; i < count / 64; ++i) {
      if (words[i] != 0)
        return true;
    }
    const auto remainder = count % 64;
    return remainder != 0 && (words[count / 64] & ((std::uint64_t{1} << remainder) - 1)) != 0;
  }

  /** @brief 右移后提取低 64 位；调用者保证需要的尾数位均在此范围内。 */
  std::uint64_t shifted(unsigned shift) const {
    const auto word   = shift / 64;
    const auto offset = shift % 64;
    auto       value  = words[word] >> offset;
    if (offset != 0 && word + 1 < words.size())
      value |= words[word + 1] << (64 - offset);
    return value;
  }
};

/** @brief 符号与幅度分离的精确整数累加器。 */
template <class Magnitude>
struct SignedMagnitude {
  Magnitude magnitude;  ///< 当前精确和的绝对值。
  bool      sign{};     ///< 非零精确和的符号。

  /** @brief 加入一个带符号的完整整数项。 */
  void add(const Magnitude& value, bool negative) {
    if (negative == sign) {
      magnitude.add(value);
    } else if (magnitude.compare(value) >= 0) {
      magnitude.subtract(value);
    } else {
      auto next = value;
      next.subtract(magnitude);
      magnitude = next;
      sign      = negative;
    }
    if (magnitude.zero())
      sign = false;
  }
};

}  // namespace tcmodel::detail
