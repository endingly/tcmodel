#pragma once
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>

namespace tcmodel {
/** @brief .ws 系列零列描述符，PTX ISA 9.5 §9.7.18.4.3。
 * skip_span 和 use_span 保留表 54 的原始字段，长度为编码加一。
 * 按该节例 2～4，skip_span 给出掩码连续 1 的长度，use_span 给出连续 0 的长度。
 * 这与表 54 的文字说明相反。shift 作用于取 B 的起始列，独立于掩码生成。
 */
struct TcZeroMaskDescriptor {
  std::array<std::uint8_t, 4> start{};
  std::array<bool, 4>         first{};
  bool                        nonzero{};
  std::uint8_t                skip_span{}, use_span{};
  std::size_t                 shift{};
  [[nodiscard]] std::uint64_t encode() const;
  [[nodiscard]] static TcZeroMaskDescriptor decode(std::uint64_t raw);
  /** @brief 低 n 位为实际掩码。检查 .ws 形状及依赖 m 的位移上限。 */
  [[nodiscard]] std::bitset<256> mask(std::size_t m, std::size_t n) const;
  bool operator==(const TcZeroMaskDescriptor&) const = default;
};
}  // namespace tcmodel
