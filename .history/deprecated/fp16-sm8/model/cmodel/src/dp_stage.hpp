#pragma once
#include <tcmodel/fmodel/fmodel.hpp>
namespace tcmodel {
struct DpInput {
  std::array<Fp16Bits, 16> a{};              ///< 第一组 FP16 原始位编码。
  std::array<Fp16Bits, 16> b{};              ///< 第二组 FP16 原始位编码。
  unsigned                 active_lanes{1};  ///< 原生 DP16 用 16，字节并行乘法分两组各 8。
  std::uint64_t            tag{};            ///< 请求标记，随数据原样传递。

  /** @brief 比较请求全部字段，供 SystemC 信号判断数据变化。 */
  bool operator==(const DpInput&) const = default;
};

/** @brief 87 位补码字。低 64 位和高 23 位分开存放。 */
struct WideWord {
  std::uint64_t low{};
  std::uint32_t high{};
  bool operator==(const WideWord&) const = default;
};
/** @brief 以 2⁻⁴⁸ 为单位的两行整数，carry 已左移一位。 */
struct CarrySavePair {
  WideWord sum{}, carry{};
  bool     nan{}, pos_inf{}, neg_inf{}, all_neg_zero{};
  bool operator==(const CarrySavePair&) const = default;
};
/** @brief 未舍入的部分和编码及舍入位。延迟 CPA 路径共 36+2 位。 */
struct WideNormalized {
  PartialBits unrounded{};
  bool        guard{}, sticky{};
  bool operator==(const WideNormalized&) const = default;
};
[[nodiscard]] WideWord cpa87(const CarrySavePair& pair);
[[nodiscard]] WideNormalized normalize_csa87(WideWord value, const CarrySavePair& flags);
[[nodiscard]] PartialBits pack_csa87(WideNormalized value);
[[nodiscard]] PartialBits round_csa87(WideWord value, const CarrySavePair& flags);

namespace dp_detail {
enum class Unit { multiply, align, reduce };
struct Step {
  Unit        unit;
  std::size_t level{};
};
struct Register {
  DpInput                       request;
  std::array<std::uint64_t, 16> values{};
  std::array<std::uint32_t, 11> upper{};
  CarrySavePair                 pair;
};
void multiply_dual(Register&);
void execute_dp16(Register&, const Step&);
}
}
