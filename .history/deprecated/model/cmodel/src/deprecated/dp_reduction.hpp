#pragma once

#include "../dp_stage.hpp"

namespace tcmodel::dp_detail::legacy {

// binary、csa2 和 csa4 沿用逐层归约的拍数与寄存预算。
std::size_t data_bits(const DpPipelineConfig& config);
std::size_t latency(const DpPipelineConfig& config);
void append_reduction(std::vector<Step>& steps, const DpPipelineConfig& config);
void execute(Register& value, const Step& step, const DpPipelineConfig& config);

// raw-csa 对照与精确路径共用九行压缩，只替换对齐尺度及取值范围。
inline constexpr auto sign33    = PartialBits{1} << 32;
inline constexpr auto mask33    = 2 * sign33 - 1;
inline constexpr int  raw_extra = 7;
inline bool raw_policy(const ReductionPolicy& reduction) {
  return reduction.mode == DpReduction::raw && reduction.guard_bits == 4 &&
         reduction.window_bits == 27 && reduction.align_rounding == AlignRounding::rtz;
}
int raw_exponent(const Register& value);
inline PartialBits align_raw(PartialBits mantissa, unsigned code, int exponent) {
  const auto maximum = static_cast<unsigned>(exponent + 48 + raw_extra);
  return mantissa ? (mantissa << raw_extra) >> (maximum - code) : 0;
}

}  // namespace tcmodel::dp_detail::legacy
