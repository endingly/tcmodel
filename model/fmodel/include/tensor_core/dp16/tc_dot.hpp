#pragma once

#include <tcmodel/fmodel/fmodel.hpp>
#include <tcmodel/fmodel/tc_frontend/descriptor/tc_idesc.hpp>

namespace tcmodel {

/// 逻辑元素右对齐。TF32 使用低 13 位为零的 FP32 位图。非法编码抛 invalid_argument。
[[nodiscard]] DecodedFloat decode_tc_float(TcType type, std::uint32_t bits);
[[nodiscard]] DecodedFloat decode_tc_scale(TcScaleType type, std::uint8_t bits);

/// 稠密 MMA 的一行 A、一列 B，均已按逻辑 K 排序。缩放因子已按 ID 选出。
struct TcDotOperands {
  std::span<const std::uint32_t> a, b;
  std::optional<std::uint32_t>   c{};  ///< 缺省为覆盖，显式 +0 参与零符号判定。
  std::span<const std::uint8_t>  scale_a{}, scale_b{};
  std::optional<unsigned>        scale_input_d{};
};

struct TcDotResult {
  std::uint32_t reference{};  ///< 浮点精确和一次 RNE 或整数末端回绕/饱和。FP16 在低 16 位。
  std::optional<Fp32Bits> fp16_baseline{};  ///< 仅未移位的 FP16×FP16→FP32，先舍入至 36 位根。
};

/// 单指令单输出。检查描述符编码、稠密 K、尺度及操作数，不检查地址和整条指令合法性。
/// 无效参数抛 std::invalid_argument。跨指令须将各路径自己的 D 作为下一步 C。
[[nodiscard]] TcDotResult evaluate_tc_dot(const TcInstructionDescriptor& desc,
                                          const TcDotOperands&           operands);

}  // namespace tcmodel
