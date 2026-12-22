#pragma once

#include <cstddef>
#include <cstdint>

namespace tcmodel {

/// PTX ISA 9.5 §9.7.18.4.2 表 51–53，目标 sm_100a。kind 来自操作码。
enum class TcKind { f16, tf32, f8f6f4, i8, mxf8f6f4, mxf4, mxf4nvf4 };
enum class TcType { f16, bf16, f32, tf32, e4m3, e5m2, e2m3, e3m2, e2m1, u8, s8, s32 };
enum class TcScaleType { none, ue4m3, ue8m0 };

/// 使用实际 M/N 与最大移位数。K 由 kind 与稀疏位唯一推导。
/// encode/decode 检查位格式与本目标限定，非法抛 std::invalid_argument。
/// 指令形式、CTA、尺寸组合与操作数的检查见 decode_tc_instruction。
struct TcInstructionDescriptor {
  TcKind      kind{TcKind::f16};
  TcType      a_type{TcType::f16}, b_type{TcType::f16}, d_type{TcType::f32};
  std::size_t m{}, n{}, max_shift{};
  bool        sparse{}, saturate{}, negate_a{}, negate_b{}, transpose_a{}, transpose_b{};
  unsigned    selector{}, scale_a_id{}, scale_b_id{};
  TcScaleType scale_type{TcScaleType::none};

  [[nodiscard]] bool block_scaled() const noexcept;
  [[nodiscard]] std::size_t k() const noexcept;
  [[nodiscard]] std::uint32_t encode() const;
  [[nodiscard]] static TcInstructionDescriptor decode(TcKind kind, std::uint32_t word);
  bool operator==(const TcInstructionDescriptor&) const = default;
};

}  // namespace tcmodel
