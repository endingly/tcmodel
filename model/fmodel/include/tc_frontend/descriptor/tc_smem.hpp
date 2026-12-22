#pragma once
#include <cstddef>
#include <cstdint>

namespace tcmodel {
/** @brief sm_100a 共享存储描述符，PTX ISA 9.5 §9.7.18.4.1。
 * base、leading、stride 为字节量，offset 是模式起点的三位偏移，swizzle 是硬件编码。
 * 仅支持相对 leading。编码和解码拒绝不可表示、保留及其他目标专属位。
 * 矩阵跨度、主序和模式起点由调用方结合布局检查。
 */
struct TcSmemDescriptor {
  std::size_t base{}, leading{}, stride{}, offset{}, swizzle{};
  [[nodiscard]] std::uint64_t encode() const;
  [[nodiscard]] static TcSmemDescriptor decode(std::uint64_t raw);
  bool operator==(const TcSmemDescriptor&) const = default;
};

/** @brief 紧排 K-major FP16 K16，256 B 对齐，8 行一组，32 B swizzle。 */
[[nodiscard]] TcSmemDescriptor make_sw32(std::size_t base);

/** @brief 仅接受 make_sw32 的布局。取 A 的行或 B 的列，k 为 0..15，返回 SMEM 字节地址。 */
[[nodiscard]] std::size_t fp16_sw32_address(const TcSmemDescriptor&, std::size_t row,
                                            std::size_t k);
}  // namespace tcmodel
