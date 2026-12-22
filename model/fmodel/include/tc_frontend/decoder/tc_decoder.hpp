#pragma once

#include <tcmodel/fmodel/tc_frontend/descriptor/tc_idesc.hpp>
#include <tcmodel/fmodel/tc_frontend/descriptor/tc_smem.hpp>
#include <tcmodel/fmodel/tc_frontend/descriptor/tc_zero_mask.hpp>
#include <tcmodel/fmodel/tmem.hpp>

#include <array>
#include <optional>

namespace tcmodel {

enum class TcMma { mma, sp, ws, ws_sp };
enum class TcSource { ss, ts };
enum class TcCollector { discard, fill, use, lastuse };
enum class TcScale { implicit, x1, x2, x4, block16, block32 };

/// 寄存器值与 PTX 指令修饰符。TS 形式用 a 的低 32 位传递 TMEM 地址。
/// 无 disable-output-lane 操作数时将 disable_count 设为 0。
/// collector 指向普通形式的 A 或 .ws 的 B0–B3 (collector_index)。
struct TcInstruction {
  TcMma                        form{TcMma::mma};
  TcKind                       kind{TcKind::f16};
  TcSource                     source{TcSource::ss};
  unsigned                     cta_group{1};
  std::uint32_t                idesc{}, d{};
  std::uint64_t                a{}, b{};
  bool                         enable_input_d{};
  std::array<std::uint32_t, 8> disable_output_lane{};
  unsigned                     disable_count{4};
  std::optional<unsigned>      scale_input_d;
  std::optional<std::uint32_t> sp_meta, scale_a, scale_b;
  TcScale                      scale{TcScale::implicit};
  bool                         ashift{};
  TcCollector                  collector{TcCollector::discard};
  unsigned                     collector_index{};
  std::optional<std::uint64_t> zero_mask;
  bool operator==(const TcInstruction&) const = default;
};

enum class TcDecodeStatus { illegal, unsupported, executable };
enum class TcDecodeError {
  none,
  opcode,
  descriptor,
  shape,
  operands,
  collector,
  scale,
  mask,
  address,
  layout
};
struct TcDecodedInstruction {
  TcDecodeStatus                      status{TcDecodeStatus::illegal};
  TcDecodeError                       error{TcDecodeError::none};
  TcInstruction                       raw;
  TcInstructionDescriptor             idesc;
  std::size_t                         m{}, n{}, k{};
  TcSmemDescriptor                    a, b;
  TmemAddress                         d;
  std::optional<TmemAddress>          tmem_a, sp_meta, scale_a, scale_b;
  unsigned                            scale_vectors{};
  std::optional<TcZeroMaskDescriptor> zero_mask;
  bool operator==(const TcDecodedInstruction&) const = default;
};

/// 无状态译码。只检查单条指令，不跟踪 TMEM 分配、跨指令 collector 与 CTA 配对。
[[nodiscard]] TcDecodedInstruction decode_tc_instruction(const TcInstruction&) noexcept;

/// 独立研究能力集，非块缩放、稠密、单 CTA、K-major SW32；不改变默认执行范围。
[[nodiscard]] TcDecodedInstruction decode_tc_early12(const TcInstruction&) noexcept;

/// 在十二拍能力集上增加单 CTA、M128、稠密 K32 SS 的单块 UE8M0。
[[nodiscard]] TcDecodedInstruction decode_tc_mx32(const TcInstruction&) noexcept;

/// 在 MX32 上增加 K64 E2M1 双 block32，仍不开放 block16。
[[nodiscard]] TcDecodedInstruction decode_tc_mx64(const TcInstruction&) noexcept;

/// 继承 MX64，并允许 mxf4nvf4 的 K64 四块 UE8M0（block16 或 x4）。
[[nodiscard]] TcDecodedInstruction decode_tc_r78(const TcInstruction&) noexcept;

/// 继承 R78，仅对 K64 的四个 block16 增加 UE4M3。
[[nodiscard]] TcDecodedInstruction decode_tc_ue4(const TcInstruction&) noexcept;

/// 构造可执行的 K-major SW32、单 CTA、K16 指令。地址单位为字节，基址须 256B 对齐。
[[nodiscard]] TcInstruction make_fp16_ss(std::size_t m, std::size_t n, std::size_t a_base,
                                         std::size_t b_base, TmemAddress d, bool enable_input_d);
}  // namespace tcmodel
