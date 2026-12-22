#pragma once
#include <systemc>
#include <tcmodel/fmodel/tc_frontend/decoder/tc_decoder.hpp>
#include <variant>

namespace tcmodel {
// 旧驻留入口的线性打包单独编码。它可以跨多步，也不要求 256 B 对齐。
struct TcResidentChain {
  std::size_t m{}, n{}, steps{};
  bool        enable_input_d{};
  [[nodiscard]] bool valid() const {
    return (m == 64 || m == 128) && n >= 8 && n <= 256 && n % 8 == 0 && steps &&
           steps <= fp16_smem_bytes / (32 * (m + n));
  }
  bool operator==(const TcResidentChain&) const = default;
};
struct TcCommand {
  std::variant<TcInstruction, TcResidentChain> payload;
  std::uint64_t                                tag{};
  bool operator==(const TcCommand&) const = default;
};
#ifdef TCMODEL_TC_EARLY12
// 只锁存逐步改变的算术控制；M/N 和 D 地址由整链共享。
struct TcArithmetic {
  TcType   a{TcType::f16}, b{TcType::f16}, d{TcType::f32};
  unsigned k{16}, shift{};
  bool     negate_a{}, negate_b{}, saturate{};
  TcKind   kind{TcKind::f16};
  unsigned scale_groups{};  // 同一 mxf4nvf4 K64 可有两个或四个尺度。
  TcScaleType scale_type{TcScaleType::none};  // 随指令锁存，不能用组数推断。
  bool scaled() const {
    return kind == TcKind::mxf8f6f4 || kind == TcKind::mxf4 || kind == TcKind::mxf4nvf4;
  }
  static TcArithmetic from(const TcDecodedInstruction& cmd) {
    const auto& i = cmd.idesc;
    return {i.a_type,
            i.b_type,
            i.d_type,
            static_cast<unsigned>(cmd.k),
            cmd.raw.scale_input_d.value_or(0),
            i.negate_a,
            i.negate_b,
            i.saturate,
            i.kind,
            cmd.scale_vectors,
            i.scale_type};
  }
  bool operator==(const TcArithmetic&) const = default;
};
#endif
struct TcDecodedCommand {
  static TcDecodedInstruction decode(const TcInstruction& raw) {
#ifdef TCMODEL_TC_UE4
    return decode_tc_ue4(raw);
#elif defined(TCMODEL_TC_R78)
    return decode_tc_r78(raw);
#elif defined(TCMODEL_TC_MX64)
    return decode_tc_mx64(raw);
#elif defined(TCMODEL_TC_MX32)
    return decode_tc_mx32(raw);
#elif defined(TCMODEL_TC_EARLY12)
    return decode_tc_early12(raw);
#else
    return decode_tc_instruction(raw);
#endif
  }
  std::uint64_t                       tag{};
  TcDecodeStatus                      status{TcDecodeStatus::illegal};
  std::optional<TcDecodedInstruction> instruction;
  TcResidentChain                     chain;
  // 调度端接收 TcDecoder 产生的字段，直接驱动时同样检查展开参数。
  [[nodiscard]] bool valid_execution() const {
    if (status != TcDecodeStatus::executable || !chain.valid())
      return false;
    if (!instruction)
      return true;
    const auto& d = *instruction;
    return d.status == status && d.m == chain.m && d.n == chain.n && chain.steps == 1 &&
           d.raw.enable_input_d == chain.enable_input_d &&
           d == decode(d.raw);  // 模型断言，禁止外部端口注入跨能力集的描述符。
  }
  bool operator==(const TcDecodedCommand&) const = default;
};
std::ostream& operator<<(std::ostream&, const TcCommand&);
std::ostream& operator<<(std::ostream&, const TcDecodedCommand&);
void sc_trace(sc_core::sc_trace_file*, const TcCommand&, const std::string&);
void sc_trace(sc_core::sc_trace_file*, const TcDecodedCommand&, const std::string&);

// 组合译码。同一输入在 ready 到达前可重复求值，不产生访问。
class TcDecoder : public sc_core::sc_module {
 public:
  sc_core::sc_in<TcCommand>         input{"input"};
  sc_core::sc_out<TcDecodedCommand> output{"output"};
  explicit TcDecoder(sc_core::sc_module_name);

 private:
  void decode();
};
}
