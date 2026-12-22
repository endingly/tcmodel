#include <tcmodel/cmodel/tc_frontend/decoder/tc_decoder.hpp>
namespace tcmodel {
std::ostream& operator<<(std::ostream& os, const TcCommand& c) {
  return os << "TC tag=" << c.tag;
}
std::ostream& operator<<(std::ostream& os, const TcDecodedCommand& c) {
  return os << "decoded tag=" << c.tag << " status=" << static_cast<int>(c.status);
}
void sc_trace(sc_core::sc_trace_file* f, const TcCommand& c, const std::string& n) {
  sc_core::sc_trace(f, c.tag, n + ".tag");
}
void sc_trace(sc_core::sc_trace_file* f, const TcDecodedCommand& c, const std::string& n) {
  sc_core::sc_trace(f, c.tag, n + ".tag");
  sc_core::sc_trace(f, c.chain.steps, n + ".steps");
}
TcDecoder::TcDecoder(sc_core::sc_module_name name) : sc_module(name) {
  SC_METHOD(decode);
  sensitive << input;
}
void TcDecoder::decode() {
  const auto&      c = input.read();
  TcDecodedCommand result{};
  result.tag = c.tag;
  if (const auto* raw = std::get_if<TcInstruction>(&c.payload)) {
    auto& d       = result.instruction.emplace(TcDecodedCommand::decode(*raw));
    result.status = d.status;
    if (d.status == TcDecodeStatus::executable)
      result.chain = {d.m, d.n, 1, d.raw.enable_input_d};
  } else {
    result.chain = std::get<TcResidentChain>(c.payload);
    if (result.chain.valid())
      result.status = TcDecodeStatus::executable;
  }
  output.write(result);
}
}
