#include <tcmodel/cmodel/tc_frontend/completion/tc_completion.hpp>
namespace tcmodel {
std::ostream& operator<<(std::ostream& os, const TcResponse& r) {
  return os << "TC response tag=" << r.tag << " status=" << static_cast<int>(r.status);
}
void sc_trace(sc_core::sc_trace_file* f, const TcResponse& r, const std::string& n) {
  sc_core::sc_trace(f, r.tag, n + ".tag");
}
TcCompletion::TcCompletion(sc_core::sc_module_name name) : sc_module(name) {}
void TcCompletion::finish(TcResponse r) {
  if (pending_)
    throw std::logic_error("TC 完成响应覆盖");
  pending_ = r;
}
}
