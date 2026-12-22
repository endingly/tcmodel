#pragma once
#include <tcmodel/cmodel/tc_frontend/decoder/tc_decoder.hpp>

namespace tcmodel {
struct TcResponse {
  std::uint64_t  tag{};
  TcDecodeStatus status{TcDecodeStatus::illegal};
  bool operator==(const TcResponse&) const = default;
};
std::ostream& operator<<(std::ostream&, const TcResponse&);
void sc_trace(sc_core::sc_trace_file*, const TcResponse&, const std::string&);

class TcCompletion : public sc_core::sc_module {
 public:
  explicit TcCompletion(sc_core::sc_module_name);
  void reset() { pending_.reset(); }
  void finish(TcResponse);
  bool valid() const { return pending_.has_value(); }
  TcResponse response() const { return pending_.value_or(TcResponse{}); }

 private:
  std::optional<TcResponse> pending_;
};
}
