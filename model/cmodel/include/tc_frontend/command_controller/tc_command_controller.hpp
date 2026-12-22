#pragma once
#include <tcmodel/cmodel/tc_frontend/decoder/tc_decoder.hpp>

namespace tcmodel {
class TcScoreboard;
struct TcWork {
  std::uint64_t tag{};
  unsigned      m{}, n{}, steps{}, per{}, groups{}, skip{}, width{}, lane_mask{};
  // 仅原始指令需要在执行端锁存寻址字段。驻留链由宿主分配器提供物理基址。
  struct Sw32Bases {
    std::size_t a, b, column;
#ifdef TCMODEL_TC_EARLY12
    TcArithmetic arithmetic{};
#endif
  };
  std::optional<Sw32Bases> sw32;
  const TcScoreboard*      window{};
  Sw32Bases bases(unsigned step) const;
};
class TcCommandController : public sc_core::sc_module {
 public:
  explicit TcCommandController(sc_core::sc_module_name);
  const TcWork& start(const TcDecodedCommand&, const TcScoreboard* window = nullptr);
  const TcWork& extend();
  const TcWork& work() const { return work_.value(); }
  bool active() const { return work_.has_value(); }
  void clear() { work_.reset(); }

 private:
  std::optional<TcWork> work_;
};
}
