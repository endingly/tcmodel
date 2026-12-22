#include <tcmodel/cmodel/tc_frontend/command_controller/tc_command_controller.hpp>
#include <tcmodel/cmodel/tc_frontend/scoreboard/tc_scoreboard.hpp>
namespace tcmodel {
TcWork::Sw32Bases TcWork::bases(unsigned step) const {
  if (step >= steps || !sw32)
    throw std::logic_error("SW32 步号越界");
  if (!window)
    return *sw32;
  const auto& e = window->at(step);
  auto result = *sw32;
  result.a = e.a;
  result.b = e.b;
#ifdef TCMODEL_TC_EARLY12
  result.arithmetic = e.arithmetic;
#endif
  return result;
}
const TcWork& TcCommandController::extend() {
  auto& w = work_.value();
  if (!w.window)
    throw std::logic_error("非流式命令不可追加");
  ++w.steps;
  w.groups += w.per;
  return w;
}
TcCommandController::TcCommandController(sc_core::sc_module_name n) : sc_module(n) {}
const TcWork& TcCommandController::start(const TcDecodedCommand& c, const TcScoreboard* window) {
  if (active() || !c.valid_execution())
    throw std::logic_error("TC 命令上下文冲突或不可执行");
  const auto& [m, n, steps, load]      = c.chain;
  const unsigned                   per = static_cast<unsigned>(n / 2);
  std::optional<TcWork::Sw32Bases> sw32;
  if (c.instruction) {
    const auto& d = *c.instruction;
    sw32          = TcWork::Sw32Bases{d.a.base, d.b.base, d.d.column};
#ifdef TCMODEL_TC_EARLY12
    sw32->arithmetic = TcArithmetic::from(d);
#endif
  }
  return work_.emplace(TcWork{c.tag, static_cast<unsigned>(m), static_cast<unsigned>(n),
                              static_cast<unsigned>(steps), per, per * static_cast<unsigned>(steps),
                              load ? 0 : per, static_cast<unsigned>(m / 2), m == 128 ? 0xffu : 0xfu,
                              sw32, window});
}
}
