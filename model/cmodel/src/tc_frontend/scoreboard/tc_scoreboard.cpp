#include <tcmodel/cmodel/tc_frontend/command_controller/tc_command_controller.hpp>
#include <tcmodel/cmodel/tc_frontend/scoreboard/tc_scoreboard.hpp>
namespace tcmodel {
TcScoreboard::TcScoreboard(sc_core::sc_module_name name, unsigned depth) : sc_module(name) {
  if (depth != 1 && depth != 2 && depth != 3 && depth != 4 && depth != 8)
    throw std::invalid_argument("TC 窗口深度应为 1/2/3/4/8");
  slots_.resize(depth);
}
void TcScoreboard::reset() {
  head_ = completed_ = accepted_ = 0;
}
bool TcScoreboard::accepts(const TcWork& w, const TcDecodedCommand& c) const {
  if (!w.sw32 || closed() || accepted_ - head_ == slots_.size() ||
      accepted_ >= fp16_smem_bytes / (32 * (w.m + w.n)) || !c.valid_execution() || !c.instruction)
    return false;
  const auto& d = *c.instruction;
#ifdef TCMODEL_TC_EARLY12
  const auto& prev = w.sw32->arithmetic;
  const auto next = TcArithmetic::from(d);
  // 同族四块的 UE4M3 与 UE8M0 共用整字布局，类型在每个槽内单独锁存。
  if (prev.d != next.d || prev.scaled() != next.scaled() ||
      (prev.scaled() && (prev.kind != next.kind || prev.scale_groups != next.scale_groups ||
                         prev.a != next.a || prev.b != next.b ||
                         (prev.scale_type != next.scale_type && prev.scale_groups != 4))))
    return false;
#endif
  return d.m == w.m && d.n == w.n && d.d.column == w.sw32->column && d.raw.enable_input_d;
}
void TcScoreboard::push(const TcDecodedCommand& c) {
  if (accepted_ - head_ >= slots_.size())
    throw std::logic_error("TC 指令窗口已满");
  const auto& d                     = c.instruction.value();
  slots_[accepted_ % slots_.size()] = {c.tag, d.a.base, d.b.base};
#ifdef TCMODEL_TC_EARLY12
  slots_[accepted_ % slots_.size()].arithmetic = TcArithmetic::from(d);
#endif
  ++accepted_;
}
const TcScoreboard::Entry& TcScoreboard::at(unsigned step) const {
  if (step < head_ || step >= accepted_)
    throw std::logic_error("访问未握手或已释放的指令");
  return slots_[step % slots_.size()];
}
void TcScoreboard::observe(unsigned min_retired, unsigned per) {
  // 每区每沿至多退休一组，跨区最慢进度每沿至多跨过一个指令边界。
  if (min_retired > accepted_ * per)
    throw std::logic_error("TC 退休超过已接收范围");
  if (min_retired >= (completed_ + 1) * per)
    ++completed_;
}
void TcScoreboard::pop() {
  if (!ready())
    throw std::logic_error("TC 提前释放标签");
  ++head_;
}
}
