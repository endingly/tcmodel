#include <algorithm>
#include <tcmodel/cmodel/tc_frontend/scheduler/tc_scheduler.hpp>
namespace tcmodel {
TcScheduler::TcScheduler(sc_core::sc_module_name name, unsigned depth) : sc_module(name) {
  if (depth)
    window_ = std::make_unique<TcScoreboard>("scoreboard", depth);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << changed_ << input;
}
void TcScheduler::drive() {
  const bool idle = !command.active() && !completion.valid();
  const bool append =
      window_ && !window_->empty() && window_->accepts(command.work(), input.read());
  in_ready.write(!reset.read() && (idle || append));
  out_valid.write(!reset.read() && completion.valid());
  output.write(reset.read() ? TcResponse{} : completion.response());
}
void TcScheduler::tick() {
  if (reset.read()) {
    execution->cancel();
    if (window_)
      window_->reset();
    command.clear();
    completion.reset();
    operands.reset();
    for (auto& local : issue)
      local.reset();
    cycle_ = 0;
  } else if (window_ && !window_->empty()) {
    stream_tick();
  } else if (completion.valid()) {
    if (out_ready.read()) {
      if (command.active())
        execution->retire();
      command.clear();
      completion.reset();
    }
  } else if (command.active()) {
    advance(false);
  } else if (in_valid.read() && in_ready.read()) {
    const auto& c = input.read();
    if (c.status != TcDecodeStatus::executable)
      completion.finish({c.tag, c.status});
    else {
      auto* stream = c.instruction ? window_.get() : nullptr;
      if (stream)
        stream->push(c);
      const auto& w = command.start(c, stream);
      cycle_        = 0;
      operands.reset();
      for (auto& local : issue)
        local.start(w.width, w.per, w.groups, w.skip);
      execution->begin(w);
#ifdef TCMODEL_TC_MX32
      if (w.sw32 && w.sw32->arithmetic.scaled())
        execution->bind_scale(c.instruction->raw, 0);
#endif
    }
  }
  changed_.notify(sc_core::SC_ZERO_TIME);
}

void TcScheduler::stream_tick() {
  auto&      pending = *window_;
  const bool joining = in_valid.read() && in_ready.read();
  // 已完成步骤的响应被停收时，在途指令仍按原时序推进。
  if (completion.valid() && out_ready.read()) {
#ifdef TCMODEL_TC_MX32
    if (command.work().sw32->arithmetic.scaled())
      execution->release_scale();
#endif
    pending.pop();
    completion.reset();
  }
  if (!pending.closed())
    advance(joining);
  // 沿前的最后一组与新输入可以在同一个沿完成握手。先推进旧上下文，
  // 再更新可见步数，避免当前沿预取尚未锁存的地址。
  if (joining) {
    pending.push(input.read());
    const auto& w = command.extend();
    for (auto& local : issue)
      local.extend();
    execution->extend(w);
#ifdef TCMODEL_TC_MX32
    if (w.sw32->arithmetic.scaled())
      execution->bind_scale(input.read().instruction->raw, w.steps - 1);
#endif
  }
  if (pending.empty()) {
    execution->retire();
    command.clear();
    pending.reset();
  } else if (pending.ready() && !completion.valid())
    completion.finish({pending.tag(), TcDecodeStatus::executable});
}
void TcScheduler::advance(bool joining) {
  const auto& w = command.work();
  TcCycle     actions{};
  actions.now                           = ++cycle_;
  unsigned                       oldest = w.groups;
  std::array<TcIssueFeedback, 4> feedback;
  // 冻结沿前进度。B 释放只认已消费的发射，不使用当拍将发生的 fire。
  for (unsigned p = 0; p < 4; ++p) {
    const auto progress = issue[p].progress();
    oldest              = std::min(oldest, progress.issued);
    const auto stop     = (pause.read() >> (5 * p)) & 31u;
    feedback[p]         = execution->sample(p, progress, stop, operands.generation());
    feedback[p].pause   = stop;
  }
  const auto credit = execution->credit();
  actions.fetch     = operands.step(w, oldest, credit.free, credit.capacity);
  unsigned retired  = w.groups;
  for (unsigned p = 0; p < 4; ++p) {
    auto& a = actions.parts[p];
    a       = issue[p].step(feedback[p], cycle_);
    retired = std::min(retired, a.after.retired);
  }
  actions.complete = retired == w.groups && !joining;
  execution->apply(actions);
  if (w.window)
    window_->observe(retired, w.per);
  if (actions.complete) {
    operands.check_drained(w);
    if (!w.window)
      completion.finish({w.tag, TcDecodeStatus::executable});
  }
}
}
