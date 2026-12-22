#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>

#include <stdexcept>

namespace tcmodel {
TcIssueController::TcIssueController(sc_core::sc_module_name name) : sc_module(name) {}

void TcIssueController::reset() {
  width_ = per_ = groups_ = skip_ = c_used_ = 0;
  cursor_                                   = {};
  tickets_                                  = {};
  counts_                                   = {};
  seen_                                     = {};
  last_cycle_.reset();
}

void TcIssueController::start(unsigned width, unsigned per, unsigned groups, unsigned skip) {
  if (cursor_.retired < groups_)
    throw std::logic_error("分区前一作业仍在途");
  if ((width != 32 && width != 64) || !per || per > 128 || per % 4 || !groups || groups % per ||
      (skip && skip != per))
    throw std::invalid_argument("分区几何参数错误");
  reset();
  width_  = width;
  per_    = per;
  groups_ = groups;
  skip_   = skip;
}

void TcIssueController::receive_acks(const TcIssueFeedback& f) {
  if (f.ack_count > width_ || ((f.pause & 8) && f.ack_count))
    throw std::logic_error("D 确认端口超额消费");
  for (unsigned i = 0; i < f.ack_count; ++i) {
    const auto tag   = f.ack_tags[i];
    const auto batch = tag / width_, word = tag % width_;
    const auto slot = batch % window;
    if (batch < cursor_.retired || batch >= cursor_.sent || seen_[slot].test(word))
      throw std::logic_error("D 确认越界或重复");
    seen_[slot].set(word);
    ++counts_[slot];
  }
  // 后组可以先收齐。补洞后每拍最多推进一个列对，包括没有新确认的拍。
  const auto head = cursor_.retired % window;
  if (counts_[head] == width_) {
    counts_[head] = 0;
    seen_[head].reset();
    ++cursor_.retired;
  }
}

TcIssueAction TcIssueController::step(const TcIssueFeedback& f, std::uint64_t now) {
  if (!groups_ || (last_cycle_ && now != *last_cycle_ + 1))
    throw std::logic_error("分区未启动或未逐拍推进");
  last_cycle_ = now;
  TcIssueAction a{};
  const auto    p = a.before = cursor_;
  if (!(f.pause & 7) && p.booked < groups_) {
    const bool load = p.booked >= skip_;
    if (!f.ab_ready)
      a.ab_wait = true;
    else if (p.booked - p.retired >= per_)
      a.dependency_wait = true;
    else if (p.booked - p.sent == d_depth || (load && (f.read_free < width_ || c_used_ == c_limit)))
      a.credit_wait = true;
#ifdef TCMODEL_TC_EARLY12
    else if (!f.scale_ready)
      a.scale_wait = true;
    else if (load && f.scale_request && f.scale_priority)
      a.scale_conflict = true;
#endif
    else {
      a.book = true;
      a.load = load;
    }
  }
#ifdef TCMODEL_TC_EARLY12
  // 读口分时只改变新预约；覆盖批可与下一步因子请求同沿。
  a.scale_send = f.scale_request && !a.load;
#endif
  if (f.d_ready) {
    if (p.sent >= p.issued)
      throw std::logic_error("D 反馈早于发射");
    if ((f.pause & 16) || p.sent - p.retired == window || f.write_free < width_)
      a.write_wait = true;
    else
      a.send = true;
  }

  // 暂停新预约不撤销已承诺的发射、C 返回和读取。
  auto due = [&](unsigned age) {
    return tickets_[(now % tickets_.size() + tickets_.size() - age) % tickets_.size()];
  };
  if (auto batch = due(fire_age)) {
    if (*batch != p.issued)
      throw std::logic_error("分区发射乱序");
    a.fire = true;
  }
  for (unsigned i = 0; i < a.stages.size(); ++i)
    a.stages[i] = due(fire_age + 1 + i);
  if (auto batch = due(return_age); batch && *batch >= skip_)
    a.c_return = batch;
  if (auto batch = due(read_age); batch && *batch >= skip_)
    a.c_read = batch;

  a.c_credits = c_used_ + a.load;
  a.d_credits = p.booked - p.sent + a.book;
  receive_acks(f);
  a.ack_count                     = f.ack_count;
  tickets_[now % tickets_.size()] = a.book ? std::optional{p.booked} : std::nullopt;
  c_used_                         = a.c_credits - a.c_read.has_value();
  cursor_.booked += a.book;
  cursor_.issued += a.fire;
  cursor_.sent += a.send;
  a.after = cursor_;
  return a;
}
}
