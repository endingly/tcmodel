#include <iostream>
#include <numeric>
#include <stdexcept>
#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>

namespace {
using namespace tcmodel;
void check(bool ok, const char* reason) {
  if (!ok)
    throw std::logic_error(reason);
}

void ack(TcIssueFeedback& f, unsigned first, unsigned count) {
  f.ack_count = count;
  std::iota(f.ack_tags.begin(), f.ack_tags.begin() + count, first);
}

constexpr unsigned extra = Fp16Timing::result_age - 11;
void overwrite_chain(TcIssueController& part) {
  part.start(32, 4, 8, 4);
  // 第一列对缺最后一个字，第二、三列对提前收齐。不能提前预约第二步 C。
  for (unsigned t = 0; t <= 48; ++t) {
    TcIssueFeedback f{.ab_ready   = true,
                      .read_free  = t < 22    ? 0u
                                    : t == 22 ? 31u
                                              : 32u,
                      .write_free = 32};
    f.d_ready = (t >= 12 + extra && t <= 15 + extra) || (t >= 35 + extra && t <= 37 + extra) ||
                t == 44 + extra;
    if (t >= 26 && t <= 31)
      f.pause = 31;
    if (t == 18)
      ack(f, 32, 32);
    if (t == 19)
      ack(f, 0, 31);
    if (t == 20)
      ack(f, 64, 32);
    if (t == 21)
      ack(f, 31, 1);
    if (t == 22)
      ack(f, 96, 32);
    if ((t >= 41 && t <= 43) || t == 48)
      ack(f, t == 48 ? 224 : (t - 37) * 32, 32);
    auto a = part.step(f, t);
    check(a.book == (t < 4 || (t >= 23 && t <= 25) || t == 32), "跨步预约或覆盖错误");
    check(a.load == (a.book && t >= 23), "覆盖首步读取了 C");
    const auto booked_at = t - Fp16Timing::fire_age;
    check(a.fire == (booked_at < 4 || (booked_at >= 23 && booked_at <= 25) || booked_at == 32),
          "暂停吞掉承诺发射");
    check(a.send == f.d_ready, "D 发送错误");
    if (t >= 4 && t <= 21)
      check(a.dependency_wait && a.before.retired == 0, "确认同沿旁路或提前跨步");
    if (t == 22)
      check(a.credit_wait, "读口不足时误预约");
    if (t >= 21 && t <= 24)
      check(a.after.retired == t - 20, "确认补洞后未按拍退休");
    auto due = [](unsigned date) -> std::optional<unsigned> {
      if (date >= 23 && date <= 25)
        return date - 19;
      if (date == 32)
        return 7;
      return {};
    };
    check(a.c_return == due(t - 6) && a.c_read == due(t - 8), "返回或 C 读点错误");
  }
  check(part.progress() == TcProgress{8, 8, 8, 8}, "整链未排空");
}

void backpressure(TcIssueController& part) {
  part.start(64, 32, 32, 0);
  for (unsigned t = 0; t <= 27 + extra; ++t) {
    TcIssueFeedback f{.ab_ready   = true,
                      .d_ready    = t >= 12 + extra,
                      .read_free  = 64,
                      .write_free = t == 14 + extra ? 63u : 64u};
    if (t == 12 + extra || t == 13 + extra)
      f.pause = 16;
    if (t == 25 + extra)
      ack(f, 0, 64);
    auto a = part.step(f, t);
    check(a.c_credits <= 9 && a.d_credits <= 13 + extra, "信用溢出");
    if (t >= 8 && t <= 12 + extra)
      check(a.c_credits == 9, "满发 C 信用峰值有误");
    if (t >= 12 + extra && t < 15 + extra)
      check(a.write_wait && !a.send, "停发或少一个写口信用时发送 D");
    if (t == 15 + extra || t == 26 + extra)
      check(a.send && a.credit_wait && a.d_credits == 13 + extra, "D 发送信用同沿旁路");
    if (t >= 23 + extra && t <= 25 + extra)
      check(a.write_wait && a.before.sent == 8 && !a.send, "八组确认窗口未限流");
    if (t == 27 + extra)
      check(a.book && a.after.retired == 1, "D 发送后未及时归还信用");
  }
  part.reset();
  check(part.progress() == TcProgress{}, "复位未取消在途作业");
  part.start(32, 4, 4, 0);
  for (unsigned t = 0; t < 12 + extra; ++t) {
    auto a = part.step({}, t);
    for (auto id : a.stages)
      check(!id, "复位后算术尾段残留批号");
    check(a.ab_wait && !a.fire && !a.c_return && !a.c_read && !a.c_credits && !a.d_credits,
          "复位后有残留票据");
  }
}

void duplicate_ack(TcIssueController& part) {
  part.reset();
  part.start(32, 4, 4, 4);
  for (unsigned t = 0; t <= 12 + extra; ++t) {
    auto a = part.step({.ab_ready = true, .d_ready = t == 12 + extra, .write_free = 32}, t);
    check(a.send == (t == 12 + extra), "确认测试未发出首组");
  }
  TcIssueFeedback f{.ack_count = 2, .ack_tags = {0, 0}};
  try {
    (void)part.step(f, 13 + extra);
  } catch (const std::logic_error&) {
    return;
  }
  throw std::logic_error("未拒绝重复确认");
}
}

int sc_main(int, char**) {
  try {
    tcmodel::TcIssueController part("issue");
    overwrite_chain(part);
    backpressure(part);
    duplicate_ack(part);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
