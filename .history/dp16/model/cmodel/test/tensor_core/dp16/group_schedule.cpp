#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>

#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace tcmodel;

namespace {
void require(bool condition) {
  if (!condition)
    throw std::logic_error("group control schedule");
}

// 用真实预约器产生 R、S0、S1 沿。格式压力序列由门级探针叠加，不扩大译码白名单。
void run(TcIssueController& issue, bool emit, unsigned per, unsigned groups, bool pressure) {
  constexpr unsigned width = 64;
  issue.start(width, per, groups, per);
  unsigned produced = 0, acks = 0;
  int      booked = -1, fired = -1;
  unsigned reset_count = 0, paused_fire = 0;
  for (unsigned t = 0; t < 4096; ++t) {
    const bool reset = pressure && t == 37;
    if (reset) {
      require(booked >= 0 && fired >= 0);
      issue.reset();
      issue.start(width, per, groups, per);
      produced = acks = 0;
      booked = fired = -1;
      ++reset_count;
      if (emit)
        std::cout << "1 -1 -1 -1 " << per << "\n";
      continue;
    }
    const auto      p = issue.progress();
    TcIssueFeedback f{};
    const bool      block = pressure && t >= 40;
    f.ab_ready            = !block || t % 17 != 0;
    f.read_free           = block && t % 31 == 0 ? 0 : width;
    f.write_free          = width;
    f.d_ready             = p.sent < produced;
    f.pause               = block && t % 23 == 0 ? 1 : block && t % 41 < 10 ? 16 : 0;
    if (acks < p.sent && (!block || t % 29 >= 4)) {
      f.ack_count = width;
      for (unsigned j = 0; j < width; ++j)
        f.ack_tags[j] = acks * width + j;
      ++acks;
    }
    auto a = issue.step(f, t);
    require((a.fire ? int(a.before.issued) : -1) == booked);
    require((a.stages[0] ? int(*a.stages[0]) : -1) == fired);
    if (a.stages.back())
      require(*a.stages.back() == produced++);
    if (a.fire && (f.pause & 7))
      ++paused_fire;
    fired  = booked;
    booked = a.book ? int(a.before.booked) : -1;
    if (emit)
      std::cout << "0 " << booked << " " << fired << " " << (a.stages[0] ? int(*a.stages[0]) : -1)
                << " " << per << "\n";
    if (a.after.retired == groups) {
      require(produced == groups && a.after.issued == groups && booked < 0 && fired < 0);
      if (pressure)
        require(reset_count == 1 && paused_fire > 0);
      return;
    }
  }
  throw std::runtime_error("schedule failed to drain");
}
}  // namespace

int sc_main(int argc, char** argv) {
  static_assert(Fp16Timing::fire_age == 1);
  TcIssueController issue("issue");
  bool              emit = argc == 2 && std::string_view(argv[1]) == "--trace";
  run(issue, emit, 128, 1024, false);
  if (emit)
    std::cout << "1 -1 -1 -1 64\n";
  run(issue, emit, 64, 512, true);
  return 0;
}
