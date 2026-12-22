#pragma once
#include <array>
#include <optional>
#include <vector>
#include "partition_workload.hpp"

namespace tcmodel::resident {
enum class Chain { off, drain, early_b, prefix };

// 每区最多 8 个已发送未退休的列对。每组 64 个唯一确认，按序每拍最多推进一组。
// 重复标签由测试台的 seen 检查，放行条件不查作业级位图或时间戳。
struct PairRetirement {
  std::array<unsigned, 8> counts{};
  unsigned                next{};
  bool full(unsigned sent) const { return sent - next >= counts.size(); }
  bool allowed(unsigned b, unsigned per_step) const { return b < per_step + next; }
  void accept(unsigned b) {
    partition_workload::require(
        b >= next && b - next < counts.size() && ++counts[b % counts.size()] <= 64,
        "确认越过列对窗口");
  }
  void tick() {
    auto& count = counts[next % counts.size()];
    if (count == 64) {
      count = 0;
      ++next;
    }
  }
};

// 全程记录仅用于检查与导出。commit 从写确认携带的 TMEM 到期沿还原。
struct PairTimes {
  unsigned request{}, fire{}, sample{}, commit{}, ack{};
};
struct ChainProbe {
  std::vector<PairTimes>        times;
  unsigned                      origin{}, dependency{}, hole{}, third{}, fifth{};
  std::optional<MemoryResponse> delayed;
  void observe_queue(unsigned n, unsigned now) {
    if (n > 2 && !third)
      third = now;
    if (n > 4 && !fifth)
      fifth = now;
  }
  void verify(unsigned per, bool load, unsigned lead) const {
    for (unsigned i = 0; i < times.size(); ++i) {
      const auto& x = times[i];
      partition_workload::require(
          x.request && x.fire == x.request + lead && x.commit >= x.fire + 14 && x.ack > x.commit,
          "列对时序异常");
      if (i >= per || load)
        partition_workload::require(x.sample == x.request + 2, "C 授权时刻异常");
      if (i >= per)
        partition_workload::require(
            times[i - per].ack < x.request && times[i - per].commit < x.sample,
            "上代 D 未确认或提交就读 C");
    }
  }
};
}
