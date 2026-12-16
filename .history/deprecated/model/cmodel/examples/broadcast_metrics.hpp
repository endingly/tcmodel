#pragma once
#include <charconv>
#include <sstream>
#include "coop_bench.hpp"

namespace tcmodel::study {
// A and B are decimal 64-bit DP masks. Multiple intervals may address distinct ports.
inline void configure_pauses(CooperativeConfig& cfg, std::string_view text) {
  if (text == "none")
    return;
  const char* p      = text.data();
  const auto  end    = p + text.size();
  auto        number = [&](auto& value, char separator) {
    const auto result = std::from_chars(p, end, value);
    check(result.ec == std::errc{}, "invalid pause value");
    p = result.ptr;
    if (separator)
      check(p != end && *p++ == separator, "expected pause separator");
  };
  while (true) {
    LeafPause pause;
    number(pause.a, ',');
    number(pause.b, ',');
    number(pause.period, ',');
    number(pause.length, ',');
    number(pause.phase, 0);
    cfg.leaf_pauses.push_back(pause);
    if (p == end)
      break;
    check(*p++ == ';', "expected pause delimiter");
  }
}
inline void pause_metrics(std::ostringstream& header, std::ostringstream& row,
                          const CooperativeStatistics& x, const CooperativeStatistics& y) {
  for (unsigned i = 0; i < 2; ++i) {
    const auto&       a      = x.trees[i];
    const auto&       b      = y.trees[i];
    const std::string prefix = i ? "b_" : "a_";
    auto              field  = [&](const char* k, auto n) {
      header << ',' << prefix << k;
      row << ',' << n;
    };
    field("paused", b.paused - a.paused);
    field("paused_valid", b.paused_valid - a.paused_valid);
    field("pair_wait", b.pair_wait - a.pair_wait);
    field("pair_split", b.pair_split - a.pair_split);
    field("input_wait", b.input_wait - a.input_wait);
    field("sent", b.delivered - a.delivered);
  }
}
inline BroadcastMode broadcast_mode(const std::string& name) {
  using M = BroadcastMode;
  for (auto [label, mode] : {std::pair{"base", M::baseline},
                             {"root_one", M::root_one},
                             {"edge_one", M::edge_one},
                             {"shallow", M::shallow},
                             {"elastic", M::elastic},
                             {"fixed", M::fixed},
                             {"folded", M::folded},
                             {"compact", M::compact},
                             {"retimed", M::retimed},
                             {"shared_leaf", M::shared_leaf},
                             {"direct_leaf", M::direct_leaf},
                             {"shared_tree", M::shared_tree}})
    if (name == label)
      return mode;
  throw std::invalid_argument("broadcast mode");
}
inline void shared_metrics(std::ostringstream& header, std::ostringstream& row,
                           const CooperativeStatistics& st) {
  header << ",physical_peak";
  row << ',' << st.peak_physical_broadcast;
  for (unsigned i = 0; i < 2; ++i) {
    const auto& t = st.trees[i];
    const auto& s = t.shared;
    check(2 * s.writes == t.enqueued[2] && s.writes == s.releases &&
              s.single + 2 * (s.same + s.different) == t.delivered && s.read_write <= s.writes &&
              s.read_write <= s.single + s.same && t.physical_leaf_cycles <= t.slot_cycles[3] &&
              2 * t.physical_leaf_cycles >= t.slot_cycles[3],
          "shared leaf accounting");
    auto field = [&](const char* name, auto n) {
      header << (i ? ",b_shared_" : ",a_shared_") << name;
      row << ',' << n;
    };
    field("peak", t.physical_leaf_peak);
    field("cycles", t.physical_leaf_cycles);
    field("writes", s.writes);
    field("releases", s.releases);
    field("single", s.single);
    field("same", s.same);
    field("different", s.different);
    field("read_write", s.read_write);
  }
}
inline void tree_metrics(std::ostringstream& header, std::ostringstream& row,
                         const CooperativeStatistics& st, BroadcastMode mode) {
  auto field = [&](const std::string& name, auto n) {
    header << ',' << name;
    row << ',' << n;
  };
  auto flips = [&](const std::string& prefix, const SharedLeafStats& s) {
    // Both readers can repeatedly go 1->2->1 on a single write and a later read.
    // Every full transition flips count parity, including both edges of that cycle.
    check(s.head_flips == 2 * s.writes && s.full_flips <= s.parity_flips &&
              s.parity_flips <= 4 * s.writes,
          "shared ring control accounting");
    field(prefix + "_full_flips", s.full_flips);
    field(prefix + "_head_flips", s.head_flips);
    field(prefix + "_parity_flips", s.parity_flips);
  };
  flips("a_leaf", st.trees[0].shared);
  flips("b_leaf", st.trees[1].shared);
  const auto& t = st.trees[1];
  const auto& b = t.branches;
  field("branch_physical_peak", t.physical_branch_peak);
  field("branch_physical_cycles", t.physical_branch_cycles);
  if (mode == BroadcastMode::shared_tree) {
    check(b.writes == t.injected && b.writes == b.releases && 2 * b.writes == t.enqueued[1] &&
              b.single + 2 * (b.same + b.different) == t.shared.writes &&
              b.read_write <= b.writes && b.read_write <= b.single + b.same &&
              t.physical_branch_cycles <= t.slot_cycles[2] &&
              2 * t.physical_branch_cycles >= t.slot_cycles[2] && t.physical_branch_peak <= 32 &&
              st.peak_physical_broadcast <= 608,
          "physical branch accounting");
  } else
    check(!b.writes && t.physical_branch_cycles == t.slot_cycles[2] &&
              t.physical_branch_peak == t.peak[2],
          "unshared branch storage");
  field("branch_writes", b.writes);
  field("branch_releases", b.releases);
  field("branch_single", b.single);
  field("branch_same", b.same);
  field("branch_different", b.different);
  field("branch_read_write", b.read_write);
  flips("branch", b);
}
inline void broadcast_metrics(std::ostringstream& header, std::ostringstream& row,
                              const CooperativeStatistics& st) {
  auto field = [&](const std::string& name, auto value) {
    header << ',' << name;
    row << ',' << value;
  };
  field("cycles_all", st.cycles);
  field("peak_broadcast", st.peak_broadcast);
  for (unsigned i = 0; i < 2; ++i) {
    auto& t = st.trees[i];
    check(!t.pending && t.targets == t.delivered && t.delivered == st.products / 16 &&
              t.injected * (i ? 4 : 2) == t.delivered && t.enqueued == t.retired &&
              t.enqueued[0] == t.injected,
          "broadcast copies or targets");
    const std::string prefix = i ? "b_" : "a_";
    field(prefix + "injected", t.injected);
    field(prefix + "delivered", t.delivered);
    field(prefix + "wait", t.input_wait);
    field(prefix + "freezes", t.freezes);
    field(prefix + "peak", t.peak_total);
    constexpr const char* names[]{"input", "root", "branch", "leaf", "dp"};
    for (unsigned j = 0; j < 5; ++j) {
      auto label = prefix + names[j];
      field(label + "_peak", t.peak[j]);
      field(label + "_cycles", t.slot_cycles[j]);
      if (j && j < 4) {
        field(label + "_copies", t.enqueued[j - 1]);
        field(label + "_blocked", t.blocked[j - 1]);
      }
    }
  }
}
}
