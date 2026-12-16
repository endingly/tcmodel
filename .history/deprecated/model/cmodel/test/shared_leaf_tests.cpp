#include <iostream>
#include <random>
#include <tcmodel/cmodel/broadcast_network.hpp>
#include "../src/shared_leaf.hpp"

using namespace tcmodel;
namespace {
void check(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}
OperandFlit make_flit(unsigned seq, unsigned leaves) {
  OperandFlit f;
  f.batch.sequence = seq;
  f.batch.lanes    = 16;
  f.offset         = seq % 4;
  f.count          = 16 - f.offset;
  f.destinations   = (1u << leaves) - 1;
  for (unsigned k = 0; k < 16; ++k)
    f.values[k] = seq * 17 + k;
  return f;
}
bool same(const OperandFlit& a, const OperandFlit& b) {
  return a.batch.sequence == b.batch.sequence && a.values == b.values && a.offset == b.offset &&
         a.count == b.count && a.destinations == b.destinations;
}
// All 18 pointer/count states and eight combinations of parent valid and child ready.
void transitions(bool direct) {
  for (unsigned wrap = 0; wrap < 2; ++wrap)
    for (unsigned left = 0; left <= 2; ++left)
      for (unsigned right = 0; right <= 2; ++right)
        for (unsigned mask = 0; mask < 8; ++mask) {
          detail::SharedLeaf                     q(direct);
          std::array<std::deque<OperandFlit>, 2> ref;
          auto step = [&](unsigned seq, bool offer, bool l, bool r) {
            const auto f    = make_flit(seq, 2);
            const bool room = ref[0].size() < 2 && ref[1].size() < 2;
            check(q.writable() == room, "beginning credit");
            std::array<bool, 2> pop{l && !ref[0].empty(), r && !ref[1].empty()};
            for (unsigned j = 0; j < 2; ++j) {
              if (pop[j]) {
                check(same(q.front(j), ref[j].front()), "stale shared read");
                ref[j].pop_front();
              }
              if (offer && room)
                ref[j].push_back(f);
            }
            q.advance(offer && room ? &f : nullptr, pop);
            for (unsigned j = 0; j < 2; ++j) {
              check(q.unread(j) == ref[j].size(), "count");
              if (!ref[j].empty())
                check(same(q.front(j), ref[j].front()), "overwritten unread slot");
            }
            check(q.occupied() == std::max(ref[0].size(), ref[1].size()), "live slots");
          };
          if (wrap) {
            step(8, true, false, false);
            step(9, false, true, true);
          }
          step(10, true, false, false);
          step(11, true, false, false);
          step(12, false, left < 2, right < 2);
          step(13, false, !left, !right);
          check(q.index(0) == (wrap ^ (left & 1)) && q.index(1) == (wrap ^ (right & 1)),
                "ring index");
          step(14, mask & 4, mask & 1, mask & 2);
          step(15, false, true, true);
          step(16, false, true, true);
          check(!q.occupied(), "release");
        }
}

struct Rig {
  BroadcastNetwork                                 tree;
  PipelineChannel<OperandFlit>                     input;
  sc_core::sc_vector<PipelineChannel<OperandFlit>> outputs;
  Rig(const std::string& name, BroadcastMode mode, unsigned n, sc_core::sc_signal<bool>& clk,
      sc_core::sc_signal<bool>& reset)
      : tree(name.c_str(), {n, 2, 16, 1, 2, mode}),
        input((name + "_in").c_str()),
        outputs((name + "_out").c_str(), n) {
    tree.clk(clk);
    tree.reset(reset);
    tree.input(input);
    for (unsigned j = 0; j < n; ++j)
      tree.outputs[j](outputs[j]);
  }
};
void compare(unsigned n, bool sparse, BroadcastMode mode) {
  sc_core::sc_signal<bool> clk, reset;
  Rig                      base("base", BroadcastMode::baseline, n, clk, reset);
  Rig                      shared("shared", mode, n, clk, reset);
  auto                     edge = [&](bool clear) {
    reset.write(clear);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
  };
  edge(true);
  if (sparse) {
    sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
    auto f         = make_flit(1, n);
    f.destinations = 1;
    check(shared.input.send(f), "sparse input");
    try {
      edge(false);
    } catch (const sc_core::sc_report& e) {
      check(std::string(e.get_msg()).find("shared leaves require full multicast") !=
                std::string::npos,
            "unrelated fatal");
      return;
    }
    throw std::runtime_error("accepted sparse mask");
  }
  std::mt19937            random(971 + n);
  unsigned                seq = 0;
  std::array<unsigned, 4> received{};
  for (unsigned t = 0; t < 12000; ++t) {
    bool clear = t == 64 || t == 1611;
    if (!clear && t < 11900 && (t < 500 || random() % 5) && base.input.free()) {
      auto f = make_flit(seq++, n);
      check(base.input.send(f) && shared.input.send(f), "upstream ready");
    }
    edge(clear);
    if (clear) {
      seq      = 0;
      received = {};
    }
    auto a = base.tree.statistics(), b = shared.tree.statistics();
    check(base.input.available() == shared.input.available() &&
              base.input.free() == shared.input.free() &&
              base.tree.occupancy() == shared.tree.occupancy(),
          "registered occupancy");
    check(a.injected == b.injected && a.forwarded == b.forwarded && a.delivered == b.delivered &&
              a.stalls == b.stalls && a.input_wait == b.input_wait && a.pair_wait == b.pair_wait &&
              a.pair_split == b.pair_split && a.blocked == b.blocked && a.enqueued == b.enqueued &&
              a.retired == b.retired && a.peak_occupancy == b.peak_occupancy,
          "tree events");
    auto& s = b.shared;
    check(s.writes == s.releases + shared.tree.physical_leaves() && 2 * s.writes == b.enqueued[2] &&
              s.single + 2 * (s.same + s.different) == b.delivered,
          "physical conservation");
    if (mode == BroadcastMode::shared_tree && n == 4) {
      auto& r = b.branches;
      check(r.writes == r.releases + shared.tree.physical_branches() &&
                r.writes * 2 == b.enqueued[1] &&
                r.single + 2 * (r.same + r.different) == s.writes && r.head_flips == s.writes &&
                shared.tree.physical_branches() <= 2,
            "branch conservation");
      if (clear)
        check(!r.writes && !r.head_flips && !shared.tree.physical_branches(), "branch reset");
    } else
      check(shared.tree.physical_branches() == a.enqueued[1] - a.retired[1] && !b.branches.writes,
            "branch occupancy");
    if (clear)
      check(!s.writes && !s.read_write && !shared.tree.physical_leaves(), "reset");
    for (unsigned j = 0; j < n; ++j) {
      auto& x = base.outputs[j];
      auto& y = shared.outputs[j];
      check(x.available() == y.available(), "output valid");
      for (unsigned k = 0; k < x.available(); ++k)
        check(same(x.peek_at(k), y.peek_at(k)) && same(x.peek_at(k), make_flit(received[j] + k, n)),
              "output order or payload");
      bool take = t < 64 ? j != 0 : t < 500 ? (t / 7 + j) % 2 : t >= 11900 || random() % 4;
      if (take && x.available()) {
        OperandFlit u, v;
        check(x.receive(u) && y.receive(v) && same(u, v), "output handshake");
        ++received[j];
      }
    }
  }
  const auto s = shared.tree.statistics().shared;
  check(s.single && s.same && s.different && s.read_write && s.writes == s.releases,
        "missing coverage");
  if (mode == BroadcastMode::shared_tree && n == 4) {
    auto r = shared.tree.statistics().branches;
    check(r.single && r.same && r.different && r.read_write && r.writes == r.releases,
          "missing branch coverage");
  }
  for (unsigned j = 0; j < n; ++j)
    check(received[j] == seq, "drain");
}
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 3 || argc == 4, "expected leaves, pattern and optional direct mode");
    transitions(false);
    transitions(true);
    auto mode = BroadcastMode::shared_leaf;
    if (argc == 4) {
      const std::string arg = argv[3];
      check(arg == "shared_tree" || arg == "direct_leaf", "invalid mode");
      mode = arg == "shared_tree" ? BroadcastMode::shared_tree : BroadcastMode::direct_leaf;
    }
    compare(std::stoul(argv[1]), std::string(argv[2]) == "sparse", mode);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
