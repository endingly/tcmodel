#include <bit>
#include <iostream>
#include <tcmodel/cmodel/broadcast_network.hpp>
#include "../examples/broadcast_metrics.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int argc, char** argv) {
  try {
    check(argc == 3, "mode leaves");
    const auto mode   = broadcast_mode(argv[1]);
    using M           = BroadcastMode;
    const auto leaves = std::stoul(argv[2]);
    for (std::size_t n : {1, 3}) {
      bool invalid = false;
      try {
        BroadcastConfig{n, 2, 16, 1, 2, M::compact}.validate();
      } catch (const std::invalid_argument&) {
        invalid = true;
      }
      check(invalid, "invalid folded tree accepted");
    }
    sc_core::sc_signal<bool>                         clk, reset;
    PipelineChannel<OperandFlit>                     input("input");
    sc_core::sc_vector<PipelineChannel<OperandFlit>> outputs("outputs", leaves);
    BroadcastNetwork                                 tree("tree", {leaves, 2, 16, 1, 2, mode});
    tree.clk(clk);
    tree.reset(reset);
    tree.input(input);
    for (unsigned i = 0; i < leaves; ++i)
      tree.outputs[i](outputs[i]);
    auto tick = [&](bool clear = false) {
      reset.write(clear);
      clk.write(false);
      sc_core::sc_start(1, sc_core::SC_NS);
      clk.write(true);
      sc_core::sc_start(1, sc_core::SC_NS);
      auto st   = tree.statistics();
      auto live = tree.occupancy();
      for (unsigned k = 0; k < 3; ++k)
        check(st.enqueued[k] == st.retired[k] + live[k], "lost node copy");
      check(st.injected + st.forwarded == st.enqueued[0] + st.enqueued[1] + st.enqueued[2],
            "incorrect branch accounting");
    };
    tick(true);
    OperandFlit f;
    f.batch.lanes = f.count = 16;
    const unsigned full     = (1u << leaves) - 1;
    f.destinations          = full;
    for (unsigned i = 0; i < 24; ++i) {
      if (input.free())
        check(input.send(f), "preload");
      tick();
    }
    check(tree.statistics().input_wait && outputs[0].available(), "reset without pressure");
    tick(true);
    check(!tree.statistics().injected && !tree.statistics().delivered && !input.available(),
          "incomplete reset");
    for (auto& o : outputs)
      check(!o.available(), "output reset");
    std::array<std::deque<unsigned>, 4> expected;
    unsigned                            sent = 0, targets = 0, received = 0;
    const bool                          folded  = mode == M::compact || mode == M::folded;
    const unsigned                      latency = (leaves == 2 ? 2 : 3) - folded;
    for (unsigned cycle = 0; cycle < 600; ++cycle) {
      if (sent < 128 && input.free()) {
        f.batch.sequence = sent;
        f.values[0]      = sent;
        f.destinations   = sent < 32 ? full : 1 + (sent * 7) % full;
        targets += std::popcount(f.destinations);
        for (unsigned j = 0; j < leaves; ++j)
          if (f.destinations & (1u << j))
            expected[j].push_back(sent);
        check(input.send(f), "input credit");
        ++sent;
      }
      tick();
      if (cycle < latency)
        check(!outputs[0].available(), "bypass");
      if (cycle >= latency && cycle < latency + 10) {
        const bool valid = mode != M::shallow || (cycle - latency) % 2 == 0;
        check(outputs[0].available() == valid, "latency or initiation interval");
      }
      // With DP0 full and all masks set, folded siblings cannot get ahead.
      if (cycle == 23 && (folded || mode == M::retimed || mode == M::fixed))
        check(expected[0].front() == expected[1].front() - 2, "non-atomic multicast");
      for (unsigned j = 0; j < leaves; ++j) {
        if (!j && ((cycle >= 14 && cycle < 35) || (cycle >= 60 && cycle % 23 < 9)))
          continue;
        OperandFlit v;
        if (outputs[j].receive(v)) {
          auto& q = expected[j];
          check(!q.empty() && v.batch.sequence == q.front() && v.values[0] == q.front(),
                "tag or payload");
          ++received;
          q.pop_front();
        }
      }
    }
    auto st = tree.statistics();
    check(sent == 128 && st.injected == sent && st.delivered == targets && st.targets == received &&
              received == targets && st.retired == st.enqueued && st.input_wait && st.stalls &&
              (st.freezes > 0) == (mode == M::fixed),
          "drain or stall counters");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
