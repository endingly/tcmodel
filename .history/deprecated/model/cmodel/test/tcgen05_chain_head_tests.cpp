#include <iostream>
#include "../examples/coop_bench.hpp"

using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int, char**) {
  try {
    CooperativeConfig cfg;
    cfg.single     = true;
    cfg.head_tiles = 3;
    CoopBench b(cfg);
    auto      head = request({64, 40, 16}, 65);
    auto      next = request({128, 136, 16}, 66, AccumulatorMode::overwrite);
    next.tag       = head.tag;
    auto first = reference(head), second = reference(next);
    // A stable, held head can be staged, but cannot issue or own a lease.
    auto block = [&](bool reset) {
      b.valid.write(true);
      b.consuming.write(false);
      b.input.write(head);
      b.half(false);
      check(b.ready.read(), "first head blocked");
      b.half(true);
      b.input.write(next);
      for (int cycle = 0; cycle < 220; ++cycle) {
        b.half(false);
        check(!b.ready.read(), "second head accepted before output handshake");
        if (b.returning.read())
          check(b.output.read() == first, "held snapshot changed");
        b.half(true);
      }
      auto st = b.dut.statistics();
      check(st.accepted == 1 && st.retired == 0 && st.output_wait && st.products == 64 * 40 * 16 &&
                st.peak_slots == 2 && st.peak_tmem == 64 * 256 && st.smem_reads == 1664 + 3 * 512,
            "staged traffic or capacity");
      if (reset) {
        b.flush();
        b.drained();
        check(!b.dut.statistics().smem_reads && !b.dut.statistics().peak_slots, "staging reset");
        return;
      }
      b.consuming.write(true);
      b.half(false);
      check(b.returning.read() && b.output.read() == first && !b.ready.read(), "first retirement");
      b.half(true);
      b.half(false);
      check(b.ready.read(), "staged handshake");
      b.half(true);
      b.valid.write(false);
      for (int cycle = 0;; ++cycle) {
        check(cycle < 2000, "drain timeout");
        b.half(false);
        const bool done = b.returning.read();
        if (done)
          check(b.output.read() == second, "mixed overwrite after reuse");
        b.half(true);
        if (done)
          break;
      }
      b.drained();
      st = b.dut.statistics();
      check(st.retired == 2 && st.reads == 64 * 40 && st.writes == 64 * 40 + 128 * 136 &&
                st.confirmed == st.writes && st.smem_reads == 1664 + 4 * 2368 &&
                st.timings[1].staged_blocks == 3 &&
                st.phases[1].first_loaded < st.timings[0].retired &&
                st.timings[1].accepted > st.timings[0].retired &&
                st.timings[1].first_dispatch > st.timings[1].accepted,
            "preload accounting");
    };
    block(true);
    block(false);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
