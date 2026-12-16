#include <iostream>
#include "../examples/coop_bench.hpp"
#include "../examples/mma_tmem_peer.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int argc, char** argv) {
  try {
    check(argc == 3, "KiB gap");
    auto cfg   = CooperativeConfig::legacy_b();
    cfg.single = cfg.peer = true;
    cfg.contexts          = 9;
    cfg.stages            = 3;
    cfg.private_kib       = std::stoul(argv[1]);
    cfg.schedule          = cfg.private_kib >= 128 ? CoopSchedule::resident : CoopSchedule::forward;
    cfg.ports             = BankPortMode::shared;
    const auto gap        = std::stoul(argv[2]);
    CoopBench  b(cfg);
    auto       run = [&](bool interrupt) {
      const Shape              shape = interrupt ? Shape{128, 128, 16} : Shape{64, 40, 16};
      std::vector<MmaRequest>  inputs;
      std::vector<MmaResponse> gold;
      for (unsigned chain = 0; chain < 2; ++chain)
        for (unsigned i = 0; i < 4; ++i) {
          auto r =
              request(shape, 27 + chain * 4 + i,
                      (!chain && !i) ? AccumulatorMode::overwrite : AccumulatorMode::accumulate);
          r.tag      = 12;
          r.chain_id = 0;
          r.step     = i;
          r.steps    = 4;
          if (i)
            r.c = gold.back().d;
          auto e = reference(r);
          if (i) {
            r.c.clear();
            gold.back().d.clear();
          }
          inputs.push_back(std::move(r));
          gold.push_back(std::move(e));
        }
      TmemPeer other(b.dut.peer_memory(), 0, 32, 32, 0, 8, 0, 2);
      unsigned sent = 0, done = 0;
      bool     held = false;
      for (unsigned cycle = 0; done < inputs.size() || !other.partition.idle(); ++cycle) {
        check(cycle < 20000, "late successor or drain deadlock");
        const bool delayed =
            !interrupt && sent % 4 == 1 && (sent == 1 ? cycle <= gap : done < sent);
        b.valid.write(sent < inputs.size() && !delayed);
        if (sent < inputs.size())
          b.input.write(inputs[sent]);
        b.consuming.write(!interrupt && cycle % 39 >= 19);
        b.half(false);
        if (b.valid.read() && b.ready.read())
          ++sent;
        if (held)
          check(b.returning.read(), "output dropped");
        held = b.returning.read() && !b.consuming.read();
        if (b.returning.read()) {
          check(done < sent && b.output.read() == gold[done],
                      "stale result after reset/reallocation");
          if (!held)
            ++done;
        }
        other.step(done < inputs.size());
        b.half(true);
        if (interrupt && cycle == 85) {
          check(b.dut.statistics().local_writes > 0, "no local traffic before reset");
          return;
        }
      }
      other.finish();
      b.drained();
      const auto st   = b.dut.statistics();
      const auto size = shape.m * shape.n;
      check(st.retired == 8 && st.accepted == 8 && st.confirmed == size * 8 && !st.local_live &&
                      !st.pending_writes && st.local_reads == st.local_writes &&
                      st.writes + st.local_writes == size * 8 && st.reads + st.local_reads == size * 7 &&
                      st.local_peak * 4 <= cfg.private_kib * 1024 && st.output_wait,
                  "mixed chain accounting");
    };
    run(true);
    b.flush();
    b.drained();
    check(!b.dut.statistics().local_live && !b.dut.statistics().local_writes, "private reset");
    run(false);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
