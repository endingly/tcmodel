#include <iostream>
#include "../examples/tcgen05_dual_bench.hpp"
using namespace tcmodel;
using namespace tcmodel::study;
namespace {
constexpr Shape shape{128, 256, 16};
constexpr auto  words = 128 * 256;
void exercise(DualBench& b, bool abort, bool chain) {
  std::array<std::array<MmaRequest, 3>, 2>  requests;
  std::array<std::array<MmaResponse, 3>, 2> expected;
  for (unsigned i = 0; i < 2; ++i) {
    for (unsigned k = 0; k < 3; ++k) {
      auto& r = requests[i][k];
      r       = request(shape, 100 * i + 7 * k + int(abort),
                  k == unsigned(!chain) ? AccumulatorMode::overwrite : AccumulatorMode::accumulate);
      r.tag   = 5;
      if (chain) {
        r.chain_id = 22;
        r.step     = k;
        r.steps    = 3;
        if (k)
          r.c = expected[i][k - 1].d;
      }
      expected[i][k] = reference(r);
      if (chain && k) {
        r.c.clear();
        expected[i][k - 1].d.clear();
      }
    }
    b.links[i].input.write(requests[i][0]);
  }
  std::array<unsigned, 2> sent{}, retired{};
  constexpr unsigned      release = 4600;
  for (unsigned t = 0; retired[0] + retired[1] < 6; ++t) {
    check(t < 24000, "no progress");
    for (unsigned i = 0; i < 2; ++i) {
      auto& l = b.links[i];
      l.valid.write(sent[i] < 3);
      l.out_ready.write(t >= release && (t + i * 7) % 37 >= 5);
    }
    b.half(false);
    std::array<bool, 2> accept{};
    for (unsigned i = 0; i < 2; ++i) {
      auto& l   = b.links[i];
      accept[i] = l.valid.read() && l.ready.read();
      if (l.out_valid.read()) {
        check(l.output.read() == expected[i].at(retired[i]), "stale or misrouted snapshot");
        if (l.out_ready.read())
          ++retired[i];
      }
    }
    b.half(true);
    for (unsigned i = 0; i < 2; ++i)
      if (accept[i] && ++sent[i] < 3)
        b.links[i].input.write(requests[i][sent[i]]);
    if (t == release - 1) {
      for (unsigned i = 0; i < 2; ++i) {
        auto s = b.dut.statistics(i);
        check(!s.retired && s.response_stalls && s.peak_instructions == 2 &&
                  s.tmem_allocated_bytes == words * 4,
              "did not hold D");
        if (chain) {
          check(s.accepted == 2 && s.useful_products > words * 16 && !s.tmem_exported_words,
                "chain failed to overlap");
        } else {
          check(s.accepted == 1 && s.instruction_tiles > 256 && s.useful_products == words * 16 &&
                    s.tmem_reads == words && s.tmem_writes == words &&
                    s.tmem_initialized_words == words,
                "early DP or C/D access");
        }
      }
      if (abort) {
        b.flush();
        b.drained();
        for (unsigned i = 0; i < 2; ++i)
          check(!b.dut.statistics(i).instruction_tiles, "stale staged command");
        return;
      }
    }
  }
  b.drained();
  for (unsigned i = 0; i < 2; ++i) {
    auto s = b.dut.statistics(i);
    conservation(s, 3, 2 * words, 3 * words);
    check(s.tmem_exported_words == (chain ? 1 : 3) * words && s.peak_tmem_bytes == 4 * words,
          "snapshot count");
    check(s.a_read_words == 3 * words && s.b_read_words == 3 * words, "duplicate A/B reads");
    for (unsigned k = 1; k < 3; ++k) {
      const auto& x = s.timings[k - 1];
      const auto& y = s.timings[k];
      if (chain)
        check(y.handoff && x.first_segment < y.accepted && y.accepted < x.retired,
              "missing handoff");
      else
        check(y.staged_blocks && y.first_dispatch < y.accepted && x.retired < y.accepted &&
                  y.accepted < y.first_issue,
              "binding before handshake");
    }
  }
  b.flush();
}
}
int sc_main(int, char**) {
  try {
    auto c           = dual_config(BankPortMode::separate);
    c.early_schedule = c.segment_chain = c.trace_switches = true;
    c.shared.capacity = 2 * 2 * c.resident_bytes(shape);  // 两侧各双驻留
    DualBench b(c, TmemSharing::capped);
    for (bool chain : {false, true}) {
      exercise(b, true, chain);
      exercise(b, false, chain);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
