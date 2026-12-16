#include <iostream>
#include <source_location>
#include "../src/reserved_fanout.hpp"

using namespace tcmodel;
namespace {
void check(bool ok, std::source_location where = std::source_location::current()) {
  if (!ok)
    throw std::logic_error("multicast credit/latency/order " + std::to_string(where.line()));
}
struct Fixture {
  OperandTreeStats             stats;
  PipelineChannel<OperandFlit> input{sc_core::sc_gen_unique_name("root")};
  detail::ReservedFanout       tree;
  unsigned                     leaves, latency, depth;
  Fixture(unsigned n, bool small)
      : tree(input, stats, n, small),
        leaves(n),
        latency(n == 2 ? 2 : 3),
        depth(latency + 2 - unsigned(small)) {}
  void run(bool stagger, unsigned count, bool drain) {
    std::vector<unsigned> read(leaves);
    std::vector<unsigned> due;
    unsigned              sent = 0;
    for (unsigned t = 0; t < 500; ++t) {
      const auto minimum    = *std::min_element(read.begin(), read.end());
      const bool can_launch = sent > due.size() && due.size() - minimum < depth;
      if (can_launch)
        due.push_back(t + latency + 1);
      if (sent < count && input.free()) {
        OperandFlit f;
        f.count = f.batch.lanes = 16;
        f.batch.sequence        = sent;
        f.destinations          = (1U << leaves) - 1;
        for (unsigned i = 0; i < 16; ++i)
          f.values[i] = static_cast<Fp16Bits>(sent * 16 + i);
        check(input.send(f));
        ++sent;
      }
      // Alternate process order, including cycles with full credit.
      if (t % 2)
        tree.advance(false);
      for (unsigned i = 0; i < leaves; ++i) {
        auto&      tap     = tree.tap(i);
        const bool visible = read[i] < due.size() && due[read[i]] <= t;
        check(bool(tap.available()) == visible);
        if (!visible)
          continue;
        check(tap.peek().batch.sequence == read[i]);
        if (stagger && (t < latency + 2 + i || (t > 16 && (t + i) % 13 < i + 1)))
          continue;
        OperandFlit f;
        check(tap.receive(f) && f.batch.sequence == read[i]);
        check(!tap.available() && !tap.receive(f));
        for (unsigned k = 0; k < 16; ++k)
          check(f.values[k] == read[i] * 16 + k);
        ++read[i];
      }
      if (!(t % 2))
        tree.advance(false);
      sc_core::sc_start(1, sc_core::SC_NS);
      check(stats.injected == due.size());
      if (!drain && t == latency + 2) {
        check(tree.live() && tree.in_flight());
        tree.advance(true);
        sc_core::sc_start(1, sc_core::SC_NS);
        stats = {};
        check(!tree.pending_reads() && !tree.in_flight() && !input.available());
        return;
      }
      if (*std::min_element(read.begin(), read.end()) == count) {
        check(stats.delivered == leaves * count && stats.land_releases == count &&
              !tree.in_flight() && !tree.pending_reads() && stats.land_credit == depth);
        if (!stagger)
          check(t == count + latency + 1 + (depth == latency + 1 ? (count - 1) / depth : 0));
        else
          check(stats.land_reads[leaves - 1] && stats.input_wait && stats.land_rw);
        stats = {};
        return;
      }
    }
    throw std::logic_error("multicast drain timeout");
  }
};
}
int sc_main(int, char**) {
  try {
    Fixture a(2, false), b(4, false), small_a(2, true), small_b(4, true);
    for (auto* x : {&a, &b, &small_a, &small_b}) {
      x->run(true, 80, false);
      x->run(false, 80, true);
      x->run(true, 80, true);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
