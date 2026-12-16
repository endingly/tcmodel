#include <iostream>
#include "../examples/tcgen05_dual_bench.hpp"
using namespace tcmodel;
using namespace tcmodel::study;
namespace {
void ports() {
  auto c      = dual_config(BankPortMode::separate).tmem;
  c.mma_width = 4;
  sc_core::sc_signal<bool> clk, reset;
  TensorMemory             m("tmem", c, 2, 128, true, true);
  m.clk(clk);
  m.reset(reset);
  auto edge = [&]() {
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
  };
  reset.write(true);
  edge();
  reset.write(false);
  auto&                         p = m.partitions[0];
  std::array<TmemAllocation, 2> h{};
  std::array<unsigned, 2>       rd{}, wr{};
  for (unsigned i = 0; i < 2; ++i) {
    auto& port = p.ports[i];
    check(port.reads.capacity() == 32 && port.writes.capacity() == 32 &&
              port.read_results.capacity() == 32 && port.write_results.capacity() == 32,
          "port budget");
    h[i] = m.allocate(32, i);
    for (unsigned k = 0; k < 16; ++k) {
      auto addr = TmemAddress{i * 16 + k, h[i].base};
      check(port.reads.send({k, addr.encode(), 0, h[i]}) &&
                port.writes.send({k, addr.encode(), k + 100 * i + 1, h[i]}),
            "request rejected");
    }
  }
  for (unsigned n = 0; n < 24; ++n) {
    auto prev = p.statistics();
    edge();
    auto now = p.statistics();
    for (unsigned i = 0; i < 2; ++i) {
      auto& port = p.ports[i];
      if (n < 4)
        check(port.reads.free() == 20 + 4 * n && port.writes.free() == 20 + 4 * n,
              "client ingress");
      check(now.client_reads[i] - prev.client_reads[i] <= 4 &&
                now.client_writes[i] - prev.client_writes[i] <= 4,
            "bank grant width");
      check(port.read_results.available() <= 4 && port.write_results.available() <= 4,
            "client egress");
      MemoryResponse r;
      while (port.read_results.receive(r)) {
        check(r.tag < 16 && r.value == 0 && !(rd[i] & (1U << r.tag)), "wrong read response");
        rd[i] |= 1U << r.tag;
      }
      while (port.write_results.receive(r)) {
        check(r.tag < 16 && !r.address && !r.value && !(wr[i] & (1U << r.tag)),
              "write acknowledgment not tag-only");
        wr[i] |= 1U << r.tag;
      }
    }
  }
  for (unsigned i = 0; i < 2; ++i) {
    check(rd[i] == 65535 && wr[i] == 65535 && p.idle(), "lost response");
    auto d = m.snapshot(h[i], {16 * i, 0, 16, 1});
    for (unsigned k = 0; k < 16; ++k)
      check(d[k] == k + 100 * i + 1, "wrong client data");
    m.release(h[i]);
  }
}
void reset_pair() {
  DualBench b(dual_config(BankPortMode::shared), TmemSharing::dynamic);
  for (auto duration : {64u, 240u, 250u}) {
    for (unsigned i = 0; i < 2; ++i) {
      auto& l    = b.links[i];
      auto  r    = request({64, 8, 16}, 10 + i);
      r.steps    = 2;
      r.chain_id = r.tag = 3;
      l.input.write(r);
      l.valid.write(true);
      l.out_ready.write(false);
    }
    for (unsigned n = 0; n < duration; ++n) {
      b.half(false);
      for (unsigned i = 0; i < 2; ++i)
        if (n < 2)
          check(b.links[i].valid.read() && b.links[i].ready.read() ? n == i : n != i,
                "grant order");
      b.half(true);
      if (n < 2)
        b.links[n].valid.write(false);
    }
    for (unsigned i = 0; i < 2; ++i) {
      const auto s = b.dut.statistics(i);
      check(s.accepted == 1 && s.retired == 0 && s.tmem_writes, "no work to reset");
      if (duration > 64)
        check(s.response_stalls && b.links[i].output.read().d.empty(), "chain response not held");
    }
    b.flush();
    b.drained();
    for (unsigned i = 0; i < 2; ++i)
      check(!b.dut.statistics(i).accepted && !b.dut.statistics(i).peak_tmem_bytes, "stale state");
  }
}
void swizzled(MmaPipelineConfig& c) {
  c.smem_operands         = MmaPipelineConfig::SmemOperands{{{SmemMajor::k, SmemSwizzle::sw64}},
                                                            {{SmemMajor::mn, SmemSwizzle::sw128}}};
  c.reorder_b             = true;
  c.shared.read_bandwidth = 16;
}
void prefetch_test(bool smem) {
  auto c        = dual_config(BankPortMode::separate);
  c.prefetch_ab = 3;
  if (smem)
    swizzled(c);
  const Shape shape{128, 136, 16};
  c.shared.capacity = 2 * 2 * c.resident_bytes(shape);  // 两侧各双驻留
  DualBench                  b(c, TmemSharing::capped);
  auto&                      l = b.links[0];
  std::array<MmaRequest, 2>  in{request(shape, 703), request(shape, 704)};
  std::array<MmaResponse, 2> out{reference(in[0]), reference(in[1])};
  for (unsigned pass = 0; pass < 3; ++pass) {
    unsigned sent = 0, received = 0;
    for (unsigned cycle = 0; cycle < 10000 && received < 2; ++cycle) {
      // Present the second input on the first response cycle. A launch one
      // cycle before allocation exercises a partially filled prefetch panel.
      bool valid = sent == 0 || (sent == 1 && (pass == 2 || received || l.out_valid.read()));
      if (valid)
        l.input.write(in[sent]);
      l.valid.write(valid);
      l.out_ready.write(true);
      b.half(false);
      if (valid && l.ready.read())
        ++sent;
      if (l.out_valid.read()) {
        check(l.output.read() == out[received], "late prefetch changed D");
        ++received;
      }
      b.half(true);
      if (pass == 0 && received == 1) {
        b.half(false);
        b.half(true);
        check(b.dut.statistics(0).prefetch_started == 1, "reset missed prefetch");
        break;
      }
    }
    if (pass) {
      auto s = b.dut.statistics(0);
      check(received == 2 && sent == 2 && s.prefetch_started == 1 && s.prefetch_hits == 3 &&
                s.prefetch_words == 384 && s.peak_storage.shared == b.dut.smem_bytes_per_client(),
            "prefetch budget");
      if (pass == 1)
        check(s.prefetch_lead == 1 && s.prefetch_wait, "late prefetch did not stall");
      check(s.a_read_words == 2 * shape.m * shape.n && s.b_read_words == s.a_read_words,
            "repeated read");
      conservation(s, 2, s.a_read_words, s.b_read_words);
    }
    b.flush();
    b.drained();
    check(!b.dut.statistics(0).prefetch_started, "stale prefetch");
  }
}
void mixed_residency(bool smem) {
  auto config        = dual_config(BankPortMode::shared);
  config.pack_m64    = true;
  config.prefetch_ab = 1;
  if (smem)
    swizzled(config);
  DualBench                               bench(config, TmemSharing::capped);
  std::array<std::vector<MmaRequest>, 2>  in;
  std::array<std::vector<MmaResponse>, 2> out;
  const Shape                             half{64, 256, 16};
  for (unsigned i = 0; i < 2; ++i) {
    for (unsigned step = 0; step < 2; ++step)
      for (unsigned chain = 0; chain < 2; ++chain) {
        auto r     = request(half, 17 * i + 3 * step + chain,
                         step ? AccumulatorMode::accumulate : AccumulatorMode::overwrite);
        r.tag      = 5;
        r.chain_id = chain;
        r.step     = step;
        r.steps    = 2;
        if (step)
          r.c = out[i][chain].d;
        out[i].push_back(reference(r));
        if (step) {
          r.c.clear();
          out[i][chain].d.clear();
        }
        in[i].push_back(std::move(r));
      }
    for (auto s : {Shape{128, 136, 16}, Shape{128, 136, 16}, Shape{64, 8, 16}}) {
      auto r = request(s, 10 + i + in[i].size());
      r.tag  = 5;
      in[i].push_back(r);
      out[i].push_back(reference(r));
    }
  }
  std::array<unsigned, 2> sent{}, received{};
  for (unsigned cycle = 0; cycle < 60000 && received[0] + received[1] < 14; ++cycle) {
    for (unsigned i = 0; i < 2; ++i) {
      auto& l = bench.links[i];
      if (sent[i] < 7)
        l.input.write(in[i][sent[i]]);
      l.valid.write(sent[i] < 7);
      l.out_ready.write((cycle + i * 13) % 53 > 17);
    }
    bench.half(false);
    for (unsigned i = 0; i < 2; ++i) {
      auto& l = bench.links[i];
      if (l.valid.read() && l.ready.read())
        ++sent[i];
      if (l.out_valid.read()) {
        check(l.output.read() == out[i].at(received[i]), "mixed chain mismatch");
        if (l.out_ready.read())
          ++received[i];
      }
    }
    bench.half(true);
  }
  unsigned high = 0;
  for (unsigned i = 0; i < 2; ++i) {
    const auto s     = bench.dut.statistics(i);
    const auto words = 4 * 64 * 256 + 2 * 128 * 136 + 64 * 8;
    conservation(s, 7, words - 2 * 64 * 256, words);
    check(s.peak_tmem_bytes == 128 * 1024 && s.low_allocations + s.high_allocations == 3,
          "half quota");
    high += s.high_allocations;
  }
  check(high >= 2 && bench.dut.tensor_memory(0).peak_bytes() == TmemGeometry::bytes,
        "half overlap");
  bench.drained();
}
void capacity() {
  DualBench                  b(dual_config(BankPortMode::separate), TmemSharing::dynamic);
  std::array<unsigned, 2>    sent{}, done{};
  std::array<MmaResponse, 2> expected;
  for (unsigned i = 0; i < 2; ++i) {
    auto r      = request({64, 136, 16}, i + 1);
    r.tag       = 0;
    expected[i] = reference(r);
    b.links[i].input.write(r);
    b.links[i].out_ready.write(true);
  }
  for (unsigned cycle = 0; done[0] + done[1] < 8; ++cycle) {
    check(cycle < 20000, "allocation starvation");
    for (unsigned i = 0; i < 2; ++i)
      b.links[i].valid.write(sent[i] < 4 && cycle >= i * 2);
    b.half(false);
    unsigned grants = 0;
    for (unsigned i = 0; i < 2; ++i) {
      auto& l = b.links[i];
      if (l.valid.read() && l.ready.read()) {
        ++grants;
        if (sent[0] == 2 && sent[1] == 0)
          check(i == 1, "last region not round-robin");
        ++sent[i];
      }
      if (l.out_valid.read()) {
        check(l.output.read() == expected[i], "last region client mixup");
        ++done[i];
      }
    }
    check(grants <= 1, "simultaneous new allocations");
    b.half(true);
    if (cycle == 1)
      check(b.dut.tensor_memory(0).allocated_bytes() == TmemGeometry::bytes,
            "missing initial occupancy");
  }
  b.drained();
  for (unsigned i = 0; i < 2; ++i) {
    auto st = b.dut.statistics(i);
    conservation(st, 4, 4 * 64 * 136, 4 * 64 * 136);
    check(i ? st.column_capacity_wait > 0 : st.column_arb_wait > 0, "missing column contention");
  }
}
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 2, "test mode required");
    std::string mode = argv[1];
    if (mode == "ports")
      ports();
    else if (mode == "reset")
      reset_pair();
    else if (mode == "prefetch" || mode == "smem_prefetch")
      prefetch_test(mode == "smem_prefetch");
    else if (mode == "mixed" || mode == "smem_mixed")
      mixed_residency(mode == "smem_mixed");
    else if (mode == "capacity")
      capacity();
    else
      throw std::invalid_argument("unknown mode");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
