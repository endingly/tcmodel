#include <iostream>
#include <tcmodel/cmodel/tensor_memory.hpp>
#include "../examples/tcgen05_bench.hpp"
using namespace tcmodel;
using namespace tcmodel::study;
namespace {
void run(Bench& bench, const std::vector<MmaRequest>& requests,
         const std::vector<MmaResponse>& responses) {
  std::size_t sent = 0, retired = 0, reads = 0, writes = 0, held = 0;
  for (auto& r : requests) {
    writes += r.shape.m * r.shape.n;
    if (r.mode == AccumulatorMode::accumulate)
      reads += r.shape.m * r.shape.n;
  }
  bench.input.write(requests.front());
  for (std::size_t cycle = 0; retired < requests.size(); ++cycle) {
    check(cycle < 20000 + writes, "timeout");
    const bool ready = held == 5;
    auto       e     = bench.cycle(sent < requests.size(), ready, &responses.at(retired));
    if (!ready && bench.out_valid.read())
      ++held;
    if (e.accepted && ++sent < requests.size())
      bench.input.write(requests[sent]);
    if (e.retired) {
      ++retired;
      held = 0;
    }
  }
  auto st = bench.dut.statistics();
  conservation(st, requests.size(), reads, writes);
  check(st.response_stalls >= 4 * requests.size(), "missing backpressure");
  check(st.peak_contexts <= 7 && st.peak_instructions <= 7, "unbounded admission");
}
void shapes(Bench& bench) {
  for (auto shape :
       {Shape{16, 8, 16}, Shape{128, 12, 16}, Shape{128, 128, 32}, Shape{256, 16, 16}}) {
    bench.input.write(request(shape, 3));
    bench.half(false);
    check(!bench.ready.read(), "accepted invalid instruction shape");
  }
  std::vector<MmaRequest>  requests;
  std::vector<MmaResponse> results;
  for (unsigned n = 8; n <= 256; n += 8)
    for (auto m : {64u, 128u}) {
      auto r = request({m, n, 16}, m + 3 * n);
      r.tag  = n;
      if (n == 8) {
        r.a[0]     = 0x7c00;
        r.a[16]    = 0x7e01;
        r.b[0]     = 0;
        r.c.back() = 0xff800000;
      }
      requests.push_back(r);
      results.push_back(reference(r));
    }
  run(bench, requests, results);
  auto st = bench.dut.statistics();
  check(st.peak_tmem_bytes == TmemGeometry::bytes && st.instruction_tmem_wait, "TMEM capacity");
  check(st.tmem_initialized_words == st.tmem_reads && st.tmem_exported_words == st.tmem_writes,
        "snapshots");
}
void chain(Bench& bench) {
  const Shape s{64, 40, 16};
  auto        first  = request(s, 22, AccumulatorMode::overwrite);
  auto        second = request(s, 23);
  auto        last   = request(s, 24);
  auto        other  = request({128, 8, 16}, 22);
  for (auto* p : {&first, &second, &last}) {
    p->steps    = 3;
    p->chain_id = 5;
  }
  second.step = 1;
  last.step   = 2;
  second.c    = reference(first).d;
  last.c      = reference(second).d;
  auto d      = reference(last);
  second.c.clear();
  last.c.clear();
  run(bench, {first, other, second, last}, {{s, {}, 22}, reference(other), {s, {}, 23}, d});
  auto st = bench.dut.statistics();
  check(st.tmem_chain_wait && st.tmem_initialized_words == other.c.size() &&
            st.tmem_exported_words == other.c.size() + s.m * s.n,
        "resident chain");
  check(st.peak_tmem_bytes == 96 * 512, "chain must reuse its allocation");
}
void reset(Bench& bench) {
  auto r = request({128, 256, 16}, 1);
  bench.input.write(r);
  for (unsigned i = 0; i < 200; ++i)
    bench.cycle(i == 0, false, nullptr);
  auto st = bench.dut.statistics();
  check(st.tmem_writes > 0 && st.retired == 0, "reset during writeback");
  bench.flush();
  check(!bench.dut.statistics().tmem_allocated_bytes, "reset allocation");
  auto small = request({64, 8, 16}, 2);
  run(bench, {small}, {reference(small)});
  st = bench.dut.statistics();
  check(st.peak_tmem_bytes == 32 * 512 && st.a_read_words == 512 && st.b_read_words == 512,
        "small shape");
}
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 2, "expected test mode");
    std::string mode   = argv[1];
    auto        config = MmaPipelineConfig::tcgen05_fp16();
    check(config.shared.capacity == 256 * 1024 && config.shared.bank.banks == 32 &&
              config.shared.read_bandwidth == 32 &&
              MmaPipelineConfig::fp16_root9().shared.capacity == 64 * 1024,
          "SMEM capacity or unrelated profile changed");
    if (mode == "chain")
      config.tcgen05_lane = 16;
    Bench bench(config);
    for (auto& partition : bench.dut.tensor_memory().partitions) {
      const auto& p = partition.ports[0];
      check(p.reads.capacity() == 32 && p.read_results.capacity() == 32 &&
                p.writes.capacity() == 32 && p.write_results.capacity() == 32,
            "FIFO budget");
    }
    if (mode == "shapes")
      shapes(bench);
    else if (mode == "chain")
      chain(bench);
    else if (mode == "reset")
      reset(bench);
    else
      throw std::invalid_argument("unknown test");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
