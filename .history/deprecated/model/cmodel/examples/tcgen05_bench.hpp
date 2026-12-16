#pragma once
#include <bit>
#include <random>
#include <stdexcept>
#include <tcmodel/cmodel/mma_pipeline.hpp>

namespace tcmodel::study {
inline void check(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}
inline MmaRequest request(Shape s, unsigned seed,
                          AccumulatorMode mode = AccumulatorMode::accumulate) {
  MmaRequest r;
  r.shape = s;
  r.mode  = mode;
  std::mt19937 gen(seed);
  auto         fp16 = [&]() {
    return static_cast<Fp16Bits>((gen() & 0x8000) | (gen() % 0x4800));
  };
  r.a.resize(s.m * s.k);
  r.b.resize(s.k * s.n);
  std::generate(r.a.begin(), r.a.end(), fp16);
  std::generate(r.b.begin(), r.b.end(), fp16);
  if (mode == AccumulatorMode::accumulate) {
    r.c.resize(s.m * s.n);
    for (auto& value : r.c)
      value = std::bit_cast<Fp32Bits>(float(int(gen() % 65537) - 32768) / 8192);
  }
  r.tag = seed;
  return r;
}
inline MmaResponse reference(const MmaRequest& r) {
  return {r.shape, evaluate_tcgen05_fp16(r.a, r.b, r.c, r.shape, r.mode).structural, r.tag};
}
struct Bench {
  sc_core::sc_signal<bool>        clk, reset, valid, ready, out_valid, out_ready;
  sc_core::sc_signal<MmaRequest>  input;
  sc_core::sc_signal<MmaResponse> output;
  MmaPipeline                     dut;
  explicit Bench(const MmaPipelineConfig& config) : dut("pipeline", config) {
    dut.clk(clk);
    dut.reset(reset);
    dut.in_valid(valid);
    dut.in_ready(ready);
    dut.out_valid(out_valid);
    dut.out_ready(out_ready);
    dut.input(input);
    dut.output(output);
    flush();
  }
  void half(bool high) {
    clk.write(high);
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void flush() {
    valid.write(false);
    reset.write(true);
    half(false);
    half(true);
    reset.write(false);
  }
  struct Event {
    bool accepted, retired;
  };
  Event cycle(bool sending, bool consuming, const MmaResponse* expected) {
    valid.write(sending);
    out_ready.write(consuming);
    half(false);
    if (out_valid.read())
      check(expected && output.read() == *expected, "D, shape or tag mismatch");
    Event e{sending && ready.read(), consuming && out_valid.read()};
    half(true);
    return e;
  }
};
inline void conservation(const MmaStatistics& st, std::size_t count, std::size_t reads,
                         std::size_t writes) {
  check(st.retired == count && st.accepted == count && st.timings.size() == count,
        "instruction accounting");
  check(st.instruction_tiles * 128 == writes && st.useful_products == 16 * writes, "DP accounting");
  check(st.tmem_reads == reads && st.tmem_writes == writes && st.bounded.tag_acks == writes,
        "TMEM accounting");
  for (std::size_t i = 0; i < 4; ++i)
    check(st.partition_reads[i] == reads / 4 && st.partition_writes[i] == writes / 4,
          "partition imbalance");
  check(!st.tmem_allocated_bytes, "TMEM leak");
  for (auto& t : st.timings)
    check(
        t.accepted < t.first_issue && t.first_issue < t.compute_done && t.compute_done < t.retired,
        "timing order");
}
}
