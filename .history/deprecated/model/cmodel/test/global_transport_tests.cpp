#include <iostream>
#include "../examples/ab_capacity.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

namespace {
void interrupt(CoopBench& b, unsigned phase) {
  auto r     = request({64, 56, 16}, 37);
  r.a_source = OperandSource::copy_to_tmem;
  b.input.write(r);
  b.valid.write(true);
  b.consuming.write(false);
  for (unsigned t = 0;; ++t) {
    check(t < 5000, "reset phase not reached");
    b.half(false);
    bool fire = b.ready.read() && b.valid.read();
    b.half(true);
    if (fire)
      b.valid.write(false);
    auto s = b.dut.statistics().transport;
    if ((phase == 0 && s.ab > s.ab_ack) || (phase == 1 && s.dma_writes > s.c_ack) ||
        (phase == 2 && s.dma_reads > s.d) || (phase == 3 && s.d > s.d_ack) ||
        (phase == 4 && b.returning.read()))
      break;
  }
  b.flush();
  b.drained();
  auto x = b.dut.statistics();
  check(!x.accepted && !x.transport.busy && !x.transport.peak_gather && !x.transport.dma_reads,
        "DMA survived reset");
}
void run(CoopBench& b, TransportConfig config) {
  std::vector<MmaRequest>  inputs;
  std::vector<MmaResponse> results;
  std::uint64_t            ab = 0, c = 0, d = 0;
  auto                     append = [&](Shape s, std::string_view src, bool overwrite) {
    if (!overwrite)
      c += s.m * s.n;
    d += s.m * s.n;
    ab += 8 * (s.m + s.n) * src.size();
    for (unsigned i = 0; i < src.size(); ++i) {
      auto r  = request(s, 17 + inputs.size(),
                       !i && overwrite ? AccumulatorMode::overwrite : AccumulatorMode::accumulate);
      r.tag   = 42;
      r.steps = src.size();
      r.step  = i;
      r.a_source = src[i] == 's' ? OperandSource::smem : OperandSource::copy_to_tmem;
      if (i)
        r.c = results.back().d;
      auto ref = reference(r);
      if (i) {
        results.back().d.clear();
        r.c.clear();
      }
      results.push_back(std::move(ref));
      inputs.push_back(std::move(r));
    }
  };
  append({64, 24, 16}, "s", false);
  append({64, 56, 16}, "c", true);
  append({128, 24, 16}, "scsc", true);
  append({64, 8, 16}, "css", false);
  if (config.outstanding > 1) {
    append({128, 256, 16}, "c", false);
    append({128, 256, 16}, "s", true);
  }
  unsigned      in = 0, out = 0, held = 0;
  std::uint64_t grants = 0;
  for (unsigned t = 0; out < results.size(); ++t) {
    check(t < 90000, "transport deadlock");
    b.valid.write(in < inputs.size());
    if (in < inputs.size())
      b.input.write(inputs[in]);
    b.consuming.write(held >= 47 && t % 29 > 9);
    b.half(false);
    bool fire = b.ready.read() && b.valid.read();
    if (b.returning.read()) {
      check(out < in && b.output.read() == results.at(out), "exported data or tag");
      if (b.consuming.read())
        ++out;
      else
        ++held;
    } else
      check(held == 0 || held >= 47, "lost held response");
    b.half(true);
    if (fire)
      ++in;
    auto        x   = b.dut.statistics();
    const auto& io  = x.transport;
    auto        sum = x.smem_reads + io.smem_writes;
    check(sum - grants <= 32 && io.ab_ack <= io.smem_writes && io.smem_writes <= io.ab &&
              io.c_ack <= io.dma_writes && io.dma_writes <= io.c && io.d_ack <= io.d &&
              io.d <= io.dma_reads,
          "word conservation");
    grants = sum;
  }
  b.drained();
  auto        x  = b.dut.statistics();
  const auto& io = x.transport;
  check(x.retired == inputs.size() && x.output_wait == held && io.ab_ack == ab && io.c_ack == c &&
            io.d_ack == d && io.busy * config.bytes == 4 * (ab + c + d) &&
            io.peak == config.outstanding && io.peak_gather <= 8 && io.full && io.export_wait,
        "transfer accounting");
  if (config.outstanding > 1)
    check(x.timings.back().staged_at < x.timings.back().accepted, "missing overlapped prefetch");
}
}
int sc_main(int argc, char** argv) {
  try {
    CooperativeConfig cfg;
    check(argc == 2 && configure_stripes(cfg, argv[1]), "mode");
    cfg.stages     = 2;
    cfg.head_tiles = 2;
    cfg.tmem_a     = true;
    cfg.ab.slow    = true;
    cfg.pause_leaf = true;
    cfg.transport  = cfg.fanout == FanoutMode::fixed
                         ? TransportConfig{TransportMode::full, 32, 80, 1}
                         : TransportConfig{TransportMode::full, 128, 16, 12};
    CoopBench b(cfg);
    if (cfg.transport.outstanding > 1)
      for (unsigned i = 0; i < 5; ++i)
        interrupt(b, i);
    run(b, cfg.transport);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
