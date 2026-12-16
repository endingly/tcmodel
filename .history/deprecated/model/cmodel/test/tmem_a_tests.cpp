#include <iostream>
#include "../examples/ab_capacity.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

namespace {
void interrupt(CoopBench& b, OperandSource source) {
  auto r     = request({128, 256, 16}, 29);
  r.a_source = source;
  b.input.write(r);
  b.valid.write(true);
  b.consuming.write(false);
  for (unsigned i = 0; i < 48; ++i) {
    b.half(false);
    const bool fire = b.valid.read() && b.ready.read();
    b.half(true);
    if (fire)
      b.valid.write(false);
  }
  auto x = b.dut.statistics();
  check(x.accepted == 1 && !x.retired, "reset missed request");
  if (source == OperandSource::copy_to_tmem)
    check(x.tmem_a.writes && !x.tmem_a.reads && x.tmem_a.acks < 1024, "no producer fence");
  else
    check(x.tmem_a.reads && x.tmem_a.reads > x.tmem_a.returns, "no live operand reads");
  b.flush();
  b.drained();
  auto y = b.dut.statistics();
  check(!y.tmem_a.reservations && !y.tmem_a.returns && !y.tmem_a.acks && !y.accepted,
        "stale TMEM A state");
}
void run(CoopBench& b) {
  std::vector<MmaRequest>  commands;
  std::vector<MmaResponse> expected;
  std::uint64_t            reads = 0, writes = 0;
  auto                     append = [&](Shape shape, std::string_view order) {
    for (unsigned i = 0; i < order.size(); ++i) {
      auto r = request(
          shape, static_cast<unsigned>(commands.size() + 11),
          (!i && commands.size() % 2) ? AccumulatorMode::overwrite : AccumulatorMode::accumulate);
      r.a_source = order[i] == 's'   ? OperandSource::smem
                                       : order[i] == 't' ? OperandSource::tmem
                                                         : OperandSource::copy_to_tmem;
      r.tag      = 99;
      r.chain_id = 2;
      r.steps    = order.size();
      r.step     = i;
      if (i)
        r.c = expected.back().d;
      if (order[i] != 's')
        reads += shape.m * 8 * ((shape.n + 31) / 32);
      if (order[i] == 'c')
        writes += shape.m * 8;
      auto ref = reference(r);
      if (i) {
        expected.back().d.clear();
        r.c.clear();
      }
      expected.push_back(std::move(ref));
      commands.push_back(std::move(r));
    }
  };
  append({64, 256, 16}, "t");
  append({128, 256, 16}, "t");
  append({64, 8, 16}, "t");
  append({128, 8, 16}, "t");
  append({64, 56, 16}, "stcttstc");
  append({128, 24, 16}, "ctsctst");
  append({64, 40, 16}, "s");
  append({128, 72, 16}, "c");
  unsigned in = 0, out = 0, paused = 0;
  for (unsigned t = 0; out < expected.size(); ++t) {
    check(t < 50000, "mixed source deadlock");
    if (in < commands.size())
      b.input.write(commands[in]);
    b.valid.write(in < commands.size());
    b.consuming.write(t % 37 >= 17 && (out != 0 || paused >= 24));
    b.half(false);
    bool accept = b.ready.read() && b.valid.read();
    if (b.returning.read()) {
      check(out < in && b.output.read() == expected.at(out), "mixed FP32, shape or tag");
      if (b.consuming.read())
        ++out;
      else
        ++paused;
    }
    b.half(true);
    if (accept)
      ++in;
  }
  b.drained();
  auto        x = b.dut.statistics();
  const auto& a = x.tmem_a;
  check(x.timings[0].retired < x.timings[1].accepted &&
            x.timings[1].staged_at < x.timings[1].accepted,
        "fragmented allocation or head staging");
  check(x.accepted == commands.size() && x.retired == x.accepted && x.output_wait == paused &&
            x.peak_tmem <= TmemGeometry::bytes && a.reads == reads && a.returns == reads &&
            a.writes == writes && a.acks == writes && a.reordered && a.producer_wait &&
            a.peak_rows == 4 && x.ab.local.peak_bank_writes <= 1 && !x.ab.live_stages &&
            !x.ab.live_bindings && !x.ab.live_copies && !x.ab.pending,
        "mixed accounting");
  for (unsigned i = 1; i < commands.size(); ++i)
    if (commands[i].step)
      for (unsigned j = 0; j < 32 && x.phases[i].tile_dispatch[j]; ++j)
        check(x.phases[i - 1].tile_acks[j] < x.phases[i].tile_dispatch[j], "C/D dependency bypass");
}
}
int sc_main(int argc, char** argv) {
  try {
    CooperativeConfig c;
    check(argc == 2 && configure_stripes(c, argv[1]), "unknown feed");
    c.tmem_a     = true;
    c.stages     = 2;
    c.head_tiles = 2;
    c.ab.slow    = true;
    c.pause_leaf = true;
    CoopBench b(c);
    interrupt(b, OperandSource::copy_to_tmem);
    interrupt(b, OperandSource::tmem);
    run(b);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
