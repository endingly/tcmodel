#pragma once
#include "mma_tmem_peer.hpp"
#include "tcgen05_dual_bench.hpp"
namespace tcmodel::study {
struct Stream {
  std::vector<MmaRequest>  inputs;
  std::vector<MmaResponse> expected;
  std::size_t              sent{}, received{}, stop{no_cycle};
  MmaStatistics            start, end, all;
  void prepare(Shape s, unsigned client, unsigned chains, unsigned steps = 4) {
    // Both clients deliberately reuse external tags and chain IDs.
    for (unsigned step = 0; step < (chains ? steps : 2); ++step)
      for (unsigned chain = 0; chain < std::max(1u, chains); ++chain) {
        auto r     = request(s, 1 + client * 100 + step * 10 + chain);
        r.tag      = 55;
        r.steps    = chains ? steps : 1;
        r.step     = chains ? step : 0;
        r.chain_id = chain;
        if (r.step)
          r.c = expected[expected.size() - chains].d;
        expected.push_back(reference(r));
        if (r.step) {
          r.c.clear();
          expected[expected.size() - 1 - chains].d.clear();
        }
        inputs.push_back(std::move(r));
      }
  }
  void drain(bool held) {
    // Honor a stalled input and close every chain already started.
    stop = sent + held;
    if (inputs.front().steps > 1)
      stop = ((stop + inputs.size() - 1) / inputs.size()) * inputs.size();
  }
  std::uint64_t p99() const {
    std::vector<std::uint64_t> latency;
    for (auto i = start.retired; i < end.retired; ++i) {
      const auto& t = all.timings.at(i);
      latency.push_back(t.retired - t.accepted);
    }
    std::sort(latency.begin(), latency.end());
    return latency.at((99 * latency.size() - 1) / 100);
  }
};
struct PeerTraffic {
  TmemPeer&        peer;
  MemoryStatistics start, end;
};
inline void run(DualBench& b, std::array<Stream, 2>& streams, Shape shape, std::size_t measure,
                std::size_t shift, unsigned block, PeerTraffic* traffic = nullptr,
                std::size_t max_contexts = 6) {
  constexpr std::size_t warm      = 4;
  bool                  measuring = false, draining = false;
  for (std::size_t i = 0; i < 2; ++i)
    b.links[i].input.write(streams[i].inputs[0]);
  for (std::size_t cycle = 0;; ++cycle) {
    check(cycle < (measure + 48) * (shape.m * shape.n + 1024) + shift,
          "timeout waiting for retirement");
    for (unsigned i = 0; i < 2; ++i) {
      auto& l = b.links[i];
      l.valid.write(cycle >= i * shift && streams[i].sent < streams[i].stop);
      l.out_ready.write(!i || cycle % 128 >= block);
    }
    b.half(false);
    std::array<bool, 2> accepted{}, held{};
    for (unsigned i = 0; i < 2; ++i) {
      auto& l     = b.links[i];
      auto& s     = streams[i];
      accepted[i] = l.valid.read() && l.ready.read();
      held[i]     = l.valid.read() && !l.ready.read();
      if (l.out_valid.read()) {
        check(s.received < s.sent && l.output.read() == s.expected[s.received % s.expected.size()],
              "tag, data or client mismatch");
        if (l.out_ready.read())
          ++s.received;
      }
    }
    if (traffic)
      traffic->peer.step(!draining);
    b.half(true);
    for (unsigned i = 0; i < 2; ++i)
      if (accepted[i]) {
        auto& s = streams[i];
        ++s.sent;
        b.links[i].input.write(s.inputs[s.sent % s.inputs.size()]);
      }
    if (!measuring && streams[0].received >= warm && streams[1].received >= warm) {
      for (unsigned i = 0; i < 2; ++i)
        streams[i].start = b.dut.statistics(i);
      if (traffic)
        traffic->start = traffic->peer.partition.statistics();
      measuring = true;
    }
    if (measuring && !draining && std::all_of(streams.begin(), streams.end(), [&](auto& s) {
          return s.received >= s.start.retired + measure;
        })) {
      for (unsigned i = 0; i < 2; ++i) {
        streams[i].end = b.dut.statistics(i);
        streams[i].drain(held[i]);
      }
      if (traffic)
        traffic->end = traffic->peer.partition.statistics();
      draining = true;
    }
    if (draining && streams[0].received == streams[0].stop &&
        streams[1].received == streams[1].stop)
      break;
  }
  if (traffic) {
    for (auto& link : b.links)
      link.valid.write(false);
    auto& peer = traffic->peer;
    for (unsigned i = 0; !peer.partition.idle(); ++i) {
      check(i < 2048, "peer drain timeout");
      b.half(false);
      peer.step(false);
      b.half(true);
    }
    peer.finish();
  }
  b.drained();
  for (unsigned i = 0; i < 2; ++i) {
    auto& s           = streams[i];
    s.all             = b.dut.statistics(i);
    const auto& local = s.inputs.front().shape;
    auto        words = s.sent * local.m * local.n;
    conservation(s.all, s.sent, words, words);
    check(s.all.tmem_initialized_words == words / s.inputs.front().steps &&
              s.all.tmem_exported_words == s.all.tmem_initialized_words,
          "wrong chain boundary");
    check(s.all.peak_instructions <= 2 && s.all.peak_contexts <= max_contexts, "slot budget");
  }
}
}
