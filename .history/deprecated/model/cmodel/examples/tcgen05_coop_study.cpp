#include <iostream>
#include "coop_bench.hpp"
#include "tcgen05_stream.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int argc, char** argv) {
  try {
    check(argc == 13,
          "tcgen05_coop_study eight|split reuse|plain 1r1w|1rw M N steps chains count contexts "
          "stages none|reserve|load smem_KiB");
    const std::string topology = argv[1], feed = argv[2], port = argv[3], peer = argv[11];
    auto              arg = [&](int i) {
      return std::stoul(argv[i]);
    };
    Shape      shape{arg(4), arg(5), 16};
    const auto steps = arg(6), chains = arg(7), count = arg(8);
    check((topology == "eight" || topology == "split") && (feed == "reuse" || feed == "plain") &&
              (port == "1rw" || port == "1r1w") &&
              (peer == "none" || peer == "reserve" || peer == "load") && is_tcgen05_fp16(shape) &&
              steps && steps <= 16 && chains && chains <= 2 && (steps > 1 || chains == 1) &&
              count && count <= 128 && count % (steps * chains) == 0 &&
              (arg(12) == 256 || arg(12) == 228),
          "invalid arguments");
    const auto region = tcgen05_columns(shape) * (shape.m == 64 ? 256 : 512);
    check(steps == 1 || chains * region + (peer == "none" ? 0 : 16384) <= TmemGeometry::bytes,
          "chains cannot co-reside");
    // Historical eight vs split sweep uses whole-command dependencies.
    auto cfg       = CooperativeConfig::legacy_b();
    cfg.split      = topology == "split";
    cfg.reuse      = feed == "reuse";
    cfg.peer       = peer != "none";
    cfg.ports      = port == "1rw" ? BankPortMode::shared : BankPortMode::separate;
    cfg.smem_bytes = arg(12) * 1024;
    cfg.contexts   = arg(9);
    cfg.stages     = arg(10);
    cfg.schedule   = CoopSchedule::baseline;
    CoopBench               b(cfg);
    std::optional<TmemPeer> other;
    if (cfg.peer)
      other.emplace(b.dut.peer_memory(), 0, peer == "load" ? 32 : 0, 32, 0, 8, 0, 2);
    Stream s;
    s.prepare(shape, 0, steps > 1 ? chains : 0, steps);
    CooperativeStatistics x, y;
    MemoryStatistics      start, end;
    bool                  drain = false;
    b.consuming.write(true);
    b.input.write(s.inputs.front());
    for (unsigned cycle = 0;; ++cycle) {
      check(cycle < (count + 48) * (shape.m * shape.n + 4096), "instruction timeout");
      b.valid.write(s.sent < s.stop);
      b.half(false);
      const bool accept = b.valid.read() && b.ready.read();
      const bool held   = b.valid.read() && !b.ready.read();
      if (b.returning.read()) {
        check(s.received < s.sent && b.output.read() == s.expected.at(s.received % s.inputs.size()),
              "tag, shape or D mismatch");
        ++s.received;
      }
      if (other)
        other->step(!drain);
      b.half(true);
      if (accept) {
        ++s.sent;
        b.input.write(s.inputs.at(s.sent % s.inputs.size()));
      }
      if (!x.retired && s.received == 4) {
        x = b.dut.statistics();
        if (other)
          start = other->partition.statistics();
      }
      if (!drain && s.received == count + 4) {
        y = b.dut.statistics();
        if (other)
          end = other->partition.statistics();
        s.drain(held);
        drain = true;
      }
      if (drain && s.received == s.stop)
        break;
    }
    if (other) {
      b.valid.write(false);
      for (int i = 0; !other->partition.idle(); ++i) {
        check(i < 2048, "peer not idle");
        b.half(false);
        other->step(false);
        b.half(true);
      }
      other->finish();
    }
    b.drained();
    const auto all      = b.dut.statistics();
    const auto words    = s.sent * shape.m * shape.n;
    const auto physical = cfg.reuse ? shape.m / 32 * ((shape.n + 31) / 32 * 256 + 8 * shape.n)
                                    : 2 * shape.m * shape.n;
    check(all.accepted == s.sent && all.retired == s.sent && y.retired - x.retired == count &&
              all.products == words * 16 && all.panels * 64 == words &&
              all.delivered_words == words * 2 && all.smem_reads == physical * s.sent &&
              all.reads == words && all.writes == words && all.confirmed == words &&
              all.initialized == words / steps && all.exported == words / steps &&
              all.peak_slots <= 2 && all.peak_tmem <= TmemGeometry::bytes &&
              all.peak_ab <= cfg.smem_bytes && all.peak_stages <= cfg.stages,
          "transaction or capacity accounting");
    for (unsigned i = 0; i < 4; ++i)
      check(all.partition_reads[i] == words / 4 && all.partition_writes[i] == words / 4,
            "partition imbalance");
    const auto &a = all.timings.at(0), &z = all.timings.at(1);
    const auto  first  = std::max(a.first_issue, z.first_issue),
               last    = std::min(a.last_issue, z.last_issue);
    const auto overlap = first <= last ? last - first + 1 : 0;
    if (steps == 1) {
      const auto slots =
          std::min<std::size_t>(2, (TmemGeometry::bytes - (cfg.peer ? 16384 : 0)) / region);
      check(all.peak_slots == slots && all.peak_tmem == slots * region + (cfg.peer ? 16384 : 0),
            "resident lease count");
    }
    std::vector<std::uint64_t> latency;
    for (auto j = x.retired; j < y.retired; ++j) {
      const auto& t = all.timings.at(j);
      check(t.accepted < t.first_issue && t.first_issue <= t.last_issue &&
                t.last_issue < t.last_write && t.last_write < t.all_acks &&
                t.all_acks < t.retired && t.dp_count == shape.m * shape.n,
            "instruction order");
      latency.push_back(t.retired - t.accepted);
    }
    std::sort(latency.begin(), latency.end());
    std::cout
        << "topology,feed,ports,m,n,steps,chains,count,contexts,stages,peer,smem_kib,begin,"
           "end,products,retired,"
           "smem_reads,delivered,reads,writes,confirmed,capacity_wait,chain_wait,root_full,"
           "peak_ab,peak_tmem,"
           "peak_stages,peak_slots,p99,peer_reads,peer_writes,first0,last0,first1,last1,overlap";
    for (int i = 0; i < 4; ++i)
      std::cout << ",p" << i << "_reads,p" << i << "_writes,p" << i << "_wait";
    for (int i = 0; i < 8; ++i)
      std::cout << ",products" << i;
    std::cout << '\n';
    for (int i = 1; i < argc; ++i)
      std::cout << argv[i] << ',';
    std::cout << x.cycles << ',' << y.cycles << ',' << y.products - x.products << ','
              << y.retired - x.retired << ',' << y.smem_reads - x.smem_reads << ','
              << y.delivered_words - x.delivered_words << ',' << y.reads - x.reads << ','
              << y.writes - x.writes << ',' << y.confirmed - x.confirmed << ','
              << y.capacity_wait - x.capacity_wait << ',' << y.chain_wait - x.chain_wait << ','
              << y.root_full - x.root_full << ',' << all.peak_ab << ',' << all.peak_tmem << ','
              << all.peak_stages << ',' << all.peak_slots << ','
              << latency.at((99 * latency.size() - 1) / 100) << ','
              << (other ? end.client_reads[2] - start.client_reads[2] : 0) << ','
              << (other ? end.client_writes[2] - start.client_writes[2] : 0) << ',' << a.first_issue
              << ',' << a.last_issue << ',' << z.first_issue << ',' << z.last_issue << ','
              << overlap;
    for (int i = 0; i < 4; ++i)
      std::cout << ',' << y.partition_reads[i] - x.partition_reads[i] << ','
                << y.partition_writes[i] - x.partition_writes[i] << ','
                << y.partition_wait[i] - x.partition_wait[i];
    for (int i = 0; i < 8; ++i)
      std::cout << ',' << y.worker_products[i] - x.worker_products[i];
    std::cout << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
