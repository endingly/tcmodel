#include <iostream>
#include <map>
#include "coop_bench.hpp"
#include "tcgen05_stream.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int argc, char** argv) {
  try {
    check(argc == 10,
          "tmem_private_study base|prefetch|segment|tags|queue|prefix|paired|forward|resident "
          "1rw|1r1w|ideal "
          "KiB N steps chains count auto|single none|reserve|load");
    const std::map<std::string, CoopSchedule> modes{
        {"base", CoopSchedule::baseline},    {"prefetch", CoopSchedule::prefetch},
        {"segment", CoopSchedule::segment},  {"queue", CoopSchedule::queue},
        {"prefix", CoopSchedule::prefix},    {"tags", CoopSchedule::tags},
        {"paired", CoopSchedule::paired},    {"forward", CoopSchedule::forward},
        {"resident", CoopSchedule::resident}};
    auto arg = [&](int i) {
      return std::stoul(argv[i]);
    };
    const std::string ports = argv[2], residency = argv[8], peer = argv[9];
    const auto        steps = arg(5), chains = arg(6), count = arg(7);
    Shape             shape{128, arg(4), 16};
    const auto        area = shape.m * shape.n;
    auto              cfg  = CooperativeConfig::legacy_b();
    cfg.schedule           = modes.at(argv[1]);
    cfg.contexts           = 9;
    cfg.stages             = 3;
    cfg.private_kib        = arg(3);
    cfg.single             = residency == "single";
    cfg.peer               = peer != "none";
    cfg.ideal              = ports == "ideal";
    cfg.ports              = ports == "1rw" ? BankPortMode::shared : BankPortMode::separate;
    const auto region      = tcgen05_columns(shape) * 512;
    check((cfg.ideal || ports == "1rw" || ports == "1r1w") && (cfg.single || residency == "auto") &&
              (!cfg.peer || peer == "reserve" || peer == "load") && steps && steps <= 16 &&
              chains && chains <= 2 &&
              (chains == 1 || (!cfg.single && steps > 1 &&
                               chains * region + (cfg.peer ? 16384 : 0) <= TmemGeometry::bytes)) &&
              count && count <= 128 && count % (steps * chains) == 0,
          "invalid parameters or nonresident chains");
    Stream s;
    s.prepare(shape, 0, steps > 1 ? chains : 0, steps);
    // Preserve intermediate FP32 results solely in the verification bench.
    std::vector<std::vector<Fp32Bits>> gold;
    for (auto r : s.inputs) {
      if (r.step)
        r.c = gold.at(gold.size() - chains);
      gold.push_back(reference(r).d);
    }
    std::vector<std::vector<bool>> seen;
    std::uint64_t                  checked = 0;
    cfg.observe_write                      = [&](const MemoryRequest& r) {
      const auto a     = TmemAddress::decode(static_cast<std::uint32_t>(r.address));
      const auto index = a.lane * shape.n + (a.column - r.allocation.base);
      const auto id    = r.instruction % gold.size();
      check(r.instruction < s.sent && r.step == s.inputs[id].step &&
                                     a.column - r.allocation.base < shape.n && gold[id].at(index) == r.value,
                                 "intermediate FP32 mismatch");
      while (seen.size() <= r.instruction)
        seen.emplace_back(area, false);
      auto& mask = seen.at(r.instruction);
      check(!mask.at(index), "duplicate D");
      mask[index] = true;
      ++checked;
    };
    CoopBench               b(cfg);
    std::optional<TmemPeer> other;
    if (cfg.peer)
      other.emplace(b.dut.peer_memory(), 0, peer == "load" ? 32 : 0, 32, 0, 8, 0, 2);
    CooperativeStatistics x, y;
    MemoryStatistics      start, end;
    bool                  drain = false;
    b.consuming.write(true);
    b.input.write(s.inputs.front());
    for (unsigned cycle = 0;; ++cycle) {
      check(cycle < (count + 32) * 10000, "retirement timeout");
      b.valid.write(s.sent < s.stop);
      b.half(false);
      const bool accept = b.valid.read() && b.ready.read(),
                 held   = b.valid.read() && !b.ready.read();
      if (b.returning.read()) {
        check(s.received < s.sent && b.output.read() == s.expected.at(s.received % s.inputs.size()),
              "response or final snapshot mismatch");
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
    const auto mma_end = b.dut.statistics().cycles;
    if (other) {
      b.valid.write(false);
      for (int i = 0; !other->partition.idle(); ++i) {
        check(i < 2048, "peer did not drain");
        b.half(false);
        other->step(false);
        b.half(true);
      }
      other->finish();
    }
    b.drained();
    const auto all      = b.dut.statistics();
    const auto words    = s.sent * area;
    const auto physical = shape.m / 32 * ((shape.n + 31) / 32 * 256 + 8 * shape.n);
    check(all.accepted == s.sent && all.retired == s.sent && y.retired - x.retired == count &&
              checked == words && all.confirmed == words && all.products == 16 * words &&
              all.smem_reads == physical * s.sent && all.delivered_words == 2 * words &&
              all.reads + all.local_reads == words && all.writes + all.local_writes == words &&
              all.local_reads == all.local_writes && !all.local_live && !all.pending_writes &&
              all.initialized == words / steps && all.exported == words / steps &&
              all.peak_ab <= cfg.smem_bytes && all.peak_tmem <= TmemGeometry::bytes &&
              all.local_peak * 4 <= cfg.private_kib * 1024 &&
              (!cfg.single || all.peak_tmem == region + (cfg.peer ? 16384 : 0)),
          "transaction conservation");
    if (cfg.schedule == CoopSchedule::resident)
      check(all.reads == words / steps && all.writes == words / steps, "resident traffic");
    for (const auto& t : all.timings)
      check(t.dp_count == area && t.last_write < t.all_acks && t.all_acks < t.retired,
            "completion order");
    std::cout
        << "mode,ports,kib,n,steps,chains,count,residency,peer,cycles,products,retired,smem,"
           "delivered,reads,writes,confirmed,local_reads,local_writes,local_conflicts,capacity_"
           "wait,chain_wait,dependency_wait,ring_wait,root_full,peer_reads,peer_writes,peer_max_"
           "read,peer_max_write,peer_gap,peak_tmem,peak_tags,local_peak,local_start,local_end,"
           "write_peak,write_start,write_end,drain_mma,drain_all,drain_steps,total_steps,total_"
           "reads,total_writes,total_local_reads,total_local_writes,verified\n";
    for (int i = 1; i < argc; ++i)
      std::cout << argv[i] << ',';
    auto delta = [&](auto field) {
      std::cout << y.*field - x.*field << ',';
    };
    for (auto field :
         {&CooperativeStatistics::cycles, &CooperativeStatistics::products,
          &CooperativeStatistics::retired, &CooperativeStatistics::smem_reads,
          &CooperativeStatistics::delivered_words, &CooperativeStatistics::reads,
          &CooperativeStatistics::writes, &CooperativeStatistics::confirmed,
          &CooperativeStatistics::local_reads, &CooperativeStatistics::local_writes,
          &CooperativeStatistics::local_conflicts, &CooperativeStatistics::capacity_wait,
          &CooperativeStatistics::chain_wait, &CooperativeStatistics::dependency_wait,
          &CooperativeStatistics::ring_wait, &CooperativeStatistics::root_full})
      delta(field);
    std::cout << (other ? end.client_reads[2] - start.client_reads[2] : 0) << ','
              << (other ? end.client_writes[2] - start.client_writes[2] : 0) << ','
              << (other ? other->longest[0] : 0) << ',' << (other ? other->longest[1] : 0) << ','
              << (other ? other->partition.statistics().client_max_gap[2] : 0) << ','
              << all.peak_tmem << ',' << all.peak_tags << ',' << all.local_peak << ','
              << x.local_live << ',' << y.local_live << ',' << all.peak_pending_writes << ','
              << x.pending_writes << ',' << y.pending_writes << ',' << mma_end - y.cycles << ','
              << all.cycles - y.cycles << ',' << s.sent - y.retired << ',' << s.sent << ','
              << all.reads << ',' << all.writes << ',' << all.local_reads << ',' << all.local_writes
              << ',' << checked << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
