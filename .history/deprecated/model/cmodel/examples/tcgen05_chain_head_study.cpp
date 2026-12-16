#include <fstream>
#include <iostream>
#include <numeric>
#include "ab_capacity.hpp"
#include "ab_metrics.hpp"
#include "broadcast_metrics.hpp"
#include "coop_bench.hpp"
#include "tcgen05_stream.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int argc, char** argv) {
  try {
    const bool ab        = argc == 17 || argc == 20 || argc == 23;
    const bool capacity  = argc == 13 || argc == 14;
    const bool multileaf = argc == 12 || capacity;
    const bool broadcast = argc == 11 || multileaf;
    check(
        broadcast || argc == 8 || argc == 9 || ab,
        "tcgen05_chain_head_study M N steps count auto|single none|reserve|fixed|load head_tiles "
        "[events.csv | broadcast pause_mask trace [a,b,period,length,phase;... "
        "[blocks,a_slots,b_panels,requests,a_lines,b_lines "
        "[direct|gated|parallel|serial|ringN|poolN|global|partition|columns|masked|issue8|issue16|"
        "reserved|reserved8|reserved_global|credit_minus1|"
        "whole|pair|first|announce|[a|f<B>,<L>,<F>:][stc-pattern-or-r/"
        "]bfirst|local|cast[_fixed]]]] | "
        "placement "
        "delivery depth banks ports stages "
        "a_slots slow trace [local_map "
        "local_port policy [age_bits registered request_lines]]]");
    const Shape       shape{std::stoul(argv[1]), std::stoul(argv[2]), 16};
    const auto        steps = std::stoul(argv[3]), count = std::stoul(argv[4]);
    const std::string residence = argv[5], peer = argv[6];
    check(is_tcgen05_fp16(shape) && steps && steps <= 16 && count && count <= 128 &&
              count % steps == 0 && (residence == "auto" || residence == "single") &&
              (peer == "none" || peer == "reserve" || peer == "fixed" || peer == "load"),
          "invalid input");
    // Preserve historical command lines, including partially specified A/B studies.
    auto cfg = broadcast ? CooperativeConfig{} : CooperativeConfig::legacy_b();
    if (broadcast) {
      if (std::string_view(argv[8]) != "mainline")
        cfg.broadcast = broadcast_mode(argv[8]);
      const std::string mask = argv[9];
      check(mask.size() == 1 && mask[0] >= '0' && mask[0] <= '3', "pause mask");
      cfg.trace_broadcast = true;
      cfg.ab.slow         = (mask[0] - '0') & 1;
      cfg.pause_leaf      = (mask[0] - '0') & 2;
      if (multileaf)
        configure_pauses(cfg, argv[11]);
    }
    check(!cfg.split && cfg.reuse && cfg.ports == BankPortMode::separate && cfg.contexts == 9 &&
              cfg.stages == 3 && cfg.schedule == CoopSchedule::segment && !cfg.single &&
              !cfg.ideal && !cfg.private_kib && !cfg.head_tiles,
          "B default changed");
    cfg.head_tiles = std::stoul(argv[7]);
    if (capacity)
      configure_capacity(cfg, argv[12]);
    std::string_view pattern;
    if (argc == 14) {
      std::string_view mode = argv[13];
      if (auto token = mode.find(':'); token != mode.npos) {
        std::istringstream params(std::string{mode.substr(0, token)});
        char               kind, comma, comma2;
        auto&              io = cfg.transport;
        check((params >> kind >> io.bytes >> comma >> io.latency >> comma2 >> io.outstanding) &&
                  params.peek() == EOF && (kind == 'a' || kind == 'f') && comma == ',' &&
                  comma2 == ',',
              "invalid transport");
        io.mode = kind == 'a' ? TransportMode::operands : TransportMode::full;
        mode.remove_prefix(token + 1);
      }
      if (auto split = mode.find('/'); split != mode.npos) {
        pattern = mode.substr(0, split);
        if (pattern == "r") {
          cfg.hold_a = true;
          pattern    = "s";
        }
        check(!pattern.empty() && pattern.find_first_not_of("stc") == pattern.npos,
              "invalid SS/TS pattern");
        mode.remove_prefix(split + 1);
        cfg.tmem_a = true;
      }
      if (mode.substr(0, 4) == "ring" || mode.substr(0, 4) == "pool") {
        cfg.ab.b_return  = BReturn::parallel;
        cfg.ab.b_dynamic = mode.substr(0, 4) == "pool";
        auto [ptr, err] =
            std::from_chars(mode.data() + 4, mode.data() + mode.size(), cfg.ab.b_bank_rows);
        check(err == std::errc{} && ptr == mode.data() + mode.size() && cfg.ab.b_bank_rows,
              "invalid B bank size");
      } else if (mode == "parallel")
        cfg.ab.b_return = BReturn::parallel;
      else if (mode == "serial")
        cfg.ab.b_return = BReturn::serial;
      else if (!configure_phase(cfg, mode) && !configure_issue(cfg, mode) &&
               !configure_fanout(cfg, mode) && !configure_stripes(cfg, mode)) {
        check(mode == "direct" || mode == "gated", "invalid B return mode");
        cfg.ab.b_return = mode == "direct" ? BReturn::direct : BReturn::gated;
      }
    }
    cfg.peer        = peer != "none";
    cfg.single      = residence == "single";
    cfg.trace_issue = true;
    if (ab)
      configure_ab(cfg, argv);
    if (argc >= 20)
      configure_local_a(cfg.ab, argv);
    if (argc == 23) {
      auto number = [](const std::string& text, unsigned maximum) {
        check(!text.empty() && text.find_first_not_of("0123456789") == std::string::npos,
              "expected unsigned integer");
        auto value = std::stoul(text);
        check(value <= maximum, "operand argument out of range");
        return static_cast<unsigned>(value);
      };
      cfg.ab.local.registers = true;
      cfg.ab.age_bits        = number(argv[20], 8);
      cfg.ab.grant_register  = number(argv[21], 1);
      cfg.ab.request_lines   = number(argv[22], 16);
    }
    check(cfg.transport.mode != TransportMode::full || pattern.find('t') == pattern.npos,
          "full transport requires externally transferred A");
    CoopBench               b(cfg);
    std::optional<TmemPeer> other;
    if (cfg.peer)
      other.emplace(b.dut.peer_memory(), 0,
                    peer == "load"    ? 32
                    : peer == "fixed" ? 16
                                      : 0,
                    32, 0, 8, 0, 2);
    Stream s;
    s.prepare(shape, 0, steps > 1 ? 1 : 0, steps);
    if (cfg.tmem_a) {
      check(s.inputs.size() % pattern.size() == 0, "source period must divide stream");
      for (std::size_t i = 0; i < s.inputs.size(); ++i) {
        char source          = pattern[i % pattern.size()];
        s.inputs[i].a_source = source == 't'   ? OperandSource::tmem
                               : source == 'c' ? OperandSource::copy_to_tmem
                                               : OperandSource::smem;
      }
    }
    CooperativeStatistics        x, y;
    MemoryStatistics             start, end;
    std::array<std::uint64_t, 2> sent_start{}, sent_window{};
    bool                         drain = false;
    b.consuming.write(true);
    b.input.write(s.inputs.front());
    // Bound even one credit with no overlap. Charge C and D on every step
    // for this watchdog only. The model transfers them at chain boundaries.
    const auto& io_cfg = cfg.transport;
    const auto  sectors =
        (shape.m + shape.n) / 4 + (io_cfg.mode == TransportMode::full ? shape.m * shape.n / 16 : 0);
    const auto transport_bound = io_cfg.mode == TransportMode::resident
                                     ? 0
                                     : sectors * (io_cfg.latency + 128 / io_cfg.bytes + 1);
    const auto limit           = (count + 40) * (10000 + transport_bound);
    for (std::uint64_t cycle = 0;; ++cycle) {
      check(cycle < limit, "retirement timeout");
      b.valid.write(s.sent < s.stop);
      b.half(false);
      const bool accept = b.valid.read() && b.ready.read(),
                 held   = b.valid.read() && !b.ready.read();
      if (b.returning.read()) {
        check(s.received < s.sent && b.output.read() == s.expected.at(s.received % s.inputs.size()),
              "tag/shape/FP32 mismatch");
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
        if (other) {
          start = other->partition.statistics();
          for (unsigned d = 0; d < 2; ++d)
            sent_start[d] = other->sent[d];
        }
      }
      if (!drain && s.received == count + 4) {
        y = b.dut.statistics();
        if (other) {
          end = other->partition.statistics();
          for (unsigned d = 0; d < 2; ++d)
            sent_window[d] = other->sent[d] - sent_start[d];
        }
        s.drain(held);
        drain = true;
      }
      if (drain && s.received == s.stop)
        break;
    }
    if (other) {
      b.valid.write(false);
      for (int n = 0; !other->partition.idle(); ++n) {
        check(n < 2048, "peer drain");
        b.half(false);
        other->step(false);
        b.half(true);
      }
      other->finish();
    }
    b.drained();
    const auto all  = b.dut.statistics();
    const auto area = shape.m * shape.n, words = s.sent * area;
    const auto physical = shape.m / 32 * ((shape.n + 31) / 32 * 256 + 8 * shape.n);
    const auto lease    = tcgen05_columns(shape) * (shape.m == 64 ? 256 : 512);
    auto       reserve =
        cfg.tmem_a && (cfg.hold_a || steps > 1 || pattern.find_first_not_of('s') != pattern.npos);
    const bool one = cfg.single || 2 * lease + (reserve ? 16384 : 0) + (cfg.peer ? 16384 : 0) >
                                       TmemGeometry::bytes;
    const auto& a    = all.tmem_a;
    const auto  ts   = (a.resident + a.copied);
    const auto  rows = ts * shape.m * ((shape.n + 31) / 32);
    if (cfg.tmem_a) {
      unsigned resident = 0, copied = 0;
      for (unsigned i = 0; i < s.sent; ++i) {
        resident += pattern[i % pattern.size()] == 't';
        copied += pattern[i % pattern.size()] == 'c';
      }
      check(a.resident == resident && a.copied == copied && a.reads == rows * 8 &&
                a.reads == a.returns && a.writes == copied * shape.m * 8 && a.acks == a.writes &&
                a.a_before_b + a.b_before_a + a.simultaneous == rows / 32 && a.peak_rows <= 4 &&
                a.peak_delivered <= 4 && a.peak_copy_reserved <= 16 &&
                a.reservations == (cfg.hold_a || steps > 1 ? s.sent / steps : ts) &&
                all.peak_tmem <= TmemGeometry::bytes,
            "TMEM A conservation");
      for (const auto& part : b.dut.tensor_memory().partitions) {
        const auto m = part.statistics();
        check(m.client_reads[3] * 4 == a.reads && m.client_writes[3] * 4 == a.writes,
              "TMEM A imbalance");
      }
    }
    check(all.accepted == s.sent && all.retired == s.sent && y.retired - x.retired == count &&
              all.confirmed == words && all.products == 16 * words &&
              all.smem_reads + a.reads == physical * s.sent + a.writes && all.reads == words &&
              all.writes == words && !all.local_reads && !all.local_writes &&
              all.initialized == words / steps && all.exported == words / steps &&
              all.peak_ab <= cfg.smem_bytes &&
              (cfg.tmem_a || all.peak_tmem == (one ? lease : 2 * lease) + (cfg.peer ? 16384 : 0)) &&
              all.peak_slots <= 2 && all.peak_stages <= cfg.stages && all.phases.size() == s.sent,
          "traffic or capacity");
    for (int i = 0; i < 4; ++i)
      check(all.partition_reads[i] == words / 4 && all.partition_writes[i] == words / 4,
            "partition imbalance");
    check_ab(cfg, shape, s.sent, all);
    if (cfg.transport.mode != TransportMode::resident) {
      auto& io     = all.transport;
      auto  global = cfg.transport.mode == TransportMode::full;
      auto  cd     = global ? words / steps : 0;
      check(io.ab == 8 * (shape.m * (s.sent - a.resident) + shape.n * s.sent) &&
                io.ab == io.smem_writes && io.ab == io.ab_ack && io.c == cd && io.c_ack == cd &&
                io.d == cd && io.d_ack == cd && io.dma_reads == cd && io.dma_writes == cd &&
                io.peak <= cfg.transport.outstanding && io.peak_gather <= 8 &&
                io.busy <= all.cycles &&
                io.busy * cfg.transport.bytes == 4 * (io.ab + io.c + io.d) &&
                all.smem_reads + io.smem_writes <= 32 * all.cycles,
            "global traffic");
    }
    std::ofstream events;
    if (argc == 9) {
      events.open(argv[8]);
      check(events.good(), "cannot open events");
      events << "seq,step,staged,loaded_at_accept,accept,fetch,loaded,dispatch,last_dispatch,issue,"
                "last_issue,first_tile_acks,last_write,visible,backend_ack,acks,retire,panels0,"
                "panels1,panels2,panels3,panels4,panels5,panels6,panels7,tile0_dispatch,tile1_"
                "dispatch,tile1_acks\n";
    }
    unsigned staged = 0;
    for (std::size_t i = 0; i < s.sent; ++i) {
      const auto& t     = all.timings.at(i);
      const auto& p     = all.phases.at(i);
      const bool  early = t.staged_at != no_cycle;
      staged += early;
      check(t.sequence == i && t.accepted < t.first_dispatch && p.first_fetch < p.first_loaded &&
                (cfg.ab.feed != BlockFeed::whole || p.first_loaded < t.first_dispatch) &&
                t.first_dispatch < t.first_issue && t.last_issue < t.last_write &&
                t.last_write < t.compute_done && t.compute_done <= t.backend_ack &&
                t.backend_ack < t.all_acks && t.all_acks < t.retired && t.dp_count == area &&
                p.tile_acks[0] <= t.all_acks &&
                std::accumulate(p.panels.begin(), p.panels.end(), 0UL) * 64 == area,
            "instruction phases");
      if (!early)
        check(t.accepted < p.first_fetch, "unauthorized early fetch");
      else
        check(i && one && cfg.head_tiles && !(i % steps) && t.staged_at < t.accepted &&
                  t.staged_at < p.first_fetch && t.staged_blocks <= cfg.head_tiles,
              "invalid prefetch");
      if (i) {
        const auto& prev = all.timings[i - 1];
        check(prev.retired < t.retired, "out-of-order retirement");
        if (!(i % steps) && one)
          check(prev.retired < t.accepted, "early C/D reuse");
      }
      const auto tiles = shape.m / 32 * ((shape.n + 31) / 32);
      for (std::size_t tile = 0; tile < tiles; ++tile) {
        check(p.tile_dispatch[tile] >= t.first_dispatch &&
                  p.tile_dispatch[tile] < p.tile_acks[tile] && p.tile_acks[tile] <= t.all_acks,
              "tile timing");
        if (i % steps)
          check(all.phases.at(i - 1).tile_acks[tile] < p.tile_dispatch[tile],
                "premature tile handoff");
      }
      if (argc == 9) {
        events << i << ',' << i % steps << ',';
        if (early)
          events << t.staged_at;
        events << ',' << t.staged_blocks << ',' << t.accepted << ',' << p.first_fetch << ','
               << p.first_loaded << ',' << t.first_dispatch << ',' << p.last_dispatch << ','
               << t.first_issue << ',' << t.last_issue << ',' << p.tile_acks[0] << ','
               << t.last_write << ',' << t.compute_done << ',' << t.backend_ack << ',' << t.all_acks
               << ',' << t.retired;
        for (auto n : p.panels)
          events << ',' << n;
        events << ',' << p.tile_dispatch[0] << ',' << p.tile_dispatch[1] << ',' << p.tile_acks[1]
               << '\n';
      }
    }
    std::uint64_t issues = 0, empty = 0, partial = 0;
    for (auto cycle = x.cycles; cycle < y.cycles; ++cycle) {
      auto n = cycle < all.issue_width.size() ? all.issue_width[cycle] : 0;
      issues += n;
      empty += n == 0;
      partial += n && n < 64;
    }
    check(16 * issues == y.products - x.products, "per-cycle issue accounting");
    std::ostringstream extra, values;
    if (ab || broadcast) {
      if (ab)
        ab_metrics(extra, values, x, y, all);
      else
        broadcast_metrics(extra, values, all);
      const bool direct = cfg.broadcast == BroadcastMode::direct_leaf ||
                          cfg.broadcast == BroadcastMode::shared_tree;
      if (cfg.fanout == FanoutMode::elastic &&
          (cfg.broadcast == BroadcastMode::shared_leaf || direct))
        shared_metrics(extra, values, all);
      if (cfg.fanout == FanoutMode::elastic && direct)
        tree_metrics(extra, values, all, cfg.broadcast);
      if (capacity)
        capacity_metrics(extra, values, cfg, all);
      if (multileaf) {
        pause_metrics(extra, values, x, y);
        extra << ",peer_sent_reads,peer_sent_writes,peer_total_reads,peer_total_writes";
        values << ',' << sent_window[0] << ',' << sent_window[1] << ','
               << (other ? other->sent[0] : 0) << ',' << (other ? other->sent[1] : 0);
        extra << ",peer_longest_read,peer_longest_write,peer_max_gap";
        values << ',' << (other ? other->longest[0] : 0) << ',' << (other ? other->longest[1] : 0)
               << ',' << (other ? other->partition.statistics().client_max_gap.at(2) : 0);
      }
      if (cfg.tmem_a) {
        auto field = [&](const char* name, auto v) {
          extra << ",ta_" << name;
          values << ',' << v;
        };
        field("resident", a.resident);
        field("copied", a.copied);
        field("reservations", a.reservations);
        field("reads", a.reads);
        field("writes", a.writes);
        field("returns", a.returns);
        field("acks", a.acks);
        field("lost", a.lost);
        field("wait", a.wait);
        field("max_gap", a.max_gap);
        field("response_wait", a.response_wait);
        field("producer_wait", a.producer_wait);
        field("reserve_wait", a.reserve_wait);
        field("window_wait", a.window_wait);
        field("request_wait", a.request_wait);
        field("shared_wait", a.shared_wait);
        field("local_wait", a.local_wait);
        field("ready_wait", a.ready_wait);
        field("copy_wait", a.copy_wait);
        field("a_before_b", a.a_before_b);
        field("b_before_a", a.b_before_a);
        field("simultaneous", a.simultaneous);
        field("arrival_skew", a.arrival_skew);
        field("maximum_skew", a.maximum_skew);
        field("max_latency", a.max_latency);
        field("reordered", a.reordered);
        field("peak_rows", a.peak_rows);
        field("peak_delivered", a.peak_delivered);
        field("peak_copy_reserved", a.peak_copy_reserved);

        field("read_window", y.tmem_a.reads - x.tmem_a.reads);
        field("write_window", y.tmem_a.writes - x.tmem_a.writes);
        field("smem_all", all.smem_reads);
        field("cd_wait", std::accumulate(all.partition_wait.begin(), all.partition_wait.end(),
                                         std::uint64_t{}));
      }
      if (cfg.transport.mode != TransportMode::resident) {
        auto field = [&](const char* name, auto v) {
          extra << ",io_" << name;
          values << ',' << v;
        };
        field("ab", all.transport.ab);
        field("ab_ack", all.transport.ab_ack);
        field("c", all.transport.c);
        field("c_ack", all.transport.c_ack);
        field("d", all.transport.d);
        field("d_ack", all.transport.d_ack);
        field("busy", all.transport.busy);
        field("peak", all.transport.peak);
        field("peak_gather", all.transport.peak_gather);
        field("full", all.transport.full);
        field("blocked", all.transport.blocked);
        field("export_wait", all.transport.export_wait);
        field("issue_wait", all.transport.issue_wait);
        field("input_wait", all.transport.input_wait);
        field("smem_writes", all.transport.smem_writes);
        field("dma_reads", all.transport.dma_reads);
        field("dma_writes", all.transport.dma_writes);
        field("dma_lost", all.transport.dma_lost);
        field("dma_wait", all.transport.dma_wait);
        field("dma_gap", all.transport.dma_gap);
        field("ab_window", y.transport.ab - x.transport.ab);
        field("c_window", y.transport.c - x.transport.c);
        field("d_window", y.transport.d - x.transport.d);
        field("busy_window", y.transport.busy - x.transport.busy);
        field("smem_writes_window", y.transport.smem_writes - x.transport.smem_writes);
        field("dma_reads_window", y.transport.dma_reads - x.transport.dma_reads);
        field("dma_writes_window", y.transport.dma_writes - x.transport.dma_writes);

        field("smem_reads", all.smem_reads);
      }
      std::ofstream trace(argv[broadcast ? 10 : 16]);
      for (auto n : all.issue_width)
        trace << n << ',';
      trace << '\n';
      for (auto& t : all.timings)
        trace << t.retired << ',';
      check(trace.good(), "trace output");
    }
    std::cout << "m,n,steps,count,residence,peer,head_tiles,begin,end,products,retired,empty,"
                 "partial,smem,reads,writes,capacity_wait,dependency_wait,root_full,peer_reads,"
                 "peer_writes,peak_tmem,peak_smem,peak_stages,peak_slots,staged,total,drain"
              << extra.str() << '\n';
    for (int i = 1; i <= 7; ++i)
      std::cout << argv[i] << ',';
    std::cout << x.cycles << ',' << y.cycles << ',' << 16 * issues << ',' << y.retired - x.retired
              << ',' << empty << ',' << partial << ',' << y.smem_reads - x.smem_reads << ','
              << y.reads - x.reads << ',' << y.writes - x.writes << ','
              << y.capacity_wait - x.capacity_wait << ',' << y.dependency_wait - x.dependency_wait
              << ',' << y.root_full - x.root_full << ','
              << (other ? end.client_reads[2] - start.client_reads[2] : 0) << ','
              << (other ? end.client_writes[2] - start.client_writes[2] : 0) << ',' << all.peak_tmem
              << ',' << all.peak_ab << ',' << all.peak_stages << ',' << all.peak_slots << ','
              << staged << ',' << s.sent << ',' << all.cycles - y.cycles << values.str() << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
