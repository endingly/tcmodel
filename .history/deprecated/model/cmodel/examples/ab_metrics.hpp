#pragma once
#include <sstream>
#include <tcmodel/cmodel/cooperative_mma.hpp>
#include "coop_bench.hpp"
namespace tcmodel::study {
inline void configure_ab(CooperativeConfig& cfg, char** argv) {
  auto&       a    = cfg.ab;
  std::string mode = argv[8], delivery = argv[9], port = argv[12];
  check(mode == "original" || mode == "panel" || mode == "worker" || mode == "partition" ||
            mode == "merged",
        "placement");
  check(delivery == "separate" || delivery == "cast" || delivery == "replay", "delivery");
  check(port == "rw" || port == "r" || port == "rr" || port == "rrrr", "port");
  a.profile     = mode != "original";
  a.merged      = mode == "merged";
  a.a           = mode == "worker"      ? APlacement::worker
                  : mode == "partition" ? APlacement::partition
                                        : APlacement::panel;
  a.b           = delivery == "cast"     ? BDelivery::multicast
                  : delivery == "replay" ? BDelivery::replay
                                         : BDelivery::separate;
  a.responses   = std::stoul(argv[10]);
  a.banks       = std::stoul(argv[11]);
  a.shared_port = port == "rw";
  a.read_ports  = a.shared_port ? 1 : port.size();
  cfg.stages    = std::stoul(argv[13]);
  a.a_slots     = std::stoul(argv[14]);
  a.slow        = std::stoul(argv[15]);
}
inline void configure_local_a(OperandStudyConfig& a, char** argv) {
  const std::string map = argv[17], port = argv[18], policy = argv[19];
  if (map == "ideal")
    a.local.map = LocalAMap::ideal;
  else if (map == "row4")
    a.local.map = LocalAMap::row4;
  else if (map == "row8")
    a.local.map = LocalAMap::row8;
  else if (map == "skew8")
    a.local.map = LocalAMap::skew8;
  else if (map == "slot4")
    a.local.map = LocalAMap::slot4;
  else if (map == "slot8")
    a.local.map = LocalAMap::slot8;
  else
    throw std::invalid_argument("local A map");
  check(port == "rw" || port == "r" || port == "rr", "local A port");
  a.local.shared_port = port == "rw";
  a.local.read_ports  = port == "rr" ? 2 : 1;
  if (policy == "tree")
    a.arbitration = BlockArbitration::bank_tree;
  else if (policy == "oldest")
    a.arbitration = BlockArbitration::oldest;
  else if (policy == "cast")
    a.arbitration = BlockArbitration::multicast;
  else
    check(policy == "rotate", "block arbitration");
}
inline void check_ab(const CooperativeConfig& cfg, Shape shape, std::size_t sent,
                     const CooperativeStatistics& all) {
  const auto& m     = all.ab;
  auto        words = sent * shape.m * shape.n;
  auto        a = words, b = words;
  if (cfg.ab.merged) {
    a *= 4;
    b *= 2;
  } else if (cfg.ab.a != APlacement::panel) {
    a = 0;
    for (std::size_t col = 0; col < shape.n; col += 32)
      a += sent * shape.m / 8 * 64 * (cfg.ab.a == APlacement::worker && shape.n - col > 8 ? 2 : 1);
  }
  check(all.delivered_words == a + b, "A/B traffic");
  if (!cfg.ab.profile)
    return;
  const auto bypass = m.stripes.direct_rows * 8;
  check((cfg.ab.bypass_a() ? bypass == a : !bypass) && !m.live_copies && !m.live_stages &&
            !m.live_bindings && !m.pending && m.releases == words / 64 &&
            m.fill + bypass + all.tmem_a.writes == all.smem_reads + all.tmem_a.reads &&
            m.fill_lines * 8 == m.fill && m.arrivals[0].words + bypass == a &&
            m.arrivals[1].words == b && m.served[0].words + bypass == a && m.served[1].words == b &&
            m.grants * (cfg.ab.merged ? 48 : 8) + bypass == a + b &&
            (cfg.ab.a == APlacement::panel || m.a_root_lines * 8 == 4 * words),
        "A/B drain");
  if (cfg.ab.local.registers) {
    const auto& c = m.cost;
    check(c.reg_reads == m.a_root_lines && c.reg_writes == m.local.writes &&
              c.slot_bindings * 8 == c.reg_writes && c.response_rows == m.grants &&
              c.peak_request_lines <= cfg.ab.request_lines &&
              m.peak_reserved <= std::max(cfg.ab.responses, cfg.ab.b_depth()) &&
              c.delayed_rows == (cfg.ab.grant_register ? m.grants : 0),
          "operand register traffic");
    if (cfg.ab.arbitration == BlockArbitration::bank_tree)
      check(c.bank_choices == m.reads[0] + m.reads[1] &&
                c.peak_reserved_lines <= cfg.ab.responses + cfg.ab.b_depth() &&
                (cfg.ab.phase == SupplyPhase::dynamic && !cfg.ab.group_b()
                     ? c.comparisons == m.grants + m.bank_wait - c.bank_choices
                     : c.comparisons == 0 && !c.age_updates &&
                           c.bank_choices == m.served[0].lines + m.served[1].lines),
            "tree accounting");
  }
  if (cfg.ab.local.enabled()) {
    auto& l = m.local;
    check(l.writes * 8 == a && l.reads == m.a_root_unique &&
              l.reads + l.broadcasts == m.a_root_lines && l.peak_reads == m.a_peak_per_partition &&
              l.peak_slots <= cfg.ab.a_slots && l.peak_writes <= 4,
          "local A traffic");
    if (cfg.ab.local.map != LocalAMap::ideal)
      check(l.peak_bank_reads <= cfg.ab.local.read_ports && l.peak_bank_writes <= 1,
            "local A ports");
  }
}
inline void ab_metrics(std::ostream& h, std::ostream& v, const CooperativeStatistics& x,
                       const CooperativeStatistics& y, const CooperativeStatistics& all) {
  auto add = [&](const std::string& key, auto value) {
    h << ',' << key;
    v << ',' << value;
  };
  auto distribution = [](const auto& arr) {
    std::ostringstream os;
    for (std::size_t k = 0; k < arr.size(); ++k)
      if (arr[k])
        os << k << '=' << arr[k] << '|';
    return os.str();
  };
  const auto& m = all.ab;
  add("cycles_all", all.cycles);
  for (unsigned b = 0; b < 2; ++b) {
    std::string key = b ? "b_" : "a_";
    add(key + "reads", m.reads[b]);
    add(key + "peak_reads", m.peak_reads[b]);
    add(key + "win_reads", y.ab.reads[b] - x.ab.reads[b]);
    add(key + "win_words", y.ab.served[b].words - x.ab.served[b].words);
    for (bool served : {false, true}) {
      auto& d      = served ? m.served[b] : m.arrivals[b];
      auto  prefix = key + (served ? "out_" : "in_");
      add(prefix + "words", d.words);
      add(prefix + "unique", d.unique_words);
      add(prefix + "lines", d.lines);
      add(prefix + "peak_words", d.peak_words);
      add(prefix + "peak_lines", d.peak_lines);
      add(prefix + "fanout", distribution(d.fanout));
      add(prefix + "masks", distribution(d.masks));
    }
  }
  add("wait_hist", distribution(m.wait_hist));
#define METRIC(name) add(#name, m.name)
  METRIC(fill_lines);
  METRIC(bank_wait);
  METRIC(fill_wait);
  METRIC(sink_wait);
  METRIC(a_wait);
  METRIC(replay_hits);
  METRIC(replay_writes);
  METRIC(rereads);
  METRIC(max_wait);
  METRIC(wait_sum);
  METRIC(grants);
  METRIC(releases);
  METRIC(peak_copy_lines);
  METRIC(peak_source);
  METRIC(peak_fill);
  METRIC(slow_wait);
  METRIC(a_root_lines);
  METRIC(a_root_unique);
  METRIC(a_peak_per_partition);
  METRIC(peak_response);
  METRIC(peak_channel);
  METRIC(peak_reserved);
  METRIC(peak_request);
  METRIC(peak_panel_bytes);
  METRIC(peak_valid_bytes);
  METRIC(peak_stage_bytes);
  METRIC(peak_a_bytes);
  METRIC(peak_replay_bytes);
  METRIC(peak_total);
  METRIC(peak_payload);
#undef METRIC
  if (m.local.writes) {
#define LOCAL(name) add("local_" #name, m.local.name)
    LOCAL(reads);
    LOCAL(writes);
    LOCAL(broadcasts);
    LOCAL(read_wait);
    LOCAL(write_wait);
    LOCAL(rw_wait);
    LOCAL(same_row_writes);
    LOCAL(first_alias);
    LOCAL(peak_reads);
    LOCAL(peak_writes);
    LOCAL(peak_slots);
    LOCAL(peak_bank_reads);
    LOCAL(peak_bank_writes);
#undef LOCAL
  }
  if (m.cost.reg_writes) {
#define COST(name) add(#name, m.cost.name)
    COST(reg_reads);
    COST(reg_writes);
    COST(bit_flips);
    COST(slot_bindings);
    COST(bank_choices);
    COST(age_clipped);
    COST(age_updates);
    COST(comparisons);
    COST(response_rows);
    COST(delayed_rows);
    COST(peak_delayed);
    COST(peak_reserved_lines);
    COST(peak_request_lines);
#undef COST
  }
}
}
