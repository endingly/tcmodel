#pragma once
#include <charconv>
#include <sstream>
#include "coop_bench.hpp"

namespace tcmodel::study {
inline bool configure_stripes(CooperativeConfig& cfg, std::string_view mode) {
  const bool fixed = mode.ends_with("_fixed");
  if (fixed)
    mode.remove_suffix(6);
  for (auto [key, value] : {std::pair{"whole", BlockFeed::whole},
                            {"pair", BlockFeed::pair_ready},
                            {"first", BlockFeed::first_ready},
                            {"announce", BlockFeed::announce},
                            {"bfirst", BlockFeed::b_first},
                            {"local", BlockFeed::direct_a},
                            {"cast", BlockFeed::direct_cast}})
    if (mode == key) {
      cfg.ab.b_return      = BReturn::parallel;
      cfg.ab.b_bank_rows   = 9;
      cfg.ab.feed          = value;
      cfg.ab.trace_stripes = true;
      if (cfg.ab.group_b())
        cfg.ab.age_bits = 0;
      if (fixed)
        cfg.fanout = FanoutMode::fixed;
      return true;
    }
  return false;
}
inline bool configure_fanout(CooperativeConfig& cfg, std::string_view mode) {
  if (mode != "reserved" && mode != "credit_minus1" && mode != "reserved8" &&
      mode != "reserved_global")
    return false;
  cfg.fanout = mode == "credit_minus1" ? FanoutMode::short_credit : FanoutMode::fixed;
  if (mode == "reserved8")
    cfg.issue_group = IssueGroup::pipeline;
  if (mode == "reserved_global") {
    cfg.ab.age_bits = 0;
    cfg.ab.phase    = SupplyPhase::global;
  }
  cfg.ab.b_return    = BReturn::parallel;
  cfg.ab.b_bank_rows = 9;
  return true;
}
inline bool configure_issue(CooperativeConfig& cfg, std::string_view mode) {
  if (mode != "issue8" && mode != "issue16")
    return false;
  cfg.issue_group    = mode == "issue8" ? IssueGroup::pipeline : IssueGroup::partition;
  cfg.ab.b_return    = BReturn::parallel;
  cfg.ab.b_bank_rows = 9;
  return true;
}
inline bool configure_phase(CooperativeConfig& cfg, std::string_view mode) {
  for (auto [key, value] : {std::pair{"global", SupplyPhase::global},
                            {"partition", SupplyPhase::partition},
                            {"columns", SupplyPhase::columns},
                            {"masked", SupplyPhase::masked}})
    if (mode == key) {
      cfg.ab.phase       = value;
      cfg.ab.age_bits    = 0;
      cfg.ab.b_return    = BReturn::parallel;
      cfg.ab.b_bank_rows = 9;
      return true;
    }
  return false;
}
inline void configure_capacity(CooperativeConfig& cfg, std::string_view text) {
  auto& a    = cfg.ab;
  auto  read = [&](std::size_t maximum) {
    std::size_t n{};
    auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
    check(ec == std::errc{} && n && n <= maximum, "invalid capacity");
    text.remove_prefix(p - text.data());
    return n;
  };
  auto next = [&](std::size_t maximum) {
    check(!text.empty() && text.front() == ',', "capacity separator");
    text.remove_prefix(1);
    return read(maximum);
  };
  cfg.stages       = read(3);
  a.a_slots        = next(3);
  a.b_panels       = next(3);
  a.request_lines  = next(16);
  a.responses      = next(4) * 8;
  a.b_responses    = next(4) * 8;
  a.trace_capacity = true;
  check(a.responses >= 16 && text.empty() && cfg.broadcast == BroadcastMode::direct_leaf,
        "capacity mode");
}

inline void capacity_metrics(std::ostringstream& h, std::ostringstream& v,
                             const CooperativeConfig& cfg, const CooperativeStatistics& all) {
  const auto& m     = all.ab;
  const auto& u     = m.capacity;
  auto        field = [&](const std::string& name, auto value) {
    h << ',' << name;
    v << ',' << value;
  };
  auto sample = [&](const std::string& name, const CapacityUsage& usage, std::size_t depth,
                    std::size_t instances) {
    check(usage.peak <= depth && usage.occupied <= usage.peak * instances * all.cycles &&
              usage.full * depth <= usage.occupied,
          "capacity accounting");
    field(name + "_cycles", usage.occupied);
    field(name + "_full", usage.full);
    field(name + "_peak", usage.peak);
  };
  if (cfg.ab.trace_stripes) {
    const auto& z = m.stripes;
    check(z.blocks == all.tiles && z.blocks && z.lease == u.blocks.occupied &&
              z.dispatch <= z.grant && z.first_ready <= z.grant && z.grant <= z.lease &&
              z.loaded <= z.lease && z.early_grant <= z.early_dispatch &&
              (cfg.ab.feed != BlockFeed::whole || (!z.early_dispatch && !z.source_wait)) &&
              (cfg.ab.bypass_a() ? z.direct_rows == z.blocks * 32 && !u.request_credit_peak[0] &&
                                       !u.credit_peak[0] && !m.reads[0] && !m.local.write_wait
                                 : !z.direct_rows && !z.reserve_wait),
          "block lifetime or A bypass");
    field("blocks", z.blocks);
    field("lease_min", z.minimum);
    field("lease_max", z.maximum);
    field("lease_over32", z.over32);
    field("dispatch_sum", z.dispatch);
    field("first_ready_sum", z.first_ready);
    field("loaded_sum", z.loaded);
    field("grant_sum", z.grant);
    field("early_dispatch", z.early_dispatch);
    field("early_grant", z.early_grant);
    field("source_wait", z.source_wait);
    field("direct_a_rows", z.direct_rows);
    field("cast_held", z.cast_held);
    field("a_alloc_peak", z.allocation_peak);
    field("source_banks_read", m.reads[0] + m.reads[1]);
    field("source_banks_write", m.fill_lines);
    field("comparisons", m.cost.comparisons);
    field("age_updates", m.cost.age_updates);
    field("a_local_reads", m.local.reads);
    field("a_local_writes", m.local.writes);
    field("a_read_peak", m.local.peak_reads);
    field("a_read_bank_peak", m.local.peak_bank_reads);
    check(!cfg.ab.group_b() || (!m.rereads && !m.cost.comparisons && !m.cost.age_updates &&
                                m.served[1].fanout[4] == m.reads[1]),
          "B group conservation");
    field("a_reserve_wait", z.reserve_wait);
    field("a_write_peak", m.local.peak_writes);
    field("a_write_bank_peak", m.local.peak_bank_writes);
    field("fill_peak", m.peak_fill);
    field("block_peak_bytes", m.peak_stage_bytes);
    field("source_peak", m.peak_source);
    field("rereads", m.rereads);
    field("four", m.served[1].fanout[4]);
  }
  if (cfg.fanout != FanoutMode::elastic) {
    const unsigned shortfall = cfg.fanout == FanoutMode::short_credit;
    field("physical_peak", all.peak_physical_broadcast);
    check(all.peak_physical_broadcast <= 416 - 48 * shortfall, "reserved physical occupancy");
    for (unsigned i = 0; i < 2; ++i) {
      const auto&    t       = all.trees[i];
      const unsigned readers = i ? 4 : 2;
      const unsigned latency = i ? 3 : 2;
      const auto     depth   = latency + 2 - shortfall;
      std::string    name    = i ? "b_land_" : "a_land_";
      check(t.land_releases == t.injected && t.land_credit <= depth &&
                t.injected * latency == t.slot_cycles[1] && !t.slot_cycles[2] &&
                !t.slot_cycles[4] && t.physical_leaf_peak <= (i ? 16 : 32) * depth &&
                t.physical_leaf_cycles <= t.slot_cycles[3] &&
                t.physical_leaf_cycles * readers >= t.slot_cycles[3] &&
                t.delivered == readers * t.injected && !t.pending,
            "fixed multicast conservation");
      field(name + "peak", t.physical_leaf_peak);
      field(name + "cycles", t.physical_leaf_cycles);
      field(name + "releases", t.land_releases);
      field(name + "credit", t.land_credit);
      field(name + "rw", t.land_rw);
      for (unsigned k = 0; k < readers; ++k)
        field(name + "read" + std::to_string(k + 1), t.land_reads[k]);
    }
  }
  if (cfg.issue_group != IssueGroup::independent) {
    check(16 * (all.paired_issues + all.solo_issues) == all.products && !(all.paired_issues % 16) &&
              !(all.solo_issues % 8) && !(all.held_peer % 8) &&
              (cfg.issue_group == IssueGroup::partition || (!all.paired_issues && !all.held_peer)),
          "DP group accounting");
    field("held_local", all.held_local);
    field("held_peer", all.held_peer);
    field("paired_issues", all.paired_issues);
    field("solo_issues", all.solo_issues);
  }
  if (cfg.ab.phase != SupplyPhase::dynamic) {
    check(!m.cost.comparisons && !m.cost.age_updates && m.phase.steps &&
              m.reads[1] == m.served[1].words / 32 + m.rereads &&
              (cfg.ab.phase == SupplyPhase::masked || !m.phase.partial) &&
              (cfg.ab.phase == SupplyPhase::partition || cfg.ab.phase == SupplyPhase::masked ||
               !m.rereads),
          "phase delivery");
    check(m.phase.steps == m.phase.expected &&
              m.phase.recoveries <= m.phase.wait + m.phase.conflict + m.phase.partial,
          "phase source coverage");
    field("phase_steps", m.phase.steps);
    field("phase_recoveries", m.phase.recoveries);
    field("phase_longest", m.phase.longest);
    field("phase_wait", m.phase.wait);
    field("phase_held", m.phase.held);
    field("phase_conflict", m.phase.conflict);
    field("phase_partial", m.phase.partial);
    field("phase_rereads", m.rereads);
    field("phase_four", m.served[1].fanout[4]);
  }
  sample("block", u.blocks, cfg.stages, 1);
  sample("local_a", u.a_slots, cfg.ab.a_slots, 4);
  sample("panel_b", u.b_panels, cfg.ab.b_panels, 8);
  for (unsigned i = 0; i < 2; ++i) {
    const std::string prefix = i ? "b_" : "a_";
    const auto        depth  = (i ? cfg.ab.b_depth() : cfg.ab.responses) / 8;
    sample(prefix + "request", u.requests[i], cfg.ab.request_lines, 8);
    sample(prefix + "response", u.responses[i], depth, 8);
    check(u.responses[i].peak <= u.credit_peak[i] && u.credit_peak[i] <= depth &&
              u.responses[i].occupied * 8 >= m.served[i].words,
          "response credit");
    check(u.requests[i].peak <= u.request_credit_peak[i] &&
              u.request_credit_peak[i] <= cfg.ab.request_lines,
          "request credit");
    field(prefix + "request_credit", u.request_credit_peak[i]);
    field(prefix + "credit", u.credit_peak[i]);
    field(prefix + "sink_wait", u.sink_wait[i]);
  }
  check(u.a_ready <= 8 * u.a_slots.occupied && u.b_ready <= 8 * u.b_panels.occupied &&
            u.b_spent <= u.b_ready && u.b_inlet == all.trees[1].slot_cycles[0] &&
            u.b_reused <= u.b_overlap && u.b_overlap <= u.b_inlet &&
            u.sink_wait[0] + u.sink_wait[1] == m.sink_wait &&
            all.trees[1].injected * 4 == m.served[1].words,
        "resident row accounting");
  field("a_ready", u.a_ready);
  field("b_ready", u.b_ready);
  field("b_spent", u.b_spent);
  field("b_overlap", u.b_overlap);
  field("b_reused", u.b_reused);
  field("a_rows", m.served[0].words / 8);
  field("b_rows", m.served[1].words / 8);
  field("b_reads", m.reads[1]);
  field("bank_wait", m.bank_wait);
  field("a_bind_wait", m.a_wait);
  field("a_write_wait", m.local.write_wait);
  if (cfg.ab.b_return != BReturn::payload) {
    const auto& d = m.direct;
    check(d.writes * 8 == m.served[1].words && d.writes == d.published &&
              d.tag_cycles == u.responses[1].occupied && d.peak_tags == u.responses[1].peak &&
              d.paused_writes <= d.writes && d.gated_wait <= u.sink_wait[1] &&
              !d.same_bank_publish && 2 * d.dual_publish <= d.published &&
              d.read_write <= d.writes && d.read_pairs <= d.writes &&
              (cfg.ab.b_return == BReturn::gated ? !d.paused_writes : !d.gated_wait),
          "direct B return accounting");
    field("direct_writes", d.writes);
    field("published", d.published);
    field("paused_writes", d.paused_writes);
    field("gated_wait", d.gated_wait);
    field("dual_publish", d.dual_publish);
    field("same_bank_publish", d.same_bank_publish);
    field("same_bank_rw", d.read_write);
    field("dual_read", d.read_pairs);
    field("tag_cycles", d.tag_cycles);
    field("peak_tags", d.peak_tags);
    if (cfg.ab.b_registered()) {
      const bool serial = cfg.ab.b_return == BReturn::serial;
      const auto hidden = d.tag_cycles + (serial ? d.register_cycles : 0);
      check(!d.register_live && d.captured == d.writes && d.register_cycles == d.captured &&
                d.peak_registers <= 8 && d.overlap_writes <= d.captured &&
                d.write_publish <= d.writes - d.paused_writes && (!serial || !d.write_publish) &&
                hidden + u.b_ready <= 8 * u.b_panels.occupied,
            "B transfer accounting");
      field("captured", d.captured);
      field("register_cycles", d.register_cycles);
      field("peak_registers", d.peak_registers);
      field("overlap_writes", d.overlap_writes);
      field("write_publish", d.write_publish);
      field("unpublished_cycles", hidden);
      if (const auto depth = cfg.ab.b_bank_rows) {
        std::uint64_t reserved = 0, occupied = 0, blocked = 0, full = 0, peak = 0, credit = 0,
                      panel = 0, request = 0;
        for (unsigned i = 0; i < d.rows.size(); ++i) {
          const auto& b = d.rows[i];
          check(!b.live && b.reserved == b.released && b.first == b.reserved &&
                    b.peak <= b.credit && b.credit <= depth && b.peak <= b.request_peak &&
                    b.request_peak <= b.panel_peak && b.panel_peak <= 12 &&
                    b.occupied <= all.cycles * b.peak && b.full * depth <= b.occupied,
                "B bank accounting");
          reserved += b.reserved;
          occupied += b.occupied;
          blocked += b.blocked;
          full += b.full;
          peak    = std::max(peak, b.peak);
          credit  = std::max(credit, b.credit);
          panel   = std::max(panel, b.panel_peak);
          request = std::max(request, b.request_peak);
          field("credit_" + std::to_string(i), b.credit);
          field("peak_" + std::to_string(i), b.peak);
          field("panel_" + std::to_string(i), b.panel_peak);
          field("request_" + std::to_string(i), b.request_peak);
          field("blocked_" + std::to_string(i), b.blocked);
        }
        check(reserved == d.captured && occupied == u.b_ready - u.b_spent + hidden &&
                  blocked <= u.sink_wait[1],
              "B row lifetime accounting");
        field("bank_depth", depth);
        field("row_cycles", occupied);
        field("row_blocked", blocked);
        field("row_full", full);
        field("row_peak", peak);
        field("row_credit", credit);
        field("panel_live_peak", panel);
        field("request_live_peak", request);
      }
    }
  }
}
}
