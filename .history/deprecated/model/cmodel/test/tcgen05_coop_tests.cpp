#include <iostream>
#include "../examples/ab_capacity.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int argc, char** argv) {
  try {
    check(argc == 2, "expected eight, split or shapes");
    const std::string mode   = argv[1];
    const bool        stripe = mode.starts_with("stripe_");
    const bool        fixed =
        mode.ends_with("_fixed") || mode.starts_with("reserved") || mode == "credit_minus1";
    const bool phase = mode.starts_with("phase_");
    const bool issue = mode == "issue8" || mode == "issue16";
    const bool rows  = stripe || fixed || issue || phase || mode == "b_ring" || mode == "b_pool";
    const bool registered = rows || mode == "b_parallel" || mode == "b_serial";
    const bool tagged     = registered || mode == "b_direct" || mode == "b_gated";
    const bool capacity   = tagged || mode == "supply_capacity";
    const bool multi      = capacity || mode == "multi_folded" || mode == "multi_compact" ||
                       mode == "multi_shared" || mode == "multi_tree" || mode == "multi_direct";
    const bool candidate = mode == "file_tree" || mode == "file_delay" || mode == "file_row8";
    const bool local =
        candidate || mode == "local_row" || mode == "local_slot" || mode == "local_skew";
    const bool ab = local || mode == "ab_worker" || mode == "ab_partition" || mode == "ab_merged" ||
                    mode == "ab_fifo";
    check(multi || ab || mode == "eight" || mode == "split" || mode == "shapes", "invalid test");
    auto cfg = ab || mode == "split" ? CooperativeConfig::legacy_b() : CooperativeConfig{};
    check(cfg.ab.profile == (!ab && mode != "split"), "cooperative defaults");
    check(cfg.broadcast == (cfg.ab.profile ? BroadcastMode::direct_leaf : BroadcastMode::baseline),
          "cooperative broadcast migration");
    check(CooperativeConfig::ab_candidate().broadcast == BroadcastMode::direct_leaf &&
              BroadcastConfig{}.mode == BroadcastMode::baseline,
          "general tree defaults");
    cfg.split = mode == "split";
    if (cfg.split)
      cfg.schedule = CoopSchedule::baseline;
    cfg.ports = BankPortMode::shared;
    if (ab) {
      auto& a   = cfg.ab;
      a.profile = a.slow = true;
      a.responses        = mode == "ab_fifo" ? 8 : 16;
      a.a_slots          = 1;
      a.merged           = mode == "ab_merged";
      a.banks            = a.merged ? 64 : 8;
      a.shared_port      = true;
      if (mode == "ab_worker")
        a.a = APlacement::worker;
      if (mode == "ab_partition")
        a.a = APlacement::partition;
      a.b = a.merged            ? BDelivery::multicast
            : mode == "ab_fifo" ? BDelivery::separate
                                : BDelivery::replay;
    }
    if (local) {
      auto& a             = cfg.ab;
      a.a                 = APlacement::partition;
      a.b                 = BDelivery::multicast;
      a.a_slots           = 3;
      a.shared_port       = false;
      a.responses         = mode == "local_slot" ? 32 : 16;
      a.local.map         = mode == "local_slot"  ? LocalAMap::slot4
                            : mode == "local_row" ? LocalAMap::row8
                                                  : LocalAMap::skew8;
      a.local.shared_port = mode == "local_row";
      a.arbitration       = mode == "local_slot"   ? BlockArbitration::oldest
                            : mode == "local_skew" ? BlockArbitration::multicast
                                                   : BlockArbitration::rotate;
    }
    if (candidate) {
      cfg     = CooperativeConfig::ab_candidate();
      auto& a = cfg.ab;
      check(a.profile && a.local.registers && a.banks == 8 && a.local.map == LocalAMap::row4 &&
                a.local.read_ports == 2 && a.responses == 32 && a.age_bits == 5 &&
                a.arbitration == BlockArbitration::bank_tree,
            "operand candidate changed");
      a.slow           = true;
      a.grant_register = mode != "file_tree";
      if (mode == "file_row8") {
        a.local.map        = LocalAMap::row8;
        a.local.read_ports = 1;
        a.request_lines    = 4;
        a.responses        = 16;
        a.age_bits         = 3;
      }
    }
    if (multi) {
      cfg.trace_broadcast = true;
      cfg.broadcast       = mode == "multi_tree"                   ? BroadcastMode::shared_tree
                            : (capacity || mode == "multi_direct") ? BroadcastMode::direct_leaf
                            : mode == "multi_shared"               ? BroadcastMode::shared_leaf
                            : mode == "multi_folded"               ? BroadcastMode::folded
                                                                   : BroadcastMode::compact;
      cfg.leaf_pauses     = {
          {1, 1, 13, 4, 11}, {2, 4, 13, 4, 4}, {0, std::uint64_t{1} << 63, 17, 3, 7}};
    }
    if (capacity) {
      configure_capacity(cfg, tagged ? "3,3,3,16,4,4" : "2,2,2,8,3,2");
      if (stripe) {
        check(configure_stripes(cfg, mode.substr(7)), "invalid stripe");
        cfg.stages = 2;
      } else if (fixed)
        check(configure_fanout(cfg, mode), "invalid multicast");
      else if (issue)
        check(configure_issue(cfg, mode), "invalid issue group");
      else if (phase)
        check(configure_phase(cfg, mode.substr(6)), "invalid phase");
      else if (rows) {
        cfg.ab.b_return    = BReturn::parallel;
        cfg.ab.b_bank_rows = 5;
        cfg.ab.b_dynamic   = mode == "b_pool";
      } else if (registered)
        cfg.ab.b_return = mode == "b_parallel" ? BReturn::parallel : BReturn::serial;
      else if (tagged)
        cfg.ab.b_return = mode == "b_direct" ? BReturn::direct : BReturn::gated;
      cfg.ab.slow = true;
    }
    CoopBench b(cfg);
    b.input.write(request({128, 128, 16}, 19));
    b.valid.write(true);
    for (int i = 0; i < (ab ? 160 : 100); ++i) {
      b.half(false);
      const bool accepted = b.valid.read() && b.ready.read();
      b.half(true);
      if (accepted)
        b.valid.write(false);
      if (tagged && i >= 80) {
        const auto snap = b.dut.statistics();
        if (snap.writes && (registered ? snap.ab.direct.register_live > 0
                                       : snap.ab.direct.writes > snap.ab.direct.published))
          break;
      }
      if (cfg.ab.grant_register && i > 110) {
        auto st = b.dut.statistics();
        if (st.ab.cost.delayed_rows > st.ab.cost.response_rows)
          break;
      }
    }
    const auto pre = b.dut.statistics();
    check(pre.accepted == 1 && !pre.retired && pre.writes > 0, "reset missed in-flight work");
    if (cfg.ab.grant_register)
      check(pre.ab.cost.delayed_rows > pre.ab.cost.response_rows, "reset missed grants");
    b.flush();
    b.drained();
    const auto cleared = b.dut.statistics();
    check(!cleared.cycles && !cleared.accepted && !cleared.products && !cleared.writes,
          "reset counters");
    auto empty = [](const auto& m) {
      return !m.live_copies && !m.live_stages && !m.live_bindings && !m.pending;
    };
    check(!cleared.ab.local.reads && !cleared.ab.local.writes, "local A reset");
    if (multi) {
      for (auto& t : cleared.trees)
        check(!t.paused && !t.paused_valid && !t.pair_wait && !t.pair_split && !t.pending,
              "pause reset");
      check(pre.trees[0].paused_valid && pre.trees[1].paused_valid, "no pressure before reset");
    }
    if (capacity)
      check(pre.ab.capacity.b_overlap && !cleared.ab.capacity.b_overlap &&
                !cleared.ab.capacity.a_slots.occupied,
            "capacity monitor reset");
    if (tagged)
      check((registered ? pre.ab.direct.register_live && !cleared.ab.direct.register_live &&
                              !cleared.ab.direct.captured
                        : pre.ab.direct.writes > pre.ab.direct.published) &&
                !cleared.ab.direct.writes && !cleared.ab.direct.published &&
                !cleared.ab.direct.peak_tags,
            "pending B reset");
    check(empty(cleared.ab) && !cleared.ab.grants, "operand reset leak");
    std::size_t              delivered = 0;
    std::vector<MmaRequest>  inputs;
    std::vector<MmaResponse> outputs;
    std::size_t              words = 0, reads = 0, smem = 0, exports = 0;
    auto add = [&](std::size_t m, std::size_t n, bool overwrite, unsigned steps = 1) {
      for (unsigned i = 0; i < steps; ++i) {
        auto r =
            request({m, n, 16}, 103 + inputs.size(),
                    !i && overwrite ? AccumulatorMode::overwrite : AccumulatorMode::accumulate);
        r.tag      = inputs.size() % 3;
        r.steps    = steps;
        r.chain_id = 9;
        r.step     = i;
        if (i)
          r.c = outputs.back().d;
        auto e = reference(r);
        if (i) {
          r.c.clear();
          outputs.back().d.clear();
        }
        words += m * n;
        delivered += m * n * (cfg.ab.merged ? 6 : 1);
        if (!cfg.ab.merged)
          for (std::size_t col = 0; col < n; col += 32) {
            auto copies = cfg.ab.a == APlacement::panel ? std::min<std::size_t>(4, (n - col) / 8)
                          : cfg.ab.a == APlacement::worker && n - col > 8 ? 2
                                                                          : 1;
            delivered += m * 8 * copies;
          }
        if (!r.c.empty() || i)
          reads += m * n;
        smem += m / 32 * (256 * ((n + 31) / 32) + 8 * n);
        inputs.push_back(std::move(r));
        outputs.push_back(std::move(e));
      }
      exports += m * n;
    };
    if (mode == "shapes") {
      for (unsigned m : {64, 128})
        for (unsigned n = 8; n <= 256; n += 8)
          add(m, n, (m / 64 + n / 8) % 2);
    } else {
      if (ab) {
        add(64, 8, false);
        add(64, 32, false);
        add(64, 8, true);
        add(64, 40, true);
      }
      add(64, 256, false);
      add(64, 256, true);
      add(128, 24, true, 3);
      add(64, 8, false);
      add(128, 136, false, 2);
      add(64, 40, true);
    }
    std::size_t sent = 0, done = 0, stall = 0;
    for (unsigned cycle = 0; done < outputs.size(); ++cycle) {
      check(cycle < 200000, "timeout");
      b.valid.write(sent < inputs.size());
      if (sent < inputs.size())
        b.input.write(inputs[sent]);
      b.consuming.write(stall == 13 && cycle % 7);
      b.half(false);
      const bool accept = b.valid.read() && b.ready.read();
      if (stall && stall < 13)
        check(b.returning.read(), "valid dropped on stall");
      if (b.returning.read()) {
        check(done < sent && b.output.read() == outputs.at(done), "response data/order");
        if (b.consuming.read())
          ++done;
        else if (stall < 13)
          ++stall;
      }
      b.half(true);
      sent += accept;
    }
    b.drained();
    const auto st = b.dut.statistics();
    check(st.output_wait >= 13 && st.accepted == sent && sent == done && st.retired == done &&
              st.products == 16 * words && st.smem_reads == smem &&
              st.delivered_words == delivered && st.reads == reads && st.writes == words &&
              st.confirmed == words && st.exported == exports,
          "end-to-end accounting");
    if (multi) {
      std::uint64_t a = 0, b_extra = 0;
      for (std::uint64_t t = 0; t < st.cycles; ++t) {
        a += (t % 13 >= 11 || t % 13 < 2) + (t % 13 >= 4 && t % 13 < 8);
        b_extra += t % 17 >= 7 && t % 17 < 10;
      }
      check(st.trees[0].paused == a && st.trees[1].paused == a + b_extra,
            "phase, wrap or worker mask");
      for (auto& t : st.trees)
        check(t.paused_valid && t.paused_valid <= t.paused && (fixed || t.pair_split) &&
                  t.pair_split <= t.pair_wait && t.delivered == words && !t.pending,
              "multi-leaf accounting");
    }
    if (fixed)
      for (unsigned i = 0; i < 2; ++i)
        check(pre.trees[i].pending && !cleared.trees[i].land_credit && !cleared.trees[i].injected &&
                  st.trees[i].land_reads[1] && st.trees[i].land_rw,
              "landing reset and pressure");
    if (stripe)
      check(
          !cleared.ab.stripes.blocks && !cleared.ab.stripes.direct_rows &&
              (cfg.ab.feed == BlockFeed::whole || st.ab.stripes.early_dispatch) &&
              (!cfg.ab.bypass_a() || (pre.ab.stripes.direct_rows && st.ab.local.peak_writes == 4 &&
                                      st.ab.local.peak_bank_writes == 1)),
          "stripe pressure or reset");
    if (issue)
      check(st.held_local && (mode == "issue8" || (st.held_peer && st.paired_issues)),
            "missing issue pressure");
    if (capacity) {
      std::ostringstream keys, values;
      capacity_metrics(keys, values, cfg, st);
      if (tagged) {
        const auto& d = st.ab.direct;
        check(d.read_write && d.read_pairs &&
                  (mode == "b_gated" ? d.gated_wait : d.paused_writes && d.dual_publish),
              "B write and publication pressure");
        if (registered)
          check(d.overlap_writes && d.peak_registers &&
                    (mode != "b_serial" ? d.write_publish > 0 : !d.write_publish),
                "registered B pressure");
      }
      check(empty(st.ab) && (phase || cfg.ab.phase == SupplyPhase::global || st.ab.sink_wait) &&
                st.ab.capacity.b_reused && st.ab.capacity.b_spent &&
                (tagged || (st.ab.capacity.b_panels.full && st.ab.capacity.a_slots.full)),
            "capacity pressure");
    }
    if (ab)
      check(empty(st.ab) && st.ab.releases == words / 64 && st.ab.sink_wait,
            "operand cleanup/stall");
    if (candidate) {
      auto& m = st.ab;
      check(m.cost.reg_reads == m.a_root_lines && m.cost.reg_writes == m.local.writes &&
                m.cost.response_rows == m.grants &&
                m.cost.peak_request_lines <= cfg.ab.request_lines &&
                m.cost.delayed_rows == (cfg.ab.grant_register ? m.grants : 0) &&
                m.peak_reserved <= cfg.ab.responses,
            "lost register data or grants");
      if (mode == "file_row8")
        check(m.cost.age_clipped > 0, "age not stressed");
    }
    if (local) {
      auto& a = st.ab.local;
      check(a.reads == st.ab.a_root_unique && a.reads + a.broadcasts == st.ab.a_root_lines &&
                8 * a.writes == delivered - words && a.peak_bank_reads == cfg.ab.local.read_ports &&
                a.peak_bank_writes == 1 &&
                (mode != "local_row" || (a.rw_wait && a.read_wait && a.write_wait)),
            "local A accounting");
    }
    for (int i = 0; i < 4; ++i)
      check(st.partition_reads[i] == reads / 4 && st.partition_writes[i] == words / 4,
            "partition accounting");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
