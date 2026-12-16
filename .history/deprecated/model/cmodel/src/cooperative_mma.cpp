#include <bitset>
#include <map>
#include <tcmodel/cmodel/broadcast_network.hpp>
#include <tcmodel/cmodel/cooperative_mma.hpp>
#include <tcmodel/cmodel/dp_array.hpp>
#include <tcmodel/cmodel/hierarchical_reduction.hpp>
#include <tcmodel/cmodel/mma_scheduler.hpp>
#include <tcmodel/cmodel/operand_collector.hpp>
#include "global_transport.hpp"
#include "local_a_ports.hpp"
#include "operand_fabric.hpp"
#include "pipeline_links.hpp"
#include "reserved_fanout.hpp"
#include "tmem_a_reader.hpp"

namespace tcmodel {
OperandStudyConfig OperandStudyConfig::mainline() {
  OperandStudyConfig a;
  a.profile          = true;
  a.a                = APlacement::partition;
  a.b                = BDelivery::multicast;
  a.banks            = 8;
  a.responses        = 32;
  a.arbitration      = BlockArbitration::bank_tree;
  a.age_bits         = 5;
  a.local.map        = LocalAMap::row4;
  a.local.read_ports = 2;
  a.local.registers  = true;
  return a;
}
CooperativeConfig CooperativeConfig::ab_candidate() {
  return {};
}
CooperativeConfig CooperativeConfig::legacy_b() {
  CooperativeConfig cfg;
  cfg.ab        = {};
  cfg.broadcast = BroadcastMode::baseline;
  return cfg;
}
namespace {
void require(bool ok, const char* msg) {
  if (!ok)
    SC_REPORT_FATAL("tcmodel/CooperativeMma", msg);
}
MmaPipelineConfig worker_config(const CooperativeConfig& cfg) {
  if (!cfg.stages || cfg.stages > 8 || !cfg.contexts || cfg.contexts > 16 ||
      cfg.smem_bytes < 64 * 1024 || cfg.smem_bytes > 256 * 1024 || cfg.smem_bytes % 4 ||
      (cfg.ports != BankPortMode::shared && cfg.ports != BankPortMode::separate))
    throw std::invalid_argument("invalid cooperative MMA configuration");
  for (const auto& pause : cfg.leaf_pauses)
    if (!(pause.a | pause.b))
      throw std::invalid_argument("empty cooperative DP mask");
  if (cfg.issue_group != IssueGroup::independent &&
      ((cfg.issue_group != IssueGroup::pipeline && cfg.issue_group != IssueGroup::partition) ||
       cfg.split || !cfg.reuse || cfg.schedule != CoopSchedule::segment))
    throw std::invalid_argument("invalid cooperative issue group");
  if (cfg.fanout != FanoutMode::elastic &&
      ((cfg.fanout != FanoutMode::fixed && cfg.fanout != FanoutMode::short_credit) ||
       cfg.broadcast != BroadcastMode::direct_leaf || cfg.split || !cfg.reuse ||
       cfg.schedule != CoopSchedule::segment))
    throw std::invalid_argument("invalid reserved multicast configuration");
  const auto& ab = cfg.ab;
  const auto& io = cfg.transport;
  if (io.mode != TransportMode::resident &&
      ((io.mode != TransportMode::operands && io.mode != TransportMode::full) || !ab.profile ||
       !ab.b_first() || cfg.split || cfg.ideal || cfg.schedule != CoopSchedule::segment ||
       (io.bytes != 32 && io.bytes != 64 && io.bytes != 128) || io.latency > 4096 ||
       !io.outstanding || io.outstanding > 128))
    throw std::invalid_argument("invalid global transport configuration");
  if (cfg.hold_a && !cfg.tmem_a)
    throw std::invalid_argument("A reservation without TMEM A");
  if (cfg.tmem_a && (!ab.profile || !ab.b_first() || cfg.ideal || cfg.split ||
                     cfg.schedule != CoopSchedule::segment || cfg.stages < 2 || cfg.stages > 3))
    throw std::invalid_argument("TMEM A requires ordered B-first segment supply");
  if (ab.profile &&
      (cfg.split || !cfg.reuse || cfg.schedule != CoopSchedule::segment || !ab.a_slots ||
       ab.a_slots > 8 ||
       (ab.responses != 128 && ab.responses != 64 && ab.responses != 32 && ab.responses != 24 &&
        ab.responses != 16 && ab.responses != 8) ||
       (ab.banks && (!std::has_single_bit(ab.banks) || ab.banks < 4 || ab.banks > 64)) ||
       !ab.read_ports || ab.read_ports > 4 || (ab.shared_port && ab.read_ports != 1) ||
       (ab.merged && (ab.a != APlacement::panel || ab.b != BDelivery::multicast ||
                      (ab.banks && (ab.banks < 8 || (ab.banks < 64 && ab.read_ports < 2)))))))
    throw std::invalid_argument("invalid cooperative A/B experiment");
  if ((ab.local.enabled() || ab.arbitration != BlockArbitration::rotate) &&
      (!ab.profile || ab.merged || ab.a != APlacement::partition || ab.b != BDelivery::multicast ||
       ab.local.read_ports < 1 || ab.local.read_ports > 2 ||
       (ab.local.shared_port && ab.local.read_ports != 1)))
    throw std::invalid_argument("invalid local A port experiment");
  const bool tree   = ab.arbitration == BlockArbitration::bank_tree;
  const bool direct = ab.b_return != BReturn::payload;
  if ((ab.feed != BlockFeed::whole || ab.trace_stripes) &&
      (ab.feed < BlockFeed::whole || ab.feed > BlockFeed::direct_cast ||
       (ab.group_b() && ab.age_bits) || ab.phase != SupplyPhase::dynamic || !tree ||
       ab.grant_register || ab.b_return != BReturn::parallel || ab.b_bank_rows != 9 ||
       ab.b_dynamic || ab.local.map != LocalAMap::row4))
    throw std::invalid_argument("invalid stripe configuration");
  if ((ab.phase != SupplyPhase::dynamic &&
       (ab.phase > SupplyPhase::masked || ab.phase < SupplyPhase::global || !tree || ab.age_bits ||
        ab.grant_register || ab.b_return != BReturn::parallel || ab.b_bank_rows != 9 ||
        ab.b_dynamic)) ||
      (ab.b_dynamic && !ab.b_bank_rows) ||
      (ab.b_bank_rows && (ab.b_return != BReturn::parallel || ab.b_panels != 3 ||
                          ab.b_bank_rows < 4 || ab.b_bank_rows > 12)) ||
      (direct && ab.b_return != BReturn::direct && ab.b_return != BReturn::gated &&
       !ab.b_registered()) ||
      ((direct || ab.trace_capacity || ab.b_responses || ab.b_panels != 3) &&
       (!tree || ab.grant_register || ab.b_panels < 2 || ab.b_panels > 3 ||
        (ab.b_responses && ab.b_responses != 16 && ab.b_responses != 24 &&
         ab.b_responses != 32))) ||
      (tree && (!ab.local.registers || ab.banks != 8 || ab.shared_port || ab.read_ports != 1)) ||
      (!tree && (ab.grant_register || ab.age_bits)) || ab.age_bits > 8 ||
      (ab.request_lines != 16 &&
       (!ab.local.registers || (ab.request_lines != 4 && ab.request_lines != 8 &&
                                ab.request_lines != 12 && ab.request_lines != 14))) ||
      (ab.local.registers && (!ab.profile || ab.a_slots < 2 || ab.a_slots > 3 || cfg.stages < 2 ||
                              cfg.stages > 3 || ab.local.shared_port ||
                              !((ab.local.map == LocalAMap::row4 && ab.local.read_ports == 2) ||
                                (ab.local.map == LocalAMap::row8 && ab.local.read_ports == 1)))))
    throw std::invalid_argument("invalid operand register or grant configuration");
  const auto mode  = cfg.schedule;
  const bool small = mode == CoopSchedule::tags || mode == CoopSchedule::queue ||
                     mode == CoopSchedule::prefix || mode == CoopSchedule::paired ||
                     mode == CoopSchedule::forward;
  if ((mode != CoopSchedule::baseline && mode != CoopSchedule::segment && cfg.split) ||
      (cfg.head_tiles &&
       (mode != CoopSchedule::segment || cfg.split || cfg.head_tiles > cfg.stages)) ||
      (small
           ? (cfg.private_kib < 4 || cfg.private_kib > 32 || !std::has_single_bit(cfg.private_kib))
       : mode == CoopSchedule::resident ? (cfg.private_kib != 128 && cfg.private_kib != 256)
                                        : cfg.private_kib != 0) ||
      ((mode == CoopSchedule::forward || mode == CoopSchedule::prefix ||
        mode == CoopSchedule::resident || mode == CoopSchedule::paired) &&
       !cfg.single))
    throw std::invalid_argument("invalid private accumulator experiment");
  auto c = MmaPipelineConfig::tcgen05_fp16();
  if (mode == CoopSchedule::queue || mode == CoopSchedule::tags)
    c.hierarchy.write_tags = std::min<std::size_t>(1024, 128 + cfg.private_kib * 32);
  if (ab.local.registers)
    c.queues.operands = 4 * ab.b_panels;
  c.contexts              = cfg.contexts;
  c.instruction_slots     = 2;
  c.hierarchy.frames      = 35;
  c.tmem.mode             = cfg.ports;
  c.shared.read_bandwidth = 16;
  c.shared.capacity       = cfg.smem_bytes;
  const Fp16SmemLayout k32{{SmemMajor::k, SmemSwizzle::sw32}};
  c.smem_operands = MmaPipelineConfig::SmemOperands{k32, k32};
  c.validate();
  return c;
}
BankedMemoryConfig smem_config(const MmaPipelineConfig& c) {
  auto s           = c.shared;
  s.read_bandwidth = 32;
  s.clients        = 1;
  return s;
}

// A worker owns the usual compute path, but neither a matrix allocator nor
// an instruction controller. Its C and D ports terminate at one partition.
struct Worker final : sc_core::sc_module {
  sc_core::sc_in<bool>                               clk{"clk"}, reset{"reset"};
  MmaScheduler                                       scheduler;
  OperandCollector                                   operands;
  DpArray                                            dp;
  HierarchicalReduction                              roots;
  detail::MemoryLinks                                a, b;
  PipelineChannel<MmaContext>                        commands;
  PipelineChannel<MmaIssue>                          issues;
  PipelineChannel<MmaCommit>                         commits;
  PipelineChannel<MmaBatch>                          batches, announcements;
  PipelineChannel<OperandPanelRelease>               releases{"releases"};
  sc_core::sc_vector<PipelineChannel<OperandFlit>>   ar{"ar"}, br{"br"}, al{"al"}, bl{"bl"};
  sc_core::sc_vector<BroadcastNetwork>               an{"an"}, bn{"bn"};
  sc_core::sc_vector<PipelineChannel<ComputeResult>> results{"results"};
  std::vector<std::unique_ptr<detail::FrameLinks>>   frames;
  detail::OperandEndpoint                            ep;
  std::array<std::vector<std::unique_ptr<detail::ReservedFanout>>, 2> fixed;
  Worker(sc_core::sc_module_name name, const MmaPipelineConfig& c, TmemPort& port,
         const OperandStudyConfig& opt, std::size_t i, BroadcastMode mode, bool pause,
         BDirectStats& direct_stats, FanoutMode fanout, std::array<OperandTreeStats, 2>& trees)
      : sc_module(name),
        scheduler("scheduler", c),
        operands("operands", c),
        dp("dp", c),
        roots("roots", c),
        a("a", c.memory_link_depth(), opt.profile ? opt.responses : 0,
          opt.profile ? 8 * opt.request_lines : 0),
        b("b", c.memory_link_depth(), opt.profile ? opt.b_depth() : 0,
          opt.profile ? 8 * opt.request_lines : 0),
        commands("commands", c.queues.commands),
        issues("issues", 16),
        commits("commits", c.completion_depth()),
        batches("batches"),
        announcements("announcements", c.queues.operands + 2) {
    if (pause && !i)
      dp.study_pause_b0();
    auto links = [&](auto& channels, std::size_t count, bool reduced) {
      channels.init(count, [&](const char* n, std::size_t) {
        return new PipelineChannel<OperandFlit>(n, reduced ? 1 : c.link_depth);
      });
    };
    links(ar, 4, mode == BroadcastMode::root_one);
    links(br, 2, mode == BroadcastMode::root_one);
    const bool elastic = fanout == FanoutMode::elastic;
    if (elastic) {
      links(al, 8, mode == BroadcastMode::edge_one);
      links(bl, 8, mode == BroadcastMode::edge_one);
    } else {
      for (unsigned side = 0; side < 2; ++side)
        for (auto& link : side ? br : ar)
          fixed[side].push_back(std::make_unique<detail::ReservedFanout>(
              link, trees[side], side ? 4 : 2, fanout == FanoutMode::short_credit));
    }
    if (opt.profile) {
      if (opt.b_return != BReturn::payload)
        ep.direct = std::make_unique<detail::DirectB>(opt.b_depth() / 8, direct_stats);
      if (opt.b_bank_rows)
        for (unsigned k = 0; k < 2; ++k)
          ep.direct->banks[k].emplace(opt.b_bank_rows, opt.b_dynamic, direct_stats.rows[2 * i + k]);
      if (opt.trace_capacity)
        ep.monitor.emplace();
      ep.retained = opt.a != APlacement::panel;
      ep.packed   = opt.local.registers;
      ep.merged   = opt.merged;
      ep.slow     = opt.slow && !i;
      operands.attach(ep);
    }
    auto bind = [&](auto& mod) {
      mod.clk(clk);
      mod.reset(reset);
    };
    bind(scheduler);
    bind(operands);
    bind(dp);
    bind(roots);
    scheduler.commands(commands);
    scheduler.batches(batches);
    scheduler.announcements(announcements);
    dp.announcements(announcements);
    dp.issues(issues);
    operands.batches(batches);
    operands.panel_releases(releases);
    scheduler.panel_releases(releases);
    operands.a_reads(a.reads);
    operands.b_reads(b.reads);
    operands.a_results(a.read_results);
    operands.b_results(b.read_results);
    auto networks = [&](auto& networks, auto& signals, std::size_t leaves) {
      networks.init(signals.size(), [&](const char* n, std::size_t) {
        return new BroadcastNetwork(n, {leaves, c.broadcast_fanout, c.broadcast_width,
                                        c.broadcast_latency, c.link_depth, mode});
      });
      for (std::size_t i = 0; i < signals.size(); ++i) {
        bind(networks[i]);
        networks[i].input(signals[i]);
      }
    };
    if (elastic) {
      networks(an, ar, 2);
      networks(bn, br, 4);
    }
    for (unsigned i = 0; i < 4; ++i)
      operands.a_roots[i](ar[i]);
    for (unsigned i = 0; i < 2; ++i)
      operands.b_roots[i](br[i]);
    results.init(8, [&](const char* n, std::size_t) {
      return new PipelineChannel<ComputeResult>(n, c.hierarchy.fifo[0]);
    });
    for (unsigned i = 0; i < 8; ++i) {
      if (elastic) {
        an[i / 2].outputs[i % 2](al[i]);
        bn[i % 2].outputs[i / 2](bl[i]);
        dp.a_inputs[i](al[i]);
        dp.b_inputs[i](bl[i]);
      } else {
        dp.a_inputs[i](fixed[0][i / 2]->tap(i % 2));
        dp.b_inputs[i](fixed[1][i % 2]->tap(i / 2));
      }
      dp.results[i](results[i]);
      frames.push_back(std::make_unique<detail::FrameLinks>("local" + std::to_string(i)));
      auto& f = *frames.back();
      scheduler.frames[i](f.frames);
      scheduler.frame_results[i](f.frame_results);
      scheduler.capacity[i](f.capacity);
      dp.reservations[i](f.reservations);
      dp.reserved[i](f.reserved);
      roots.frames[i](f.frames);
      roots.frame_results[i](f.frame_results);
      roots.capacity[i](f.capacity);
      roots.reservations[i](f.reservations);
      roots.reserved[i](f.reserved);
      roots.inputs[i](results[i]);
    }
    roots.c_reads(port.reads);
    roots.c_results(port.read_results);
    roots.d_writes(port.writes);
    roots.d_results(port.write_results);
    roots.completions(commits);
  }
};
// A dependent instruction can outlive its predecessor and its external tag.
// Only the acknowledgement bitmap and the retirement fence survive.
struct Progress {
  std::array<unsigned, 32> acks{};
  bool                     retired{};
};
struct Instruction {
  detail::GlobalCommand     io;
  CooperativePhases         phases;
  std::shared_ptr<Progress> progress = std::make_shared<Progress>(), previous, consumer;
  std::size_t               step{}, paired_from{SIZE_MAX};
  std::size_t tile_words(std::size_t i) const {
    return 32 * std::min<std::size_t>(32, t.shape.n - (i % strips()) * 32);
  }
  OperandSource     source{};
  TmemAllocation    operand;
  TmemLayout        a_layout;
  std::size_t       copy_sent{}, copy_acks{};
  std::bitset<1024> acknowledged;  // Duplicate-tag assertion only.
  bool ts() const { return source != OperandSource::smem; }
  bool copy() const { return source == OperandSource::copy_to_tmem; }
  bool readable() const { return operand.generation && (!copy() || copy_acks == t.shape.m * 8); }
  std::size_t bias() const { return source == OperandSource::tmem ? t.shape.m * 32 : 0; }
  MmaTiming      t;
  TmemAllocation allocation;
  TmemLayout     layout;
  std::size_t    base{}, next{}, group{}, confirmed{};
  std::uint64_t  chain{};
  bool           intermediate{}, overwrite{};
  std::size_t strips() const { return (t.shape.n + 31) / 32; }
  std::size_t tiles() const { return t.shape.m / 32 * strips(); }
  bool done() const { return confirmed == t.shape.m * t.shape.n; }
};
struct Chain {
  TmemAllocation            allocation, operand;
  Shape                     shape;
  std::size_t               steps, next, group;
  std::shared_ptr<Progress> progress;
};
struct Slot {
  Instruction*    parent;
  std::uint64_t   sequence;
  std::size_t     tile{};
  std::bitset<64> written{};
  unsigned        issued{};
};
// Addresses seen by collectors are stage-local 256-byte stripes. K-major
// SW32 repeats every stripe, so both memory levels use exactly the same bits.
struct Panel {
  std::size_t row, col, a, b;
};
struct TileBuffer {
  Instruction*                     parent{};
  std::uint64_t                    serial{};
  std::size_t                      tile{};
  std::vector<std::size_t>         bases;
  std::array<std::deque<Panel>, 8> tasks;
  std::vector<std::uint32_t>       data;
  std::size_t                      sent{}, received{}, remaining{};
  detail::StripeState              stripes;
  std::size_t words() const { return bases.size() * 64; }
  std::array<unsigned, 4> queued{}, committed{};
  std::bitset<4>          a_visible;
  std::uint64_t           a_complete{no_cycle}, b_complete{no_cycle};
  std::size_t smem_words() const { return words() - (parent->ts() ? 256 : 0); }
  bool readable(std::size_t stripe) const {
    return stripe < visible || (parent->ts() && stripes.logical.at(stripe) < 4 &&
                                a_visible.test(stripes.logical.at(stripe)));
  }
  bool loaded() const {
    return received == smem_words() && (!parent->ts() || a_complete != no_cycle);
  }
  void track_load(std::uint64_t now, TmemAStats& stats) {
    if (received == smem_words())
      b_complete = std::min(b_complete, now);
    if (loaded()) {
      filled = now;
      if (!tile)
        parent->phases.first_loaded = now;
      if (parent->ts()) {
        stats.a_before_b += a_complete < b_complete;
        stats.b_before_a += b_complete < a_complete;
        stats.simultaneous += a_complete == b_complete;
        auto skew = now - std::min(a_complete, b_complete);
        stats.arrival_skew += skew;
        stats.maximum_skew = std::max(stats.maximum_skew, skew);
      }
    }
  }
  // The conflict-free SMEM stream is checked in order. Only the committed
  // prefix at the start of this cycle is eligible for arbitration.
  std::size_t   visible{};
  std::uint64_t start{}, dispatched{no_cycle}, ready{no_cycle}, filled{no_cycle}, grant{no_cycle};
  bool can_dispatch(BlockFeed feed, std::size_t i) const {
    switch (feed) {
      case BlockFeed::whole:
        return loaded();
      case BlockFeed::pair_ready: {
        const auto& p = tasks[i].front();
        return visible > std::max(p.a, p.b);
      }
      case BlockFeed::first_ready:
        return visible != 0;
      default:
        return true;
    }
  }
};
}

struct CooperativeMma::Impl {
  CooperativeConfig                               cfg;
  MmaPipelineConfig                               c;
  TensorMemory                                    tmem;
  BankedMemory                                    smem;
  detail::MemoryLinks                             bus{"smem_port", 128};
  sc_core::sc_vector<Worker>                      workers{"worker"};
  std::deque<Instruction>                         queue;  // Stable references until retirement.
  std::map<std::uint64_t, Chain>                  chains;
  std::array<std::vector<std::optional<Slot>>, 8> slots;
  std::vector<std::optional<TileBuffer>>          stages;
  std::uint64_t                                   serial{};
  std::size_t                                     next_fetch_group{};
  std::size_t                                     group{};
  std::optional<Instruction>                      staged;
  CooperativeStatistics                           stats;
  sc_core::sc_event                               changed;
  detail::OperandFabric<decltype(stages), decltype(workers)> fabric;
  std::array<detail::LocalAPorts, 4>                         local;
  detail::TmemAReader                                        reader;
  detail::GlobalTransport                                    transport;
  explicit Impl(CooperativeConfig options)
      : cfg(options),
        c(worker_config(cfg)),
        tmem("tmem", c.tmem,
             cfg.transport.mode == TransportMode::full ? 5
             : cfg.tmem_a                              ? 4
             : cfg.peer                                ? 3
                                                       : 2,
             c.memory_link_depth(), true, true, !cfg.split),
        smem("smem", smem_config(c)),
        stages(cfg.stages),
        fabric(cfg.ab, stats, stages, workers) {
    bus.bind(smem);
    if (!cfg.split) {
      const bool resident = cfg.schedule == CoopSchedule::resident;
      const bool forward =
          cfg.schedule == CoopSchedule::forward || cfg.schedule == CoopSchedule::prefix;
      for (auto& part : tmem.partitions)
        part.study(resident  ? 8192
                   : forward ? cfg.private_kib * 64
                             : 0,
                   resident  ? cfg.private_kib / 128
                   : forward ? 1
                             : 0,
                   cfg.schedule == CoopSchedule::queue ? cfg.private_kib * 32 : 0, cfg.ideal,
                   cfg.observe_write);
    }
    workers.init(8, [&](const char* n, std::size_t i) {
      slots[i].resize(cfg.contexts);
      auto worker = std::make_unique<Worker>(n, c, tmem.partitions[i / 2].ports[i % 2], cfg.ab, i,
                                             cfg.broadcast, cfg.pause_leaf, stats.ab.direct,
                                             cfg.fanout, stats.trees);
      for (auto pause : cfg.leaf_pauses) {
        pause.a = (pause.a >> (8 * i)) & 255;
        pause.b = (pause.b >> (8 * i)) & 255;
        if (pause.a | pause.b)
          worker->dp.study_pause(pause);
      }
      if (cfg.ab.local.enabled())
        worker->ep.local = &local[i / 2];
      return worker.release();
    });
    if (cfg.issue_group == IssueGroup::pipeline)
      for (auto& w : workers)
        w.dp.study_group_issue();
    if (cfg.issue_group == IssueGroup::partition)
      for (unsigned i = 0; i < 8; i += 2)
        workers[i].dp.study_group_issue(&workers[i + 1].dp);
  }
  void sample_trees() {
    std::uint64_t total = 0, physical = 0;
    for (unsigned side = 0; side < 2; ++side) {
      std::uint64_t                leaf = 0, branch = 0;
      auto&                        t = stats.trees[side];
      std::array<std::uint64_t, 5> used{};
      for (auto& w : workers) {
        for (auto& link : side ? w.br : w.ar)
          used[0] += link.committed();
        for (auto& link : side ? w.bl : w.al)
          used[4] += link.committed();
        for (auto& f : w.fixed[side]) {
          used[1] += f->in_flight();
          used[3] += f->pending_reads();
          leaf += f->live();
        }
        for (auto& tree : side ? w.bn : w.an) {
          auto n = tree.occupancy();
          leaf += tree.physical_leaves();
          branch += cfg.broadcast == BroadcastMode::shared_tree ? tree.physical_branches() : n[1];
          for (unsigned k = 0; k < 3; ++k)
            used[k + 1] += n[k];
        }
      }
      std::uint64_t sum = 0;
      for (unsigned k = 0; k < 5; ++k) {
        sum += used[k];
        t.slot_cycles[k] += used[k];
        t.peak[k] = std::max(t.peak[k], used[k]);
      }
      t.peak_total = std::max(t.peak_total, sum);
      total += sum;
      t.physical_leaf_cycles += leaf;
      t.physical_leaf_peak = std::max(t.physical_leaf_peak, leaf);
      t.physical_branch_cycles += branch;
      t.physical_branch_peak = std::max(t.physical_branch_peak, branch);
      physical += sum - used[3] - used[2] + leaf + branch;
    }
    stats.peak_physical_broadcast = std::max(stats.peak_physical_broadcast, physical);
    stats.peak_broadcast          = std::max(stats.peak_broadcast, total);
  }
  bool legal(const MmaRequest& r) const {
    const auto [m, n, k] = r.shape;
    if ((cfg.transport.mode == TransportMode::full && r.a_source == OperandSource::tmem) ||
        (r.a_source != OperandSource::smem &&
         (!cfg.tmem_a ||
          (r.a_source != OperandSource::tmem && r.a_source != OperandSource::copy_to_tmem))) ||
        !is_tcgen05_fp16(r.shape) || !r.steps || r.step >= r.steps ||
        (r.mode != AccumulatorMode::accumulate && r.mode != AccumulatorMode::overwrite) ||
        r.a.size() != m * k || r.b.size() != n * k ||
        r.c.size() != (r.step || r.mode == AccumulatorMode::overwrite ? 0 : m * n))
      return false;
    if (r.steps == 1)
      return true;
    auto it = chains.find(r.chain_id);
    if (!r.step)
      return it == chains.end();
    if (it == chains.end())
      return false;
    const auto& h = it->second;
    return r.mode == AccumulatorMode::accumulate && r.steps == h.steps && r.step == h.next &&
           m == h.shape.m && n == h.shape.n;
  }
  bool fits(const MmaRequest& r) const {
    return tmem.fits_operands(
        tcgen05_columns(r.shape), r.shape.m == 64,
        cfg.tmem_a && (cfg.hold_a || r.steps > 1 || r.a_source != OperandSource::smem));
  }
  std::size_t smem_bytes(const MmaRequest& r) const {
    return c.resident_bytes(r.shape) - (r.a_source == OperandSource::tmem ? r.shape.m * 32 : 0);
  }
  bool eligible(const MmaRequest& r) const {
    return queue.size() < 2 && (staged || smem.can_allocate(smem_bytes(r))) &&
           (r.step ? (cfg.schedule != CoopSchedule::baseline ||
                      chains.at(r.chain_id).progress->retired)
                   : ((!cfg.single || (chains.empty() && queue.empty())) && fits(r)));
  }
  void stage_head(const MmaRequest& r) {
    // Only the last instruction of a chain can unblock a fresh allocation.
    // The second descriptor is not an accepted command and owns no C/D.
    if (!cfg.head_tiles || staged || r.step || queue.size() != 1 || queue.front().intermediate ||
        queue.front().next != queue.front().tiles() || !chains.empty() ||
        !smem.can_allocate(smem_bytes(r)))
      return;
    auto& p       = staged.emplace();
    p.t.staged_at = stats.cycles;
    p.t.sequence  = stats.accepted;
    p.t.shape     = r.shape;
    initialize_ab(p, r);
  }
  void accept(const MmaRequest& r) {
    auto& p = queue.emplace_back();
    if (staged) {
      require(!r.step && r.shape.m == staged->t.shape.m && r.shape.n == staged->t.shape.n,
              "invalid staged command");
      p = std::move(*staged);
      for (auto& s : stages) {
        if (!s || s->parent != &*staged)
          continue;
        s->parent = &p;
        p.t.staged_blocks += s->loaded();
      }
      staged.reset();
    } else
      initialize_ab(p, r);
    auto& t       = p.t;
    t.tag         = r.tag;
    t.shape       = r.shape;
    t.sequence    = stats.accepted++;
    t.accepted    = stats.cycles;
    t.first_issue = t.compute_done = no_cycle;
    const auto m = r.shape.m, n = r.shape.n;
    p.chain        = r.chain_id;
    p.step         = r.step;
    p.overwrite    = r.mode == AccumulatorMode::overwrite;
    p.intermediate = r.step + 1 < r.steps;
    if (!r.step) {
      p.group = group;
      if (cfg.split)
        group ^= 1;
      p.allocation = tmem.allocate(tcgen05_columns(r.shape), (t.sequence << 2) | p.group, m == 64);
      if (cfg.tmem_a && (cfg.hold_a || r.steps > 1 || p.ts())) {
        p.operand = tmem.allocate(TmemGeometry::granule, (t.sequence << 2) | 3, m == 64);
        ++stats.tmem_a.reservations;
      }
    } else {
      auto& h      = chains.at(r.chain_id);
      p.group      = h.group;
      p.allocation = h.allocation;
      p.operand    = h.operand;
      p.previous   = h.progress;
      t.handoff    = !p.previous->retired;
      // Pair steps only after the consumer has a real input slot. Already
      // dispatched producer tiles continue via TMEM, including late arrivals.
      if ((cfg.schedule == CoopSchedule::paired || cfg.schedule == CoopSchedule::forward) &&
          r.step % 2 && t.handoff) {
        auto& prev = queue.front();
        require(prev.progress == p.previous, "wrong adjacent pair");
        p.paired_from = prev.paired_from =
            (prev.t.first_dispatch == no_cycle && prev.next <= cfg.private_kib / 4) ? 0 : prev.next;
        prev.consumer = p.progress;
      }
      chains.erase(r.chain_id);
    }
    if (p.intermediate)
      chains.emplace(p.chain, Chain{p.allocation, p.operand, r.shape, r.steps, r.step + 1, p.group,
                                    p.progress});
    if (p.ts()) {
      p.a_layout = tmem_a_layout(r.shape, p.operand, r.step % 2);
      if (p.copy())
        ++stats.tmem_a.copied;
      else {
        tmem.initialize(p.operand, p.a_layout, pack_tmem_a(r.shape, r.a));
        ++stats.tmem_a.resident;
      }
    }
    p.layout = tcgen05_layout(r.shape, p.allocation.lanes == TmemLanes::high ? 16 : 0);
    if (cfg.transport.mode == TransportMode::full && !p.intermediate)
      p.io.image.d.resize(m * n);
    if (!r.step && !p.overwrite) {
      if (cfg.transport.mode == TransportMode::full)
        p.io.image.c = r.c;
      else
        tmem.initialize(p.allocation, p.layout, r.c);
      stats.initialized += m * n;
    }
  }
  void initialize_ab(Instruction& p, const MmaRequest& r) {
    const auto [m, n, k] = r.shape;
    p.t.shape            = r.shape;
    p.source             = r.a_source;
    const auto size      = smem_bytes(r);
    p.base               = smem.allocate(size);
    std::vector<std::uint32_t> data(size / 4);
    auto                       put = [&](std::size_t address, Fp16Bits v) {
      data.at((address - p.base) / 4) |= std::uint32_t{v} << ((address % 4) * 8);
    };
    const auto a = c.smem_operands->a.descriptor(p.base);
    const auto b = c.smem_operands->b.descriptor(p.base + m * 32 - p.bias());
    if (!p.bias())
      for (std::size_t i = 0; i < m * k; ++i)
        put(fp16_smem_address(a, SmemMajor::k, i / k, i % k), r.a[i]);
    for (std::size_t i = 0; i < n * k; ++i)
      put(fp16_smem_address(b, SmemMajor::k, i % n, i / n), r.b[i]);
    if (cfg.transport.mode == TransportMode::resident)
      smem.initialize(p.base, data);
    else
      p.io.image.operands = std::move(data);
  }
  void retire() {
    auto& p = queue.front();
    require(p.done() && p.t.dp_count == p.confirmed && p.next == p.tiles(),
            "retire before all DP issues and D acks");
    smem.release(p.base);
    p.progress->retired = true;
    if (!p.intermediate) {
      stats.exported += p.confirmed;
      tmem.release(p.allocation);
      if (p.operand.generation)
        tmem.release(p.operand);
    }
    p.t.retired = stats.cycles;
    stats.timings.push_back(p.t);
    stats.phases.push_back(p.phases);
    ++stats.retired;
    queue.pop_front();
  }
  void prepare() {
    auto dest = std::find(stages.begin(), stages.end(), std::nullopt);
    if (dest == stages.end())
      return;
    // In split mode issue tiles round-robin across the two groups. Within a
    // group always select the oldest instruction with unfetched tiles.
    auto pending = queue.end();
    for (auto it = queue.begin(); it != queue.end(); ++it) {
      if (it->next == it->tiles())
        continue;
      if (pending == queue.end())
        pending = it;
      if (it->group == next_fetch_group) {
        pending = it;
        break;
      }
    }
    if (pending == queue.end() &&
        (!staged || staged->next >= std::min(cfg.head_tiles, staged->tiles())))
      return;
    if (queue.size() == 2 && queue.front().consumer) {
      auto& head = queue.front();
      auto& tail = queue.back();
      // Alternate W producer tiles with W matching consumer tiles. A ring
      // slot is recycled only after the previous consumer tile is confirmed.
      const auto w = cfg.private_kib / 4;
      if (tail.next < head.paired_from || head.next == head.tiles() ||
          (head.next - head.paired_from) / w > (tail.next - head.paired_from) / w)
        pending = std::next(queue.begin());
    }
    auto& p = pending == queue.end() ? *staged : *pending;
    require(p.next < p.tiles(), "paired prefetch overflow");
    if (!p.io.operands_ready()) {
      ++stats.transport.input_wait;
      return;
    }
    if (cfg.split)
      next_fetch_group = 1 - p.group;
    auto& s         = dest->emplace();
    s.start         = stats.cycles;
    s.parent        = &p;
    s.tile          = p.next;
    s.serial        = serial++;
    const auto col0 = p.next % p.strips() * 32, local = p.next / p.strips() * 8;
    auto       stripe = [&](std::size_t base) {
      if (cfg.reuse) {
        auto it = std::find(s.bases.begin(), s.bases.end(), base);
        if (it != s.bases.end())
          return static_cast<std::size_t>(it - s.bases.begin());
      }
      s.bases.push_back(base);
      return s.bases.size() - 1;
    };
    const auto [m, n, k] = p.t.shape;
    if (cfg.ab.b_first())
      for (auto col = col0; col < std::min(col0 + 32, n); col += 8)
        stripe(p.base + (m + col) * 32);
    for (unsigned d = 0; d < 4; ++d) {
      const auto row = d * (m / 4) + local;
      for (auto col = col0; col < std::min(col0 + 32, n); col += 8) {
        // Rotate the first worker across row stripes for single-panel tails.
        auto i = 2 * d + (cfg.split ? p.group : ((local / 8 + col / 8) % 2));
        s.tasks[i].push_back(
            {row, col, stripe(p.base + row * 32), stripe(p.base + (m + col) * 32)});
        if (cfg.ab.profile) {
          const auto& panel = s.tasks[i].back();
          fabric.add(s, i, panel.a, panel.b, d, 4 + (col - col0) / 8);
        } else
          s.remaining += 128;
      }
    }
    // B-first places all four A stripes after the B prefix. In direct
    // mode A has no backing in the shared block, even while being filled.
    s.data.resize(s.words() - (cfg.ab.bypass_a() ? 256 : 0));
    ++p.next;
    ++stats.tiles;
    stats.peak_stages =
        std::max(stats.peak_stages,
                 static_cast<std::size_t>(std::count_if(
                     stages.begin(), stages.end(), [](const auto& x) { return x.has_value(); })));
  }
  // One SMEM interface. A tag is unique until all reads of that stage have
  // returned. A stage cannot be recycled before the last collector response.
  void fetch(bool writing) {
    TileBuffer* s = nullptr;
    for (auto& entry : stages)
      if (entry && entry->sent < entry->smem_words() && (!s || entry->serial < s->serial))
        s = &*entry;
    if (writing && s)
      ++stats.transport.issue_wait;
    if (!writing && !(cfg.tmem_a && reader.copy(*this)) && s) {
      for (unsigned n = 0; n < 32 && s->sent < s->smem_words(); ++n) {
        const auto word = s->sent;
        if (cfg.ab.bypass_a() && word >= s->data.size() && word % 64 == 0 &&
            !fabric.reserve_a(*s, 2 * s->stripes.logical.at(word / 64))) {
          ++stats.ab.stripes.reserve_wait;
          break;
        }
        const auto address = s->bases[word / 64] + (word % 64) * 4 - s->parent->bias();
        if (!bus.reads.send({s->serial * 2048 + word, address, 0}))
          break;
        if (!s->sent && !s->tile)
          s->parent->phases.first_fetch = stats.cycles;
        ++s->sent;
      }
    }
    MemoryResponse               r;
    std::array<std::uint32_t, 8> line{};
    unsigned                     count = 0;
    for (; count < 32 && bus.read_results.receive(r); ++count) {
      if (cfg.tmem_a && reader.forward(*this, r))
        continue;
      auto found = std::find_if(stages.begin(), stages.end(),
                                [&](const auto& t) { return t && t->serial == r.tag / 2048; });
      require(found != stages.end(), "stale tile response");
      auto&      t    = **found;
      const auto word = r.tag % 2048;
      require(word < t.sent && r.address == t.bases[word / 64] + (word % 64) * 4 - t.parent->bias(),
              "wrong SMEM stripe");
      if (cfg.ab.feed != BlockFeed::whole || cfg.ab.trace_stripes)
        require(word == t.received && word % 8 == count % 8, "nonsequential SMEM fill");
      if (cfg.ab.bypass_a() && word >= t.data.size()) {
        line[word % 8] = r.value;
        if (word % 8 == 7)
          fabric.fill_a(t, word / 64, word % 64 / 8, line);
      } else {
        if (cfg.ab.profile)
          fabric.fill(found - stages.begin(), word);
        t.data.at(word) = r.value;
      }
      ++t.received;
      if (t.received == 64)
        t.ready = std::min(t.ready, stats.cycles + 1);
      if (t.received == t.smem_words())
        t.track_load(stats.cycles, stats.tmem_a);
    }
    if (cfg.ab.bypass_a())
      require(count % 8 == 0, "fragmented direct A line");
  }
  void dispatch(std::size_t i) {
    auto& worker = workers[i];
    if (!worker.commands.free())
      return;
    auto free = std::find(slots[i].begin(), slots[i].end(), std::nullopt);
    if (free == slots[i].end())
      return;
    std::size_t j = stages.size();
    for (std::size_t k = 0; k < stages.size(); ++k)
      if (stages[k] && !stages[k]->tasks[i].empty() &&
          (j == stages.size() || stages[k]->serial < stages[j]->serial))
        j = k;
    if (j == stages.size() || !stages[j]->can_dispatch(cfg.ab.feed, i))
      return;
    auto& stage = *stages[j];
    auto& p     = *stage.parent;
    if (!p.allocation.generation || !p.io.c_ready())
      return;  // Preloaded, still awaiting handshake.
    const auto tile = stage.tile;
    const bool pair = tile >= p.paired_from;
    if (p.previous &&
        (cfg.schedule == CoopSchedule::prefetch ? !p.previous->retired
                                                : p.previous->acks[tile] != p.tile_words(tile))) {
      ++stats.dependency_wait;
      return;
    }
    const auto window = cfg.private_kib / 4;
    if (pair && p.consumer && tile >= p.paired_from + window &&
        p.consumer->acks[tile - window] != p.tile_words(tile - window)) {
      ++stats.ring_wait;
      return;
    }
    if (cfg.ab.profile && !fabric.bind(stage, i, stats.panels))
      return;
    if (stage.dispatched == no_cycle)
      stage.dispatched = stats.cycles;
    auto panel = stage.tasks[i].front();
    stage.tasks[i].pop_front();
    MmaContext ctx;
    ctx.slot      = free - slots[i].begin();
    ctx.sequence  = stats.panels++;
    ctx.shape     = {8, 8, 16};
    ctx.tree_size = ctx.groups = ctx.leaves = 1;
    ctx.accepted                            = stats.cycles;
    ctx.overwrite                           = p.overwrite;
    ctx.a                                   = (j * 32 + panel.a) * 256;
    ctx.b                                   = (j * 32 + panel.b) * 256;
    ctx.allocation                          = p.allocation;
    ctx.instruction                         = p.t.sequence;
    ctx.step                                = p.step;
    const auto offset                       = static_cast<std::uint32_t>((panel.col % 32) / 8 * 64);
    if (cfg.schedule == CoopSchedule::resident) {
      auto word = [&](std::size_t step) {
        return static_cast<std::uint32_t>(tile * 256 + offset +
                                          8192 * (step % (cfg.private_kib / 128)));
      };
      if (p.step)
        ctx.private_c = word(p.step - 1);
      if (p.intermediate)
        ctx.private_d = word(p.step);
    } else if (cfg.schedule == CoopSchedule::prefix && tile < window) {
      const auto word = static_cast<std::uint32_t>(tile * 256 + offset);
      if (p.step)
        ctx.private_c = word;
      if (p.intermediate)
        ctx.private_d = word;
    } else if (pair && cfg.schedule == CoopSchedule::forward) {
      const auto word =
          static_cast<std::uint32_t>(((tile - p.paired_from) % window) * 256 + offset);
      if (p.consumer)
        ctx.private_d = word;
      else
        ctx.private_c = word;
    }
    const auto origin = p.layout.address(p.allocation, panel.row * p.t.shape.n + panel.col);
    require(origin.partition() == i / 2, "cross-partition dispatch");
    ctx.layout = {origin.lane, panel.col, 8, 8};
    *free      = Slot{&p, ctx.sequence, tile};
    if (!p.phases.tile_dispatch[tile])
      p.phases.tile_dispatch[tile] = stats.cycles;
    ++p.phases.panels[i];
    p.phases.last_dispatch = stats.cycles;
    if (p.t.first_dispatch == no_cycle)
      p.t.first_dispatch = stats.cycles;
    require(worker.commands.send(ctx), "worker command credit mismatch");
  }
  // Two 8-word paths per worker, with a registered response. This models
  // replicated read access to a loaded tile, not extra physical SMEM ports.
  void serve(detail::MemoryLinks& link) {
    MemoryRequest r;
    for (unsigned n = 0; n < 8 && link.read_results.free() && link.reads.receive(r); ++n) {
      auto& stage = stages.at(r.address / 8192);
      require(stage && stage->loaded() && stage->remaining, "unavailable operand stage");
      const auto word = (r.address % 8192) / 4;
      require(link.read_results.send({r.tag, r.address, stage->data.at(word), stats.cycles}),
              "collector overflow");
      ++stats.delivered_words;
      if (!--stage->remaining)
        stage.reset();
    }
  }
  void collect(std::size_t i) {
    auto find = [&](std::size_t slot, std::uint64_t seq) -> Slot& {
      auto& f = slots[i].at(slot);
      require(f && f->sequence == seq, "stale panel event");
      return *f;
    };
    MmaIssue issue;
    for (unsigned k = 0; k < 8 && workers[i].issues.receive(issue); ++k) {
      auto& f = find(issue.slot, issue.sequence);
      auto& t = f.parent->t;
      require(++f.issued <= 64, "too many issues");
      if (cfg.trace_issue) {
        if (stats.issue_width.size() <= issue.cycle)
          stats.issue_width.resize(issue.cycle + 1);
        require(++stats.issue_width[issue.cycle] <= 64, "DP16 issue budget exceeded");
      }
      ++t.dp_count;
      t.first_issue = std::min(t.first_issue, issue.cycle);
      t.last_issue  = std::max(t.last_issue, issue.cycle);
    }
    MmaCommit event;
    for (unsigned k = 0; k < 16 && workers[i].commits.receive(event); ++k) {
      const auto& ctx   = event.work.context;
      auto&       f     = find(ctx.slot, ctx.sequence);
      auto&       p     = *f.parent;
      const auto  index = event.work.index;
      require(event.work.final && index < 64 && !f.written.test(index) &&
                  ctx.allocation == p.allocation,
              "invalid D ack");
      ++p.confirmed;
      ++p.progress->acks.at(f.tile);
      if (p.progress->acks[f.tile] == p.tile_words(f.tile))
        p.phases.tile_acks[f.tile] = stats.cycles;
      ++stats.confirmed;
      p.t.compute_done =
          p.t.compute_done == no_cycle ? event.cycle : std::max(p.t.compute_done, event.cycle);
      p.t.last_write  = std::max(p.t.last_write, event.write_cycle);
      p.t.backend_ack = std::max(p.t.backend_ack, event.ack_cycle);
      p.t.all_acks    = stats.cycles;
      if (f.written.set(index).all()) {
        require(f.issued == 64, "panel issue count mismatch");
        slots[i][ctx.slot].reset();
      }
    }
  }
  void clear() {
    if (cfg.ab.profile)
      fabric.clear();
    if (cfg.ab.local.registers)
      for (auto& ports : local)
        ports.reset();
    transport = {};
    reader    = {};
    staged.reset();
    queue.clear();
    chains.clear();
    stats  = {};
    serial = group = next_fetch_group = 0;
    for (auto& s : stages)
      s.reset();
    for (auto& w : slots)
      for (auto& f : w)
        f.reset();
  }
};

CooperativeMma::CooperativeMma(sc_core::sc_module_name name, CooperativeConfig cfg)
    : sc_module(name), impl_(std::make_unique<Impl>(cfg)) {
  auto& p = *impl_;
  p.tmem.clk(clk);
  p.tmem.reset(reset);
  p.smem.clk(clk);
  p.smem.reset(reset);
  for (auto& w : p.workers) {
    w.clk(clk);
    w.reset(reset);
  }
  SC_METHOD(drive);
  sensitive << reset << input << in_valid << out_ready << p.changed;
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
CooperativeMma::~CooperativeMma() = default;
void CooperativeMma::drive() {
  auto&       p = *impl_;
  const auto& r = input.read();
  if (!reset.read() && p.staged)
    require(in_valid.read() && !input.event(), "stalled chain head changed before handshake");
  in_ready.write(!reset.read() && p.legal(r) && p.eligible(r));
  const bool valid =
      !reset.read() && !p.queue.empty() && p.queue.front().done() && p.queue.front().io.done();
  out_valid.write(valid);
  MmaResponse response;
  if (valid) {
    const auto& x  = p.queue.front();
    response.tag   = x.t.tag;
    response.shape = x.t.shape;
    if (!x.intermediate)
      response.d = p.cfg.transport.mode == TransportMode::full
                       ? x.io.image.d
                       : p.tmem.snapshot(x.allocation, x.layout);
  }
  output.write(response);
}
void CooperativeMma::tick() {
  auto& p = *impl_;
  p.changed.notify(sc_core::SC_ZERO_TIME);
  if (p.cfg.fanout != FanoutMode::elastic)
    for (auto& w : p.workers)
      for (auto& side : w.fixed)
        for (auto& f : side)
          f->advance(reset.read());
  if (reset.read()) {
    p.clear();
    if (p.cfg.ab.local.enabled())
      for (auto& w : p.workers)
        w.operands.advance();
    return;
  }
  if (p.cfg.trace_broadcast)
    p.sample_trees();
  const auto& r      = input.read();
  const bool  accept = in_valid.read() && in_ready.read();
  if (in_valid.read()) {
    require(p.legal(r), "invalid cooperative instruction or chain");
    if (!accept) {
      p.stage_head(r);
      if (r.step && !p.chains.at(r.chain_id).progress->retired)
        ++p.stats.chain_wait;
      if (!r.step && p.queue.size() < 2 &&
          ((p.cfg.single && (!p.chains.empty() || !p.queue.empty())) || !p.fits(r)))
        ++p.stats.capacity_wait;
    }
  }
  if (p.cfg.ab.profile)
    p.fabric.begin();
  if (out_valid.read()) {
    if (out_ready.read())
      p.retire();
    else
      ++p.stats.output_wait;
  }
  for (std::size_t i = 0; i < 8; ++i) {
    p.dispatch(i);
    if (!p.cfg.ab.profile) {
      p.serve(p.workers[i].a);
      p.serve(p.workers[i].b);
    }
  }
  const bool writing = p.cfg.transport.mode != TransportMode::resident && p.transport.advance(p);
  // Every lane observes the same registered acknowledgement frontier. Do
  // not let a later worker see a commit collected earlier on this edge.
  for (std::size_t i = 0; i < 8; ++i)
    p.collect(i);
  if (p.cfg.ab.local.enabled())
    for (auto& ports : p.local)
      ports.begin(p.cfg.ab.local, p.stats.ab.local, p.stats.ab.cost, p.stats.cycles);
  p.fetch(writing);
  if (p.cfg.tmem_a)
    p.reader.advance(p);
  if (p.cfg.ab.profile)
    p.fabric.serve();
  if (p.cfg.ab.local.enabled()) {
    // One deterministic arbitration point per partition. All links are
    // registered, and newly written A words remain invisible until t+1.
    for (unsigned g = 0; g < 4; ++g) {
      auto& ports = p.local[g];
      auto  first = 2 * g + (p.stats.cycles & 1);
      p.workers[first].operands.advance();
      p.workers[first ^ 1].operands.advance();
      ports.finish();
    }
  }
  if (p.cfg.ab.trace_capacity)
    for (auto& w : p.workers)
      for (unsigned i = 0; i < 2; ++i) {
        auto& q    = (i ? w.b : w.a).reads;
        auto& peak = p.stats.ab.capacity.request_credit_peak[i];
        peak       = std::max<std::uint64_t>(peak, (q.capacity() - q.free()) / 8);
      }
  p.prepare();
  if (p.cfg.transport.mode != TransportMode::resident)
    p.transport.responses(p);
  if (accept)
    p.accept(r);
  p.stats.peak_slots = std::max(p.stats.peak_slots, p.queue.size() + p.staged.has_value());
  ++p.stats.cycles;
}
CooperativeStatistics CooperativeMma::statistics() const {
  auto& p = *impl_;
  auto  s = p.stats;
  if (!p.cfg.trace_broadcast)
    s.trees = {};
  if (p.cfg.ab.profile)
    p.fabric.pending(s.ab);
  const auto sm           = p.smem.statistics();
  s.peak_ab               = sm.peak_allocated_bytes;
  s.smem_reads            = sm.reads;
  s.transport.smem_writes = sm.writes;
  s.peak_tmem             = p.tmem.peak_bytes();
  for (unsigned i = 0; i < 8; ++i) {
    auto dp_stats = p.workers[i].dp.statistics();
    s.held_local += dp_stats.held_local;
    s.held_peer += dp_stats.held_peer;
    s.paired_issues += dp_stats.paired_issues;
    s.solo_issues += dp_stats.solo_issues;
    if (p.cfg.trace_broadcast) {
      auto& w = p.workers[i];
      for (unsigned side = 0; side < 2; ++side) {
        auto& t = s.trees[side];
        t.paused += dp_stats.paused_inputs[side];
        t.paused_valid += dp_stats.paused_valid[side];
        for (auto& link : side ? w.br : w.ar)
          t.pending += link.committed();
        for (auto& link : side ? w.bl : w.al)
          t.pending += link.committed();
        for (auto& f : w.fixed[side])
          t.pending += f->in_flight() + f->pending_reads();
        for (auto& tree : side ? w.bn : w.an) {
          auto n = tree.statistics();
          t.shared.add(n.shared);
          t.branches.add(n.branches);
          t.injected += n.injected;
          t.delivered += n.delivered;
          t.targets += n.targets;
          t.input_wait += n.input_wait;
          t.freezes += n.freezes;
          t.pair_wait += n.pair_wait;
          t.pair_split += n.pair_split;
          for (unsigned k = 0; k < 3; ++k) {
            t.pending += tree.occupancy()[k];
            t.enqueued[k] += n.enqueued[k];
            t.retired[k] += n.retired[k];
            t.blocked[k] += n.blocked[k];
          }
        }
      }
    }
    s.worker_products[i] = dp_stats.useful_products;
    s.products += s.worker_products[i];
    const auto st = p.workers[i].roots.statistics();
    s.root_full += st.root_table_full;
    s.peak_tags = std::max(s.peak_tags, st.bounded.peak_tags);
  }
  for (unsigned i = 0; i < 4; ++i) {
    const auto m = p.tmem.partitions[i].statistics();
    if (p.cfg.tmem_a) {
      auto& a = s.tmem_a;
      a.reads += m.client_reads[3];
      a.writes += m.client_writes[3];
      a.lost += m.client_lost[3];
      a.wait += m.client_wait[3];
      a.max_gap = std::max(a.max_gap, m.client_max_gap[3]);
      a.response_wait += m.client_response_stalls[3];
    }
    if (p.cfg.transport.mode == TransportMode::full) {
      auto& x = s.transport;
      x.dma_reads += m.client_reads[4];
      x.dma_writes += m.client_writes[4];
      x.dma_lost += m.client_lost[4];
      x.dma_wait += m.client_wait[4];
      x.dma_gap = std::max(x.dma_gap, m.client_max_gap[4]);
    }
    s.local_reads += m.local_reads;
    s.local_writes += m.local_writes;
    s.local_conflicts += m.local_conflicts;
    s.local_live += m.local_live;
    s.local_peak += m.local_peak;
    s.pending_writes += m.pending_writes;
    s.peak_pending_writes += m.peak_pending_writes;
    s.partition_reads[i]  = m.client_reads[0] + m.client_reads[1];
    s.partition_writes[i] = m.client_writes[0] + m.client_writes[1];
    s.partition_wait[i]   = m.client_wait[0] + m.client_wait[1];
    s.reads += s.partition_reads[i];
    s.writes += s.partition_writes[i];
  }
  return s;
}
const TensorMemory& CooperativeMma::tensor_memory() const {
  return impl_->tmem;
}
TensorMemory& CooperativeMma::peer_memory() {
  if (!impl_->cfg.peer)
    throw std::logic_error("cooperative peer disabled");
  return impl_->tmem;
}
}
