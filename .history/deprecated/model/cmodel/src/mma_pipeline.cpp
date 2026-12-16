#include <stdexcept>
#include <tcmodel/cmodel/banked_memory.hpp>
#include <tcmodel/cmodel/broadcast_network.hpp>
#include <tcmodel/cmodel/dp_array.hpp>
#include <tcmodel/cmodel/hierarchical_reduction.hpp>
#include <tcmodel/cmodel/mma_pipeline.hpp>
#include <tcmodel/cmodel/mma_request_manager.hpp>
#include <tcmodel/cmodel/mma_scheduler.hpp>
#include <tcmodel/cmodel/operand_collector.hpp>
#include "deprecated/dynamic_reduction.hpp"
#include "pipeline_links.hpp"

namespace tcmodel {
using detail::FrameLinks;
using detail::MemoryLinks;

namespace {
// One MMA client with a shared issue budget. Select an egress by lane, merge
// registered responses round-robin, holding a stalled head until consumption.
class TmemRoute final : public SendIf<MemoryRequest>, public ReceiveIf<MemoryResponse> {
  TensorMemory&         memory;
  bool                  write;
  std::size_t           client;
  static constexpr auto count = TmemGeometry::partitions;
  mutable std::size_t   cursor{};
  auto& requests(std::size_t i) const {
    auto& p = memory.partitions[i].ports[client];
    return write ? p.writes : p.reads;
  }
  auto& results(std::size_t i) const {
    auto& p = memory.partitions[i].ports[client];
    return write ? p.write_results : p.read_results;
  }

 public:
  TmemRoute(TensorMemory& t, bool w, std::size_t port) : memory(t), write(w), client(port) {}
  std::size_t capacity() const override { return requests(0).capacity(); }
  std::size_t free() const override {
    auto n = capacity();
    for (std::size_t i = 0; i < count; ++i)
      n = std::min(n, requests(i).free());
    return n;
  }
  bool send(const MemoryRequest& r) override {
    return requests(TmemAddress::decode(static_cast<std::uint32_t>(r.address)).partition()).send(r);
  }
  std::size_t available() const override {
    std::size_t n = 0;
    for (std::size_t i = 0; i < count; ++i)
      n += results(i).available();
    return n;
  }
  const MemoryResponse& peek() const override {
    for (std::size_t i = 0; i < count; ++i) {
      if (results(cursor).available())
        return results(cursor).peek();
      cursor = (cursor + 1) % count;
    }
    throw std::logic_error("TMEM 返回通道为空");
  }
  bool receive(MemoryResponse& r) override {
    if (!available())
      return false;
    (void)peek();
    bool ok = results(cursor).receive(r);
    cursor  = (cursor + 1) % count;
    return ok;
  }
  void clear() override {
    cursor = 0;
    for (std::size_t i = 0; i < count; ++i) {
      requests(i).clear();
      results(i).clear();
    }
  }
};
}
/** @brief 顶层仅拥有组件与连线，不共享各组件的运算状态。 */
struct MmaPipeline::Impl {
  MmaPipelineConfig                                  config;
  std::array<std::unique_ptr<MemoryLinks>, 4>        shared_links;
  BankedMemory                                       shared_memory;
  std::vector<std::unique_ptr<FrameLinks>>           frame_links;
  std::unique_ptr<PipelineChannel<ColumnBinding>>    bindings;
  std::unique_ptr<PipelineChannel<OperandPrefetch>>  prefetch;
  PipelineChannel<MmaContext>                        commands;
  PipelineChannel<MmaBatch>                          batches;
  PipelineChannel<OperandPanelRelease>               panel_releases;
  PipelineChannel<MmaBatch>                          announcements;
  PipelineChannel<MmaCommit>                         completion_events;
  PipelineChannel<MmaIssue>                          issue_events;
  sc_core::sc_vector<PipelineChannel<OperandFlit>>   a_roots, b_roots, a_leaves, b_leaves;
  sc_core::sc_vector<PipelineChannel<ComputeResult>> dp_results;
  std::unique_ptr<TensorMemory>                      local_tmem;
  TensorMemory*                                      tmem{};
  std::size_t                                        client{};
  std::unique_ptr<TmemRoute>                         read_route, write_route;
  MmaRequestManager                                  requests;
  MmaScheduler                                       scheduler;
  OperandCollector                                   operands;
  sc_core::sc_vector<BroadcastNetwork>               a_network, b_network;
  DpArray                                            dp;
  std::unique_ptr<detail::DynamicReduction>          dynamic;
  std::unique_ptr<HierarchicalReduction>             hierarchy;
  Impl(MmaPipelineConfig c, TensorMemory* pool, TmemControlIf* control, std::size_t port)
      : config(c),
        shared_memory("shared_memory", c.shared),
        commands("commands", c.queues.commands),
        batches("batches", 2),
        panel_releases("panel_releases", 2),
        announcements("announcements", c.queues.operands + 2),
        completion_events("completion_events", c.completion_depth()),
        issue_events("issue_events", 2 * c.engine_count()),
        a_roots("a_roots", c.rows),
        b_roots("b_roots", c.columns),
        a_leaves("a_leaves", c.engine_count()),
        b_leaves("b_leaves", c.engine_count()),
        dp_results("dp_results"),
        tmem(pool),
        client(port),
        requests("requests", c),
        scheduler("scheduler", c),
        operands("operands", c),
        a_network("a_broadcast"),
        b_network("b_broadcast"),
        dp("dp_array", c) {
    dp_results.init(c.engine_count(), [&](const char* n, std::size_t) {
      return new PipelineChannel<ComputeResult>(n, c.hierarchical() ? c.hierarchy.fifo[0] : 2);
    });
    for (std::size_t i = 0; i < 4; ++i) {
      shared_links[i] =
          std::make_unique<MemoryLinks>("shared_client" + std::to_string(i), c.memory_link_depth());
      shared_links[i]->bind(shared_memory, i);
    }
    auto& a_links = *shared_links[0];
    auto& b_links = *shared_links[1];
    auto& c_links = *shared_links[2];
    auto& d_links = *shared_links[3];
    requests.shared_memory(shared_memory.control);
    if (c.early_schedule) {
      bindings = std::make_unique<PipelineChannel<ColumnBinding>>("bindings", c.contexts);
      requests.bindings(*bindings);
      dp.bindings(*bindings);
    }
    if (c.prefetch_ab) {
      prefetch = std::make_unique<PipelineChannel<OperandPrefetch>>("prefetch", 1);
      requests.prefetch(*prefetch);
      operands.prefetch(*prefetch);
    }
    requests.commands(commands);
    requests.completions(completion_events);
    requests.issues(issue_events);
    scheduler.commands(commands);
    for (std::size_t i = 0; i < requests.tile_ready.size(); ++i)
      scheduler.tile_ready[i](requests.tile_ready[i]);
    scheduler.batches(batches);
    scheduler.announcements(announcements);
    dp.announcements(announcements);
    operands.batches(batches);
    operands.panel_releases(panel_releases);
    scheduler.panel_releases(panel_releases);
    operands.a_reads(a_links.reads);
    operands.b_reads(b_links.reads);
    operands.a_results(a_links.read_results);
    operands.b_results(b_links.read_results);
    a_network.init(c.rows, [&](const char* n, std::size_t) {
      return new BroadcastNetwork(
          n, {c.columns, c.broadcast_fanout, c.broadcast_width, c.broadcast_latency, c.link_depth});
    });
    b_network.init(c.columns, [&](const char* n, std::size_t) {
      return new BroadcastNetwork(
          n, {c.rows, c.broadcast_fanout, c.broadcast_width, c.broadcast_latency, c.link_depth});
    });
    for (std::size_t r = 0; r < c.rows; ++r) {
      operands.a_roots[r](a_roots[r]);
      a_network[r].input(a_roots[r]);
    }
    for (std::size_t col = 0; col < c.columns; ++col) {
      operands.b_roots[col](b_roots[col]);
      b_network[col].input(b_roots[col]);
    }
    for (std::size_t r = 0; r < c.rows; ++r)
      for (std::size_t col = 0; col < c.columns; ++col) {
        const auto i = r * c.columns + col;
        a_network[r].outputs[col](a_leaves[i]);
        b_network[col].outputs[r](b_leaves[i]);
        dp.a_inputs[i](a_leaves[i]);
        dp.b_inputs[i](b_leaves[i]);
        dp.results[i](dp_results[i]);
      }
    dp.issues(issue_events);
    for (std::size_t i = 0; i < c.engine_count(); ++i) {
      frame_links.push_back(std::make_unique<FrameLinks>("local" + std::to_string(i)));
      auto& l = *frame_links.back();
      scheduler.frames[i](l.frames);
      scheduler.frame_results[i](l.frame_results);
      scheduler.capacity[i](l.capacity);
      dp.reservations[i](l.reservations);
      dp.reserved[i](l.reserved);
    }
    if (c.hierarchical()) {
      hierarchy = std::make_unique<HierarchicalReduction>("hierarchy", c);
      if (c.use_tmem) {
        if (!pool) {
          local_tmem = std::make_unique<TensorMemory>(
              "tmem", c.tmem, 2, c.memory_link_depth() - c.c_return_slots(), c.tcgen05);
          tmem    = local_tmem.get();
          control = tmem;
        }
        requests.tmem(*control);
        if (c.tcgen05) {
          read_route  = std::make_unique<TmemRoute>(*tmem, false, client);
          write_route = std::make_unique<TmemRoute>(*tmem, true, client);
          hierarchy->c_reads(*read_route);
          hierarchy->c_results(*read_route);
          hierarchy->d_writes(*write_route);
          hierarchy->d_results(*write_route);
        } else {
          auto& port = tmem->partitions[0].ports[0];
          hierarchy->c_reads(port.reads);
          hierarchy->c_results(port.read_results);
          hierarchy->d_writes(port.writes);
          hierarchy->d_results(port.write_results);
        }
      } else {
        hierarchy->c_reads(c_links.reads);
        hierarchy->c_results(c_links.read_results);
        hierarchy->d_writes(d_links.writes);
        hierarchy->d_results(d_links.write_results);
      }
      hierarchy->completions(completion_events);
      for (std::size_t i = 0; i < c.engine_count(); ++i) {
        auto& l = *frame_links[i];
        hierarchy->frames[i](l.frames);
        hierarchy->frame_results[i](l.frame_results);
        hierarchy->capacity[i](l.capacity);
        hierarchy->reservations[i](l.reservations);
        hierarchy->reserved[i](l.reserved);
        hierarchy->inputs[i](dp_results[i]);
      }
      return;
    }
    dynamic = std::make_unique<detail::DynamicReduction>(c, c_links, d_links, frame_links,
                                                         dp_results, completion_events);
  }
};
MmaPipeline::MmaPipeline(sc_core::sc_module_name n, MmaPipelineConfig c)
    : MmaPipeline(n, c, nullptr, nullptr, 0) {}
MmaPipeline::MmaPipeline(sc_core::sc_module_name n, MmaPipelineConfig c, TensorMemory* pool,
                         TmemControlIf* control, std::size_t client)
    : sc_module(n) {
  c.validate();
  impl_       = std::make_unique<Impl>(c, pool, control, client);
  auto& p     = *impl_;
  auto  clock = [&](auto& m) {
    m.clk(clk);
    m.reset(reset);
  };
  clock(p.shared_memory);
  if (p.local_tmem)
    clock(*p.local_tmem);
  clock(p.requests);
  clock(p.scheduler);
  clock(p.operands);
  clock(p.dp);
  if (p.hierarchy)
    clock(*p.hierarchy);
  else
    p.dynamic->bind_clock(clk, reset);
  for (auto& m : p.a_network)
    clock(m);
  for (auto& m : p.b_network)
    clock(m);
  p.requests.in_valid(in_valid);
  p.requests.in_ready(in_ready);
  p.requests.input(input);
  p.requests.out_valid(out_valid);
  p.requests.out_ready(out_ready);
  p.requests.output(output);
}
MmaPipeline::~MmaPipeline() = default;
TensorMemory& MmaPipeline::tensor_memory() {
  if (!impl_->tmem)
    throw std::logic_error("未启用 TMEM");
  return *impl_->tmem;
}
MmaStatistics MmaPipeline::statistics() const {
  const auto& p  = *impl_;
  auto        s  = p.requests.statistics();
  const auto  dp = p.dp.statistics(), op = p.operands.statistics();
  const auto  sched  = p.scheduler.statistics();
  s.tile_wait        = sched.tile_wait;
  s.tile_budget_wait = sched.tile_budget_wait;
  s.front            = sched.front;
  for (const auto& [id, f] : op.front) {
    auto& t     = s.front.at(id);
    t.collected = f.collected;
    t.roots     = f.roots;
  }
  s.k16_group_starts          = sched.k16_group_starts;
  s.k16_gap_eight             = sched.k16_gap_eight;
  s.frame_requests            = sched.frame_requests;
  s.frame_acks                = sched.frame_acks;
  s.frame_credit_wait         = sched.frame_credit_wait;
  s.frame_port_wait           = sched.frame_port_wait;
  s.frame_ack_wait            = sched.frame_ack_wait;
  s.frame_group_wait          = sched.frame_group_wait;
  s.scheduler_idle            = sched.scheduler_idle;
  s.scheduler_frame_wait      = sched.scheduler_frame_wait;
  s.scheduler_panel_wait      = sched.scheduler_panel_wait;
  s.scheduler_channel_wait    = sched.scheduler_channel_wait;
  s.operand_root_missing      = op.operand_root_missing;
  s.operand_root_blocked      = op.operand_root_blocked;
  s.short_requests            = dp.short_requests;
  s.dp_issue                  = dp.dp_issue;
  s.dp_tasks                  = dp.dp_tasks;
  s.useful_products           = dp.useful_products;
  s.operand_uses              = dp.operand_uses;
  s.dp_issue_intervals        = dp.dp_issue_intervals;
  s.dp_issue_interval_total   = dp.dp_issue_interval_total;
  s.dp_issue_interval_samples = dp.dp_issue_interval_samples;
  s.operand_active_bytes      = op.operand_active_bytes;
  s.operand_active_panels     = op.operand_active_panels;
  s.dp_no_join                = dp.dp_no_join;
  s.dp_incomplete             = dp.dp_incomplete;
  s.dp_no_grant               = dp.dp_no_grant;
  s.dp_event_blocked          = dp.dp_event_blocked;
  s.dp_stalls                 = dp.dp_stalls;
  s.peak_operands             = op.peak_operands;
  s.operand_buffer_stalls     = op.operand_buffer_stalls;
  s.operand_wait_stalls       = op.operand_wait_stalls;
  if (p.hierarchy) {
    const auto back       = p.hierarchy->statistics();
    s.bounded             = back.bounded;
    s.levels              = back.levels;
    s.frame_releases      = back.frame_releases;
    s.short_grants        = back.short_grants;
    s.short_releases      = back.short_releases;
    s.short_full          = back.short_full;
    s.root_table_full     = back.root_table_full;
    s.root_credit_blocked = back.root_credit_blocked;
    s.short_live          = back.short_live;
    s.peak_short_per_dp   = back.peak_short_per_dp;
    s.root_wait_c         = back.root_wait_c;
    s.root_stalls         = back.root_stalls;
    s.hierarchy_pending   = back.hierarchy_pending;
    s.borrowed_l1         = back.borrowed_l1;
    s.borrowed_l2         = back.borrowed_l2;
    s.roots_accepted      = back.roots_accepted;
    s.final_issues        = back.final_issues;
    s.d_selected          = back.d_selected;
    s.add_tasks           = back.add_tasks;
    s.binary_adds         = back.binary_adds;
    s.peak_reductions     = back.peak_reductions;
    s.peak_writebacks     = back.peak_writebacks;
    s.d_write_stalls      = back.d_write_stalls;
    s.local               = back.local;
  } else {
    p.dynamic->collect(s);
  }
  const auto shared           = p.shared_memory.statistics();
  s.peak_storage.shared       = shared.peak_allocated_bytes;
  s.input_starvation          = dp.input_starvation;
  s.reservation_requests      = dp.reservation_requests;
  s.reservation_grants        = dp.reservation_grants;
  s.broadcast_order_wait      = dp.broadcast_order_wait;
  s.reservation_wait_stalls   = dp.reservation_wait_stalls;
  s.reservation_window_stalls = dp.reservation_window_stalls;
  s.peak_reservation_window   = dp.peak_reservation_window;
  s.output_stalls             = dp.output_stalls;
  s.prefetch_hits             = op.prefetch_hits;
  s.prefetch_wait             = op.prefetch_wait;
  s.prefetch_words            = op.prefetch_words;
  s.operand_data_bytes        = p.config.operand_data_bytes();
  for (const auto& st : s.local) {
    s.peak_storage.local += p.config.local_word_bytes() * st.peak_occupied;
    s.partial_reads += st.reads;
    s.partial_writes += st.writes;
  }
  s.a_requested_words       = op.a_requested_words;
  s.b_requested_words       = op.b_requested_words;
  s.a_requested_elements    = op.a_requested_elements;
  s.b_requested_elements    = op.b_requested_elements;
  s.operand_panels          = op.operand_panels;
  s.peak_operand_data_bytes = op.peak_operand_data_bytes;
  s.peak_operand_panels     = op.peak_operand_panels;
  s.a_reads                 = op.a_reads;
  s.b_reads                 = op.b_reads;
  s.a_read_words            = shared.client_reads[0];
  s.b_read_words            = shared.client_reads[1];
  s.c_reads                 = shared.client_reads[2];
  s.d_writes                = shared.client_writes[3];
  if (p.tmem) {
    for (std::size_t i = 0; i < (p.config.tcgen05 ? TmemGeometry::partitions : 1); ++i) {
      const auto tm         = p.tmem->partitions[i].statistics();
      s.partition_reads[i]  = tm.client_reads.at(p.client);
      s.partition_writes[i] = tm.client_writes.at(p.client);
      s.tmem_reads += s.partition_reads[i];
      s.tmem_writes += s.partition_writes[i];
      s.tmem_mma_lost += tm.client_lost.at(p.client);
      s.tmem_mma_wait += tm.client_wait.at(p.client);
      for (std::size_t j = 0; j < tm.client_wait.size(); ++j)
        if (j != p.client) {
          s.tmem_peer_lost += tm.client_lost[j];
          s.tmem_peer_wait += tm.client_wait[j];
        }
      s.tmem_conflicts += p.local_tmem ? tm.bank_conflicts : tm.client_wait.at(p.client);
      s.tmem_max_gap = std::max(s.tmem_max_gap, tm.client_max_gap.at(p.client));
      s.tmem_response_stalls +=
          p.local_tmem ? tm.response_stalls : tm.client_response_stalls.at(p.client);
      s.peak_tmem_pending = std::max(s.peak_tmem_pending, tm.peak_pending);
    }
    s.c_reads              = s.tmem_reads;
    s.d_writes             = s.tmem_writes;
    s.tmem_allocated_bytes = p.tmem->allocated_bytes();
    s.peak_tmem_bytes      = p.tmem->peak_bytes();
  }
  s.shared_read_words      = shared.reads;
  s.shared_write_words     = shared.writes;
  s.bank_conflicts         = shared.bank_conflicts;
  s.memory_response_stalls = shared.response_stalls;
  for (const auto* networks : {&p.a_network, &p.b_network})
    for (const auto& network : *networks) {
      const auto st = network.statistics();
      s.broadcast_flits += st.injected + st.forwarded;
      s.broadcast_deliveries += st.delivered;
      s.broadcast_stalls += st.stalls;
      s.peak_broadcast += st.peak_occupancy;
    }
  return s;
}
void MmaPipeline::trace(sc_core::sc_trace_file* f, bool compute) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto root = std::string(name());
  sc_core::sc_trace(f, clk, root + ".clk");
  sc_core::sc_trace(f, reset, root + ".reset");
  sc_core::sc_trace(f, in_valid, root + ".in_valid");
  sc_core::sc_trace(f, in_ready, root + ".in_ready");
  sc_core::sc_trace(f, out_valid, root + ".out_valid");
  sc_core::sc_trace(f, out_ready, root + ".out_ready");
  sc_core::sc_trace(f, input, root + ".input");
  sc_core::sc_trace(f, output, root + ".output");
  const auto& p = *impl_;
  p.requests.trace(f);
  p.scheduler.trace(f);
  p.operands.trace(f);
  p.shared_memory.trace(f);
  if (p.local_tmem)
    p.local_tmem->trace(f);
  if (p.hierarchy)
    p.hierarchy->trace(f, compute);
  else
    p.dynamic->trace(f, compute);
  for (const auto& n : p.a_network)
    n.trace(f);
  for (const auto& n : p.b_network)
    n.trace(f);
  p.dp.trace(f, compute);
}
}
