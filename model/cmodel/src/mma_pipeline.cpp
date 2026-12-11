#include <stdexcept>
#include <tcmodel/cmodel/banked_memory.hpp>
#include <tcmodel/cmodel/broadcast_network.hpp>
#include <tcmodel/cmodel/dp_array.hpp>
#include <tcmodel/cmodel/dp_reduction_store.hpp>
#include <tcmodel/cmodel/local_reduction_controller.hpp>
#include <tcmodel/cmodel/mma_pipeline.hpp>
#include <tcmodel/cmodel/mma_request_manager.hpp>
#include <tcmodel/cmodel/mma_scheduler.hpp>
#include <tcmodel/cmodel/operand_collector.hpp>
#include <tcmodel/cmodel/reduction_scheduler.hpp>
#include <tcmodel/cmodel/result_writer.hpp>
#include <tcmodel/cmodel/shared_add_pool.hpp>
namespace tcmodel {
namespace {
/** @brief 一块存储的显式读写请求和响应通道，容量独立且有限。 */
struct MemoryLinks {
  PipelineChannel<MemoryRequest>  reads, writes;
  PipelineChannel<MemoryResponse> read_results, write_results;
  MemoryLinks(const std::string& n, std::size_t depth)
      : reads((n + "_reads").c_str(), depth),
        writes((n + "_writes").c_str(), depth),
        read_results((n + "_read_results").c_str(), depth),
        write_results((n + "_write_results").c_str(), depth) {}
  void bind(BankedMemory& m, std::size_t client = 0) {
    m.reads[client](reads);
    m.writes[client](writes);
    m.read_results[client](read_results);
    m.write_results[client](write_results);
  }
};

/** @brief 一个 DP 的显式局部归约事务，所有通道独立有界。 */
struct LocalLinks {
  PipelineChannel<LocalFrame>        frames, frame_results, releases;
  PipelineChannel<LocalCapacity>     capacity;
  PipelineChannel<MmaWork>           reservations, reserved;
  PipelineChannel<LocalReadRequest>  reads;
  PipelineChannel<LocalReadResponse> read_results;
  PipelineChannel<LocalWriteRequest> leaf_writes, add_writes;
  PipelineChannel<MemoryResponse>    leaf_results, add_results;
  PipelineChannel<MmaCommit>         leaf_commits, add_commits;
  PipelineChannel<ReductionCredit>   credit_returns;
  PipelineChannel<MmaAddTask>        tasks;
  explicit LocalLinks(const std::string& n)
      : frames((n + "_frames").c_str()),
        frame_results((n + "_frame_results").c_str()),
        releases((n + "_releases").c_str()),
        capacity((n + "_capacity").c_str()),
        reservations((n + "_reservations").c_str()),
        reserved((n + "_reserved").c_str()),
        reads((n + "_reads").c_str()),
        read_results((n + "_read_results").c_str()),
        leaf_writes((n + "_leaf_writes").c_str()),
        add_writes((n + "_add_writes").c_str()),
        leaf_results((n + "_leaf_results").c_str()),
        add_results((n + "_add_results").c_str()),
        leaf_commits((n + "_leaf_commits").c_str()),
        add_commits((n + "_add_commits").c_str()),
        credit_returns((n + "_credit_returns").c_str()),
        tasks((n + "_tasks").c_str()) {}
  void bind(DpReductionStore& m) {
    m.frames(frames);
    m.frame_results(frame_results);
    m.releases(releases);
    m.capacity(capacity);
    m.reservations(reservations);
    m.reserved(reserved);
    m.reads(reads);
    m.read_results(read_results);
    m.leaf_writes(leaf_writes);
    m.add_writes(add_writes);
    m.leaf_results(leaf_results);
    m.add_results(add_results);
    m.leaf_commits(leaf_commits);
    m.add_commits(add_commits);
  }
};
}
/** @brief 顶层仅拥有组件与连线，不共享各组件的运算状态。 */
struct MmaPipeline::Impl {
  MmaPipelineConfig                                  config;
  std::array<std::unique_ptr<MemoryLinks>, 4>        shared_links;
  BankedMemory                                       shared_memory;
  std::vector<std::unique_ptr<LocalLinks>>           local_links;
  sc_core::sc_vector<DpReductionStore>               local_stores;
  sc_core::sc_vector<LocalReductionController>       local_controls;
  PipelineChannel<MmaContext>                        commands;
  PipelineChannel<MmaBatch>                          batches;
  PipelineChannel<OperandPanelRelease>               panel_releases;
  PipelineChannel<MmaBatch>                          announcements;
  PipelineChannel<MmaCommit>                         completion_events;
  PipelineChannel<MmaIssue>                          issue_events;
  PipelineChannel<MmaAddTask>                        additions;
  sc_core::sc_vector<PipelineChannel<OperandFlit>>   a_roots, b_roots, a_leaves, b_leaves;
  sc_core::sc_vector<PipelineChannel<ComputeResult>> dp_results, add_results;
  MmaRequestManager                                  requests;
  MmaScheduler                                       scheduler;
  OperandCollector                                   operands;
  sc_core::sc_vector<BroadcastNetwork>               a_network, b_network;
  DpArray                                            dp;
  ReductionScheduler                                 reductions;
  SharedAddPool                                      add;
  ResultWriter                                       writer;
  explicit Impl(MmaPipelineConfig c)
      : config(c),
        shared_memory("shared_memory", c.shared),
        local_stores("local_store"),
        local_controls("local_control"),
        commands("commands", c.queues.commands),
        batches("batches", 2),
        panel_releases("panel_releases", 2),
        announcements("announcements", c.queues.operands + 2),
        completion_events("completion_events", 2 * c.shared.write_bandwidth),
        issue_events("issue_events", 2 * c.engine_count()),
        additions("additions", c.queues.reductions),
        a_roots("a_roots", c.rows),
        b_roots("b_roots", c.columns),
        a_leaves("a_leaves", c.engine_count()),
        b_leaves("b_leaves", c.engine_count()),
        dp_results("dp_results", c.engine_count()),
        add_results("add_results", c.adders),
        requests("requests", c),
        scheduler("scheduler", c),
        operands("operands", c),
        a_network("a_broadcast"),
        b_network("b_broadcast"),
        dp("dp_array", c),
        reductions("reductions", c),
        add("add_pool", c),
        writer("writer", c) {
    for (std::size_t i = 0; i < 4; ++i) {
      shared_links[i] =
          std::make_unique<MemoryLinks>("shared_client" + std::to_string(i),
                                        2 * (c.shared.read_bandwidth + c.shared.write_bandwidth));
      shared_links[i]->bind(shared_memory, i);
    }
    auto& a_links = *shared_links[0];
    auto& b_links = *shared_links[1];
    auto& c_links = *shared_links[2];
    auto& d_links = *shared_links[3];
    requests.shared_memory(shared_memory.control);
    requests.commands(commands);
    requests.completions(completion_events);
    requests.issues(issue_events);
    scheduler.commands(commands);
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
        writer.inputs[i](dp_results[i]);
      }
    dp.issues(issue_events);
    reductions.c_reads(c_links.reads);
    reductions.c_results(c_links.read_results);
    reductions.tasks(additions);
    add.tasks(additions);
    for (std::size_t i = 0; i < c.adders; ++i) {
      add.results[i](add_results[i]);
      writer.inputs[c.engine_count() + i](add_results[i]);
    }
    writer.d_writes(d_links.writes);
    writer.d_results(d_links.write_results);
    writer.completions(completion_events);
    local_stores.init(c.engine_count(),
                      [&](const char* n, std::size_t i) { return new DpReductionStore(n, c, i); });
    local_controls.init(c.engine_count(), [&](const char* name, std::size_t id) {
      return new LocalReductionController(name, c, id);
    });
    for (std::size_t i = 0; i < c.engine_count(); ++i) {
      local_links.push_back(std::make_unique<LocalLinks>("local" + std::to_string(i)));
      auto& l = *local_links.back();
      l.bind(local_stores[i]);
      scheduler.frames[i](l.frames);
      scheduler.frame_results[i](l.frame_results);
      scheduler.capacity[i](l.capacity);
      dp.reservations[i](l.reservations);
      dp.reserved[i](l.reserved);
      auto& controller = local_controls[i];
      controller.reads(l.reads);
      controller.read_results(l.read_results);
      controller.leaf_commits(l.leaf_commits);
      controller.add_commits(l.add_commits);
      controller.tasks(l.tasks);
      controller.credit_returns(l.credit_returns);
      reductions.inputs[i](l.tasks);
      writer.credit_returns[i](l.credit_returns);
      reductions.releases[i](l.releases);
      writer.leaf_writes[i](l.leaf_writes);
      writer.add_writes[i](l.add_writes);
      writer.leaf_results[i](l.leaf_results);
      writer.add_results[i](l.add_results);
    }
  }
};
MmaPipeline::MmaPipeline(sc_core::sc_module_name n, MmaPipelineConfig c) : sc_module(n) {
  c.validate();
  impl_       = std::make_unique<Impl>(c);
  auto& p     = *impl_;
  auto  clock = [&](auto& m) {
    m.clk(clk);
    m.reset(reset);
  };
  clock(p.shared_memory);
  for (auto& store : p.local_stores)
    clock(store);
  for (auto& controller : p.local_controls)
    clock(controller);
  clock(p.requests);
  clock(p.scheduler);
  clock(p.operands);
  clock(p.dp);
  clock(p.reductions);
  clock(p.add);
  clock(p.writer);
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
MmaStatistics MmaPipeline::statistics() const {
  const auto& p  = *impl_;
  auto        s  = p.requests.statistics();
  const auto  dp = p.dp.statistics(), op = p.operands.statistics(), red = p.reductions.statistics(),
             add = p.add.statistics(), wr = p.writer.statistics();
  s.dp_tasks                  = dp.dp_tasks;
  s.useful_products           = dp.useful_products;
  s.operand_uses              = dp.operand_uses;
  s.dp_issue_intervals        = dp.dp_issue_intervals;
  s.dp_issue_interval_total   = dp.dp_issue_interval_total;
  s.dp_issue_interval_samples = dp.dp_issue_interval_samples;
  s.operand_active_bytes      = op.operand_active_bytes;
  s.operand_active_panels     = op.operand_active_panels;
  s.dp_stalls                 = dp.dp_stalls;
  s.peak_operands             = op.peak_operands;
  s.operand_buffer_stalls     = op.operand_buffer_stalls;
  s.operand_wait_stalls       = op.operand_wait_stalls;
  s.add_tasks                 = add.add_tasks;
  s.binary_adds               = add.binary_adds;
  s.peak_reductions           = red.peak_reductions;
  s.reduction_stalls          = red.reduction_stalls;
  s.dependency_stalls         = red.dependency_stalls;
  s.wakeup_events             = red.wakeup_events;
  s.wakeup_stalls             = red.wakeup_stalls;
  s.selection_stalls          = red.selection_stalls;
  s.peak_wakeups              = red.peak_wakeups;
  s.peak_writebacks           = wr.peak_writebacks;
  s.credit_stalls             = wr.credit_stalls;
  s.credits_in_use            = wr.credits_in_use;
  s.peak_reduction_credits    = wr.peak_reduction_credits;
  s.partial_write_stalls      = wr.partial_write_stalls;
  s.d_write_stalls            = wr.d_write_stalls;
  const auto shared           = p.shared_memory.statistics();
  s.peak_storage.shared       = shared.peak_allocated_bytes;
  s.input_starvation          = dp.input_starvation;
  s.reservation_requests      = dp.reservation_requests;
  s.reservation_grants        = dp.reservation_grants;
  s.reservation_wait_stalls   = dp.reservation_wait_stalls;
  s.reservation_window_stalls = dp.reservation_window_stalls;
  s.peak_reservation_window   = dp.peak_reservation_window;
  s.output_stalls             = dp.output_stalls;
  s.operand_data_bytes =
      2 * p.config.dp.dp_width * (p.config.rows + p.config.columns) * p.config.queues.operands;
  for (const auto& store : p.local_stores) {
    const auto st = store.statistics();
    s.local.push_back(st);
    s.peak_storage.local += 4 * st.peak_occupied;
    s.partial_reads += st.reads;
    s.partial_writes += st.writes;
  }
  for (const auto& controller : p.local_controls) {
    const auto st = controller.statistics();
    s.controls.push_back(st);
    s.wakeup_events += st.events;
    s.wakeup_stalls += st.credit_stalls;
    s.selection_stalls += st.selection_stalls;
    s.peak_wakeups += st.peak_ready;
    s.dependency_stalls += st.dependency_stalls;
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
  s.shared_read_words       = shared.reads;
  s.shared_write_words      = shared.writes;
  s.bank_conflicts          = shared.bank_conflicts;
  s.memory_response_stalls  = shared.response_stalls;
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
  p.operands.trace(f);
  p.shared_memory.trace(f);
  for (const auto& store : p.local_stores)
    store.trace(f);
  for (const auto& controller : p.local_controls)
    controller.trace(f);
  p.reductions.trace(f);
  p.writer.trace(f);
  for (const auto& n : p.a_network)
    n.trace(f);
  for (const auto& n : p.b_network)
    n.trace(f);
  p.dp.trace(f, compute);
  p.add.trace(f, compute);
}
}
