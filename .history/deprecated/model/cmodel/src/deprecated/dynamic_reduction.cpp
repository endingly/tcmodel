#include "dynamic_reduction.hpp"

namespace tcmodel::detail {
/** @brief 仅动态模式实例化的局部归约事务。 */
struct DynamicReduction::LocalLinks {
  PipelineChannel<LocalFrame>        releases;
  PipelineChannel<LocalReadRequest>  reads;
  PipelineChannel<LocalReadResponse> read_results;
  PipelineChannel<LocalWriteRequest> leaf_writes, add_writes;
  PipelineChannel<MemoryResponse>    leaf_results, add_results;
  PipelineChannel<MmaCommit>         leaf_commits, add_commits;
  PipelineChannel<ReductionCredit>   credit_returns;
  PipelineChannel<MmaAddTask>        tasks;
  explicit LocalLinks(const std::string& n)
      : releases((n + "_releases").c_str()),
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
  void bind(DpReductionStore& m, FrameLinks& f) {
    m.frames(f.frames);
    m.frame_results(f.frame_results);
    m.releases(releases);
    m.capacity(f.capacity);
    m.reservations(f.reservations);
    m.reserved(f.reserved);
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

DynamicReduction::DynamicReduction(const MmaPipelineConfig& c, MemoryLinks& c_links,
                                   MemoryLinks&                                        d_links,
                                   const std::vector<std::unique_ptr<FrameLinks>>&     frame_links,
                                   sc_core::sc_vector<PipelineChannel<ComputeResult>>& dp_results,
                                   PipelineChannel<MmaCommit>& completion_events)
    : additions("additions", c.queues.reductions),
      add_results("add_results", c.adders),
      reductions("reductions", c),
      add("add_pool", c),
      writer("writer", c) {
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
    writer.inputs[i](dp_results[i]);
    local_links.push_back(std::make_unique<LocalLinks>("local" + std::to_string(i)));
    auto& l = *local_links.back();
    l.bind(local_stores[i], *frame_links[i]);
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

DynamicReduction::~DynamicReduction() = default;

void DynamicReduction::bind_clock(sc_core::sc_in<bool>& clk, sc_core::sc_in<bool>& reset) {
  auto clock = [&](auto& m) {
    m.clk(clk);
    m.reset(reset);
  };
  for (auto& store : local_stores)
    clock(store);
  for (auto& controller : local_controls)
    clock(controller);
  clock(reductions);
  clock(add);
  clock(writer);
}

void DynamicReduction::collect(MmaStatistics& s) const {
  const auto red = reductions.statistics(), pool = add.statistics(), wr = writer.statistics();
  s.add_tasks              = pool.add_tasks;
  s.binary_adds            = pool.binary_adds;
  s.peak_reductions        = red.peak_reductions;
  s.reduction_stalls       = red.reduction_stalls;
  s.dependency_stalls      = red.dependency_stalls;
  s.wakeup_events          = red.wakeup_events;
  s.wakeup_stalls          = red.wakeup_stalls;
  s.selection_stalls       = red.selection_stalls;
  s.peak_wakeups           = red.peak_wakeups;
  s.peak_writebacks        = wr.peak_writebacks;
  s.credit_stalls          = wr.credit_stalls;
  s.credits_in_use         = wr.credits_in_use;
  s.peak_reduction_credits = wr.peak_reduction_credits;
  s.partial_write_stalls   = wr.partial_write_stalls;
  s.d_write_stalls         = wr.d_write_stalls;
  for (const auto& store : local_stores) {
    const auto st = store.statistics();
    s.local.push_back(st);
  }
  for (const auto& controller : local_controls) {
    const auto st = controller.statistics();
    s.controls.push_back(st);
    s.wakeup_events += st.events;
    s.wakeup_stalls += st.credit_stalls;
    s.selection_stalls += st.selection_stalls;
    s.peak_wakeups += st.peak_ready;
    s.dependency_stalls += st.dependency_stalls;
  }
}

void DynamicReduction::trace(sc_core::sc_trace_file* f, bool compute) const {
  for (const auto& store : local_stores)
    store.trace(f);
  for (const auto& controller : local_controls)
    controller.trace(f);
  reductions.trace(f);
  writer.trace(f);
  add.trace(f, compute);
}
}
