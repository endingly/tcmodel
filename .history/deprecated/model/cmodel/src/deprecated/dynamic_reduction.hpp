#pragma once
#include <tcmodel/cmodel/deprecated/dp_reduction_store.hpp>
#include <tcmodel/cmodel/deprecated/local_reduction_controller.hpp>
#include <tcmodel/cmodel/deprecated/reduction_scheduler.hpp>
#include <tcmodel/cmodel/deprecated/result_writer.hpp>
#include <tcmodel/cmodel/deprecated/shared_add_pool.hpp>
#include "../pipeline_links.hpp"

namespace tcmodel::detail {
/// 仅动态后端使用的模块和通道。保持原 SystemC 层级与实例名。
class DynamicReduction {
 public:
  DynamicReduction(const MmaPipelineConfig& config, MemoryLinks& c_links, MemoryLinks& d_links,
                   const std::vector<std::unique_ptr<FrameLinks>>&     frame_links,
                   sc_core::sc_vector<PipelineChannel<ComputeResult>>& dp_results,
                   PipelineChannel<MmaCommit>&                         completion_events);
  ~DynamicReduction();
  void bind_clock(sc_core::sc_in<bool>& clk, sc_core::sc_in<bool>& reset);
  void collect(MmaStatistics& stats) const;
  void trace(sc_core::sc_trace_file* file, bool compute) const;

 private:
  struct LocalLinks;
  std::vector<std::unique_ptr<LocalLinks>>           local_links;
  sc_core::sc_vector<DpReductionStore>               local_stores{"local_store"};
  sc_core::sc_vector<LocalReductionController>       local_controls{"local_control"};
  PipelineChannel<MmaAddTask>                        additions;
  sc_core::sc_vector<PipelineChannel<ComputeResult>> add_results;
  ReductionScheduler                                 reductions;
  SharedAddPool                                      add;
  ResultWriter                                       writer;
};
}
