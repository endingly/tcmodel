#pragma once
#include <tcmodel/cmodel/deprecated/reduction_types.hpp>
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file local_reduction_controller.hpp @brief 每 DP 的固定帧表、依赖位图和局部读选择。 */
namespace tcmodel {
/** @brief 写提交直接更新依赖，任务按帧和节点索引寻址，不搜索结果标签。 */
class LocalReductionController : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>           clk{"clk"}, reset{"reset"};
  ReceivePort<MmaCommit>         leaf_commits{"leaf_commits"}, add_commits{"add_commits"};
  SendPort<LocalReadRequest>     reads{"reads"};
  ReceivePort<LocalReadResponse> read_results{"read_results"};
  SendPort<MmaAddTask>      tasks{"tasks"};  ///< final 任务只携带已读根值，由全局调度器补齐 C。
  SendPort<ReductionCredit> credit_returns{"credit_returns"};
  explicit LocalReductionController(sc_core::sc_module_name name, MmaPipelineConfig config = {},
                                    std::size_t owner = 0);
  ~LocalReductionController() override;
  [[nodiscard]] LocalControlStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
}
