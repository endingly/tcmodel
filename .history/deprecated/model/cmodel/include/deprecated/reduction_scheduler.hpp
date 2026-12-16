#pragma once
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file reduction_scheduler.hpp @brief 已读局部任务的公平汇入和最终 C 操作数读取。 */
namespace tcmodel {
/** @brief 固定任务表直接关联 C 响应，保留三十二个共享加法器的原有预算。 */
class ReductionScheduler : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>                        clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<ReceivePort<MmaAddTask>> inputs;
  sc_core::sc_vector<SendPort<LocalFrame>>    releases;
  SendPort<MemoryRequest>                     c_reads{"c_reads"};
  ReceivePort<MemoryResponse>                 c_results{"c_results"};
  SendPort<MmaAddTask>                        tasks{"tasks"};
  explicit ReductionScheduler(sc_core::sc_module_name name, MmaPipelineConfig config = {});
  ~ReductionScheduler() override;
  [[nodiscard]] MmaStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
}
