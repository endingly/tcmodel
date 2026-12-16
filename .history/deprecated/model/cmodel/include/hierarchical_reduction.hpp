#pragma once
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
namespace tcmodel {
/** @brief 4×4 DP8 归约与最终写回。主线用宽行反馈和延迟 CPA，历史配置使用分层配对。 */
class HierarchicalReduction : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>                           clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<ReceivePort<LocalFrame>>    frames;
  sc_core::sc_vector<SendPort<LocalFrame>>       frame_results;
  sc_core::sc_vector<SendPort<LocalCapacity>>    capacity;
  sc_core::sc_vector<ReceivePort<MmaWork>>       reservations;
  sc_core::sc_vector<SendPort<MmaWork>>          reserved;
  sc_core::sc_vector<ReceivePort<ComputeResult>> inputs;
  SendPort<MemoryRequest>                        c_reads{"c_reads"}, d_writes{"d_writes"};
  ReceivePort<MemoryResponse>                    c_results{"c_results"}, d_results{"d_results"};
  SendPort<MmaCommit>                            completions{"completions"};
  explicit HierarchicalReduction(sc_core::sc_module_name name, MmaPipelineConfig config);
  ~HierarchicalReduction() override;
  [[nodiscard]] MmaStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file, bool compute = false) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
  void drive();
};
}
