#pragma once
#include <tcmodel/cmodel/deprecated/reduction_types.hpp>
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file result_writer.hpp @brief 有限选择级、写回队列与存储确认事件分发。 */
namespace tcmodel {
/** @brief 非最终叶结果不能耗尽写回槽和提交通道容量，归约确认可越过叶确认。
 * @note 局部存储直接通知依赖控制；本模块的写确认只负责清理在途记录。
 * @note 自动令牌预算按顶层标准连线计算；重组时可用 reduction_credits 指定实际预算。
 */
class ResultWriter : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>                             clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<ReceivePort<ComputeResult>>   inputs;
  SendPort<MemoryRequest>                          d_writes{"d_writes"};
  ReceivePort<MemoryResponse>                      d_results{"d_results"};
  sc_core::sc_vector<SendPort<LocalWriteRequest>>  leaf_writes, add_writes;
  sc_core::sc_vector<ReceivePort<MemoryResponse>>  leaf_results, add_results;
  SendPort<MmaCommit>                              completions{"completions"};
  sc_core::sc_vector<ReceivePort<ReductionCredit>> credit_returns;  ///< 释放已离开回环的令牌。
  explicit ResultWriter(sc_core::sc_module_name name, MmaPipelineConfig config = {});
  ~ResultWriter() override;
  [[nodiscard]] MmaStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
}
