#pragma once
#include <tcmodel/cmodel/deprecated/reduction_types.hpp>
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file dp_reduction_store.hpp @brief 每 DP 独占、具有结果预留和成对消费语义的 2R2W 存储。 */
namespace tcmodel {
/** @brief 数据容量固定；预留覆盖在途结果，父结果复用已消费子槽，不需要额外空槽。
 * @note 读在授权时取快照；写到期提交；所有接口使用有限寄存通道。
 */
class DpReductionStore : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>           clk{"clk"}, reset{"reset"};
  ReceivePort<LocalFrame>        frames{"frames"}, releases{"releases"};
  SendPort<LocalFrame>           frame_results{"frame_results"};
  SendPort<LocalCapacity>        capacity{"capacity"};
  ReceivePort<MmaWork>           reservations{"reservations"};
  SendPort<MmaWork>              reserved{"reserved"};
  ReceivePort<LocalReadRequest>  reads{"reads"};
  SendPort<LocalReadResponse>    read_results{"read_results"};
  ReceivePort<LocalWriteRequest> leaf_writes{"leaf_writes"}, add_writes{"add_writes"};
  SendPort<MemoryResponse>       leaf_results{"leaf_results"}, add_results{"add_results"};
  SendPort<MmaCommit>            leaf_commits{"leaf_commits"},
      add_commits{"add_commits"};  ///< 实际提交直接通知局部控制。
  explicit DpReductionStore(sc_core::sc_module_name name, MmaPipelineConfig config = {},
                            std::size_t owner = 0);
  ~DpReductionStore() override;
  [[nodiscard]] LocalReductionStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
}
