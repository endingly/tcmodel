#pragma once
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file mma_scheduler.hpp @brief 上下文轮询和每拍一个子块批次的地址调度。 */
namespace tcmodel {
/** @brief 在固定数量上下文间轮询，每拍最多输出一个子块批次；新命令下一拍起参与发射。 */
class MmaScheduler : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>             clk{"clk"}, reset{"reset"};
  ReceivePort<MmaContext>          commands{"commands"};
  SendPort<MmaBatch>               batches{"batches"};
  ReceivePort<OperandPanelRelease> panel_releases{"panel_releases"};
  sc_core::sc_port<SendIf<MmaBatch>, 1, sc_core::SC_ZERO_OR_MORE_BOUND> announcements{
      "announcements"};  ///< 可选的提前预留元数据。
  sc_core::sc_vector<SendPort<LocalFrame>>       frames;
  sc_core::sc_vector<ReceivePort<LocalFrame>>    frame_results;
  sc_core::sc_vector<ReceivePort<LocalCapacity>> capacity;
  sc_core::sc_vector<sc_core::sc_in<unsigned>>   tile_ready;
  explicit MmaScheduler(sc_core::sc_module_name name, MmaPipelineConfig config = {});
  ~MmaScheduler() override;
  [[nodiscard]] MmaStatistics statistics() const;  ///< 调度未发射原因累计统计。
  void trace(sc_core::sc_trace_file* file) const;  ///< 注册发射与互斥等待原因。

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
}
