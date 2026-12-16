#pragma once
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file dp_array.hpp @brief 各 DP 独立拼接操作数并发射的物理阵列。 */
namespace tcmodel {
/** @brief 每个 DP 独立组装 A/B，并通过有限元数据窗口提前连续预留结果槽。
 * @note 窗口仅窥视已可见的批次描述，不扩大操作数拼接容量；授权按任务标识关联。
 */
class DpArray : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>                         clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<ReceivePort<OperandFlit>> a_inputs, b_inputs;
  sc_core::sc_vector<SendPort<ComputeResult>>  results;
  sc_core::sc_port<ReceiveIf<MmaBatch>, 1, sc_core::SC_ZERO_OR_MORE_BOUND> announcements{
      "announcements"};                 ///< 可选的已知批次，仍使用原有预留窗口。
  SendPort<MmaIssue> issues{"issues"};  ///< 每个 DP 保留一个待发槽；阻塞时反压对应 DP。
  sc_core::sc_vector<SendPort<MmaWork>>                                         reservations;
  sc_core::sc_vector<ReceivePort<MmaWork>>                                      reserved;
  sc_core::sc_port<ReceiveIf<ColumnBinding>, 1, sc_core::SC_ZERO_OR_MORE_BOUND> bindings{
      "bindings"};
  explicit DpArray(sc_core::sc_module_name name, MmaPipelineConfig config = {});
  ~DpArray() override;
  // Ordered 4x2 K16 workers only. A partner binds both workers in one call.
  void study_group_issue(DpArray* partner = nullptr);
  void study_pause(LeafPause local);
  void study_pause_b0() { study_pause({0, 1, 53, 11, 0}); }
  [[nodiscard]] MmaStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file,
             bool compute_internals = false) const;  ///< 队列与握手波形，可选运算内部级。

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
  void drive();
};
}
