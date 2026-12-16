#pragma once
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file operand_collector.hpp @brief 有限读取在途槽、片段收集与广播根发射。 */
namespace tcmodel {
namespace detail {
struct OperandEndpoint;
template <class Stages, class Workers>
class OperandFabric;
}
/** @brief 通过存储请求／响应收集操作数，按根端口和批次顺序流式发出片段。 */
class OperandCollector : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>                      clk{"clk"}, reset{"reset"};
  ReceivePort<MmaBatch>                     batches{"batches"};
  SendPort<OperandPanelRelease>             panel_releases{"panel_releases"};
  SendPort<MemoryRequest>                   a_reads{"a_reads"}, b_reads{"b_reads"};
  ReceivePort<MemoryResponse>               a_results{"a_results"}, b_results{"b_results"};
  sc_core::sc_vector<SendPort<OperandFlit>> a_roots, b_roots;
  sc_core::sc_port<ReceiveIf<OperandPrefetch>, 1, sc_core::SC_ZERO_OR_MORE_BOUND> prefetch{
      "prefetch"};
  explicit OperandCollector(sc_core::sc_module_name name, MmaPipelineConfig config = {});
  ~OperandCollector() override;
  void attach(detail::OperandEndpoint&);
  [[nodiscard]] std::size_t active_panels() const;
  [[nodiscard]] std::size_t valid_bytes() const;
  [[nodiscard]] MmaStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file) const;  ///< 读取在途数与组装槽占用。

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  friend class CooperativeMma;
  template <class Stages, class Workers>
  friend class detail::OperandFabric;
  void deposit_b(std::uint64_t tag, std::uint64_t serial, std::size_t address,
                 const std::uint32_t* data);
  void advance();  // Paired local port study advances both from the parent clock.
  void tick();
};
}
