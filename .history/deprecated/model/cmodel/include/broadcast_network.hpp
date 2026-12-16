#pragma once
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file broadcast_network.hpp @brief 有限链路宽度与缓冲的寄存树形广播。 */
namespace tcmodel {
/** @brief 一棵独立广播树，目标掩码决定实际转发分支。
 * @note 同一分叉的所有目标子节点均可接收时才复制，片段不会部分发送后重发。
 * @note 每个节点每拍最多转发一项；根入口及各层链路均具有配置的寄存延迟。
 */
class BroadcastNetwork : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>                      clk{"clk"}, reset{"reset"};
  ReceivePort<OperandFlit>                  input{"input"};
  sc_core::sc_vector<SendPort<OperandFlit>> outputs;
  explicit BroadcastNetwork(sc_core::sc_module_name name, BroadcastConfig config = {});
  ~BroadcastNetwork() override;
  [[nodiscard]] BroadcastStatistics statistics() const;
  [[nodiscard]] std::size_t node_count() const;
  /// Registered occupancy by node class, independent of SC_METHOD execution order.
  [[nodiscard]] std::array<std::uint64_t, 3> occupancy() const;
  /// Leaf payload occupancy, counting each shared slot once. occupancy() stays logical.
  [[nodiscard]] std::uint64_t physical_leaves() const;
  [[nodiscard]] std::uint64_t physical_branches() const;
  void trace(sc_core::sc_trace_file* file) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
}
