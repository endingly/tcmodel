#include <stdexcept>
#include <tcmodel/cmodel/mma_config.hpp>
#include <tuple>

namespace tcmodel {
std::size_t MmaPipelineConfig::credit_limit() const {
  if (hierarchical())
    return 0;
  const auto max = std::numeric_limits<std::size_t>::max();
  auto       sum = [&](std::size_t a, std::size_t b) {
    if (b > max - a)
      throw std::invalid_argument("回环容量计数溢出");
    return a + b;
  };
  auto product = [&](std::size_t a, std::size_t b) {
    if (a && b > max / a)
      throw std::invalid_argument("回环容量计数溢出");
    return a * b;
  };
  /// 主回环按全局任务、加法器和写回预算计数，局部读写及通道另留反馈余量。
  auto       total    = product(2, queues.reductions);
  const auto lane     = sum(sum(product(2, engine_queue), adder_latency), 2);
  total               = sum(total, product(adders, lane));
  total               = sum(total, writeback_queue);
  const auto feedback = product(product(2, engine_count()), sum(local.pending, 4));
  const auto ring     = sum(total, feedback);
  if (ring < 2 || reduction_credits >= ring)
    throw std::invalid_argument("回环必须保留至少一个空槽");
  /// 自动配置保留局部反馈余量，避免仅剩一个气泡时回环吞吐塌缩。
  return reduction_credits ? reduction_credits : total;
}

bool MmaPipelineConfig::reference_memory() const {
  auto matches = [](const BankedMemoryConfig& m) {
    return m.capacity == 65536 && m.bank.banks == 32 && m.bank.read_ports == 1 &&
           m.bank.write_ports == 1 && m.bank.mode == BankPortMode::shared &&
           m.read_bandwidth == 32 && m.write_bandwidth == 32 && m.read_latency == 1 &&
           m.write_latency == 1 && m.pending == 128;
  };
  return !use_tmem && matches(shared) && shared.clients == 4;
}
bool MmaPipelineConfig::reference_architecture() const {
  const auto baseline = profile(dp.dp_width);
  return !hierarchical() && !ordered_broadcast && operand_layout == OperandLayout::xor32 &&
         operand_reuse && !operand_group_rows && !operand_group_columns && !panel_round_robin &&
         !tile_round_robin && !balanced_writeback && !early_frame_release && reference_memory() &&
         local_slots() == 4 * dp.dp_width && local.read_latency == 1 && local.write_latency == 1 &&
         local.pending == 8 && local.control_latency == 1 && reservation_window == 4 &&
         std::tie(rows, columns, contexts, adders, adder_latency, adder_ii, broadcast_latency,
                  broadcast_fanout, broadcast_width, link_depth, engine_queue, writeback_queue,
                  writeback_latency, queues.commands, queues.operands, queues.reductions,
                  queues.completions, reduction.return_width, reduction_credits,
                  dp.multiplier_latency, dp.adder_latency, dp.multiplier_ii, dp.adder_ii) ==
             std::tie(baseline.rows, baseline.columns, baseline.contexts, baseline.adders,
                      baseline.adder_latency, baseline.adder_ii, baseline.broadcast_latency,
                      baseline.broadcast_fanout, baseline.broadcast_width, baseline.link_depth,
                      baseline.engine_queue, baseline.writeback_queue, baseline.writeback_latency,
                      baseline.queues.commands, baseline.queues.operands,
                      baseline.queues.reductions, baseline.queues.completions,
                      baseline.reduction.return_width, baseline.reduction_credits,
                      baseline.dp.multiplier_latency, baseline.dp.adder_latency,
                      baseline.dp.multiplier_ii, baseline.dp.adder_ii);
}
}
