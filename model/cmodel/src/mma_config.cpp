#include <stdexcept>
#include <tcmodel/cmodel/mma_config.hpp>
#include <tuple>
namespace tcmodel {
void BankConfig::validate() const {
  if (!banks || !read_ports || !write_ports)
    throw std::invalid_argument("bank 和端口数量必须为正数");
  if (read_ports > std::numeric_limits<std::size_t>::max() - write_ports)
    throw std::invalid_argument("bank 端口计数溢出");
  if (mode != BankPortMode::separate && mode != BankPortMode::shared)
    throw std::invalid_argument("bank 端口组织无效");
}
void BankedMemoryConfig::validate() const {
  bank.validate();
  if (capacity % 4 || clients > std::numeric_limits<std::size_t>::max() / 2)
    throw std::invalid_argument("存储容量须四字节对齐且客户端数有效");
  for (auto v :
       {capacity, read_bandwidth, write_bandwidth, read_latency, write_latency, pending, clients})
    if (!v || v == std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument("存储资源与延迟无效");
  const auto limit = std::numeric_limits<std::size_t>::max();
  if (read_bandwidth > limit / 4 || write_bandwidth > limit / 4 || pending > limit / 2 ||
      clients > limit / (2 * pending))
    throw std::invalid_argument("存储缓冲或带宽计数溢出");
}
void BroadcastConfig::validate() const {
  if (!leaves || leaves > 64 || fanout < 2 || fanout > 64 || !width || width > 16 || !latency ||
      !depth)
    throw std::invalid_argument("广播叶数、分支数、宽度、延迟或缓冲深度无效");
}
std::size_t MmaPipelineConfig::operand_data_bytes() const {
  (void)engine_count();
  (void)dp.latency();
  if (!queues.operands)
    throw std::invalid_argument("操作数描述符数量必须为正数");
  const auto per = 2 * dp.dp_width * (rows + columns);
  if (queues.operands > std::numeric_limits<std::size_t>::max() / per)
    throw std::invalid_argument("收集器数据预算溢出");
  return per * queues.operands;
}
std::size_t MmaPipelineConfig::operand_panel_count() const {
  if (!queues.operands)
    throw std::invalid_argument("操作数缓存数量必须为正数");
  return operand_reuse ? std::min<std::size_t>(4, queues.operands) : queues.operands;
}
std::size_t MmaPipelineConfig::operand_panel_bytes() const {
  return operand_data_bytes() / operand_panel_count();
}
Shape MmaPipelineConfig::operand_group_shape(Shape shape) const {
  if (!shape.m || shape.m > 16 || !shape.n || shape.n > 8 || !shape.k || shape.k > 64)
    throw std::invalid_argument("输出子块组形状无效");
  (void)operand_data_bytes();
  Shape best{std::min(rows, shape.m), std::min(columns, shape.n), shape.k};
  if (!operand_reuse)
    return best;
  const auto limit =
      std::max<std::size_t>(1, local_slots() / (4 * reduction_frame_words(shape, dp.dp_width)));
  std::tuple<std::size_t, int, std::size_t> score{};
  for (std::size_t nr = 1; nr <= (shape.m + rows - 1) / rows; ++nr)
    for (std::size_t nc = 1; nc <= (shape.n + columns - 1) / columns; ++nc) {
      const auto m = std::min(shape.m, nr * rows), n = std::min(shape.n, nc * columns);
      const auto bytes     = 2 * std::min(shape.k, dp.dp_width) * (m + n);
      const auto candidate = std::tuple{nr * nc, -static_cast<int>(m + n), nc};
      if (nr * nc <= limit && bytes <= operand_panel_bytes() && candidate > score) {
        best  = {m, n, shape.k};
        score = candidate;
      }
    }
  return best;
}
std::size_t MmaPipelineConfig::local_slots() const {
  return local.slots_per_dp ? local.slots_per_dp : 4 * dp.dp_width;
}
std::size_t MmaPipelineConfig::engine_count() const {
  if (!rows || rows > 16 || !columns || columns > 8)
    throw std::invalid_argument("阵列行列超出支持范围");
  return rows * columns;
}
std::size_t MmaPipelineConfig::multiplier_count() const {
  return engine_count() * dp.dp_width;
}
std::size_t MmaPipelineConfig::credit_limit() const {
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
void MmaPipelineConfig::validate() const {
  (void)dp.latency();
  (void)engine_count();
  const auto max = std::numeric_limits<std::size_t>::max();
  if (adders > max - engine_count() || contexts > max / (128 * (2 * (64 / dp.dp_width) - 1)))
    throw std::invalid_argument("上下文或运算单元计数溢出");
  if (operand_layout != OperandLayout::row_major && operand_layout != OperandLayout::xor32)
    throw std::invalid_argument("操作数布局模式无效");
  shared.validate();
  if (shared.clients != 4)
    throw std::invalid_argument("MMA 局部存储需要四个客户端");
  for (auto v : {local_slots(), local.read_latency, local.write_latency, local.pending,
                 local.control_latency})
    if (!v || v > max / 128)
      throw std::invalid_argument("局部归约槽数、延迟或响应预留无效");
  for (auto v :
       {contexts, adders, adder_latency, adder_ii, broadcast_latency, broadcast_width, link_depth,
        engine_queue, reservation_window, writeback_queue, writeback_latency, queues.commands,
        queues.operands, queues.reductions, queues.completions, reduction.return_width})
    if (!v || v == std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument("MMA 资源与延迟必须为有效正数");
  if (reservation_window > max / engine_count())
    throw std::invalid_argument("预留窗口元数据计数溢出");
  if (reduction.return_width > max / 2)
    throw std::invalid_argument("credit 返回通道容量溢出");
  if (writeback_queue < 2)
    throw std::invalid_argument("写回队列至少需要两个槽，以保留归约结果的前进容量");
  (void)credit_limit();
  (void)operand_data_bytes();
  BroadcastConfig{columns, broadcast_fanout, broadcast_width, broadcast_latency, link_depth}
      .validate();
  BroadcastConfig{rows, broadcast_fanout, broadcast_width, broadcast_latency, link_depth}
      .validate();
}
bool MmaPipelineConfig::reference_memory() const {
  auto matches = [](const BankedMemoryConfig& m) {
    return m.capacity == 65536 && m.bank.banks == 32 && m.bank.read_ports == 1 &&
           m.bank.write_ports == 1 && m.bank.mode == BankPortMode::shared &&
           m.read_bandwidth == 32 && m.write_bandwidth == 32 && m.read_latency == 1 &&
           m.write_latency == 1 && m.pending == 128;
  };
  return matches(shared) && shared.clients == 4;
}
bool MmaPipelineConfig::reference_architecture() const {
  const auto baseline = profile(dp.dp_width);
  return operand_layout == OperandLayout::xor32 && operand_reuse && reference_memory() &&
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
MmaPipelineConfig MmaPipelineConfig::profile(std::size_t width) {
  MmaPipelineConfig c;
  c.dp.dp_width     = width;
  c.queues.operands = width;
  c.broadcast_width = width;
  if (width == 8)
    c.columns = 4;
  if (width == 16) {
    c.rows    = 2;
    c.columns = 4;
  }
  c.validate();
  return c;
}
}
