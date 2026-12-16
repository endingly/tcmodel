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
  if (mode != BroadcastMode::baseline &&
      (mode > BroadcastMode::shared_tree || mode < BroadcastMode::baseline ||
       (leaves != 2 && leaves != 4) || fanout != 2 || latency != 1 || depth != 2))
    throw std::invalid_argument(
        "broadcast experiment requires a binary 2/4-leaf tree, latency 1, depth 2");
  if (!leaves || leaves > 64 || fanout < 2 || fanout > 64 || !width || width > 16 || !latency ||
      !depth)
    throw std::invalid_argument("广播叶数、分支数、宽度、延迟或缓冲深度无效");
}
std::size_t MmaPipelineConfig::operand_data_bytes() const {
  (void)engine_count();
  (void)dp.latency();
  if (!queues.operands)
    throw std::invalid_argument("操作数描述符数量必须为正数");
  const auto per = dp.fixed_k16() ? 128 : 2 * dp.dp_width * (rows + columns);
  if (prefetch_ab > 3)
    throw std::invalid_argument("预取面板最多三个");
  const auto extra = prefetch_ab * 512;
  if (queues.operands > (std::numeric_limits<std::size_t>::max() - extra) / per)
    throw std::invalid_argument("收集器数据预算溢出");
  return per * queues.operands + extra;
}
std::size_t MmaPipelineConfig::operand_panel_count() const {
  if (!queues.operands)
    throw std::invalid_argument("操作数缓存数量必须为正数");
  if (dp.fixed_k16()) {
    if (queues.operands < 4 || queues.operands % 4)
      throw std::invalid_argument("K16 每四个描述符配备一对 256 B 面板");
    return queues.operands / 4;
  }
  return operand_reuse ? std::min<std::size_t>(4, queues.operands) : queues.operands;
}
std::size_t MmaPipelineConfig::operand_panel_bytes() const {
  return (operand_data_bytes() - prefetch_ab * 512) / operand_panel_count();
}
Shape MmaPipelineConfig::operand_group_shape(Shape shape) const {
  if ((dp.fixed_k16() && shape.k != 16) || !shape.m || shape.m > 16 || !shape.n || shape.n > 8 ||
      !shape.k || shape.k > 64)
    throw std::invalid_argument("输出子块组形状无效");
  (void)operand_data_bytes();
  Shape best{std::min(rows, shape.m), std::min(columns, shape.n), shape.k};
  if (!operand_reuse)
    return best;
  // 每 DP 的这一组按 K 前缀连续推进。各层最多同时保存每个子块的一个左值。
  auto group_limit = frame_capacity() / frame_cost(shape);
  if (deferred() && !dp.fixed_k16() && !direct_short(shape))
    group_limit = state_slots();
  if (hierarchy.pooled()) {
    const auto groups = (shape.k + dp.dp_width - 1) / dp.dp_width;
    for (std::size_t l = 0; l < 3; ++l)
      if (groups > (1U << l))
        group_limit = std::min(group_limit, hierarchy.cells(l));
  }
  if (operand_group_rows) {
    const auto m = std::min(
        shape.m, direct_short(shape) && short_group_rows ? short_group_rows : operand_group_rows);
    const auto n     = std::min(shape.n, operand_group_columns);
    const auto tiles = ((m + rows - 1) / rows) * ((n + columns - 1) / columns);
    if ((!direct_short(shape) && tiles > group_limit) ||
        2 * std::min(shape.k, dp.dp_width) * (m + n) > operand_panel_bytes())
      throw std::invalid_argument("指定子块组超过帧信用或操作数缓存容量");
    return {m, n, shape.k};
  }
  const auto limit =
      std::max<std::size_t>(1, frame_capacity() / ((hierarchical() ? 2 : 4) * frame_cost(shape)));
  std::tuple<std::size_t, int, std::size_t> score{};
  for (std::size_t nr = 1; nr <= (shape.m + rows - 1) / rows; ++nr)
    for (std::size_t nc = 1; nc <= (shape.n + columns - 1) / columns; ++nc) {
      const auto m = std::min(shape.m, nr * rows), n = std::min(shape.n, nc * columns);
      const auto bytes     = 2 * std::min(shape.k, dp.dp_width) * (m + n);
      const auto candidate = std::tuple{nr * nc, -static_cast<int>(m + n), nc};
      if (nr * nc <= limit && nr * nc <= group_limit && bytes <= operand_panel_bytes() &&
          candidate > score) {
        best  = {m, n, shape.k};
        score = candidate;
      }
    }
  return best;
}
std::size_t MmaPipelineConfig::local_slots() const {
  if (deferred())
    return state_slots() + hierarchy.fifo[0];
  if (hierarchical())
    return hierarchy.cells(0) + hierarchy.cells(1) + hierarchy.cells(2) + hierarchy.fifo[0] +
           hierarchy.fifo[1] + hierarchy.fifo[2] +
           (hierarchy.l0_tail_share ? 0 : hierarchy.l0_tail_fifo);
  return local.slots_per_dp ? local.slots_per_dp : 4 * dp.dp_width;
}
std::size_t MmaPipelineConfig::output_buffer_bytes() const {
  return output_buffer_bits(false) / 8;
}
std::size_t MmaPipelineConfig::output_buffer_bits(bool packed) const {
  if (!hierarchical())
    return 0;
  // DP 出口、加法入口双操作数与出口、根表(C 与根)、D 选择与待确认共用的表。
  // C 读响应和 D 写请求有数据。仅旧协议的 D 确认与完成事件有数值。
  // 二拍配对为每个非专用 Final 加法器额外保存一对操作数。
  for (auto n : {engine_queue, queues.reductions, writeback_queue, shared.read_bandwidth,
                 shared.write_bandwidth})
    if (n > 1024)
      throw std::invalid_argument("分层输出容量超限");
  // DP 出口、加法入口/出口及根保存扩展值，C、D 和存储通道保持 32 位。
  const auto dp_outputs =
      engine_count() * engine_queue * (packed ? local_word_bits() : local_word_bytes() * 8);
  const auto wide = level_adders(0) * hierarchy.l0_output_extra + adders * (2 + engine_queue) +
                    queues.reductions + (hierarchy.pair_latency == 2 ? (adders - 4) * 2 : 0);
  const auto narrow =
      queues.reductions + writeback_queue + (forward_d() ? 128 : 0) +
      (tmem.tag_ack ? 2 * memory_link_depth() : 3 * memory_link_depth() + completion_depth());
  return dp_outputs + (packed ? dp.reduction.partial_bits() : dp.partial_bytes() * 8) * wide +
         32 * narrow;
}
std::size_t MmaPipelineConfig::engine_count() const {
  if (!rows || rows > 16 || !columns || columns > 8)
    throw std::invalid_argument("阵列行列超出支持范围");
  return rows * columns;
}
std::size_t MmaPipelineConfig::multiplier_count() const {
  return engine_count() * dp.dp_width;
}
void MmaPipelineConfig::validate() const {
  (void)dp.latency();
  (void)engine_count();
  if (!dp.reduction.baseline() && !hierarchical())
    throw std::invalid_argument("扩展归约要求分层 DP8 后端");
  if (architecture != ReductionArchitecture::dynamic && !hierarchical())
    throw std::invalid_argument("未知归约架构");
  if ((frame_admission == FrameAdmissionPolicy::streaming && !hierarchical()) ||
      (frame_admission == FrameAdmissionPolicy::direct_short_k &&
       ((!reconfigurable() && !deferred()) || !short_entries || short_entries > 24)) ||
      (frame_admission != FrameAdmissionPolicy::group &&
       frame_admission != FrameAdmissionPolicy::streaming &&
       frame_admission != FrameAdmissionPolicy::direct_short_k))
    throw std::invalid_argument(
        "逐子块准入需要分层后端，短 K 直达需要可重配置后端和每 DP 1～24 个标签");
  if (short_group_rows && (frame_admission != FrameAdmissionPolicy::direct_short_k ||
                           !operand_group_rows || short_group_rows > 16 || short_group_rows % rows))
    throw std::invalid_argument("短 K 分组行数需要直达模式与显式分组，并且为 4 的倍数且不超过 16");
  const auto& h = hierarchy;
  if ((fixed_cpa || root_c_writes != 1) &&
      (!dp.native16 || dp.k16_bits != 85 || !deferred() || !use_tmem ||
       h.root_layout != RootLayout::k16_banked || rows != 4 || columns != 2 ||
       (fixed_cpa && cpa_ports() != 2) || (root_c_writes != 1 && root_c_writes != 2)))
    throw std::invalid_argument(
        "固定 CPA 或双写 C 需要原生 85 位 K16、4×2 阵列、八个根 bank。固定绑定每集群需两个 CPA，C "
        "写口限 1 或 2");
  if (c_return != CReturnPolicy::fifo &&
      (!(dp.native16 && dp.k16_bits == 85 && use_tmem && cd_reads() == 16 &&
         h.root_layout == RootLayout::k16_banked) ||
       (c_return != CReturnPolicy::staged && c_return != CReturnPolicy::window &&
        c_return != CReturnPolicy::banked)))
    throw std::invalid_argument("C 返回寄存级需要原生 85 位 K16、八个根 bank 和 TMEM 每拍 16 字");
  if (tcgen05 && shared.capacity > tcgen05_smem_max)
    throw std::invalid_argument("tcgen05 每 SM 的共享内存不能超过 256 KiB");
  if (smem_operands || reorder_b) {
    if (!tcgen05 ||
        (reorder_b && (!operand_reuse || operand_group_rows != 8 || operand_group_columns != 8)))
      throw std::invalid_argument("SMEM 布局需要整指令配置，B 重排要求 8×8 面板");
    if (smem_operands) {
      smem_operands->a.format.validate_fp16();
      smem_operands->b.format.validate_fp16();
    }
  }
  if (late_handoff && !segment_chain)
    throw std::invalid_argument("延后交接需要启用同链分段交接");
  if ((trace_switches && !tcgen05) || ((early_schedule || segment_chain) &&
                                       (!tcgen05 || instruction_slots < 2 || engine_count() != 8 ||
                                        (early_schedule && prefetch_ab))))
    throw std::invalid_argument("指令切换实验需要双指令槽、8 个 DP16，提前调度与面板预取分开");
  if ((prefetch_tail && !prefetch_ab) || (pack_m64 && (!tcgen05 || tcgen05_lane)) ||
      (prefetch_ab && (prefetch_ab > 3 || !tcgen05 || !operand_reuse || operand_group_rows != 8 ||
                       operand_group_columns != 8 || group_order != 6)))
    throw std::invalid_argument("半区自动分配需默认起始 lane，预取需整指令 8×8 面板和原组序");
  if (tcgen05 && (!instruction_slots ||
                  !(dp.native16 && dp.k16_bits == 85 && use_tmem && tmem.tag_ack && !tile_chain() &&
                    c_return == CReturnPolicy::fifo) ||
                  (tcgen05_lane != 0 && tcgen05_lane != 16)))
    throw std::invalid_argument(
        "tcgen05 需要原生 85 位 DP16、TMEM 标签确认、FIFO 返回和指令级依赖");
  if (tile_chain() &&
      (!(dp.native16 && dp.k16_bits == 85 && early_k16_dispatch && rows == 4 && columns == 2 &&
         operand_group_rows == 8 && operand_group_columns == 8 && group_order == 6) ||
       (chain_policy != ChainPolicy::tile && !forward_d())))
    throw std::invalid_argument("子块依赖需原生 K16 85 位、4×2、8×8 组和组龄提前派发");
  if (finalizer_stages != 3 &&
      (!(dp.native16 && dp.k16_bits == 85) || (finalizer_stages != 2 && finalizer_stages != 4)))
    throw std::invalid_argument("两拍或四拍最终化只支持原生 85 位 DP16");
  if (dp.fixed_k16()) {
    if (early_k16_dispatch && serial_admission)
      throw std::invalid_argument("K16 提前派发要求重叠准入");
    if (!deferred() || h.state_slots || h.feedback_forward || h.feedback_latency != 2 ||
        !ordered_broadcast || (cpa_ports() != 1 && cpa_ports() != 2 && cpa_ports() != 4) ||
        (broadcast_width != 8 && broadcast_width != 16))
      throw std::invalid_argument("固定 K16 需要顺序广播、独立 CPA 且无反馈槽");
    (void)operand_panel_count();
  } else if (k16_cpa_ports || serial_admission || early_k16_dispatch ||
             h.root_layout == RootLayout::k16_banked)
    throw std::invalid_argument("需要固定 K16 模式");
  if (deferred() != (dp.reduction.mode == DpReduction::deferred))
    throw std::invalid_argument("全 K 精确累加必须配套延迟 CPA 数据通路");
  if (deferred()) {
    if (h.state_slots &&
        (!ordered_broadcast || h.state_slots > h.frames ||
         (operand_group_rows / rows) * (operand_group_columns / columns) > h.state_slots))
      throw std::invalid_argument("动态状态槽要求顺序广播，槽数须覆盖一个整组且不超过帧数");
    if (!use_tmem || !tmem.tag_ack || !h.banked_roots() ||
        frame_admission !=
            (dp.fixed_k16() ? FrameAdmissionPolicy::group : FrameAdmissionPolicy::direct_short_k) ||
        !operand_reuse || panel_round_robin || tile_round_robin || h.group_demand ||
        h.pair_latency != 1 || h.pair_ports != BankPortMode::separate || h.fifo[0] != 2 ||
        std::any_of(h.pair_slots.begin(), h.pair_slots.end(), [](auto n) { return n != 0; }) ||
        (final_ports() != 1 && final_ports() != 2 && final_ports() != 4) ||
        adders != 4 * final_ports() || h.feedback_latency < 2 || h.feedback_latency > 5)
      throw std::invalid_argument(
          "延迟 CPA 要求连续整组、短 K 直达、双项宽通道、分区根表、TMEM 标签写回、每集群 1/2/4 "
          "个最终端口与 2～5 拍反馈");
  } else if (h.state_slots || h.feedback_forward || h.feedback_latency != 2)
    throw std::invalid_argument("反馈时序参数仅适用于延迟 CPA");
  if (group_order > 6 || ((group_order || front_profile) && !continuous_groups()))
    throw std::invalid_argument("组顺序支持 0～6，年龄仲裁与首组观测需要分离配对槽和连续整组调度");
  if (!h.l0_burst || h.l0_burst > 4 || h.l0_tail_fifo > 8 ||
      ((h.l0_burst != 1 || h.l0_tail_fifo) && (!reconfigurable() || adders != 24)))
    throw std::invalid_argument("L0 连续授权 1～4，独立末项深度 0～8，实验选项要求可重配置 24 路");
  if (h.l0_output_extra > 4 || (h.l0_output_extra && !h.l0_tail_fifo))
    throw std::invalid_argument("L0 额外出口槽支持 0～4 项，扩展需要启用末项队列");
  if (h.l0_priority > 3 || h.l0_tail_share > 2 ||
      ((h.l0_priority || h.l0_tail_share) && (!h.pooled() || !h.l0_tail_fifo)) ||
      (h.l0_tail_share && (h.l0_tail_fifo > h.cells(0) || h.pair_ports != BankPortMode::shared ||
                           h.pair_latency != 1)))
    throw std::invalid_argument(
        "L0 队首策略和复用要求分离槽及末项队列，复用只建模一拍 1RW 基线且末项不超过 L0 容量");
  const bool slots =
      std::any_of(h.pair_slots.begin(), h.pair_slots.end(), [](auto n) { return n != 0; });
  if ((slots || h.pair_latency != 1 || h.pair_ports != BankPortMode::separate ||
       h.root_layout != RootLayout::global || h.group_demand || tmem.tag_ack || tmem.mma_width) &&
      ((!reconfigurable() && !deferred()) || !use_tmem))
    throw std::invalid_argument("B.5 参数需要 reconfigurable 与 TMEM");
  if (slots &&
      (std::any_of(h.pair_slots.begin(), h.pair_slots.end(), [](auto n) { return !n || n > 64; }) ||
       panel_round_robin || tile_round_robin ||
       frame_admission == FrameAdmissionPolicy::streaming || !operand_reuse))
    throw std::invalid_argument("分离配对槽需要三级正深度和连续整组调度");
  if ((h.pair_latency != 1 && h.pair_latency != 2) ||
      (h.pair_ports != BankPortMode::shared && h.pair_ports != BankPortMode::separate) ||
      (h.root_layout != RootLayout::global && h.root_layout != RootLayout::cluster &&
       !h.banked_roots()) ||
      queues.reductions % h.root_banks())
    throw std::invalid_argument("配对端口、读取延迟或根表分区无效");
  if (!h.acks_per_lane || h.acks_per_lane > 2 || (!tmem.tag_ack && h.acks_per_lane != 1))
    throw std::invalid_argument("标签写回每通道支持 1 或 2 个确认端口");
  if (tmem.tag_ack &&
      (!final_ports() || final_ports() > 4 || !h.write_tags || h.write_tags > 1024 ||
       h.write_tags % (4 * final_ports()) || writeback_queue % (4 * final_ports())))
    throw std::invalid_argument("标签和 D 队列须按物理输出通道等分");
  if (reconfigurable() && (!final_ports() || final_ports() > 4))
    throw std::invalid_argument("每集群最终加法端口应为 1～4");
  if (hierarchical()) {
    if (dp.reference_width() != 8 || rows != 4 || columns != (dp.fixed_k16() ? 2U : 4U) ||
        (!deferred() && adders != 32 && adders != 24))
      throw std::invalid_argument("分层归约只支持 4×4 DP8 和 24 或 32 个额外加法器");
    if (local.slots_per_dp || local.read_latency != 1 || local.write_latency != 1 ||
        local.control_latency != 1 || balanced_writeback || local.pending != 8 ||
        reduction_credits != 480 || reduction.return_width != 32)
      throw std::invalid_argument("分层归约使用独立配对端口，不能覆盖动态后端专用参数");
    if (!hierarchy.frames ||
        hierarchy.frames > (dp.fixed_k16()        ? 64U
                            : continuous_groups() ? 32U
                                                  : 21U) ||
        std::any_of(hierarchy.fifo.begin(), hierarchy.fifo.end(),
                    [](auto n) { return !n || n > 64; }) ||
        local_slots() * local_word_bytes() > 256 || output_buffer_bytes() > 4096)
      throw std::invalid_argument("分层帧与 FIFO 须为正数，累加和输出调度各限 4 KiB");
  }
  if ((operand_group_rows == 0) != (operand_group_columns == 0) || operand_group_rows > 16 ||
      operand_group_columns > 8 ||
      (operand_group_rows &&
       (!operand_reuse || operand_group_rows % rows || operand_group_columns % columns)))
    throw std::invalid_argument("指定子块组须同时设置行列、启用复用且为阵列行列的整数倍");
  const auto max = std::numeric_limits<std::size_t>::max();
  if (adders > max - engine_count() || contexts > max / (128 * (2 * (64 / dp.dp_width) - 1)))
    throw std::invalid_argument("上下文或运算单元计数溢出");
  if (ordered_broadcast && !operand_reuse)
    throw std::invalid_argument("顺序广播要求启用操作数复用与批次预告");
  if (operand_layout != OperandLayout::row_major && operand_layout != OperandLayout::xor32 &&
      operand_layout != OperandLayout::k_slice)
    throw std::invalid_argument("操作数布局模式无效");
  shared.validate();
  if (!use_tmem && (tmem.arbitration != TmemArbitration::source || tmem.xor_shift != 2))
    throw std::invalid_argument("TMEM 映射或仲裁实验需要启用 TMEM");
  if (use_tmem) {
    if (!hierarchical())
      throw std::invalid_argument("TMEM 需要分层 DP8 后端");
    tmem.validate();
  }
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
std::array<unsigned, 4> MmaPipelineConfig::finalizer_bits() const {
  if (!deferred())
    return {};
  const auto merged = (dp.fixed_k16() ? dp.k16_bits : 87U) + 4;
  // 低段保存 43 位和及一位进位、两路 42 位高段和四位分类标志。
  if (finalizer_stages == 4)
    return {43 + 1 + 2 * 42 + 4, merged, 38, 36};
  if (finalizer_stages == 2)
    return {merged, 36, 0, 0};
  return {merged, 38, 36, 0};
}

MmaPipelineConfig MmaPipelineConfig::fp16_k16() {
  auto c               = profile(16);
  c.dp                 = DpPipelineConfig::fp16_dp16();
  c.architecture       = ReductionArchitecture::deferred_cpa;
  c.rows               = 4;
  c.columns            = 2;
  c.contexts           = 7;
  c.reservation_window = 6;
  c.operand_layout     = OperandLayout::k_slice;
  c.operand_group_rows = c.operand_group_columns = 8;
  c.queues.operands                              = 12;
  c.ordered_broadcast = c.early_k16_dispatch = true;
  c.group_order                              = 6;
  c.hierarchy.frames                         = 34;
  c.hierarchy.root_layout                    = RootLayout::banked;
  c.queues.reductions                        = 160;
  c.hierarchy.final_ports = c.k16_cpa_ports = 2;
  c.adders                                  = 8;
  c.dp.adder_latency = c.adder_latency = 2;
  c.writeback_queue                    = 32;
  c.hierarchy.acks_per_lane            = 2;
  c.use_tmem = c.tmem.tag_ack = true;
  c.tmem.read_latency = c.tmem.write_latency = 2;
  c.tmem.mma_width                           = 16;
  c.validate();
  return c;
}

MmaPipelineConfig MmaPipelineConfig::fp16_root9() {
  auto c                  = fp16_k16();
  c.hierarchy.root_layout = RootLayout::k16_banked;
  c.queues.reductions     = 72;
  c.chain_policy          = ChainPolicy::tile;
  c.fixed_cpa             = true;
  c.root_c_writes         = 2;
  c.validate();
  return c;
}

MmaPipelineConfig MmaPipelineConfig::tcgen05_fp16() {
  auto c            = fp16_root9();
  c.tcgen05         = true;
  c.shared.capacity = tcgen05_smem_max;
  c.chain_policy    = ChainPolicy::command;
  c.validate();
  return c;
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
