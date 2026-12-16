#pragma once
#include <array>
#include <optional>
#include <tcmodel/cmodel/mma_types.hpp>
#include <tcmodel/cmodel/operand_layout.hpp>
#include <tcmodel/fmodel/smem.hpp>
/** @file mma_config.hpp @brief 各公开子模块的固定硬件配置。 */
namespace tcmodel {
/** @brief bank 内端口是读写分离还是共享。 */
enum class BankPortMode { separate, shared };
/** @brief 地址以字节计，按 (address / 4) % banks 映射到 bank。 */
struct BankConfig {
  std::size_t  banks{32}, read_ports{1}, write_ports{1};
  BankPortMode mode{BankPortMode::shared};
  void validate() const;  ///< 检查 bank 和端口数。
};
/** @brief 一个独立 bank 存储模块的资源和响应预留。 */
struct BankedMemoryConfig {
  std::size_t capacity{65536};
  BankConfig  bank{};
  std::size_t read_bandwidth{32}, write_bandwidth{32};
  std::size_t read_latency{1}, write_latency{1};  ///< 从 bank 授权到读响应或写入提交的拍数。
  std::size_t pending{128};                       ///< 每个方向的候选请求与在途响应共享的预留项数。
  std::size_t clients{1};  ///< 各客户端独立端口；pending 是每客户端每方向的预留数。
  void validate() const;   ///< 检查四字节容量和非零资源。
};
/// Test stimulus. A/B bits select DP inputs, global DP index = worker*8 + local DP.
/// Phase is the first paused residue, including intervals wrapping through cycle zero.
struct LeafPause {
  std::uint64_t a{}, b{};
  std::uint32_t period{}, length{}, phase{};
  [[nodiscard]] bool active(std::uint64_t cycle) const {
    return period && (cycle % period + period - phase) % period < length;
  }
};
// Cooperative experiments. Input/output FIFO depths are set by the enclosing worker.
enum class BroadcastMode {
  baseline,
  root_one,
  edge_one,
  shallow,
  elastic,
  fixed,
  folded,
  compact,
  retimed,
  shared_leaf,  ///< Full multicast, two readers, count-based read addresses.
  direct_leaf,  ///< Store both read heads directly.
  shared_tree   ///< Direct heads, also share the two intermediate branches in a four-leaf tree.
};
/** @brief 单棵寄存广播树；一拍每条链路最多转发一个片段。 */
struct BroadcastConfig {
  std::size_t   leaves{1}, fanout{2}, width{4}, latency{1}, depth{2};
  BroadcastMode mode{BroadcastMode::baseline};
  void validate() const;  ///< 宽度为 FP16 元素数，范围 1～16。
};
enum class TmemMapping { lane, linear, xor_lane };
/// 1RW 共享端口按来源轮询，或先轮换读写方向再在方向内轮询客户端。
enum class TmemArbitration { source, direction };
/** @brief TMEM 单分区物理资源假设，配额按 32 位字计。 */
struct TensorMemoryConfig {
  std::size_t  banks{32}, read_latency{1}, write_latency{1}, pending{128};
  BankPortMode mode{BankPortMode::separate};
  TmemMapping  mapping{TmemMapping::xor_lane};  ///< 默认 local_lane XOR (column << 2)。
  void validate() const;
  [[nodiscard]] std::size_t bank(TmemAddress a) const;
  std::size_t     mma_width{};                           ///< 端口 0 每方向字数，零沿用 bank 数。
  bool            tag_ack{};                             ///< 端口 0 的写确认只返回标签和时刻。
  std::size_t     xor_shift{2};                          ///< XOR 映射的列号左移量。
  TmemArbitration arbitration{TmemArbitration::source};  ///< 每个 bank 轮询客户端和读写方向。
  [[nodiscard]] std::size_t width() const { return mma_width ? mma_width : banks; }
};
/** @brief 整组帧准入、逐子块帧准入、单组 K 直接预留根结果。 */
enum class FrameAdmissionPolicy { group, streaming, direct_short_k };
enum class ReductionArchitecture { dynamic, hierarchical, reconfigurable, deferred_cpa };
/** @brief 逐命令等待，或逐子块等待写确认并可选复用已舍入的 D。 */
enum class ChainPolicy { command, tile, tile_forward };
/// C 返回直接使用共享 FIFO，或将末 16 项拆为一拍寄存级。
enum class CReturnPolicy { fifo, staged, window, banked };
/** @brief 根表按全局、集群或 DP 所有者划分。 */
enum class RootLayout { global, cluster, banked, k16_banked };
/** @brief 入口深度含 DP 结果通道，三级共享帧号，数据槽可分离。 */
struct HierarchicalConfig {
  std::size_t                frames{16};
  std::array<std::size_t, 3> fifo{2, 6, 8};
  std::size_t final_ports{4};               ///< 可重配置模式每集群的根入口、最终加法和 D 汇入宽度。
  std::array<std::size_t, 3> pair_slots{};  ///< 全零沿用帧直接索引，非零时独立分配。
  std::size_t                pair_latency{1};
  BankPortMode               pair_ports{BankPortMode::separate};
  RootLayout                 root_layout{RootLayout::global};
  bool                       group_demand{};
  std::size_t                write_tags{128}, acks_per_lane{1};
  std::size_t l0_burst{1}, l0_tail_fifo{};  ///< 共享入口连续授权上限与每 DP 的独立末项深度。
  std::size_t l0_output_extra{};            ///< 每条 L0 加法通路的额外出口槽。
  std::size_t l0_priority{};                ///< 0 固定，1 剩余左值少，2 队列浅，3 队列深。
  std::size_t l0_tail_share{};              ///< 0 独立，1 共用 1RW，2 共用 1R1W。
  std::size_t state_slots{};                ///< 非零时首个实际更新动态分配，零时绑定帧号。
  std::size_t feedback_latency{2};          ///< 从接受更新到状态写回，含同步读和压缩。
  bool        feedback_forward{};           ///< 允许同沿写回前递至同一帧。
  [[nodiscard]] BankPortMode l0_ports() const {
    return l0_tail_share == 2 ? BankPortMode::separate : pair_ports;
  }
  [[nodiscard]] bool pooled() const { return pair_slots[0] != 0; }
  [[nodiscard]] std::size_t cells(std::size_t level) const {
    return pooled() ? pair_slots[level] : frames;
  }
  [[nodiscard]] bool banked_roots() const {
    return root_layout == RootLayout::banked || root_layout == RootLayout::k16_banked;
  }
  [[nodiscard]] std::size_t root_banks() const {
    if (root_layout == RootLayout::k16_banked)
      return 8;
    return root_layout == RootLayout::global ? 1 : root_layout == RootLayout::cluster ? 4 : 16;
  }
  static constexpr std::array<std::size_t, 4> adders{16, 8, 4, 4};
};
/** @brief 有限依赖唤醒和选择资源。 */
struct ReductionConfig {
  std::size_t return_width{32};  ///< 全局每拍最多接收的令牌归还数。
};
/** @brief 每 DP 独占的 2R2W 数据槽，零槽数表示自动配置为 4W，标准阵列合计 2 KiB 数据。 */
struct LocalReductionConfig {
  std::size_t slots_per_dp{}, read_latency{1}, write_latency{1}, pending{8};
  std::size_t control_latency{1};  ///< 从节点提交到可发局部读请求的最小拍数。
};
/** @brief MMA 计算子系统资源；实例创建后不可改变。 */
struct MmaPipelineConfig {
  DpPipelineConfig dp{};
  std::size_t      rows{4}, columns{8}, contexts{4}, adders{32};
  std::size_t      adder_latency{1}, adder_ii{1};
  std::size_t      broadcast_latency{1};  ///< 每跳寄存延迟，不再表示整个广播的固定延迟。
  std::size_t      broadcast_fanout{2}, broadcast_width{4}, link_depth{2};
  std::size_t      engine_queue{2};        ///< 各运算单元输入、输出的独立队列容量。
  std::size_t      writeback_queue{128};   ///< 至少两个槽，其中一个为归约保留。
  std::size_t      writeback_latency{1};   ///< 结果选择至写请求发出的寄存拍数。
  std::size_t      reservation_window{4};  ///< 每 DP 提前预留的控制记录数，不保存操作数。
  MmaQueueConfig   queues{};
  /// 顶层 SMEM 总量。整指令配置以单个 SM 计，双流水在构造时均分容量。
  BankedMemoryConfig   shared{65536, {}, 32, 32, 1, 1, 128, 4};
  LocalReductionConfig local{};  ///< 跨 K 批次局部归约存储，组内流水寄存器另计。
  ReductionConfig      reduction{};
  OperandLayout        operand_layout{OperandLayout::xor32};  ///< A/B 的物理字布局。
  bool                 ordered_broadcast{};  ///< 广播只传片段，DP 按已预告顺序配对。
  bool                 operand_reuse{true};  ///< 在既有收集器数据预算内复用子块组操作数。
  std::size_t          operand_group_rows{},
      operand_group_columns{};  ///< 均为零时自动选组，否则指定最大组形状，边缘裁剪。
  std::size_t
       group_order{};    ///< 0 轮询，1～3 按命令年龄，4～6 按子块组年龄，依次为准入、派发、两者。
  bool front_profile{};  ///< 仅观测每条请求的首组等待和首发路径。
  bool panel_round_robin{false};    ///< 每个 K 缓存区的全部子块发出后轮询上下文。
  bool tile_round_robin{false};     ///< 每个子块批次后轮询，缓存仍在最后一个子块发出后释放。
  bool balanced_writeback{false};   ///< 按实际局部端口，每拍每 DP 至多接纳一个叶及一个归约返回。
  bool early_frame_release{false};  ///< 根快照进入有界全局任务表后归还局部帧，无须等待 C。
  std::size_t           reduction_credits{480};  ///< 基线固定为 480；自定义配置可用零选择自动预算。
  ReductionArchitecture architecture{ReductionArchitecture::dynamic};
  HierarchicalConfig    hierarchy{};
  bool                  use_tmem{false};  ///< 分层 DP8 的独立矩阵累加存储。
  TensorMemoryConfig    tmem{};
  [[nodiscard]] std::size_t cd_reads() const {
    return use_tmem ? tmem.width() : shared.read_bandwidth;
  }
  [[nodiscard]] std::size_t cd_writes() const {
    return use_tmem ? tmem.width() : shared.write_bandwidth;
  }
  struct SmemOperands {
    Fp16SmemLayout a, b;
  };
  std::optional<SmemOperands> smem_operands;  ///< 整指令 A/B 的 SMEM 规范布局，缺省沿用原布局。
  bool                        reorder_b{};    ///< 仅改变 B 面板中物理字的请求顺序。
  [[nodiscard]] std::size_t resident_a_bytes(Shape s) const {
    return smem_operands ? smem_operands->a.bytes(s.m) : packed_fp16_bytes(s.m * s.k);
  }
  [[nodiscard]] std::size_t resident_bytes(Shape s) const {
    if (smem_operands)
      return resident_a_bytes(s) + smem_operands->b.bytes(s.n);
    return mma_shared_bytes(s) - (use_tmem ? 8 * s.m * s.n : 0);
  }
  FrameAdmissionPolicy frame_admission{FrameAdmissionPolicy::group};
  std::size_t          short_group_rows{};  ///< 直达时单独指定操作数组行数，零沿用通用布局。
  std::size_t          short_entries{12};   ///< 每 DP 轻量标签数，不含 FP32 数据。
  [[nodiscard]] bool direct_short(Shape shape) const {
    return frame_admission == FrameAdmissionPolicy::direct_short_k && shape.k <= 8;
  }
  [[nodiscard]] bool deferred() const {
    return architecture == ReductionArchitecture::deferred_cpa;
  }
  bool          fixed_cpa{};       ///< 固定 K16 每个 DP 独占本集群对应的最终化通路。
  std::size_t   root_c_writes{1};  ///< 每个根表 bank 的 C 阵列写口数，含前递。
  CReturnPolicy c_return{CReturnPolicy::fifo};
  [[nodiscard]] std::size_t c_return_slots() const {
    return c_return == CReturnPolicy::fifo ? 0 : 16;
  }
  ChainPolicy chain_policy{ChainPolicy::command};
  [[nodiscard]] bool tile_chain() const { return chain_policy != ChainPolicy::command; }
  [[nodiscard]] bool forward_d() const { return chain_policy == ChainPolicy::tile_forward; }
  std::size_t k16_cpa_ports{};      ///< 每集群独立 CPA 数，零沿用 C 端口数。
  std::size_t finalizer_stages{3};  ///< 2 规格化与舍入合拍，3 标准，4 将 85 位 CPA 切为 43+42。
  [[nodiscard]] std::array<unsigned, 4> finalizer_bits() const;
  bool early_k16_dispatch{};  ///< 仍整组预留，子块自身确认到齐后即可派发。
  bool serial_admission{};    ///< K16 的旧准入对照。
  [[nodiscard]] std::size_t cpa_ports() const {
    return k16_cpa_ports ? k16_cpa_ports : final_ports();
  }
  [[nodiscard]] std::size_t state_slots() const {
    if (dp.fixed_k16())
      return 0;
    return hierarchy.state_slots ? hierarchy.state_slots : hierarchy.frames;
  }
  [[nodiscard]] bool continuous_groups() const { return deferred() || hierarchy.pooled(); }
  // Sum/Carry 各 87 位，另有 NaN、±Inf 和全负零四个标志。
  [[nodiscard]] std::size_t local_word_bits() const {
    return dp.fixed_k16() ? 2 * dp.k16_bits + 4 : deferred() ? 178 : dp.reduction.partial_bits();
  }
  [[nodiscard]] std::size_t local_word_bytes() const { return (local_word_bits() + 7) / 8; }
  [[nodiscard]] bool hierarchical() const {
    return architecture == ReductionArchitecture::hierarchical || reconfigurable() || deferred();
  }
  [[nodiscard]] bool reconfigurable() const {
    return architecture == ReductionArchitecture::reconfigurable;
  }
  [[nodiscard]] std::size_t final_ports() const {
    return (reconfigurable() || deferred()) ? hierarchy.final_ports : 1;
  }
  // 扩大 bank 数时保持输出侧寄存容量，避免把额外数据缓存计成端口收益。
  [[nodiscard]] std::size_t memory_link_depth() const {
    if (use_tmem)
      return 128;
    auto depth = 2 * (shared.read_bandwidth + shared.write_bandwidth);
    return reconfigurable() ? std::min<std::size_t>(128, depth) : depth;
  }
  [[nodiscard]] std::size_t completion_depth() const {
    if (use_tmem)
      return 64;
    return reconfigurable() ? std::min<std::size_t>(64, 2 * shared.write_bandwidth)
                            : 2 * shared.write_bandwidth;
  }
  [[nodiscard]] std::size_t frame_capacity() const {
    return hierarchical() ? hierarchy.frames : local_slots();
  }
  [[nodiscard]] std::size_t frame_cost(Shape shape) const {
    return hierarchical() ? 1 : reduction_frame_words(shape, dp.dp_width);
  }
  /// 分层模式下上三级为 8/4/4，其余通路属于 L0。
  [[nodiscard]] std::size_t level_adders(std::size_t level) const {
    if (deferred())
      return level == 3 ? adders : 0;
    return level == 0 && adders == 24 ? 8 : HierarchicalConfig::adders.at(level);
  }
  /// 每个所有者最坏可占满共享加法流水，顺序位覆盖全部在途二元项与末项。
  [[nodiscard]] std::size_t l0_order_depth() const {
    return hierarchy.l0_tail_fifo ? hierarchy.l0_tail_fifo + hierarchy.pair_latency +
                                        adder_latency + engine_queue + hierarchy.l0_output_extra
                                  : 0;
  }
  [[nodiscard]] std::size_t output_buffer_bits(bool packed) const;
  [[nodiscard]] std::size_t output_buffer_bytes() const;       ///< 分层模式的输出调度数据预算。
  void validate() const;                                       ///< 验证固定资源及计数溢出。
  [[nodiscard]] std::size_t operand_data_bytes() const;        ///< 操作数数据总预算，单位为字节。
  [[nodiscard]] std::size_t operand_panel_count() const;       ///< 复用模式下至多四个固定缓存区。
  [[nodiscard]] std::size_t operand_panel_bytes() const;       ///< 一个固定缓存区的数据容量。
  [[nodiscard]] Shape operand_group_shape(Shape shape) const;  ///< 固定输出子块组形状，边缘仅裁剪。
  [[nodiscard]] std::size_t credit_limit() const;  ///< 自动保留事件反馈余量，或采用显式令牌预算。
  [[nodiscard]] std::size_t local_slots() const;   ///< 每 DP 的有效数据槽数。
  [[nodiscard]] std::size_t engine_count() const;
  [[nodiscard]] std::size_t multiplier_count() const;
  [[nodiscard]] bool reference_architecture() const;  ///< 完整资源与流水参数是否符合命名基线。
  [[nodiscard]] bool reference_memory() const;        ///< 存储是否符合 shared32-v1 资源基线。
  /// 固定 M16N8K16 研究候选。保留通用 profile(16) 的旧含义。
  [[nodiscard]] static MmaPipelineConfig fp16_k16();
  /// 固定 CPA、8×9 根表、C 双写和按子块确认的实验配置。
  [[nodiscard]] static MmaPipelineConfig fp16_root9();
  bool        tcgen05{};
  bool        trace_switches{};      ///< 记录整指令逐拍发射分布，仅用于观测。
  bool        early_schedule{};      ///< 等待列区时可先调度 A/B，DP 发射仍等待真实分配。
  bool        late_handoff{};        ///< 同链交接额外等待前驱全部块派发。
  bool        segment_chain{};       ///< 同链 M128N256 按 32 列交接中间结果。
  bool        pack_m64{};            ///< M64 自动选择分区内的空闲半区。
  bool        prefetch_tail{};       ///< 仅剩两个未完成内部块时才允许预取。
  std::size_t prefetch_ab{};         ///< M128 等列期间预取前 0～3 个行块的首组 A/B。
  std::size_t instruction_slots{7};  ///< 整指令描述符数，contexts 只限制内部块。
  std::size_t tcgen05_lane{};        ///< M64 在每个分区的首 lane，M128 固定为零。
  static constexpr std::size_t tcgen05_smem_max = 256 * 1024;  ///< 研究上限，18 位字节地址。
  [[nodiscard]] static MmaPipelineConfig tcgen05_fp16();
  [[nodiscard]] static MmaPipelineConfig profile(std::size_t width);
};
}
