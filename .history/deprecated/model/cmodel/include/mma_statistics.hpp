#pragma once
#include <map>
#include <tcmodel/cmodel/mma_types.hpp>
/** @file mma_statistics.hpp @brief 周期模型统计与逐请求观测。 */
namespace tcmodel {
/** @brief 局部数据槽、帧与实际授权观测；数据和元数据分别计量。 */
struct LocalReductionStatistics {
  std::uint64_t reads{}, writes{}, reservation_stalls{}, read_stalls{}, write_stalls{};
  std::size_t   occupied{}, reserved{}, frames{}, peak_occupied{}, peak_reserved{}, peak_frames{};
  std::uint64_t feedback_samples{}, feedback_total{}, feedback_min{no_cycle}, feedback_max{};
  std::size_t   free_slots{}, peak_over_minimum{};  ///< 实际空闲槽及超出逐帧最低预算的峰值。
};
/** @brief 局部固定表控制资源及有界读取关联。 */
struct LocalControlStatistics {
  std::uint64_t events{}, credit_stalls{}, selection_stalls{}, dependency_stalls{};
  std::size_t   ready{}, pending{}, peak_ready{}, peak_pending{};
};
/** @brief 一条已返回请求的周期记录，拍号在复位后从零开始。 */
struct MmaTiming {
  std::uint64_t tag{};           ///< 用户标记。
  Shape         shape{};         ///< 原始尺寸。
  std::uint64_t accepted{};      ///< 命令握手拍号。
  std::uint64_t first_issue{};   ///< 首批 DP 任务握手拍号。
  std::uint64_t compute_done{};  ///< 最后一个 D 元素写入可见拍号。
  std::uint64_t retired{};       ///< 响应握手拍号。
  std::uint64_t sequence{};      ///< 请求内部序号，外部标记可重复。
  std::uint64_t last_issue{}, last_write{}, backend_ack{}, all_acks{};
  std::uint64_t full_run{no_cycle};  ///< 首个连续 16 拍整阵列满发区间的起拍。
  std::uint64_t dp_count{}, staged_at{no_cycle}, staged_blocks{}, first_segment{no_cycle};
  std::uint64_t first_dispatch{no_cycle}, first_hole{no_cycle}, last_hole{no_cycle};
  std::uint64_t empty_beats{}, partial_beats{};
  std::uint64_t prefix_missing{};  ///< 首个满发区间前的空 DP 槽。
  OutputTrace   last_output{};     ///< 末拍写请求之一，若同拍有多个则取最后收到确认的。
  bool          handoff{};         ///< 接收时前驱尚未退休，按段检查依赖。
};
/// 首个子块组的准入和派发等待。短 K 直达的 budget 和 admitted 均为 no_cycle。
struct FrontTiming {
  std::uint64_t seen{no_cycle}, budget{no_cycle}, admitted{no_cycle}, dispatch{no_cycle},
      collected{no_cycle}, roots{no_cycle}, last_dispatch{no_cycle};
  std::uint64_t pending_wait{}, credit_wait{}, lock_wait{}, panel_wait{}, channel_wait{};
};

/** @brief 占用为同拍全阵列总数，等待按被阻塞的端口或来源累计。 */
struct ReductionLevelStatistics {
  std::uint64_t issued{}, bypasses{}, reads{}, writes{}, pair_wait{}, arbitration_wait{},
      fifo_full{}, backpressure{};
  std::size_t queued{}, peak_queued{}, paired{}, peak_paired{};
};
/** @brief 各 DP 自复位后的发射数、相邻间隔总拍数及连续发射次数。 */
struct DpIssueStatistics {
  std::uint64_t issued{}, interval_total{}, consecutive{};
};
/** @brief 复位后累计观测。帧停顿原因互斥，后端反压按来源计数，timings 仅供观测。 */
struct BoundedStatistics {
  // 各级拍末有效槽位之和，包括因反压而保持的项。
  std::uint64_t d_forward_hits{}, d_forward_port_wait{}, d_forward_fallback{};
  std::uint64_t low_cycles{}, sum_cycles{}, norm_cycles{}, pack_cycles{};
  std::size_t   peak_finalizer{};
  std::uint64_t csa_updates{}, csa_merges{}, csa_forwarded{}, state_stalls{}, feedback_stalls{},
      cpa_stalls{}, cpa_issued{};
  std::uint64_t c_return_buffered{}, c_return_commits{}, c_return_input_stalls{},
      c_return_bypasses{};
  std::uint64_t root_write_conflicts{}, root_c_second_writes{};
  std::uint64_t root_bank_full{}, root_read_conflicts{}, root_response_conflicts{},
      root_select_conflicts{}, ack_conflicts{}, tag_wait{}, tag_grants{}, tag_acks{},
      write_fifo_full{}, g3_borrowed{}, pair_wait_cycles{};
  std::uint64_t l0_tail_enqueued{}, l0_tail_sent{}, l0_tail_full{}, l0_order_wait{},
      l0_contention{};
  std::uint64_t l0_cross_k{}, l0_partial_contests{}, l0_priority_changes{}, l0_port_wait{},
      l0_no_cell{}, l0_reuse_reads{}, l0_reuse_writes{}, l0_dual_access{};
  std::uint64_t l0_input_blocked{}, l0_output_blocked{}, l0_l1_full{};
  std::size_t   peak_l0_output{}, peak_l0_physical{};
  std::size_t   peak_l0_tail{}, peak_l0_order{};
  std::size_t   live_tags{}, peak_tags{}, peak_root_bank{}, peak_write_fifo{}, peak_local_words{};
  std::array<std::size_t, 3>   peak_cells{};
  std::array<std::uint64_t, 8> group_final{}, group_borrowed{};
};
struct MmaStatistics {
  std::uint64_t prefetch_started{}, prefetch_hits{}, prefetch_wait{}, prefetch_words{},
      prefetch_lead{};
  std::uint64_t low_allocations{}, high_allocations{};
  /// 整指令模式下分别为内部块派发数、因没有可用列而等待的输入拍数。
  std::uint64_t                                       instruction_tiles{}, instruction_tmem_wait{};
  std::size_t                                         peak_instructions{};
  std::array<std::uint64_t, TmemGeometry::partitions> partition_reads{}, partition_writes{};
  /// front 按内部块序号索引，timings 按外部请求记录。
  std::map<std::uint64_t, FrontTiming> front;
  BoundedStatistics                    bounded;
  std::vector<DpIssueStatistics>       dp_issue;
  std::uint64_t k16_group_starts{}, k16_gap_eight{};  ///< 相邻组首发恰好间隔八拍的次数。
  std::uint64_t frame_requests{}, frame_acks{}, frame_releases{}, frame_credit_wait{},
      frame_port_wait{}, frame_ack_wait{}, frame_group_wait{};
  std::uint64_t short_requests{}, short_grants{}, short_releases{}, short_full{}, root_table_full{},
      root_credit_blocked{};
  std::size_t   short_live{}, peak_short_per_dp{};
  std::uint64_t tmem_mma_lost{}, tmem_peer_lost{}, tile_budget_wait{};
  std::uint64_t tmem_mma_wait{}, tmem_peer_wait{};
  std::uint64_t tmem_max_gap{}, column_arb_wait{}, column_capacity_wait{};
  std::uint64_t tile_wait{}, chain_overlap{}, tile_releases{};
  std::uint64_t tmem_reads{}, tmem_writes{}, tmem_conflicts{}, tmem_response_stalls{},
      tmem_initialized_words{}, tmem_exported_words{}, tmem_chain_wait{};
  std::size_t tmem_allocated_bytes{}, peak_tmem_bytes{}, peak_tmem_payload{}, peak_tmem_pending{};
  std::array<ReductionLevelStatistics, 4> levels{};
  std::uint64_t borrowed_l1{}, borrowed_l2{}, roots_accepted{}, final_issues{}, d_selected{};
  std::uint64_t root_wait_c{}, root_stalls{}, hierarchy_pending{};

  std::uint64_t scheduler_idle{}, scheduler_frame_wait{}, scheduler_panel_wait{},
      scheduler_channel_wait{};  ///< 活动调度拍按无发射原因互斥分类；空闲无命令拍不计。
  std::uint64_t operand_root_missing{},
      operand_root_blocked{};  ///< 按广播根计缺数与出口反压，二者互斥。
  std::uint64_t cycles{};      ///< 仿真时钟拍数，包含空闲周期。
  std::uint64_t accepted{};    ///< 接收的命令数。
  std::uint64_t retired{};     ///< 已返回的命令数。
  // Ready DP opportunities suppressed by the local or partner issue gate.
  std::uint64_t held_local{}, held_peer{}, paired_issues{}, solo_issues{};
  std::uint64_t dp_tasks{};         ///< 已发射的有效 DP 任务数。
  std::uint64_t useful_products{};  ///< 有效乘积数量，不包含未启用单元或尾部。
  std::uint64_t operand_uses{};     ///< 广播送到 DP 的 A/B 操作数总使用次数。
  std::uint64_t a_reads{};          ///< A 逻辑 FP16 元素数，含跨批次重读。
  std::uint64_t b_reads{};          ///< B 逻辑 FP16 元素数，含跨批次重读。
  std::uint64_t partial_reads{};    ///< 部分和实际读取数。
  std::uint64_t partial_writes{};   ///< 部分和实际写入数。
  std::uint64_t c_reads{};          ///< C 实际读取数。
  std::uint64_t d_writes{};         ///< D 实际写入数。
  std::uint64_t a_requested_words{}, b_requested_words{}, a_requested_elements{},
      b_requested_elements{}, operand_panels{};                  ///< 复用前请求量与实际操作数组数。
  std::size_t operand_active_bytes{}, operand_active_panels{};   ///< 当前缓存占用，排空后为零。
  std::size_t peak_operand_data_bytes{}, peak_operand_panels{};  ///< 缓存实际数据占用与缓存区峰值。
  std::uint64_t a_read_words{}, b_read_words{};                  ///< A/B 物理 32 bit 读取次数。
  std::uint64_t shared_read_words{}, shared_write_words{};  ///< 局部物理字流量，字节数为次数乘四。
  std::uint64_t add_tasks{};                                ///< 共享加法通路发射次数，包含旁路。
  std::uint64_t binary_adds{};                              ///< 真正执行两个有效操作数加法的次数。
  std::uint64_t admission_stalls{};                         ///< 命令因资源或队列不足等待的拍数。
  std::uint64_t operand_buffer_stalls{};                    ///< 批次缓冲已满的拍数。
  std::uint64_t operand_wait_stalls{};  ///< 操作数读取请求因入口通道不足而等待的次数。
  /// 发射沿的互斥空槽原因。无有效输入时按空队、缺操作数、等授权、事件端顺序归类。
  std::uint64_t dp_no_join{}, dp_incomplete{}, dp_no_grant{}, dp_event_blocked{};
  std::uint64_t dp_stalls{};          ///< 就绪批次等待 DP 接收的次数，按单元累计。
  std::uint64_t reduction_stalls{};   ///< 就绪归约等待读配额或队列空间的拍数。
  std::uint64_t dependency_stalls{};  ///< 已有依赖表、仍待提交节点且没有在处理事件或读任务的拍数。
  std::uint64_t partial_write_stalls{};  ///< 部分和写回因配额、队列或请求端口等待的次数。
  std::uint64_t d_write_stalls{};        ///< D 写回因配额、队列或请求端口等待的次数。
  std::uint64_t response_stalls{};       ///< 有效响应被下游阻塞的拍数。
  std::size_t   peak_contexts{};         ///< 上下文峰值占用。
  std::size_t   peak_commands{};         ///< 命令队列峰值。
  std::size_t   peak_operands{};         ///< 批次缓冲峰值。
  std::size_t   peak_reductions{};       ///< 读取中及待发归约任务峰值。
  std::size_t   peak_completions{};      ///< 完成描述符峰值。
  MmaStorageUsage peak_storage{};        ///< 各存储峰值预留量。
  std::uint64_t   bank_conflicts{},
      memory_response_stalls{};  ///< 所有存储候选事务因 bank 端口等待及响应阻塞的次数。
  std::uint64_t broadcast_flits{}, broadcast_deliveries{},
      broadcast_stalls{};                                              ///< 网络流量与阻塞。
  std::uint64_t wakeup_events{}, wakeup_stalls{}, selection_stalls{};  ///< 归约控制资源观测。
  std::size_t   peak_wakeups{}, peak_writebacks{};                     ///< 唤醒与写回缓冲峰值。
  std::size_t   peak_broadcast{};          ///< 各广播树独立占用峰值之和，不代表同拍总占用峰值。
  std::uint64_t credit_stalls{};           ///< 新任务因回环容量不足而等待的次数。
  std::size_t   credits_in_use{};          ///< 当前未归还的回环令牌，排空后必须为零。
  std::size_t   peak_reduction_credits{};  ///< 已分配回环令牌的峰值。
  std::vector<MmaTiming>                timings;   ///< 已返回请求的观测记录，不计入硬件存储容量。
  std::vector<LocalControlStatistics>   controls;  ///< 各 DP 的局部归约控制观测。
  std::vector<LocalReductionStatistics> local;     ///< 各 DP 独立的局部存储观测。
  std::array<std::uint64_t, 5>
                dp_issue_intervals{};  ///< 各 DP 相邻发射间隔为 1/2/3/4/至少5拍的次数。
  std::uint64_t dp_issue_interval_total{}, dp_issue_interval_samples{};
  std::uint64_t input_starvation{}, output_stalls{};           ///< 按 DP 计输入不足与结果反压。
  std::uint64_t reservation_requests{}, reservation_grants{};  ///< 预留通道实际请求及授权数。
  std::array<std::uint64_t, 2> paused_inputs{}, paused_valid{};
  std::uint64_t                broadcast_order_wait{};  ///< 片段到达但对应预告尚未入窗的端口拍数。
  std::uint64_t                reservation_wait_stalls{},
      reservation_window_stalls{};        ///< 按 DP 计授权等待与窗口已满。
  std::size_t peak_reservation_window{};  ///< 所有 DP 中单个窗口的最大占用。
  std::size_t operand_data_bytes{};       ///< 收集器全部批次槽的数据容量，不含标签。
};

/** @brief bank 存储的累计观测；读写次数只统计实际获得端口的事务。 */
struct MemoryStatistics {
  std::uint64_t local_reads{}, local_writes{}, local_conflicts{};
  std::size_t   local_live{}, local_peak{}, pending_writes{}, peak_pending_writes{};
  std::uint64_t mma_lost{}, peer_lost{};  ///< 同一可用 bank 端口有双方候选时的仲裁负场数。
  std::uint64_t reads{}, writes{}, bank_conflicts{}, response_stalls{};
  std::uint64_t read_bandwidth_stalls{}, write_bandwidth_stalls{};
  std::size_t   peak_pending{};
  std::size_t   allocated_bytes{}, peak_allocated_bytes{};  ///< 包括等待延迟释放的物理预留。
  std::vector<std::uint64_t> client_max_gap,
      client_response_stalls;              ///< 各客户端有候选但无授权的最长连续拍数、响应阻塞次数。
  std::vector<std::uint64_t> client_lost;  ///< 与其他客户端竞争同一授权失败的 bank 端口次数。
  std::vector<std::uint64_t> client_wait;  ///< 分区仲裁后仍等待授权的字拍，含接入宽度限制。
  std::vector<std::uint64_t> client_reads, client_writes;  ///< 按客户端统计授权的物理字数。
};
/// Physical events per sibling pair. Same/different refer to two simultaneous readers.
struct SharedLeafStats {
  std::uint64_t writes{}, releases{}, single{}, same{}, different{}, read_write{};
  // Compare equivalent five-bit encodings on the same accepted operations.
  std::uint64_t full_flips{}, parity_flips{}, head_flips{};
  void add(const SharedLeafStats& s) {
    full_flips += s.full_flips;
    parity_flips += s.parity_flips;
    head_flips += s.head_flips;
    writes += s.writes;
    releases += s.releases;
    single += s.single;
    same += s.same;
    different += s.different;
    read_write += s.read_write;
  }
};
/** @brief 广播片段发送数包含分支复制；停顿次数按节点计数。 */
struct BroadcastStatistics {
  SharedLeafStats shared, branches;
  std::uint64_t   injected{}, forwarded{}, delivered{}, stalls{};
  std::uint64_t   targets{}, input_wait{}, freezes{};
  // Last two-way fork with both destinations targeted. Split = only one has credit.
  std::uint64_t pair_wait{}, pair_split{};
  // Node copies, grouped by root, intermediate branches and leaves.
  std::array<std::uint64_t, 3> enqueued{}, retired{}, blocked{};
  std::size_t                  peak_occupancy{};
};
}
