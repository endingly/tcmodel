#pragma once
#include <tcmodel/cmodel/tensor_memory.hpp>

namespace tcmodel {
enum class CoopSchedule {
  baseline,
  prefetch,
  segment,
  tags,
  queue,
  prefix,
  paired,
  forward,
  resident
};
enum class APlacement { panel, worker, partition };
enum class SupplyPhase { dynamic, global, partition, columns, masked };
enum class BReturn { payload, direct, gated, parallel, serial };
enum class BDelivery { separate, multicast, replay };
enum class LocalAMap { off, ideal, row4, row8, skew8, slot4, slot8 };
enum class BlockArbitration { rotate, oldest, multicast, bank_tree };
struct LocalAConfig {
  LocalAMap   map{LocalAMap::off};
  bool        shared_port{};  // One read OR write per bank.
  std::size_t read_ports{1};
  bool        registers{};
  bool enabled() const { return map != LocalAMap::off; }
};
struct LocalAStats {
  std::uint64_t reads{}, writes{}, broadcasts{}, read_wait{}, write_wait{}, rw_wait{},
      same_row_writes{}, first_alias{no_cycle}, peak_reads{}, peak_writes{}, peak_slots{},
      peak_bank_reads{}, peak_bank_writes{};
};
struct FabricCostStats {
  std::uint64_t reg_reads{}, reg_writes{}, bit_flips{}, bank_choices{}, age_clipped{},
      age_updates{}, comparisons{}, response_rows{}, delayed_rows{}, peak_delayed{},
      peak_reserved_lines{}, peak_request_lines{}, slot_bindings{};
};
// Full stripe is 8 consecutive K16 rows. Early admission never grants a read.
enum class BlockFeed { whole, pair_ready, first_ready, announce, b_first, direct_a, direct_cast };
struct OperandStudyConfig {
  static OperandStudyConfig mainline();
  bool             profile{}, merged{}, shared_port{}, slow{};
  std::size_t      responses{128}, banks{}, read_ports{1}, a_slots{3};
  APlacement       a{APlacement::panel};
  BDelivery        b{BDelivery::separate};
  LocalAConfig     local{};
  BlockArbitration arbitration{BlockArbitration::rotate};
  // Bank tree selects one source per bank, then collects all matching B sinks.
  bool        grant_register{};
  unsigned    age_bits{};  // zero keeps exact ages as a reference
  std::size_t request_lines{16};
  // Packed K16 studies. Zero inherits the common response depth (32-bit words).
  std::size_t b_responses{}, b_panels{3};
  bool        trace_capacity{};
  BReturn     b_return{BReturn::payload};
  // Explicit parallel-return study. Zero keeps the original panel storage.
  unsigned    b_bank_rows{};
  bool        b_dynamic{};
  SupplyPhase phase{SupplyPhase::dynamic};
  BlockFeed   feed{BlockFeed::whole};
  bool        trace_stripes{};
  bool group_b() const { return feed == BlockFeed::direct_cast; }
  bool bypass_a() const { return feed == BlockFeed::direct_a || group_b(); }
  bool b_first() const { return feed == BlockFeed::b_first || bypass_a(); }
  bool b_registered() const { return b_return == BReturn::parallel || b_return == BReturn::serial; }
  std::size_t b_depth() const { return b_responses ? b_responses : responses; }
};
struct AbDemand {
  std::uint64_t                  words{}, unique_words{}, lines{}, peak_words{}, peak_lines{};
  std::array<std::uint64_t, 9>   fanout{};
  std::array<std::uint64_t, 256> masks{};
};
// Integrated over the full run. "full" counts resource-cycles, not lost cycles.
struct CapacityUsage {
  std::uint64_t occupied{}, full{}, peak{};
  void sample(std::size_t used, std::size_t capacity) {
    occupied += used;
    full += used == capacity;
    peak = std::max<std::uint64_t>(peak, used);
  }
};
struct OperandCapacityStats {
  CapacityUsage                blocks, a_slots, b_panels;
  std::array<CapacityUsage, 2> requests{}, responses{};
  std::array<std::uint64_t, 2> credit_peak{}, request_credit_peak{}, sink_wait{};
  std::uint64_t                a_ready{}, b_ready{}, b_spent{}, b_inlet{}, b_overlap{}, b_reused{};
};
struct BRowStats {
  std::uint64_t occupied{}, full{}, peak{}, credit{}, blocked{}, live{}, reserved{}, first{},
      released{}, panel_peak{}, request_peak{};
};
struct BDirectStats {
  std::array<BRowStats, 16> rows{};
  std::uint64_t captured{}, register_cycles{}, overlap_writes{}, write_publish{}, peak_registers{},
      register_live{};
  std::uint64_t writes{}, published{}, paused_writes{}, gated_wait{}, dual_publish{},
      same_bank_publish{}, read_write{}, read_pairs{}, tag_cycles{}, peak_tags{};
};
struct SupplyPhaseStats {
  std::uint64_t expected{}, steps{}, wait{}, held{}, conflict{}, partial{}, recoveries{}, longest{};
};
struct StripeStats {
  std::uint64_t blocks{}, lease{}, minimum{no_cycle}, maximum{}, over32{}, dispatch{},
      first_ready{}, loaded{}, grant{}, early_dispatch{}, early_grant{}, source_wait{},
      direct_rows{}, reserve_wait{}, cast_held{}, allocation_peak{};
};
struct OperandStudyStats {
  StripeStats          stripes;
  SupplyPhaseStats     phase;
  BDirectStats         direct;
  OperandCapacityStats capacity;
  FabricCostStats      cost;
  LocalAStats          local;
  // Demand and delivery include logical copies. Reads count physical 32 B lines.
  std::array<AbDemand, 2>      arrivals{}, served{};
  std::array<std::uint64_t, 2> reads{}, peak_reads{};
  std::uint64_t fill{}, fill_lines{}, bank_wait{}, fill_wait{}, sink_wait{}, a_wait{},
      replay_hits{}, replay_writes{}, rereads{}, max_wait{}, wait_sum{}, grants{}, releases{},
      peak_copy_lines{}, peak_source{}, peak_fill{}, slow_wait{}, a_root_lines{}, a_root_unique{},
      a_peak_per_partition{};
  std::array<std::uint64_t, 8> wait_hist{};
  std::size_t peak_response{}, peak_channel{}, peak_reserved{}, peak_request{}, peak_panel_bytes{},
      peak_valid_bytes{}, peak_stage_bytes{}, peak_a_bytes{}, peak_replay_bytes{}, peak_total{},
      peak_payload{};
  std::size_t live_copies{}, live_stages{}, live_bindings{}, pending{};
};
enum class FanoutMode { elastic, fixed, short_credit };
enum class IssueGroup { independent, pipeline, partition };
/// One SM. Both arrangements use eight 4x2 DP16 arrays and a single TMEM.
enum class TransportMode { resident, operands, full };
struct TransportConfig {
  TransportMode mode{TransportMode::resident};
  std::size_t   bytes{64}, latency{64}, outstanding{32};
};
struct TransportStats {
  std::uint64_t ab{}, ab_ack{}, c{}, c_ack{}, d{}, d_ack{}, busy{}, peak{}, peak_gather{}, full{},
      blocked{}, export_wait{}, issue_wait{}, input_wait{}, smem_writes{}, dma_reads{},
      dma_writes{}, dma_lost{}, dma_wait{}, dma_gap{};
};
struct CooperativeConfig {
  /// Original scheme B for historical sweeps, split and non-segment schedulers.
  static CooperativeConfig legacy_b();
  /// Compatibility spelling for the audited FP16 default.
  static CooperativeConfig ab_candidate();
  bool         split{};      ///< Two groups of four, one worker per partition per group.
  bool         reuse{true};  ///< Share each 8x16 input stripe within one 32x32 output tile.
  bool         peer{};       ///< Enable a separate TMEM transfer client at port 2.
  BankPortMode ports{BankPortMode::separate};
  std::size_t  smem_bytes{256 * 1024}, contexts{9}, stages{3};
  CoopSchedule schedule{CoopSchedule::segment};
  std::size_t  private_kib{};
  bool         single{}, ideal{};
  std::function<void(const MemoryRequest&)> observe_write{};
  // Optional experiment only. Reserve existing SMEM stages for a stable,
  // stalled chain head, without allocating TMEM or issuing its panels.
  std::size_t        head_tiles{};
  bool               trace_issue{};
  OperandStudyConfig ab{OperandStudyConfig::mainline()};
  BroadcastMode      broadcast{BroadcastMode::direct_leaf};
  bool               trace_broadcast{};
  FanoutMode         fanout{FanoutMode::elastic};
  IssueGroup         issue_group{IssueGroup::independent};
  // Test only. Pause one B input of DP0 in worker 0 for 11 cycles in 53.
  bool                   pause_leaf{};
  std::vector<LeafPause> leaf_pauses{};  ///< Disjoint input masks, repeated from reset.
  bool                   tmem_a{};       ///< 启用第四个 TMEM 客户端，混合链在链头一并保留 A 列区。
  bool                   hold_a{};       ///< 纯 SS 单步也保留 A，隔离列区损失。
  TransportConfig        transport{};
};
struct CooperativePhases {
  std::uint64_t first_fetch{no_cycle}, first_loaded{no_cycle}, last_dispatch{no_cycle};
  // No dispatch or final acknowledgement is possible on cycle zero.
  std::array<std::uint64_t, 32> tile_dispatch{}, tile_acks{};
  std::array<std::uint64_t, 8>  panels{};
};
struct OperandTreeStats {
  SharedLeafStats shared, branches;
  // Fixed-latency fanout. Per-root cycles with 1..4 distinct landing reads.
  std::array<std::uint64_t, 4> land_reads{};
  std::uint64_t                land_releases{}, land_rw{}, land_credit{};
  std::uint64_t                physical_branch_cycles{}, physical_branch_peak{};
  std::uint64_t                physical_leaf_cycles{}, physical_leaf_peak{};
  std::uint64_t                paused{}, paused_valid{}, pair_wait{}, pair_split{};
  // Input FIFO, root, intermediate branches, leaves, DP input FIFO.
  std::array<std::uint64_t, 5> slot_cycles{}, peak{};
  std::array<std::uint64_t, 3> enqueued{}, retired{}, blocked{};
  std::uint64_t injected{}, delivered{}, targets{}, input_wait{}, freezes{}, pending{},
      peak_total{};
};
struct TmemAStats {
  std::uint64_t resident{}, copied{}, reservations{}, reads{}, writes{}, returns{}, acks{}, lost{},
      wait{}, max_gap{}, response_wait{}, producer_wait{}, reserve_wait{}, window_wait{},
      request_wait{}, shared_wait{}, local_wait{}, ready_wait{}, copy_wait{}, a_before_b{},
      b_before_a{}, simultaneous{}, arrival_skew{}, maximum_skew{}, max_latency{}, reordered{},
      peak_rows{}, peak_delivered{}, peak_copy_reserved{};
};
struct CooperativeStatistics {
  std::array<OperandTreeStats, 2> trees{};
  std::uint64_t                   peak_broadcast{}, peak_physical_broadcast{};
  OperandStudyStats               ab;
  std::uint64_t                   held_local{}, held_peer{}, paired_issues{}, solo_issues{};
  std::vector<CooperativePhases>  phases;  ///< Same retirement order as timings.
  std::vector<unsigned> issue_width;       ///< Per-cycle DP16 issues if trace_issue is enabled.

  std::uint64_t cycles{}, accepted{}, retired{}, capacity_wait{}, chain_wait{}, output_wait{};
  std::uint64_t tiles{}, panels{}, products{}, smem_reads{}, delivered_words{};
  std::uint64_t initialized{}, exported{}, reads{}, writes{}, confirmed{}, root_full{};
  std::size_t   peak_ab{}, peak_tmem{}, peak_stages{}, peak_slots{};
  std::array<std::uint64_t, 8> worker_products{};
  std::array<std::uint64_t, 4> partition_reads{}, partition_writes{}, partition_wait{};
  std::vector<MmaTiming>       timings;
  std::uint64_t  local_reads{}, local_writes{}, local_conflicts{}, dependency_wait{}, ring_wait{};
  std::size_t    peak_tags{}, local_live{}, local_peak{}, pending_writes{}, peak_pending_writes{};
  TmemAStats     tmem_a;
  TransportStats transport;
};
/// Main eight-pipeline single-CTA FP16 K16 front end. In-order retirement, one C/D
/// lease per chain, and one physical SMEM shared by all operand collectors.
class CooperativeMma : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>  clk{"clk"}, reset{"reset"}, in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool> in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<MmaRequest>   input{"input"};
  sc_core::sc_out<MmaResponse> output{"output"};
  explicit CooperativeMma(sc_core::sc_module_name, CooperativeConfig = {});
  ~CooperativeMma() override;
  [[nodiscard]] CooperativeStatistics statistics() const;
  [[nodiscard]] const TensorMemory& tensor_memory() const;
  TensorMemory& peer_memory();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void drive();
  void tick();
};
}
