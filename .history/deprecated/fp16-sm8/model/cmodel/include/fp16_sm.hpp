#pragma once
#include <tcmodel/cmodel/fp16_partition.hpp>

namespace tcmodel {
// 研究配置。默认连续发射到整条 K16 结束，B 广播到四个分区。
enum class SmTail { fixed, columns, rows };  // 仅实验，非 PTX 字段
// 供数候选仅适用于均分列、四分区 B 广播。
enum class SmFeed { serial, paired, striped, packed, packed_tail, paired_rows, buffered };
// D 写按原四组、列对映射八组或由 TMEM 的有限队列仲裁。
enum class SmWrite { coarse, exact, queued };
// 指令内 A 驻留、A/B 双驻留、共享 A 的独立指令组、TMEM 预驻留 A。
enum class SmReuse { none, a, ab, collector, ts };
struct Fp16SmConfig {
  bool     drain_panels{}, unicast_b{};
  SmTail   tail{SmTail::columns};
  SmFeed   feed{SmFeed::serial};
  SmReuse  reuse{SmReuse::none};
  unsigned command_n{};  // 非零时按列拆分同一 K16 作业，A 不变，各指令有独立 B/C/D。
  SmWrite  write{SmWrite::coarse};
  unsigned start_b{};  // 首个完整面板每路要求先到齐的 B 向量数。
};
struct Fp16SmStep {
  std::uint64_t first{no_cycle}, last{no_cycle}, ack{no_cycle};
};
struct Fp16SmStats {
  std::uint64_t                 cycles{}, accepted{}, retired{}, accept{no_cycle}, retire{no_cycle};
  std::array<PartitionStats, 4> parts{};
  std::array<unsigned, 9>       issue_cycles{};  // 0～8 路同时发射，从接收后第一拍至末次确认
  unsigned max_full_run{}, a_words{}, b_words{}, slot_wait{}, barriers{}, response_stalls{};
  unsigned local_b_words{}, max_lane_skew{}, max_issue_skew{}, max_ack_skew{};
  unsigned fetch_beats{}, fetch_credit_wait{}, return_port_wait{}, peak_b_stage_words{};
  unsigned tmem_a_words{}, tmem_a_cycles{}, tmem_a_credit_wait{};
  unsigned buffer_wait{}, buffer_words{}, first_step_span{}, first_step_last_b{};
  unsigned slot_a{}, slot_b{}, slot_single{}, fetch_span{}, last_b{}, first_fetch{};
  std::array<unsigned, 4> last_blocker{};
  std::vector<Fp16SmStep> instructions;  // 仅用于观测
};
// 单个驻留作业，默认 SS，shape.k/16 条同址 K16 指令。独占 SMEM 客户端和每分区端口 0。
// 与 Fp16Partition 相同，外部存储与计算共用时钟和复位。使用唯一分配管理器。
class Fp16Sm : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>  clk{"clk"}, reset{"reset"}, in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool> in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<MmaRequest>   input{"input"};
  sc_core::sc_out<MmaResponse> output{"output"};
  // 分区 p 对应 [5p+4:5p]，各位与流式 Fp16Partition.pause 相同。
  sc_core::sc_in<unsigned> pause{"pause"};
  Fp16Sm(sc_core::sc_module_name, BankedMemory&, TensorMemory&, unsigned client = 0);
  ~Fp16Sm() override;
  static bool legal(const MmaRequest&);
  static bool legal(const MmaRequest&, Fp16SmConfig);
  void configure(Fp16SmConfig);
  [[nodiscard]] Fp16SmStats statistics() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
  void drive();
};
}
