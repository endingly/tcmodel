#pragma once
#include <array>
#include <memory>
#include <tcmodel/cmodel/banked_memory.hpp>
#include <tcmodel/cmodel/tensor_memory.hpp>

namespace tcmodel {
enum class PairOrder { natural, swap, row_xor };
enum class PartitionOverlap { drain, ab, ab_c };

struct PartitionConfig {
  PairOrder        order{PairOrder::row_xor};
  PartitionOverlap overlap{PartitionOverlap::ab};
  unsigned         c_depth{8};
  bool             copy_a{}, lockstep{};
  bool             resident_control{};      // 仅复现原封闭作业，使用本地累加器。
  unsigned         c_rows{3}, d_depth{16};  // c_depth 是请求信用，c_rows 是实际数据行数。
};

// 除 cycles、accepted、retired 外均统计最近一份作业，时间戳使用复位后的全局拍号。
struct PartitionStats {
  std::uint64_t cycles{}, accepted{}, retired{}, accept{no_cycle}, first{no_cycle},
      last_issue{no_cycle}, last_result{no_cycle}, commit{no_cycle}, ack{no_cycle},
      retire{no_cycle};
  std::array<unsigned, 2> issued{}, results{}, ab_wait{}, c_wait{}, output_wait{}, sync_wait{};
  unsigned k16_steps{}, early_c{}, peak_c_credits{}, peak_c_rows{}, peak_d_credits{}, peak_d_rows{},
      a_vectors{}, b_vectors{}, cooldown{}, min_slack{UINT32_MAX};
  bool     fixed_reads{};
  unsigned dual{}, a_conflicts{}, broadcasts{}, read_conflicts{}, write_conflicts{},
      return_stalls{}, ab_words{}, c_words{}, d_words{}, prefetch_ab_words{}, preloaded_c{},
      response_stalls{}, blocks{}, gap{}, dual_run{}, max_dual_run{};
};

// 逐 K16 写回主线。借用 SM 的存储，独占指定 SMEM 客户端和 TMEM 分区的 MMA 端口 0。
// 唯一作业管理器在接收沿分配整份作业。第三方从独立分配和端口注入。
class Fp16Partition : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>  clk{"clk"}, reset{"reset"}, in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool> in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<MmaRequest>   input{"input"};
  sc_core::sc_out<MmaResponse> output{"output"};
  // 压力输入位 0/1 暂停 P0/P1 发射，2 停新 C 预约（驻留对照停返回），3 停 D 确认，4 停 D 送出。
  sc_core::sc_in<unsigned> pause{"pause"};
  Fp16Partition(sc_core::sc_module_name, BankedMemory&, TensorMemory&, unsigned partition = 0,
                unsigned smem_client = 0);
  ~Fp16Partition() override;
  void configure(PartitionConfig);  // 仅空闲时切换实验配置。
  static bool legal(const MmaRequest&);
  PartitionStats statistics() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void drive();
  void tick();
};
}
