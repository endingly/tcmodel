#pragma once

#include <memory>
#include <tcmodel/cmodel/mma_types.hpp>
#include <tcmodel/cmodel/tensor_core/fp16_timing.hpp>

namespace tcmodel {

// 单流水主线按至多 16×16 分块逐 K16 回写 TMEM，双槽 B 优先，8 个 DP16 共用批次控制。
enum class Fp16Finalization {
  cpa_lza,  ///< S3 后两拍，末级 CSA 与 CPA、前导零预测合拍。
  baseline  ///< S3 后四拍，保留独立 S4、CPA、规格化与舍入。
};

struct Fp16PipelineStats {
  std::uint64_t cycles{}, accepted{}, retired{}, tiles{}, batches{}, results{};
  std::uint64_t ab_wait{}, c_wait{}, output_wait{}, response_stalls{};
  std::uint64_t smem_words{}, tmem_reads{}, tmem_writes{}, a_vectors{}, b_vectors{};
  // 最近一个已接收作业的时间戳。复位解除后第一拍编号为 0。
  std::uint64_t accept_cycle{no_cycle}, first_issue{no_cycle}, last_issue{no_cycle};
  std::uint64_t last_result{no_cycle}, last_commit{no_cycle}, last_ack{no_cycle},
      retire_cycle{no_cycle};
};

// 一个请求提交完整的行主序 A[M,K]、B[K,N] 和可选 C[M,N]，独占至响应握手。
// shape.k 是整个封闭作业的 K，step=0、steps=1。中间 K16 步不对外可见。
class Fp16Pipeline : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>  clk{"clk"}, reset{"reset"}, in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool> in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<MmaRequest>   input{"input"};
  sc_core::sc_out<MmaResponse> output{"output"};

  // 默认与分区采用相同切分，独立入口可显式选择 baseline 或 cpa_lza。
  explicit Fp16Pipeline(sc_core::sc_module_name name);
  Fp16Pipeline(sc_core::sc_module_name name, Fp16Finalization mode);
  ~Fp16Pipeline() override;
  [[nodiscard]] static bool legal(const MmaRequest& request);
  [[nodiscard]] Fp16PipelineStats statistics() const;
  void trace(sc_core::sc_trace_file*) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void drive();
  void tick();
};
}
