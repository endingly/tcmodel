#pragma once
#include <memory>
#include <tcmodel/cmodel/banked_memory.hpp>
#include <tcmodel/cmodel/tensor_memory.hpp>

namespace tcmodel {
// 以接收沿为 0。first/last 为该步最早和最晚的分区发射，ack 为四区按序退休。
struct Fp16SmStep {
  std::uint64_t first{no_cycle}, last{}, ack{};
};
struct Fp16SmPart {
  unsigned issued{}, retired{}, ab_wait{}, dependency_wait{}, credit_wait{}, write_wait{};
  unsigned peak_c_credits{}, peak_c_rows{}, peak_d_credits{}, peak_d_rows{};
  unsigned c_words{}, d_words{};
  unsigned booked{}, sent{};
};
struct Fp16SmStats {
  std::uint64_t             cycles{}, accepted{}, retired{}, accept{no_cycle}, retire{no_cycle};
  std::array<Fp16SmPart, 4> parts{};
  std::array<unsigned, 33>  issue_cycles{};
  // max_full_run 只统计 32 路同时发射，M64 满发拍数见 issue_cycles[16]。
  unsigned max_full_run{}, smem_words{}, peak_b_pairs{}, slot_wait{}, response_stalls{};
  std::vector<Fp16SmStep> instructions;  // 仅用于观测
};
// 单个驻留作业，默认 SS，shape.k/16 条同址 K16 指令。独占 SMEM 客户端和每分区端口 0。
// 外部存储与计算共用时钟和复位。使用唯一分配管理器。
class Fp16Sm : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>  clk{"clk"}, reset{"reset"}, in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool> in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<MmaRequest>   input{"input"};
  sc_core::sc_out<MmaResponse> output{"output"};
  // 分区 p 对应 [5p+4:5p]，低三位任一置位停新预约，位 3 停确认，位 4 停 D 发送。
  sc_core::sc_in<unsigned> pause{"pause"};
  Fp16Sm(sc_core::sc_module_name, BankedMemory&, TensorMemory&, unsigned client = 0);
  ~Fp16Sm() override;
  static bool legal(const MmaRequest&);
  [[nodiscard]] Fp16SmStats statistics() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
  void drive();
};
}
