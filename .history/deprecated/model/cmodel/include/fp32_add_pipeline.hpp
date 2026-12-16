#pragma once
#include <tcmodel/cmodel/mma_types.hpp>
/** @file fp32_add_pipeline.hpp @brief 可独立实例化、支持启动间隔的 FP32 弹性加法流水线。 */
namespace tcmodel {
/** @brief 加法及旁路的端口和寄存器数据。 */
struct AddToken {
  bool                   valid{};
  MmaArithmetic::Partial a{}, b{}, result{};
  unsigned               mask{3};
  std::uint64_t          tag{};
  bool                   final{};  ///< 与 FP32 C 相加或覆盖并舍入至 FP32。
  bool operator==(const AddToken&) const = default;
};
std::ostream& operator<<(std::ostream& out, const AddToken& value);  ///< SystemC 诊断摘要。
void sc_trace(sc_core::sc_trace_file* file, const AddToken& value, const std::string& name);
/** @brief 数值在运算入口由 fmodel 计算，寄存级、启动间隔与反压决定实际传输时序。 */
class Fp32AddPipeline : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>     clk{"clk"}, reset{"reset"}, in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool>    in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<AddToken> input{"input"};
  sc_core::sc_out<AddToken> output{"output"};
  explicit Fp32AddPipeline(sc_core::sc_module_name name, std::size_t latency = 1,
                           std::size_t ii = 1, unsigned guard_bits = 0);
  ~Fp32AddPipeline() override;
  void trace(sc_core::sc_trace_file* file) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
  void drive();
};
}
