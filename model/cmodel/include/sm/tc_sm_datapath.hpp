#pragma once
#include <tcmodel/cmodel/fp16_sm.hpp>
#include <tcmodel/cmodel/tc_frontend/tc_frontend.hpp>

namespace tcmodel {
// 真实执行端。原始描述符使用调用方预置的 SMEM 与 TMEM，直到响应握手保持分配。
// 配套的 Fp16Sm 另提供自动分配、线性导入及响应快照。
class TcSmDatapath : public sc_core::sc_module, public TcExecutionIf {
 public:
  TcSmDatapath(sc_core::sc_module_name, BankedMemory&, TensorMemory&, unsigned client = 0);
  ~TcSmDatapath() override;
  void set_allocation(TmemAllocation);
#ifdef TCMODEL_TC_MX32
  // 提交前设置已初始化的只读整列句柄，保持到所有引用它们的应答握手。
  void set_scale_allocations(TmemAllocation a, TmemAllocation b);
  void bind_scale(const TcInstruction&, unsigned) override;
  void release_scale() override;
#endif
  void cancel() override;
  void begin(const TcWork&) override;
  void extend(const TcWork&) override;
  TcSmemCredit credit() const override;
  TcIssueFeedback sample(unsigned, TcProgress, unsigned, unsigned) const override;
  void apply(const TcCycle&) override;
  void retire() override;
  const Fp16SmStats& counters() const;

 protected:
  void start(const TcWork&, TmemAllocation, std::size_t linear_base);

 private:
  struct Impl;
  std::unique_ptr<Impl> data_;
};
}
