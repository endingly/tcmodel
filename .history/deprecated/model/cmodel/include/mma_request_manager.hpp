#pragma once
#include <tcmodel/cmodel/banked_memory.hpp>
#include <tcmodel/cmodel/tensor_memory.hpp>
/** @file mma_request_manager.hpp @brief 命令准入、局部驻留初始化与按完成顺序返回。 */
namespace tcmodel {
/** @brief 管理有限上下文及局部驻留分配，收齐确认后返回快照，响应握手后释放。 */
class MmaRequestManager : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>              clk{"clk"}, reset{"reset"};
  sc_core::sc_in<bool>              in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool>             in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<MmaRequest>        input{"input"};
  sc_core::sc_out<MmaResponse>      output{"output"};
  sc_core::sc_port<MemoryControlIf> shared_memory{"shared_memory"};
  sc_core::sc_port<TmemControlIf, 1, sc_core::SC_ZERO_OR_MORE_BOUND> tmem{"tmem"};
  SendPort<MmaContext>                                               commands{"commands"};
  ReceivePort<MmaCommit>                                             completions{"completions"};
  ReceivePort<MmaIssue>                                              issues{"issues"};
  // 注册到下一拍，索引为后继命令槽号，位图按 4×2 输出子块排列。
  sc_core::sc_vector<sc_core::sc_signal<unsigned>>                             tile_ready;
  sc_core::sc_port<SendIf<OperandPrefetch>, 1, sc_core::SC_ZERO_OR_MORE_BOUND> prefetch{"prefetch"};
  sc_core::sc_port<SendIf<ColumnBinding>, 1, sc_core::SC_ZERO_OR_MORE_BOUND>   bindings{"bindings"};
  explicit MmaRequestManager(sc_core::sc_module_name name, MmaPipelineConfig config = {});
  ~MmaRequestManager() override;
  [[nodiscard]] MmaStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
  void drive();
  bool legal(const MmaRequest&) const;
  bool fits(const MmaRequest&) const;
};
}
