#pragma once
#include <tcmodel/cmodel/banked_memory.hpp>
/** @file mma_request_manager.hpp @brief 命令准入、局部驻留初始化与按完成顺序返回。 */
namespace tcmodel {
/** @brief 管理有限上下文及局部驻留分配，通过写入确认组装返回快照，响应握手后释放。 */
class MmaRequestManager : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>              clk{"clk"}, reset{"reset"};
  sc_core::sc_in<bool>              in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool>             in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<MmaRequest>        input{"input"};
  sc_core::sc_out<MmaResponse>      output{"output"};
  sc_core::sc_port<MemoryControlIf> shared_memory{"shared_memory"};
  SendPort<MmaContext>              commands{"commands"};
  ReceivePort<MmaCommit>            completions{"completions"};
  ReceivePort<MmaIssue>             issues{"issues"};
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
