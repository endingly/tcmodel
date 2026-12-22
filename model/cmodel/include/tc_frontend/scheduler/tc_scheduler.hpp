#pragma once
#include <memory>
#include <tcmodel/cmodel/tc_frontend/completion/tc_completion.hpp>
#include <tcmodel/cmodel/tc_frontend/operand_controller/tc_operand_controller.hpp>
#include <tcmodel/cmodel/tc_frontend/scoreboard/tc_scoreboard.hpp>
#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>

namespace tcmodel {
struct TcSmemCredit {
  std::size_t free{}, capacity{};
};
struct TcCycle {
  std::uint64_t                now{};  // 接收沿为 0
  TcFetchPlan                  fetch;
  std::array<TcIssueAction, 4> parts;
  bool                         complete{};
};
// 同步事务端口。每沿先读所有沿前反馈，再提交一次动作，确认只在对应分区消费。
// begin 到 retire 期间上下文有效，reset 取消在途命令以及等待握手的响应。
struct TcExecutionIf : virtual sc_core::sc_interface {
  virtual void cancel()             = 0;
  virtual void begin(const TcWork&) = 0;
  // 同址 K16 追加，在当拍 apply 之后通知，最早在下一沿开始取数。
  virtual void extend(const TcWork&) { throw std::logic_error("执行端未实现流式追加"); }
#ifdef TCMODEL_TC_MX32
  // 仅缩放指令触发，和主窗口同沿锁存、同沿释放；不预知下一条。
  virtual void bind_scale(const TcInstruction&, unsigned) {
    throw std::logic_error("执行端不支持尺度绑定");
  }
  virtual void release_scale() { throw std::logic_error("执行端没有尺度窗口"); }
#endif
  virtual TcSmemCredit credit() const                   = 0;
  virtual TcIssueFeedback sample(unsigned part, TcProgress, unsigned pause,
                                 unsigned a_step) const = 0;
  virtual void apply(const TcCycle&)                    = 0;
  virtual void retire()                                 = 0;
};

class TcScheduler : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>     clk{"clk"}, reset{"reset"}, in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool>    in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<unsigned> pause{"pause"};
  sc_core::sc_in<TcDecodedCommand> input{"input"};
  sc_core::sc_out<TcResponse>      output{"output"};
  sc_core::sc_port<TcExecutionIf>  execution{"execution"};
  static constexpr unsigned        default_depth = 4;
  explicit TcScheduler(sc_core::sc_module_name, unsigned depth = default_depth);

 private:
  TcCommandController                   command{"command"};
  TcOperandController                   operands{"operands"};
  TcCompletion                          completion{"completion"};
  sc_core::sc_vector<TcIssueController> issue{"issue", 4};
  std::uint64_t                         cycle_{};
  sc_core::sc_event                     changed_;
  std::unique_ptr<TcScoreboard>         window_;
  void advance(bool joining);
  void stream_tick();
  void tick();
  void drive();
};
}
