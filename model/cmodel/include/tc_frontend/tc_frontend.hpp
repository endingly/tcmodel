#pragma once
#include <tcmodel/cmodel/tc_frontend/scheduler/tc_scheduler.hpp>
namespace tcmodel {
/// 一个 SM 的指令入口。默认允许四条同址 K16 指令按序在途，整链入口独占。
class TcFrontend : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>     clk{"clk"}, reset{"reset"}, in_valid{"in_valid"}, out_ready{"out_ready"};
  sc_core::sc_out<bool>    in_ready{"in_ready"}, out_valid{"out_valid"};
  sc_core::sc_in<unsigned> pause{"pause"};
  sc_core::sc_in<TcCommand>       input{"input"};
  sc_core::sc_out<TcResponse>     output{"output"};
  sc_core::sc_port<TcExecutionIf> execution{"execution"};
  // 1/2/3/4/8 指已接收且尚未响应握手的原始 K16 总数上限。
  // 仅支持单上下文、未实现 extend 的旧执行端请显式指定 0。
  explicit TcFrontend(sc_core::sc_module_name, unsigned depth = TcScheduler::default_depth);

 private:
  TcDecoder                            decoder{"decoder"};
  TcScheduler                          scheduler;
  sc_core::sc_signal<TcDecodedCommand> decoded{"decoded"};
};
}
