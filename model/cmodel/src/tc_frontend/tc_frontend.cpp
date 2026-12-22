#include <tcmodel/cmodel/tc_frontend/tc_frontend.hpp>
namespace tcmodel {
TcFrontend::TcFrontend(sc_core::sc_module_name name, unsigned depth)
    : sc_module(name), scheduler("scheduler", depth) {
  decoder.input(input);
  decoder.output(decoded);
  scheduler.clk(clk);
  scheduler.reset(reset);
  scheduler.in_valid(in_valid);
  scheduler.in_ready(in_ready);
  scheduler.input(decoded);
  scheduler.out_valid(out_valid);
  scheduler.out_ready(out_ready);
  scheduler.output(output);
  scheduler.pause(pause);
  scheduler.execution(execution);
}
}
