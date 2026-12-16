#pragma once
#include <tcmodel/cmodel/cooperative_mma.hpp>
#include "tcgen05_bench.hpp"

namespace tcmodel::study {
struct CoopBench {
  sc_core::sc_signal<bool>        clk, reset, valid, ready, consuming, returning;
  sc_core::sc_signal<MmaRequest>  input;
  sc_core::sc_signal<MmaResponse> output;
  CooperativeMma                  dut;
  explicit CoopBench(CooperativeConfig c) : dut("cooperative", c) {
    dut.clk(clk);
    dut.reset(reset);
    dut.in_valid(valid);
    dut.in_ready(ready);
    dut.input(input);
    dut.out_valid(returning);
    dut.out_ready(consuming);
    dut.output(output);
    flush();
  }
  void half(bool high) {
    clk.write(high);
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void flush() {
    valid.write(false);
    reset.write(true);
    half(false);
    half(true);
    reset.write(false);
  }
  void drained() const {
    check(!dut.tensor_memory().allocated_bytes(), "TMEM leak");
    for (const auto& p : dut.tensor_memory().partitions)
      check(p.idle(), "TMEM not idle");
  }
};
}
