#pragma once
#include <tcmodel/cmodel/dual_mma_pipeline.hpp>
#include <tcmodel/cmodel/tensor_memory.hpp>
#include "tcgen05_bench.hpp"
namespace tcmodel::study {
inline MmaPipelineConfig dual_config(BankPortMode ports) {
  auto c              = MmaPipelineConfig::tcgen05_fp16();
  c.contexts          = 6;
  c.instruction_slots = 2;
  c.tmem.mode         = ports;
  c.validate();
  return c;
}
struct DualBench {
  sc_core::sc_signal<bool> clk, reset;
  struct Link {
    sc_core::sc_signal<bool>        valid, ready, out_valid, out_ready;
    sc_core::sc_signal<MmaRequest>  input;
    sc_core::sc_signal<MmaResponse> output;
  };
  std::array<Link, 2> links;
  DualMmaPipeline     dut;
  DualBench(MmaPipelineConfig c, TmemSharing sharing, bool peer = false)
      : dut("pair", c, sharing, peer) {
    dut.clk(clk);
    dut.reset(reset);
    for (unsigned i = 0; i < 2; ++i) {
      auto& l = links[i];
      dut.input[i](l.input);
      dut.output[i](l.output);
      dut.in_valid[i](l.valid);
      dut.in_ready[i](l.ready);
      dut.out_valid[i](l.out_valid);
      dut.out_ready[i](l.out_ready);
    }
    check(dut.smem_bytes_per_client() * 2 == c.shared.capacity, "SMEM split");
    check(
        (&dut.tensor_memory(0) == &dut.tensor_memory(1)) == (sharing != TmemSharing::private_pools),
        "wrong TMEM topology");
    flush();
  }
  void half(bool high) {
    clk.write(high);
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void flush() {
    reset.write(true);
    for (auto& l : links)
      l.valid.write(false);
    half(false);
    half(true);
    reset.write(false);
  }
  void drained() const {
    for (unsigned i = 0; i < 2; ++i) {
      auto& memory = dut.tensor_memory(i);
      check(!memory.allocated_bytes(), "columns leaked");
      for (auto& p : memory.partitions)
        check(p.idle(), "TMEM transactions left in flight");
    }
  }
};
}
