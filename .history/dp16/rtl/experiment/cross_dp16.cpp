// Link the very same Verilated x2_r13 instance to the cmodel arithmetic stages.
// Unlike check_dp16.cpp, compare the two output buses individually.
#include "Vdp16.h"
#include "dp_stage.hpp"

#include <array>
#include <cstdio>
#include <random>

using namespace tcmodel;

static WideWord row(const VlWide<3>& x) {
  return {x[0] | (std::uint64_t{x[1]} << 32), x[2]};
}

int sc_main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vdp16                        dut;
  std::mt19937                 rng(20261214);
  constexpr unsigned           count = 131072;
  std::array<CarrySavePair, 4> pending{};
  for (unsigned cycle = 0; cycle < count + pending.size(); ++cycle) {
    dp_detail::Register v;
    v.request.active_lanes = 16;
    auto finite            = [&]() {
      return static_cast<Fp16Bits>((rng() % 0x7c00U) | (rng() & 0x8000U));
    };
    for (unsigned i = 0; i < 16; ++i) {
      auto& a = v.request.a;
      auto& b = v.request.b;
      a[i] = cycle < 65536 ? static_cast<Fp16Bits>(0x7bff | (((cycle >> i) & 1) << 15)) : finite();
      b[i] = cycle < 65536 ? 0x7bff : finite();
      if (i % 2) {
        dut.a[i / 2] = a[i - 1] | (std::uint32_t{a[i]} << 16);
        dut.b[i / 2] = b[i - 1] | (std::uint32_t{b[i]} << 16);
      }
    }
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    auto& expected = pending[cycle % pending.size()];
    if (cycle >= pending.size() && (row(dut.s) != expected.sum || row(dut.c) != expected.carry)) {
      std::fprintf(stderr, "x2_r13 bus mismatch at %u\n", cycle - 4);
      return 1;
    }
    using namespace dp_detail;
    for (auto step :
         {Step{Unit::multiply}, Step{Unit::align}, Step{Unit::reduce, 0}, Step{Unit::reduce, 1}})
      execute_dp16(v, step);
    expected = v.pair;
  }
  dut.final();
  std::printf("PASS %u x2_r13 Sum and Carry pairs matched cmodel individually\n", count);
  return 0;
}
