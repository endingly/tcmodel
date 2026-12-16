// Compare the two raw rows before CPA. Equal sums can hide different carry wiring.
#include "Vdp8.h"
#include "dp_stage.hpp"

#include <cstdio>
#include <random>
#include <string_view>

using namespace tcmodel;

int sc_main(int argc, char** argv) {
  if (argc != 2)
    return 2;
  const std::string_view name = argv[1];
  if (name != "h31_l32" && name != "h15_l24")
    return 2;
  const auto    layout = name == "h31_l32" ? CsaLayout::h31_l32 : CsaLayout::h15_l24;
  Vdp8          dut;
  CarrySavePair pending[3]{};
  std::mt19937  rng(20261214);
  auto          encode = [&](unsigned m) {
    const auto exponent = m < 1024 ? 0 : 1 + rng() % 30;
    return Fp16Bits((m & 1023) | (exponent << 10) | (rng() & 0x8000U));
  };
  auto same = [](const auto& bus, WideWord w) {
    return bus[0] == std::uint32_t(w.low) && bus[1] == w.low >> 32 && bus[2] == w.high;
  };
  constexpr unsigned vectors = (1U << 22) / 8;
  for (unsigned i = 0; i < vectors + 3; ++i) {
    dp_detail::Register v;
    v.request.active_lanes = 8;
    for (unsigned j = 0; j < 8; ++j) {
      const auto index = i < vectors ? 8 * i + j : 0;
      v.request.a[j]   = encode(index >> 11);
      v.request.b[j]   = encode(index & 2047);
      if (j % 2) {
        dut.a[j / 2] = v.request.a[j - 1] | (std::uint32_t(v.request.a[j]) << 16);
        dut.b[j / 2] = v.request.b[j - 1] | (std::uint32_t(v.request.b[j]) << 16);
      }
    }
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    auto& expected = pending[i % 3];
    if (i >= 3 && (!same(dut.ss, expected.sum) || !same(dut.cc, expected.carry))) {
      std::fprintf(stderr, "%s r13 mismatch at vector %u\n", argv[1], i - 3);
      return 1;
    }
    dp_detail::multiply_dual(v);
    dp_detail::align_dual(v, layout);
    dp_detail::compress_dual(v, layout, {~std::uint64_t{}, 0xfffff});
    expected = v.pair;
  }
  std::printf("PASS %u vectors r13, %s\n", vectors, argv[1]);
  return 0;
}
