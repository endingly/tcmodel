// Finite FP16 only. Decode each operand independently in units of 2^-24.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "Vdp8.h"

using Wide = __int128;
using Vec  = std::array<uint16_t, 8>;

static int64_t decode(uint16_t x) {
  int     exponent = (x >> 10) & 31;
  int64_t mantissa = (x & 1023) + (exponent ? 1024 : 0);
  if (exponent)
    mantissa <<= exponent - 1;
  return x & 0x8000 ? -mantissa : mantissa;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vdp8          dut;
  constexpr int latency = 4;
  Wide          pending[latency]{};
  unsigned      cycle = 0;
  auto          send  = [&](Vec a, Vec b) {
    Wide ref = 0;
    for (int i = 0; i < 8; ++i) {
      ref += Wide(decode(a[i])) * decode(b[i]);
      if (i % 2) {
        dut.a[i / 2] = a[i - 1] | (uint32_t(a[i]) << 16);
        dut.b[i / 2] = b[i - 1] | (uint32_t(b[i]) << 16);
      }
    }
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    Wide expected            = pending[cycle % latency];
    pending[cycle % latency] = ref;
    if (cycle >= latency) {
      for (int w = 0; w < 3; ++w) {
        uint32_t word = uint32_t(expected >> (32 * w)) & (w == 2 ? 0xfffff : 0xffffffff);
        if (dut.y[w] != word) {
          std::fprintf(stderr, "vector %u word %d got %x expected %x\n", cycle - latency, w,
                                 dut.y[w], word);
          std::exit(1);
        }
      }
    }
    ++cycle;
  };

  Vec a{}, b{};
  for (unsigned mask = 0; mask < 256; ++mask) {
    for (int i = 0; i < 8; ++i) {
      a[i] = 0x7bff | (((mask >> i) & 1) << 15);
      b[i] = 0x7bff;
    }
    send(a, b);
    a[7] = 1;
    b[7] = 1;
    send(a, b);
  }
  send({0x7bff, 0xfbff, 1, 0x8000}, {0x7bff, 0x7bff, 1, 0x7bff});
  for (int shift = 0; shift <= 58; ++shift) {
    for (int lane = 0; lane < 8; ++lane) {
      a.fill(0);
      b.fill(0);
      a[lane] = ((1 + shift / 2) << 10) | 1023;
      b[lane] = ((1 + (shift + 1) / 2) << 10) | 1023;
      send(a, b);
      a[lane] |= 0x8000;
      send(a, b);
    }
  }
  std::mt19937 rng(20261214);
  auto         finite = [&]() {
    return (rng() % 0x7c00u) | (rng() & 0x8000u);
  };
  for (int n = 0; n < 10000; ++n) {
    for (auto& x : a)
      x = finite();
    for (auto& x : b)
      x = finite();
    send(a, b);
  }
  // All 2^22 significand pairs, eight per cycle, with varied signs and legal scales.
  for (unsigned p = 0; p < (1u << 22); p += 8) {
    auto encode = [&](unsigned m) {
      return (m & 1023) | ((m < 1024 ? 0 : 1 + rng() % 30) << 10) | (rng() & 0x8000u);
    };
    for (unsigned i = 0; i < 8; ++i) {
      a[i] = encode((p + i) >> 11);
      b[i] = encode((p + i) & 2047);
    }
    send(a, b);
  }
  for (int i = 0; i < latency; ++i)
    send({}, {});
  dut.final();
  std::printf("PASS %u DP8 vectors, II=1, latency=%d\n", cycle - latency, latency);
}
