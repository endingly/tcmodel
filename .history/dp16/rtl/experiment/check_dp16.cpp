// Arithmetic only. Decode finite binary16 directly in units of 2^-24.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "Vdp16.h"

using Wide          = __int128;
using Vec           = std::array<uint16_t, 16>;
constexpr Wide mask = (Wide(1) << 85) - 1;

static Wide decode(uint16_t x) {
  int  e = (x >> 10) & 31;
  Wide m = x & 1023;
  if (e)
    m = (1024 + m) << (e - 1);
  return x & 0x8000 ? -m : m;
}

static Wide unpack(const VlWide<3>& bus) {
  return bus[0] | (Wide(bus[1]) << 32) | (Wide(bus[2]) << 64);
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vdp16     dut;
  const int latency = argc == 2 ? std::atoi(argv[1]) : 0;
  if (latency != 4 && latency != 5)
    return 2;
  Wide pending[5]{};
  int  cycle = 0;
  auto send  = [&](const Vec& a, const Vec& b) {
    Wide sum = 0;
    for (int i = 0; i < 16; ++i) {
      sum += decode(a[i]) * decode(b[i]);
      if (i % 2) {
        dut.a[i / 2] = a[i - 1] | (uint32_t(a[i]) << 16);
        dut.b[i / 2] = b[i - 1] | (uint32_t(b[i]) << 16);
      }
    }
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    const Wide expected      = pending[cycle % latency];
    pending[cycle % latency] = sum & mask;
    if (cycle >= latency &&
        ((dut.c[0] & 1) || ((unpack(dut.s) + unpack(dut.c)) & mask) != expected)) {
      std::fprintf(stderr, "DP16 mismatch at vector %d\n", cycle - latency);
      std::exit(1);
    }
    ++cycle;
  };
  Vec a{}, b{};
  for (unsigned signs = 0; signs < 65536; ++signs) {
    for (int i = 0; i < 16; ++i) {
      a[i] = 0x7bff | (((signs >> i) & 1) << 15);
      b[i] = 0x7bff;
    }
    send(a, b);
  }
  send({0x7bff, 0xfbff, 1, 0x8000}, {0x7bff, 0x7bff, 1, 0x7bff});
  for (int shift = 0; shift <= 58; ++shift) {
    for (int lane = 0; lane < 16; ++lane) {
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
    for (auto& v : a)
      v = finite();
    for (auto& v : b)
      v = finite();
    send(a, b);
  }
  auto encode = [&](unsigned m) {
    return (m & 1023) | ((m < 1024 ? 0 : 1 + rng() % 30) << 10) | (rng() & 0x8000u);
  };
  for (unsigned p = 0; p < (1u << 22); p += 16) {
    for (unsigned i = 0; i < 16; ++i) {
      a[i] = encode((p + i) >> 11);
      b[i] = encode((p + i) & 2047);
    }
    send(a, b);
  }
  for (int i = 0; i < latency; ++i)
    send({}, {});
  dut.final();
  std::printf("PASS %d DP16 vectors, II=1, latency=%d\n", cycle - latency, latency);
}
