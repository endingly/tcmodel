// Finite 87-bit group and interleaved feedback checks. Row 1 already carries column weight.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "Vdp8.h"

using Wide          = unsigned __int128;
using Vec           = std::array<uint16_t, 8>;
constexpr Wide mask = (Wide{1} << 87) - 1;

struct Pair {
  Wide s{}, c{};
  Wide value() const { return (s + c) & mask; }
  bool same(Pair p) const { return s == p.s && c == p.c; }
};

static Wide decode(uint16_t x) {
  unsigned e = (x >> 10) & 31;
  Wide     m = x & 1023;
  if (e)
    m = (m + 1024) << (e - 1);
  return (x & 0x8000) ? -m : m;
}

static Pair merge(Pair prior, Pair group) {
  auto compress = [](Wide a, Wide b, Wide c) {
    return Pair{a ^ b ^ c, (((a & b) | (a & c) | (b & c)) << 1) & mask};
  };
  Pair temp = compress(prior.s, prior.c, group.s);
  return compress(temp.s, temp.c, group.c);
}

template <typename Bus>
static Pair unpack(const Bus& b) {
  auto low  = Wide(b[0]) | (Wide(b[1]) << 32) | (Wide(b[2]) << 64);
  auto high = Wide(b[3]) | (Wide(b[4]) << 32) | (Wide(b[5]) << 64);
  return {low & mask, ((low >> 87) | (high << 9)) & mask};
}

struct Task {
  unsigned slot{};
  bool     first{}, last{};
  Wide     dot{}, total{};
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vdp8     dut;
  unsigned cycle = 0, completed = 0, updates = 0;
  Task     pipeline[6]{};
  Wide     totals[4]{};
  Pair     slots[4]{}, pending{};
  auto     check = [](bool ok, const char* stage, unsigned index) {
    if (!ok) {
      std::fprintf(stderr, "%s mismatch at vector %u\n", stage, index);
      std::exit(1);
    }
  };
  auto send = [&](Vec a, Vec b, unsigned slot, bool first, bool last) {
    Wide dot = 0;
    for (int i = 0; i < 8; ++i) {
      dot += decode(a[i]) * decode(b[i]);
      if (i % 2) {
        dut.a[i / 2] = a[i - 1] | (uint32_t(a[i]) << 16);
        dut.b[i / 2] = b[i - 1] | (uint32_t(b[i]) << 16);
      }
    }
    totals[slot]        = ((first ? 0 : totals[slot]) + dot) & mask;
    pipeline[cycle % 6] = {slot, first, last, dot & mask, totals[slot]};
    dut.masks           = (first ? 0 : 1u << slot) | (last ? 0 : 16u << slot);
    dut.clk             = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    if (cycle >= 5) {
      auto t   = pipeline[(cycle - 5) % 6];
      Pair got = unpack(dut.y);
      check(got.value() == t.total, "exact accumulated sum", cycle - 5);
      check(got.same(pending), "feedback rows", cycle - 5);
      if (t.last)
        ++completed;
      else
        ++updates;
    }
    if (cycle >= 4) {
      auto t = pipeline[(cycle - 4) % 6];
      Pair g = unpack(dut.group_rows);
      check(g.value() == t.dot, "exact group sum", cycle - 4);
      pending = t.first ? g : merge(slots[t.slot], g);
      if (!t.last)
        slots[t.slot] = pending;
    }
    ++cycle;
  };

  Vec a{}, b{};
  b.fill(0x7bff);
  // K=64. Both signs reach bit 85. A third stream cancels to a single minimum product.
  for (unsigned group = 0; group < 8; ++group) {
    for (unsigned slot = 0; slot < 4; ++slot) {
      a.fill((slot == 1 || (slot == 2 && group >= 4)) ? 0xfbff : 0x7bff);
      b.fill(0x7bff);
      if (slot == 2 && (group == 0 || group == 7))
        a[7] = b[7] = group == 0 ? 0 : 1;
      if (slot == 3)
        a.fill(0x8000);
      send(a, b, slot, group == 0, group == 7);
    }
  }
  for (unsigned signs = 0; signs < 256; ++signs) {
    for (int i = 0; i < 8; ++i)
      a[i] = 0x7bff | (((signs >> i) & 1) << 15);
    send(a, b, signs % 4, true, true);
  }
  for (unsigned shift = 0; shift <= 58; ++shift)
    for (unsigned lane = 0; lane < 8; ++lane) {
      a.fill(0);
      b.fill(0);
      a[lane] = ((1 + shift / 2) << 10) | 1023;
      b[lane] = ((1 + (shift + 1) / 2) << 10) | 1023;
      send(a, b, lane % 4, true, true);
      a[lane] |= 0x8000;
      send(a, b, lane % 4, true, true);
    }
  std::mt19937 rng(20261214);
  auto         encode = [&](unsigned m) {
    return uint16_t((m & 1023) | (m < 1024 ? 0 : (1 + rng() % 30) << 10) | (rng() & 0x8000));
  };
  // Exactly 2^22 significand pairs in streams with 4 slots, then 3-slot reuse.
  for (unsigned count : {4u, 3u}) {
    unsigned remaining[4]{};
    unsigned vectors = count == 4 ? (1u << 19) : 12288;
    for (unsigned j = 0; j < vectors; ++j) {
      unsigned slot  = j % count;
      bool     first = !remaining[slot];
      if (first)
        remaining[slot] = std::min<unsigned>(1 + rng() % 8, 1 + (vectors - 1 - j) / count);
      for (unsigned i = 0; i < 8; ++i) {
        unsigned p = count == 4 ? j * 8 + i : rng() & 0x3fffff;
        a[i]       = encode(p >> 11);
        b[i]       = encode(p & 2047);
      }
      send(a, b, slot, first, --remaining[slot] == 0);
    }
  }
  for (unsigned i = 0; i < 5; ++i)
    send({}, {}, 0, true, true);
  dut.final();
  std::printf("PASS %u vectors, %u completed, %u updates, II=1, group=4, feedback=5\n", cycle - 5,
              completed, updates);
}
