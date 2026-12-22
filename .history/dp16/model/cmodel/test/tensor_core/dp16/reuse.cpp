#include "reuse.hpp"
#include <algorithm>
#include <iostream>
#include <random>
#include <systemc>
#include "dp16_lza.hpp"
namespace tcmodel::dp_detail {
void reference_dp16(Register&, const Step&);
}
namespace {
using namespace tcmodel;
using namespace tcmodel::dp_detail;
using namespace tcmodel::dp_detail::reuse;

void fp16(DpInput input) {
  Register ref{input}, trial{input};
  reference_dp16(ref, {Unit::multiply});
  execute_dp16(trial, {Unit::multiply});
  for (unsigned i = 0; i < 16; ++i) {
    const auto p    = multiply_fp16(input.a[i], input.b[i]);
    const auto w    = trial.values[i];
    const auto code = layout.code(w);
    if (p.classification == FloatClass::nan || p.classification == FloatClass::infinity)
      require(code == layout.inf() + (p.classification == FloatClass::nan), "FP16 nonfinite code");
    else {
      require(code <= 58 && (!p.significand || int(code) == p.exponent + 48), "FP16 exponent");
      require((w & ones(21)) + ((w >> 20) & (ones(21) - 1)) == p.significand, "FP16 product");
    }
  }
  reference_dp16(ref, {Unit::align});
  execute_dp16(trial, {Unit::align});
  require(ref.pair == trial.pair, "S2 classification");
  for (unsigned i = 0; i < 16; ++i) {
    const auto a = ref.values[i], b = trial.values[i];
    require((a >> 39) == (b >> (layout.s2_bits() - 1)), "S2 sign");
    using U = __uint128_t;
    require((U(a & ones(37)) << (((a >> 37) & 3) * 16)) ==
                (U(b & ones(layout.magnitude())) << layout.coarse(b)),
            "S2 aligned magnitude");
  }
  reference_dp16(ref, {Unit::reduce, 0});
  execute_dp16(trial, {Unit::reduce, 0});
  auto decoded = trial;
  restore(decoded);
  require(ref.values == decoded.values && ref.upper == decoded.upper && ref.pair == decoded.pair,
          "S3 six rows");
  reference_dp16(ref, {Unit::reduce, 1});
  execute_dp16(trial, {Unit::reduce, 1});
  require(ref.pair == trial.pair, "S4 sum/carry");
  auto root = resident::correct_and_round(resident::anticipate(trial.pair));
  require(root == round_csa87(cpa87(ref.pair), ref.pair), "FP16 root");
}

void sweep() {
  std::mt19937 random(314159);
  unsigned     count = 0;
  DpInput      x{};
  x.active_lanes = 16;
  for (unsigned e = 0; e <= 58; ++e) {
    for (unsigned neg = 0; neg < 2; ++neg) {
      const auto a = std::min(29u, e);
      x.a.fill(Fp16Bits(((a + 1) << 10) | 1023 | (neg << 15)));
      x.b.fill(Fp16Bits(((e - a + 1) << 10) | 1023));
      fp16(x);
      ++count;
      for (unsigned i = 0; i < 8; ++i)
        x.a[i] ^= 0x8000;
      fp16(x);
      ++count;
    }
  }
  constexpr Fp16Bits vals[]{0,      0x8000, 1,      0x8001, 0x3ff,  0x400,  0x3c00,
                            0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7c01, 0x7e00};
  for (auto a : vals)
    for (auto b : vals) {
      x.a.fill(a);
      x.b.fill(b);
      fp16(x);
      ++count;
    }
  for (unsigned n = 0; n < 65536; ++n) {
    for (unsigned i = 0; i < 16; ++i) {
      x.a[i] = Fp16Bits(random());
      x.b[i] = Fp16Bits(random());
    }
    fp16(x);
    ++count;
  }
  unsigned s3 = 4;
  for (unsigned i = 0; i < 6; ++i)
    s3 += hi[i] - lo[i] + 1;
  std::cout << count << ' ' << layout.s1_bits() * 16 << ' ' << layout.s2_bits() * 16 + 4 << ' '
            << s3 << '\n';
}

// 探针输入为已解包的有限整数尾数、乘积指数码和符号。无 PTX 解码、特殊值及最终舍入。
void finite() {
  require(layout.exponent == 9, "wide layout required");
  unsigned n;
  while (std::cin >> n) {
    require(n > 0 && n <= 16, "length");
    bool fixed;
    require(bool(std::cin >> fixed), "missing format domain");
    Register r;
    r.request.active_lanes = 16;
    unsigned codes[16]{}, signs[16]{};
    for (unsigned i = 0; i < n; ++i) {
      unsigned a, b;
      require(bool(std::cin >> a >> b >> codes[i] >> signs[i]) && a < 2048 && b < 2048 &&
                  codes[i] <= (fixed ? 58u : 506u) && signs[i] <= 1,
              "bad input");
      // raw in [0,2047] 的 FP16 解包整数尾数恰等于 raw。只借用真实 Dadda 接线。
      r.request.a[i] = Fp16Bits(a);
      r.request.b[i] = Fp16Bits(b);
    }
    execute_dp16(r, {Unit::multiply});
    for (unsigned i = 0; i < 16; ++i) {
      auto w      = r.values[i];
      r.values[i] = layout.pack(w & ones(21), (w >> 20) & (ones(21) - 1), codes[i], signs[i]);
    }
    execute_dp16(r, {Unit::align});
    require(!r.pair.nan && !r.pair.pos_inf && !r.pair.neg_inf, "finite code conflict");
    // S2 已消耗低位，宽格式按保留的粗移码分组。若格式保证 E<=58，直接走 FP16 的固定基址。
    const unsigned width   = fixed ? 59u : (59u >> layout.fine) << layout.fine;
    unsigned       pending = 0;
    for (unsigned i = 0; i < n; ++i)
      if (r.values[i] & ones(layout.magnitude()))
        pending |= 1u << i;
    while (pending) {
      unsigned base = fixed ? 0u : 512u;
      for (unsigned i = 0; i < n; ++i)
        if (pending & (1u << i))
          base = std::min(base, layout.coarse(r.values[i]));
      Register local;
      unsigned selected = 0;
      for (unsigned i = 0; i < n; ++i) {
        if (!(pending & (1u << i)) || layout.coarse(r.values[i]) >= base + width)
          continue;
        require(codes[i] >= base && codes[i] - base <= 58, "local shift");
        selected |= 1u << i;
        local.values[i] = layout.local(r.values[i], base);
      }
      require(selected != 0, "empty window");
      pending ^= selected;
      execute_dp16(local, {Unit::reduce, 0});
      execute_dp16(local, {Unit::reduce, 1});
      const auto sum = cpa87(local.pair);
      std::cout << base << ' ' << selected << ' ' << (sum.high & 0x1fffff) << ' ' << sum.low << ' ';
    }
    std::cout << '\n';
  }
}
}
int sc_main(int argc, char**) {
  try {
    if (argc == 1)
      sweep();
    else
      finite();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
