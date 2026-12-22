#include "multiplier_b.hpp"
#include <bit>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <systemc>
#include "dp_stage.hpp"

namespace {
using namespace tcmodel;
using namespace tcmodel::dp_detail;
using namespace tcmodel::dp_detail::multiplier_b;

void check(bool pass, const char* reason) {
  if (!pass)
    throw std::runtime_error(reason);
}

void verify(const Multiplier& m, const S1& encoded, const Batch& a, const Batch& b) {
  const auto         products = m.unpack(encoded);
  constexpr unsigned widths[] = {11, 8, 4, 2}, counts[] = {1, 2, 2, 4};
  const unsigned     mode = unsigned(encoded.mode), w = widths[mode], mask = (1U << w) - 1;
  for (unsigned r = 0; r < 64; ++r)
    for (unsigned j = 0; j < counts[mode]; ++j) {
      const auto [u, v] = products[r][j];
      const auto x = (a[r] >> (j * w)) & mask, y = (b[r] >> (j * w)) & mask;
      if (u + v != x * y) {
        std::ostringstream msg;
        msg << "mode " << mode << " lane " << j << " packed " << a[r] << "," << b[r] << " got " << u
            << "+" << v << " expected " << x << "*" << y;
        throw std::logic_error(msg.str());
      }
    }
}

// 两路字节模式的两侧都遍历 256²，其他 8 位模式穷举整个打包空间。
// 未用高位故意置一，以验证宽模式第四位的屏蔽及窄模式旁路。
unsigned exhaustive(Multiplier& m) {
  unsigned high = 0;
  for (auto mode : {Mode::wide, Mode::bytes, Mode::nibbles, Mode::pairs}) {
    const unsigned n = mode == Mode::wide ? 2048 : 256;
    Batch          a{}, b{};
    for (unsigned x = 0; x < n; ++x)
      for (unsigned y = 0; y < n; y += 64) {
        for (unsigned j = 0; j < 64; ++j) {
          if (mode == Mode::bytes) {
            a[j] = x | (((y + j) ^ 0x5a) << 8);
            b[j] = (y + j) | ((x ^ 0xa5) << 8);
          } else {
            a[j] = x | (65536 - n);
            b[j] = (y + j) | (65536 - n);
          }
        }
        const auto out = m.run(mode, a, b);
        verify(m, out, a, b);
        if (mode == Mode::wide)
          for (auto& lane : m.unpack(out))
            high += (lane[0].u | lane[0].v) >> 21;
      }
  }
  return high;
}

void modes(Layout l, Multiplier& m) {
  Stage        stage(l);
  std::mt19937 rng(20261218);
  Input        previous{};
  bool         valid = false;
  for (unsigned t = 0; t <= 4096; ++t) {
    const bool reset  = t == 2048;
    const bool bubble = t == 4096 || t % 127 == 126;
    Input      in{Mode(t % 4), {}, {}, t};
    for (unsigned j = 0; j < 64; ++j) {
      in.a[j] = rng() & 65535;
      in.b[j] = rng() & 65535;
    }
    // P20 在 FP16 时权重 2^8，在第二个 INT8 乘积中权重 2^4。
    if (in.mode == Mode::wide) {
      in.a[0] = 256;
      in.b[0] = 1;
    }
    if (in.mode == Mode::bytes) {
      in.a[0] = 1 << 8;
      in.b[0] = 16 << 8;
    }
    // 同时打满、邻组全一和交替单热点，防止无符号幅值间串扰。
    in.a[1] = in.b[1] = 65535;
    in.a[2]           = 1U << ((t / 4) % 16);
    in.b[2]           = 65535;
    in.a[3]           = 65535;
    in.b[3]           = in.a[2];
    const auto result = stage.tick(bubble ? nullptr : &in, reset);
    check(bool(result) == (valid && !reset), "lost or repeated batch");
    if (result) {
      check(result->tag == previous.tag && result->mode == previous.mode, "tag/format drift");
      verify(m, *result, previous.a, previous.b);
    }
    valid    = !reset && !bubble;
    previous = in;
  }
  check(!stage.tick(nullptr), "tail not drained");
}

// 主线提供符号、指数和特殊值标签。候选 S2 必须把第 21 列送到 CPA 顶位。
// 独立恢复幅值和细移结果，与原 21+21 接口的 S2 及后级核对。
void fp16(Multiplier& m) {
  std::mt19937 rng(42);
  for (unsigned t = 0; t < 4096; ++t) {
    DpInput x{};
    x.active_lanes = 16;
    x.tag          = t;
    Batch a{}, b{};
    for (unsigned i = 0; i < 16; ++i) {
      x.a[i] = rng();
      x.b[i] = rng();
      if (t == 0)
        x.a[i] = x.b[i] = 0x7bff;
      if (t == 1) {
        x.a[i] = 0x8000;
        x.b[i] = 0x3c00;
      }
      if (t == 2) {
        x.a[i] = i % 2 ? 0xfc00 : 0x7c00;
        x.b[i] = 0x3c00;
      }
      if (t == 3) {
        x.a[i] = 0x7c00;
        x.b[i] = 0;
      }
      if (t == 4) {
        x.a[i] = i % 2 ? 0xbc00 : 0x3c00;
        x.b[i] = 0x3c00;
      }
      if (t == 5)
        x.a[i] = x.b[i] = 1;
      a[i] = decode_fp16(x.a[i]).significand;
      b[i] = decode_fp16(x.b[i]).significand;
    }
    auto     p = m.unpack(m.run(Mode::wide, a, b));
    Register ref{};
    ref.request = x;
    execute_dp16(ref, {Unit::multiply});
    Register trial              = ref;
    trial.pair.all_neg_zero     = true;
    constexpr std::uint64_t low = (1U << 21) - 1;
    for (unsigned i = 0; i < 16; ++i) {
      const auto [u, v]           = p[i][0];
      const auto          w       = ref.values[i];
      const std::uint64_t product = u + v;
      check(product == ((w & low) + ((w >> 21) & low)), "S1 mismatch");
      const unsigned s   = ((w >> 46) & 15) * 4 + std::countr_zero((w >> 42) & 15);
      const bool     neg = w >> 50;
      trial.pair.nan |= s == 63;
      trial.pair.pos_inf |= s == 62 && !neg;
      trial.pair.neg_inf |= s == 62 && neg;
      trial.pair.all_neg_zero &= s <= 58 && neg && product == 0;
      trial.values[i] = s > 58 ? 0
                               : (product << (s & 15)) | (std::uint64_t(s >> 4) << 37) |
                                     (std::uint64_t(neg) << 39);
    }
    execute_dp16(ref, {Unit::align});
    check(ref.values == trial.values && ref.pair == trial.pair, "S2 mismatch");
    for (unsigned level : {0, 1}) {
      execute_dp16(ref, {Unit::reduce, level});
      execute_dp16(trial, {Unit::reduce, level});
      check(ref.values == trial.values && ref.upper == trial.upper && ref.pair == trial.pair,
            "CSA mismatch");
    }
    check(round_csa87(cpa87(ref.pair), ref.pair) == round_csa87(cpa87(trial.pair), trial.pair),
          "root mismatch");
  }
}

void study(std::ostream& out) {
  out << "layout,pp,fa,ha,input_mux,input_mask,column_mux,column_mask,output_mux,levels,depth,wide_"
         "bits,byte_bits,nibble_bits,pair_bits,s1_bits,wide_col21_cases,max_u,max_v\n";
  for (auto [name, l] : {std::pair{"flat", Layout::flat},
                         {"bit", Layout::bit},
                         {"group", Layout::group},
                         {"fork", Layout::fork},
                         {"core", Layout::core}}) {
    Multiplier m(l);
    const auto c = m.cost();
    check(c.pp == 137, "unexpected PP count");
    const auto high = exhaustive(m);
    modes(l, m);
    fp16(m);
    Batch max;
    max.fill(2047);
    auto p = m.unpack(m.run(Mode::wide, max, max))[0][0];
    out << name << ',' << c.pp << ',' << c.fa << ',' << c.ha << ',' << c.mux[0] << ',' << c.mask[0]
        << ',' << c.mux[1] << ',' << c.mask[1] << ',' << c.mux[2] << ',' << c.levels << ','
        << c.depth;
    for (auto mode : {Mode::wide, Mode::bytes, Mode::nibbles, Mode::pairs})
      out << ',' << m.bits(mode);
    out << ',' << m.width() << ',' << high << ',' << p.u << ',' << p.v << '\n';
  }
}
}  // namespace

int sc_main(int argc, char** argv) {
  std::ostringstream out;
  study(out);
  std::cout << out.str();
  if (argc == 2) {
    std::ifstream file(argv[1]);
    check(bool(file), "missing cost baseline");
    std::ostringstream expected;
    for (std::string line; std::getline(file, line);) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      expected << line << '\n';
    }
    check(out.str() == expected.str(), "cost baseline changed");
  }
  return 0;
}
