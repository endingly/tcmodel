#include "raw_unpack.hpp"
#include <iostream>
#include <string_view>
#include <tcmodel/fmodel/tensor_core/dp16/tc_dot.hpp>

using namespace tcmodel;
using namespace tcmodel::dp_detail::multiplier_b;
namespace {
void require(bool ok) {
  if (!ok)
    throw std::logic_error("S0 decode mismatch");
}

void check_float(TcType t, Mode mode) {
  const auto     f     = format(t, mode);
  const unsigned width = 1 + f.exponent + f.fraction;
  for (unsigned x = 0; x < (1U << width); ++x) {
    const unsigned raw = t == TcType::tf32 ? x << 13 : x;
    const auto     d   = decode_tc_float(t, raw);
    for (unsigned i = 0; i < f.count; ++i) {
      const unsigned packed = raw << (i * 16 / f.count);
      const auto     u      = unpack(t, mode, packed, true, false);
      require(u.magnitude == (d.significand << (i * (f.count == 2 ? 4 : 2))));
      require(((u.sign >> i) & 1) != d.sign);
      require(((u.zero >> i) & 1) == (d.classification == FloatClass::zero));
      require(((u.inf >> i) & 1) == (d.classification == FloatClass::infinity));
      require(((u.nan >> i) & 1) == (d.classification == FloatClass::nan));
      if (d.significand) {
        int e = (u.e >> (i * 12 / f.count)) & ((1U << f.exponent) - 1);
        require(e - f.base == d.exponent);
      }
    }
  }
}
void check_bytes() {
  for (bool sa : {false, true})
    for (bool sb : {false, true})
      for (unsigned x = 0; x < 256; ++x)
        for (unsigned y = 0; y < 256; ++y) {
          const auto a = unpack(sa ? TcType::s8 : TcType::u8, Mode::bytes, x, false, false);
          const auto b = unpack(sb ? TcType::s8 : TcType::u8, Mode::bytes, y, false, false);
          const int  expected =
              (int(x) - (sa && x >= 128 ? 256 : 0)) * (int(y) - (sb && y >= 128 ? 256 : 0));
          require(int(a.magnitude * b.magnitude) * (a.sign == b.sign ? 1 : -1) == expected);
          int pp = 0;
          for (unsigned i = 0; i < 8; ++i)
            for (unsigned j = 0; j < 8; ++j) {
              bool bit = ((x >> i) & (y >> j) & 1) != 0;
              pp += int(bit ^ (sa && i == 7) ^ (sb && j == 7)) << (i + j);
            }
          require(pp - bias(sa, sb) == expected);
        }
}

void sequence(bool pp) {
  using enum TcType;
  RawS0         stage(pp);
  ResidentS0::A a{};
  ResidentS0::B b{};
  a[0][0] = 0x2000;
  a[0][8] = 0xbf80;
  b[0][8] = 0x4000;
  const RawFormat tf{tf32, tf32, Mode::wide};
  require(!stage.tick(0, tf, true, &a, &b));
  a        = {};
  b        = {};
  b[0][8]  = 0x3f80;
  auto out = stage.tick(1, tf, false, nullptr, &b);
  require(out && out->ports.tag == 0 && out->positions() == 8);
  require(out->products[0][0].sign && int(out->products[0][0].e) - out->exponent_base() == -19);
  require(out->ports.inputs[0][0].a == 1 && out->products[0][8].bits() == 0);
  a[0][0] = 0x803c;
  b[0][0] = 0x7c00;
  const RawFormat narrow{e4m3, e5m2, Mode::nibbles, true, false};
  out = stage.tick(2, narrow, true, &a, &b);
  require(out && out->ports.tag == 1 && out->config == tf && out->products[0][0].sign);
  a[0][0] = 0x80ff;
  b[0][0] = 0x0102;
  const RawFormat integer{s8, u8, Mode::bytes};
  out = stage.tick(3, integer, true, &a, &b);
  require(out && out->config == narrow && out->products[0][0].nan == 2 &&
          out->products[0][0].zero == 1);
  out = stage.tick(0, {}, false, nullptr, nullptr);
  require(out && out->config == integer && out->ports.inputs[0][0].a == (pp ? 255 : 1));
  require(out->products[0][0].sign == 3);
  stage.reset();
  try {
    stage.tick(1, integer, false, nullptr, &b);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::logic_error("reused A after reset");
}
}
int main(int argc, char** argv) {
  using enum TcType;
  if (argc == 2 && std::string_view(argv[1]) == "--int-dots") {
    TcInstructionDescriptor       d{TcKind::i8, s8, s8, s32, 128, 128};
    unsigned                      at, bt;
    std::array<std::uint32_t, 32> a{}, b{};
    while (std::cin >> at >> bt) {
      d.a_type = TcType(at);
      d.b_type = TcType(bt);
      for (auto* v : {&a, &b})
        for (auto& x : *v)
          require(bool(std::cin >> x));
      for (const auto c : {0u, 0x7fffffffu, 0x80000000u})
        for (bool sat : {false, true}) {
          d.saturate = sat;
          std::cout << evaluate_tc_dot(d, {a, b, c}).reference << ' ';
        }
      std::cout << '\n';
    }
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--vectors") {
    unsigned t, m, neg, raw;
    while (std::cin >> t >> m >> neg >> raw) {
      for (bool bw : {false, true}) {
        auto out = unpack(TcType(t), Mode(m), raw, neg, bw);
        std::cout << out.bits() << ' ';
      }
      std::cout << '\n';
    }
    return 0;
  }
  for (auto t : {f16, bf16, tf32})
    check_float(t, Mode::wide);
  for (auto t : {e4m3, e5m2, e2m3, e3m2, e2m1})
    check_float(t, Mode::nibbles);
  check_float(e2m1, Mode::pairs);
  check_bytes();
  sequence(false);
  sequence(true);
  auto a = unpack(e5m2, Mode::nibbles, 0x7b7b, false, false);
  require(product_metadata(a, a).e == 60 + 60 * 64);
  auto       b        = unpack(e2m1, Mode::pairs, 0x7777, false, false);
  const auto positive = product_metadata(b, b).bits();
  auto       negative = unpack(e2m1, Mode::pairs, 0x777f, false, false);
  require(positive == 0xdb6 && product_metadata(b, negative).bits() == 0x1db6);
  require(product_metadata(a, a).bits() == 0xf3c);
  auto max_wide = unpack(bf16, Mode::wide, 0x7f7f, false, false);
  require(product_metadata(max_wide, max_wide).bits() == 508);
  auto inf  = unpack(f16, Mode::wide, 0x7c00, false, false);
  auto zero = unpack(f16, Mode::wide, 0, false, false);
  require(product_metadata(inf, zero).nan == 1);
}
