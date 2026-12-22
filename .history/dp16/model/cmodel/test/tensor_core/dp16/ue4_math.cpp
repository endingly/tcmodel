#include <bit>
#include <iostream>
#include <random>
#include <string_view>
#include <tcmodel/fmodel/tensor_core/dp16/tc_dot.hpp>
#include "ue4_grid.hpp"

namespace {
using namespace tcmodel;
using namespace tcmodel::dp_detail::mx4;

void check(bool test, const char* why) {
  if (!test)
    throw std::logic_error(why);
}

// 在独立的 2^-149 整数网格上逐列进位，核查舍入可能遮住的压缩误差。
void exact_columns(const std::array<SmallBlock, 4>& blocks, unsigned raw, const Packet& p) {
  std::array<int, 280> columns{};
  auto                 add = [&](int v, int exponent) {
    for (unsigned mag = std::abs(v), i = exponent + 149; mag; mag >>= 1, ++i)
      if (mag & 1)
        columns.at(i) += v < 0 ? -1 : 1;
  };
  const auto c = decode_fp32(raw);
  add(c.sign ? -int(c.significand) : int(c.significand), c.exponent);
  for (const auto& b : blocks) {
    auto a = decode_tc_scale(TcScaleType::ue4m3, b.a);
    auto y = decode_tc_scale(TcScaleType::ue4m3, b.b);
    add(b.sum * int(a.significand * y.significand), a.exponent + y.exponent - 2);
  }
  std::array<unsigned, 280> expanded{};
  unsigned                  pos = p.base.front() + 149;
  for (unsigned bit = 0; bit < 78; ++bit) {
    const unsigned group = bit / 13;
    const auto     value = unsigned((U(p.sum) >> bit) & 1);
    expanded.at(pos++)   = value;
    if (bit % 13 == 12 && group < 5)
      for (int e = p.base[group]; e < p.base[group + 1]; ++e)
        expanded.at(pos++) = value;
  }
  while (pos < expanded.size())
    expanded[pos++] = p.sum < 0;
  int carry = 0;
  for (unsigned i = 0; i < columns.size(); ++i) {
    const int total = columns[i] + carry;
    const int bit   = total & 1;
    check(unsigned(bit) == expanded[i], "UE4M3 反展开后网格不同");
    carry = (total - bit) / 2;
  }
  check(carry == -(p.sum < 0), "UE4M3 高位符号错误");
}

bool     vectors = false;
unsigned points = 0, grids = 0;
void report(const char* name) {
  if (!vectors)
    std::cout << name << ',' << points << ',' << grids << ",0\n";
  points = grids = 0;
}

struct Inputs {
  std::array<std::uint32_t, 64> a{}, b{};
  std::array<std::uint8_t, 4>   sa{}, sb{};
  std::optional<unsigned>       c;
  bool                          na{}, nb{};

  std::uint32_t run() const {
    const int                 twice[]{0, 1, 2, 3, 4, 6, 8, 12};
    std::array<SmallBlock, 4> blocks;
    for (unsigned j = 0; j < 4; ++j) {
      auto& block = blocks[j];
      block       = {0, true, true, sa[j], sb[j]};
      for (unsigned k = j * 16; k < (j + 1) * 16; ++k) {
        const int  value = twice[a[k] & 7] * twice[b[k] & 7];
        const bool sign  = bool((a[k] ^ b[k]) & 8) != (na != nb);
        block.sum += sign ? -value : value;
        block.negative_zero &= sign && !value;
        block.all_negative &= sign;
      }
    }
    const auto              r = ue4_grid(blocks, c);
    TcInstructionDescriptor desc{TcKind::mxf4nvf4, TcType::e2m1, TcType::e2m1,
                                 TcType::f32,      128,          128};
    desc.negate_a   = na;
    desc.negate_b   = nb;
    desc.scale_type = TcScaleType::ue4m3;
    const auto ref  = evaluate_tc_dot(desc, {a, b, c, sa, sb}).reference;
    check(ref == r.d, "UE4M3 虚拟区间与 fmodel 不同");
    ++points;
    if ((c.value_or(0) & 0x7fffffff) < 0x7f800000 &&
        std::ranges::none_of(blocks, [](const auto& b) { return b.a == 127 || b.b == 127; })) {
      exact_columns(blocks, c.value_or(0), r.packet);
      ++grids;
    }
    if (vectors) {
      std::uint64_t slots = 0, scales = 0;
      unsigned      flags = 0;
      for (unsigned i = 0; i < 4; ++i) {
        const auto& v = blocks[i];
        slots |= std::uint64_t(8192 + v.sum) << (16 * i);
        scales |= std::uint64_t(v.a | (v.b << 8)) << (16 * i);
        flags |= (unsigned(v.negative_zero) | (unsigned(v.all_negative) << 1)) << (2 * i);
      }
      const auto mag = U(r.packet.sum < 0 ? -r.packet.sum : r.packet.sum);
      std::cout << slots << ' ' << scales << ' ' << flags << ' ' << (c ? std::int64_t(*c) : -1)
                << ' ' << ref << ' ' << (r.packet.sum < 0) << ' ' << std::uint64_t(mag) << ' '
                << std::uint64_t(mag >> 64);
      for (int a : r.packet.base)
        std::cout << ' ' << a;
      std::cout << '\n';
    }
    return r.d;
  }
};

void test() {
  if (!vectors)
    std::cout << "case,points,exact_grid,diff\n";
  Inputs unit;
  unit.a[0] = unit.b[0] = 2;
  for (unsigned a = 0; a < 128; ++a)
    for (unsigned b = 0; b < 128; ++b) {
      unit.sa[0] = a;
      unit.sb[0] = b;
      unit.run();
    }
  report("unit_scale_pairs");
  Inputs z;
  z.a.fill(10);
  z.b.fill(2);
  check(z.run() == 0x80000000u, "全负零");
  z.a[0] = 13;
  z.a[1] = 2;
  check(z.run() == 0, "同负和、不同原始符号");
  z.sa[0] = 127;
  check(z.run() == 0x7fc00000u, "0 乘 NaN");
  z.sa.fill(126);
  z.sb.fill(126);
  z.a.fill(7);
  z.b.fill(7);
  check(z.run() == std::bit_cast<unsigned>(float(2304 * 448 * 448)), "最大同号和");
  z.sa.fill(119);
  z.sb.fill(119);
  z.run();
  z.sa.fill(1);
  z.sb.fill(1);
  z.a.fill(0);
  z.a[0] = z.b[0] = 1;
  check(z.run() == 107u << 23, "最小非零项");
  z.c = 0xff800000u;
  check(z.run() == *z.c, "C 无穷");
  z.c = 0x7fa00001u;
  check(z.run() == 0x7fc00000u, "C NaN");
  Inputs tie;
  tie.a[0] = tie.b[0] = tie.a[16] = tie.b[16] = 1;
  tie.sa[0] = tie.sb[0] = 0x50;
  tie.sa[1] = tie.sb[1] = 1;
  tie.c                 = 1;
  check(tie.run() == 0x41800001u, "正远项应越过中点");
  tie.c = 0x80000001u;
  check(tie.run() == 0x41800000u, "负远项应回到偶数");
  tie.a[0]  = 0;
  tie.a[16] = 9;
  tie.c     = 183u << 23;
  check(tie.run() == *tie.c, "大 C 与负微小项");
  if (vectors) {
    // Truncating the two redundant CSA rows separately changes the sign.
    Inputs edge;
    edge.a.fill(15);
    edge.b.fill(7);
    edge.sa[0] = edge.sb[0] = 0x77;
    check(edge.run() == 0xcbfd2000u, "CSA 行不能独立截为 20 位");
    edge.sa.fill(126);
    edge.sb.fill(126);
    check(edge.run() == std::bit_cast<unsigned>(float(-2304 * 448 * 448)), "最大负和");
    edge.sa[3] = 127;
    edge.c     = 0x7f800000u;
    check(edge.run() == 0x7fc00000u, "尺度 NaN 优先于无穷 C");
  }
  report("directed");
  std::mt19937 gen(20261222);
  for (unsigned field = 0; field < 255; ++field)
    for (unsigned i = 0; i < 64; ++i) {
      Inputs v;
      v.c  = unsigned((gen() & 0x807fffffu) | (field << 23));
      v.na = i & 1;
      v.nb = i & 2;
      for (auto& x : v.a)
        x = gen() % 16;
      for (auto& x : v.b)
        x = gen() % 16;
      for (auto& x : v.sa)
        x = gen() % 127;
      for (auto& x : v.sb)
        x = gen() % 127;
      v.run();
    }
  report("finite_c_fields");
  // 量级相同的高块抵消，最小尺度乘积应恰好增加一个 ULP。
  for (unsigned i = 0; i < 4096; ++i) {
    Inputs v;
    for (unsigned j = 0; j < 16; ++j) {
      v.a[j] = v.a[j + 16] = gen() % 16;
      v.b[j]               = gen() % 16;
      v.b[j + 16]          = v.b[j] ^ 8;
    }
    v.sa[0] = v.sa[1] = gen() % 127;
    v.sb[0] = v.sb[1] = gen() % 127;
    v.a[32] = v.b[32] = 1;
    v.sa[2] = v.sb[2] = 1;                                   // 2^-20
    v.c               = (130u << 23) | (gen() & 0x7fffffu);  // C 在 [8,16)，ULP 为 2^-20
    check(v.run() == *v.c + 1, "抵消后残差");
  }
  report("cancel_pair");
  for (unsigned i = 128; i <= 255; ++i) {
    bool invalid = false;
    try {
      (void)decode_ue4(i);
    } catch (const std::invalid_argument&) {
      invalid = true;
    }
    check(invalid, "错误的高位未被拒绝");
  }
}
}
int main(int argc, char** argv) {
  vectors = argc == 2 && std::string_view(argv[1]) == "--vectors";
  try {
    test();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
