#include "array.hpp"

namespace tcmodel::resident {
namespace {
// 部分积按低位在前，三行变两行，余行后接。只在 CPA 之后解释符号。
template <unsigned width, unsigned count>
std::pair<unsigned, unsigned> rows(unsigned x, unsigned multiplier) {
  constexpr unsigned          mask = (1u << width) - 1;
  std::array<unsigned, count> p{};
  for (unsigned j = 0; j < count; ++j)
    if ((multiplier >> j) & 1)
      p[j] = (x << j) & mask;
  for (unsigned n = count; n > 2; n -= n / 3) {
    unsigned i = 0, k = 0;
    for (; i + 2 < n; i += 3) {
      const unsigned a = p[i], b = p[i + 1], c = p[i + 2];
      p[k++] = a ^ b ^ c;
      p[k++] = (((a & b) | ((a ^ b) & c)) << 1) & mask;
    }
    for (; i < n; ++i)
      p[k++] = p[i];
  }
  return {p[0], p[1]};
}
}

// S1 数据只在 S2 消费，其余拍必须取前一级锁存，不能读取当前尺度槽。
void Early12Array::Rank78::Ue4::prepare(unsigned stage, const Product& in) {
  switch (stage) {
    case 2:
      decode(in);
      break;
    case 3:
      multiply_scales();
      break;
    case 4:
      resolve_scales();
      break;
    case 5:
      s5 = s4;
      break;
    default:
      throw std::logic_error("非法 UE4M3 尺度流水级");
  }
}

// S2：真实零尺度使块内所有乘积归零，但不消除负号。
void Early12Array::Rank78::Ue4::decode(const Product& in) {
  for (unsigned j = 0; j < 4; ++j) {
    auto&          d = s2[j];
    const unsigned a = (in.scale_a >> (8 * j)) & 255, b = (in.scale_b >> (8 * j)) & 255;
    check((a | b) < 128, "UE4M3 填充位非法");
    d.ma            = (a & 7) + (a >= 8 ? 8 : 0);
    d.mb            = (b & 7) + (b >= 8 ? 8 : 0);
    d.ea            = std::max(1u, a >> 3) - 1;
    d.eb            = std::max(1u, b >> 3) - 1;
    d.negative_zero = d.all_negative = true;
    for (unsigned k = j * 16; k < (j + 1) * 16; ++k) {
      const auto& term = in.terms[k];
      d.negative_zero &= term.negative && !(term.u | term.v);
      d.all_negative &= term.negative;
    }
  }
}

void Early12Array::Rank78::Ue4::multiply_scales() {
  for (unsigned j = 0; j < 4; ++j) {
    const auto& d           = s2[j];
    const auto [sum, carry] = rows<8, 4>(d.ma, d.mb);
    s3[j]                   = {d, sum, carry, d.ea + d.eb};
  }
}

void Early12Array::Rank78::Ue4::resolve_scales() {
  for (unsigned j = 0; j < 4; ++j) {
    const auto& d = s3[j];
    s4[j]         = {d, d.sum + d.carry, d.shift};
    check(s4[j].value <= 225 && d.shift <= 28, "UE4M3 尺度积越界");
  }
}

// S6：F+5 的 C 只参与基准计算；四个块在 20 列内保留两行。
void Early12Array::Rank78::Ue4::insert(const Rows<1>& slots, Tail& t) {
  check(!(slots.words[0] >> 64), "UE4M3 槽间进位越界");
  t.ec                  = std::max(1, t.ec) - 150;
  s6.c_first            = t.ec < -20;
  s6.ab                 = std::clamp(t.ec, -46, -20);
  s6.ac                 = s6.c_first ? t.ec : std::max(-20, t.ec - 52);
  t.flags.negative_zero = true;
  for (unsigned j = 0; j < 4; ++j) {
    const int x = static_cast<int>((slots.words[0] >> (16 * j)) & 65535) - 8192;
    check(x >= -2304 && x <= 2304, "UE4M3 块内规约溢出");
    const auto& f = s5[j];
    t.flags.negative_zero &= f.value ? f.negative_zero : f.all_negative;
    const auto [sum, carry] = rows<20, 8>(static_cast<unsigned>(x), f.value);
    s6.rows[j]              = {sum, carry, f.shift};
  }
}

// S7：四个局部 CPA，细移后交给 D12n 的 S8 粗移、负二补偿与共享后端。
void Early12Array::Rank78::Ue4::align(Align& out, Tail& t) const {
  const auto common = static_cast<unsigned>(-20 - s6.ab);
  t.c_shift         = static_cast<unsigned>(t.ec - s6.ac);
  check(common <= 26 && t.c_shift <= 52, "UE4M3 公共移位越界");
  out.base.fill(s6.ab);
  const unsigned c = s6.c_first ? 0 : 4;
  out.base[c] = out.base[c + 1] = s6.ac;
  for (unsigned j = 0; j < 4; ++j) {
    const auto&    p     = s6.rows[j];
    const unsigned word  = (p.sum + p.carry) & 0xfffff;
    const int      value = static_cast<int>(word ^ 0x80000) - 0x80000;
    const unsigned shift = common + p.shift;
    check(value >= -518400 && value <= 518400 && shift <= 54, "UE4M3 乘积或移位越界");
    out.fine[j]   = value * (1 << (shift & 7));
    out.coarse[j] = shift & ~7u;
  }
}
}
