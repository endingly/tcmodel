#include "dp_stage.hpp"

#include <array>
#include <bit>
#include <cstdint>

namespace tcmodel::dp_detail {
namespace {
// 与 rtl/experiment/reference/simpled72.sv 一致。每列优先消耗旧位，
// 同层进位只占下一列的高度，不再参与本层压缩。0 号线恒为零。
struct Dadda {
  struct Column {
    std::array<unsigned, 11> wire{};
    unsigned                 n{};
    constexpr void push(unsigned id) { wire[n++] = id; }
  };
  std::array<std::array<unsigned, 3>, 90> cells{};
  std::array<Column, 21>                  columns{};
  static constexpr unsigned               first = 122;
  consteval Dadda() {
    for (unsigned i = 0; i < 11; ++i)
      for (unsigned j = 0; j < 11; ++j)
        columns[i + j].push(1 + 11 * i + j);
    unsigned n = 0;
    for (unsigned limit : {9, 6, 4, 3, 2}) {
      std::array<Column, 21> next{};
      for (unsigned i = 0; i < 21; ++i) {
        auto&    col  = columns[i];
        unsigned used = 0;
        while (col.n - used + next[i].n > limit) {
          const bool full = col.n - used + next[i].n > limit + 1;
          cells[n]        = {col.wire[used], col.wire[used + 1], full ? col.wire[used + 2] : 0U};
          used += full ? 3 : 2;
          next[i].push(first + 2 * n);
          next[i + 1].push(first + 2 * n + 1);
          ++n;
        }
        Column result;
        for (; used < col.n; ++used)
          result.push(col.wire[used]);
        for (unsigned j = 0; j < next[i].n; ++j)
          result.push(next[i].wire[j]);
        next[i] = result;
      }
      columns = next;
    }
  }
};
constexpr Dadda         dadda;
constexpr WideWord      mask84{~std::uint64_t{}, 0xfffff};
constexpr std::uint64_t lane_mask = (1U << 21) - 1;

WideWord operator^(WideWord a, WideWord b) {
  return {a.low ^ b.low, a.high ^ b.high};
}
WideWord operator&(WideWord a, WideWord b) {
  return {a.low & b.low, a.high & b.high};
}
WideWord select(WideWord sel, WideWord a, WideWord b) {
  return b ^ ((a ^ b) & sel);
}
WideWord shift_carry(WideWord x, WideWord mask) {
  return {x.low << 1, ((x.high << 1) | static_cast<unsigned>(x.low >> 63)) & mask.high};
}

// 固定 84 列切点。h31_l32 处理 [0,31] 和 [53,83]，h15_l24 处理 [0,23] 和 [69,83]。
WideWord early_columns(CsaLayout layout) {
  return layout == CsaLayout::h31_l32 ? WideWord{0xffe00000ffffffffULL, 0xfffff}
                                      : WideWord{0xffffff, 0xfffe0};
}

// 对应 2+2+2 位译码。末级反相路由和 XNOR 的极性在功能上抵消。
WideWord route(std::uint64_t row, unsigned code) {
  const auto fine   = (row << (code & 3)) << (code & 12);
  const auto coarse = code & 48;
  return {fine << coarse, coarse ? static_cast<unsigned>(fine >> (64 - coarse)) : 0U};
}
}

void multiply_dual(Register& v) {
  // 每个字节的 bit i 是 lane i 的一根线，八路并行执行同一份 Dadda 接线。
  std::array<std::uint8_t, 11> a{}, b{};
  for (unsigned i = 0; i < v.request.active_lanes; ++i) {
    const auto x = v.request.a[i], y = v.request.b[i];
    const auto left = decode_fp16(x), right = decode_fp16(y);
    const bool special = ((x & 0x7c00) == 0x7c00 || (y & 0x7c00) == 0x7c00);
    unsigned   code;
    if (special) {
      code = multiply_fp16(x, y).classification == FloatClass::nan ? 63 : 62;
    } else {
      code = static_cast<unsigned>(left.exponent + right.exponent + 48);
      for (unsigned j = 0; j < 11; ++j) {
        a[j] |= static_cast<std::uint8_t>(((left.significand >> j) & 1U) << i);
        b[j] |= static_cast<std::uint8_t>(((right.significand >> j) & 1U) << i);
      }
    }
    // U[20:0], V[41:21], 低两位独热码、高四位移位码、符号。62/63 复用无效移位码。
    v.values[i] = (std::uint64_t{1} << (42 + (code & 3))) | (std::uint64_t{code >> 2} << 46) |
                  (std::uint64_t{left.sign != right.sign} << 50);
  }
  std::array<std::uint8_t, Dadda::first + 2 * dadda.cells.size()> wires{};
  for (unsigned i = 0; i < 11; ++i)
    for (unsigned j = 0; j < 11; ++j)
      wires[1 + 11 * i + j] = a[i] & b[j];
  unsigned dst = Dadda::first;
  for (auto [x, y, z] : dadda.cells) {
    const auto p = wires[x] ^ wires[y];
    wires[dst++] = static_cast<std::uint8_t>(p ^ wires[z]);
    wires[dst++] = static_cast<std::uint8_t>((wires[x] & wires[y]) | (p & wires[z]));
  }
  for (unsigned j = 0; j < 21; ++j) {
    const auto& col = dadda.columns[j].wire;
    const auto  u = wires[col[0]], w = wires[col[1]];
    for (unsigned i = 0; i < v.request.active_lanes; ++i)
      v.values[i] |= (std::uint64_t{u >> i & 1U} << j) | (std::uint64_t{w >> i & 1U} << (21 + j));
  }
}

void align_dual(Register& v, CsaLayout layout) {
  std::array<WideWord, 16> rows{};
  unsigned                 correction = 0;
  v.exponent                          = -48;
  v.pair.all_neg_zero                 = true;
  for (unsigned i = 0; i < v.request.active_lanes; ++i) {
    const auto word = v.values[i];
    const auto u = word & lane_mask, w = (word >> 21) & lane_mask;
    const auto code = static_cast<unsigned>((word >> 46) & 15) * 4U +
                      static_cast<unsigned>(std::countr_zero((word >> 42) & 15));
    const bool neg = (word >> 50) != 0;
    v.pair.nan |= code == 63;
    v.pair.pos_inf |= code == 62 && !neg;
    v.pair.neg_inf |= code == 62 && neg;
    v.pair.all_neg_zero &= !u && !w && neg && code <= 58;
    if (code > 58)
      continue;
    const auto sign = neg ? mask84 : WideWord{};
    correction += neg ? 2U : 0U;
    rows[2 * i] = route(u, code) ^ sign;
    // 每三行中的完整一对共享移位与符号。P=U XOR V 可以提前到对阶前。
    const bool fused = i == 0 || i == 2 || i == 3 || i == 5 || i == 6;
    rows[2 * i + 1]  = fused ? route(u ^ w, code) : route(w, code) ^ sign;
  }
  for (unsigned g = 0; g < 5; ++g) {
    const auto i = 3 * g;
    const auto x = rows[i + g % 2], p = rows[i + g % 2 + 1], t = rows[i + (g % 2 ? 0 : 2)];
    rows[2 * g]     = p ^ t;
    rows[2 * g + 1] = shift_carry(select(p, t, x), mask84);
  }
  rows[10]         = rows[15];
  const auto early = early_columns(layout);
  // 切点前仅压缩早列。第二行暂存同列进位，跨区移位在 S3 统一接线。
  for (unsigned i = 0; i < 9; i += 3) {
    const auto x = rows[i], y = rows[i + 1], z = rows[i + 2], p = x ^ y;
    rows[i]     = select(early, p ^ z, x);
    rows[i + 1] = select(early, select(p, z, x), y);
    rows[i + 2] = z & (mask84 ^ early);
  }
  for (unsigned i = 0; i < 11; ++i) {
    v.values[i] = rows[i].low;
    v.upper[i]  = rows[i].high;
  }
  v.values[11] = correction;
  v.mask       = 0xfff;
}

void compress_dual(Register& v, CsaLayout layout, WideWord mask) {
  std::array<WideWord, 11> rows{};
  // S2 的原始两行最高数据位为 78；前两层之后 bit83 已是稳定的重复列。
  // 在进入剩余压缩前恢复 87 位，不能对最终 84 位 Sum / Carry 分别扩展。
  for (unsigned i = 0; i < 11; ++i) {
    auto hi = v.upper[i];
    if (hi & (1U << 19))
      hi |= mask.high & ~mask84.high;
    rows[i] = {v.values[i], hi};
  }
  auto early = early_columns(layout);
  early.high |= mask.high & ~mask84.high;
  for (unsigned g = 0; g < 3; ++g) {
    const auto x = rows[3 * g], y = rows[3 * g + 1], z = rows[3 * g + 2], p = x ^ y;
    rows[2 * g]     = select(early, x, p ^ z);
    rows[2 * g + 1] = shift_carry(select(early, y, select(p, z, x)), mask);
  }
  rows[6] = rows[9];
  rows[7] = rows[10];
  // 保留 robust_3 前的原始分组顺序。每次输出的进位仅左移一次。
  auto reduce = [mask](WideWord x, WideWord y, WideWord z) {
    const auto p = x ^ y;
    return std::array<WideWord, 2>{p ^ z, shift_carry(select(p, z, x), mask)};
  };
  const auto a    = reduce(rows[1], rows[3], rows[0]);
  const auto b    = reduce(rows[5], rows[6], rows[2]);
  const auto c    = reduce(rows[7], rows[4], {v.values[11], 0});
  const auto d    = reduce(a[0], b[0], c[0]);
  const auto e    = reduce(a[1], b[1], c[1]);
  const auto f    = reduce(e[0], e[1], d[1]);
  const auto pair = reduce(f[1], d[0], f[0]);
  v.pair.sum      = pair[0];
  v.pair.carry    = pair[1];
  v.values.fill(0);
  v.upper.fill(0);
  v.mask = 3;
}
}  // namespace tcmodel::dp_detail
