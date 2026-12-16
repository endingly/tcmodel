#include "dp_stage.hpp"

#include <array>
#include <bit>
#include <cstdint>

namespace tcmodel::dp_detail {
namespace {
// 与 .history/deprecated/rtl/experiment/reference/simpled72.sv 一致。每列优先消耗旧位，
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
constexpr Dadda dadda;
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
}
