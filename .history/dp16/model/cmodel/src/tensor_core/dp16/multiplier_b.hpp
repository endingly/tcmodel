#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace tcmodel::dp_detail::multiplier_b {

// 一个位置的 S1 组合网表。每根线的 64 位并行模拟 64 组独立数据。
using Bits    = std::uint64_t;
using Wire    = unsigned;
using Column  = std::vector<Wire>;
using Columns = std::vector<Column>;
enum class Mode { wide, bytes, nibbles, pairs };
enum class Layout { flat, bit, group, fork, core, barrel };
enum class Select { input, column, output };

struct Cost {
  unsigned                pp{}, fa{}, ha{};
  std::array<unsigned, 3> mux{}, mask{};
  unsigned                levels{}, depth{};
};

struct Pair {
  unsigned u{}, v{};
};
using Products = std::array<Pair, 4>;
using Batch    = std::array<unsigned, 64>;

struct S1 {
  Mode              mode;
  std::uint64_t     tag;
  std::vector<Bits> data;
};

class Multiplier {
  friend struct ShiftProbe;
  enum class Op { pp, mux, sum, carry };
  // 0 是常量零，1..16 与 17..32 是解包后的幅值位。
  struct Gate {
    Op       op;
    Wire     x, y, z;
    unsigned select;
  };
  struct Path {
    unsigned counters{}, depth{};
  };
  struct Tap {
    unsigned index, result, row, bit;
  };
  std::vector<Gate>               gates;
  std::vector<Path>               paths = std::vector<Path>(33);
  std::vector<Bits>               values;
  std::array<std::vector<Tap>, 4> taps;
  Column                          output;
  Cost                            stats;

  Wire gate(Op op, Wire x, Wire y, Wire z = 0, unsigned select = 0) {
    const auto a = paths[x], b = paths[y], c = paths[z];
    const auto id = static_cast<Wire>(paths.size());
    paths.push_back({std::max({a.counters, b.counters, c.counters}) +
                         unsigned(op == Op::sum || op == Op::carry),
                     1 + std::max({a.depth, b.depth, c.depth})});
    gates.push_back({op, x, y, z, select});
    return id;
  }
  // select 是四种模式的真值表。模式译码及控制树不计入数据路径。
  Wire choose(Select where, unsigned select, Wire yes, Wire no) {
    if (yes == no)
      return yes;
    ++(yes && no ? stats.mux : stats.mask)[static_cast<unsigned>(where)];
    return gate(Op::mux, yes, no, 0, select);
  }

  static void append(Columns& dest, const Columns& src, unsigned offset = 0) {
    dest.resize(std::max(dest.size(), src.size() + offset));
    for (unsigned i = 0; i < src.size(); ++i)
      dest[i + offset].insert(dest[i + offset].end(), src[i].begin(), src[i].end());
  }

  // 沿用主线 Dadda 的旧位优先规则。同层新进位只占高度，下一层才能再次使用。
  Columns reduce(Columns cols) {
    unsigned height = 0;
    for (const auto& col : cols)
      height = std::max(height, unsigned(col.size()));
    unsigned              limit = 2;
    std::vector<unsigned> limits;
    while (limit < height) {
      limits.push_back(limit);
      limit = limit * 3 / 2;
    }
    for (auto it = limits.rbegin(); it != limits.rend(); ++it) {
      Columns next(cols.size() + 1);
      for (unsigned i = 0; i < cols.size(); ++i) {
        auto&    col  = cols[i];
        unsigned used = 0;
        while (col.size() - used + next[i].size() > *it) {
          const bool full = col.size() - used + next[i].size() > *it + 1;
          const Wire x = col.at(used++), y = col.at(used++), z = full ? col.at(used++) : 0;
          ++(full ? stats.fa : stats.ha);
          next[i].push_back(gate(Op::sum, x, y, z));
          next[i + 1].push_back(gate(Op::carry, x, y, z));
        }
        next[i].insert(next[i].begin(), col.begin() + used, col.end());
      }
      if (next.back().empty())
        next.pop_back();
      cols = std::move(next);
    }
    for (const auto& col : cols)
      if (col.size() > 2)
        throw std::logic_error("Dadda height");
    return cols;
  }

  // 一层选择。两行分别左移，空位补零，不传播进位。
  Columns shift_mux(const Columns& base, const Columns& shifted, unsigned offset,
                    unsigned control) {
    Columns      result(std::max(base.size(), shifted.size() + offset));
    const Column empty;
    for (unsigned k = 0; k < result.size(); ++k) {
      const auto& x = k < base.size() ? base[k] : empty;
      const auto& y = k >= offset && k - offset < shifted.size() ? shifted[k - offset] : empty;
      for (unsigned j = 0; j < std::max(x.size(), y.size()); ++j)
        result[k].push_back(
            choose(Select::column, control, j < y.size() ? y[j] : 0, j < x.size() ? x[j] : 0));
    }
    return result;
  }

  Columns offset4(const Columns& half, bool barrel) {
    if (!barrel)
      return shift_mux(half, half, 4, 2);
    // 额外两位只用于独立移位器实验。字节模式直接取原 H<<4。
    auto low = shift_mux(half, half, 1, 16);
    low      = shift_mux(low, low, 2, 32);
    return shift_mux(low, half, 4, 2);
  }

  // 各格式按结果、列、行紧排。未用尾位无观察者，无须清零。
  Column pack(Mode mode, const std::vector<Columns>& results) {
    Column data;
    for (unsigned lane = 0; lane < results.size(); ++lane) {
      const auto& cols = results[lane];
      for (unsigned k = 0; k < cols.size(); ++k)
        for (unsigned r = 0; r < cols[k].size(); ++r) {
          taps[unsigned(mode)].push_back({unsigned(data.size()), lane, r, k});
          data.push_back(cols[k][r]);
        }
    }
    return data;
  }
  Column merge(unsigned flag, Column a, const Column& b) {
    for (unsigned i = 0; i < b.size(); ++i) {
      if (i >= a.size())
        a.push_back(b[i]);
      else
        a[i] = choose(Select::output, flag, a[i], b[i]);
    }
    return a;
  }

 public:
  explicit Multiplier(Layout layout) {
    Columns              core(15), lo(11), hi(11), corner(5), full(21);
    std::vector<Columns> nibble(2, Columns(7)), pairs(4, Columns(3));
    auto                 pp = [&](Wire x, Wire y) {
      ++stats.pp;
      return gate(Op::pp, x, y);
    };
    // 8×8 核心。FP8 与 FP4 从对角小块分接，不把交叉项送入窄结果。
    for (unsigned i = 0; i < 8; ++i)
      for (unsigned j = 0; j < 8; ++j) {
        const Wire w = pp(1 + i, 17 + j);
        core[i + j].push_back(w);
        full[i + j].push_back(w);
        if (i / 4 == j / 4)
          nibble[i / 4][i % 4 + j % 4].push_back(w);
        if (i / 2 == j / 2)
          pairs[i / 2][i % 2 + j % 2].push_back(w);
      }
    // 两个 8×4。宽模式分别取 Al×Bh、Bl×Ah，第二组转置接入。
    // INT 模式改接 U×Vlo、U×Vhi。两片共用同一组 U。
    std::array<Wire, 8> left{}, right{};
    for (unsigned i = 0; i < 8; ++i) {
      left[i]  = choose(Select::input, 2, 1 + 8 + i, 1 + i);
      right[i] = choose(Select::input, 2, 1 + 8 + i, 17 + i);
    }
    Columns raw_cross(10);
    for (unsigned j = 0; j < 4; ++j) {
      const Wire b0 = choose(Select::input, 2, 17 + 8 + j, j < 3 ? 17 + 8 + j : 0);
      const Wire b1 = choose(Select::input, 2, 17 + 12 + j, j < 3 ? 1 + 8 + j : 0);
      for (unsigned i = 0; i < 8; ++i) {
        auto p = pp(left[i], b0), q = pp(right[i], b1);
        lo[i + j].push_back(p);
        hi[i + j].push_back(q);
        if (j < 3) {
          raw_cross[i + j].push_back(p);
          raw_cross[i + j].push_back(q);
        }
      }
    }
    for (unsigned i = 0; i < 3; ++i)
      for (unsigned j = 0; j < 3; ++j)
        corner[i + j].push_back(pp(9 + i, 25 + j));
    auto    first = reduce(core);
    Columns wide, second;
    if (layout == Layout::flat || layout == Layout::core) {
      if (layout == Layout::core)
        full = first;
      append(full, raw_cross, 8);
      append(full, corner, 16);
      wide = reduce(full);
      append(lo, hi, 4);
      second = reduce(lo);
    } else {
      if (layout != Layout::bit) {
        lo = reduce(lo);
        hi = reduce(hi);
      }
      wide = first;
      if (layout == Layout::fork) {
        append(wide, lo, 8);
        append(wide, hi, 8);
        append(lo, hi, 4);
        second = reduce(lo);
      } else {
        append(lo, offset4(hi, layout == Layout::barrel));
        second = reduce(lo);
        // 宽模式 2×255×7 < 2^12。双行无符号，列 12 以上必为零。
        auto cross = second;
        cross.resize(12);
        append(wide, cross, 8);
      }
      append(wide, corner, 16);
      wide = reduce(wide);
    }
    for (auto& n : nibble)
      n = reduce(n);
    auto large = merge(1, pack(Mode::wide, {wide}), pack(Mode::bytes, {first, second}));
    auto small = merge(4, pack(Mode::nibbles, nibble), pack(Mode::pairs, pairs));
    output     = merge(3, large, small);
    for (auto w : output) {
      stats.depth  = std::max(stats.depth, paths[w].depth);
      stats.levels = std::max(stats.levels, paths[w].counters);
    }
    values.resize(paths.size());
  }
  const Cost& cost() const { return stats; }
  unsigned bits(Mode m) const { return taps[unsigned(m)].size(); }
  unsigned width() const { return output.size(); }

  S1 run(Mode mode, const Batch& a, const Batch& b, std::uint64_t tag = 0) {
    for (unsigned k = 0; k < 16; ++k) {
      Bits x = 0, y = 0;
      for (unsigned r = 0; r < 64; ++r) {
        x |= Bits((a[r] >> k) & 1) << r;
        y |= Bits((b[r] >> k) & 1) << r;
      }
      values[1 + k]  = x;
      values[17 + k] = y;
    }
    evaluate(1u << unsigned(mode));
    S1 result{mode, tag, {}};
    for (auto wire : output)
      result.data.push_back(values[wire]);
    return result;
  }

 private:
  void evaluate(unsigned controls) {
    unsigned dst = 33;
    for (auto [op, i, j, k, sel] : gates) {
      const auto x = values[i], y = values[j], z = values[k];
      switch (op) {
        case Op::pp:
          values[dst++] = x & y;
          break;
        case Op::mux:
          values[dst++] = (sel & controls) ? x : y;
          break;
        case Op::sum:
          values[dst++] = x ^ y ^ z;
          break;
        case Op::carry:
          values[dst++] = (x & y) | ((x ^ y) & z);
          break;
      }
    }
  }

 public:
  std::array<Products, 64> unpack(const S1& reg) const {
    std::array<Products, 64> batch{};
    for (auto [index, lane, row, bit] : taps[unsigned(reg.mode)]) {
      const Bits value = reg.data.at(index);
      for (unsigned r = 0; r < 64; ++r) {
        auto& p = batch[r][lane];
        (row ? p.v : p.u) |= unsigned((value >> r) & 1) << bit;
      }
    }
    return batch;
  }
};

// 独立一拍探针，仅在预约成功后推进，气泡不会重发旧标签。
struct Input {
  Mode          mode;
  Batch         a, b;
  std::uint64_t tag;
};
class Stage {
  Multiplier        net;
  std::optional<S1> reg;

 public:
  explicit Stage(Layout layout) : net(layout) {}
  std::optional<S1> tick(const Input* in, bool reset = false) {
    if (reset) {
      reg.reset();
      return {};
    }
    auto prev = std::move(reg);
    if (in)
      reg = net.run(in->mode, in->a, in->b, in->tag);
    else
      reg.reset();
    return prev;
  }
};
}  // namespace tcmodel::dp_detail::multiplier_b
