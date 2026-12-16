#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <tcmodel/cmodel/fp16_pipeline.hpp>
#include <variant>
#include <vector>
#include "deferred_cpa.hpp"
#include "dp16_lza.hpp"
#include "dp_stage.hpp"

// 单流水共享数据通路。封闭作业逐块驻留，内部 K16 步没有外部观察者。
namespace tcmodel::resident {
constexpr unsigned lanes = 8;
using Line               = std::array<Fp32Bits, lanes>;
using Vector             = std::array<Fp16Bits, 16>;
static_assert(sizeof(Line) == 32 && sizeof(Vector) == 32);

struct Tile {
  unsigned m = 16, n = 8;
  unsigned batches() const { return m * n / lanes; }
  unsigned words() const { return (m + n) * 8; }
  unsigned row(unsigned batch) const { return batch % batches() / (n / 2) * 4; }
  unsigned column(unsigned batch) const { return batch % (n / 2) * 2; }
  unsigned index(unsigned batch, unsigned lane) const {
    return (row(batch) + lane / 2) * n + column(batch) + lane % 2;
  }
};

struct Panel {
  Tile                tile;
  std::vector<Vector> data;
  explicit Panel(Tile t, bool separate_a) : tile(t), data(separate_a ? t.n : t.m + t.n) {}
};

inline void check(bool condition, const char* message) {
  if (!condition)
    throw std::logic_error(message);
}

struct Result {
  unsigned batch;
  Line     d;
};

// 每行 256 bit 1R1W。version 为该行下一次可供给的 K 步。
struct Accumulator {
  std::vector<Line>                    data;
  std::vector<std::optional<unsigned>> version;
  const unsigned                       batches;
  explicit Accumulator(unsigned size) : data(size), version(size), batches(size) {}
  std::optional<unsigned> read_row, written_row;
  void begin_cycle() {
    read_row.reset();
    written_row.reset();
  }
  bool ready(unsigned batch) const { return version[batch % batches] == batch / batches; }
  Line read(unsigned batch) {
    const auto row = batch % batches;
    check(!read_row && written_row != row && ready(batch), "累加器读口冲突或版本错误");
    read_row = row;
    version[row].reset();
    return data[row];
  }
  void write(unsigned batch, const Line& value) {
    const auto row = batch % batches;
    check(!written_row && read_row != row && !version[row], "累加器写口冲突或覆盖未读版本");
    written_row  = row;
    data[row]    = value;
    version[row] = batch / batches;
  }
};

class Array {
  using Group = std::array<dp_detail::Register, lanes>;
  struct Input {
    std::array<Vector, 4> a;
    std::array<Vector, 2> b;
  } input{};
  struct Roots {
    unsigned                       batch;
    std::array<PartialBits, lanes> values;
  };
  // S0 锁存六个向量，S1～S3 由所有切分共用。
  std::array<Group, 3>                   dp{};
  std::array<std::optional<unsigned>, 4> tags{};
  std::optional<Roots>                   roots;
  std::optional<Line>                    operands;
  std::array<std::optional<Result>, 2>   add{};

  struct Joint {
    std::array<PredictedSum, lanes> sums{};
    std::optional<unsigned>         batch;
    void advance(const Group& six, std::optional<unsigned> id, std::optional<Roots>& out) {
      if (batch) {
        out = Roots{*batch, {}};
        for (unsigned i = 0; i < lanes; ++i)
          out->values[i] = correct_and_round(sums[i]);
      }
      batch = id;
      if (id)
        for (unsigned i = 0; i < lanes; ++i)
          sums[i] = compress_and_predict(six[i]);
    }
  };

  // 保留原 S4 边界和最终化流水。旧实验的六拍仅合并最终化，不等价于方案 C。
  struct Legacy {
    std::optional<unsigned>              batch;
    std::array<CarrySavePair, lanes>     s4{};
    std::array<detail::Finalizer, lanes> finalizers;
    explicit Legacy(unsigned depth) {
      for (auto& f : finalizers)
        f.reset(depth == 8 ? 3 : 2, 85);
    }
    void advance(const Group& six, std::optional<unsigned> id, unsigned depth,
                 std::optional<Roots>& out) {
      for (unsigned i = 0; i < lanes; ++i) {
        auto& f = finalizers[i];
        f.advance();
        if (batch) {
          MmaWork w{};
          w.context.tree_size = 1;
          w.index             = *batch;
          f.issue(w, s4[i]);
          if (depth == 6)
            f.advance();
        }
        if (f.result) {
          const auto index = static_cast<unsigned>(f.result->work.index);
          if (!i)
            out = Roots{index, {}};
          check(out && out->batch == index, "最终化批次错位");
          out->values[i] = f.result->value;
          f.result.reset();
        } else
          check(!out, "最终化丢失一路");
        if (id) {
          auto v = six[i];
          dp_detail::execute_dp16(v, {dp_detail::Unit::reduce, 1});
          s4[i] = v.pair;
        }
      }
      batch = id;
    }
  };
  std::variant<Joint, Legacy>      tail;
  unsigned                         dot_stages;
  static constexpr dp_detail::Step stages[] = {{dp_detail::Unit::multiply},
                                               {dp_detail::Unit::align},
                                               {dp_detail::Unit::reduce, 0}};

  void advance_dot(const Panel* panel, unsigned batch, bool hold_a, const Vector* a) {
    using namespace dp_detail;
    roots.reset();
    if (dot_stages != 1) {
      if (auto* joint = std::get_if<Joint>(&tail))
        joint->advance(dp[2], tags[3], roots);
      else
        std::get<Legacy>(tail).advance(dp[2], tags[3], dot_stages, roots);

      for (unsigned s = 3; s > 0; --s) {
        tags[s] = tags[s - 1];
        if (!tags[s])
          continue;
        for (unsigned i = 0; i < lanes; ++i) {
          auto& v = dp[s - 1][i];
          if (s == 1) {
            v         = {};
            v.request = {input.a[i / 2], input.b[i % 2], 16, *tags[s]};
          } else
            v = dp[s - 2][i];
          execute_dp16(v, stages[s - 1]);
        }
      }
    }
    tags[0].reset();
    if (!panel)
      return;
    if (!hold_a || panel->tile.column(batch) == 0)
      std::copy_n(a, 4, input.a.begin());
    const auto b = panel->data.size() - panel->tile.n + panel->tile.column(batch);
    std::copy_n(panel->data.data() + b, 2, input.b.begin());
    if (dot_stages != 1) {
      tags[0] = batch;
      return;
    }
    // 原单拍理想上界，不插入 S4 或最终化寄存器。
    roots = Roots{batch, {}};
    for (unsigned i = 0; i < lanes; ++i) {
      Register v{};
      v.request = {input.a[i / 2], input.b[i % 2], 16, batch};
      for (const auto& stage : stages)
        execute_dp16(v, stage);
      execute_dp16(v, {Unit::reduce, 1});
      detail::Finalizer f;
      f.reset(2, 85);
      MmaWork w{};
      w.context.tree_size = 1;
      f.issue(w, v.pair);
      f.advance();
      roots->values[i] = f.result->value;
    }
  }

 public:
  // 数字参数沿用历史实验的切分；正式入口按结构选择。
  explicit Array(unsigned depth = 8) : tail(std::in_place_type<Legacy>, depth), dot_stages(depth) {
    check(depth == 8 || depth == 7 || depth == 6 || depth == 1, "无法识别点积级数");
  }
  explicit Array(Fp16Finalization mode) : tail(Joint{}), dot_stages(6) {
    if (mode == Fp16Finalization::baseline) {
      tail.emplace<Legacy>(8);
      dot_stages = 8;
    } else
      check(mode == Fp16Finalization::cpa_lza, "未知的最终化配置");
  }
  unsigned latency() const { return dot_stages + 2; }

  std::optional<Result> tick(const Panel* panel, unsigned batch, bool overwrite, Accumulator& acc,
                             bool hold_a, const Vector* a) {
    auto out = add[1];
    add[1]   = add[0];
    add[0].reset();
    if (roots) {
      check(operands.has_value() == (!overwrite || roots->batch >= acc.batches), "C 有效位错位");
      add[0] = Result{roots->batch, {}};
      for (unsigned i = 0; i < lanes; ++i)
        add[0]->d[i] = finish_partial(roots->values[i],
                                      operands ? std::optional{(*operands)[i]} : std::nullopt, 4);
    }
    operands.reset();
    advance_dot(panel, batch, hold_a, a);
    // 与根值锁存同拍读取本地行，下一拍进入加法。
    if (roots && (!overwrite || roots->batch >= acc.batches))
      operands = acc.read(roots->batch);
    return out;
  }
};
}
