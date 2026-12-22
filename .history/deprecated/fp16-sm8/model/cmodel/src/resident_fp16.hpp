#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <tcmodel/cmodel/fp16_pipeline.hpp>
#include <variant>
#include <vector>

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
  explicit Panel(Tile t) : tile(t), data(t.m + t.n) {}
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

  // 十拍对照逐拍保留 S4、CPA、规格化及根舍入。每批只传一个公共批次号。
  struct Baseline {
    std::array<CarrySavePair, lanes> s4{};
    struct Sum {
      WideWord      value;
      CarrySavePair flags;
    };
    std::array<Sum, lanes>            sums{};
    std::array<WideNormalized, lanes> norms{};
    std::optional<unsigned>           pair_id, sum_id, norm_id;
    void advance(const Group& six, std::optional<unsigned> id, std::optional<Roots>& out) {
      if (norm_id)
        out = Roots{*norm_id, {}};
      for (unsigned i = 0; i < lanes; ++i) {
        if (norm_id)
          out->values[i] = pack_csa87(norms[i]);
        if (sum_id)
          norms[i] = normalize_csa87(sums[i].value, sums[i].flags);
        if (pair_id) {
          auto value = cpa87(s4[i]);
          value.high &= mask_hi85;
          if (value.high & 0x100000U)
            value.high |= 0x600000U;
          const auto& p = s4[i];
          sums[i]       = {value, {{}, {}, p.nan, p.pos_inf, p.neg_inf, p.all_neg_zero}};
        }
        if (id) {
          auto v = six[i];
          dp_detail::execute_dp16(v, {dp_detail::Unit::reduce, 1});
          s4[i] = v.pair;
        }
      }
      norm_id = sum_id;
      sum_id  = pair_id;
      pair_id = id;
    }
  };
  std::variant<Joint, Baseline>    tail;
  static constexpr dp_detail::Step stages[] = {{dp_detail::Unit::multiply},
                                               {dp_detail::Unit::align},
                                               {dp_detail::Unit::reduce, 0}};

  void advance_dot(const Vector* a, const Vector* b, unsigned batch) {
    using namespace dp_detail;
    roots.reset();
    std::visit([&](auto& stage) { stage.advance(dp[2], tags[3], roots); }, tail);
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
    tags[0].reset();
    if (!b)
      return;
    if (a)
      std::copy_n(a, 4, input.a.begin());
    std::copy_n(b, 2, input.b.begin());
    tags[0] = batch;
  }

 public:
  explicit Array(Fp16Finalization mode) : tail(Joint{}) {
    if (mode == Fp16Finalization::baseline)
      tail.emplace<Baseline>();
    else
      check(mode == Fp16Finalization::cpa_lza, "未知最终化路径");
  }
  unsigned latency() const { return std::holds_alternative<Joint>(tail) ? 8 : 10; }

  std::optional<Result> tick(const Panel* panel, unsigned batch, bool overwrite, Accumulator& acc) {
    const auto* a = panel && panel->tile.column(batch) == 0
                        ? panel->data.data() + panel->tile.row(batch)
                        : nullptr;
    const auto* b =
        panel ? panel->data.data() + panel->tile.m + panel->tile.column(batch) : nullptr;
    return tick_vectors(a, b, batch, overwrite, acc);
  }

  // b 为空表示气泡，只有行组首批传入 a，其余列对保持 S0 中的四行。
  template <typename CSource>
  std::optional<Result> tick_vectors(const Vector* a, const Vector* b, unsigned batch,
                                     bool overwrite, CSource& acc) {
    auto out = add[1];
    add[1]   = add[0];
    add[0].reset();
    if (roots) {
      check(operands.has_value() == (!overwrite || roots->batch >= acc.batches), "C 有效位错位");
      add[0] = Result{roots->batch, {}};
      for (unsigned i = 0; i < lanes; ++i)
        add[0]->d[i] = finish_partial(roots->values[i],
                                      operands ? std::optional{(*operands)[i]} : std::nullopt);
    }
    operands.reset();
    advance_dot(a, b, batch);
    // 与根值锁存同拍读取本地行，下一拍进入加法。
    if (roots && (!overwrite || roots->batch >= acc.batches))
      operands = acc.read(roots->batch);
    return out;
  }
};
}
