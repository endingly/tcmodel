#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <span>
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

inline void check(bool condition, const char* message) {
  if (!condition)
    throw std::logic_error(message);
}

struct Result {
  unsigned batch;
  Line     d;
};

using DotGroup = std::array<dp_detail::Register, lanes>;
using RootLine = std::array<PartialBits, lanes>;
// 每沿只译出一次使能，批号不下发到各路乘加器。
template <unsigned N>
struct ArrayControl {
  std::array<bool, N> enable;
  bool                read_c, add_c;
  ArrayControl(std::span<const std::optional<unsigned>> ids, unsigned skip) {
    check(ids.size() == N, "算术级数错误");
    for (unsigned i = 0; i < N; ++i)
      enable[i] = ids[i].has_value();
    read_c = ids[N - 4] && *ids[N - 4] >= skip;
    add_c  = ids[N - 3] && *ids[N - 3] >= skip;
  }
};

struct JointTail {
  static constexpr unsigned       latency = 8;
  std::array<PredictedSum, lanes> sums{};
  void advance(const DotGroup& six, const std::array<bool, latency>& enable, RootLine& out) {
    if (enable[4])
      for (unsigned i = 0; i < lanes; ++i)
        out[i] = correct_and_round(sums[i]);
    if (enable[3])
      for (unsigned i = 0; i < lanes; ++i)
        sums[i] = compress_and_predict(six[i]);
  }
};

// 十拍逐拍保留 S4、CPA、规格化及根舍入。
struct BaselineTail {
  static constexpr unsigned        latency = 10;
  std::array<CarrySavePair, lanes> s4{};
  struct Sum {
    WideWord      value;
    CarrySavePair flags;
  };
  std::array<Sum, lanes>            sums{};
  std::array<WideNormalized, lanes> norms{};
  void advance(const DotGroup& six, const std::array<bool, latency>& enable, RootLine& out) {
    const auto id = enable[3], pair_id = enable[4], sum_id = enable[5], norm_id = enable[6];
    for (unsigned i = 0; i < lanes; ++i) {
      if (norm_id)
        out[i] = pack_csa87(norms[i]);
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
  }
};

// 一条流水只保存算术数据。沿前批号和有效位由调用者提供，气泡不改写对应级。
template <typename Tail>
class ArrayData {
  std::array<Vector, 4>            a_hold{};
  std::array<Vector, 2>            b_hold{};
  std::array<DotGroup, 3>          dp{};
  Tail                             tail{};
  RootLine                         roots{};
  Line                             operands{};
  std::array<Line, 2>              add{};
  static constexpr dp_detail::Step stages[] = {{dp_detail::Unit::multiply},
                                               {dp_detail::Unit::align},
                                               {dp_detail::Unit::reduce, 0}};

 public:
  static constexpr unsigned latency = Tail::latency;
  void tick(const Vector* a, const Vector* b, const ArrayControl<latency>& control, const Line* c,
            Line* d) {
    using namespace dp_detail;
    const auto& enable = control.enable;
    check(enable.back() == (d != nullptr) && control.read_c == (c != nullptr), "C/D 使能错位");
    // 从末级向前推进，全部读取沿前数据。
    if (d)
      *d = add[1];
    if (enable[latency - 2])
      add[1] = add[0];
    if (enable[latency - 3])
      for (unsigned i = 0; i < lanes; ++i)
        add[0][i] =
            finish_partial(roots[i], control.add_c ? std::optional{operands[i]} : std::nullopt);
    if (c)
      operands = *c;
    tail.advance(dp[2], enable, roots);
    for (unsigned s = 3; s > 0; --s) {
      if (!enable[s - 1])
        continue;
      for (unsigned i = 0; i < lanes; ++i) {
        auto& v = dp[s - 1][i];
        if (s == 1) {
          v         = {};
          v.request = {a_hold[i / 2], b_hold[i % 2], 16};
        } else
          v = dp[s - 2][i];
        execute_dp16(v, stages[s - 1]);
      }
    }
    if (!b)
      return;
    if (a)
      std::copy_n(a, 4, a_hold.begin());
    std::copy_n(b, 2, b_hold.begin());
  }
};

// 仅独立单流水入口自带批号延迟线。SM 直接驱动所选切分的 ArrayData。
class Array {
  using Fast = ArrayData<JointTail>;
  using Long = ArrayData<BaselineTail>;
  std::variant<Fast, Long>                           data;
  std::array<std::optional<unsigned>, Long::latency> tags{};

 public:
  explicit Array(Fp16Finalization mode) {
    if (mode == Fp16Finalization::baseline)
      data.emplace<Long>();
    else
      check(mode == Fp16Finalization::cpa_lza, "未知最终化路径");
  }
  unsigned latency() const {
    return std::holds_alternative<Fast>(data) ? Fast::latency : Long::latency;
  }

  template <typename CSource>
  std::optional<Result> tick_vectors(const Vector* a, const Vector* b, unsigned batch,
                                     bool overwrite, CSource& acc) {
    const auto          n    = latency();
    const unsigned      skip = overwrite ? acc.batches : 0;
    std::optional<Line> c;
    if (auto id = tags[n - 4]; id && *id >= skip)
      c = acc.read(*id);
    std::optional<Result> out;
    if (auto id = tags[n - 1])
      out = Result{*id, {}};
    std::visit(
        [&](auto& pipe) {
          pipe.tick(a, b, {std::span(tags).first(n), skip}, c ? &*c : nullptr,
                    out ? &out->d : nullptr);
        },
        data);
    std::move_backward(tags.begin(), tags.begin() + n - 1, tags.begin() + n);
    tags[0] = b ? std::optional{batch} : std::nullopt;
    return out;
  }
};
}
