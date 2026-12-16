#pragma once
#include <algorithm>
#include <optional>
#include <tcmodel/cmodel/mma_types.hpp>

namespace tcmodel::detail {
/// 每个 DP 的独立 1R1W 状态。输入采样后先寄存读快照，再压缩四行，
/// 可选的额外寄存级计入反馈延迟。末组停在最后一级等待 CPA 仲裁。
struct FeedbackBank {
  struct Update {
    MmaWork       work;
    CarrySavePair data;
    bool          last;
    std::size_t   slot;
  };
  std::vector<std::optional<CarrySavePair>> cells;
  // 槽读出后数据在反馈流水中，直至末组 CPA 握手才可把该物理槽另分他用。
  std::vector<bool>                  allocated;
  std::vector<std::optional<Update>> pipe;
  std::optional<CarrySavePair>       snapshot;
  std::optional<std::size_t>         written;

  void reset(std::size_t frames, std::size_t latency) {
    cells.assign(frames, std::nullopt);
    allocated.assign(frames, false);
    pipe.assign(latency, std::nullopt);
    snapshot.reset();
    written.reset();
  }
  void commit() {
    written.reset();
    auto& item = pipe.back();
    if (!item || item->last)
      return;
    written    = item->slot;
    auto& cell = cells[*written];
    if (cell)
      SC_REPORT_FATAL("tcmodel/FeedbackBank", "覆盖尚未读取的部分和");
    cell = item->data;
    item.reset();
  }
  void advance() {
    for (std::size_t j = pipe.size() - 1; j > 0; --j) {
      if (pipe[j] || !pipe[j - 1])
        continue;
      pipe[j] = std::move(pipe[j - 1]);
      pipe[j - 1].reset();
      if (j == 1 && snapshot) {
        pipe[j]->data = merge_csa87(*snapshot, pipe[j]->data);
        snapshot.reset();
      }
    }
  }
  bool issue(const ComputeResult& r, std::size_t group, bool forward, std::size_t frame) {
    auto& cell = cells[frame];
    if (pipe.front() || (group && (!cell || (written == frame && !forward))))
      return false;
    if (allocated[frame] != (group != 0))
      SC_REPORT_FATAL("tcmodel/FeedbackBank", "累加槽所有权错误");
    allocated[frame] = true;
    if (!group && cell)
      SC_REPORT_FATAL("tcmodel/FeedbackBank", "新首组继承了旧帧数据");
    snapshot = cell;
    cell.reset();
    pipe.front() = Update{r.work, r.pair, group + 1 == r.work.context.groups, frame};
    return true;
  }
  std::size_t pending() const {
    return std::count_if(pipe.begin(), pipe.end(), [](const auto& v) { return v.has_value(); });
  }
};

/// 末级先向根表提交，再从后向前移动，最后才允许采入新值。
struct Finalizer {
  struct Flags {
    bool nan, pos, neg, neg_zero;
    CarrySavePair unpack() const { return {{}, {}, nan, pos, neg, neg_zero}; }
  };
  struct Low {
    MmaWork       work;
    std::uint64_t low_with_carry, high_a, high_b;
    Flags         flags;
  };
  struct Sum {
    MmaWork  work;
    WideWord bits;
    Flags    flags;
  };
  struct Norm {
    MmaWork        work;
    WideNormalized data;
  };
  std::size_t                  stages{3};
  unsigned                     bits{87};
  std::optional<Low>           low;
  std::optional<Sum>           sum;
  std::optional<Norm>          normalized;
  std::optional<ComputeResult> result;

  void reset(std::size_t depth, unsigned width) {
    stages = depth;
    bits   = width;
    low.reset();
    sum.reset();
    normalized.reset();
    result.reset();
  }
  bool ready() const { return stages == 4 ? !low : !sum; }
  std::size_t pending() const {
    return low.has_value() + sum.has_value() + normalized.has_value() + result.has_value();
  }
  WideNormalized normalize() const {
    auto merged = sum->bits;
    // 仅对完整的 85 位和进行符号扩展，不能分别扩展两条 CSA 行。
    if (bits == 85 && (merged.high & 0x100000U))
      merged.high |= 0x600000U;
    return normalize_csa87(merged, sum->flags.unpack());
  }
  void advance() {
    if (stages == 2) {
      if (!result && sum) {
        result = ComputeResult{sum->work, pack_csa87(normalize())};
        sum.reset();
      }
      return;
    }
    if (!result && normalized) {
      result = ComputeResult{normalized->work, pack_csa87(normalized->data)};
      normalized.reset();
    }
    if (!normalized && sum) {
      normalized = Norm{sum->work, normalize()};
      sum.reset();
    }
    if (!sum && low) {
      const auto     hi = low->high_a + low->high_b + (low->low_with_carry >> 43);
      const WideWord word{(low->low_with_carry & low_mask) | (hi << 43),
                          static_cast<std::uint32_t>(hi >> 21) & 0x1fffffU};
      sum = Sum{low->work, word, low->flags};
      low.reset();
    }
  }
  void issue(MmaWork work, const CarrySavePair& data) {
    if (!ready())
      SC_REPORT_FATAL("tcmodel/Finalizer", "最终化入口已满");
    work.index /= work.context.tree_size;
    work.final = true;
    const Flags flags{data.nan, data.pos_inf, data.neg_inf, data.all_neg_zero};
    if (stages == 4) {
      auto upper = [](WideWord row) {
        return (row.low >> 43) | (std::uint64_t{row.high & 0x1fffffU} << 21);
      };
      low = Low{work, (data.sum.low & low_mask) + (data.carry.low & low_mask), upper(data.sum),
                upper(data.carry), flags};
    } else {
      auto merged = cpa87(data);
      if (bits == 85)
        merged.high &= 0x1fffffU;
      sum = Sum{work, merged, flags};
    }
  }

 private:
  static constexpr std::uint64_t low_mask = (std::uint64_t{1} << 43) - 1;
};
}
