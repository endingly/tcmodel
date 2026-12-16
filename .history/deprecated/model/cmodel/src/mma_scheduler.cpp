#include <algorithm>
#include <optional>
#include <tcmodel/cmodel/mma_scheduler.hpp>
namespace tcmodel {
/** @brief 帧和缓存均使用固定索引；一个子块组只在首批次之前准入一次。 */
struct MmaScheduler::Impl {
  struct Cursor {
    MmaContext               context;
    Shape                    span;
    std::size_t              row{}, column{}, group{}, tile{}, admitting{}, remaining{};
    bool                     budget{}, admitted{};
    std::vector<std::size_t> waiting;  ///< 每子块未返回的帧确认数。
    OperandPanelHandle       panel;
    std::vector<std::vector<LocalFrameHandle>> frames;
  };
  MmaPipelineConfig                  config;
  std::vector<std::optional<Cursor>> active;
  std::size_t                        next{}, admission_next{};
  std::uint64_t                      sequence{};
  std::vector<std::size_t>           credit;
  std::vector<std::size_t>           age;  ///< 从最老到最新的有效槽，准入和派发共用。
  std::optional<std::size_t>         pending;
  std::uint64_t                      last_k16_start{};
  std::optional<std::size_t>         dispatch_group;
  std::vector<bool>                  panel_free;
  std::vector<std::uint64_t>         generations;
  MmaStatistics                      stats;
  sc_core::sc_signal<bool> dispatch{"dispatch"}, frame_wait{"frame_wait"}, panel_wait{"panel_wait"},
      channel_wait{"channel_wait"};
  sc_core::sc_signal<unsigned>      reason{"frame_wait_reason"};
  sc_core::sc_signal<std::uint64_t> requested{"frame_requests"}, confirmed{"frame_acks"};
  explicit Impl(MmaPipelineConfig c)
      : config(c),
        active(c.contexts),
        credit(c.engine_count()),
        panel_free(c.operand_panel_count(), true),
        generations(c.operand_panel_count()) {}
  std::size_t height(const Cursor& a) const {
    return std::min(a.span.m, a.context.shape.m - a.row);
  }
  std::size_t width(const Cursor& a) const {
    return std::min(a.span.n, a.context.shape.n - a.column);
  }
  std::size_t tile_columns(const Cursor& a) const {
    return (width(a) + config.columns - 1) / config.columns;
  }
  void prepare(Cursor& a) {
    a.frames.assign(((height(a) + config.rows - 1) / config.rows) * tile_columns(a),
                    std::vector<LocalFrameHandle>(config.engine_count()));
    a.waiting.assign(a.frames.size(), 0);
    a.budget    = false;
    a.admitted  = config.direct_short(a.context.shape);
    a.admitting = a.remaining = a.tile = a.group = 0;
    a.panel                                      = {};
  }
  bool tile_ready(const Cursor& a) const { return a.tile < a.admitting && !a.waiting[a.tile]; }
  MmaBatch batch(const Cursor& a, std::size_t tile) const {
    MmaBatch b;
    b.context  = a.context;
    b.sequence = sequence;
    b.row      = a.row + (tile / tile_columns(a)) * config.rows;
    b.column   = a.column + (tile % tile_columns(a)) * config.columns;
    b.group    = a.group;
    b.rows     = std::min(config.rows, a.context.shape.m - b.row);
    b.columns  = std::min(config.columns, a.context.shape.n - b.column);
    b.lanes    = std::min(config.dp.dp_width, a.context.shape.k - a.group * config.dp.dp_width);
    b.frames   = a.frames[tile];
    return b;
  }
};
MmaScheduler::MmaScheduler(sc_core::sc_module_name n, MmaPipelineConfig c)
    : sc_module(n),
      frames("frames", c.engine_count()),
      frame_results("frame_results", c.engine_count()),
      capacity("capacity", c.engine_count()),
      tile_ready("tile_ready", c.tile_chain() ? c.contexts : 0) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
MmaScheduler::~MmaScheduler() = default;
MmaStatistics MmaScheduler::statistics() const {
  return impl_->stats;
}
void MmaScheduler::trace(sc_core::sc_trace_file* file) const {
  const auto root = std::string(name());
  sc_core::sc_trace(file, impl_->reason, root + ".frame_wait_reason");
  sc_core::sc_trace(file, impl_->requested, root + ".frame_requests");
  sc_core::sc_trace(file, impl_->confirmed, root + ".frame_acks");
  sc_core::sc_trace(file, impl_->dispatch, root + ".dispatch");
  sc_core::sc_trace(file, impl_->frame_wait, root + ".frame_wait");
  sc_core::sc_trace(file, impl_->panel_wait, root + ".panel_wait");
  sc_core::sc_trace(file, impl_->channel_wait, root + ".channel_wait");
}
void MmaScheduler::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  p.reason      = 0;
  p.dispatch.write(false);
  p.frame_wait.write(false);
  p.panel_wait.write(false);
  p.channel_wait.write(false);
  if (reset.read()) {
    for (auto& a : p.active)
      a.reset();
    p.next = p.admission_next = 0;
    p.sequence                = 0;
    p.age.clear();
    p.pending.reset();
    p.dispatch_group.reset();
    p.stats          = {};
    p.last_k16_start = 0;
    p.requested      = 0;
    p.confirmed      = 0;
    std::fill(p.credit.begin(), p.credit.end(), 0);
    std::fill(p.panel_free.begin(), p.panel_free.end(), true);
    std::fill(p.generations.begin(), p.generations.end(), 0);
    for (std::size_t i = 0; i < p.credit.size(); ++i) {
      frames[i]->clear();
      frame_results[i]->clear();
      capacity[i]->clear();
    }
    commands->clear();
    batches->clear();
    panel_releases->clear();
    if (announcements.size())
      announcements->clear();
    return;
  }
  const auto          now          = p.stats.cycles++;
  const bool          age_admit    = c.group_order && c.group_order % 3 != 2;
  const bool          age_dispatch = c.group_order && c.group_order % 3 != 1;
  const bool          overlap      = c.dp.fixed_k16() && !c.serial_admission;
  OperandPanelRelease release;
  while (panel_releases->receive(release)) {
    const auto h = release.handle;
    if (h.index >= p.panel_free.size() || p.panel_free[h.index] ||
        p.generations[h.index] != h.generation)
      SC_REPORT_FATAL("tcmodel/MmaScheduler", "重复或过期的操作数缓存释放");
    p.panel_free[h.index] = true;
  }
  for (std::size_t owner = 0; owner < p.credit.size(); ++owner) {
    LocalCapacity cap;
    while (capacity[owner]->receive(cap)) {
      p.credit[owner] += cap.words;
      if (p.credit[owner] > c.frame_capacity())
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "局部帧容量信用溢出");
    }
    LocalFrame ack;
    if (frame_results[owner]->receive(ack)) {
      if (!overlap && !p.pending)
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "未知的局部帧确认");
      const auto slot = overlap ? ack.context.slot : *p.pending;
      if (slot >= p.active.size() || !p.active[slot] ||
          (overlap && (!p.active[slot]->budget || p.active[slot]->admitted)))
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "帧确认上下文失效");
      auto& a = *p.active[slot];
      if (ack.context.sequence != a.context.sequence ||
          ack.output >= a.context.shape.m * a.context.shape.n)
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "局部帧确认关联失效");
      const auto row = ack.output / a.context.shape.n, col = ack.output % a.context.shape.n;
      if (row < a.row || row >= a.row + p.height(a) || col < a.column ||
          col >= a.column + p.width(a) || (row % c.rows) * c.columns + col % c.columns != owner)
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "局部帧确认的子块或所属 DP 无效");
      const auto tile = ((row - a.row) / c.rows) * p.tile_columns(a) + (col - a.column) / c.columns;
      if (tile >= a.admitting || a.frames[tile][owner].generation || !ack.handle.generation ||
          !a.remaining || !a.waiting[tile])
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "重复或无效的局部帧确认");
      a.frames[tile][owner] = ack.handle;
      --a.remaining;
      --a.waiting[tile];
      ++p.stats.frame_acks;
      // 观测首个可派发时刻。即使首个子块已可派发，也要继续收齐后续确认。
      if (c.early_k16_dispatch && c.front_profile && !tile && !a.waiting[0] && !a.row && !a.column)
        p.stats.front.at(a.context.sequence).admitted = now;
      if (overlap && !a.remaining && a.admitting == a.frames.size()) {
        a.admitted = true;
        if (!c.early_k16_dispatch && c.front_profile && !a.row && !a.column)
          p.stats.front.at(a.context.sequence).admitted = now;
      }
    }
  }
  if (p.pending) {
    auto& a = *p.active[*p.pending];
    if (a.admitting == a.frames.size() && !a.remaining) {
      a.admitted = true;
      if (c.front_profile && !a.row && !a.column)
        p.stats.front.at(a.context.sequence).admitted = now;
      p.pending.reset();
    }
  }
  const bool streaming   = c.frame_admission == FrameAdmissionPolicy::streaming;
  bool       credit_wait = false, port_wait = false;
  /// 帧准入独立于批次发送，每拍推进一个子块，避免活动组占住调度入口。
  if (c.front_profile && p.pending)
    for (const auto& a : p.active)
      if (a && !a->row && !a->column && !a->admitted && !a->budget)
        ++p.stats.front.at(a->context.sequence).pending_wait;
  auto released = [&](const Impl::Cursor& a, std::size_t tile) {
    if (!c.tile_chain() || !a.context.successor)
      return true;
    const auto b = p.batch(a, tile);
    return (tile_ready[a.context.slot].read() & (1U << MmaContext::tile_index(b.row, b.column))) !=
           0;
  };
  for (std::size_t offset = 0; offset < (age_admit ? p.age.size() : p.active.size()); ++offset) {
    const auto slot = age_admit ? p.age[offset] : (p.admission_next + offset) % p.active.size();
    if (!p.active[slot] || p.active[slot]->admitted)
      continue;
    auto& a = *p.active[slot];

    if (overlap && a.admitting == a.frames.size())
      continue;
    if (p.pending && *p.pending != slot)
      continue;
    const auto words = c.frame_cost(a.context.shape);
    // 先确认前一步已发出本组，再占用整组帧，防止后继抢完前驱所需的信用。
    if (!a.budget && !released(a, 0)) {
      ++p.stats.tile_budget_wait;
      continue;
    }
    if (!streaming && !a.budget) {
      std::vector<std::size_t> needed(c.engine_count());
      for (std::size_t tile = 0; tile < a.frames.size(); ++tile) {
        const auto b = p.batch(a, tile);
        for (std::size_t r = 0; r < b.rows; ++r)
          for (std::size_t col = 0; col < b.columns; ++col)
            needed[r * c.columns + col] += words;
      }
      bool ready = true;
      for (std::size_t i = 0; i < needed.size(); ++i)
        ready = ready && p.credit[i] >= needed[i];
      if (!ready) {
        if (c.front_profile && !a.row && !a.column)
          ++p.stats.front.at(a.context.sequence).credit_wait;
        credit_wait = true;
        continue;
      }
      for (std::size_t i = 0; i < needed.size(); ++i)
        p.credit[i] -= needed[i];
      p.admission_next = (slot + 1) % p.active.size();
      a.budget         = true;
      if (c.front_profile && !a.row && !a.column)
        p.stats.front.at(a.context.sequence).budget = now;
      p.pending = slot;
    }
    if (a.admitting < a.frames.size()) {
      const auto b     = p.batch(a, a.admitting);
      bool       ready = true;
      for (std::size_t r = 0; r < b.rows; ++r)
        for (std::size_t col = 0; col < b.columns; ++col)
          ready = ready && frames[r * c.columns + col]->free();
      if (streaming) {
        // 保持唯一的未完成准入组，先集齐其所有子块。只在实际发送时扣该子块的信用。
        bool enough = true;
        for (std::size_t r = 0; r < b.rows; ++r)
          for (std::size_t col = 0; col < b.columns; ++col)
            enough = enough && p.credit[r * c.columns + col] >= words;
        if (!enough) {
          credit_wait = true;
          continue;
        }
        if (ready && !p.pending) {
          p.pending        = slot;
          p.admission_next = (slot + 1) % p.active.size();
        }
      }
      port_wait = !ready;
      if (ready) {
        for (std::size_t r = 0; r < b.rows; ++r)
          for (std::size_t col = 0; col < b.columns; ++col) {
            frames[r * c.columns + col]->send(
                {a.context, (b.row + r) * a.context.shape.n + b.column + col});
            if (streaming)
              p.credit[r * c.columns + col] -= words;
            ++a.waiting[a.admitting];
            ++a.remaining;
            ++p.stats.frame_requests;
          }
        ++a.admitting;
        // 末次请求已发出即可切换，确认按上下文独立归还。
        if (overlap && a.admitting == a.frames.size())
          p.pending.reset();
      }
    }
    break;
  }
  p.requested       = p.stats.frame_requests;
  p.confirmed       = p.stats.frame_acks;
  const auto begin  = p.next;
  bool       issued = false, panel_wait = false, channel_wait = false, admitted = false;
  auto       dispatchable = [&](const Impl::Cursor& a) {
    return a.admitted || ((streaming || c.early_k16_dispatch) && p.tile_ready(a));
  };
  // 以仲裁前快照分类。其余等待为被其他组赢得的派发机会。
  if (c.front_profile)
    for (const auto& a : p.active) {
      if (!a || !dispatchable(*a) || a->row || a->column || a->group || a->tile)
        continue;
      auto& f = p.stats.front.at(a->context.sequence);
      if (p.dispatch_group)
        ++f.lock_wait;
      else if (std::find(p.panel_free.begin(), p.panel_free.end(), true) == p.panel_free.end())
        ++f.panel_wait;
      else if (!batches->free() || (announcements.size() && !announcements->free()))
        ++f.channel_wait;
    }
  for (std::size_t offset = 0; offset < (age_dispatch ? p.age.size() : p.active.size()); ++offset) {
    const auto slot = age_dispatch ? p.age[offset] : (begin + offset) % p.active.size();
    // 紧凑槽按子块组复用信用。一个组的全部 K 批次按序进入后才允许切换。
    if (!p.active[slot] || (p.dispatch_group && *p.dispatch_group != slot))
      continue;
    auto& a = *p.active[slot];
    if (!dispatchable(a))
      continue;
    if (!released(a, a.tile)) {
      ++p.stats.tile_wait;
      continue;
    }
    admitted          = true;
    auto        b     = p.batch(a, a.tile);
    std::size_t panel = 0;
    if (c.operand_reuse) {
      if (a.tile == 0) {
        auto free = std::find(p.panel_free.begin(), p.panel_free.end(), true);
        if (free == p.panel_free.end()) {
          panel_wait = true;
          continue;
        }
        panel   = static_cast<std::size_t>(free - p.panel_free.begin());
        b.panel = {panel, p.generations[panel] + 1};
      } else
        b.panel = a.panel;
      b.panel_row     = a.row;
      b.panel_column  = a.column;
      b.panel_rows    = p.height(a);
      b.panel_columns = p.width(a);
      b.panel_count   = a.frames.size();
      b.panel_ordinal = a.tile;
    }
    if (c.operand_reuse && announcements.size() && !announcements->free()) {
      channel_wait = true;
      break;
    }
    if (!batches->send(b)) {
      channel_wait = true;
      break;
    }
    if (c.continuous_groups())
      p.dispatch_group = slot;
    if (c.front_profile) {
      auto& f         = p.stats.front.at(a.context.sequence);
      f.dispatch      = std::min(f.dispatch, now);
      f.last_dispatch = now;
    }
    if (c.dp.fixed_k16() && a.tile == 0) {
      if (p.stats.k16_group_starts && now - p.last_k16_start == 8)
        ++p.stats.k16_gap_eight;
      p.last_k16_start = now;
      ++p.stats.k16_group_starts;
    }
    issued = true;
    p.dispatch.write(true);
    if (c.operand_reuse && announcements.size())
      announcements->send(b);
    if (c.operand_reuse && a.tile == 0) {
      p.panel_free[panel] = false;
      ++p.generations[panel];
      a.panel = b.panel;
    }
    ++p.sequence;
    if (++a.tile == a.frames.size()) {
      a.tile  = 0;
      a.panel = {};
      p.next  = c.operand_reuse && !c.panel_round_robin ? slot : (slot + 1) % p.active.size();
      if (++a.group == a.context.groups) {
        p.dispatch_group.reset();
        p.next = (slot + 1) % p.active.size();
        a.column += a.span.n;
        if (a.column >= a.context.shape.n) {
          a.column = 0;
          a.row += a.span.m;
        }
        if (c.group_order && (a.row >= a.context.shape.m || c.group_order >= 4)) {
          std::erase(p.age, slot);
          if (a.row < a.context.shape.m)
            p.age.push_back(slot);
        }
        if (a.row >= a.context.shape.m)
          p.active[slot].reset();
        else
          p.prepare(a);
      }
    } else
      p.next = slot;
    if (c.tile_round_robin)
      p.next = (slot + 1) % p.active.size();
    break;
  }
  const auto active =
      std::any_of(p.active.begin(), p.active.end(), [](const auto& a) { return a.has_value(); });
  if (!issued && (commands->available() || active)) {
    if (channel_wait) {
      ++p.stats.scheduler_channel_wait;
      p.channel_wait.write(true);
    } else if (panel_wait) {
      ++p.stats.scheduler_panel_wait;
      p.panel_wait.write(true);
    } else if (active && !admitted) {
      // 仅在没有可发子块时分类。完整组屏障优先于后续申请或确认等待。
      const bool barrier =
          !streaming && !c.early_k16_dispatch && p.pending && p.tile_ready(*p.active[*p.pending]);
      if (barrier) {
        ++p.stats.frame_group_wait;
        p.reason = 4;
      } else if (port_wait) {
        ++p.stats.frame_port_wait;
        p.reason = 2;
      } else if (credit_wait && (!p.pending || !p.active[*p.pending]->remaining)) {
        ++p.stats.frame_credit_wait;
        p.reason = 1;
      } else {
        ++p.stats.frame_ack_wait;
        p.reason = 3;
      }
      ++p.stats.scheduler_frame_wait;
      p.frame_wait.write(true);
    } else
      ++p.stats.scheduler_idle;
  }
  /// 新命令在下一拍参与选择；活动子块组始终优先于无法准入的新组前进。
  if (commands->available()) {
    const auto& cmd = commands->peek();
    if (!mma_context_valid(cmd, c.dp.dp_width, c.contexts) || p.active[cmd.slot])
      SC_REPORT_FATAL("tcmodel/MmaScheduler", "上下文槽重复或越界");
    Impl::Cursor cursor;
    commands->receive(cursor.context);
    cursor.span = c.operand_group_shape(cursor.context.shape);
    p.prepare(cursor);
    if (c.group_order)
      p.age.push_back(cursor.context.slot);
    if (c.front_profile)
      p.stats.front[cursor.context.sequence].seen = now;
    p.active[cursor.context.slot] = std::move(cursor);
  }
}
}
