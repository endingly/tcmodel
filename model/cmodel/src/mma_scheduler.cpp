#include <algorithm>
#include <optional>
#include <tcmodel/cmodel/mma_scheduler.hpp>
namespace tcmodel {
/** @brief 帧和缓存均使用固定索引；一个子块组只在首批次之前准入一次。 */
struct MmaScheduler::Impl {
  struct Cursor {
    MmaContext         context;
    Shape              span;
    std::size_t        row{}, column{}, group{}, tile{}, admitting{}, remaining{};
    bool               budget{}, admitted{};
    OperandPanelHandle panel;
    std::vector<std::vector<LocalFrameHandle>> frames;
  };
  MmaPipelineConfig                  config;
  std::vector<std::optional<Cursor>> active;
  std::size_t                        next{}, admission_next{};
  std::uint64_t                      sequence{};
  std::vector<std::size_t>           credit;
  std::optional<std::size_t>         pending;
  std::vector<bool>                  panel_free;
  std::vector<std::uint64_t>         generations;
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
    a.budget = a.admitted = false;
    a.admitting = a.remaining = a.tile = a.group = 0;
    a.panel                                      = {};
  }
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
      capacity("capacity", c.engine_count()) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
MmaScheduler::~MmaScheduler() = default;
void MmaScheduler::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    for (auto& a : p.active)
      a.reset();
    p.next = p.admission_next = 0;
    p.sequence                = 0;
    p.pending.reset();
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
      if (p.credit[owner] > c.local_slots())
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "局部帧容量信用溢出");
    }
    LocalFrame ack;
    if (frame_results[owner]->receive(ack)) {
      if (!p.pending)
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "未知的局部帧确认");
      auto& a = *p.active[*p.pending];
      if (ack.context.sequence != a.context.sequence ||
          ack.output >= a.context.shape.m * a.context.shape.n)
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "局部帧确认关联失效");
      const auto row = ack.output / a.context.shape.n, col = ack.output % a.context.shape.n;
      if (row < a.row || row >= a.row + p.height(a) || col < a.column ||
          col >= a.column + p.width(a) || (row % c.rows) * c.columns + col % c.columns != owner)
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "局部帧确认的子块或所属 DP 无效");
      const auto tile = ((row - a.row) / c.rows) * p.tile_columns(a) + (col - a.column) / c.columns;
      if (tile >= a.admitting || a.frames[tile][owner].generation || !ack.handle.generation ||
          !a.remaining)
        SC_REPORT_FATAL("tcmodel/MmaScheduler", "重复或无效的局部帧确认");
      a.frames[tile][owner] = ack.handle;
      --a.remaining;
    }
  }
  if (p.pending) {
    auto& a = *p.active[*p.pending];
    if (a.admitting == a.frames.size() && !a.remaining) {
      a.admitted = true;
      p.pending.reset();
    }
  }
  /// 帧准入独立于批次发送，每拍推进一个子块，避免活动组占住调度入口。
  for (std::size_t offset = 0; offset < p.active.size(); ++offset) {
    const auto slot = (p.admission_next + offset) % p.active.size();
    if (!p.active[slot] || p.active[slot]->admitted)
      continue;
    auto& a = *p.active[slot];

    if (p.pending && *p.pending != slot)
      continue;
    const auto words = reduction_frame_words(a.context.shape, c.dp.dp_width);
    if (!a.budget) {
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
      if (!ready)
        continue;
      for (std::size_t i = 0; i < needed.size(); ++i)
        p.credit[i] -= needed[i];
      p.admission_next = (slot + 1) % p.active.size();
      a.budget         = true;
      p.pending        = slot;
    }
    if (a.admitting < a.frames.size()) {
      const auto b     = p.batch(a, a.admitting);
      bool       ready = true;
      for (std::size_t r = 0; r < b.rows; ++r)
        for (std::size_t col = 0; col < b.columns; ++col)
          ready = ready && frames[r * c.columns + col]->free();
      if (ready) {
        for (std::size_t r = 0; r < b.rows; ++r)
          for (std::size_t col = 0; col < b.columns; ++col) {
            frames[r * c.columns + col]->send(
                {a.context, (b.row + r) * a.context.shape.n + b.column + col});
            ++a.remaining;
          }
        ++a.admitting;
      }
    }
    break;
  }
  const auto begin = p.next;
  for (std::size_t offset = 0; offset < p.active.size(); ++offset) {
    const auto slot = (begin + offset) % p.active.size();
    if (!p.active[slot])
      continue;
    auto& a = *p.active[slot];
    if (!a.admitted)
      continue;
    auto        b     = p.batch(a, a.tile);
    std::size_t panel = 0;
    if (c.operand_reuse) {
      if (a.tile == 0) {
        auto free = std::find(p.panel_free.begin(), p.panel_free.end(), true);
        if (free == p.panel_free.end())
          continue;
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
    if (c.operand_reuse && announcements.size() && !announcements->free())
      break;
    if (!batches->send(b))
      break;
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
      p.next  = c.operand_reuse ? slot : (slot + 1) % p.active.size();
      if (++a.group == a.context.groups) {
        p.next = (slot + 1) % p.active.size();
        a.column += a.span.n;
        if (a.column >= a.context.shape.n) {
          a.column = 0;
          a.row += a.span.m;
        }
        if (a.row >= a.context.shape.m)
          p.active[slot].reset();
        else
          p.prepare(a);
      }
    } else
      p.next = slot;
    break;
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
    p.active[cursor.context.slot] = std::move(cursor);
  }
}
}
