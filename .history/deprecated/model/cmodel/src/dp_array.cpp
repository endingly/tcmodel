#include <algorithm>
#include <bit>
#include <deque>
#include <map>
#include <optional>
#include <tcmodel/cmodel/dp_array.hpp>
namespace tcmodel {
struct DpArray::Impl {
  struct Join {
    MmaBatch      batch;
    DpInput       value;
    std::uint16_t a{}, b{};
  };
  /** @brief 仅保存任务与授权标签；窗口不增加 FP16 拼接容量。 */
  struct Reservation {
    MmaWork       work;
    std::uint64_t batch_sequence{};
    bool          sent{}, granted{};
  };
  struct Lane {
    std::uint64_t             last_issue{no_cycle};
    std::deque<Join>          joins;
    std::deque<MmaWork>       metadata;
    std::deque<ComputeResult> output;
    std::optional<MmaIssue>   issue;
    std::deque<Reservation>   reservations;
  };
  // Grouping never gates input consumption, announcements or result drain.
  Impl*                      partner{};
  bool                       grouped{}, active{}, complete{}, paired{};
  unsigned                   eligible{}, valid_heads{};
  std::vector<LeafPause>     pauses;
  MmaPipelineConfig          config;
  std::uint64_t              cycle{};
  std::size_t                next_issue{};
  MmaStatistics              stats;
  std::vector<ColumnBinding> bindings;
  bool bound(const MmaContext& ctx) const {
    if (!config.early_schedule || ctx.allocation.generation)
      return true;
    const auto& b = bindings.at(ctx.slot);
    return b.sequence == ctx.sequence && b.allocation.generation;
  }
  std::vector<Lane>                                     lanes;
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> queued, in_flight, buffered,
      reservation_count, reservation_pending, reservation_granted;
  sc_core::sc_signal<std::uint64_t>                short_requests{"short_requests"};
  sc_core::sc_event                                changed;
  sc_core::sc_vector<DpPipeline>                   engines;
  sc_core::sc_vector<sc_core::sc_signal<bool>>     iv, ir, ov, ready;
  sc_core::sc_vector<sc_core::sc_signal<DpInput>>  input;
  sc_core::sc_vector<sc_core::sc_signal<DpOutput>> output;
  explicit Impl(MmaPipelineConfig c)
      : config(c),
        bindings(c.early_schedule ? c.contexts : 0),
        lanes(c.engine_count()),
        queued("queued", c.engine_count()),
        in_flight("in_flight", c.engine_count()),
        buffered("buffered", c.engine_count()),
        reservation_count("reservation_count", c.engine_count()),
        reservation_pending("reservation_pending", c.engine_count()),
        reservation_granted("reservation_granted", c.engine_count()),
        engines("engine"),
        iv("in_valid", c.engine_count()),
        ir("in_ready", c.engine_count()),
        ov("out_valid", c.engine_count()),
        ready("out_ready", c.engine_count()),
        input("input", c.engine_count()),
        output("output", c.engine_count()) {
    stats.dp_issue.resize(c.engine_count());
    engines.init(c.engine_count(),
                 [&](const char* n, std::size_t) { return new DpPipeline(n, c.dp); });
  }
  /** @brief 同一批次在不同 A/B 端口及拼接槽之间只创建一条预留记录。 */
  MmaWork work(const MmaBatch& b, std::size_t owner) const {
    if (!mma_batch_valid(b, config.rows, config.columns, config.dp.dp_width, config.contexts) ||
        owner / config.columns >= b.rows || owner % config.columns >= b.columns ||
        owner >= b.frames.size() ||
        (config.direct_short(b.context.shape) ? b.frames[owner] != LocalFrameHandle{}
                                              : !b.frames[owner].generation))
      SC_REPORT_FATAL("tcmodel/DpArray", "预留批次或所属 DP 无效");
    const auto& ctx = b.context;
    const auto  row = b.row + owner / config.columns, col = b.column + owner % config.columns;
    MmaWork     w{ctx, (row * ctx.shape.n + col) * ctx.tree_size + ctx.leaves - 1 + b.group, false};
    w.owner      = owner;
    w.frame      = b.frames[owner];
    w.short_root = config.direct_short(ctx.shape);
    return w;
  }
  static auto find(Lane& lane, const MmaWork& w) {
    return std::find_if(lane.reservations.begin(), lane.reservations.end(), [&](const auto& r) {
      return r.work.context.sequence == w.context.sequence && r.work.index == w.index;
    });
  }
  static auto find(const Lane& lane, const MmaWork& w) {
    return std::find_if(lane.reservations.begin(), lane.reservations.end(), [&](const auto& r) {
      return r.work.context.sequence == w.context.sequence && r.work.index == w.index;
    });
  }
  // 保序模式下 joins 是预留窗口的前缀。只有头部握手后才同时移除两者。
  template <class L>
  auto front_record(L& lane, std::size_t owner) const {
    if (config.ordered_broadcast)
      return lane.reservations.begin();
    return find(lane, work(lane.joins.front().batch, owner));
  }
  void observe() {
    short_requests = stats.short_requests;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      queued[i].write(lanes[i].joins.size());
      in_flight[i].write(lanes[i].metadata.size());
      buffered[i].write(lanes[i].output.size());
      const auto& q = lanes[i].reservations;
      reservation_count[i].write(q.size());
      reservation_pending[i].write(static_cast<std::size_t>(
          std::count_if(q.begin(), q.end(), [](const auto& r) { return r.sent && !r.granted; })));
      reservation_granted[i].write(static_cast<std::size_t>(
          std::count_if(q.begin(), q.end(), [](const auto& r) { return r.granted; })));
      stats.peak_reservation_window = std::max(stats.peak_reservation_window, q.size());
    }
  }
};
DpArray::DpArray(sc_core::sc_module_name n, MmaPipelineConfig c)
    : sc_module(n),
      a_inputs("a_inputs", c.engine_count()),
      b_inputs("b_inputs", c.engine_count()),
      results("results", c.engine_count()),
      reservations("reservations", c.engine_count()),
      reserved("reserved", c.engine_count()) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  for (std::size_t i = 0; i < c.engine_count(); ++i) {
    auto& e = impl_->engines[i];
    e.clk(clk);
    e.reset(reset);
    e.in_valid(impl_->iv[i]);
    e.in_ready(impl_->ir[i]);
    e.input(impl_->input[i]);
    e.out_valid(impl_->ov[i]);
    e.out_ready(impl_->ready[i]);
    e.output(impl_->output[i]);
  }
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << impl_->changed;
  for (auto& ready : impl_->ir)
    sensitive << ready;
}
DpArray::~DpArray() = default;
MmaStatistics DpArray::statistics() const {
  return impl_->stats;
}
void DpArray::study_group_issue(DpArray* partner) {
  auto allowed = [](const Impl& p) {
    const auto& c = p.config;
    return !p.grouped && c.ordered_broadcast && c.rows == 4 && c.columns == 2 &&
           c.dp.dp_width == 16;
  };
  if (sc_core::sc_is_running() || partner == this || !allowed(*impl_) ||
      (partner && !allowed(*partner->impl_)))
    throw std::invalid_argument("invalid DP issue group");
  impl_->grouped = true;
  if (partner) {
    impl_->partner          = partner->impl_.get();
    impl_->partner->partner = impl_.get();
    impl_->partner->grouped = true;
  }
}
void DpArray::drive() {
  auto& p       = *impl_;
  p.valid_heads = p.eligible = 0;
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    const auto& l     = p.lanes[i];
    bool        valid = false;
    DpInput     v;
    if (!reset.read() && !l.joins.empty()) {
      const auto& j      = l.joins.front();
      const auto  mask   = static_cast<std::uint16_t>((1U << j.batch.lanes) - 1);
      const auto  record = p.front_record(l, i);
      valid = record != l.reservations.end() && record->granted && p.bound(record->work.context) &&
              j.a == mask && j.b == mask && (!l.issue || issues->free() >= p.lanes.size());
      if (valid) {
        v     = j.value;
        v.tag = j.batch.sequence * p.lanes.size() + i;
      }
    }
    /// 每通道内部按序返回，波形 tag 标识批次和单元；关联信息由有限描述 FIFO 保持。
    if (p.grouped) {
      if (valid)
        p.valid_heads |= 1U << i;
      if (valid && p.ir[i].read())
        p.eligible |= 1U << i;
    } else
      p.iv[i].write(valid);
    p.input[i].write(v);
    p.ready[i].write(!reset.read() && l.output.size() < p.config.engine_queue);
  }
  if (!p.grouped)
    return;
  const bool active   = !reset.read() && !p.lanes.front().reservations.empty();
  const bool complete = p.eligible == 255;
  // The partner sees this local reduction only. Never feed its grant back
  // into readiness. Delta propagation adds no clock edge.
  if (active != p.active || complete != p.complete) {
    p.active   = active;
    p.complete = complete;
    if (p.partner)
      p.partner->changed.notify(sc_core::SC_ZERO_TIME);
  }
  p.paired         = active && p.partner && p.partner->active;
  const bool issue = complete && (!p.paired || p.partner->complete);
  for (auto& iv : p.iv)
    iv.write(issue);
}
void DpArray::study_pause(LeafPause local) {
  auto& p    = *impl_;
  auto  mask = local.a | local.b;
  if (!mask || !local.length || local.length >= local.period || local.phase >= local.period ||
      (p.lanes.size() < 64 && (mask >> p.lanes.size())))
    throw std::invalid_argument("invalid DP pause mask or interval");
  for (const auto& other : p.pauses)
    if ((local.a & other.a) || (local.b & other.b))
      throw std::invalid_argument("duplicate DP pause input");
  p.pauses.push_back(local);
}
void DpArray::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    p.cycle      = 0;
    p.next_issue = 0;
    p.stats      = {};
    p.stats.dp_issue.resize(c.engine_count());
    for (auto& l : p.lanes)
      l = {};
    for (auto& in : a_inputs)
      in->clear();
    for (auto& in : b_inputs)
      in->clear();
    for (auto& out : results)
      out->clear();
    for (std::size_t i = 0; i < p.lanes.size(); ++i) {
      reservations[i]->clear();
      reserved[i]->clear();
    }
    issues->clear();
    if (c.early_schedule) {
      bindings->clear();
      std::fill(p.bindings.begin(), p.bindings.end(), ColumnBinding{});
    }
    if (announcements.size())
      announcements->clear();
    p.observe();
    p.changed.notify(sc_core::SC_ZERO_TIME);
    return;
  }
  if (p.grouped) {
    const bool issue = p.iv[0].read();
    for (std::size_t i = 0; i < p.lanes.size(); ++i) {
      const auto& q = p.lanes[i].reservations;
      if (p.active != !q.empty() ||
          (p.active &&
           q.front().batch_sequence != p.lanes.front().reservations.front().batch_sequence) ||
          issue != (p.iv[i].read() && p.ir[i].read()) ||
          (p.paired && issue != p.partner->iv[0].read()))
        SC_REPORT_FATAL("tcmodel/DpArray", "non-atomic DP group");
    }
    if (issue)
      (p.paired ? p.stats.paired_issues : p.stats.solo_issues) += 8;
    else
      (p.complete ? p.stats.held_peer : p.stats.held_local) += std::popcount(p.eligible);
  }
  if (c.early_schedule) {
    ColumnBinding binding;
    while (bindings->receive(binding))
      p.bindings.at(binding.slot) = binding;
  }
  const auto    now     = p.cycle++;
  std::uint64_t pause_a = 0, pause_b = 0;
  for (const auto& pause : p.pauses)
    if (pause.active(now)) {
      pause_a |= pause.a;
      pause_b |= pause.b;
    }
  const bool announced = c.operand_reuse && announcements.size();
  if (c.ordered_broadcast && !announced)
    SC_REPORT_FATAL("tcmodel/DpArray", "顺序广播缺少批次预告通道");
  if (announced && announcements->available()) {
    const auto b = announcements->peek();
    if (!mma_batch_valid(b, c.rows, c.columns, c.dp.dp_width, c.contexts))
      SC_REPORT_FATAL("tcmodel/DpArray", "提前批次描述符无效");
    bool room = true;
    for (std::size_t r = 0; r < b.rows; ++r)
      for (std::size_t col = 0; col < b.columns; ++col) {
        auto&      lane = p.lanes[r * c.columns + col];
        const auto w    = p.work(b, r * c.columns + col);
        room            = room && (Impl::find(lane, w) != lane.reservations.end() ||
                        lane.reservations.size() < c.reservation_window);
      }
    if (room) {
      MmaBatch consumed;
      announcements->receive(consumed);
      for (std::size_t r = 0; r < b.rows; ++r)
        for (std::size_t col = 0; col < b.columns; ++col) {
          auto&      lane = p.lanes[r * c.columns + col];
          const auto w    = p.work(b, r * c.columns + col);
          if (Impl::find(lane, w) == lane.reservations.end())
            lane.reservations.push_back({w, b.sequence, false, false});
        }
    } else
      ++p.stats.reservation_window_stalls;
  }

  /// 观测端口也有有限反压；轮询各 DP 的待发槽，不能丢事件或饿死某个单元。
  const auto begin = p.next_issue;
  for (std::size_t k = 0; k < p.lanes.size(); ++k) {
    const auto i    = (begin + k) % p.lanes.size();
    auto&      lane = p.lanes[i];
    if (lane.issue && issues->send(*lane.issue)) {
      lane.issue.reset();
      p.next_issue = (i + 1) % p.lanes.size();
    }
  }
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    auto& l = p.lanes[i];
    if (!l.output.empty() && results[i]->send(l.output.front()))
      l.output.pop_front();
    if (p.ov[i].read() && p.ready[i].read()) {
      if (l.metadata.empty())
        SC_REPORT_FATAL("tcmodel/DpArray", "结果缺少任务描述");
      if (c.trace_switches)
        l.metadata.front().trace.dp_result = now;
      l.output.push_back({l.metadata.front(), p.output[i].read().partial, p.output[i].read().pair});
      l.metadata.pop_front();
    }
    if (p.iv[i].read() && p.ir[i].read()) {
      const auto b      = l.joins.front().batch;
      const auto record = p.front_record(l, i);
      if (record == l.reservations.end() || !record->granted)
        SC_REPORT_FATAL("tcmodel/DpArray", "DP 结果槽预留失效");
      const auto ctx = record->work.context;
      l.metadata.push_back(record->work);
      if (c.trace_switches)
        l.metadata.back().trace.issue = now;
      if (c.early_schedule && !ctx.allocation.generation) {
        if (!p.bound(ctx))
          SC_REPORT_FATAL("tcmodel/DpArray", "列区尚未绑定");
        l.metadata.back().context.allocation = p.bindings.at(ctx.slot).allocation;
      }
      l.reservations.erase(record);
      l.joins.pop_front();
      if (l.issue)
        SC_REPORT_FATAL("tcmodel/DpArray", "未预留发射事件缓冲");
      l.issue     = MmaIssue{ctx.slot, ctx.sequence, now};
      auto& issue = p.stats.dp_issue[i];
      ++issue.issued;
      if (l.last_issue != no_cycle) {
        const auto interval = now - l.last_issue;
        issue.interval_total += interval;
        issue.consecutive += interval == 1;
        ++p.stats.dp_issue_intervals[std::min<std::uint64_t>(interval, 5) - 1];
        p.stats.dp_issue_interval_total += interval;
        ++p.stats.dp_issue_interval_samples;
      }
      l.last_issue = now;
      ++p.stats.dp_tasks;
      p.stats.useful_products += b.lanes;
      p.stats.operand_uses += 2 * b.lanes;
    } else if (p.iv[i].read() || (p.grouped && (p.valid_heads & (1U << i))))
      ++p.stats.dp_stalls;
    else if (l.joins.empty())
      ++p.stats.dp_no_join;
    else {
      // 在接收本拍授权和 A/B 片段之前取样，成功发射后出现的新队首不计为气泡。
      const auto& j      = l.joins.front();
      const auto  mask   = static_cast<std::uint16_t>((1U << j.batch.lanes) - 1);
      const auto  record = p.front_record(l, i);
      if (j.a != mask || j.b != mask)
        ++p.stats.dp_incomplete;
      else if (record == l.reservations.end() || !record->granted)
        ++p.stats.dp_no_grant;
      else
        ++p.stats.dp_event_blocked;
    }
    MmaWork grant;
    if (reserved[i]->receive(grant)) {
      auto record = Impl::find(l, grant);
      if (record == l.reservations.end() || !record->sent || record->granted || grant.owner != i ||
          grant.final || grant.credit != 0 || grant.context.slot != record->work.context.slot ||
          grant.frame != record->work.frame || grant.short_root != record->work.short_root ||
          grant.local.index >= (grant.short_root ? c.short_entries : c.frame_capacity()) ||
          !grant.local.generation)
        SC_REPORT_FATAL("tcmodel/DpArray", "重复、未知或失效的 DP 槽位预留确认");
      record->work.local = grant.local;
      record->granted    = true;
      ++p.stats.reservation_grants;
    }
    if (!l.joins.empty()) {
      const auto& j    = l.joins.front();
      const auto  mask = static_cast<std::uint16_t>((1U << j.batch.lanes) - 1);
      if (j.a != mask || j.b != mask)
        ++p.stats.input_starvation;
    }
    if (p.ov[i].read() && !p.ready[i].read())
      ++p.stats.output_stalls;
    auto receive = [&](bool a) {
      auto& port = a ? a_inputs[i] : b_inputs[i];
      if (i < 64 && ((a ? pause_a : pause_b) & (std::uint64_t{1} << i))) {
        ++p.stats.paused_inputs[!a];
        p.stats.paused_valid[!a] += port->available() != 0;
        return;
      }
      if (!port->available())
        return;
      const auto& f     = port->peek();
      auto        found = l.joins.end();
      if (c.ordered_broadcast) {
        // 各叶端口独立保序，A/B 可偏斜。找本侧第一个尚未接满的槽。
        found      = std::find_if(l.joins.begin(), l.joins.end(), [&](const auto& j) {
          return (a ? j.a : j.b) != ((1U << j.batch.lanes) - 1);
        });
        auto index = static_cast<std::size_t>(found - l.joins.begin());
        if (index == c.engine_queue)
          return;
        if (index >= l.reservations.size()) {
          ++p.stats.broadcast_order_wait;
          return;
        }
        const auto& record = l.reservations[index];
        const auto& ctx    = record.work.context;
        const auto  group  = record.work.index % ctx.tree_size - (ctx.leaves - 1);
        const auto  lanes  = std::min(c.dp.dp_width, ctx.shape.k - group * c.dp.dp_width);
        if (record.batch_sequence != f.batch.sequence || f.batch.lanes != lanes ||
            !f.batch.frames.empty() ||
            f.offset != (found == l.joins.end()
                             ? 0U
                             : static_cast<unsigned>(std::popcount(a ? found->a : found->b))))
          SC_REPORT_FATAL("tcmodel/DpArray", "广播片段与预告顺序或有效宽度不符");
      } else {
        if (!mma_batch_valid(f.batch, c.rows, c.columns, c.dp.dp_width, c.contexts))
          SC_REPORT_FATAL("tcmodel/DpArray", "批次描述符无效");
        found = std::find_if(l.joins.begin(), l.joins.end(),
                             [&](const auto& j) { return j.batch.sequence == f.batch.sequence; });
      }
      if (found == l.joins.end()) {
        if (l.joins.size() == c.engine_queue)
          return;
        Impl::Join j;
        j.batch              = f.batch;
        j.value.active_lanes = static_cast<unsigned>(f.batch.lanes);
        l.joins.push_back(j);
        found = std::prev(l.joins.end());
      }
      OperandFlit value;
      port->receive(value);
      if (!value.count || value.offset >= value.batch.lanes ||
          value.count > value.batch.lanes - value.offset)
        SC_REPORT_FATAL("tcmodel/DpArray", "片段范围无效");
      auto& mask = a ? found->a : found->b;
      auto& data = a ? found->value.a : found->value.b;
      for (std::size_t k = 0; k < value.count; ++k) {
        const auto bit = static_cast<std::uint16_t>(1U << (value.offset + k));
        if (mask & bit)
          SC_REPORT_FATAL("tcmodel/DpArray", "重复广播片段");
        mask |= bit;
        data[value.offset + k] = value.values[k];
      }
    };
    receive(true);
    receive(false);
    /// 除拼接槽外只窥视输入头部的描述符，不消费或复制额外操作数。
    std::map<std::uint64_t, MmaWork> candidates;
    auto                             candidate = [&](const MmaBatch& b) {
      auto w                    = p.work(b, i);
      const auto [it, inserted] = candidates.emplace(b.sequence, w);
      if (!inserted &&
          (it->second.context.sequence != w.context.sequence || it->second.index != w.index))
        SC_REPORT_FATAL("tcmodel/DpArray", "同批次的预留描述不一致");
    };
    if (!announced) {
      for (const auto& j : l.joins)
        candidate(j.batch);
      if (a_inputs[i]->available())
        candidate(a_inputs[i]->peek().batch);
      if (b_inputs[i]->available())
        candidate(b_inputs[i]->peek().batch);
    }
    bool full = false;
    for (const auto& [sequence, w] : candidates) {
      auto record = Impl::find(l, w);
      if (record != l.reservations.end())
        continue;
      if (l.reservations.size() == c.reservation_window) {
        full = true;
        break;
      }
      l.reservations.push_back({w, sequence, false, false});
    }
    if (full)
      ++p.stats.reservation_window_stalls;
    auto next = l.reservations.end();
    for (auto it = l.reservations.begin(); it != l.reservations.end(); ++it)
      if (!it->sent && (next == l.reservations.end() || it->batch_sequence < next->batch_sequence))
        next = it;
    if (next != l.reservations.end() && reservations[i]->send(next->work)) {
      next->sent = true;
      ++p.stats.reservation_requests;
      p.stats.short_requests += next->work.short_root;
    }
    if (!l.joins.empty()) {
      const auto& j      = l.joins.front();
      const auto  mask   = static_cast<std::uint16_t>((1U << j.batch.lanes) - 1);
      auto        record = p.front_record(l, i);
      if (j.a == mask && j.b == mask && (record == l.reservations.end() || !record->granted))
        ++p.stats.reservation_wait_stalls;
    }
  }
  p.observe();
  p.changed.notify(sc_core::SC_ZERO_TIME);
}
void DpArray::trace(sc_core::sc_trace_file* f, bool compute) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto& p = *impl_;
  sc_core::sc_trace(f, p.short_requests, std::string(name()) + ".short_requests");
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    const auto root = std::string(name()) + ".lane" + std::to_string(i);
    sc_core::sc_trace(f, p.queued[i], root + ".join_count");
    sc_core::sc_trace(f, p.in_flight[i], root + ".in_flight");
    sc_core::sc_trace(f, p.buffered[i], root + ".output_count");
    sc_core::sc_trace(f, p.reservation_count[i], root + ".reservation_count");
    sc_core::sc_trace(f, p.reservation_pending[i], root + ".reservation_pending");
    sc_core::sc_trace(f, p.reservation_granted[i], root + ".reservation_granted");
    sc_core::sc_trace(f, p.iv[i], root + ".in_valid");
    sc_core::sc_trace(f, p.ir[i], root + ".in_ready");
    sc_core::sc_trace(f, p.ov[i], root + ".out_valid");
    sc_core::sc_trace(f, p.ready[i], root + ".out_ready");
  }
  if (compute)
    for (const auto& e : p.engines)
      e.trace(f);
}
}
