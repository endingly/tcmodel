#include <algorithm>
#include <optional>
#include <tcmodel/cmodel/mma_request_manager.hpp>
namespace tcmodel {
struct MmaRequestManager::Impl {
  struct Slot {
    MmaContext            context;
    std::uint64_t         tag{}, first_issue{no_cycle}, compute_done{no_cycle};
    std::vector<Fp32Bits> d;
    std::vector<bool>     written;
    std::size_t           count{};
    bool                  queued{};
  };
  MmaPipelineConfig                 config;
  std::vector<std::optional<Slot>>  slots;
  std::deque<std::size_t>           done;
  std::uint64_t                     cycle{}, sequence{};
  MmaStatistics                     stats;
  MmaStorageUsage                   used{};
  sc_core::sc_event                 changed;
  sc_core::sc_signal<std::uint64_t> occupied{"occupied"}, finished{"finished"};
  explicit Impl(MmaPipelineConfig c) : config(c), slots(c.contexts) {}
};
MmaRequestManager::MmaRequestManager(sc_core::sc_module_name n, MmaPipelineConfig c)
    : sc_module(n) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << input << in_valid << out_ready << impl_->changed;
}
MmaRequestManager::~MmaRequestManager() = default;
MmaStatistics MmaRequestManager::statistics() const {
  auto s   = impl_->stats;
  s.cycles = impl_->cycle;
  return s;
}
bool MmaRequestManager::legal(const MmaRequest& r) const {
  const auto [m, n, k] = r.shape;
  const auto& c        = impl_->config;
  if (!m || m > 16 || !n || n > 8 || !k || k > 64 || r.a.size() != m * k || r.b.size() != k * n ||
      r.c.size() != m * n)
    return false;

  return mma_shared_bytes(r.shape) <= c.shared.capacity &&
         reduction_frame_words(r.shape, c.dp.dp_width) <= c.local_slots();
}
bool MmaRequestManager::fits(const MmaRequest& r) const {
  if (!legal(r))
    return false;
  return shared_memory->can_allocate(mma_shared_bytes(r.shape));
}
void MmaRequestManager::drive() {
  const auto& p = *impl_;
  in_ready.write(!reset.read() && commands->free() &&
                 std::any_of(p.slots.begin(), p.slots.end(), [](const auto& s) { return !s; }) &&
                 fits(input.read()));
  out_valid.write(!reset.read() && !p.done.empty());
  MmaResponse response;
  if (!reset.read() && !p.done.empty()) {
    const auto& s = *p.slots[p.done.front()];
    response      = {s.context.shape, s.d, s.tag};
  }
  output.write(response);
}
void MmaRequestManager::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    p.cycle    = 0;
    p.sequence = 0;
    p.stats    = {};
    p.used     = {};
    p.done.clear();
    for (auto& s : p.slots)
      s.reset();
    commands->clear();
    completions->clear();
    issues->clear();
  } else {
    const auto now = p.cycle++;
    if (in_valid.read() && !legal(input.read())) {
      SC_REPORT_ERROR("tcmodel/MmaPipeline", "MMA 请求尺寸、数据长度或永久存储容量不合法");
      return;
    }
    if (out_valid.read() && out_ready.read()) {
      auto&      s   = *p.slots[p.done.front()];
      const auto ctx = s.context;
      p.stats.timings.push_back(
          {s.tag, ctx.shape, ctx.accepted, s.first_issue, s.compute_done, now});
      ++p.stats.retired;
      shared_memory->release(ctx.a);

      p.used.shared -= mma_shared_bytes(ctx.shape);

      p.slots[p.done.front()].reset();
      p.done.pop_front();
    } else if (out_valid.read())
      ++p.stats.response_stalls;
    if (in_valid.read() && in_ready.read()) {
      const auto r = input.read();
      const auto free =
          std::find_if(p.slots.begin(), p.slots.end(), [](const auto& s) { return !s; });
      MmaContext ctx;
      ctx.shape     = r.shape;
      ctx.slot      = static_cast<std::size_t>(free - p.slots.begin());
      ctx.sequence  = p.sequence++;
      ctx.accepted  = now;
      ctx.groups    = (r.shape.k + c.dp.dp_width - 1) / c.dp.dp_width;
      ctx.leaves    = std::bit_ceil(ctx.groups);
      ctx.tree_size = 2 * ctx.leaves - 1;
      ctx.a         = shared_memory->allocate(mma_shared_bytes(r.shape));
      ctx.b         = ctx.a + packed_fp16_bytes(r.a.size());
      ctx.c         = ctx.b + packed_fp16_bytes(r.b.size());
      ctx.d         = ctx.c + 4 * r.c.size();

      auto pack = [&](const std::vector<Fp16Bits>& values) {
        std::vector<std::uint32_t> words((values.size() + 1) / 2);
        for (std::size_t i = 0; i < values.size(); ++i)
          words[operand_word_index(i / 2, words.size(), c.dp.dp_width, c.operand_layout)] |=
              static_cast<std::uint32_t>(values[i]) << ((i % 2) * 16);
        return words;
      };
      shared_memory->initialize(ctx.a, pack(r.a));
      shared_memory->initialize(ctx.b, pack(r.b));
      shared_memory->initialize(ctx.c, r.c);
      Impl::Slot s;
      s.context = ctx;
      s.tag     = r.tag;
      s.d.resize(r.c.size());
      s.written.resize(r.c.size());
      *free = std::move(s);
      if (!commands->send(ctx))
        SC_REPORT_FATAL("tcmodel/MmaRequestManager", "命令队列容量预留失效");
      p.used.shared += mma_shared_bytes(r.shape);

      ++p.stats.accepted;
    } else if (in_valid.read())
      ++p.stats.admission_stalls;
    /// 完成入队只读取拍初已完成的状态；阻塞响应期间队首保持稳定。
    if (p.done.size() < c.queues.completions) {
      std::optional<std::size_t> best;
      for (std::size_t i = 0; i < p.slots.size(); ++i)
        if (p.slots[i]) {
          const auto& s = *p.slots[i];
          if (s.queued || s.compute_done == no_cycle)
            continue;
          if (!best ||
              std::pair(s.compute_done, s.context.sequence) <
                  std::pair(p.slots[*best]->compute_done, p.slots[*best]->context.sequence))
            best = i;
        }
      if (best) {
        p.done.push_back(*best);
        p.slots[*best]->queued = true;
      }
    }
    MmaIssue issue;
    for (std::size_t i = 0; i < c.engine_count() && issues->receive(issue); ++i) {
      if (issue.slot >= p.slots.size() || !p.slots[issue.slot] ||
          p.slots[issue.slot]->context.sequence != issue.sequence)
        SC_REPORT_FATAL("tcmodel/MmaRequestManager", "发射事件上下文失效");
      auto& s       = *p.slots[issue.slot];
      s.first_issue = std::min(s.first_issue, issue.cycle);
    }
    MmaCommit commit;
    for (std::size_t i = 0; i < c.shared.write_bandwidth && completions->receive(commit); ++i) {
      const auto& ctx = commit.work.context;
      if (ctx.slot >= p.slots.size() || !p.slots[ctx.slot] ||
          p.slots[ctx.slot]->context.sequence != ctx.sequence)
        SC_REPORT_FATAL("tcmodel/MmaRequestManager", "完成事件上下文失效");
      auto&      s     = *p.slots[ctx.slot];
      const auto index = commit.work.index;
      if (!commit.work.final || index >= s.d.size() || s.written[index])
        SC_REPORT_FATAL("tcmodel/MmaRequestManager", "重复或越界的 D 写入");
      s.d[index]       = commit.value;
      s.written[index] = true;
      if (++s.count == s.d.size())
        s.compute_done = commit.cycle;
    }
    auto& peak  = p.stats.peak_storage;
    peak.shared = std::max(peak.shared, p.used.shared);
    peak.local  = std::max(peak.local, p.used.local);
    p.stats.peak_contexts =
        std::max(p.stats.peak_contexts,
                 static_cast<std::size_t>(std::count_if(
                     p.slots.begin(), p.slots.end(), [](const auto& s) { return s.has_value(); })));
    p.stats.peak_commands = std::max(p.stats.peak_commands, c.queues.commands - commands->free());
    p.stats.peak_completions = std::max(p.stats.peak_completions, p.done.size());
  }
  p.occupied.write(static_cast<std::size_t>(std::count_if(
      p.slots.begin(), p.slots.end(), [](const auto& slot) { return slot.has_value(); })));
  p.finished.write(p.done.size());
  p.changed.notify(sc_core::SC_ZERO_TIME);
}
void MmaRequestManager::trace(sc_core::sc_trace_file* f) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto n = std::string(name());
  sc_core::sc_trace(f, impl_->occupied, n + ".contexts");
  sc_core::sc_trace(f, impl_->finished, n + ".completions");
}
}
