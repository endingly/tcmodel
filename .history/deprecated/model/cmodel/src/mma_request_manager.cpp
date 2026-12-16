#include <algorithm>
#include <map>
#include <optional>
#include <tcmodel/cmodel/mma_request_manager.hpp>
#include "tcgen05_controller.hpp"
namespace tcmodel {
struct MmaRequestManager::Impl {
  struct Slot {
    MmaContext                 context;
    std::uint64_t              tag{}, first_issue{no_cycle}, compute_done{no_cycle};
    std::vector<Fp32Bits>      d;
    std::vector<bool>          written;
    std::size_t                count{};
    bool                       queued{}, intermediate{};
    std::uint64_t              chain_id{};
    std::optional<std::size_t> parent;
    unsigned                   released{};
  };
  struct Chain {
    TmemAllocation             h;
    Shape                      shape;
    std::size_t                next{}, steps{};
    bool                       ready{};
    std::optional<std::size_t> last;
  };
  std::map<std::uint64_t, Chain>             chains;
  std::size_t                                payload{};
  MmaPipelineConfig                          config;
  std::vector<std::optional<Slot>>           slots;
  std::deque<std::size_t>                    done;
  std::uint64_t                              cycle{}, sequence{};
  MmaStatistics                              stats;
  MmaStorageUsage                            used{};
  sc_core::sc_event                          changed;
  sc_core::sc_signal<std::uint64_t>          occupied{"occupied"}, finished{"finished"};
  std::unique_ptr<detail::Tcgen05Controller> instruction;
  explicit Impl(MmaPipelineConfig c) : config(c), slots(c.tcgen05 ? 0 : c.contexts) {
    if (c.tcgen05)
      instruction = std::make_unique<detail::Tcgen05Controller>(c);
  }
};
MmaRequestManager::MmaRequestManager(sc_core::sc_module_name n, MmaPipelineConfig c)
    : sc_module(n), tile_ready("tile_ready", c.tile_chain() ? c.contexts : 0) {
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
  if (impl_->instruction)
    return impl_->instruction->stats;
  auto s   = impl_->stats;
  s.cycles = impl_->cycle;
  return s;
}
bool MmaRequestManager::legal(const MmaRequest& r) const {
  if (r.a_source != OperandSource::smem)
    return false;
  const auto [m, n, k] = r.shape;
  const auto& c        = impl_->config;
  if (!m || m > 16 || !n || n > 8 || !k || k > 64 || r.a.size() != m * k || r.b.size() != k * n ||
      r.c.size() != (r.step || r.mode == AccumulatorMode::overwrite ? 0 : m * n))
    return false;

  if (!r.steps || r.step >= r.steps ||
      (r.mode != AccumulatorMode::overwrite && r.mode != AccumulatorMode::accumulate))
    return false;
  if (!c.use_tmem && (r.steps != 1 || r.mode == AccumulatorMode::overwrite))
    return false;
  if (r.steps > 1) {
    auto it = impl_->chains.find(r.chain_id);
    if (!r.step) {
      if (it != impl_->chains.end() || impl_->chains.size() >= 16)
        return false;
    } else if (it == impl_->chains.end() || it->second.next != r.step ||
               it->second.steps != r.steps || it->second.shape.m != m || it->second.shape.n != n ||
               r.mode == AccumulatorMode::overwrite)
      return false;
  }
  try {
    (void)c.operand_group_shape(r.shape);
  } catch (const std::invalid_argument&) {
    return false;
  }
  return c.resident_bytes(r.shape) <= c.shared.capacity &&
         c.frame_cost(r.shape) <= c.frame_capacity();
}
bool MmaRequestManager::fits(const MmaRequest& r) const {
  if (!legal(r))
    return false;
  if (impl_->config.use_tmem && (r.step ? !impl_->chains.at(r.chain_id).ready : !tmem->available()))
    return false;
  return shared_memory->can_allocate(impl_->config.resident_bytes(r.shape));
}
void MmaRequestManager::drive() {
  if (impl_->instruction)
    return impl_->instruction->drive(*this);
  const auto& p = *impl_;
  in_ready.write(!reset.read() && commands->free() &&
                 std::any_of(p.slots.begin(), p.slots.end(), [](const auto& s) { return !s; }) &&
                 fits(input.read()));
  out_valid.write(!reset.read() && !p.done.empty());
  MmaResponse response;
  if (!reset.read() && !p.done.empty()) {
    const auto& s = *p.slots[p.done.front()];
    response      = {s.context.shape, s.intermediate ? std::vector<Fp32Bits>{} : s.d, s.tag};
  }
  output.write(response);
}
void MmaRequestManager::tick() {
  if (auto& controller = impl_->instruction) {
    controller->tick(*this);
    impl_->occupied.write(controller->occupied());
    impl_->finished.write(controller->finished());
    impl_->changed.notify(sc_core::SC_ZERO_TIME);
    return;
  }
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    p.cycle    = 0;
    p.sequence = 0;
    p.stats    = {};
    p.used     = {};
    p.done.clear();
    p.chains.clear();
    p.payload = 0;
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
          {s.tag, ctx.shape, ctx.accepted, s.first_issue, s.compute_done, now, ctx.sequence});
      ++p.stats.retired;
      shared_memory->release(ctx.a);

      p.used.shared -= c.resident_bytes(ctx.shape);
      if (c.use_tmem && !s.intermediate) {
        tmem->release(ctx.allocation);
        p.stats.tmem_exported_words += s.d.size();
        p.payload -= 4 * s.d.size();
      }

      if (c.tile_chain() && s.intermediate) {
        // 父项退休即已确认全部写。撤销所有引用，避免槽号复用造成假依赖。
        for (auto& child : p.slots)
          if (child && child->parent == ctx.slot)
            child->parent.reset();
        auto chain = p.chains.find(s.chain_id);
        if (chain != p.chains.end() && chain->second.last == ctx.slot)
          chain->second.last.reset();
      }
      p.slots[p.done.front()].reset();
      p.done.pop_front();
    } else if (out_valid.read())
      ++p.stats.response_stalls;
    if (in_valid.read() && in_ready.read()) {
      const auto r = input.read();
      const auto free =
          std::find_if(p.slots.begin(), p.slots.end(), [](const auto& s) { return !s; });
      MmaContext ctx;
      Impl::Slot s;
      ctx.shape     = r.shape;
      ctx.slot      = static_cast<std::size_t>(free - p.slots.begin());
      ctx.sequence  = p.sequence++;
      ctx.accepted  = now;
      ctx.groups    = (r.shape.k + c.dp.dp_width - 1) / c.dp.dp_width;
      ctx.leaves    = std::bit_ceil(ctx.groups);
      ctx.tree_size = 2 * ctx.leaves - 1;
      ctx.a         = shared_memory->allocate(c.resident_bytes(r.shape));
      ctx.b         = ctx.a + packed_fp16_bytes(r.a.size());
      ctx.c         = ctx.b + packed_fp16_bytes(r.b.size());
      ctx.d         = ctx.c + 4 * r.c.size();

      auto pack = [&](const std::vector<Fp16Bits>& values, std::size_t stride) {
        std::vector<std::uint32_t> words((values.size() + 1) / 2);
        for (std::size_t i = 0; i < values.size(); ++i) {
          const auto offset = operand_element_address(0, i, values.size(), c.dp.reference_width(),
                                                      c.operand_layout, stride);
          words[offset / 4] |= static_cast<std::uint32_t>(values[i]) << ((offset % 4) * 8);
        }
        return words;
      };
      shared_memory->initialize(ctx.a, pack(r.a, r.shape.k));
      shared_memory->initialize(ctx.b, pack(r.b, 0));
      if (c.use_tmem) {
        ctx.c = ctx.d = 0;
        ctx.overwrite = r.mode == AccumulatorMode::overwrite;
        ctx.layout    = {0, 0, r.shape.m, r.shape.n};
        if (!r.step) {
          ctx.allocation = tmem->reserve(ctx.sequence);
          p.payload += 4 * r.shape.m * r.shape.n;
          p.stats.peak_tmem_payload = std::max(p.stats.peak_tmem_payload, p.payload);
          if (!ctx.overwrite) {
            tmem->initialize(ctx.allocation, ctx.layout, r.c);
            p.stats.tmem_initialized_words += r.c.size();
          }
          if (r.steps > 1)
            p.chains.emplace(r.chain_id,
                             Impl::Chain{ctx.allocation, r.shape, 1, r.steps, false, ctx.slot});
        } else {
          auto& chain = p.chains.at(r.chain_id);
          if (c.tile_chain()) {
            ctx.successor = true;
            s.parent      = chain.last;
            if (s.parent && p.slots[*s.parent]->compute_done == no_cycle)
              ++p.stats.chain_overlap;
            chain.last = ctx.slot;
          }
          ctx.allocation = chain.h;
          chain.ready    = false;
          if (++chain.next == r.steps)
            p.chains.erase(r.chain_id);
        }
      } else
        shared_memory->initialize(ctx.c, r.c);
      s.context      = ctx;
      s.tag          = r.tag;
      s.chain_id     = r.chain_id;
      s.intermediate = r.step + 1 < r.steps;
      if (!s.intermediate)
        s.d.resize(r.shape.m * r.shape.n);
      s.written.resize(r.shape.m * r.shape.n);
      *free = std::move(s);
      if (!commands->send(ctx))
        SC_REPORT_FATAL("tcmodel/MmaRequestManager", "命令队列容量预留失效");
      p.used.shared += c.resident_bytes(r.shape);

      ++p.stats.accepted;
    } else if (in_valid.read()) {
      if (input.read().step && !p.chains.at(input.read().chain_id).ready)
        ++p.stats.tmem_chain_wait;
      ++p.stats.admission_stalls;
    }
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
    for (std::size_t i = 0; i < c.cd_writes() && completions->receive(commit); ++i) {
      const auto& ctx = commit.work.context;
      if (ctx.slot >= p.slots.size() || !p.slots[ctx.slot] ||
          p.slots[ctx.slot]->context.sequence != ctx.sequence)
        SC_REPORT_FATAL("tcmodel/MmaRequestManager", "完成事件上下文失效");
      auto&      s     = *p.slots[ctx.slot];
      const auto index = commit.work.index;
      if (!commit.work.final || index >= s.written.size() || s.written[index])
        SC_REPORT_FATAL("tcmodel/MmaRequestManager", "重复或越界的 D 写入");
      if (!s.intermediate && !c.tmem.tag_ack)
        s.d[index] = commit.value;
      s.written[index] = true;
      if (c.tile_chain() && s.intermediate) {
        // 最多八个写确认位，边缘子块只包含真实输出。
        const auto [m, n, k] = ctx.shape;
        const auto row = (index / n) / 4 * 4, col = (index % n) / 2 * 2;
        bool       complete = true;
        for (auto i = row; i < std::min(m, row + 4); ++i)
          for (auto j = col; j < std::min(n, col + 2); ++j)
            complete &= s.written[i * n + j];
        if (complete) {
          const auto tile = MmaContext::tile_index(row, col);
          s.released |= 1U << tile;
          ++p.stats.tile_releases;
          if (!tile) {
            auto& chain = p.chains.at(s.chain_id);
            if (chain.last != ctx.slot || chain.h != ctx.allocation)
              SC_REPORT_FATAL("tcmodel/MmaRequestManager", "子块依赖代次错误");
            chain.ready = true;
          }
        }
      }
      if (++s.count == s.written.size()) {
        if (!s.intermediate && c.tmem.tag_ack)
          s.d = tmem->snapshot(s.context.allocation, s.context.layout);
        s.compute_done = commit.cycle;
        // 收齐写确认后才允许后继命令读取，不从宿主快照转发。
        if (s.intermediate && !c.tile_chain())
          p.chains.at(s.chain_id).ready = true;
      }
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
  for (std::size_t i = 0; i < tile_ready.size(); ++i) {
    const auto& slot = p.slots[i];
    tile_ready[i].write(!slot ? 0 : slot->parent ? p.slots[*slot->parent]->released : 0xffffU);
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
