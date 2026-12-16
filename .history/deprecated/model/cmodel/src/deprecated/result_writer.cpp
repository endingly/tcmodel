#include <algorithm>
#include <tcmodel/cmodel/deprecated/result_writer.hpp>
#include <unordered_map>
#include <unordered_set>
namespace tcmodel {
struct ResultWriter::Impl {
  struct Selected {
    ComputeResult result;
    std::uint64_t due{};
    bool          leaf{};
  };
  MmaPipelineConfig                                           config;
  std::size_t                                                 credit_limit;
  std::uint64_t                                               cycle{}, tag{1};
  std::size_t                                                 next{};
  std::deque<MemoryResponse>                                  partial_acks, d_acks;
  std::deque<Selected>                                        selected;
  std::unordered_map<std::uint64_t, std::pair<MmaWork, bool>> pending;
  MmaStatistics                                               stats;
  sc_core::sc_signal<std::uint64_t>                           occupancy{"occupancy"};
  std::unordered_set<std::uint64_t>                           active_credits;
  std::uint64_t                                               next_credit{1};
  sc_core::sc_signal<std::uint64_t>                           credits_used{"credits_used"};
  explicit Impl(MmaPipelineConfig c) : config(c), credit_limit(c.credit_limit()) {}
};
ResultWriter::ResultWriter(sc_core::sc_module_name n, MmaPipelineConfig c)
    : sc_module(n),
      inputs("inputs", c.engine_count() + c.adders),
      leaf_writes("leaf_writes", c.engine_count()),
      add_writes("add_writes", c.engine_count()),
      leaf_results("leaf_results", c.engine_count()),
      add_results("add_results", c.engine_count()),
      credit_returns("credit_returns", c.engine_count()) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
ResultWriter::~ResultWriter() = default;
MmaStatistics ResultWriter::statistics() const {
  return impl_->stats;
}
void ResultWriter::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    p.cycle = 0;
    p.tag   = 1;
    p.next  = 0;
    p.selected.clear();
    p.pending.clear();
    p.partial_acks.clear();
    p.d_acks.clear();
    p.stats       = {};
    p.next_credit = 1;
    p.active_credits.clear();
    for (auto& port : credit_returns)
      port->clear();
    for (auto& in : inputs)
      in->clear();
    for (std::size_t i = 0; i < c.engine_count(); ++i) {
      leaf_writes[i]->clear();
      add_writes[i]->clear();
      leaf_results[i]->clear();
      add_results[i]->clear();
    }
    d_writes->clear();

    d_results->clear();

    completions->clear();
  } else {
    const auto      now = p.cycle++;
    ReductionCredit released;
    std::size_t     returned = 0;
    for (std::size_t k = 0; k < c.engine_count() && returned < c.reduction.return_width; ++k) {
      const auto owner = (now + k) % c.engine_count();
      while (returned < c.reduction.return_width && credit_returns[owner]->receive(released)) {
        if (!p.active_credits.erase(released.id))
          SC_REPORT_FATAL("tcmodel/ResultWriter", "重复或过期的回环令牌");
        ++returned;
      }
    }
    auto complete = [&](bool final) {
      auto&          acks  = final ? p.d_acks : p.partial_acks;
      const auto     quota = final ? c.shared.write_bandwidth : 2 * c.engine_count();
      MemoryResponse response;
      if (final) {
        for (std::size_t i = 0; i < quota && d_results->receive(response); ++i)
          acks.push_back(response);
      } else
        for (std::size_t i = 0; i < c.engine_count(); ++i) {
          if (leaf_results[i]->receive(response))
            acks.push_back(response);
          if (add_results[i]->receive(response))
            acks.push_back(response);
        }
      std::size_t sent = 0;
      for (auto it = acks.begin();
           it != acks.end() && sent < quota && (!final || completions->free());) {
        auto work = p.pending.find(it->tag);
        if (work == p.pending.end())
          SC_REPORT_FATAL("tcmodel/ResultWriter", "写回确认的任务标记不存在");
        if (final && !completions->send({work->second.first, it->value, it->cycle}))
          SC_REPORT_FATAL("tcmodel/ResultWriter", "D 完成事件容量预留失效");
        if (final && !p.active_credits.erase(work->second.first.credit))
          SC_REPORT_FATAL("tcmodel/ResultWriter", "最终结果缺少回环令牌");
        p.pending.erase(work);
        it = acks.erase(it);
        ++sent;
      }
    };
    complete(false);
    complete(true);
    std::vector<bool> leaf_used(c.engine_count()), add_used(c.engine_count());
    auto              d = c.shared.write_bandwidth;
    for (auto it = p.selected.begin(); it != p.selected.end();) {
      const auto& r = it->result;
      if (it->due > now) {
        ++it;
        continue;
      }
      bool sent = false;
      if (r.work.final) {
        if (d && d_writes->send({p.tag, r.work.context.d + 4 * r.work.index,
                                 static_cast<Fp32Bits>(r.value)})) {
          --d;
          sent = true;
        }
      } else {
        const auto owner = r.work.owner;
        if (owner >= c.engine_count())
          SC_REPORT_FATAL("tcmodel/ResultWriter", "结果所属 DP 越界");
        auto& used  = it->leaf ? leaf_used : add_used;
        auto& ports = it->leaf ? leaf_writes : add_writes;
        if (!used[owner] && ports[owner]->send({p.tag, r})) {
          used[owner] = true;
          sent        = true;
        }
      }
      if (sent) {
        p.pending.emplace(p.tag++, std::pair(r.work, it->leaf));
        it = p.selected.erase(it);
      } else {
        ++(r.work.final ? p.stats.d_write_stalls : p.stats.partial_write_stalls);
        ++it;
      }
    }
    std::size_t       pw = 2 * c.engine_count(), dw = c.shared.write_bandwidth;
    std::vector<bool> leaf_selected(c.engine_count()), add_selected(c.engine_count());
    const auto        start = p.next;
    for (std::size_t k = 0; k < inputs.size(); ++k) {
      const auto i = (start + k) % inputs.size();
      if (!inputs[i]->available())
        continue;
      const auto& head = inputs[i]->peek();
      const auto& ctx  = head.work.context;
      if (!mma_context_valid(ctx, c.dp.dp_width, c.contexts) ||
          head.work.index >= ctx.shape.m * ctx.shape.n * (head.work.final ? 1 : ctx.tree_size))
        SC_REPORT_FATAL("tcmodel/ResultWriter", "结果地址描述符无效");
      const bool leaf = i < c.engine_count();
      if (c.balanced_writeback && !head.work.final) {
        if (head.work.owner >= c.engine_count())
          SC_REPORT_FATAL("tcmodel/ResultWriter", "结果所属 DP 越界");
        if ((leaf ? leaf_selected : add_selected)[head.work.owner])
          continue;
      }
      const bool allocate = head.work.credit == 0;
      if (allocate && p.active_credits.size() >= p.credit_limit) {
        ++p.stats.credit_stalls;
        continue;
      }
      auto&      quota = head.work.final ? dw : pw;
      const auto leaves =
          static_cast<std::size_t>(std::count_if(p.selected.begin(), p.selected.end(),
                                                 [](const auto& s) { return s.leaf; })) +
          static_cast<std::size_t>(std::count_if(p.pending.begin(), p.pending.end(),
                                                 [](const auto& m) { return m.second.second; }));
      const auto used = p.selected.size() + p.pending.size();
      const auto reserve =
          c.balanced_writeback ? std::min(c.engine_count(), (c.writeback_queue - 1) / 2) : 0;
      /// 为共享加法结果保留一个写回槽，避免叶结果耗尽所有进度所需的容量。
      if (!quota || p.selected.size() + p.pending.size() >= c.writeback_queue ||
          (leaf && leaves >= c.writeback_queue - std::max<std::size_t>(1, reserve)) ||
          (!leaf && used - leaves >= c.writeback_queue - reserve)) {
        ++(head.work.final ? p.stats.d_write_stalls : p.stats.partial_write_stalls);
        continue;
      }
      ComputeResult r;
      inputs[i]->receive(r);
      if (c.balanced_writeback && !r.work.final)
        (leaf ? leaf_selected : add_selected)[r.work.owner] = true;
      if (!r.work.credit) {
        r.work.credit = p.next_credit++;
        p.active_credits.insert(r.work.credit);
      } else if (!p.active_credits.contains(r.work.credit))
        SC_REPORT_FATAL("tcmodel/ResultWriter", "计算结果引用了失效回环令牌");
      p.selected.push_back({r, now + c.writeback_latency, leaf});
      --quota;
      p.next = (i + 1) % inputs.size();
    }
    p.stats.peak_reduction_credits =
        std::max(p.stats.peak_reduction_credits, p.active_credits.size());
    p.stats.peak_writebacks =
        std::max(p.stats.peak_writebacks, p.selected.size() + p.pending.size());
  }
  p.stats.credits_in_use = p.active_credits.size();
  p.credits_used.write(p.active_credits.size());
  p.occupancy.write(p.selected.size() + p.pending.size());
}
void ResultWriter::trace(sc_core::sc_trace_file* f) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  sc_core::sc_trace(f, impl_->credits_used, std::string(name()) + ".credits_used");
  sc_core::sc_trace(f, impl_->occupancy, std::string(name()) + ".occupancy");
}
}
