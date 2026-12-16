#include <algorithm>
#include <optional>
#include <stdexcept>
#include <tcmodel/cmodel/deprecated/local_reduction_controller.hpp>
namespace tcmodel {
/** @brief 固定条目保存状态；一拍只选择一个父读取，不遍历无关上下文树。 */
struct LocalReductionController::Impl {
  struct Node {
    bool          committed{}, available{}, queued{}, ready{};
    std::uint64_t cycle{}, credit{}, due{};
  };
  struct Frame {
    MmaContext        context;
    LocalFrameHandle  handle;
    std::size_t       output{};
    bool              active{};
    std::vector<Node> nodes;
  };
  struct Pending {
    LocalReadRequest request;
  };
  MmaPipelineConfig                   config;
  std::size_t                         owner{}, next_frame{}, next_port{};
  std::uint64_t                       cycle{};
  std::vector<Frame>                  frames;
  std::vector<std::optional<Pending>> pending;
  std::vector<std::uint64_t>          generations;
  LocalControlStatistics              stats;
  sc_core::sc_signal<std::uint64_t>   ready{"ready_count"}, reading{"read_count"};
  Impl(MmaPipelineConfig c, std::size_t id)
      : config(c),
        owner(id),
        frames(c.local_slots()),
        pending(c.local.pending),
        generations(c.local.pending) {
    for (auto& f : frames)
      f.nodes.resize(2 * (64 / c.dp.dp_width) - 1);
  }
  [[noreturn]] static void fail(const char* reason) {
    SC_REPORT_FATAL("tcmodel/LocalReductionController", reason);
    throw std::logic_error(reason);
  }
  void observe() {
    stats.ready = stats.pending = 0;
    for (const auto& f : frames)
      if (f.active)
        for (const auto& n : f.nodes)
          stats.ready += n.ready;
    for (const auto& p : pending)
      stats.pending += p.has_value();
    stats.peak_ready   = std::max(stats.peak_ready, stats.ready);
    stats.peak_pending = std::max(stats.peak_pending, stats.pending);
    ready.write(stats.ready);
    reading.write(stats.pending);
  }
};
LocalReductionController::LocalReductionController(sc_core::sc_module_name name,
                                                   MmaPipelineConfig c, std::size_t owner)
    : sc_module(name) {
  c.validate();
  if (owner >= c.engine_count())
    throw std::invalid_argument("局部控制器所属 DP 越界");
  impl_ = std::make_unique<Impl>(c, owner);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
LocalReductionController::~LocalReductionController() = default;
LocalControlStatistics LocalReductionController::statistics() const {
  return impl_->stats;
}
void LocalReductionController::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    p.cycle = p.next_frame = p.next_port = 0;
    p.stats                              = {};
    for (auto& f : p.frames) {
      f.active = false;
      f.handle = {};
      std::fill(f.nodes.begin(), f.nodes.end(), Impl::Node{});
    }
    for (auto& q : p.pending)
      q.reset();
    std::fill(p.generations.begin(), p.generations.end(), 0);
    leaf_commits->clear();
    add_commits->clear();
    reads->clear();
    read_results->clear();
    tasks->clear();
    credit_returns->clear();
    p.observe();
    return;
  }
  const auto now = p.cycle++;
  /// 快照通道承担结果保持；下游阻塞时不另建无限制数值队列。
  if (read_results->available() && tasks->free()) {
    const auto& r     = read_results->peek();
    const auto  index = r.tag % c.local.pending;
    if (!p.pending[index] || p.pending[index]->request.tag != r.tag ||
        p.pending[index]->request.work.frame != r.work.frame ||
        p.pending[index]->request.work.index != r.work.index)
      Impl::fail("局部读响应代次或父任务失效");
    const auto& f = p.frames[r.work.frame.index];
    if (!f.active || f.handle != r.work.frame)
      Impl::fail("局部响应引用已释放的控制帧");
    tasks->send({r.work, r.a, r.b, r.mask});
    LocalReadResponse consumed;
    read_results->receive(consumed);
    p.pending[index].reset();
    if (r.work.final)
      p.frames[r.work.frame.index].active = false;
  }
  /// 两个提交端独立接收；先更新临时下一状态，再做一次父读取选择。
  const auto begin = p.next_port;
  for (std::size_t k = 0; k < 2; ++k) {
    const auto port  = (begin + k) % 2;
    auto&      input = port == 0 ? leaf_commits : add_commits;
    if (!input->available())
      continue;
    if (!credit_returns->free()) {
      ++p.stats.credit_stalls;
      continue;
    }
    MmaCommit event;
    input->receive(event);
    const auto& w = event.work;
    if (!mma_context_valid(w.context, c.dp.dp_width, c.contexts) || w.owner != p.owner || w.final ||
        w.frame.index >= p.frames.size() || !w.frame.generation || !w.credit ||
        w.index >= w.context.shape.m * w.context.shape.n * w.context.tree_size)
      Impl::fail("局部提交事件描述无效");
    auto& f = p.frames[w.frame.index];
    if (f.handle != w.frame) {
      if (f.active || w.frame.generation <= f.handle.generation)
        Impl::fail("局部提交引用过期或仍在使用的控制帧");
      f.context = w.context;
      f.handle  = w.frame;
      f.output  = w.index / w.context.tree_size;
      f.active  = true;
      std::fill(f.nodes.begin(), f.nodes.end(), Impl::Node{});
    }
    if (!f.active || f.output != w.index / w.context.tree_size ||
        f.context.sequence != w.context.sequence)
      Impl::fail("局部提交的输出关联失效");
    const auto node = w.index % w.context.tree_size;
    auto&      n    = f.nodes[node];
    if (n.committed)
      Impl::fail("重复的局部节点提交");
    n.committed = n.available = true;
    n.cycle                   = event.cycle;
    if (node == 0) {
      n.ready  = true;
      n.credit = w.credit;
      n.due    = event.cycle + c.local.control_latency;
    } else {
      const auto parent = (node - 1) / 2, left = 2 * parent + 1, right = left + 1;
      const auto la = mma_node_active(left, w.context), ra = mma_node_active(right, w.context);
      auto&      target = f.nodes[parent];
      if (!target.queued && (!la || f.nodes[left].available) && (!ra || f.nodes[right].available)) {
        target.queued = target.ready = true;
        target.credit                = w.credit;
        target.due = std::max(la ? f.nodes[left].cycle : 0, ra ? f.nodes[right].cycle : 0) +
                     c.local.control_latency;
      } else
        credit_returns->send({w.credit});
    }
    ++p.stats.events;
    p.next_port = (port + 1) % 2;
  }
  auto free = std::find_if(p.pending.begin(), p.pending.end(), [](const auto& q) { return !q; });
  bool selected = false, eligible = false;
  for (std::size_t offset = 0; offset < p.frames.size(); ++offset) {
    const auto id = (p.next_frame + offset) % p.frames.size();
    auto&      f  = p.frames[id];
    if (!f.active)
      continue;
    auto node = std::find_if(f.nodes.begin(),
                             f.nodes.begin() + static_cast<std::ptrdiff_t>(f.context.tree_size),
                             [&](const auto& n) { return n.ready && n.due <= now; });
    if (node == f.nodes.begin() + static_cast<std::ptrdiff_t>(f.context.tree_size))
      continue;
    eligible = true;
    if (free == p.pending.end() || !reads->free())
      break;
    const auto target = static_cast<std::size_t>(node - f.nodes.begin());
    const bool final  = target == 0 && node->committed;
    MmaWork    work{f.context, final ? f.output : f.output * f.context.tree_size + target, final,
                 node->credit};
    work.owner = p.owner;
    work.frame = f.handle;
    const auto mask =
        final ? 1U
              : static_cast<unsigned>((mma_node_active(2 * target + 1, f.context) ? 1 : 0) |
                                      (mma_node_active(2 * target + 2, f.context) ? 2 : 0));
    const auto       index   = static_cast<std::size_t>(free - p.pending.begin());
    const auto       tag     = ++p.generations[index] * c.local.pending + index;
    const auto       trigger = node->due - c.local.control_latency;
    LocalReadRequest request{tag, work, mask, trigger};
    if (!reads->send(request))
      Impl::fail("局部读端口预留失效");
    *free       = Impl::Pending{request};
    node->ready = false;
    if (final)
      node->available = false;
    else {
      if (mask & 1)
        f.nodes[2 * target + 1].available = false;
      if (mask & 2)
        f.nodes[2 * target + 2].available = false;
    }
    p.next_frame = (id + 1) % p.frames.size();
    selected     = true;
    break;
  }
  if (eligible && !selected)
    ++p.stats.selection_stalls;
  p.observe();
  if (p.stats.ready == 0 && p.stats.pending == 0 &&
      std::any_of(p.frames.begin(), p.frames.end(), [](const auto& f) { return f.active; }))
    ++p.stats.dependency_stalls;
}
void LocalReductionController::trace(sc_core::sc_trace_file* file) const {
  if (!file)
    throw std::invalid_argument("波形文件不能为空");
  const auto root = std::string(name());
  sc_core::sc_trace(file, impl_->ready, root + ".ready");
  sc_core::sc_trace(file, impl_->reading, root + ".pending");
}
}
