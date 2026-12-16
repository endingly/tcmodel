#include <algorithm>
#include <array>
#include <deque>

#include <optional>
#include <stdexcept>
#include <tcmodel/cmodel/deprecated/dp_reduction_store.hpp>
namespace tcmodel {
/** @brief 所有数据和预留由本模块独占，外部只能通过寄存事务访问。 */
struct DpReductionStore::Impl {
  enum class State { free, reserved, writing, valid, reading };
  struct Cell {
    State            state{State::free};
    std::uint64_t    generation{};
    std::size_t      node{};
    Fp32Bits         value{};
    LocalFrameHandle frame;
  };
  struct Frame {
    LocalFrame             descriptor;
    std::vector<LocalSlot> nodes;
    std::size_t            next_leaf{}, live{};
    std::uint64_t          generation{};
    bool                   valid{};
  };
  struct Write {
    LocalWriteRequest request;
    std::uint64_t     due{};
    bool              committed{}, notified{};
  };
  struct Read {
    LocalReadResponse        response;
    std::vector<std::size_t> cells;
    std::uint64_t            due{};
  };
  MmaPipelineConfig                 config;
  std::size_t                       owner{}, credit{};
  std::uint64_t                     cycle{};
  std::vector<Cell>                 cells;
  std::vector<Frame>                frames;
  std::vector<bool>                 free;
  std::size_t                       admission{}, free_count{};
  std::array<std::deque<Write>, 2>  writes;
  std::deque<Read>                  reads;
  LocalReductionStatistics          stats;
  sc_core::sc_signal<std::uint64_t> occupied{"occupied"}, allocated{"reserved_count"},
      frame_count{"frame_count"}, free_slots{"free_slots"};
  sc_core::sc_vector<sc_core::sc_signal<bool>>          rv, wv, cv;
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> ra, wa, ca, rt, wt, ct, rg, wg, cg, rf, wf,
      cf, re, we, ce;
  sc_core::sc_vector<sc_core::sc_signal<std::uint32_t>> rd, wd, cd;
  Impl(MmaPipelineConfig c, std::size_t id)
      : config(c),
        owner(id),
        credit(c.local_slots()),
        cells(c.local_slots()),
        frames(c.local_slots()),
        free(c.local_slots(), true),
        free_count(c.local_slots()),
        rv("read_valid", 2),
        wv("write_valid", 2),
        cv("commit_valid", 2),
        ra("read_slot", 2),
        wa("write_slot", 2),
        ca("commit_slot", 2),
        rt("read_node", 2),
        wt("write_node", 2),
        ct("commit_node", 2),
        rg("read_generation", 2),
        wg("write_generation", 2),
        cg("commit_generation", 2),
        rf("read_frame", 2),
        wf("write_frame", 2),
        cf("commit_frame", 2),
        re("read_frame_epoch", 2),
        we("write_frame_epoch", 2),
        ce("commit_frame_epoch", 2),
        rd("read_value", 2),
        wd("write_value", 2),
        cd("commit_value", 2) {
    for (auto& frame : frames)
      frame.nodes.resize(2 * (64 / c.dp.dp_width) - 1);
  }
  [[noreturn]] static void fail(const char* reason) {
    SC_REPORT_FATAL("tcmodel/DpReductionStore", reason);
    throw std::logic_error(reason);
  }
  void validate_work(const MmaWork& w) const {
    if (!mma_context_valid(w.context, config.dp.dp_width, config.contexts) || w.owner != owner ||
        w.index >= w.context.shape.m * w.context.shape.n * (w.final ? 1 : w.context.tree_size))
      fail("局部任务的上下文、节点或 DP 无效");
  }
  Frame& frame(const MmaWork& w) {
    validate_work(w);
    if (w.frame.index >= frames.size())
      fail("局部帧索引越界");
    auto&      f      = frames[w.frame.index];
    const auto output = w.final ? w.index : w.index / w.context.tree_size;
    if (!f.valid || f.generation != w.frame.generation ||
        f.descriptor.context.sequence != w.context.sequence || f.descriptor.output != output)
      fail("局部帧代次或任务关联失效");
    return f;
  }
  Cell& checked(const MmaWork& w, State state) {
    (void)frame(w);
    if (w.owner != owner || w.local.index >= cells.size())
      fail("局部结果的 DP 或槽号无效");
    auto& c = cells[w.local.index];
    if (c.frame != w.frame || c.generation != w.local.generation || c.node != w.index ||
        c.state != state)
      fail("局部结果代次、节点或预留状态失效");
    return c;
  }
  void observe() {
    stats.occupied     = 0;
    stats.reserved     = 0;
    stats.frames       = 0;
    stats.reserved     = admission;
    stats.free_slots   = free_count;
    std::size_t excess = 0;
    for (const auto& f : frames)
      if (f.valid) {
        ++stats.frames;
        const auto minimum = reduction_frame_words(f.descriptor.context.shape, config.dp.dp_width);
        excess += f.live > minimum ? f.live - minimum : 0;
      }
    for (const auto& c : cells)
      stats.occupied += c.state != State::free;
    stats.peak_over_minimum = std::max(stats.peak_over_minimum, excess);
    stats.peak_occupied     = std::max(stats.peak_occupied, stats.occupied);
    stats.peak_reserved     = std::max(stats.peak_reserved, stats.reserved);
    stats.peak_frames       = std::max(stats.peak_frames, stats.frames);
    occupied.write(stats.occupied);
    allocated.write(stats.reserved);
    frame_count.write(stats.frames);
    free_slots.write(stats.free_slots);
  }
};
DpReductionStore::DpReductionStore(sc_core::sc_module_name n, MmaPipelineConfig c,
                                   std::size_t owner)
    : sc_module(n) {
  c.validate();
  if (owner >= c.engine_count())
    throw std::invalid_argument("局部存储所属 DP 越界");
  impl_ = std::make_unique<Impl>(c, owner);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
DpReductionStore::~DpReductionStore() = default;
LocalReductionStatistics DpReductionStore::statistics() const {
  return impl_->stats;
}
void DpReductionStore::tick() {
  auto& p     = *impl_;
  using State = Impl::State;
  for (auto& v : p.rv)
    v.write(false);
  for (auto& v : p.wv)
    v.write(false);
  for (auto& v : p.cv)
    v.write(false);
  if (reset.read()) {
    p.cells.assign(p.cells.size(), {});
    for (auto& f : p.frames) {
      f.valid      = false;
      f.generation = 0;
      f.live = f.next_leaf = 0;
      std::fill(f.nodes.begin(), f.nodes.end(), LocalSlot{});
    }
    std::fill(p.free.begin(), p.free.end(), true);
    p.free_count = p.free.size();
    p.admission  = 0;
    p.reads.clear();
    for (auto& q : p.writes)
      q.clear();
    p.cycle  = 0;
    p.credit = p.cells.size();
    p.stats  = {};
    frames->clear();
    releases->clear();
    frame_results->clear();
    capacity->clear();
    reservations->clear();
    reserved->clear();
    reads->clear();
    read_results->clear();
    leaf_writes->clear();
    add_writes->clear();
    leaf_results->clear();
    add_results->clear();
    leaf_commits->clear();
    add_commits->clear();
    p.observe();
    return;
  }
  const auto now = p.cycle++;
  /// 读取仅查看拍初已提交节点；双写同址由独占槽句柄协议拒绝。
  if (reads->available() && p.reads.size() < p.config.local.pending) {
    const auto& r = reads->peek();
    p.validate_work(r.work);
    const auto node = r.work.index % r.work.context.tree_size;
    const auto expected =
        r.work.final ? 1U
        : node < r.work.context.leaves - 1
            ? static_cast<unsigned>((mma_node_active(2 * node + 1, r.work.context) ? 1 : 0) |
                                    (mma_node_active(2 * node + 2, r.work.context) ? 2 : 0))
            : 0U;
    if (r.mask != expected || !expected)
      Impl::fail("局部读取的子节点掩码无效");
    auto&      f = p.frame(r.work);
    Impl::Read flight;
    flight.response = {r.tag, r.work, 0, 0, r.mask, now, r.trigger_cycle};
    flight.due      = now + p.config.local.read_latency;
    bool ready      = true;
    for (unsigned bit : {1U, 2U}) {
      if (!(r.mask & bit))
        continue;
      const auto node =
          r.work.final ? r.work.index * r.work.context.tree_size
                       : (r.work.index / r.work.context.tree_size) * r.work.context.tree_size +
                             2 * (r.work.index % r.work.context.tree_size) + (bit == 1 ? 1 : 2);
      const auto handle = f.nodes[node % r.work.context.tree_size];
      if (handle.index >= p.cells.size() || p.cells[handle.index].state != State::valid) {
        ready = false;
        break;
      }
      auto child  = r.work;
      child.final = false;
      child.index = node;
      child.local = handle;
      (void)p.checked(child, State::valid);
      flight.cells.push_back(handle.index);
      (bit == 1 ? flight.response.a : flight.response.b) = p.cells[handle.index].value;
    }
    if (ready) {
      LocalReadRequest consumed;
      reads->receive(consumed);
      for (std::size_t i = 0; i < flight.cells.size(); ++i) {
        auto& c = p.cells[flight.cells[i]];
        c.state = State::reading;
        p.rv[i].write(true);
        p.ra[i].write(flight.cells[i]);
        p.rt[i].write(c.node);
        p.rg[i].write(c.generation);
        p.rf[i].write(c.frame.index);
        p.re[i].write(c.frame.generation);
        p.rd[i].write(c.value);
      }
      p.stats.reads += flight.cells.size();
      p.reads.push_back(std::move(flight));
    } else
      ++p.stats.read_stalls;
  } else if (reads->available())
    ++p.stats.read_stalls;
  /// 子槽在快照交付时回收；父结果直接占据其中一个子槽，满容量也可归约。
  if (!p.reads.empty() && p.reads.front().due <= now && read_results->free()) {
    auto r = std::move(p.reads.front());
    p.reads.pop_front();
    if (!r.response.work.final && r.cells.size() == 2 && r.response.trigger_cycle != no_cycle) {
      const auto latency = now - r.response.trigger_cycle;
      ++p.stats.feedback_samples;
      p.stats.feedback_total += latency;
      p.stats.feedback_min = std::min(p.stats.feedback_min, latency);
      p.stats.feedback_max = std::max(p.stats.feedback_max, latency);
    }
    auto& f = p.frame(r.response.work);
    for (auto i : r.cells) {
      auto& cell                                             = p.cells[i];
      f.nodes[cell.node % r.response.work.context.tree_size] = {};
      cell.state                                             = State::free;
      cell.frame                                             = {};
      p.free[i]                                              = true;
      ++p.free_count;
      --f.live;
    }
    if (!r.response.work.final) {
      const auto index = r.cells.front();
      auto&      cell  = p.cells[index];
      cell.state       = State::reserved;
      cell.frame       = r.response.work.frame;
      cell.node        = r.response.work.index;
      ++cell.generation;
      r.response.work.local                                  = {index, cell.generation};
      f.nodes[cell.node % r.response.work.context.tree_size] = r.response.work.local;
      p.free[index]                                          = false;
      --p.free_count;
      ++f.live;
    }
    read_results->send(r.response);
  }
  /// 写入到期固定提交，确认阻塞只保留响应，不重复更新数据。
  for (std::size_t port = 0; port < 2; ++port) {
    auto& q = p.writes[port];
    for (auto& w : q)
      if (!w.committed && w.due == now) {
        auto& c     = p.checked(w.request.result.work, State::writing);
        c.value     = static_cast<Fp32Bits>(w.request.result.value);
        c.state     = State::valid;
        w.committed = true;
        p.cv[port].write(true);
        p.ca[port].write(w.request.result.work.local.index);
        p.ct[port].write(c.node);
        p.cg[port].write(c.generation);
        p.cf[port].write(c.frame.index);
        p.ce[port].write(c.frame.generation);
        p.cd[port].write(c.value);
      }
    auto& notifications = port == 0 ? leaf_commits : add_commits;
    for (auto& w : q)
      if (w.committed && !w.notified) {
        if (notifications->send(
                {w.request.result.work, static_cast<Fp32Bits>(w.request.result.value), w.due}))
          w.notified = true;
        break;
      }
    auto& result = port == 0 ? leaf_results : add_results;
    if (!q.empty() && q.front().committed && q.front().notified) {
      const auto& w = q.front();
      if (result->send({w.request.tag, 4 * w.request.result.work.local.index,
                        static_cast<Fp32Bits>(w.request.result.value), w.due}))
        q.pop_front();
      else
        ++p.stats.write_stalls;
    }
    auto&             source = port == 0 ? leaf_writes : add_writes;
    LocalWriteRequest w;
    if (q.size() < p.config.local.pending && source->receive(w)) {
      if (w.result.work.final)
        Impl::fail("最终 D 不应写回局部归约存储");
      auto& c = p.checked(w.result.work, State::reserved);
      c.state = State::writing;
      q.push_back({w, now + p.config.local.write_latency, false});
      ++p.stats.writes;
      p.wv[port].write(true);
      p.wa[port].write(w.result.work.local.index);
      p.wt[port].write(c.node);
      p.wg[port].write(c.generation);
      p.wf[port].write(c.frame.index);
      p.we[port].write(c.frame.generation);
      p.wd[port].write(static_cast<Fp32Bits>(w.result.value));
    } else if (source->available())
      ++p.stats.write_stalls;
  }
  /// 最终任务接收了根与 C 后释放整帧；信用通过独立通道归还准入调度器。
  LocalFrame released;
  if (releases->receive(released)) {
    MmaWork work{released.context, released.output, true};
    work.owner = p.owner;
    work.frame = released.handle;
    auto& f    = p.frame(work);
    if (f.live)
      Impl::fail("释放仍有有效或在途节点的局部帧");
    const auto budget = reduction_frame_words(f.descriptor.context.shape, p.config.dp.dp_width);
    p.credit += budget;
    p.admission -= budget;
    f.valid = false;
  }
  if (p.credit && capacity->send({p.credit}))
    p.credit = 0;
  /// 新帧只消耗逻辑准入预算；物理槽由所有已准入帧动态共用。
  if (frames->available() && frame_results->free()) {
    const auto& r = frames->peek();
    if (!mma_context_valid(r.context, p.config.dp.dp_width, p.config.contexts) ||
        r.output >= r.context.shape.m * r.context.shape.n ||
        (r.output / r.context.shape.n) % p.config.rows * p.config.columns +
                (r.output % r.context.shape.n) % p.config.columns !=
            p.owner)
      Impl::fail("局部帧描述无效");
    const auto count = reduction_frame_words(r.context.shape, p.config.dp.dp_width);
    const auto found =
        std::find_if(p.frames.begin(), p.frames.end(), [](const auto& f) { return !f.valid; });
    if (found == p.frames.end() || count > p.cells.size() - p.admission)
      Impl::fail("输出帧准入信用失效");
    auto& f = *found;
    f.valid = true;
    ++f.generation;
    f.live = f.next_leaf = 0;
    std::fill(f.nodes.begin(), f.nodes.end(), LocalSlot{});
    f.descriptor        = r;
    f.descriptor.handle = {static_cast<std::size_t>(found - p.frames.begin()), f.generation};
    LocalFrame consumed;
    frames->receive(consumed);
    frame_results->send(f.descriptor);
    p.admission += count;
  }
  if (reservations->available() && reserved->free()) {
    auto  work = reservations->peek();
    auto& f    = p.frame(work);
    if (work.final ||
        work.index % work.context.tree_size != work.context.leaves - 1 + f.next_leaf ||
        f.next_leaf >= work.context.groups)
      Impl::fail("叶结果未按 K 批次顺序预留");
    const auto available = std::find(p.free.begin(), p.free.end(), true);
    if (available != p.free.end()) {
      const auto index = static_cast<std::size_t>(available - p.free.begin());
      auto&      cell  = p.cells[index];
      cell.state       = State::reserved;
      cell.node        = work.index;
      cell.frame       = work.frame;
      ++cell.generation;
      work.local                                  = {index, cell.generation};
      f.nodes[cell.node % work.context.tree_size] = work.local;
      p.free[index]                               = false;
      --p.free_count;
      ++f.live;
      ++f.next_leaf;
      MmaWork consumed;
      reservations->receive(consumed);
      reserved->send(work);
    } else
      ++p.stats.reservation_stalls;
  }
  p.observe();
}
void DpReductionStore::trace(sc_core::sc_trace_file* f) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto& p    = *impl_;
  const auto  root = std::string(name());
  sc_core::sc_trace(f, p.occupied, root + ".occupied");
  sc_core::sc_trace(f, p.allocated, root + ".reserved");
  sc_core::sc_trace(f, p.frame_count, root + ".frames");
  sc_core::sc_trace(f, p.free_slots, root + ".free");
  auto ports = [&](const std::string& kind, const auto& valid, const auto& slot, const auto& node,
                   const auto& generation, const auto& value, const auto& frame,
                   const auto& epoch) {
    for (std::size_t i = 0; i < 2; ++i) {
      const auto n = root + "." + kind + ".port" + std::to_string(i);
      sc_core::sc_trace(f, valid[i], n + ".valid");
      sc_core::sc_trace(f, slot[i], n + ".slot");
      sc_core::sc_trace(f, node[i], n + ".node");
      sc_core::sc_trace(f, generation[i], n + ".generation");
      sc_core::sc_trace(f, value[i], n + ".value");
      sc_core::sc_trace(f, frame[i], n + ".frame");
      sc_core::sc_trace(f, epoch[i], n + ".frame_epoch");
    }
  };
  ports("read", p.rv, p.ra, p.rt, p.rg, p.rd, p.rf, p.re);
  ports("write", p.wv, p.wa, p.wt, p.wg, p.wd, p.wf, p.we);
  ports("commit", p.cv, p.ca, p.ct, p.cg, p.cd, p.cf, p.ce);
}
}
