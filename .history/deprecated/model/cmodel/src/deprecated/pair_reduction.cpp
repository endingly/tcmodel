#include "pair_reduction.hpp"

#include <algorithm>

namespace tcmodel {
HierarchicalReduction::Impl::PairTree::PairTree(Impl& shared)
    : core(shared),
      arbiters(shared.c.adders),
      writes(shared.c.tmem.tag_ack ? 0 : shared.c.writeback_queue),
      base{0, shared.c.adders - 16, shared.c.adders - 8, shared.c.adders - 4} {}

void HierarchicalReduction::Impl::PairTree::clear() {
  grant        = 0;
  contenders   = 0;
  entry_busy   = 0;
  output_depth = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    head_k[i]     = 0;
    head_depth[i] = 0;
    head_left[i]  = 0;
  }

  for (auto& o : buffers) {
    o.tails.clear();
    o.l0_order.clear();
    for (std::size_t l = 0; l < 3; ++l) {
      auto& store = o.stores[l];
      store       = {};
      store.data.resize(core.c.hierarchy.cells(l));
    }
    for (auto& q : o.fifo)
      q.clear();
  }

  for (auto& a : arbiters)
    a = {};
  for (auto& w : writes)
    w.reset();

  next_cluster = next_d = 0;
}

// L1 已取走旧队首。只可转发本沿开始前已有的独立末项，每 DP 共用一个 L1 写口。
void HierarchicalReduction::Impl::PairTree::forward_tails(std::array<bool, 16>& written) {
  for (std::size_t i = 0; i < core.owners.size(); ++i) {
    auto& o = buffers[i];
    if (o.l0_order.empty() || !o.l0_order.front())
      continue;
    require(!o.tails.empty(), "L0 末项顺序位没有数据");
    if (o.fifo[0].size() >= core.c.hierarchy.fifo[1]) {
      ++core.stats.levels[0].backpressure;
      continue;
    }
    const auto& tail  = o.tails.front();
    auto        value = tail.payload;
    if (core.c.hierarchy.l0_tail_share) {
      auto& store = o.stores[0];
      store.access(1, core.c.hierarchy.l0_ports());
      const auto slot = static_cast<std::size_t>(tail.payload);
      require(slot < store.data.size() && store.data[slot], "末项槽号无效");
      value = *store.data[slot];
      store.data[slot].reset();
      ++core.stats.bounded.l0_reuse_reads;
    }
    o.fifo[0].push_back({tail.work, value});
    o.tails.pop_front();
    o.l0_order.pop_front();
    written[i] = true;
    ++core.stats.bounded.l0_tail_sent;
  }
}

// 两侧的二元队首都可读时才应用偏好。连续竞争达到上限后另一侧强制优先。
unsigned HierarchicalReduction::Impl::PairTree::heads(HierarchicalReduction& h, std::size_t lane,
                                                      std::size_t& start, bool blocked) {
  unsigned                   mask = 0;
  std::array<std::size_t, 2> depth{}, left{}, k{};
  for (std::size_t pos = 0; pos < 2; ++pos) {
    const auto  i     = lane * 2 + pos;
    const auto& store = buffers[i].stores[0];
    depth[pos]        = h.inputs[i]->available();
    left[pos]         = store.used;
    if (depth[pos]) {
      const auto& w = h.inputs[i]->peek().work;
      k[pos]        = w.context.shape.k;
      if (!store.ports && w.context.groups > 1 && w.context.tree_size &&
          w.index % w.context.tree_size % 2 == 0)
        mask |= 1U << pos;
    }
    if (!lane) {
      head_k[pos]     = k[pos];
      head_depth[pos] = depth[pos];
      head_left[pos]  = left[pos];
    }
  }
  if (!lane) {
    entry_busy   = blocked;
    output_depth = core.lanes[lane].output.size();
    contenders   = mask;
    grant        = 0;
  }
  if (mask && blocked)
    ++core.stats.bounded.l0_input_blocked;
  if (mask == 3 && !blocked) {
    auto& b = core.stats.bounded;
    b.l0_cross_k += k[0] != k[1];
    b.l0_partial_contests += left[0] != left[1];
    const auto policy = core.c.hierarchy.l0_priority;
    if (policy) {
      const auto& score = policy == 1 ? left : depth;
      const auto  other = 1 - start;
      if (arbiters[lane].burst == core.c.hierarchy.l0_burst)
        start = other;
      else if (policy == 3 ? score[other] > score[start] : score[other] < score[start]) {
        start = other;
        ++b.l0_priority_changes;
      }
    }
  }
  return mask;
}

// 每个所有者独立写左值。独立末项绕开入口，不消耗连续授权。
void HierarchicalReduction::Impl::PairTree::pair(HierarchicalReduction& h, std::size_t level,
                                                 std::size_t lane, std::array<bool, 16>& direct) {
  auto& l   = core.lanes[lane];
  auto& arb = arbiters[lane];
  auto& st  = core.stats.levels[level];
  if (arb.read_stage && !l.input) {
    l.input = arb.read_stage;
    arb.read_stage.reset();
    l.to_d = false;
  }
  auto& dest = core.c.hierarchy.pair_latency == 2 ? arb.read_stage : l.input;
  // 物理仲裁范围与逻辑树跨度分开。共享 L0 仍为每个 DP 独立配对。
  const auto span     = std::size_t{1} << level;
  const auto count    = core.owners.size() / core.c.level_adders(level);
  auto       start    = arb.cursor;
  const auto mask     = !level && count == 2 ? heads(h, lane, start, dest.has_value()) : 0U;
  const bool share    = !level && core.c.hierarchy.l0_tail_share;
  const auto ports    = level ? core.c.hierarchy.pair_ports : core.c.hierarchy.l0_ports();
  bool       selected = false;
  for (std::size_t offset = 0; offset < count; ++offset) {
    const auto pos   = (start + offset) % count;
    const auto i     = (lane - base[level]) * count + pos;
    auto&      o     = buffers[i];
    auto&      store = o.stores[level];
    if (level)
      store.ports = 0;
    auto*      fifo = level ? &o.fifo[level - 1] : nullptr;
    const auto used = fifo ? fifo->size() : h.inputs[i]->available();
    require(used <= core.c.hierarchy.fifo[level], "分层入口 FIFO 超出指定预算");
    st.queued += used;
    if (used == core.c.hierarchy.fifo[level])
      ++st.fifo_full;
    if (!used)
      continue;
    const auto& r = fifo ? fifo->front() : h.inputs[i]->peek();
    const auto& w = r.work;
    if (w.short_root) {
      require(!level && core.c.direct_short(w.context.shape) && w.owner == i && !w.final &&
                  !w.credit && w.frame == LocalFrameHandle{} &&
                  w.local.index < core.owners[i].tags.size() &&
                  mma_context_valid(w.context, 8, core.c.contexts),
              "非法轻量结果");
      const auto& t = core.owners[i].tags[w.local.index];
      require(t.active && t.generation == w.local.generation && t.slot == w.context.slot &&
                  t.sequence == w.context.sequence && t.output == w.index,
              "失效的轻量标签代次或输出");
      direct[i] = true;
      continue;
    }
    auto&      f = core.frame(w, i);
    const auto g = f.next[level], groups = (w.context.groups + span - 1) / span;
    const auto node = w.index % w.context.tree_size;
    require(g < groups && node == (w.context.leaves >> level) - 1 + g, "归约节点越序或重复");
    if (!level)
      require(g < f.granted && w.local.index == w.frame.index &&
                  w.local.generation == w.frame.generation,
              "叶结果没有匹配的授权");
    if (!level && groups == 1 && core.c.reconfigurable()) {
      // K≤8 的 DP 结果自身就是根，在根表实际接收前保持入口不动。
      direct[i] = true;
      continue;
    }
    auto& left  = f.left[level];
    auto& local = core.stats.local[i];
    if (share) {
      // 旧末项读优先。1R1W 允许同址读旧写新，但不允许两个读。
      if (store.ports && ((g & 1) || ports == BankPortMode::shared)) {
        ++core.stats.bounded.l0_port_wait;
        ++st.backpressure;
        continue;
      }
      if (!(g & 1) && store.used + o.tails.size() == store.data.size()) {
        require(!o.tails.empty(), "子块组超过预留的配对信用");
        ++core.stats.bounded.l0_no_cell;
        ++st.backpressure;
        continue;
      }
    }
    if (!(g & 1) && g + 1 < groups) {
      require(!left, "覆盖未配对的左值");
      store.access(2, ports);
      auto index = w.frame.index;
      if (core.c.hierarchy.pooled()) {
        auto it = std::find(store.data.begin(), store.data.end(), std::nullopt);
        // 调度器已按连续组上界验证容量，冒然阻塞会把右值堵在队尾。
        require(it != store.data.end(), "子块组超过预留的配对信用");
        index = static_cast<std::size_t>(it - store.data.begin());
      }
      require(!store.data[index], "左值槽重复分配");
      store.data[index] = r.value;
      left              = index;
      ++store.used;
      auto& peak = core.stats.bounded.peak_cells[level];
      peak       = std::max(peak, store.used);
      ++st.paired;
      ++st.writes;
      ++local.writes;
    } else {
      const bool binary = g & 1;
      const bool tail   = !level && !binary && core.c.hierarchy.l0_tail_fifo;
      if (tail && o.tails.size() == core.c.hierarchy.l0_tail_fifo) {
        ++core.stats.bounded.l0_tail_full;
        ++st.backpressure;
        continue;
      }
      if (!tail && selected) {
        ++st.arbitration_wait;
        if (!level)
          ++core.stats.bounded.l0_contention;
        continue;
      }
      if (!tail && dest) {
        ++core.stats.bounded.pair_wait_cycles;
        ++st.backpressure;
        continue;
      }
      require(left.has_value() == binary, "左右子节点不匹配");
      MmaWork    parent      = w;
      const auto parent_node = node ? (node - 1) / 2 : 0;
      parent.final           = parent_node == 0;
      parent.index = parent.final ? f.id.output : f.id.output * w.context.tree_size + parent_node;
      if (!level && !parent.final && core.c.hierarchy.l0_tail_fifo) {
        require(o.l0_order.size() < core.c.l0_order_depth(), "L0 顺序位超过在途容量");
        o.l0_order.push_back(tail);
      }
      if (tail) {
        require(!parent.final, "直达根不能进入 L1 末项队列");
        auto payload = r.value;
        if (share) {
          store.access(2, ports);
          auto it = std::find(store.data.begin(), store.data.end(), std::nullopt);
          require(it != store.data.end(), "末项无可用槽");
          payload = static_cast<std::size_t>(it - store.data.begin());
          *it     = r.value;
          ++core.stats.bounded.l0_reuse_writes;
        }
        o.tails.push_back({parent, payload});
        ++core.stats.bounded.l0_tail_enqueued;
      } else {
        // 本沿采样左值与右值，下一沿才能与加法器握手。
        if (core.c.hierarchy.pair_latency == 1)
          l.to_d = false;
        if (binary) {
          store.access(1, ports);
          require(*left < store.data.size() && store.data[*left] && store.used, "读空配对槽");
        }
        dest = MmaAddTask{parent, binary ? *store.data[*left] : r.value, binary ? r.value : 0,
                          binary ? 3U : 1U};
        if (binary) {
          store.data[*left].reset();
          --store.used;
          left.reset();
          --st.paired;
          ++st.reads;
          ++local.reads;
        }
        const auto limit = level ? 1 : core.c.hierarchy.l0_burst;
        if (!level && core.c.hierarchy.l0_priority) {
          arb.burst = mask == 3 ? (pos == arb.cursor ? arb.burst : 0) + 1 : 0;
          require(arb.burst <= limit, "L0 持续竞争授权超限");
          arb.cursor = pos;
        } else {
          arb.burst  = (pos == start ? arb.burst : 0) + 1;
          arb.cursor = pos;
          if (arb.burst == limit) {
            arb.burst  = 0;
            arb.cursor = (pos + 1) % count;
          }
        }
        if (!lane && count == 2)
          grant = 1U << pos;
        selected = true;
      }
    }
    ++f.next[level];
    if (fifo)
      fifo->pop_front();
    else {
      ComputeResult consumed;
      h.inputs[i]->receive(consumed);
      --local.reserved;
    }
  }
}

// 端口 0 保留给所有 K，其余端口依次连接 L2、两个 L1。
std::size_t HierarchicalReduction::Impl::PairTree::final_lane(std::size_t cluster,
                                                              std::size_t port) const {
  if (!port)
    return base[3] + cluster;
  if (port == 1)
    return base[2] + cluster;
  return base[1] + 2 * cluster + (port - 2);
}

void HierarchicalReduction::Impl::PairTree::route(HierarchicalReduction&      h,
                                                  const std::array<bool, 32>& drained,
                                                  const std::array<bool, 16>& direct,
                                                  const std::array<bool, 16>& tail_written) {
  const auto first = next_cluster;
  for (std::size_t k = 0; k < 4; ++k) {
    const auto                 cluster    = (first + k) % 4;
    const auto                 l0         = core.c.level_adders(0) / 4;
    const auto                 candidates = l0 + 3;  // 集群内 L0、两路 L1 与一路 L2
    const auto                 start      = core.next_root[cluster];
    std::size_t                taken      = 0;
    std::array<bool, 4>        released{};
    std::optional<std::size_t> retry;
    const auto                 sources = candidates + (core.c.reconfigurable() ? 4 : 0);
    for (std::size_t j = 0; j < sources; ++j) {
      const auto pos   = (start + j) % sources;
      const bool leaf  = pos >= candidates;
      const auto id    = leaf           ? 4 * cluster + pos - candidates
                         : pos < l0     ? l0 * cluster + pos
                         : pos < l0 + 2 ? base[1] + 2 * cluster + (pos - l0)
                                        : base[2] + cluster;
      const auto level = leaf ? 0 : level_of(id);
      auto&      q     = core.lanes[id].output;
      if (leaf ? !direct[id] : (drained[id] || q.empty() || q.front().to_d))
        continue;
      const auto& r = leaf ? h.inputs[id]->peek() : q.front().data;
      const auto& w = r.work;
      const auto  i = w.owner;
      if (!leaf && !w.final) {
        require(level < 2, "L2 结果不是根");
        const bool ordered = !level && core.c.hierarchy.l0_tail_fifo;
        auto&      order   = buffers[i].l0_order;
        if (ordered) {
          require(!order.empty(), "L0 二元结果缺少顺序位");
          if (tail_written[i] || order.front()) {
            ++core.stats.bounded.l0_order_wait;
            ++core.stats.levels[0].backpressure;
            continue;
          }
        }
        auto& dest = buffers[i].fifo[level];
        if (dest.size() >= core.c.hierarchy.fifo[level + 1]) {
          if (!level)
            ++core.stats.bounded.l0_l1_full;
          ++core.stats.levels[level].backpressure;
          continue;
        }
        dest.push_back(r);
        if (ordered)
          order.pop_front();
      } else {
        if (taken >= core.c.final_ports() || released[i % 4]) {
          // 同一 DP 多级同时产生根时，后续胜者不得越过被阻塞的来源。
          if (released[i % 4] && !retry)
            retry = pos;
          ++core.stats.levels[level].arbitration_wait;
          continue;
        }
        const auto it = core.free_root(i);
        if (it == core.roots.end() || (!w.short_root && !h.capacity[i]->free())) {
          if (it == core.roots.end()) {
            ++core.stats.root_table_full;
            if (core.c.hierarchy.root_banks() > 1)
              ++core.stats.bounded.root_bank_full;
          } else
            ++core.stats.root_credit_blocked;
          ++core.stats.root_stalls;
          continue;
        }
        if (!w.short_root) {
          auto& f = core.owners[i].frames[w.frame.index];
          if (leaf)
            ++f.next[0];
          require(f.active && f.id.handle == w.frame && f.id.output == w.index &&
                      f.next[0] == w.context.groups && !f.left[0] && !f.left[1] && !f.left[2],
                  "根过早释放帧");
        }
        core.insert_root(it, w, r.value);
        if (w.short_root) {
          core.owners[i].tags[w.local.index].active = false;
          --core.owners[i].live;
          --core.stats.short_live;
          ++core.stats.short_releases;
        } else {
          core.owners[i].frames[w.frame.index].active = false;
          --core.stats.local[i].frames;
          h.capacity[i]->send({1});
          ++core.stats.frame_releases;
        }
        core.next_root[cluster] = (pos + 1) % sources;
        next_cluster            = (cluster + 1) % 4;
        ++taken;
        released[i % 4] = true;
      }
      if (leaf) {
        ComputeResult tmp;
        h.inputs[i]->receive(tmp);
        --core.stats.local[i].reserved;
      } else
        q.pop_front();
    }
    if (retry)
      core.next_root[cluster] = *retry;
  }
}

std::size_t HierarchicalReduction::Impl::PairTree::borrow_limit(std::size_t groups) const {
  return std::min<std::size_t>(
      core.c.final_ports(), groups == 1                                                       ? 4
                            : (groups == 2 || (groups == 3 && core.c.hierarchy.group_demand)) ? 2
                                                                                              : 1);
}

void HierarchicalReduction::Impl::PairTree::select_unbanked(std::size_t cluster) {
  const auto start    = core.next_final[cluster];
  bool       selected = false;
  const auto first    = core.root_bank(4 * cluster) * core.depth();
  for (std::size_t j = 0; j < core.depth(); ++j) {
    const auto id = first + (start + j) % core.depth();
    auto&      r  = core.roots[id];
    if (!r || !r->ready || r->task.work.owner / 4 != cluster)
      continue;
    if (core.assign(cluster, id))
      selected = true;
    else if (selected)
      ++core.stats.levels[3].arbitration_wait;
    else
      ++core.stats.levels[3].backpressure;
  }
}

void HierarchicalReduction::Impl::PairTree::write_table(HierarchicalReduction& h,
                                                        std::array<bool, 32>&  drained) {
  MemoryResponse ack;
  for (std::size_t k = 0;
       k < core.c.cd_writes() && h.completions->free() && h.d_results->receive(ack); ++k) {
    auto& entry = writes[ack.tag % writes.size()];
    require(
        entry && entry->sent && entry->tag == ack.tag &&
            ack.address == entry->result.work.context.cd_address(entry->result.work.index, true),
        "失效的 D 确认");
    h.completions->send({entry->result.work, ack.value, ack.cycle});
    entry.reset();
  }
  const auto  start = core.next_write;
  std::size_t n     = 0;
  for (std::size_t j = 0; j < writes.size() && n < core.c.cd_writes(); ++j) {
    const auto id    = (start + j) % writes.size();
    auto&      entry = writes[id];
    if (!entry || entry->sent || entry->due > core.cycle)
      continue;
    const auto& w = entry->result.work;
    if (!h.d_writes->send({entry->tag, w.context.cd_address(w.index, true),
                           static_cast<Fp32Bits>(entry->result.value), w.context.allocation})) {
      ++core.stats.d_write_stalls;
      break;
    }
    entry->sent     = true;
    core.next_write = (id + 1) % writes.size();
    ++n;
  }
  const auto begin = next_d;
  const auto width = 4 * core.c.final_ports();
  for (std::size_t j = 0; j < width; ++j) {
    const auto slot = (begin + j) % width;
    const auto id   = final_lane(slot % 4, slot / 4);
    auto&      q    = core.lanes[id].output;
    if (q.empty() || !q.front().to_d)
      continue;
    const auto it = std::find(writes.begin(), writes.end(), std::nullopt);
    if (it == writes.end()) {
      ++core.stats.d_write_stalls;
      break;
    }
    const auto tag = ++core.epoch * writes.size() + static_cast<std::size_t>(it - writes.begin());
    *it            = Write{q.front().data, tag, core.cycle + core.c.writeback_latency};
    q.pop_front();
    drained[id] = true;
    ++core.stats.d_selected;
    next_d = (slot + 1) % width;
  }
}

std::size_t HierarchicalReduction::Impl::PairTree::write_count() const {
  return static_cast<std::size_t>(
      std::count_if(writes.begin(), writes.end(), [](const auto& w) { return w.has_value(); }));
}

void HierarchicalReduction::Impl::PairTree::record_borrow(std::size_t level, std::size_t groups) {
  if (level == 3)
    return;
  ++core.stats.bounded.group_borrowed.at(groups - 1);
  if (groups == 3)
    ++core.stats.bounded.g3_borrowed;
  if (level == 1)
    ++core.stats.borrowed_l1;
  if (level == 2)
    ++core.stats.borrowed_l2;
}

void HierarchicalReduction::Impl::PairTree::record_output(std::size_t lane, bool blocked) {
  if (level_of(lane) != 0)
    return;
  if (blocked) {
    ++core.stats.bounded.l0_output_blocked;
    return;
  }
  auto& peak = core.stats.bounded.peak_l0_output;
  peak       = std::max(peak, core.lanes[lane].output.size());
  require(peak <= output_capacity(lane), "L0 加法出口超限");
}

void HierarchicalReduction::Impl::PairTree::step(HierarchicalReduction&      h,
                                                 const std::array<bool, 32>& drained) {
  for (auto& o : buffers)
    o.stores[0].ports = 0;
  std::array<bool, 16> direct{}, tail_written{};
  // 先消费 L1/L2 的队首，再将旧末项送入 L1，最后才允许 L0 补入新末项。
  for (std::size_t step = 0; step < 3; ++step) {
    const auto level = core.c.hierarchy.l0_tail_fifo ? (step + 1) % 3 : step;
    if (!level && core.c.hierarchy.l0_tail_fifo)
      forward_tails(tail_written);
    core.stats.levels[level].queued = 0;
    for (std::size_t id = base[level]; id < base[level + 1]; ++id)
      pair(h, level, id, direct);
  }
  core.collect_c(h);
  route(h, drained, direct, tail_written);
}

void HierarchicalReduction::Impl::PairTree::observe(HierarchicalReduction& h) {
  for (const auto& arb : arbiters)
    core.stats.hierarchy_pending += arb.read_stage.has_value();
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    auto&       s = core.stats.local[i];
    const auto& o = buffers[i];
    s.occupied =
        s.writes - s.reads + o.fifo[0].size() + o.fifo[1].size() + h.inputs[i]->available();
    s.occupied += o.tails.size();
    auto&       b      = core.stats.bounded;
    const auto& store  = o.stores[0];
    const auto  used   = store.used + (core.c.hierarchy.l0_tail_share ? o.tails.size() : 0);
    b.peak_l0_physical = std::max(b.peak_l0_physical, used);
    if (core.c.hierarchy.l0_tail_share) {
      b.l0_dual_access += store.ports == 3;
      require(
          used <= store.data.size() && used == static_cast<std::size_t>(std::count_if(
                                                   store.data.begin(), store.data.end(),
                                                   [](const auto& x) { return x.has_value(); })),
          "L0 共享槽不守恒");
    }
    b.peak_l0_tail  = std::max(b.peak_l0_tail, o.tails.size());
    b.peak_l0_order = std::max(b.peak_l0_order, o.l0_order.size());
    require(o.tails.size() <= core.c.hierarchy.l0_tail_fifo && o.tails.size() <= o.l0_order.size(),
            "L0 独立末项容量错误");
    core.stats.hierarchy_pending += o.l0_order.size() - o.tails.size();
    require(o.stores[0].used + o.stores[1].used + o.stores[2].used == s.writes - s.reads,
            "配对槽未守恒");
  }
}

void HierarchicalReduction::Impl::PairTree::trace(sc_core::sc_trace_file* f,
                                                  const std::string&      prefix) const {
  if (core.c.adders == 24) {
    for (std::size_t i = 0; i < 2; ++i) {
      const auto n = prefix + "pair0.dp" + std::to_string(i) + ".";
      sc_core::sc_trace(f, head_k[i], n + "k");
      sc_core::sc_trace(f, head_depth[i], n + "depth");
      sc_core::sc_trace(f, head_left[i], n + "left");
    }
    sc_core::sc_trace(f, entry_busy, prefix + "pair0.entry_busy");
    sc_core::sc_trace(f, output_depth, prefix + "pair0.output_depth");
    sc_core::sc_trace(f, contenders, prefix + "pair0.contenders");
    sc_core::sc_trace(f, grant, prefix + "pair0.grant");
  }
}

}
