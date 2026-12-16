#include "hierarchical_reduction_impl.hpp"

#include <algorithm>
#include "deprecated/pair_reduction.hpp"

namespace tcmodel {
HierarchicalReduction::Impl::Impl(MmaPipelineConfig config)
    : c(config),
      owners(c.engine_count()),
      feedback(c.deferred() && !c.dp.fixed_k16() ? 16 : 0),
      finalize(c.deferred() ? 4 * c.cpa_ports() : 0),
      lanes(c.adders),
      roots(c.queues.reductions),
      forwarded(c.forward_d() ? 128 : 0),
      pending(c.tmem.tag_ack ? c.hierarchy.write_tags : 0),
      iv("iv", c.adders),
      ir("ir", c.adders),
      ov("ov", c.adders),
      ready("ready", c.adders),
      input("input", c.adders),
      output("output", c.adders) {
  if (!c.deferred())
    tree = std::make_unique<PairTree>(*this);
  engines.init(c.adders, [&](const char* n, std::size_t) {
    return new Fp32AddPipeline(n, c.adder_latency, c.adder_ii, c.dp.reduction.guard_bits);
  });
  clear();
}

HierarchicalReduction::Impl::~Impl() = default;

void HierarchicalReduction::Impl::clear() {
  std::fill(forwarded.begin(), forwarded.end(), std::nullopt);
  stats   = {};
  c_count = {};

  if (tree)
    tree->clear();
  stats.local.resize(c.engine_count());
  for (auto& b : feedback)
    b.reset(c.state_slots(), c.hierarchy.feedback_latency);
  for (auto& f : finalize)
    f.reset(c.finalizer_stages, c.dp.fixed_k16() ? c.dp.k16_bits : 87);
  next_pack = {};
  for (auto& o : owners) {
    o.tags.assign(c.frame_admission == FrameAdmissionPolicy::direct_short_k ? c.short_entries : 0,
                  ShortEntry{});
    o.live = 0;
    o.frames.assign(c.hierarchy.frames, Frame{});
  }
  for (auto& l : lanes)
    l = {};
  for (auto& r : roots)
    r.reset();
  for (auto& t : pending)
    t.reset();
  for (auto& q : d_fifo)
    q.clear();
  first_ready  = {};
  ready_cursor = {};
  read_cursor  = {};
  next_root    = {};
  next_final   = {};

  next_read = next_write = cycle = 0;
  if (!c.tmem.tag_ack && c.hierarchy.root_layout == RootLayout::global)
    epoch = 0;
}

HierarchicalReduction::Impl::Frame& HierarchicalReduction::Impl::frame(const MmaWork& w,
                                                                       std::size_t    owner) {
  require(!w.short_root && !c.direct_short(w.context.shape) && w.owner == owner &&
              w.frame.index < c.hierarchy.frames && !w.final && !w.credit,
          "归约任务的所有者或帧号非法");
  auto& f = owners[owner].frames[w.frame.index];
  require(
      f.active && f.id.handle == w.frame && f.id.context.sequence == w.context.sequence &&
          f.id.context.slot == w.context.slot && f.id.context.c == w.context.c &&
          f.id.context.d == w.context.d &&
          mma_context_valid(w.context, c.dp.dp_width, c.contexts) &&
          f.id.context.shape.m == w.context.shape.m && f.id.context.shape.n == w.context.shape.n &&
          f.id.context.shape.k == w.context.shape.k && w.index / w.context.tree_size == f.id.output,
      "失效的帧代次或跨输出配对");
  return f;
}

void HierarchicalReduction::Impl::admit(HierarchicalReduction& h, std::size_t i) {
  auto& local  = stats.local[i];
  auto& frames = owners[i].frames;
  if (!cycle)
    require(h.capacity[i]->send({frames.size()}), "初始信用发送失败");
  if (h.frames[i]->available() && h.frame_results[i]->free()) {
    LocalFrame id;
    h.frames[i]->receive(id);
    const auto s = id.context.shape;
    require(!c.direct_short(s) && (!c.dp.fixed_k16() || s.k == 16) &&
                mma_context_valid(id.context, c.dp.dp_width, c.contexts) && id.output < s.m * s.n &&
                ((id.output / s.n) % c.rows) * c.columns + (id.output % s.n) % c.columns == i &&
                !id.handle.generation,
            "非法帧请求");
    auto it = std::find_if(frames.begin(), frames.end(), [](const auto& f) { return !f.active; });
    require(it != frames.end(), "准入超过帧信用");
    id.handle  = {static_cast<std::size_t>(it - frames.begin()), it->id.handle.generation + 1};
    *it        = Frame{};
    it->id     = id;
    it->active = true;
    ++local.frames;
    local.peak_frames = std::max(local.peak_frames, local.frames);
    h.frame_results[i]->send(id);
  }
  if (!h.reservations[i]->available())
    return;
  const auto& req = h.reservations[i]->peek();
  require(req.short_root == c.direct_short(req.context.shape), "预留路径标志错误");
  // 授权只为帧中的下一叶建立关联。所有在途值由既有弹性流水和 FIFO 保持。
  const auto bound = c.reservation_window + c.dp.latency() + c.engine_queue + c.hierarchy.fifo[0];
  if (req.short_root && owners[i].live == owners[i].tags.size()) {
    ++stats.short_full;
    ++local.reservation_stalls;
    return;
  }
  if (!h.reserved[i]->free() || local.reserved >= bound) {
    ++local.reservation_stalls;
    return;
  }
  if (req.short_root) {
    auto&      o     = owners[i];
    const auto shape = req.context.shape;
    require(mma_context_valid(req.context, 8, c.contexts) && req.owner == i && !req.final &&
                !req.credit && req.frame == LocalFrameHandle{} && !req.local.generation &&
                req.index < shape.m * shape.n &&
                (req.index / shape.n % 4) * 4 + req.index % shape.n % 4 == i,
            "非法轻量预留请求");
    auto it = std::find_if(o.tags.begin(), o.tags.end(), [](auto& t) { return !t.active; });
    require(it != o.tags.end(), "轻量标签信用错误");
    MmaWork w;
    h.reservations[i]->receive(w);
    *it     = {w.context.sequence, it->generation + 1, w.context.slot, w.index, true};
    w.local = {static_cast<std::size_t>(it - o.tags.begin()), it->generation};
    h.reserved[i]->send(w);
    ++o.live;
    ++stats.short_grants;
    ++stats.short_live;
    stats.peak_short_per_dp = std::max(stats.peak_short_per_dp, o.live);
    ++local.reserved;
    local.peak_reserved = std::max(local.peak_reserved, local.reserved);
    return;
  }
  MmaWork w;
  h.reservations[i]->receive(w);
  auto& f = frame(w, i);
  require(f.granted < w.context.groups &&
              w.index % w.context.tree_size == w.context.leaves - 1 + f.granted,
          "叶预留不满足 K 前缀顺序");
  ++f.granted;
  w.local = {w.frame.index, w.frame.generation};
  h.reserved[i]->send(w);
  ++local.reserved;
  local.peak_reserved = std::max(local.peak_reserved, local.reserved);
}

std::size_t HierarchicalReduction::Impl::final_lane(std::size_t cluster, std::size_t port) const {
  return tree ? tree->final_lane(cluster, port) : 4 * port + cluster;
}

auto HierarchicalReduction::Impl::free_root(std::size_t owner) -> decltype(roots)::iterator {
  auto first = roots.begin() + static_cast<std::ptrdiff_t>(root_bank(owner) * depth());
  auto last  = first + static_cast<std::ptrdiff_t>(depth());
  auto it    = std::find(first, last, std::nullopt);
  return it == last ? roots.end() : it;
}

void HierarchicalReduction::Impl::insert_root(decltype(roots)::iterator it, const MmaWork& w,
                                              PartialBits value) {
  const auto tag         = ++epoch * roots.size() + static_cast<std::size_t>(it - roots.begin());
  *it                    = Root{{w, value, 0, 3}, tag};
  (*it)->task.work.final = true;
  if (c.trace_switches)
    (*it)->task.work.trace.root = cycle;
  if (w.context.overwrite) {
    (*it)->task.mask = 1;
    (*it)->sent = (*it)->ready = true;
  }
  if (c.forward_d() && w.context.successor) {
    // 首步强制走正常 C 路径。后继只有在同一分配的对应子块已全部写确认后才可发射。
    const auto& entry = forwarded.at(forward_index(w));
    if (entry && entry->base == w.context.allocation.base) {
      // 返回的 TMEM 事务优先。写口已占用时，该根按未命中处理，随后发出正常 C 读。
      if (c_written[root_bank(w.owner)] >= c.root_c_writes) {
        ++stats.bounded.d_forward_fallback;
      } else {
        record_c_write(root_bank(w.owner));
        (*it)->task.b = entry->value;
        (*it)->sent = (*it)->ready = true;
        ++stats.bounded.d_forward_hits;
      }
    }
  }
  ++stats.roots_accepted;
}

// 最终化末级弹性寄存器只有在根表接收后才释放。每个所属 DP 的根 bank 只有一个写口。
void HierarchicalReduction::Impl::pack_roots(std::size_t cluster) {
  std::array<bool, 4> written{};
  const auto          first = c.fixed_cpa ? 0 : next_pack[cluster];
  for (std::size_t n = 0; n < c.cpa_ports(); ++n) {
    const auto port = (first + n) % c.cpa_ports();
    auto&      lane = finalize[final_lane(cluster, port)];
    if (lane.result) {
      const auto& w  = lane.result->work;
      auto        it = free_root(w.owner);
      if (it == roots.end() || written[w.owner % 4]) {
        if (it == roots.end()) {
          ++stats.root_table_full;
          ++stats.bounded.root_bank_full;
        } else {
          ++stats.bounded.root_write_conflicts;
        }
        ++stats.root_stalls;
      } else {
        written[w.owner % 4] = true;
        insert_root(it, w, lane.result->value);
        lane.result.reset();
      }
    }
    lane.advance();
  }
  if (!c.fixed_cpa)
    next_pack[cluster] = (first + 1) % c.cpa_ports();
}

// 末组已不再依赖反馈 RAM。CPA 接收后即归还帧或短标签，后续由流水记录输出身份。
void HierarchicalReduction::Impl::select_cpa(HierarchicalReduction& h, std::size_t cluster,
                                             std::array<bool, 16>& direct) {
  const auto  first = next_root[cluster];
  std::size_t port  = 0;
  for (std::size_t n = 0; n < 4; ++n) {
    const auto pos = (first + n) % 4, i = cluster * 4 + pos;
    auto&      last        = feedback[i].pipe.back();
    const bool short_ready = h.inputs[i]->available() && h.inputs[i]->peek().work.short_root;
    if (!last && !short_ready)
      continue;
    while (port < c.final_ports() && !finalize[final_lane(cluster, port)].ready())
      ++port;
    if (port == c.final_ports()) {
      ++stats.bounded.cpa_stalls;
      continue;
    }
    auto& lane = finalize[final_lane(cluster, port)];
    if (last) {
      if (!h.capacity[i]->free()) {
        ++stats.root_credit_blocked;
        continue;
      }
      const auto& w = last->work;
      auto&       f = frame(w, i);
      require(last->last && f.next[0] == w.context.groups && f.left[0] == last->slot &&
                  feedback[i].allocated[last->slot] && !feedback[i].cells[last->slot],
              "末组完成前归还帧");
      lane.issue(w, last->data);
      feedback[i].allocated[last->slot] = false;
      f.left[0].reset();
      f.active = false;
      --stats.local[i].frames;
      h.capacity[i]->send({1});
      ++stats.frame_releases;
      last.reset();
    } else {
      ComputeResult r;
      h.inputs[i]->receive(r);
      auto&       o = owners[i];
      const auto& w = r.work;
      require(w.local.index < o.tags.size() && w.owner == i && w.context.groups == 1 &&
                  c.direct_short(w.context.shape) && w.frame == LocalFrameHandle{} && !w.credit &&
                  !w.final && mma_context_valid(w.context, c.dp.dp_width, c.contexts),
              "无效的短 K 直达任务");
      auto& tag = o.tags[w.local.index];
      require(tag.active && tag.generation == w.local.generation &&
                  tag.sequence == w.context.sequence && tag.slot == w.context.slot &&
                  tag.output == w.index,
              "短 K 标签不匹配");
      if (c.trace_switches)
        r.work.trace.cpa = cycle;
      lane.issue(w, r.pair);
      tag.active = false;
      --o.live;
      --stats.local[i].reserved;
      --stats.short_live;
      ++stats.short_releases;
      ++stats.bounded.csa_updates;
      direct[i] = true;
    }
    ++port;
    ++stats.bounded.cpa_issued;
    next_root[cluster] = (pos + 1) % 4;
  }
}

// 一行两路，共用一对 K8 面板的同一标签。帧保留到 CPA 输入握手。
void HierarchicalReduction::Impl::k16_step(HierarchicalReduction& h) {
  for (std::size_t cluster = 0; cluster < 4; ++cluster) {
    pack_roots(cluster);
    const auto  first = next_root[cluster];
    std::size_t port  = 0;
    for (std::size_t n = 0; n < 2; ++n) {
      const auto pos = (first + n) % 2, i = 2 * cluster + pos;
      if (!h.inputs[i]->available())
        continue;
      // 固定连接时不向邻居借用空闲 CPA，避免反压解除后同一 DP 的两项争写根值。
      if (c.fixed_cpa) {
        port = pos;
        if (!finalize[final_lane(cluster, port)].ready()) {
          ++stats.bounded.cpa_stalls;
          continue;
        }
      } else {
        while (port < c.cpa_ports() && !finalize[final_lane(cluster, port)].ready())
          ++port;
      }
      if (port == c.cpa_ports()) {
        ++stats.bounded.cpa_stalls;
        continue;
      }
      if (!h.capacity[i]->free()) {
        ++stats.root_credit_blocked;
        continue;
      }
      ComputeResult r;
      h.inputs[i]->receive(r);
      const auto& w = r.work;
      auto&       f = frame(w, i);
      auto&       s = stats.local[i];
      require(w.context.groups == 1 && f.granted == 1 && s.reserved && s.frames &&
                  w.local.index == w.frame.index && w.local.generation == w.frame.generation,
              "K16 结果与唯一帧授权不符");
      if (c.trace_switches)
        r.work.trace.cpa = cycle;
      finalize[final_lane(cluster, port++)].issue(w, r.pair);
      ++stats.bounded.cpa_issued;
      f.active = false;
      --s.frames;
      --s.reserved;
      h.capacity[i]->send({1});
      ++stats.frame_releases;
      if (!c.fixed_cpa)
        next_root[cluster] = (pos + 1) % 2;
    }
  }
}

void HierarchicalReduction::Impl::deferred_step(HierarchicalReduction& h) {
  if (c.dp.fixed_k16())
    return k16_step(h);
  std::array<bool, 16> direct{};
  for (auto& b : feedback)
    b.commit();
  for (std::size_t cluster = 0; cluster < 4; ++cluster) {
    pack_roots(cluster);
    select_cpa(h, cluster, direct);
  }
  auto& counts = stats.bounded;
  for (std::size_t i = 0; i < 16; ++i) {
    auto& bank = feedback[i];
    bank.advance();
    if (direct[i] || !h.inputs[i]->available())
      continue;
    const auto& r = h.inputs[i]->peek();
    const auto& w = r.work;
    if (w.short_root)
      continue;
    auto& f     = frame(w, i);
    auto& group = f.next[0];
    require(group < f.granted && w.index % w.context.tree_size == w.context.leaves - 1 + group &&
                w.local.index == w.frame.index && w.local.generation == w.frame.generation,
            "CSA 更新未获授权、重复或乱序");
    // 分离描述符时复用帧的第一个槽号字段。只在首组被实际采样时建立绑定。
    auto slot = w.frame.index;
    if (group) {
      require(f.left[0].has_value(), "后续 K 更新缺少累加槽");
      slot = *f.left[0];
    } else if (c.hierarchy.state_slots) {
      auto empty = std::find(bank.allocated.begin(), bank.allocated.end(), false);
      if (empty == bank.allocated.end()) {
        ++counts.state_stalls;
        continue;
      }
      slot = static_cast<std::size_t>(empty - bank.allocated.begin());
    }
    if (!bank.issue(r, group, c.hierarchy.feedback_forward, slot)) {
      ++counts.feedback_stalls;
      continue;
    }
    f.left[0]   = slot;
    auto& local = stats.local[i];
    if (group) {
      ++local.reads;
      ++counts.csa_merges;
      if (bank.written == slot)
        ++counts.csa_forwarded;
    }
    ++group;
    ++counts.csa_updates;
    --local.reserved;
    if (group < w.context.groups)
      ++local.writes;
    ComputeResult consumed;
    h.inputs[i]->receive(consumed);
  }
}

bool HierarchicalReduction::Impl::assign(std::size_t cluster, std::size_t id) {
  auto& r = roots[id];

  const auto limit = tree ? tree->borrow_limit(r->task.work.context.groups) : c.final_ports();
  for (std::size_t port = 0; port < limit; ++port) {
    auto& l = lanes[final_lane(cluster, port)];
    if (l.input)
      continue;
    l.input = r->task;
    l.to_d  = true;
    r.reset();
    if (port == 0)
      next_final[cluster] = (id + 1) % roots.size();
    return true;
  }
  return false;
}

void HierarchicalReduction::Impl::select_final(std::size_t cluster) {
  if (!c.hierarchy.banked_roots()) {
    tree->select_unbanked(cluster);
    return;
  }
  // 每个本地 bank 各提出一项。专用端口的胜者决定下拍起始 bank。
  const auto count = c.hierarchy.root_banks() / 4;
  const auto first = first_ready[cluster];
  for (std::size_t j = 0; j < count; ++j) {
    const auto b = count * cluster + (first + j) % count;
    for (std::size_t t = 0; t < depth(); ++t) {
      const auto idx = (ready_cursor[b] + t) % depth();
      const auto id  = b * depth() + idx;
      if (!roots[id] || !roots[id]->ready)
        continue;
      bool dedicated = !lanes[final_lane(cluster, 0)].input;
      if (assign(cluster, id)) {
        ready_cursor[b] = (idx + 1) % depth();
        if (dedicated)
          first_ready[cluster] = (b + 1) % count;
      } else {
        ++stats.bounded.root_select_conflicts;
        ++stats.levels[3].arbitration_wait;
      }
      break;
    }
  }
}

void HierarchicalReduction::Impl::collect_c(HierarchicalReduction& h) {
  for (std::size_t i = 0; i < 4; ++i)
    select_final(i);
  c_written.fill(0);
  auto& st   = stats.bounded;
  auto  bank = [&](const MemoryResponse& r) {
    return (r.tag % roots.size()) / depth();
  };
  auto commit = [&](const MemoryResponse& response) {
    auto& r = roots[response.tag % roots.size()];
    require(r && r->sent && !r->ready && r->tag == response.tag &&
                response.address == r->task.work.context.cd_address(r->task.work.index, false),
            "失效的 C 响应");
    record_c_write(bank(response));
    if (c.trace_switches) {
      r->task.work.trace.c_due    = response.cycle;
      r->task.work.trace.c_commit = cycle;
    }
    r->task.b = response.value;
    r->ready  = true;
    ++st.c_return_commits;
  };
  if (c.c_return == CReturnPolicy::fifo) {
    // 原 FIFO 遇到单 bank 写口冲突即停。
    const auto limit = c.hierarchy.banked_roots() ? c.root_c_writes : bank_width();
    for (std::size_t k = 0; k < c.cd_reads() && h.c_results->available(); ++k) {
      if (c_written[bank(h.c_results->peek())] >= limit) {
        ++st.root_response_conflicts;
        break;
      }
      MemoryResponse response;
      h.c_results->receive(response);
      commit(response);
    }
  } else {
    // 先消费拍初的寄存数据，再回填空槽。本拍接收的 C 最早下拍写根表。
    const bool split    = c.c_return == CReturnPolicy::banked;
    bool       conflict = false;
    if (split) {
      for (std::size_t b = 0; b < c_count.size(); ++b) {
        if (!c_count[b])
          continue;
        commit(c_stage[2 * b]);
        if (c.root_c_writes == 2 && c_count[b] == 2) {
          commit(c_stage[2 * b + 1]);
          c_count[b] = 0;
        } else if (--c_count[b]) {
          c_stage[2 * b] = c_stage[2 * b + 1];
          conflict       = true;
        }
      }
    } else {
      std::size_t kept = 0;
      for (std::size_t i = 0; i < c_count[0]; ++i) {
        const auto& item = c_stage[i];
        if (c_written[bank(item)] >= c.root_c_writes ||
            (kept && c.c_return == CReturnPolicy::staged)) {
          conflict        = true;
          c_stage[kept++] = item;
        } else {
          st.c_return_bypasses += kept != 0;
          commit(item);
        }
      }
      c_count[0] = kept;
    }
    st.root_response_conflicts += conflict;
    for (std::size_t k = 0; k < c.cd_reads() && h.c_results->available(); ++k) {
      const auto b = split ? bank(h.c_results->peek()) : 0;
      if (c_count[b] == (split ? 2 : c_stage.size())) {
        ++st.c_return_input_stalls;
        break;
      }
      ++st.c_return_buffered;
      h.c_results->receive(c_stage[2 * b + c_count[b]++]);
    }
  }
  const auto  banks = c.hierarchy.root_banks();
  const auto  begin = next_read;
  std::size_t n     = 0;
  for (std::size_t j = 0; j < banks && n < c.cd_reads(); ++j) {
    const auto  b     = (begin + j) % banks;
    const auto  start = read_cursor[b];
    std::size_t sent  = 0;
    for (std::size_t t = 0; t < depth() && n < c.cd_reads(); ++t) {
      const auto idx = (start + t) % depth();
      auto&      r   = roots[b * depth() + idx];
      if (!r || r->sent)
        continue;
      if (sent >= bank_width()) {
        ++stats.bounded.root_read_conflicts;
        break;
      }
      const auto& w = r->task.work;
      const auto& ctx = w.context;
      const auto slot = ctx.private_c == UINT32_MAX ? UINT32_MAX : ctx.private_c + static_cast<std::uint32_t>(w.index);
      if (!h.c_reads->send({r->tag, ctx.cd_address(w.index, false), 0, ctx.allocation, slot, ctx.instruction,ctx.step}))
        return;
      if (c.trace_switches)
        r->task.work.trace.c_read = cycle;
      r->sent        = true;
      read_cursor[b] = (idx + 1) % depth();
      next_read      = (b + 1) % banks;
      ++sent;
      ++n;
    }
  }
}

// D 数据队列和在途写索引按实际输出端口分区。发往 TMEM 后只保留控制信息。
void HierarchicalReduction::Impl::write_tagged(HierarchicalReduction& h,
                                               std::array<bool, 32>&  drained) {
  auto&                    st    = stats.bounded;
  const auto               width = 4 * c.final_ports();
  const auto               tags  = pending.size() / width;
  std::array<unsigned, 16> returned{};
  for (std::size_t n = 0; n < c.cd_writes() && h.completions->free() && h.d_results->available();
       ++n) {
    const auto idx = h.d_results->peek().tag % pending.size();
    if (returned[idx / tags] >= c.hierarchy.acks_per_lane) {
      ++st.ack_conflicts;
      break;
    }
    ++returned[idx / tags];
    MemoryResponse ack;
    h.d_results->receive(ack);
    auto& entry = pending[idx];
    require(entry && entry->tag == ack.tag && st.live_tags, "过期或重复的 D 写标签");
    h.completions->send({entry->work, 0, ack.cycle, entry->sent_cycle, cycle});
    entry.reset();
    --st.live_tags;
    ++st.tag_acks;
  }
  std::array<bool, 8> updated{};
  auto                begin = next_write;
  std::size_t         sent  = 0;
  for (std::size_t j = 0; j < width && sent < c.cd_writes(); ++j) {
    auto  channel = (begin + j) % width;
    auto& q       = d_fifo[channel];
    if (q.empty() || q.front().due > cycle)
      continue;
    auto first = pending.begin() + static_cast<std::ptrdiff_t>(channel * tags);
    auto end   = first + static_cast<std::ptrdiff_t>(tags);
    auto it    = std::find(first, end, std::nullopt);
    if (it == end) {
      ++st.tag_wait;
      continue;
    }
    const auto& r = q.front().result;
    const auto& w = r.work;
    if (c.forward_d() && updated.at(w.owner)) {
      ++st.d_forward_port_wait;
      continue;
    }
    auto tag = (epoch + 1) * pending.size() + static_cast<std::size_t>(it - pending.begin());
    const auto& ctx = w.context;
    const auto slot = ctx.private_d == UINT32_MAX ? UINT32_MAX : ctx.private_d + static_cast<std::uint32_t>(w.index);
    if (!h.d_writes->send({tag, ctx.cd_address(w.index, true), static_cast<Fp32Bits>(r.value),
                           ctx.allocation, slot, ctx.instruction,ctx.step})) {
      ++stats.d_write_stalls;
      break;
    }
    ++epoch;
    // 仅在 D 送入寄存写通道后更新。单 bank 同拍另一笔写留在原 FIFO。
    if (c.forward_d()) {
      updated.at(w.owner) = true;
      forwarded.at(forward_index(w)) =
          ForwardWord{w.context.allocation.base, static_cast<Fp32Bits>(r.value)};
    }
    *it = PendingWrite{w, tag, cycle};
    ++st.tag_grants;
    ++st.live_tags;
    st.peak_tags = std::max(st.peak_tags, st.live_tags);
    q.pop_front();
    ++sent;
    next_write = (channel + 1) % width;
  }
  for (std::size_t channel = 0; channel < width; ++channel) {
    auto  id = final_lane(channel % 4, channel / 4);
    auto& q  = lanes[id].output;
    if (q.empty() || !q.front().to_d)
      continue;
    auto& fifo = d_fifo[channel];
    if (fifo.size() == c.writeback_queue / width) {
      ++st.write_fifo_full;
      ++stats.d_write_stalls;
      continue;
    }
    if (c.trace_switches)
      q.front().data.work.trace.fifo = cycle;
    fifo.push_back({q.front().data, 0, cycle + c.writeback_latency});
    st.peak_write_fifo = std::max(st.peak_write_fifo, fifo.size());
    q.pop_front();
    drained[id] = true;
    ++stats.d_selected;
  }
}

void HierarchicalReduction::Impl::observe(HierarchicalReduction& h) {
  std::size_t nr = 0, nc = 0, nd = 0;
  for (std::size_t b = 0; b < c.hierarchy.root_banks(); ++b) {
    const auto before = nr;
    for (std::size_t i = b * depth(); i < (b + 1) * depth(); ++i) {
      const auto& r = roots[i];
      if (r) {
        ++nr;
        nc += !r->ready;
      }
    }
    stats.bounded.peak_root_bank = std::max(stats.bounded.peak_root_bank, nr - before);
  }
  if (tree)
    nd += tree->write_count();
  for (const auto& q : d_fifo)
    nd += q.size();
  stats.peak_reductions = std::max(stats.peak_reductions, nr);
  stats.peak_writebacks = std::max(stats.peak_writebacks, nd);
  stats.root_wait_c += nc;
  if (c.deferred()) {
    csa_merges      = stats.bounded.csa_merges;
    csa_updates     = stats.bounded.csa_updates;
    csa_forwarded   = stats.bounded.csa_forwarded;
    feedback_stalls = stats.bounded.feedback_stalls;
    state_stalls    = stats.bounded.state_stalls;
    cpa_stalls      = stats.bounded.cpa_stalls;
    cpa_issued      = stats.bounded.cpa_issued;
  }
  live_tags           = stats.bounded.live_tags;
  ack_conflicts       = stats.bounded.ack_conflicts;
  tag_wait            = stats.bounded.tag_wait;
  bank_full           = stats.bounded.root_bank_full;
  bank_return_wait    = stats.bounded.root_response_conflicts;
  g3_borrowed         = stats.bounded.g3_borrowed;
  write_fifo_full     = stats.bounded.write_fifo_full;
  frame_releases      = stats.frame_releases;
  short_live          = stats.short_live;
  short_grants        = stats.short_grants;
  short_releases      = stats.short_releases;
  short_full          = stats.short_full;
  root_table_full     = stats.root_table_full;
  root_credit_blocked = stats.root_credit_blocked;
  borrowed.write(stats.borrowed_l1 + stats.borrowed_l2);
  accepted.write(stats.roots_accepted);
  finals.write(stats.final_issues);
  waiting_c.write(nc);
  pending_d.write(nd);
  stats.levels[3].queued  = nr;
  stats.hierarchy_pending = nr + nd + stats.bounded.live_tags;
  for (const auto& l : lanes)
    stats.hierarchy_pending += l.input.has_value() + l.flight.size() + l.output.size();
  std::size_t occupied = 0;
  for (const auto& f : finalize) {
    occupied += f.pending();
    stats.bounded.low_cycles += f.low.has_value();
    stats.bounded.sum_cycles += f.sum.has_value();
    stats.bounded.norm_cycles += f.normalized.has_value();
    stats.bounded.pack_cycles += f.result.has_value();
  }
  stats.bounded.peak_finalizer = std::max(stats.bounded.peak_finalizer, occupied);
  stats.hierarchy_pending += occupied;

  if (tree)
    tree->observe(h);
  std::size_t live_words = 0;
  for (std::size_t i = 0; i < c.engine_count(); ++i) {
    auto& s = stats.local[i];
    if (c.dp.fixed_k16())
      s.occupied = h.inputs[i]->available();
    else if (c.deferred()) {
      stats.hierarchy_pending += feedback[i].pending();
      const auto& held  = feedback[i].allocated;
      const auto  slots = static_cast<std::size_t>(std::count(held.begin(), held.end(), true));
      require(slots <= s.frames, "状态槽未随帧回收");
      s.occupied = h.inputs[i]->available() + slots;
    }
    live_words += s.occupied;
    require(s.occupied <= c.local_slots(), "局部数据容量超限");
    s.free_slots    = c.local_slots() - s.occupied;
    s.peak_occupied = std::max(s.peak_occupied, s.occupied);
    stats.hierarchy_pending += s.occupied + s.reserved + s.frames;
  }
  stats.bounded.peak_local_words = std::max(stats.bounded.peak_local_words, live_words);
  for (std::size_t i = 0; i < 4; ++i) {
    auto& s       = stats.levels[i];
    s.peak_queued = std::max(s.peak_queued, s.queued);
    s.peak_paired = std::max(s.peak_paired, s.paired);
    s.pair_wait += s.paired;
    queued[i].write(s.queued);
    paired[i].write(s.paired);
    issued[i].write(s.issued);
    blocked[i].write(s.backpressure);
  }
  changed.notify(sc_core::SC_ZERO_TIME);
}

HierarchicalReduction::HierarchicalReduction(sc_core::sc_module_name name, MmaPipelineConfig config)
    : sc_module(name),
      frames("frames", config.engine_count()),
      frame_results("frame_results", config.engine_count()),
      capacity("capacity", config.engine_count()),
      reservations("reservations", config.engine_count()),
      reserved("reserved", config.engine_count()),
      inputs("inputs", config.engine_count()) {
  config.validate();
  if (!config.hierarchical())
    throw std::invalid_argument("需要分层归约配置");
  impl_   = std::make_unique<Impl>(config);
  auto& p = *impl_;
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    auto& e = p.engines[i];
    e.clk(clk);
    e.reset(reset);
    e.in_valid(p.iv[i]);
    e.in_ready(p.ir[i]);
    e.input(p.input[i]);
    e.out_valid(p.ov[i]);
    e.out_ready(p.ready[i]);
    e.output(p.output[i]);
  }
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << p.changed;
}
HierarchicalReduction::~HierarchicalReduction() = default;
MmaStatistics HierarchicalReduction::statistics() const {
  return impl_->stats;
}
void HierarchicalReduction::drive() {
  auto& p = *impl_;
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    const auto& l     = p.lanes[i];
    const bool  valid = !reset.read() && l.input.has_value();
    p.iv[i].write(valid);
    p.input[i].write(valid
                         ? AddToken{false, l.input->a, l.input->b, 0, l.input->mask, l.tag, l.to_d}
                         : AddToken{});
    const auto capacity = p.tree ? p.tree->output_capacity(i) : p.c.engine_queue;
    p.ready[i].write(!reset.read() && l.output.size() < capacity);
  }
}
void HierarchicalReduction::tick() {
  auto& p = *impl_;
  if (reset.read()) {
    p.clear();
    for (std::size_t i = 0; i < p.c.engine_count(); ++i) {
      frames[i]->clear();
      frame_results[i]->clear();
      capacity[i]->clear();
      reservations[i]->clear();
      reserved[i]->clear();
      inputs[i]->clear();
    }
    c_reads->clear();
    c_results->clear();
    d_writes->clear();
    d_results->clear();
    completions->clear();
    p.observe(*this);
    return;
  }
  // 只消费拍初可见的数据。先取加法入口，后填新任务；最后捕获加法结果。
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    auto&      l     = p.lanes[i];
    const auto level = p.tree ? p.tree->level_of(i) : 3;
    auto&      s     = p.stats.levels[level];
    if (p.iv[i].read() && p.ir[i].read()) {
      if (p.c.trace_switches && l.to_d)
        l.input->work.trace.add = p.cycle;
      l.flight.push_back({l.input->work, l.to_d});
      if (l.to_d) {
        ++p.stats.final_issues;
        auto groups = l.input->work.context.groups;
        ++p.stats.bounded.group_final.at(groups - 1);
        if (p.tree)
          p.tree->record_borrow(level, groups);
      }
      ++s.issued;
      ++p.stats.add_tasks;
      if (l.input->mask == 3)
        ++p.stats.binary_adds;
      else
        ++s.bypasses;
      ++l.tag;
      l.input.reset();
    }
    if (p.ov[i].read() && !p.ready[i].read()) {
      ++s.backpressure;
      if (p.tree)
        p.tree->record_output(i, true);
    }
  }
  std::array<bool, 32> drained{};

  if (p.c.tmem.tag_ack)
    p.write_tagged(*this, drained);
  else
    p.tree->write_table(*this, drained);
  for (std::size_t i = 0; i < p.c.engine_count(); ++i)
    p.admit(*this, i);
  if (p.c.deferred()) {
    p.collect_c(*this);
    p.deferred_step(*this);
  } else {
    p.tree->step(*this, drained);
  }
  for (std::size_t i = 0; i < p.lanes.size(); ++i)
    if (p.ov[i].read() && p.ready[i].read()) {
      auto& l = p.lanes[i];
      Impl::require(!l.flight.empty(), "加法返回没有关联的任务");
      if (p.c.trace_switches && l.flight.front().to_d)
        l.flight.front().work.trace.sum = p.cycle;
      l.output.push_back(
          {{l.flight.front().work, p.output[i].read().result}, l.flight.front().to_d});
      l.flight.pop_front();
      if (p.tree)
        p.tree->record_output(i, false);
    }
  ++p.cycle;
  p.observe(*this);
}
void HierarchicalReduction::trace(sc_core::sc_trace_file* f, bool compute) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto& p      = *impl_;
  const auto  prefix = std::string(name()) + ".";
  for (std::size_t i = 0; i < 4; ++i) {
    const auto n = prefix + "level" + std::to_string(i) + ".";
    sc_core::sc_trace(f, p.queued[i], n + "queued");
    sc_core::sc_trace(f, p.paired[i], n + "paired");
    sc_core::sc_trace(f, p.issued[i], n + "issued");
    sc_core::sc_trace(f, p.blocked[i], n + "backpressure");
  }
  if (p.c.deferred()) {
    sc_core::sc_trace(f, p.csa_updates, prefix + "csa_updates");
    sc_core::sc_trace(f, p.csa_merges, prefix + "csa_merges");
    sc_core::sc_trace(f, p.csa_forwarded, prefix + "csa_forwarded");
    sc_core::sc_trace(f, p.state_stalls, prefix + "state_stalls");
    sc_core::sc_trace(f, p.feedback_stalls, prefix + "feedback_stalls");
    sc_core::sc_trace(f, p.cpa_stalls, prefix + "cpa_stalls");
    sc_core::sc_trace(f, p.cpa_issued, prefix + "cpa_issued");
  }

  if (p.tree)
    p.tree->trace(f, prefix);
  sc_core::sc_trace(f, p.frame_releases, prefix + "frame_releases");
  sc_core::sc_trace(f, p.short_live, prefix + "short_live");
  sc_core::sc_trace(f, p.short_grants, prefix + "short_grants");
  sc_core::sc_trace(f, p.short_releases, prefix + "short_releases");
  sc_core::sc_trace(f, p.short_full, prefix + "short_full");
  sc_core::sc_trace(f, p.live_tags, prefix + "live_tags");
  sc_core::sc_trace(f, p.ack_conflicts, prefix + "ack_conflicts");
  sc_core::sc_trace(f, p.tag_wait, prefix + "tag_wait");
  sc_core::sc_trace(f, p.bank_full, prefix + "bank_full");
  sc_core::sc_trace(f, p.bank_return_wait, prefix + "bank_return_wait");
  sc_core::sc_trace(f, p.g3_borrowed, prefix + "g3_borrowed");
  sc_core::sc_trace(f, p.write_fifo_full, prefix + "write_fifo_full");
  sc_core::sc_trace(f, p.root_table_full, prefix + "root_table_full");
  sc_core::sc_trace(f, p.root_credit_blocked, prefix + "root_credit_blocked");
  sc_core::sc_trace(f, p.borrowed, prefix + "borrowed");
  sc_core::sc_trace(f, p.accepted, prefix + "roots_accepted");
  sc_core::sc_trace(f, p.finals, prefix + "final_issues");
  sc_core::sc_trace(f, p.waiting_c, prefix + "waiting_c");
  sc_core::sc_trace(f, p.pending_d, prefix + "pending_d");
  if (compute)
    for (const auto& e : p.engines)
      e.trace(f);
}
}
