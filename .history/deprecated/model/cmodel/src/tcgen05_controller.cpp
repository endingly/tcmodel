#include "tcgen05_controller.hpp"
#include <tcmodel/cmodel/operand_layout.hpp>
namespace tcmodel::detail {
std::size_t Tcgen05Controller::occupied() const {
  return slots.size() - std::count(slots.begin(), slots.end(), std::nullopt);
}
std::size_t Tcgen05Controller::finished() const {
  return std::count_if(queue.begin(), queue.end(), [](auto& p) { return p.done(); });
}
bool Tcgen05Controller::legal(const MmaRequest& r) const {
  if (r.a_source != OperandSource::smem)
    return false;
  const auto [m, n, k] = r.shape;
  if (!is_tcgen05_fp16(r.shape) || !r.steps || r.step >= r.steps ||
      (r.mode != AccumulatorMode::accumulate && r.mode != AccumulatorMode::overwrite) ||
      r.a.size() != m * k || r.b.size() != k * n ||
      r.c.size() != (r.step || r.mode == AccumulatorMode::overwrite ? 0 : m * n) ||
      config.resident_bytes(r.shape) > config.shared.capacity)
    return false;
  if (r.steps == 1)
    return true;
  auto it = chains.find(r.chain_id);
  if (!r.step)
    return it == chains.end();
  return r.mode == AccumulatorMode::accumulate && it != chains.end() && it->second.next == r.step &&
         it->second.steps == r.steps && it->second.shape.m == m && it->second.shape.n == n;
}
bool Tcgen05Controller::can_follow(const MmaRequest& r) const {
  if (!r.step || chains.at(r.chain_id).ready)
    return true;
  if (!config.segment_chain || r.shape.m != 128 || r.shape.n != 256)
    return false;
  for (auto& p : queue)
    if (p.intermediate && !p.handed && p.chain == r.chain_id)
      return p.completed_by_segment[0] == 32 &&
             (!config.late_handoff || p.dispatched == p.blocks());
  return false;
}
void Tcgen05Controller::drive(MmaRequestManager& h) {
  const auto& r = h.input.read();
  // Sample before the edge. A simultaneous grant to the other client must
  // not change the reason recorded for this client's stall.
  const bool valid_input = !h.reset.read() && legal(r);
  lacks_columns          = valid_input && !r.step &&
                  !h.tmem->available(tcgen05_columns(r.shape), config.pack_m64 && r.shape.m == 64);
  const bool eligible =
      valid_input && queue.size() < config.instruction_slots && can_follow(r) &&
      (staged || lookahead || h.shared_memory->can_allocate(config.resident_bytes(r.shape)));
  only_columns = eligible && lacks_columns;
  h.in_ready.write(eligible && !lacks_columns);
  bool valid = !h.reset.read() && !queue.empty() && queue.front().done();
  h.out_valid.write(valid);
  MmaResponse response;
  if (valid) {
    const auto& p  = queue.front();
    response.shape = p.timing.shape;
    response.tag   = p.timing.tag;
    if (!p.intermediate)
      response.d = h.tmem->snapshot(p.allocation, p.layout);
  }
  h.output.write(response);
}
void Tcgen05Controller::accept(MmaRequestManager& h, const MmaRequest& r, std::uint64_t now) {
  const auto [m, n, k] = r.shape;
  auto& p              = queue.emplace_back();
  p.timing             = {r.tag, r.shape, now, no_cycle, no_cycle, no_cycle, stats.accepted++};
  p.overwrite          = r.mode == AccumulatorMode::overwrite;
  p.intermediate       = r.step + 1 < r.steps;
  p.chain              = r.chain_id;
  p.layout             = tcgen05_layout(r.shape, m == 64 ? config.tcgen05_lane : 0);
  if (!r.step) {
    p.allocation =
        h.tmem->allocate(tcgen05_columns(r.shape), p.timing.sequence, config.pack_m64 && m == 64);
    if (p.allocation.lanes == TmemLanes::low)
      ++stats.low_allocations;
    if (p.allocation.lanes == TmemLanes::high) {
      ++stats.high_allocations;
      p.layout = tcgen05_layout(r.shape, 16);
    }
    if (!p.overwrite) {
      h.tmem->initialize(p.allocation, p.layout, r.c);
      stats.tmem_initialized_words += m * n;
    }
    payload += 4 * m * n;
    stats.peak_tmem_payload = std::max(stats.peak_tmem_payload, payload);
  } else {
    p.allocation = chains.at(r.chain_id).allocation;
    if (!chains.at(r.chain_id).ready) {
      for (auto& prior : queue) {
        if (&prior == &p || !prior.intermediate || prior.handed || prior.chain != r.chain_id)
          continue;
        prior.handed     = true;
        p.predecessor    = &prior;
        p.timing.handoff = true;
        break;
      }
      if (!p.predecessor)
        SC_REPORT_FATAL("tcgen05", "跨段前驱丢失");
    }
    if (p.allocation.lanes == TmemLanes::high)
      p.layout = tcgen05_layout(r.shape, 16);
    chains.erase(r.chain_id);
  }
  if (p.intermediate)
    chains.emplace(r.chain_id, Chain{p.allocation, r.shape, r.step + 1, r.steps, false});

  if (staged) {
    p.base                  = staged->base;
    p.dispatched            = staged->dispatched;
    p.timing.staged_at      = staged->timing.staged_at;
    p.timing.first_dispatch = staged->timing.first_dispatch;
    p.timing.staged_blocks  = p.dispatched;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      auto& slot = slots[i];
      if (!slot || slot->parent != &*staged)
        continue;
      slot->parent = &p;
      if (!h.bindings->send({i, slot->sequence, p.allocation}))
        SC_REPORT_FATAL("tcgen05", "已提前调度的内部块缺少列区绑定");
    }
    staged.reset();
  } else if (lookahead) {
    p.base = lookahead->base;
    stats.prefetch_lead += now - lookahead->cycle;
    lookahead.reset();
  } else
    p.base = load_ab(h, r);
}
std::size_t Tcgen05Controller::load_ab(MmaRequestManager& h, const MmaRequest& r) {
  const auto [m, n, k] = r.shape;
  // The canonical layout spans the entire instruction, including any unused atom lanes.
  const auto bytes   = config.resident_bytes(r.shape);
  const auto address = h.shared_memory->allocate(bytes);
  shared += bytes;
  std::vector<std::uint32_t> words(bytes / 4);
  if (config.smem_operands) {
    auto a   = config.smem_operands->a.descriptor(address);
    auto b   = config.smem_operands->b.descriptor(address + config.resident_a_bytes(r.shape));
    auto put = [&](std::size_t addr, Fp16Bits v) {
      words.at((addr - address) / 4) |= static_cast<std::uint32_t>(v) << ((addr % 4) * 8);
    };
    for (std::size_t i = 0; i < m * k; ++i)
      put(fp16_smem_address(a, config.smem_operands->a.format.major, i / k, i % k), r.a[i]);
    for (std::size_t i = 0; i < k * n; ++i)
      put(fp16_smem_address(b, config.smem_operands->b.format.major, i % n, i / n), r.b[i]);
    h.shared_memory->initialize(address, words);
    return address;
  }
  auto pack = [&](std::size_t base, std::size_t i, bool a, Fp16Bits v) {
    auto offset = operand_element_address(base, i, a ? 256 : 128, config.dp.reference_width(),
                                          config.operand_layout, a ? k : 0);
    words.at(offset / 4) |= static_cast<std::uint32_t>(v) << ((offset % 4) * 8);
  };
  for (std::size_t i = 0; i < m * k; ++i)
    pack(i / 256 * 512, i % 256, true, r.a[i]);
  for (std::size_t i = 0; i < k * n; ++i)
    pack(m * k * 2 + (i % n) / 8 * 256, i / n * 8 + i % 8, false, r.b[i]);
  h.shared_memory->initialize(address, words);
  return address;
}
void Tcgen05Controller::stage(MmaRequestManager& h, const MmaRequest& r, std::uint64_t now) {
  // Stable, unaccepted input. Do not enter the ordered DP path until every
  // older DP handshake has been observed, including the last partial beat.
  if (staged || !h.in_valid.read() || !only_columns || queue.size() != 1 || r.step ||
      r.shape.m != 128 || r.shape.n != 256)
    return;
  const auto& old = queue.front();
  if (old.intermediate || old.timing.shape.m != 128 || old.timing.shape.n != 256 ||
      old.timing.dp_count != 128 * 256)
    return;
  auto& p            = staged.emplace();
  p.timing.shape     = r.shape;
  p.timing.staged_at = now;
  p.base             = load_ab(h, r);
  p.overwrite        = r.mode == AccumulatorMode::overwrite;
}
void Tcgen05Controller::dispatch(MmaRequestManager& h, std::uint64_t now) {
  if (!h.commands->free())
    return;
  for (auto& p : queue) {
    if (p.dispatched == p.blocks())
      continue;
    // Preserve descriptor order. Never read C until all D acknowledgments
    // for this 32-column segment of the preceding step have arrived.
    if (p.predecessor && p.predecessor->completed_by_segment.at(p.dispatched / 32) != 32)
      return;
    return launch(h, p, now);
  }
  if (staged && staged->dispatched < staged->blocks())
    launch(h, *staged, now);
}
void Tcgen05Controller::launch(MmaRequestManager& h, Instruction& p, std::uint64_t now) {
  auto slot = std::find(slots.begin(), slots.end(), std::nullopt);
  if (slot == slots.end())
    return;
  const auto [m, n, k] = p.timing.shape;
  const auto row = p.dispatched % (m / 16) * 16, col = p.dispatched / (m / 16) * 8;
  MmaContext ctx;
  ctx.shape  = {16, 8, k};
  ctx.groups = ctx.leaves = ctx.tree_size = 1;
  ctx.slot                                = slot - slots.begin();
  ctx.sequence                            = stats.instruction_tiles++;
  ctx.accepted                            = now;
  if (!p.dispatched)
    p.timing.first_dispatch = now;
  ctx.overwrite = p.overwrite;
  if (config.smem_operands) {
    ctx.a           = p.base;
    ctx.b           = p.base + config.resident_a_bytes(p.timing.shape);
    ctx.smem_row    = static_cast<std::uint16_t>(row);
    ctx.smem_column = static_cast<std::uint16_t>(col);
  } else {
    ctx.a = p.base + row * k * 2;
    ctx.b = p.base + (m + col) * k * 2;
  }
  ctx.allocation  = p.allocation;
  const auto lane = ctx.allocation.generation ? p.layout.address(p.allocation, row * n).lane : row;
  ctx.layout      = {lane, col, 16, 8};
  *slot           = Slot{&p, ctx.sequence, {}, col / 32};
  ++p.dispatched;
  if (!h.commands->send(ctx))
    SC_REPORT_FATAL("tcgen05", "子块命令通道容量不一致");
}
void Tcgen05Controller::collect(MmaRequestManager& h) {
  auto lookup = [&](std::size_t index, std::uint64_t seq) -> Slot& {
    auto& s = slots.at(index);
    if (!s || s->sequence != seq)
      SC_REPORT_FATAL("tcgen05", "子块代次错误");
    return *s;
  };
  MmaIssue issue;
  for (std::size_t i = 0; i < config.engine_count() && h.issues->receive(issue); ++i) {
    auto& p = *lookup(issue.slot, issue.sequence).parent;
    if (!p.allocation.generation || issue.cycle < p.timing.accepted)
      SC_REPORT_FATAL("tcgen05", "整指令接收前发生 DP 发射");
    auto& t = p.timing;
    ++t.dp_count;
    t.first_issue = std::min(t.first_issue, issue.cycle);
    t.last_issue  = std::max(t.last_issue, issue.cycle);
    if (config.trace_switches)
      ++p.issues[issue.cycle];
  }
  MmaCommit commit;
  for (std::size_t i = 0; i < config.cd_writes() && h.completions->receive(commit); ++i) {
    const auto& ctx   = commit.work.context;
    auto&       slot  = lookup(ctx.slot, ctx.sequence);
    auto&       p     = *slot.parent;
    auto        index = commit.work.index;
    if (!commit.work.final || index >= 128 || slot.written.test(index))
      SC_REPORT_FATAL("tcgen05", "重复或越界的写确认");
    auto& end = p.timing.compute_done;
    end       = end == no_cycle ? commit.cycle : std::max(end, commit.cycle);
    if (config.trace_switches && commit.write_cycle >= p.timing.last_write)
      p.timing.last_output = commit.work.trace;
    p.timing.last_write  = std::max(p.timing.last_write, commit.write_cycle);
    p.timing.backend_ack = std::max(p.timing.backend_ack, commit.ack_cycle);
    p.timing.all_acks    = stats.cycles - 1;
    if (slot.written.set(index).all()) {
      if (config.segment_chain && p.timing.shape.m == 128 && p.timing.shape.n == 256) {
        auto& blocks = p.completed_by_segment.at(slot.segment);
        if (++blocks == 32 && slot.segment == 0)
          p.timing.first_segment = p.timing.all_acks;
      }
      ++p.completed;
      slots[ctx.slot].reset();
    }
  }
}
void Tcgen05Controller::retire(MmaRequestManager& h, std::uint64_t now) {
  auto&      p     = queue.front();
  const auto shape = p.timing.shape;
  h.shared_memory->release(p.base);
  shared -= config.resident_bytes(shape);
  if (p.intermediate) {
    if (p.handed) {
      for (auto& later : queue)
        if (later.predecessor == &p)
          later.predecessor = nullptr;
    } else
      chains.at(p.chain).ready = true;
  } else {
    h.tmem->release(p.allocation);
    payload -= shape.m * shape.n * 4;
    stats.tmem_exported_words += shape.m * shape.n;
  }
  if (p.timing.dp_count != shape.m * shape.n)
    SC_REPORT_FATAL("tcgen05", "DP 发射事件数量不守恒");
  if (config.trace_switches) {
    auto&         t        = p.timing;
    unsigned      run      = 0;
    std::uint64_t count    = 0;
    auto          previous = t.first_issue;
    const auto    engines  = config.engine_count();
    for (const auto& [cycle, width] : p.issues) {
      if (width > engines)
        SC_REPORT_FATAL("tcgen05", "单拍 DP 发射越界");
      if (cycle > previous || width < engines) {
        t.first_hole = std::min(t.first_hole, previous);
        t.last_hole  = width < engines ? cycle : cycle - 1;
        t.empty_beats += cycle - previous;
        t.partial_beats += width < engines;
        run = 0;
      }
      if (width == engines)
        ++run;
      count += width;
      if (run == 16 && t.full_run == no_cycle) {
        t.full_run       = cycle - 15;
        t.prefix_missing = (cycle - t.first_issue + 1) * engines - count;
      }
      previous = cycle + 1;
    }
  }
  p.timing.retired = now;
  stats.timings.push_back(p.timing);
  ++stats.retired;
  queue.pop_front();
}
void Tcgen05Controller::tick(MmaRequestManager& h) {
  if (h.reset.read()) {
    lookahead.reset();
    staged.reset();
    if (config.early_schedule)
      h.bindings->clear();
    if (config.prefetch_ab)
      h.prefetch->clear();
    queue.clear();
    chains.clear();
    std::fill(slots.begin(), slots.end(), std::nullopt);
    payload = shared = 0;
    stats            = {};
    h.commands->clear();
    h.completions->clear();
    h.issues->clear();
    return;
  }
  auto        now = stats.cycles++;
  const auto& r   = h.input.read();
  if (h.in_valid.read()) {
    if (!legal(r)) {
      SC_REPORT_ERROR("tcgen05", "无效的单 CTA 稠密 FP16 指令、输入长度或链依赖");
      return;
    }
    if (!h.in_ready.read()) {
      ++stats.admission_stalls;
      if (r.step && !can_follow(r))
        ++stats.tmem_chain_wait;
      if (only_columns)
        ++stats.column_capacity_wait;
      if (lacks_columns)
        ++stats.instruction_tmem_wait;
    }
  }
  // A blocked ready/valid offer must remain stable. Only A/B are staged;
  // the instruction, C, and TMEM ownership remain unaccepted until handshake.
  if (config.prefetch_ab && h.in_valid.read() && only_columns && !lookahead && r.shape.m == 128 &&
      r.shape.n > 128 && !queue.empty() && queue.back().dispatched == queue.back().blocks() &&
      (!config.prefetch_tail || queue.back().blocks() - queue.back().completed <= 2) &&
      h.prefetch->free()) {
    const auto base = load_ab(h, r);
    lookahead       = Lookahead{base, now};
    if (!h.prefetch->send({base, base + config.resident_a_bytes(r.shape)}))
      SC_REPORT_FATAL("tcgen05", "预取描述符丢失");
    ++stats.prefetch_started;
  }
  if (config.early_schedule)
    stage(h, r, now);
  if (h.out_valid.read()) {
    if (h.out_ready.read())
      retire(h, now);
    else
      ++stats.response_stalls;
  }
  dispatch(h, now);
  stats.peak_contexts = std::max(stats.peak_contexts, occupied());
  collect(h);
  if (h.in_valid.read() && h.in_ready.read())
    accept(h, r, now);
  stats.peak_storage.shared = std::max(stats.peak_storage.shared, shared);
  stats.peak_instructions   = std::max(stats.peak_instructions, queue.size() + staged.has_value());
  stats.peak_commands = std::max(stats.peak_commands, config.queues.commands - h.commands->free());
  stats.peak_completions = std::max(stats.peak_completions, finished());
}
}
