#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tcmodel/cmodel/operand_collector.hpp>
#include <unordered_map>
#include "local_a_ports.hpp"
#include "operand_study.hpp"
namespace tcmodel {
/** @brief 数值仅存于固定缓存区；描述符与读取关联只保存索引和状态。 */
struct OperandCollector::Impl {
  struct Field {
    std::size_t index{}, shift{};
  };
  struct Word {
    std::size_t        address{};
    std::vector<Field> fields;
  };
  struct Panel {
    bool          active{}, reused{};
    std::uint64_t generation{};
    MmaBatch      descriptor;
    std::size_t   row{}, column{}, rows{}, columns{}, received{}, remaining{}, outstanding{}, ar{},
        br{};
    std::vector<Fp16Bits> data;
    std::vector<bool>     valid;
    std::vector<Word>     aw, bw;
    detail::AbBinding     binding;
    std::bitset<8>        unpublished;  // Assertion mirror of B tags, never drives readiness.
  };
  struct Slot {
    MmaBatch                 batch;
    std::size_t              panel{};
    std::vector<std::size_t> a_sent, b_sent;
  };
  struct Read {
    std::size_t   panel{}, word{};
    std::uint64_t generation{};
  };
  detail::OperandEndpoint* endpoint{};
  bool merged() const { return endpoint && endpoint->merged; }
  bool retained() const { return endpoint && endpoint->retained; }
  // K16 panels have two 128-lane halves, each with 64 A then 64 B.
  static std::size_t half(std::size_t i) { return (i / 128) * 64 + (i % 64); }
  MmaPipelineConfig                       config;
  std::vector<std::optional<Slot>>        slots;
  std::vector<Panel>                      panels;
  std::unordered_map<std::uint64_t, Read> am, bm;
  std::uint64_t                           tag{1};
  MmaStatistics                           stats;
  sc_core::sc_signal<std::uint64_t>       occupancy{"occupancy"}, a_pending{"a_pending"},
      b_pending{"b_pending"}, data_bytes{"data_bytes"}, panel_count{"panels"};
  sc_core::sc_vector<sc_core::sc_signal<bool>>          active;
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> epochs, remaining, loaded;
  explicit Impl(MmaPipelineConfig c)
      : config(c),
        slots(c.queues.operands),
        panels(c.operand_panel_count() + c.prefetch_ab),
        active("panel_active", panels.size()),
        epochs("panel_epoch", panels.size()),
        remaining("panel_remaining", panels.size()),
        loaded("panel_loaded", panels.size()) {
    for (auto& p : panels) {
      p.data.resize(c.operand_panel_bytes() / 2);
      p.valid.resize(p.data.size());
    }
  }
  [[noreturn]] static void fail(const char* message) {
    SC_REPORT_FATAL("tcmodel/OperandCollector", message);
    throw std::logic_error(message);
  }
  void observe() {
    const auto used = static_cast<std::size_t>(
        std::count_if(slots.begin(), slots.end(), [](const auto& s) { return s.has_value(); }));
    occupancy.write(used);
    a_pending.write(am.size());
    b_pending.write(bm.size());
    std::size_t bytes = 0, count = 0;
    for (std::size_t i = 0; i < panels.size(); ++i) {
      const auto& p = panels[i];
      active[i].write(p.active);
      epochs[i].write(p.generation);
      remaining[i].write(p.remaining);
      loaded[i].write(static_cast<std::uint64_t>(std::count(p.valid.begin(), p.valid.end(), true)));
      if (p.active) {
        ++count;
        bytes += 2 * p.descriptor.lanes * (p.rows + p.columns);
      }
    }
    stats.operand_active_bytes  = bytes;
    stats.operand_active_panels = count;
    data_bytes.write(bytes);
    panel_count.write(count);
    stats.peak_operands           = std::max(stats.peak_operands, used);
    stats.peak_operand_data_bytes = std::max(stats.peak_operand_data_bytes, bytes);
    stats.peak_operand_panels     = std::max(stats.peak_operand_panels, count);
    if (bytes > config.operand_data_bytes())
      fail("操作数缓存数据预算超限");
  }
  std::size_t index(std::size_t flat) const {
    // 两个独立 K8 半面板共用一份句柄与生命周期。
    return config.dp.fixed_k16() ? ((flat / 8) % 2) * 128 + (flat / 16) * 8 + flat % 8 : flat;
  }
  std::vector<Word> words(const MmaBatch& b, bool a, std::size_t row, std::size_t col,
                          std::size_t rows, std::size_t cols, bool cache) const {
    std::map<std::size_t, std::vector<Field>> fields;
    const auto&                               ctx = b.context;
    const auto*                               layout =
        config.smem_operands ? &(a ? config.smem_operands->a : config.smem_operands->b) : nullptr;
    const auto descriptor = layout ? layout->descriptor(a ? ctx.a : ctx.b) : SmemDescriptor{};
    for (std::size_t outer = 0; outer < (a ? rows : cols); ++outer)
      for (std::size_t lane = 0; lane < b.lanes; ++lane) {
        const auto k = b.group * config.dp.dp_width + lane;
        const auto address =
            layout ? fp16_smem_address(descriptor, layout->format.major,
                                       (a ? ctx.smem_row + row : ctx.smem_column + col) + outer, k)
            : a    ? operand_element_address(ctx.a, (row + outer) * ctx.shape.k + k,
                                             ctx.shape.m * ctx.shape.k, config.dp.reference_width(),
                                             config.operand_layout, ctx.shape.k)
                   : operand_element_address(ctx.b, k * ctx.shape.n + col + outer,
                                             ctx.shape.k * ctx.shape.n, config.dp.reference_width(),
                                             config.operand_layout);
        fields[address & ~std::size_t{3}].push_back(
            {index((cache && !a ? rows * b.lanes : 0) + outer * b.lanes + lane),
             (address % 4) * 8});
      }
    std::vector<Word> result;
    for (auto& [address, uses] : fields)
      result.push_back({address, std::move(uses)});
    // Apply the same fixed permutation to the address-sorted word list for
    // every layout. Move the return routing metadata together with the word.
    if (config.reorder_b && cache && !a && result.size() == 64) {
      auto sorted = std::move(result);
      result.reserve(64);
      for (unsigned g = 0; g < 8; ++g)
        for (unsigned j = 0; j < 8; ++j) {
          auto x = 32 * (g / 4) + 8 * ((g % 2) ^ 1) + 16 * (j / 4) + 4 * ((j % 4) / 2) +
                   2 * ((g / 2) % 2) + j % 2;
          result.push_back(std::move(sorted[x]));
        }
    }
    return result;
  }
};
OperandCollector::OperandCollector(sc_core::sc_module_name n, MmaPipelineConfig c)
    : sc_module(n), a_roots("a_roots", c.rows), b_roots("b_roots", c.columns) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
OperandCollector::~OperandCollector() = default;
MmaStatistics OperandCollector::statistics() const {
  return impl_->stats;
}
void OperandCollector::attach(detail::OperandEndpoint& e) {
  auto& p = *impl_;
  if (sc_core::sc_is_running() || p.endpoint || p.config.prefetch_ab || !p.config.dp.fixed_k16() ||
      p.config.broadcast_width != 16 || (e.retained && e.merged))
    throw std::invalid_argument("unsupported collector study");
  p.endpoint = &e;
  if (e.merged || e.retained)
    for (auto& panel : p.panels) {
      std::vector<Fp16Bits>(e.merged || (e.direct && e.direct->pooled()) ? 0 : 128)
          .swap(panel.data);
    }
}
// The fabric writes the panel before advance(). Publication follows root reads.
// SW32 places each complete K16 column in eight consecutive words.
void OperandCollector::deposit_b(std::uint64_t tag, std::uint64_t serial, std::size_t address,
                                 const std::uint32_t* data) {
  auto&      p      = *impl_;
  auto&      direct = *p.endpoint->direct;
  const auto route  = static_cast<std::uint8_t>(tag >> 3);
  const auto column = route & 7u;
  auto&      panel  = p.panels.at(route >> 4);
  if (direct.writing || tag >= 512 || tag % 8 || address % 32 || !panel.active ||
      panel.binding.serial != serial || (panel.generation & 1) != ((route >> 3) & 1) ||
      panel.unpublished.test(column))
    Impl::fail("invalid direct B write");
  auto*           target = direct.pooled() ? &direct.banks[column & 1]->write(route) : nullptr;
  std::bitset<16> lanes;
  for (unsigned k = 0; k < 8; ++k) {
    const auto& entry = p.bm.at(tag + k);
    const auto& word  = panel.bw.at(entry.word);
    if (entry.panel != static_cast<unsigned>(route >> 4) || entry.generation != panel.generation ||
        entry.word != (tag & 63) + k || word.address != address + 4 * k)
      Impl::fail("stale direct B route");
    for (auto field : word.fields) {
      const auto idx  = Impl::half(field.index);
      const auto lane = (idx / 64) * 8 + idx % 8;
      if ((idx % 64) / 8 != column || lanes.test(lane) || panel.valid.at(field.index))
        Impl::fail("incorrect direct B column");
      (target ? target->at(lane) : panel.data.at(idx)) =
          static_cast<Fp16Bits>(data[k] >> field.shift);
      lanes.set(lane);
    }
  }
  if (!lanes.all())
    Impl::fail("incomplete direct B write");
  panel.unpublished.set(column);
  direct.writing = route;
  ++direct.stats.writes;
  direct.stats.paused_writes += p.endpoint->paused(p.stats.cycles);
}
std::size_t OperandCollector::active_panels() const {
  return impl_->panel_count.read();
}
std::size_t OperandCollector::valid_bytes() const {
  const auto& p     = *impl_;
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < p.panels.size(); ++i)
    if (p.active[i].read())
      bytes += 2 * p.loaded[i].read();
  return bytes;
}
void OperandCollector::tick() {
  if (!impl_->endpoint || !impl_->endpoint->local)
    advance();
}
void OperandCollector::advance() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    if (p.endpoint) {
      p.endpoint->requests.clear();
      p.endpoint->answers.clear();
      p.endpoint->released.clear();
      p.endpoint->taps.clear();
      if (auto& d = p.endpoint->direct) {
        for (auto& bank : d->banks)
          if (bank)
            bank->clear();
        d->transfer.reset();
        d->tags.clear();
        d->writing.reset();
      }
    }
    for (auto& s : p.slots)
      s.reset();
    for (auto& panel : p.panels) {
      panel.binding = {};
      panel.active  = false;
      panel.unpublished.reset();
      panel.generation = 0;
      panel.received = panel.remaining = panel.outstanding = panel.ar = panel.br = 0;
      panel.aw.clear();
      panel.bw.clear();
      std::fill(panel.valid.begin(), panel.valid.end(), false);
    }
    p.am.clear();
    p.bm.clear();
    p.tag   = 1;
    p.stats = {};
    if (c.prefetch_ab)
      prefetch->clear();
    batches->clear();
    panel_releases->clear();
    a_reads->clear();
    b_reads->clear();
    a_results->clear();
    b_results->clear();
    for (auto& root : a_roots)
      root->clear();
    for (auto& root : b_roots)
      root->clear();
    p.observe();
    return;
  }
  const auto now          = p.stats.cycles++;
  const bool packed       = p.endpoint && p.endpoint->packed;
  auto*      direct       = p.endpoint ? p.endpoint->direct.get() : nullptr;
  unsigned   b_root_reads = 0;
  /// 每个根按批次序发射；缓存命中不改变寄存通道或算术级的握手边界。
  auto emit = [&](bool a) {
    auto& roots = a ? a_roots : b_roots;
    for (std::size_t root = 0; root < roots.size(); ++root) {
      std::optional<std::size_t> chosen;
      for (std::size_t i = 0; i < p.slots.size(); ++i)
        if (p.slots[i]) {
          const auto& s    = *p.slots[i];
          const auto& sent = a ? s.a_sent : s.b_sent;
          if (root >= sent.size() || sent[root] == s.batch.lanes)
            continue;
          if (!chosen || s.batch.sequence < p.slots[*chosen]->batch.sequence)
            chosen = i;
        }
      if (!chosen)
        continue;
      auto&       s      = *p.slots[*chosen];
      auto&       sent   = a ? s.a_sent : s.b_sent;
      const auto& panel  = p.panels[s.panel];
      const auto  offset = sent[root], count = std::min(c.broadcast_width, s.batch.lanes - offset);
      const auto  first                  = a ? (s.batch.row - panel.row + root) * s.batch.lanes
                                             : (panel.rows + s.batch.column - panel.column + root) * s.batch.lanes;
      const detail::LineResponse* answer = nullptr;
      if (p.merged()) {
        if (!p.endpoint->answers.available() || p.endpoint->paused(now))
          continue;
        answer = &p.endpoint->answers.peek();
        if (answer->tag != s.batch.sequence)
          continue;
        if (answer->serial != panel.binding.serial || answer->generation != panel.generation)
          Impl::fail("expired shared batch");
      }
      bool ready = true;
      if (!answer)
        for (std::size_t k = 0; k < count; ++k) {
          const auto idx = p.index(first + offset + k);
          if (a && p.retained()) {
            auto at = panel.binding.a->ready[Impl::half(idx)];
            ready   = ready && at && at <= now;
          } else
            ready = ready && panel.valid[idx];
        }
      if (a && packed) {
        const bool valid = p.endpoint->local->valid(*panel.binding.a, first / 16);
        if (valid != ready)
          Impl::fail("register and element readiness disagree");
        ready = valid;
      }
      if (!ready) {
        ++p.stats.operand_root_missing;
        continue;
      }
      if (a && p.endpoint && p.endpoint->local) {
        if (!roots[root]->free()) {
          ++p.stats.operand_root_blocked;
          continue;
        }
        if (!p.endpoint->local->read(*panel.binding.a, first / 16))
          continue;
      }
      if (!a && direct) {
        // Two column-parity banks, one read and one independent write each.
        if (!roots[root]->free()) {
          ++p.stats.operand_root_blocked;
          continue;
        }
        auto column = first / 16 - panel.rows;
        if (column % 2 != root || panel.unpublished.test(column))
          Impl::fail("early or misbanked direct B read");
        if (direct->writing && (*direct->writing & 1u) == root)
          ++direct->stats.read_write;
        ++b_root_reads;
      }
      const auto* row =
          (a && packed) ? &p.endpoint->local->select(*panel.binding.a, root, first / 16) : nullptr;
      const bool banked = !a && direct && direct->pooled();
      const bool last   = s.batch.panel_ordinal >= 4;
      unsigned   route{};
      if (banked) {
        auto column = first / 16 - panel.rows;
        route = static_cast<unsigned>((s.panel << 4) | ((panel.generation & 1) << 3) | column);
        if (s.batch.panel_count != 8 || s.batch.panel_ordinal % 4 != column / 2 || offset ||
            count != 16)
          Impl::fail("unexpected pooled B batch");
        row = &direct->banks[root]->read(route, last);
      }
      OperandFlit f;
      if (c.ordered_broadcast) {
        // 只传有效 lane 数。仿真序号仅供断言和波形比对，不能用于选择拼接槽。
        f.batch.lanes    = s.batch.lanes;
        f.batch.sequence = s.batch.sequence;
      } else
        f.batch = s.batch;
      f.offset       = offset;
      f.count        = count;
      f.destinations = (std::uint64_t{1} << (a ? s.batch.columns : s.batch.rows)) - 1;
      for (std::size_t k = 0; k < count; ++k) {
        const auto idx = p.index(first + offset + k);
        if (answer)
          f.values[k] = answer->data[((a ? 0 : 4) + root) * 16 + k];
        else if (row)
          f.values[k] = (*row)[k];
        else if (p.retained())
          f.values[k] = a ? (*panel.binding.a->data)[Impl::half(idx)] : panel.data[Impl::half(idx)];
        else
          f.values[k] = panel.data[idx];
      }
      if (roots[root]->send(f)) {
        if (a && p.retained() && !p.endpoint->taps.send({panel.binding.serial, first / 16}))
          Impl::fail("A tap accounting");
        if (banked) {
          direct->banks[root]->sent(route, last);
          if (last)
            for (unsigned k = 0; k < 16; ++k)
              p.panels[s.panel].valid.at(p.index(first + k)) = false;
        }
        if (!a && p.endpoint && p.endpoint->monitor) {
          auto&      monitor = *p.endpoint->monitor;
          const auto seq     = panel.descriptor.context.sequence;
          const auto column  = first / 16 - panel.rows;
          if (++monitor.uses.at(seq).at(column) > 2)
            Impl::fail("extra B row delivery");
          monitor.inlet.at(root).emplace_back(seq, column);
        }
        sent[root] += count;
      } else
        ++p.stats.operand_root_blocked;
    }
  };
  emit(true);
  emit(false);
  if (direct)
    direct->stats.read_pairs += b_root_reads == 2;
  // 同一批次任一完整行与完整列在交点形成一对，记录根端发送而非叶端接收。
  if (c.front_profile)
    for (const auto& s : p.slots)
      if (s && std::find(s->a_sent.begin(), s->a_sent.end(), s->batch.lanes) != s->a_sent.end() &&
          std::find(s->b_sent.begin(), s->b_sent.end(), s->batch.lanes) != s->b_sent.end()) {
        auto& f = p.stats.front.at(s->batch.context.sequence);
        f.roots = std::min(f.roots, now);
      }
  for (auto& s : p.slots)
    if (s &&
        std::all_of(s->a_sent.begin(), s->a_sent.end(),
                    [&](auto n) { return n == s->batch.lanes; }) &&
        std::all_of(s->b_sent.begin(), s->b_sent.end(),
                    [&](auto n) { return n == s->batch.lanes; })) {
      auto& panel = p.panels[s->panel];
      if (!panel.remaining)
        Impl::fail("操作数缓存子块被重复完成");
      if (p.merged()) {
        detail::LineResponse r;
        if (!p.endpoint->answers.receive(r) || r.tag != s->batch.sequence)
          Impl::fail("bundle order");
      }
      --panel.remaining;
      s.reset();
    }
  for (std::size_t i = 0; i < p.panels.size(); ++i) {
    auto& panel = p.panels[i];
    if (!panel.active || panel.remaining || panel.outstanding)
      continue;
    if (panel.unpublished.any())
      Impl::fail("released pending direct B tag");
    if (panel.ar != panel.aw.size() || panel.br != panel.bw.size())
      Impl::fail("操作数未读取完毕便释放缓存");
    if (!panel.reused || panel_releases->send({{i, panel.generation}})) {
      if (p.endpoint && !p.endpoint->released.send(panel.descriptor.context.sequence))
        Impl::fail("operand release overflow");
      if (p.endpoint && p.endpoint->monitor) {
        auto& uses = p.endpoint->monitor->uses;
        auto  seq  = panel.descriptor.context.sequence;
        for (auto count : uses.at(seq))
          if (count != 2)
            Impl::fail("missing B row delivery");
        uses.erase(seq);
      }
      panel.binding = {};
      panel.active  = false;
    }
  }
  auto complete = [&](bool a) {
    if (p.endpoint && p.endpoint->paused(now))
      return;
    auto&                    port = a ? a_results : b_results;
    auto&                    map  = a ? p.am : p.bm;
    MemoryResponse           r;
    std::array<Fp16Bits, 16> values{};
    std::bitset<16>          filled;
    for (std::size_t n = 0; n < c.shared.read_bandwidth && port->available(); ++n) {
      // An A return is one indivisible 32-byte write. Credit for a blocked
      // row stays in the response FIFO, including the second row after a stall.
      if (a && p.endpoint && p.endpoint->local && n % 8 == 0) {
        const auto& head  = port->peek();
        const auto& entry = map.at(head.tag);
        const auto& panel = p.panels.at(entry.panel);
        if (head.address % 32 || port->available() < 8 || !panel.binding.producer ||
            entry.generation != panel.generation || head.address != panel.aw.at(entry.word).address)
          Impl::fail("invalid local A row");
        if (!p.endpoint->local->write(*panel.binding.a, (head.address / 32) % 8))
          break;
      }
      if (!port->receive(r))
        Impl::fail("lost operand response");
      const auto it = map.find(r.tag);
      if (it == map.end())
        Impl::fail("读响应标记不存在");
      auto& panel = p.panels[it->second.panel];
      if (!panel.active || panel.generation != it->second.generation || !panel.outstanding)
        Impl::fail("读响应的缓存代次失效");
      const auto& word = (a ? panel.aw : panel.bw)[it->second.word];
      if (packed &&
          (r.address != word.address || (r.tag & 63) != it->second.word ||
           (r.tag >> 7) != it->second.panel || ((r.tag >> 6) & 1) != (panel.generation & 1)))
        Impl::fail("invalid packed operand route");
      for (auto field : word.fields) {
        auto value = static_cast<Fp16Bits>((r.value >> field.shift) & 0xffffU);
        if (p.retained() && a) {
          auto&      storage = *panel.binding.a;
          const auto idx     = Impl::half(field.index);
          if (storage.ready[idx] || storage.serial != panel.binding.serial)
            Impl::fail("stale retained A word");
          if (packed) {
            const auto lane = 8 * (idx / 64) + idx % 8;
            if ((idx % 64) / 8 != r.address / 32 % 8 || filled.test(lane))
              Impl::fail("misrouted A lane");
            values[lane] = value;
            filled.set(lane);
          } else
            (*storage.data)[idx] = value;
          storage.ready[idx] = now + 1;
        } else {
          panel.data[p.retained() ? Impl::half(field.index) : field.index] = value;
          panel.valid[field.index]                                         = true;
        }
      }
      if (packed && a && n % 8 == 7) {
        if (!filled.all())
          Impl::fail("partial A register write");
        p.endpoint->local->store(*panel.binding.a, r.address / 32 % 8, values);
        filled.reset();
      }
      (a ? p.stats.a_reads : p.stats.b_reads) += word.fields.size();
      --panel.outstanding;
      map.erase(it);
    }
  };
  complete(true);
  if (!direct)
    complete(false);
  else if (!p.endpoint->paused(now)) {
    // Committed tags only. No data read or write is needed for publication.
    std::uint8_t route{}, first{};
    for (unsigned n = 0; n < c.shared.read_bandwidth / 8 && direct->tags.receive(route); ++n) {
      auto&      panel  = p.panels.at(route >> 4);
      const auto column = route & 7u;
      if (!panel.active || !panel.unpublished.test(column) || panel.outstanding < 8 ||
          (panel.generation & 1) != ((route >> 3) & 1))
        Impl::fail("stale direct B completion");
      for (unsigned k = 0; k < 8; ++k) {
        auto        tag   = 8u * route + k;
        const auto& entry = p.bm.at(tag);
        if (entry.generation != panel.generation ||
            entry.panel != static_cast<unsigned>(route >> 4) || entry.word != column * 8 + k)
          Impl::fail("invalid direct B completion");
        p.bm.erase(tag);
      }
      for (unsigned k = 0; k < 16; ++k)
        panel.valid.at(p.index((panel.rows + column) * 16 + k)) = true;
      panel.unpublished.reset(column);
      panel.outstanding -= 8;
      p.stats.b_reads += 16;
      direct->stats.write_publish += direct->writing == route;
      ++direct->stats.published;
      if (n) {
        ++direct->stats.dual_publish;
        direct->stats.same_bank_publish += (first & 1) == (route & 1);
      }
      first = route;
    }
  }
  if (direct)
    direct->writing.reset();
  auto issue = [&](bool a) {
    auto& port  = a ? a_reads : b_reads;
    auto& map   = a ? p.am : p.bm;
    auto  quota = c.shared.read_bandwidth;
    while (quota) {
      std::optional<std::size_t> chosen;
      for (std::size_t i = 0; i < p.panels.size(); ++i) {
        const auto& panel = p.panels[i];
        if (!panel.active || (a ? panel.ar : panel.br) == (a ? panel.aw.size() : panel.bw.size()))
          continue;
        if (!chosen || panel.descriptor.sequence < p.panels[*chosen].descriptor.sequence)
          chosen = i;
      }
      if (!chosen)
        break;
      auto&         panel  = p.panels[*chosen];
      auto&         offset = a ? panel.ar : panel.br;
      MemoryRequest request{p.tag, (a ? panel.aw : panel.bw)[offset].address, 0};
      if (p.endpoint)
        request.instruction = panel.binding.serial;
      // A and B have separate routes. Word-within-line is implicit on a 256-bit link.
      if (packed) {
        if (*chosen >= 3 || offset >= 64)
          Impl::fail("operand tag overflow");
        request.tag = (*chosen << 7) | ((panel.generation & 1) << 6) | offset;
      }
      if (!port->send(request)) {
        ++p.stats.operand_wait_stalls;
        break;
      }
      if (!map.emplace(request.tag, Impl::Read{*chosen, offset++, panel.generation}).second)
        Impl::fail("duplicate live operand tag");
      if (!packed)
        ++p.tag;
      if (*chosen >= p.panels.size() - c.prefetch_ab)
        ++p.stats.prefetch_words;
      ++panel.outstanding;
      --quota;
    }
  };
  issue(true);
  issue(false);
  // Each extra panel occupies a separate physical slot and uses the normal
  // A/B ports with priority below all current demand reads.
  const auto extra = p.panels.end() - c.prefetch_ab;
  if (c.prefetch_ab && prefetch->available() &&
      std::none_of(extra, p.panels.end(), [](const auto& panel) { return panel.active; })) {
    OperandPrefetch desc;
    prefetch->receive(desc);
    for (auto it = extra; it != p.panels.end(); ++it) {
      auto& early  = *it;
      early.active = true;
      early.reused = false;
      ++early.generation;
      early.descriptor = {};
      auto& b          = early.descriptor;
      b.context.shape  = {16, 8, 16};
      if (c.smem_operands) {
        b.context.a        = desc.a;
        b.context.smem_row = static_cast<std::uint16_t>((it - extra) * 16);
      } else
        b.context.a = desc.a + (it - extra) * 512;
      b.context.b = desc.b;
      b.lanes     = 16;
      b.sequence  = no_cycle;
      early.rows = early.columns = 8;
      early.remaining            = 1;
      early.ar = early.br = early.outstanding = 0;
      std::fill(early.valid.begin(), early.valid.end(), false);
      early.aw = p.words(b, true, 0, 0, 8, 8, true);
      early.bw = p.words(b, false, 0, 0, 8, 8, true);
    }
  }
  const auto free = std::find_if(p.slots.begin(), p.slots.end(), [](const auto& s) { return !s; });
  if (batches->available() && free != p.slots.end() &&
      (!p.merged() || p.endpoint->requests.free())) {
    const auto b = batches->peek();
    if (!mma_batch_valid(b, c.rows, c.columns, c.dp.dp_width, c.contexts))
      Impl::fail("批次描述符无效");
    const bool reused = b.panel.generation != 0;
    if (reused != c.operand_reuse)
      Impl::fail("批次复用模式与收集器配置不符");
    const auto id = reused ? b.panel.index : static_cast<std::size_t>(free - p.slots.begin());
    if (id >= c.operand_panel_count())
      Impl::fail("操作数缓存索引越界");
    auto& panel = p.panels[id];
    if (reused) {
      if (!b.panel_rows || !b.panel_columns || b.panel_row >= b.context.shape.m ||
          b.panel_column >= b.context.shape.n || b.panel_rows > b.context.shape.m - b.panel_row ||
          b.panel_columns > b.context.shape.n - b.panel_column || b.panel_row % c.rows ||
          b.panel_column % c.columns)
        Impl::fail("操作数缓存覆盖范围无效");
      const auto nc       = (b.panel_columns + c.columns - 1) / c.columns;
      const auto expected = ((b.panel_rows + c.rows - 1) / c.rows) * nc;
      if (b.panel_count != expected || b.panel_ordinal >= expected ||
          b.row != b.panel_row + (b.panel_ordinal / nc) * c.rows ||
          b.column != b.panel_column + (b.panel_ordinal % nc) * c.columns)
        Impl::fail("操作数缓存子块序号无效");
      if (b.rows > b.panel_rows - (b.row - b.panel_row) ||
          b.columns > b.panel_columns - (b.column - b.panel_column))
        Impl::fail("操作数缓存子块越过覆盖范围");
    }
    if (!panel.active) {
      if (reused && (b.panel_ordinal || b.panel.generation != panel.generation + 1))
        Impl::fail("操作数缓存首批次或代次失效");
      auto       early = std::find_if(extra, p.panels.end(), [&](const auto& candidate) {
        return candidate.active && !b.panel_row && !b.panel_column &&
               candidate.descriptor.context.a == b.context.a &&
               candidate.descriptor.context.b == b.context.b &&
               candidate.descriptor.context.smem_row == b.context.smem_row &&
               candidate.descriptor.context.smem_column == b.context.smem_column;
      });
      const bool hit   = early != p.panels.end();
      if (hit &&
          (early->outstanding || early->ar != early->aw.size() || early->br != early->bw.size())) {
        ++p.stats.prefetch_wait;
        p.observe();
        return;
      }
      panel.active     = true;
      panel.reused     = reused;
      panel.generation = reused ? b.panel.generation : panel.generation + 1;
      panel.descriptor = b;
      panel.row        = reused ? b.panel_row : b.row;
      panel.column     = reused ? b.panel_column : b.column;
      panel.rows       = reused ? b.panel_rows : b.rows;
      panel.columns    = reused ? b.panel_columns : b.columns;
      if (p.endpoint) {
        panel.binding = p.endpoint->binding.at(b.context.sequence);
        if (p.endpoint->monitor &&
            !p.endpoint->monitor->uses.try_emplace(b.context.sequence).second)
          Impl::fail("duplicate B panel");
        if (panel.rows != 8 || panel.columns != 8 || b.lanes != 16)
          Impl::fail("bad cooperative panel");
      }
      if (!p.retained() && !p.merged() &&
          b.lanes * (panel.rows + panel.columns) > panel.data.size())
        Impl::fail("操作数缓存数据预算超限");
      panel.received  = 0;
      panel.remaining = reused ? b.panel_count : 1;
      panel.ar = panel.br = panel.outstanding = 0;
      if (hit) {
        // Renaming a complete panel leaves no in-flight tag to retarget.
        panel.valid.swap(early->valid);
        panel.data.swap(early->data);
        panel.aw.clear();
        panel.bw.clear();
        early->active = false;
        ++p.stats.prefetch_hits;
      } else {
        std::fill(panel.valid.begin(), panel.valid.end(), false);
        panel.aw.clear();
        panel.bw.clear();
        if (!p.merged()) {
          if (!p.retained() || panel.binding.producer)
            panel.aw = p.words(b, true, panel.row, panel.column, panel.rows, panel.columns, true);
          panel.bw = p.words(b, false, panel.row, panel.column, panel.rows, panel.columns, true);
        }
      }
      ++p.stats.operand_panels;
    } else if (!reused || panel.generation != b.panel.generation ||
               panel.descriptor.context.sequence != b.context.sequence ||
               panel.descriptor.group != b.group || panel.row != b.panel_row ||
               panel.column != b.panel_column || panel.rows != b.panel_rows ||
               panel.columns != b.panel_columns || panel.descriptor.panel_count != b.panel_count)
      Impl::fail("操作数缓存正在使用或批次关联失效");
    if (reused && b.panel_ordinal != panel.received)
      Impl::fail("操作数缓存子块重复或乱序");
    if (p.merged() &&
        !p.endpoint->requests.send({b.sequence, panel.binding.serial, panel.generation,
                                    b.context.a + b.row * 32, b.context.b + b.column * 32}))
      Impl::fail("bundle credit mismatch");
    ++panel.received;
    p.stats.a_requested_words += p.words(b, true, b.row, b.column, b.rows, b.columns, false).size();
    p.stats.b_requested_words +=
        p.words(b, false, b.row, b.column, b.rows, b.columns, false).size();
    p.stats.a_requested_elements += b.rows * b.lanes;
    p.stats.b_requested_elements += b.columns * b.lanes;
    Impl::Slot slot;
    slot.batch = b;
    slot.panel = id;
    slot.a_sent.resize(b.rows);
    slot.b_sent.resize(b.columns);
    *free = std::move(slot);
    MmaBatch consumed;
    batches->receive(consumed);
    if (c.front_profile) {
      auto& f     = p.stats.front[consumed.context.sequence];
      f.collected = std::min(f.collected, now);
    }
  } else if (batches->available())
    ++p.stats.operand_buffer_stalls;
  p.observe();
}
void OperandCollector::trace(sc_core::sc_trace_file* f) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto  root = std::string(name());
  const auto& p    = *impl_;
  sc_core::sc_trace(f, p.occupancy, root + ".occupancy");
  sc_core::sc_trace(f, p.a_pending, root + ".a_pending");
  sc_core::sc_trace(f, p.b_pending, root + ".b_pending");
  sc_core::sc_trace(f, p.data_bytes, root + ".data_bytes");
  sc_core::sc_trace(f, p.panel_count, root + ".panels");
  for (std::size_t i = 0; i < p.panels.size(); ++i) {
    const auto prefix = root + ".panel" + std::to_string(i);
    sc_core::sc_trace(f, p.active[i], prefix + ".valid");
    sc_core::sc_trace(f, p.epochs[i], prefix + ".generation");
    sc_core::sc_trace(f, p.remaining[i], prefix + ".remaining");
    sc_core::sc_trace(f, p.loaded[i], prefix + ".loaded_elements");
  }
}
}
