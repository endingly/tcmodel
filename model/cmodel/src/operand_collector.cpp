#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tcmodel/cmodel/operand_collector.hpp>
#include <unordered_map>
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
        panels(c.operand_panel_count()),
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
  std::vector<Word> words(const MmaBatch& b, bool a, std::size_t row, std::size_t col,
                          std::size_t rows, std::size_t cols, bool cache) const {
    std::map<std::size_t, std::vector<Field>> fields;
    const auto&                               ctx = b.context;
    for (std::size_t outer = 0; outer < (a ? rows : cols); ++outer)
      for (std::size_t lane = 0; lane < b.lanes; ++lane) {
        const auto k       = b.group * config.dp.dp_width + lane;
        const auto address = a ? operand_element_address(ctx.a, (row + outer) * ctx.shape.k + k,
                                                         ctx.shape.m * ctx.shape.k,
                                                         config.dp.dp_width, config.operand_layout)
                               : operand_element_address(ctx.b, k * ctx.shape.n + col + outer,
                                                         ctx.shape.k * ctx.shape.n,
                                                         config.dp.dp_width, config.operand_layout);
        fields[address & ~std::size_t{3}].push_back(
            {(cache && !a ? rows * b.lanes : 0) + outer * b.lanes + lane, (address % 4) * 8});
      }
    std::vector<Word> result;
    for (auto& [address, uses] : fields)
      result.push_back({address, std::move(uses)});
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
void OperandCollector::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    for (auto& s : p.slots)
      s.reset();
    for (auto& panel : p.panels) {
      panel.active     = false;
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
      const auto  first = a ? (s.batch.row - panel.row + root) * s.batch.lanes
                            : (panel.rows + s.batch.column - panel.column + root) * s.batch.lanes;
      bool        ready = true;
      for (std::size_t k = 0; k < count; ++k)
        ready = ready && panel.valid[first + offset + k];
      if (!ready)
        continue;
      OperandFlit f;
      f.batch        = s.batch;
      f.offset       = offset;
      f.count        = count;
      f.destinations = (std::uint64_t{1} << (a ? s.batch.columns : s.batch.rows)) - 1;
      for (std::size_t k = 0; k < count; ++k)
        f.values[k] = panel.data[first + offset + k];
      if (roots[root]->send(f))
        sent[root] += count;
    }
  };
  emit(true);
  emit(false);
  for (auto& s : p.slots)
    if (s &&
        std::all_of(s->a_sent.begin(), s->a_sent.end(),
                    [&](auto n) { return n == s->batch.lanes; }) &&
        std::all_of(s->b_sent.begin(), s->b_sent.end(),
                    [&](auto n) { return n == s->batch.lanes; })) {
      auto& panel = p.panels[s->panel];
      if (!panel.remaining)
        Impl::fail("操作数缓存子块被重复完成");
      --panel.remaining;
      s.reset();
    }
  for (std::size_t i = 0; i < p.panels.size(); ++i) {
    auto& panel = p.panels[i];
    if (!panel.active || panel.remaining || panel.outstanding)
      continue;
    if (panel.ar != panel.aw.size() || panel.br != panel.bw.size())
      Impl::fail("操作数未读取完毕便释放缓存");
    if (!panel.reused || panel_releases->send({{i, panel.generation}}))
      panel.active = false;
  }
  auto complete = [&](bool a) {
    auto&          port = a ? a_results : b_results;
    auto&          map  = a ? p.am : p.bm;
    MemoryResponse r;
    for (std::size_t n = 0; n < c.shared.read_bandwidth && port->receive(r); ++n) {
      const auto it = map.find(r.tag);
      if (it == map.end())
        Impl::fail("读响应标记不存在");
      auto& panel = p.panels[it->second.panel];
      if (!panel.active || panel.generation != it->second.generation || !panel.outstanding)
        Impl::fail("读响应的缓存代次失效");
      const auto& word = (a ? panel.aw : panel.bw)[it->second.word];
      for (auto field : word.fields) {
        panel.data[field.index]  = static_cast<Fp16Bits>((r.value >> field.shift) & 0xffffU);
        panel.valid[field.index] = true;
      }
      (a ? p.stats.a_reads : p.stats.b_reads) += word.fields.size();
      --panel.outstanding;
      map.erase(it);
    }
  };
  complete(true);
  complete(false);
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
      auto& panel  = p.panels[*chosen];
      auto& offset = a ? panel.ar : panel.br;
      if (!port->send({p.tag, (a ? panel.aw : panel.bw)[offset].address, 0})) {
        ++p.stats.operand_wait_stalls;
        break;
      }
      map.emplace(p.tag++, Impl::Read{*chosen, offset++, panel.generation});
      ++panel.outstanding;
      --quota;
    }
  };
  issue(true);
  issue(false);
  const auto free = std::find_if(p.slots.begin(), p.slots.end(), [](const auto& s) { return !s; });
  if (batches->available() && free != p.slots.end()) {
    const auto b = batches->peek();
    if (!mma_batch_valid(b, c.rows, c.columns, c.dp.dp_width, c.contexts))
      Impl::fail("批次描述符无效");
    const bool reused = b.panel.generation != 0;
    if (reused != c.operand_reuse)
      Impl::fail("批次复用模式与收集器配置不符");
    const auto id = reused ? b.panel.index : static_cast<std::size_t>(free - p.slots.begin());
    if (id >= p.panels.size())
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
      panel.active     = true;
      panel.reused     = reused;
      panel.generation = reused ? b.panel.generation : panel.generation + 1;
      panel.descriptor = b;
      panel.row        = reused ? b.panel_row : b.row;
      panel.column     = reused ? b.panel_column : b.column;
      panel.rows       = reused ? b.panel_rows : b.rows;
      panel.columns    = reused ? b.panel_columns : b.columns;
      if (b.lanes * (panel.rows + panel.columns) > panel.data.size())
        Impl::fail("操作数缓存数据预算超限");
      panel.received  = 0;
      panel.remaining = reused ? b.panel_count : 1;
      panel.ar = panel.br = panel.outstanding = 0;
      std::fill(panel.valid.begin(), panel.valid.end(), false);
      panel.aw = p.words(b, true, panel.row, panel.column, panel.rows, panel.columns, true);
      panel.bw = p.words(b, false, panel.row, panel.column, panel.rows, panel.columns, true);
      ++p.stats.operand_panels;
    } else if (!reused || panel.generation != b.panel.generation ||
               panel.descriptor.context.sequence != b.context.sequence ||
               panel.descriptor.group != b.group || panel.row != b.panel_row ||
               panel.column != b.panel_column || panel.rows != b.panel_rows ||
               panel.columns != b.panel_columns || panel.descriptor.panel_count != b.panel_count)
      Impl::fail("操作数缓存正在使用或批次关联失效");
    if (reused && b.panel_ordinal != panel.received)
      Impl::fail("操作数缓存子块重复或乱序");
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
