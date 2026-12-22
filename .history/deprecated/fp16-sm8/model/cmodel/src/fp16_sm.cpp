#include <tcmodel/cmodel/fp16_sm.hpp>
#include "resident_pack.hpp"
#include "stream_job.hpp"

namespace tcmodel {
namespace {
using namespace resident;

unsigned columns(const MmaRequest& r) {
  return std::max(32u, std::bit_ceil(static_cast<unsigned>(r.shape.n)));
}

unsigned a_columns(const MmaRequest& r) {
  return std::max(32u, std::bit_ceil(static_cast<unsigned>(r.shape.k / 2)));
}
bool valid_config(Fp16SmConfig cfg) {
  if (cfg.start_b && (cfg.feed < SmFeed::paired_rows || cfg.start_b > 16))
    return false;
  if (cfg.write < SmWrite::coarse || cfg.write > SmWrite::queued ||
      (cfg.feed >= SmFeed::paired_rows && (cfg.reuse != SmReuse::ab || cfg.command_n)))
    return false;
  if (cfg.feed < SmFeed::serial || cfg.feed > SmFeed::buffered || cfg.tail < SmTail::fixed ||
      cfg.tail > SmTail::rows)
    return false;
  if (cfg.feed != SmFeed::serial && (cfg.tail != SmTail::columns || cfg.unicast_b))
    return false;
  if (cfg.reuse < SmReuse::none || cfg.reuse > SmReuse::ts ||
      (cfg.reuse != SmReuse::none &&
       (cfg.drain_panels || cfg.tail != SmTail::columns || cfg.unicast_b)) ||
      (cfg.command_n && (cfg.command_n % 8 || cfg.command_n > 128 ||
                         (cfg.reuse != SmReuse::ab && cfg.reuse != SmReuse::collector))) ||
      (!cfg.command_n && cfg.reuse == SmReuse::collector))
    return false;
  return true;
}

// buffered 只暂存第 2、3 号 B 面板。每半面板一拍最多写一个向量。
// 收齐后经原 64 B 广播级依次送入已释放的本地槽，无整块旁路。
struct FutureB {
  std::array<std::array<std::uint32_t, 8>, 64> data{};
  std::array<std::uint8_t, 64>                 valid{};
  unsigned                                     base{}, count{}, pair{}, direct_left{};
  bool                                         pending{};
  void put(unsigned panel, unsigned line, unsigned j, std::uint32_t value) {
    check(panel >= base && panel < base + 2, "B 暂存代次错误");
    const auto row = 32 * (panel - base) + line - 16;
    const auto bit = static_cast<std::uint8_t>(1u << j);
    check(!(valid[row] & bit), "B 暂存重复字");
    valid[row] |= bit;
    data[row][j] = value;
    ++count;
  }
};

// 每个面板覆盖四个分区各 16 行和共用的至多 32 列。SMEM 为单个 32 字/拍端口。
struct SharedFeed {
  using Slot = PartitionFeed::Slot;
  std::array<std::array<Slot, 2>, 4> slots;
  struct Owner {
    unsigned key{}, readers{};
  };
  std::array<std::array<Owner, 2>, 4> a_owners{};
  const unsigned                      m, n, steps, strips, panels;
  const SmReuse                       reuse;
  const bool                          bundle, column_first;
  const std::size_t                   base;
  const bool                          unicast;
  const SmTail                        tail;
  const SmFeed                        schedule;
  unsigned                            filling{}, beat{};
  std::unique_ptr<FutureB>            future;
  // 在 B 返回和目标写入之间插入一级寄存，A 在分区就地接收。
  std::array<MemoryResponse, 32> stage{};
  unsigned                       held{};
  SharedFeed(Shape shape, std::size_t addr, Fp16SmConfig cfg)
      : m(static_cast<unsigned>(shape.m)),
        n(cfg.command_n ? cfg.command_n : static_cast<unsigned>(shape.n)),
        steps(static_cast<unsigned>(cfg.command_n ? shape.n / n : shape.k / 16)),
        strips((n + 31) / 32),
        panels(m / 64 * strips),
        reuse(cfg.reuse),
        bundle(cfg.command_n != 0),
        column_first(reuse == SmReuse::ab || reuse == SmReuse::collector || reuse == SmReuse::ts),
        base(addr),
        unicast(cfg.unicast_b),
        tail(cfg.tail),
        schedule(cfg.feed) {
    if (schedule == SmFeed::buffered)
      future = std::make_unique<FutureB>();
  }
  unsigned width(unsigned panel) const { return std::min(32u, n - 32 * (panel % strips)); }
  // 逻辑编号为 (命令, 行组, 列面板)。双驻留时物理装填顺序为 (命令, 列面板, 行组)。
  unsigned logical(unsigned f) const {
    if (!column_first)
      return f;
    const auto rows = m / 64;
    return f / panels * panels + f % rows * strips + f % panels / rows;
  }
  unsigned a_key(unsigned panel) const {
    if (reuse == SmReuse::none)
      return panel;
    return (reuse == SmReuse::collector ? panel % panels : panel) / strips;
  }
  unsigned b_key(unsigned panel) const {
    return column_first ? panel / panels * strips + panel % strips : panel;
  }
  bool fetch_a(unsigned panel) const {
    if (future)
      return panel % panels == 0 || panel % panels == 2;
    if (schedule == SmFeed::paired_rows && strips >= 2)
      return panel % panels / strips == panel % strips;
    return reuse == SmReuse::none || (panel % strips == 0 && reuse != SmReuse::ts &&
                                      (reuse != SmReuse::collector || panel < panels));
  }
  bool fetch_b(unsigned panel) const {
    if (schedule == SmFeed::paired_rows && strips >= 2 && m == 128 && panel % strips == 1)
      return panel % panels / strips == 1;
    return !column_first || panel % panels < strips;
  }
  std::size_t address(unsigned panel, unsigned part, unsigned line, unsigned word) const {
    const auto     step   = panel / panels;
    const auto     col    = 32 * (panel % strips);
    const auto     row    = part * (m / 4) + (panel % panels / strips) * 16;
    const unsigned offset = bundle ? 0 : step * (reuse == SmReuse::ts ? n : m + n);
    const unsigned v =
        line < 16 ? row + line
                  : (reuse == SmReuse::ts ? 0 : m) + (bundle ? step * n : 0) + col + line - 16;
    return base + 32 * (offset + v) + 4 * word;
  }
  StreamCore::Operands lookup(unsigned part, unsigned panel, unsigned start_b) {
    const auto ai = a_key(panel), bi = b_key(panel);
    auto&      ao = a_owners[part][ai % 2];
    auto&      b  = slots[part][bi % 2];
    if (ao.key != ai || b.panel != bi)
      return {};
    if (start_b && panel % panels == 0 && width(panel) == 32 &&
        (!b.b[0].ready(0, start_b) || !b.b[1].ready(0, start_b)))
      return {};
    const bool last_a =
        reuse == SmReuse::none || (panel % strips + 1 == strips &&
                                   (reuse != SmReuse::collector || panel / panels + 1 == steps));
    const bool last_b = !column_first || panel % panels / strips + 1 == m / 64;
    return {&slots[part][ai % 2].a, &b.b, last_a ? &ao.readers : nullptr,
            last_b ? &b.consumers : nullptr, ao.readers & b.consumers};
  }
  void reserve_a(unsigned key, unsigned readers) {
    for (unsigned p = 0; p < 4; ++p) {
      auto& owner = a_owners[p][key % 2];
      check(!owner.readers, "覆盖在用 A 槽");
      owner = {key, readers};
      slots[p][key % 2].a.mask.fill(0);
    }
  }
  void reserve_b(unsigned key, unsigned readers) {
    for (auto& part : slots) {
      auto& s = part[key % 2];
      check(!s.consumers, "覆盖在用 B 槽");
      s.panel     = key;
      s.consumers = readers;
      for (auto& b : s.b)
        b.mask.fill(0);
    }
  }
  void check_empty() const {
    check(!future || (!future->pending && !future->count && !future->direct_left), "B 暂存未排空");
    for (unsigned p = 0; p < 4; ++p)
      for (unsigned i = 0; i < 2; ++i)
        check(!a_owners[p][i].readers && !slots[p][i].consumers, "作业结束时操作数尚未释放");
  }
  // 32B 向量分为 4 个 bank 组。配对时同一拍的两个 B 分别送左、右路。
  // 指针按请求拍推进，接收端仍按原地址和实际写口组装。
  template <class Fetch>
  void paired_beat(unsigned w, SmFeed order, Fetch fetch) const {
    const auto groups = w / 8;
    auto       b_pair = [&](unsigned index) {
      const auto i = index % 4;
      // N24 外侧两组先到，两路最后一组分别取第 8～11、12～15 列。
      const auto delta = w == 24 ? (index >= 8 ? 4u : 16u) : w / 2;
      fetch(0, 16 + index);
      fetch(0, 16 + delta + (index & ~3u) + (i + 1) % 4);
    };
    auto a_four = [&](unsigned index) {
      for (unsigned p = 0; p < 4; ++p)
        fetch(p, (index & ~3u) + (index + p) % 4);
    };
    const auto stride = order == SmFeed::striped ? 8u : 6u;
    if (order == SmFeed::paired) {
      if (beat < w / 2)
        b_pair(beat);
      else
        a_four(beat - w / 2);
      return;
    }
    const auto group = beat / stride, phase = beat % stride;
    if (group >= groups) {
      a_four(beat - groups * stride + groups * 4);
      return;
    }
    if (phase < 4)
      b_pair(4 * group + phase);
    if (order == SmFeed::striped) {
      if (phase >= 4)
        a_four(4 * group + phase - 4);
      return;
    }
    // 6 拍内 8 条 B、16 条 A。前四拍 A 占用 B 未用的两组，后两拍取余下行。
    if (phase < 4) {
      for (unsigned i = 0; i < 2; ++i)
        fetch(2 * (phase % 2) + i, 4 * group + (phase + 2 + i) % 4);
    } else {
      constexpr unsigned first[4]{1, 0, 2, 3};
      for (unsigned p = 0; p < 4; ++p)
        fetch(p, 4 * group + (first[p] ^ (2 * (phase - 4))));
    }
  }
  void send(detail::MemoryLinks& bus, Fp16SmStats& stats) {
    if (filling == steps * panels)
      return;
    if (future && future->pending) {
      ++stats.buffer_wait;
      return;
    }
    if (bus.reads.free() < 32) {
      ++stats.fetch_credit_wait;
      return;
    }
    const auto panel = logical(filling), col = panel % strips;
    const bool mix     = future && col < 4;
    const bool stash   = mix && col >= 2;
    const auto a_panel = stash ? panel + strips : panel;
    const auto ai = a_key(a_panel), bi = b_key(panel);
    const bool want_a = fetch_a(panel), want_b = fetch_b(panel);
    const auto w = width(panel), b_cycles = unicast ? w : std::min(16u, w);
    if (!beat) {
      unsigned busy_a = 0, busy_b = 0;
      for (unsigned p = 0; p < 4; ++p) {
        if (want_a && a_owners[p][ai % 2].readers)
          busy_a |= 1u << p;
        if (want_b && !stash && slots[p][bi % 2].consumers)
          busy_b |= 1u << p;
      }
      if (unsigned busy = busy_a | busy_b) {
        ++stats.slot_wait;
        stats.slot_a += bool(busy_a);
        stats.slot_b += bool(busy_b);
        if (std::has_single_bit(busy)) {
          ++stats.slot_single;
          ++stats.last_blocker[std::countr_zero(busy)];
        }
        return;
      }
      const unsigned readers = w > 16 || tail != SmTail::fixed ? 3u : 1u;
      if (want_a)
        reserve_a(ai, readers);
      if (want_b && !stash)
        reserve_b(bi, readers);
      if (future && col == 0) {
        check(!future->direct_left, "前序 B 直达尚未完成");
        future->direct_left = 2 * 32 * 8;
      }
      if (stash && col == 2)
        future->base = panel;
    }
    const auto now = static_cast<unsigned>(stats.cycles - stats.accept);
    if (!stats.fetch_beats)
      stats.first_fetch = now;
    ++stats.fetch_beats;
    stats.fetch_span = now - stats.first_fetch + 1;
    unsigned banks   = 0;
    auto     fetch   = [&](unsigned part, unsigned line) {
      const auto bit = 1u << (line % 4);
      if (schedule != SmFeed::serial)
        check(!(banks & bit), "装填向量静态 bank 冲突");
      banks |= bit;
      for (unsigned j = 0; j < 8; ++j) {
        const auto src = line < 16 ? a_panel : panel;
        auto       tag = ((src * 4 + part) * 48 + line) * 8 + j;
        check(bus.reads.send({tag, address(src, part, line, j)}), "SMEM 入口信用失效");
      }
      (line < 16 ? stats.a_words : stats.b_words) += 8;
    };
    auto rotate = [](unsigned v, unsigned offset) {
      return (v & ~3u) + ((v + offset) % 4);
    };
    auto length = b_cycles + (want_a ? 16 : 0);
    if (mix) {
      // 前四个 32 列面板每拍 2B+2A。相邻两面板共取一个 64 行 A 组。
      length = 16;
      paired_beat(w, SmFeed::paired, fetch);
      for (unsigned i = 0; i < 2; ++i) {
        const auto p    = 2 * (beat % 2) + (i ^ ((beat / 4) % 2));
        const auto line = (col % 2) * 8 + 4 * (beat / 8) + (beat + 2 + i) % 4;
        fetch(p, line);
      }
    } else if (!want_b) {
      length = 16;
      for (unsigned p = 0; p < 4; ++p)
        fetch(p, rotate(beat, p));
    } else if (!want_a && schedule != SmFeed::serial) {
      length = w / 2;
      paired_beat(w, SmFeed::paired, fetch);
    } else if (schedule != SmFeed::serial) {
      const auto order = schedule == SmFeed::paired_rows ? SmFeed::packed
                         : schedule == SmFeed::packed_tail
                             ? (w == 32 ? SmFeed::paired : SmFeed::packed)
                             : schedule;
      length           = 16 + w / (order == SmFeed::packed ? 4 : 2);
      paired_beat(w, order, fetch);
    } else if (beat >= b_cycles) {
      for (unsigned p = 0; p < 4; ++p)
        fetch(p, rotate(beat - b_cycles, p));
    } else if (unicast) {
      // 每拍四个独立目的地，合计 128 B。按四向量组旋转，避免重复 bank。
      for (unsigned p = 0; p < 4; ++p)
        fetch(p, 16 + rotate(beat, p));
    } else {
      fetch(0, 16 + beat);
      if (w > 16 && beat < w - 16)
        fetch(0, 32 + rotate(beat, 1));
    }
    if (++beat == length) {
      if (stash && col == 3)
        future->pending = true;
      ++filling;
      // 两者均已驻留的面板不需要发送请求。
      while (filling < steps * panels && !fetch_a(logical(filling)) && !fetch_b(logical(filling)))
        ++filling;
      if (filling == panels)
        stats.first_step_span = stats.fetch_span;
      beat = 0;
    }
  }
  void broadcast_future() {
    if (!future || !future->pending || future->count != 512)
      return;
    auto& f = *future;
    // 先前的直接广播均已落地。两个暂存面板逐个等待四分区的目标槽。
    if (f.direct_left || held)
      return;
    const auto panel = f.base + f.pair / 16, key = b_key(panel);
    if (f.pair % 16 == 0) {
      for (auto& part : slots)
        if (part[key % 2].consumers)
          return;
      reserve_b(key, 3);
    }
    for (unsigned lane = 0; lane < 2; ++lane) {
      const auto row = (f.pair / 16) * 32 + lane * 16 + f.pair % 16;
      check(f.valid[row] == 0xff, "B 暂存缺字");
      for (unsigned j = 0; j < 8; ++j) {
        auto line     = 16 + row % 32;
        auto tag      = (panel * 4 * 48 + line) * 8 + j;
        stage[held++] = {tag, address(panel, 0, line, j), f.data[row][j]};
      }
    }
    if (++f.pair == 32) {
      f.valid.fill(0);
      f.count = f.pair = 0;
      f.pending        = false;
    }
  }
  void receive(detail::MemoryLinks& bus, Fp16SmStats& stats) {
    // 同一槽的每个 A/B 目标矩阵每拍至多写一条向量，可分字到达。
    std::array<std::array<std::array<unsigned, 3>, 2>, 4> writes{};
    auto                                                  deliver = [&](const MemoryResponse& r) {
      const auto tag = static_cast<unsigned>(r.tag);
      const auto panel = tag / (4 * 48 * 8), part = tag / (48 * 8) % 4, line = tag / 8 % 48,
                 j = tag % 8;
      check(r.address == address(panel, part, line, j), "SMEM 面板地址错误");
      if (future && line >= 16 && panel % strips < 2) {
        check(future->direct_left, "多余 B 直达返回");
        --future->direct_left;
      }
      for (unsigned p = 0; p < 4; ++p) {
        if ((line < 16 || unicast) && p != part)
          continue;
        const auto  key = line < 16 ? a_key(panel) : b_key(panel);
        auto*       s     = &slots[p][key % 2];
        const auto& owner = a_owners[p][key % 2];
        check(line < 16 ? owner.key == key && owner.readers : s->panel == key && s->consumers,
              "失效的面板响应");
        const auto route = slot_route(tail, width(panel), line);
        check(route.mask, "面板无写入目标");
        for (unsigned port = 0; port < 3; ++port) {
          if (!(route.mask & (1u << port)))
            continue;
          auto& mark = writes[p][key % 2][port];
          check(!mark || mark == line + 1, "面板写口冲突");
          mark = line + 1;
          auto& target = port == 0 ? s->a : s->b[port - 1];
          target.write(route.index, j, r.value);
          stats.local_b_words += port != 0;
          if (port) {
            stats.last_b = static_cast<unsigned>(stats.cycles - stats.accept);
            if (panel < panels)
              stats.first_step_last_b = stats.last_b;
          }
        }
      }
    };
    for (unsigned i = 0; i < held; ++i)
      deliver(stage[i]);
    held = 0;
    broadcast_future();
    MemoryResponse r;
    // 外部 SMEM 争用可能打散返回。只收取本拍 A 口和下拍 B 口能接纳的前缀。
    decltype(writes) selected{};
    // 直接通路与暂存合计每拍接收至多 16 个 B 字。暂存左右半区各一个向量写口。
    unsigned                incoming_b = 0;
    std::array<unsigned, 2> future_line{};
    for (unsigned i = 0; i < 32 && bus.read_results.available(); ++i) {
      const auto tag   = bus.read_results.peek().tag;
      auto       line  = static_cast<unsigned>(tag / 8 % 48);
      const auto panel = static_cast<unsigned>(tag / (4 * 48 * 8));
      auto& ports = selected[tag / (48 * 8) % 4][(line < 16 ? a_key(panel) : b_key(panel)) % 2];
      const auto route    = slot_route(tail, width(panel), line);
      bool       conflict = false;
      for (unsigned port = 0; port < 3; ++port)
        if (route.mask & (1u << port)) {
          conflict |= ports[port] && ports[port] != line + 1;
          ports[port] = line + 1;
        }
      const bool stash = line >= 16 && future && (panel % strips == 2 || panel % strips == 3);
      if (stash) {
        auto&      target = future_line[(line - 16) / 16];
        const auto key    = panel * 48 + line;
        conflict |= target && target != key;
        target = key;
      }
      // 乱序返回可把相邻面板的 B 同拍送回。广播级至多容纳 16 个带标签的字。
      if (conflict || (!unicast && line >= 16 && (incoming_b == 16 || held == 16))) {
        ++stats.return_port_wait;
        break;
      }
      bus.read_results.receive(r);
      incoming_b += line >= 16;
      if (line < 16)
        deliver(r);
      else if (stash) {
        check(r.address == address(panel, 0, line, tag % 8), "B 暂存地址错误");
        future->put(panel, line, tag % 8, r.value);
        ++stats.buffer_words;
      } else
        stage[held++] = r;
    }
    stats.peak_b_stage_words = std::max(stats.peak_b_stage_words, held);
  }
};

struct SmJob {
  Fp16SmConfig                             cfg;
  SharedFeed                               feed;
  TmemAllocation                           h;
  TmemLayout                               layout;
  TmemAllocation                           a_handle{};
  unsigned                                 a_sent{};
  std::array<unsigned, 4>                  a_done{};
  std::array<std::optional<StreamCore>, 4> parts;
  unsigned                                 step{}, panel{}, full_run{};
  std::bitset<4>                           done;
  SmJob(Fp16SmConfig config, const MmaRequest& r, std::size_t addr, TmemAllocation handle,
        TensorMemory& tm, Fp16SmStats& stats)
      : cfg(config),
        feed(r.shape, addr, cfg),
        h(handle),
        layout{0, 0, feed.m, r.shape.n, feed.m == 64} {
    stats.instructions.resize(feed.steps);
    for (unsigned p = 0; p < 4; ++p) {
      stats.parts[p].fixed_reads = tm.partitions[p].fixed_mma_reads();
      TmemLayout part{32 * p, 0, feed.m / 4, r.shape.n};
      parts[p].emplace(PartitionConfig{}, Fp16Finalization::cpa_lza, h, part,
                       r.mode == AccumulatorMode::overwrite);
      parts[p]->write_policy = cfg.write == SmWrite::exact && !tm.partitions[p].column_pairs()
                                   ? SmWrite::coarse
                                   : cfg.write;
    }
    begin(stats);
  }
  void begin(Fp16SmStats& stats) {
    done.reset();
    if (cfg.reuse == SmReuse::ts) {
      a_sent = 0;
      a_done.fill(0);
      for (unsigned strip = 0; strip < feed.m / 64; ++strip)
        feed.reserve_a(step * (feed.m / 64) + strip, 3);
    }
    for (unsigned p = 0; p < 4; ++p) {
      auto& core       = *parts[p];
      core.independent = feed.bundle;
      core.step        = step;
      core.row         = 16 * (panel / feed.strips);
      core.column      = feed.bundle ? step * feed.n : 32 * (panel % feed.strips);
      core.region(cfg.drain_panels ? 16 : feed.m / 4, cfg.drain_panels ? feed.width(panel) : feed.n,
                  stats.parts[p], cfg.tail);
      if (feed.column_first && feed.m == 128)
        for (auto& lane : core.pipe)
          lane->column_first = true;
    }
  }
  // TS 保守基线。每分区每拍一行，经端口 0 读完本步的 A 后再开始预约 C。
  // 返回可能乱序，写口每拍只接一行，下一行留在有限返回通道。
  bool prepare_a(TensorMemory& tm, Fp16SmStats& stats) {
    const auto rows = feed.m / 4;
    if (cfg.reuse != SmReuse::ts ||
        std::all_of(a_done.begin(), a_done.end(), [&](auto count) { return count == rows * 8; }))
      return false;
    ++stats.tmem_a_cycles;
    bool send = a_sent < rows;
    for (unsigned p = 0; p < 4; ++p)
      send &= tm.partitions[p].ports[0].reads.free() >= 8;
    stats.tmem_a_credit_wait += !send && a_sent < rows;
    for (unsigned p = 0; p < 4; ++p) {
      auto& port    = tm.partitions[p].ports[0];
      auto  address = [&](unsigned row, unsigned j) {
        return TmemAddress{32 * p + row, a_handle.base + 8 * step + j}.encode();
      };
      if (send) {
        for (unsigned j = 0; j < 8; ++j)
          check(port.reads.send({(32 * step + a_sent) * 8 + j, address(a_sent, j), 0, a_handle}),
                "TS 读请求失败");
        stats.tmem_a_words += 8;
      }
      unsigned current = rows;
      while (port.read_results.available()) {
        auto     tag = port.read_results.peek().tag;
        unsigned row = tag / 8 % 32, j = tag % 8;
        if (current != rows && current != row)
          break;
        current = row;
        MemoryResponse r;
        check(port.read_results.receive(r) && tag / 256 == step && row < a_sent &&
                  r.address == address(row, j),
              "TS 返回标签或地址错误");
        const auto key = step * (feed.m / 64) + row / 16;
        feed.slots[p][key % 2].a.write(row % 16, j, r.value);
        ++a_done[p];
      }
    }
    if (send)
      ++a_sent;
    return true;
  }
  bool tick(detail::MemoryLinks& bus, TensorMemory& tm, unsigned pause, Fp16SmStats& stats) {
    unsigned active = 0;
    if (!prepare_a(tm, stats))
      for (unsigned p = 0; p < 4; ++p) {
        if (done[p])
          continue;
        auto& s     = stats.parts[p];
        s.cycles    = stats.cycles;
        auto before = s.issued;
        auto lookup = [&](unsigned local) {
          return feed.lookup(p, step * feed.panels + panel + local, cfg.start_b);
        };
        if (parts[p]->advance(tm.partitions[p].ports[0], (pause >> (5 * p)) & 31u, s, lookup)) {
          done.set(p);
          s.ack = stats.cycles;
          ++s.blocks;
        }
        active += s.issued[0] - before[0] + s.issued[1] - before[1];
      }
    // 观测同编号流水线的分区间进度差，不参与发射或装填。
    for (unsigned i = 0; i < 2; ++i) {
      auto [lo, hi] =
          std::minmax_element(stats.parts.begin(), stats.parts.end(),
                              [i](auto& x, auto& y) { return x.issued[i] < y.issued[i]; });
      stats.max_lane_skew = std::max(stats.max_lane_skew, hi->issued[i] - lo->issued[i]);
    }
    feed.send(bus, stats);
    feed.receive(bus, stats);
    auto& inst = stats.instructions[step];
    if (active) {
      if (inst.first == no_cycle)
        inst.first = stats.cycles;
      inst.last = stats.cycles;
    }
    ++stats.issue_cycles[active];
    full_run           = active == 8 ? full_run + 1 : 0;
    stats.max_full_run = std::max(stats.max_full_run, full_run);
    if (!done.all())
      return false;
    auto spread = [&](auto field) {
      auto [lo, hi] =
          std::minmax_element(stats.parts.begin(), stats.parts.end(),
                              [field](auto& x, auto& y) { return x.*field < y.*field; });
      return static_cast<unsigned>((*hi).*field - (*lo).*field);
    };
    stats.max_issue_skew = std::max(stats.max_issue_skew, spread(&PartitionStats::last_issue));
    stats.max_ack_skew   = std::max(stats.max_ack_skew, spread(&PartitionStats::ack));
    ++stats.barriers;
    if (!cfg.drain_panels || ++panel == feed.panels) {
      inst.ack = stats.cycles;
      for (auto& p : stats.parts)
        ++p.k16_steps;
      panel = 0;
      if (++step == feed.steps) {
        feed.check_empty();
        check(!feed.held && feed.filling == step * feed.panels, "SMEM 尚未排空");
        return true;
      }
    }
    begin(stats);
    return false;
  }
};
}
struct Fp16Sm::Impl {
  BankedMemory&        smem;
  TensorMemory&        tmem;
  detail::MemoryLinks  bus{"ab", 128};
  Fp16SmConfig         config;
  Fp16SmStats          stats;
  std::optional<SmJob> job;
  MmaResponse          response;
  sc_core::sc_event    changed;
  bool                 done{};
  Impl(BankedMemory& s, TensorMemory& t) : smem(s), tmem(t) {}
  void accept(const MmaRequest& r) {
    auto packed     = pack_operands(r);
    auto old_cycles = stats.cycles, accepted = stats.accepted, retired = stats.retired;
    stats        = {};
    stats.accept = stats.cycles = old_cycles;
    stats.accepted              = accepted + 1;
    stats.retired               = retired;
    auto  h                     = tmem.allocate(columns(r), stats.accepted);
    auto  addr                  = smem.allocate(packed.size() * 4);
    auto& j                     = job.emplace(config, r, addr, h, tmem, stats);
    smem.initialize(addr, packed);
    if (config.reuse == SmReuse::ts) {
      j.a_handle = tmem.allocate(a_columns(r), stats.accepted);
      std::vector<Fp32Bits> words(r.a.size() / 2);
      for (std::size_t i = 0; i < words.size(); ++i)
        words[i] = r.a[2 * i] | (std::uint32_t{r.a[2 * i + 1]} << 16);
      tmem.initialize(j.a_handle, {0, 0, r.shape.m, r.shape.k / 2, r.shape.m == 64}, words);
    }
    if (!r.c.empty())
      tmem.initialize(h, j.layout, r.c);
    response = {r.shape, {}, r.tag};
  }
};
Fp16Sm::Fp16Sm(sc_core::sc_module_name name, BankedMemory& s, TensorMemory& t, unsigned client)
    : sc_module(name), impl_(std::make_unique<Impl>(s, t)) {
  if (client >= s.reads.size())
    throw std::invalid_argument("SMEM 客户端越界");
  for (auto& partition : t.partitions)
    if (partition.ports[0].reads.capacity() < 8)
      throw std::invalid_argument("TMEM 请求通道必须能容纳一个八字批次");
  impl_->bus.bind(s, client);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << input << impl_->changed;
}
Fp16Sm::~Fp16Sm() = default;
bool Fp16Sm::legal(const MmaRequest& r) {
  return legal(r, {});
}
bool Fp16Sm::legal(const MmaRequest& r, Fp16SmConfig cfg) {
  if (!valid_config(cfg) || (cfg.feed == SmFeed::buffered && (r.shape.m != 128 || r.shape.n < 128)))
    return false;
  if (cfg.command_n && (r.shape.k != 16 || r.shape.n % cfg.command_n || r.shape.n <= cfg.command_n))
    return false;
  return r.a_source == (cfg.reuse == SmReuse::ts ? OperandSource::tmem : OperandSource::smem) &&
         !r.step && r.steps == 1 &&
         valid_fp16_sm_operands(r.shape, r.a, r.b, r.c, r.mode, r.a_source);
}
void Fp16Sm::configure(Fp16SmConfig cfg) {
  if (impl_->job)
    throw std::logic_error("运行中禁止更改 SM 配置");
  if (!valid_config(cfg))
    throw std::invalid_argument("非法八流水切分、装填或驻留配置");
  impl_->changed.notify(sc_core::SC_ZERO_TIME);
  impl_->config = cfg;
}
Fp16SmStats Fp16Sm::statistics() const {
  return impl_->stats;
}
void Fp16Sm::drive() {
  auto&       p  = *impl_;
  const auto& r  = input.read();
  const bool  ts = p.config.reuse == SmReuse::ts;
  in_ready.write(
      !reset.read() && !p.job && legal(r, p.config) &&
      (ts ? p.tmem.available_pair(columns(r), a_columns(r)) : p.tmem.available(columns(r))) &&
      p.smem.can_allocate(2 * ((ts ? 0 : r.a.size()) + r.b.size())));
  out_valid.write(!reset.read() && p.done);
  output.write(!reset.read() && p.done ? p.response : MmaResponse{});
}
void Fp16Sm::tick() {
  auto& p = *impl_;
  if (reset.read()) {
    p.job.reset();
    p.stats    = {};
    p.response = {};
    p.done     = false;
  } else if (p.done) {
    if (out_ready.read()) {
      if (p.job->a_handle.generation)
        p.tmem.release(p.job->a_handle);
      p.tmem.release(p.job->h);
      p.job.reset();
      p.response = {};
      p.done     = false;
      ++p.stats.retired;
      p.stats.retire = p.stats.cycles;
    } else
      ++p.stats.response_stalls;
  } else if (p.job) {
    if (p.job->tick(p.bus, p.tmem, pause.read(), p.stats)) {
      p.done       = true;
      p.response.d = p.tmem.snapshot(p.job->h, p.job->layout);
      p.smem.release(p.job->feed.base);
    }
  } else if (in_valid.read()) {
    if (!legal(input.read(), p.config))
      SC_REPORT_ERROR("tcmodel/Fp16Sm", "非法指令链");
    if (in_ready.read())
      p.accept(input.read());
  }
  if (!reset.read())
    ++p.stats.cycles;
  p.changed.notify(sc_core::SC_ZERO_TIME);
}
}
