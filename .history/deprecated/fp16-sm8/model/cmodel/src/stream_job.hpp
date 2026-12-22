#pragma once
#include <bitset>
#include <deque>
#include "partition_feed.hpp"
#include "tail_map.hpp"

namespace tcmodel::resident {
// 预约元数据和 C 数据分别循环。数据归属只在实际回收时改变。
struct CWindow {
  struct Ticket {
    std::uint64_t sent{}, due{};
  };
  struct Row {
    Line               data{};
    std::bitset<lanes> mask;
    unsigned           batch{};
    std::uint64_t      ready{};
  };
  unsigned            batches, sent{}, used{}, occupied{};
  std::vector<Ticket> tickets;
  std::vector<Row>    rows;
  PartitionStats&     stats;
  CWindow(unsigned count, PartitionConfig cfg, PartitionStats& s)
      : batches(count), tickets(cfg.c_depth), rows(cfg.c_rows), stats(s) {}
  Ticket& ticket(unsigned b) { return tickets[b % tickets.size()]; }
  Row& row(unsigned b) { return rows[b % rows.size()]; }
  bool ready(unsigned b) { return row(b).batch == b && row(b).mask.all(); }
  bool can_send(unsigned issued, unsigned latency) const {
    if (sent == batches || sent - used >= tickets.size())
      return false;
    if (!stats.fixed_reads)
      return sent - used < rows.size();
    // b 在 t+5 落槽，b-rows 必须至迟 t+4 被取走。十拍取 C 晚两拍。
    return sent - issued + (latency - 8) < rows.size();
  }
  void book() {
    ticket(sent++)       = {stats.cycles, 0};
    stats.peak_c_credits = std::max(stats.peak_c_credits, sent - used);
  }
  void put(unsigned b, unsigned j, Fp32Bits value, unsigned return_age = 5) {
    check(b >= used && b < sent, "C 失效标签");
    if (stats.fixed_reads)
      check(stats.cycles == ticket(b).sent + return_age, "TMEM 预约失效");
    auto& r = row(b);
    if (r.mask.none()) {
      r.batch           = b;
      stats.peak_c_rows = std::max(stats.peak_c_rows, ++occupied);
    }
    check(r.batch == b && !r.mask[j], "C 数据行覆盖或重复返回");
    r.mask.set(j);
    r.data[j] = value;
    if (r.mask.all())
      r.ready = stats.cycles + 1;
  }
  Line read(unsigned b) {
    auto& r = row(b);
    check(b == used && ready(b) && ticket(b).due == stats.cycles && r.ready <= stats.cycles,
          "C 在根值读点未就绪");
    stats.min_slack = std::min(stats.min_slack, static_cast<unsigned>(stats.cycles - r.ready));
    ++used;
    --occupied;
    r.mask.reset();
    return r.data;
  }
};

// 一次执行一个连续输出区域。每条流水按批号生成地址，不保存逐批调度表。
struct StreamCore {
  struct Position {
    unsigned panel, row, col, line, pair;
    bool     head, last;
  };
  struct Lane {
    unsigned           id, height, width, per_strip;
    SmTail             tail;
    bool               column_first{};
    Array              array;
    CWindow            c;
    unsigned           issued{}, completed{}, sent_d{}, confirmed{};
    std::deque<Result> writes;
    // 只用于检查丢失和重复的确认。调度仅看累计数。
    std::vector<std::bitset<lanes>>         ack;
    std::array<std::optional<unsigned>, 10> flight{};
    Lane(unsigned i, Tile region, Fp16Finalization mode, PartitionConfig cfg, PartitionStats& stats,
         SmTail mapping)
        : id(i),
          height(std::min(16u, region.m)),
          width(region.n),
          per_strip(height *
                    (mapping == SmTail::fixed
                         ? width / 32 * 16 + std::clamp(int(width % 32) - int(i * 16), 0, 16)
                         : width / 2) /
                    lanes),
          tail(mapping),
          array(mode),
          c(per_strip * (region.m / height), cfg, stats),
          ack(c.batches) {
      check(c.batches && c.batches <= 512, "区域批数越界");
    }
    Position position(unsigned b, unsigned origin) const {
      // M128 的两组 16 行连续消费同一 B。转换成原来按行组编号的批号。
      if (column_first) {
        const unsigned col   = b / 64;
        const unsigned w     = std::min(32u, width - 32 * col);
        const unsigned local = b % 64;
        b                    = (local / w) * per_strip + col * 32 + local % w;
      }
      const unsigned strip     = b / per_strip;
      const unsigned panel_col = (b % per_strip) / (height * 2);
      const unsigned w         = std::min(32u, width - 32 * panel_col);
      if (tail != SmTail::fixed && w < 32) {
        unsigned   local  = b % per_strip % (height * 2);
        const bool second = w == 24 && local >= 16;
        const auto seg    = tail_segment(tail, w, id, second);
        if (second)
          local -= 16;
        const Tile     tile{seg.rows, seg.cols};
        const unsigned line = seg.row + tile.row(local), y = strip * height + line;
        // 4 列只能在两个列对内置换。较宽的段保留原本两路错开两组的顺序。
        const unsigned row_bits = (origin + y) >> 3;
        const unsigned shift    = seg.cols == 4 ? (row_bits & 1) : row_bits ^ (2 * id);
        const unsigned pair     = 2 * ((tile.column(local) / 2) ^ shift);
        return {strip * ((width + 31) / 32) + panel_col,
                y,
                32 * panel_col + seg.col + pair,
                line,
                seg.pair + pair,
                tile.column(local) == 0,
                (w != 24 || second) && local + 1 == tile.batches()};
      }
      const unsigned start = 32 * panel_col + 16 * id;
      const Tile     tile{height, std::min(16u, width - start)};
      const unsigned local = (b % per_strip) % (height * 2);
      const unsigned line = tile.row(local), y = strip * height + line;
      const unsigned pair = 2 * ((tile.column(local) / 2) ^ ((origin + y) >> 3) ^ (2 * id));
      return {strip * ((width + 31) / 32) + panel_col,
              y,
              start + pair,
              line,
              pair,
              tile.column(local) == 0,
              local + 1 == tile.batches()};
    }
    unsigned group(unsigned b, unsigned row) const {
      if (tail == SmTail::fixed)
        return (b % 4) ^ (id * 2);
      auto x = position(b, row);
      return (((row + x.row) >> 3) ^ (x.col >> 1)) & 3;
    }
    void finish(bool load) {
      check(issued == c.batches && issued == completed && completed == sent_d && writes.empty() &&
                !c.occupied && c.used == c.sent && c.sent == (load ? issued : 0),
            "K16 未排空");
      issued = completed = sent_d = confirmed = c.sent = c.used = 0;
      std::fill(ack.begin(), ack.end(), std::bitset<lanes>{});
    }
  };
  SmWrite          write_policy{SmWrite::coarse};
  PartitionConfig  cfg;
  Fp16Finalization mode;
  TmemAllocation   allocation;
  TmemLayout       layout;
  bool             overwrite, independent{};
  unsigned         row{}, column{}, step{}, count{}, previous_groups{}, turn[2]{}, a_turn{};
  std::array<std::optional<Lane>, 2> pipe;
  StreamCore(PartitionConfig config, Fp16Finalization cut, TmemAllocation h, TmemLayout l,
             bool clear)
      : cfg(config), mode(cut), allocation(h), layout(l), overwrite(clear) {}
  void region(unsigned m, unsigned n, PartitionStats& stats, SmTail tail = SmTail::fixed) {
    count = n > 16 || tail != SmTail::fixed ? 2 : 1;
    // 双路区域切到仅左路的尾片时，旧仲裁指针不得再指向右路。
    if (count == 1) {
      turn[0] = turn[1] = 0;
      pipe[1].reset();
    }
    for (unsigned i = 0; i < count; ++i)
      pipe[i].emplace(i, Tile{m, n}, mode, cfg, stats, tail);
  }
  bool load() const { return (step && !independent) || !overwrite; }
  std::uint64_t tag(unsigned i, unsigned b, unsigned j) const {
    return (((std::uint64_t(step) * 2 + row / 16) * 16 + column / 16) * 2 + i) * 4096 + b * 8 + j;
  }
  auto address(const Lane& p, unsigned b, unsigned j) const {
    const auto pos = p.position(b, row);
    return layout
        .address(allocation, (row + pos.row + j / 2) * layout.columns + column + pos.col + j % 2)
        .encode();
  }
  void send(TmemPort& port, bool write, unsigned pause, PartitionStats& stats) {
    auto&      q      = write ? port.writes : port.reads;
    unsigned   groups = 0;
    const auto first  = turn[write];
    for (unsigned k = 0; k < count; ++k) {
      auto& p = *pipe[first ^ k];
      auto& c = p.c;
      if (write ? p.writes.empty() || (pause & 16)
                : !load() || (pause & 4) || !c.can_send(p.issued, p.array.latency()))
        continue;
      const unsigned b   = write ? p.sent_d : c.sent;
      unsigned       bit = 1u << p.group(b, row);
      if (write && write_policy == SmWrite::exact) {
        // 64 bank 的列对映射中，4 行 × 2 列恰好占用一个 8-bank 集合。
        const auto x = p.position(b, row);
        bit          = 1u << ((((row + x.row) >> 2) ^ (column + x.col)) & 7);
      } else if (write && write_policy == SmWrite::queued) {
        // 只检查入口信用。授权、提交和逐字确认仍由同一 TMEM 完成。
        bit = 0;
      }
      if (!write && stats.fixed_reads && (previous_groups & bit)) {
        ++stats.cooldown;
        continue;
      }
      if ((groups & bit) || q.free() < lanes) {
        if (groups & bit)
          ++(write ? stats.write_conflicts : stats.read_conflicts);
        turn[write] = p.id;
        continue;
      }
      groups |= bit;
      for (unsigned j = 0; j < lanes; ++j)
        check(q.send({tag(p.id, b, j), address(p, b, j), write ? p.writes.front().d[j] : 0u,
                      allocation}),
              "TMEM 入口信用失效");
      if (write) {
        check(p.writes.front().batch == p.sent_d, "D 发送顺序错误");
        ++p.sent_d;
        p.writes.pop_front();
      } else
        c.book();
    }
    if (!write)
      previous_groups = groups;
  }
  void receive(TmemPort& port, bool write, PartitionStats& stats) {
    auto&                             q = write ? port.write_results : port.read_results;
    std::array<std::bitset<lanes>, 2> used{};
    for (unsigned n = 0; n < 16 && q.available(); ++n) {
      auto           r = q.peek();
      const unsigned i = (r.tag >> 12) & 1, b = (r.tag >> 3) & 511, j = r.tag & 7;
      check(i < count && r.tag == tag(i, b, j), "TMEM 代次错误");
      auto& p = *pipe[i];
      if (write) {
        check(b < p.sent_d && !p.ack[b][j], "D 确认重复或越界");
        p.ack[b].set(j);
        ++p.confirmed;
        ++stats.d_words;
        stats.commit = stats.commit == no_cycle ? r.cycle : std::max(stats.commit, r.cycle);
      } else {
        check(r.address == address(p, b, j), "C 地址错误");
        if (used[i][j]) {
          ++stats.return_stalls;
          break;
        }
        used[i].set(j);
        p.c.put(b, j, r.value);
        ++stats.c_words;
      }
      q.receive(r);
    }
    if (!write && stats.fixed_reads)
      check(!q.available(), "C 返回端拒收");
  }
  // 槽由供数端持有。仅在最后一个依赖面板的末批发射时回收对应的读者位。
  struct Operands {
    const MatrixLines*                a{};
    const std::array<MatrixLines, 2>* b{};
    unsigned *                        release_a{}, *release_b{};
    unsigned                          readers{};
    static Operands coupled(PartitionFeed::Slot* s) {
      return s ? Operands{&s->a, &s->b, nullptr, &s->consumers, s->consumers} : Operands{};
    }
    void finish(unsigned lane) const {
      for (auto mask : {release_a, release_b})
        if (mask) {
          check(*mask & (1u << lane), "重复释放操作数槽");
          *mask &= ~(1u << lane);
        }
    }
  };
  template <class Lookup>
  bool advance(TmemPort& port, unsigned pause, PartitionStats& stats, Lookup lookup) {
    send(port, false, pause, stats);
    std::array<Position, 2> pos{};
    std::array<Operands, 2> slots{};
    std::array<bool, 2>     issue{}, head{};
    for (unsigned i = 0; i < count; ++i) {
      auto&      p = *pipe[i];
      auto&      c = p.c;
      const auto b = p.issued;
      if (b == c.batches || (pause & (1u << i)))
        continue;
      const auto x = pos[i] = p.position(b, row);
      auto&      slot       = slots[i];
      slot                  = lookup(x.panel);
      if (!(slot.readers & (1u << i)) || !slot.a->ready(x.line, 4) ||
          !(*slot.b)[i].ready(x.pair, 2)) {
        ++stats.ab_wait[i];
        continue;
      }
      if (b - p.sent_d == cfg.d_depth) {
        ++stats.output_wait[i];
        continue;
      }
      const auto lead = p.array.latency() == 8 ? 2 : 0;
      if (load() && (b >= c.sent ||
                     (stats.fixed_reads ? stats.cycles < c.ticket(b).sent + lead : !c.ready(b)))) {
        ++stats.c_wait[i];
        continue;
      }
      issue[i] = true;
      head[i]  = x.head;
    }
    if (head[0] && head[1] && slots[0].a == slots[1].a) {
      if (pos[0].line == pos[1].line)
        ++stats.broadcasts;
      else {
        issue[1 - a_turn] = false;
        a_turn ^= 1;
        ++stats.a_conflicts;
      }
    }
    bool dual = issue[0] && issue[1];
    stats.dual += dual;
    stats.dual_run     = dual ? stats.dual_run + 1 : 0;
    stats.max_dual_run = std::max(stats.max_dual_run, stats.dual_run);
    send(port, true, pause, stats);
    for (unsigned i = 0; i < count; ++i) {
      auto&       p        = *pipe[i];
      const auto  b        = p.issued;
      const auto* a        = issue[i] && head[i] ? &slots[i].a->data[pos[i].line] : nullptr;
      const auto* bv       = issue[i] ? &(*slots[i].b)[i].data[pos[i].pair] : nullptr;
      auto        out      = p.array.tick_vectors(a, bv, b, !load(), p.c);
      auto&       expected = p.flight[stats.cycles % p.array.latency()];
      check(bool(out) == bool(expected) && (!out || out->batch == *expected), "发射与结果未对齐");
      expected.reset();
      if (issue[i]) {
        if (load()) {
          p.c.ticket(b).due = stats.cycles + p.array.latency() - 3;
          stats.early_c += !p.c.ready(b);
        }
        if (stats.first == no_cycle)
          stats.first = stats.cycles;
        else if (!pipe[0]->issued && (count == 1 || !pipe[1]->issued))
          stats.gap =
              std::max(stats.gap, static_cast<unsigned>(stats.cycles - stats.last_issue - 1));
        stats.last_issue = stats.cycles;
        stats.a_vectors += a ? 4 : 0;
        stats.b_vectors += 2;
        ++stats.issued[i];
        expected = b;
        ++p.issued;
        if (pos[i].last)
          slots[i].finish(i);
        stats.peak_d_credits = std::max(stats.peak_d_credits, p.issued - p.sent_d);
      }
      if (out) {
        check(out->batch == p.completed && p.writes.size() < cfg.d_depth, "D 写回溢出或乱序");
        p.writes.push_back(*out);
        ++p.completed;
        ++stats.results[i];
        stats.last_result = stats.cycles;
        stats.peak_d_rows = std::max(stats.peak_d_rows, static_cast<unsigned>(p.writes.size()));
      }
    }
    receive(port, false, stats);
    if (!(pause & 8))
      receive(port, true, stats);
    for (unsigned i = 0; i < count; ++i)
      if (pipe[i]->confirmed != pipe[i]->c.batches * lanes)
        return false;
    for (unsigned i = 0; i < count; ++i)
      pipe[i]->finish(load());
    return true;
  }
};
struct StreamJob : StreamCore {
  unsigned      width;
  PartitionFeed feed;
  StreamJob(const MmaRequest& r, PartitionConfig config, std::size_t base, TmemAllocation h,
            unsigned index, PartitionStats& stats, bool single = false,
            Fp16Finalization cut = Fp16Finalization::cpa_lza)
      : StreamCore(config, cut, h, {index * 32, 0, r.shape.m, r.shape.n},
                   r.mode == AccumulatorMode::overwrite),
        width(single ? 16u : 32u),
        feed(r.shape, base, false) {
    slice(stats);
  }
  void slice(PartitionStats& stats) {
    auto m             = std::min(16u, static_cast<unsigned>(layout.rows) - row);
    auto n             = std::min(width, static_cast<unsigned>(layout.columns) - column);
    feed               = PartitionFeed({m, n, feed.steps * 16}, feed.base, false);
    feed.row_offset    = row;
    feed.column_offset = column;
    feed.matrix_m      = static_cast<unsigned>(layout.rows);
    feed.matrix_n      = static_cast<unsigned>(layout.columns);
    region(m, n, stats);
  }
  bool tick(detail::MemoryLinks& ab, TmemPort& port, unsigned pause, PartitionStats& stats) {
    const bool finished = advance(port, pause, stats, [&](unsigned) {
      auto& s = feed.slots[step % 2];
      return Operands::coupled(s.panel == step ? &s : nullptr);
    });
    feed.send(ab, 0, true, stats);
    feed.receive(ab);
    if (!finished)
      return false;
    ++stats.k16_steps;
    if (++step < feed.steps)
      return false;
    step = 0;
    ++stats.blocks;
    column += feed.n;
    if (column == layout.columns) {
      column = 0;
      row += feed.m;
    }
    if (row == layout.rows)
      return true;
    slice(stats);
    return false;
  }
};
}
