#pragma once
#include <tcmodel/cmodel/tensor_memory.hpp>
#include "operand_window.hpp"

namespace tcmodel::resident {
// 单流水小矩阵对照。每片不超过 16×16，A/B 双槽，先装 B，按 K16 排空。
struct SingleStream {
  struct Slot {
    MatrixLines a{}, b{};
    unsigned    step{};
    bool        busy{};
  };
  struct TileState {
    Tile                tile;
    Array               array;
    CWindow             c;
    std::array<Slot, 2> slots{};
    unsigned            filling{}, beat{}, issued{}, sent{}, confirmed{};
    std::deque<Result>  d;
    std::bitset<256>    ack;
    TileState(Tile t, Fp16Finalization mode)
        : tile(t), array(mode), c(t.batches(), 8, array.latency() == 8 ? 3 : 4) {}
  };
  const Fp16Finalization   mode;
  const TmemAllocation     allocation;
  const TmemLayout         layout;
  const std::size_t        base;
  const unsigned           steps;
  const bool               overwrite;
  unsigned                 row{}, column{}, step{};
  std::optional<TileState> state;
  SingleStream(const MmaRequest& r, Fp16Finalization cut, std::size_t addr, TmemAllocation h)
      : mode(cut),
        allocation(h),
        layout{0, 0, r.shape.m, r.shape.n},
        base(addr),
        steps(static_cast<unsigned>(r.shape.k / 16)),
        overwrite(r.mode == AccumulatorMode::overwrite) {
    slice();
  }
  void slice() {
    state.emplace(Tile{std::min(16u, static_cast<unsigned>(layout.rows) - row),
                       std::min(16u, static_cast<unsigned>(layout.columns) - column)},
                  mode);
  }
  std::size_t address(unsigned k, unsigned line, unsigned word) const {
    const auto offset = line < 16 ? row + line : layout.rows + column + line - 16;
    return base + 32 * (k * (layout.rows + layout.columns) + offset) + 4 * word;
  }
  void feed(detail::MemoryLinks& bus) {
    auto& t    = *state;
    auto& slot = t.slots[t.filling % 2];
    if (t.filling < steps && (t.beat || !slot.busy) && bus.reads.free() >= 8) {
      if (!t.beat)
        slot = Slot{.step = t.filling, .busy = true};
      unsigned line = t.beat < t.tile.n ? 16 + t.beat : t.beat - t.tile.n;
      for (unsigned j = 0; j < 8; ++j)
        check(bus.reads.send({(t.filling * 32 + line) * 8 + j, address(t.filling, line, j)}),
              "单路 SMEM 信用错误");
      if (++t.beat == t.tile.n + t.tile.m) {
        ++t.filling;
        t.beat = 0;
      }
    }
    MemoryResponse r;
    while (bus.read_results.receive(r)) {
      const auto k    = static_cast<unsigned>(r.tag / 256),
                 line = static_cast<unsigned>(r.tag / 8 % 32),
                 word = static_cast<unsigned>(r.tag % 8);
      auto& s         = t.slots[k % 2];
      check(s.busy && s.step == k && r.address == address(k, line, word), "单路 SMEM 返回错误");
      (line < 16 ? s.a : s.b).write(line % 16, word, r.value);
    }
  }
  unsigned pair(unsigned b) const {
    auto tile = state->tile;
    return 2 * ((tile.column(b) / 2) ^ ((row + tile.row(b)) >> 3));
  }
  auto addr(unsigned b, unsigned j) const {
    return layout
        .address(allocation,
                 (row + state->tile.row(b) + j / 2) * layout.columns + column + pair(b) + j % 2)
        .encode();
  }
  bool tick(detail::MemoryLinks& ab, TmemPort& port, Fp16PipelineStats& stats) {
    auto& t                = *state;
    auto& c                = t.c;
    c.now                  = stats.cycles;
    auto&          slot    = t.slots[step % 2];
    const bool     load    = step || !overwrite;
    const auto     latency = t.array.latency();
    const unsigned b       = t.issued;
    const auto     tag     = ((step * 2 + row / 16) * 2 + column / 16) * 256;
    if (load && c.sent < c.batches && c.sent - c.used < c.tickets.size() &&
        c.sent - b + (latency - 8) < c.rows.size() && port.reads.free() >= lanes) {
      for (unsigned j = 0; j < lanes; ++j)
        check(port.reads.send({tag + c.sent * lanes + j, addr(c.sent, j), 0, allocation}),
              "单路 C 预约失败");
      c.book();
    }
    bool fire = false;
    if (b < c.batches) {
      if (!slot.busy || slot.step != step || !slot.a.ready(t.tile.row(b), 4) ||
          !slot.b.ready(pair(b), 2))
        ++stats.ab_wait;
      else if (b - t.sent == 16)
        ++stats.output_wait;
      else if (load && (b >= c.sent || c.now < c.ticket(b).sent + (10 - latency)))
        ++stats.c_wait;
      else
        fire = true;
    }
    if (!t.d.empty() && port.writes.free() >= lanes) {
      check(t.d.front().batch == t.sent, "单路 D 乱序");
      for (unsigned j = 0; j < lanes; ++j)
        check(port.writes.send(
                  {tag + t.sent * lanes + j, addr(t.sent, j), t.d.front().d[j], allocation}),
              "单路 D 发送失败");
      ++t.sent;
      t.d.pop_front();
    }
    const auto* a  = fire && !t.tile.column(b) ? &slot.a.data[t.tile.row(b)] : nullptr;
    const auto* bv = fire ? &slot.b.data[pair(b)] : nullptr;
    if (auto d = t.array.tick_vectors(a, bv, b, !load, c)) {
      check(d->batch == t.sent + t.d.size() && t.d.size() < 16, "单路 D 缓冲错误");
      t.d.push_back(*d);
      ++stats.results;
      stats.last_result = c.now;
    }
    if (fire) {
      if (load)
        c.ticket(b).due = c.now + latency - 3;
      stats.first_issue = std::min(stats.first_issue, c.now);
      stats.last_issue  = c.now;
      stats.a_vectors += a ? 4 : 0;
      stats.b_vectors += 2;
      ++stats.batches;
      if (++t.issued == c.batches)
        slot.busy = false;
    }
    MemoryResponse r;
    while (port.read_results.receive(r)) {
      unsigned i = static_cast<unsigned>(r.tag - tag);
      check(r.tag >= tag && r.tag < tag + c.sent * lanes && r.address == addr(i / lanes, i % lanes),
            "单路 C 返回错误");
      c.put(i / lanes, i % lanes, r.value);
    }
    while (port.write_results.receive(r)) {
      check(r.tag >= tag && r.tag < tag + t.sent * lanes && !t.ack.test(r.tag - tag),
            "单路 D 确认错误");
      t.ack.set(r.tag - tag);
      ++t.confirmed;
      stats.last_commit =
          stats.last_commit == no_cycle ? r.cycle : std::max(stats.last_commit, r.cycle);
    }
    feed(ab);
    if (t.confirmed != c.batches * lanes)
      return false;
    check(t.d.empty() && c.used == c.sent && !c.occupied, "单路 K16 未排空");
    t.issued = t.sent = t.confirmed = c.sent = c.used = 0;
    t.ack.reset();
    if (++step < steps)
      return false;
    step = 0;
    ++stats.tiles;
    column += t.tile.n;
    if (column == layout.columns) {
      column = 0;
      row += t.tile.m;
    }
    if (row == layout.rows)
      return true;
    slice();
    return false;
  }
};
}
