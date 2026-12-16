#pragma once
#include <bitset>
#include <tcmodel/cmodel/cooperative_mma.hpp>

namespace tcmodel::detail {
// One client per TMEM partition. The four-entry row FIFO reserves all eight
// destinations before issuing a line. Responses can arrive in any bank order.
// Serial, timestamps and full tag comparisons are simulation checks.
class TmemAReader {
  static constexpr std::uint64_t copy_bit = std::uint64_t{1} << 63;
  struct Line {
    std::uint64_t                serial{}, issued{};
    unsigned                     slot{}, row{};
    std::array<std::uint32_t, 8> data{};
    std::bitset<8>               valid;
  };
  struct Partition {
    std::array<Line, 4> lines{};
    unsigned            head{}, size{}, reserved{};
  };
  std::array<Partition, 4> partitions{};
  static void check(bool b, const char* message) {
    if (!b)
      SC_REPORT_FATAL("tcmodel/TmemA", message);
  }
  // Convert between logical K-pair and the aligned SW32 physical word.
  static std::size_t permute(std::size_t row, std::size_t pair) { return pair ^ (row & 4); }
  static TmemAddress address(const auto& tile, unsigned g, unsigned row, unsigned pair) {
    const auto& p = *tile.parent;
    auto        m = g * (p.t.shape.m / 4) + tile.tile / p.strips() * 8 + row;
    return p.a_layout.address(p.operand, m * 8 + pair);
  }
  static auto& producer(auto& h, std::uint64_t tag) {
    for (auto& p : h.queue)
      if (p.copy() && p.t.sequence == ((tag & ~copy_bit) / 1024))
        return p;
    SC_REPORT_FATAL("tcmodel/TmemA", "stale copy");
    throw std::logic_error("stale copy");
  }
  static TmemAddress destination(const auto& p, std::size_t word) {
    return p.a_layout.address(p.operand, word / 8 * 8 + permute(word / 8, word % 8));
  }
  void finish_copy(auto& h, unsigned g, TmemPort& port) {
    MemoryResponse r;
    for (unsigned i = 0; i < 8 && port.write_results.receive(r); ++i) {
      auto& p    = producer(h, r.tag);
      auto  word = r.tag % 1024;
      auto  dest = destination(p, word);
      check((r.tag & copy_bit) && word < p.copy_sent && dest.partition() == g &&
                r.address == dest.encode() && !p.acknowledged.test(word),
            "invalid producer acknowledgement");
      p.acknowledged.set(word);
      ++p.copy_acks;
      ++h.stats.tmem_a.acks;
    }
  }
  void issue(auto& h, unsigned g, TmemPort& port, Partition& part) {
    auto&       stats = h.stats.tmem_a;
    std::size_t slot  = h.stages.size();
    for (std::size_t i = 0; i < h.stages.size(); ++i) {
      const auto& t = h.stages[i];
      if (t && t->parent->ts() && t->queued[g] < 8 &&
          (slot == h.stages.size() || t->serial < h.stages[slot]->serial))
        slot = i;
    }
    if (slot == h.stages.size())
      return;
    auto& t = *h.stages[slot];
    if (!t.parent->readable()) {
      ++stats.producer_wait;
      return;
    }
    if (part.size == part.lines.size()) {
      ++stats.window_wait;
      return;
    }
    if (port.reads.free() < 8) {
      ++stats.request_wait;
      return;
    }
    if (h.cfg.ab.bypass_a() && !h.fabric.reserve_a(t, 2 * g)) {
      ++stats.reserve_wait;
      return;
    }
    auto  row   = t.queued[g]++;
    auto& line  = part.lines[(part.head + part.size++) % 4];
    line        = {};
    line.serial = t.serial;
    line.issued = h.stats.cycles;
    line.slot   = static_cast<unsigned>(slot);
    line.row    = row;
    for (unsigned k = 0; k < 8; ++k) {
      auto a = address(t, g, row, k);
      check(a.partition() == g &&
                port.reads.send({t.serial * 64 + row * 8 + k, a.encode(), 0, t.parent->operand}),
            "misrouted TMEM A row");
    }
    stats.peak_rows = std::max<std::uint64_t>(stats.peak_rows, part.size);
  }
  void receive(auto& h, unsigned g, TmemPort& port, Partition& part) {
    auto&          stats = h.stats.tmem_a;
    MemoryResponse r;
    for (unsigned i = 0; i < 8 && port.read_results.receive(r); ++i) {
      // Rows 0..7 repeat in order for every tile. Their low two bits
      // identify one of the four live rows regardless of tile wrap.
      unsigned row = (r.tag / 8) % 8, pair = r.tag % 8;
      auto&    l = part.lines[row % 4];
      check((row + 4 - part.head) % 4 < part.size && l.serial == r.tag / 64 && l.row == row &&
                !l.valid[pair] && h.stages[l.slot] && h.stages[l.slot]->serial == l.serial,
            "invalid TMEM A response");
      auto& t = *h.stages[l.slot];
      check(address(t, g, row, pair).encode() == r.address, "wrong TMEM A address");
      stats.reordered += row % 4 != part.head || pair != l.valid.count();
      stats.max_latency = std::max(stats.max_latency, h.stats.cycles - l.issued);
      ++stats.returns;
      l.valid.set(pair);
      l.data[permute(row, pair)] = r.value;
    }
  }
  bool commit(auto& h, unsigned g, Partition& part) {
    if (!part.size)
      return false;
    auto& l = part.lines[part.head];
    if (!l.valid.all()) {
      ++h.stats.tmem_a.ready_wait;
      return false;
    }
    auto& t      = *h.stages[l.slot];
    auto  stripe = t.stripes.offset[g];
    auto  word   = stripe * 64 + l.row * 8;
    check(t.serial == l.serial && l.row == t.committed[g] && t.stripes.logical[stripe] == g,
          "TMEM A delivery order");
    if (h.cfg.ab.bypass_a()) {
      if (!h.local[g].can_write(*t.stripes.hold[g], l.row)) {
        ++h.stats.tmem_a.local_wait;
        return false;
      }
      h.fabric.fill_a(t, stripe, l.row, l.data);
    } else {
      if (!h.fabric.can_fill(l.slot, word)) {
        ++h.stats.tmem_a.shared_wait;
        return false;
      }
      for (unsigned k = 0; k < 8; ++k) {
        h.fabric.fill(l.slot, word + k);
        t.data.at(word + k) = l.data[k];
      }
    }
    if (++t.committed[g] == 8) {
      t.ready = std::min(t.ready, h.stats.cycles + 1);
      if (std::all_of(t.committed.begin(), t.committed.end(), [](auto n) { return n == 8; })) {
        t.a_complete = h.stats.cycles;
        t.track_load(h.stats.cycles, h.stats.tmem_a);
      }
    }
    part.head = (part.head + 1) % 4;
    --part.size;
    return true;
  }

 public:
  // A producer owns a complete SMEM issue beat when granted. Reserve
  // write-channel space before sending, including SMEM requests in flight.
  bool copy(auto& h) {
    for (auto& p : h.queue) {
      if (!p.copy() || !p.io.operands_ready() || p.copy_sent == p.t.shape.m * 8)
        continue;
      auto  g        = destination(p, p.copy_sent).partition();
      auto& reserved = partitions[g].reserved;
      if (h.bus.reads.free() < 8 || h.tmem.partitions[g].ports[3].writes.free() < reserved + 8) {
        ++h.stats.tmem_a.copy_wait;
        return false;
      }
      for (unsigned i = 0; i < 8; ++i) {
        auto w = p.copy_sent++;
        check(h.bus.reads.send({copy_bit | (p.t.sequence * 1024 + w), p.base + w * 4, 0}),
              "copy issue lost");
      }
      reserved += 8;
      auto& peak = h.stats.tmem_a.peak_copy_reserved;
      peak       = std::max<std::uint64_t>(peak, reserved);
      return true;
    }
    return false;
  }
  bool forward(auto& h, const MemoryResponse& r) {
    if (!(r.tag & copy_bit))
      return false;
    auto& p    = producer(h, r.tag);
    auto  word = r.tag % 1024;
    auto  a    = destination(p, word);
    auto  g    = a.partition();
    check(r.address == p.base + 4 * word && word < p.copy_sent && partitions[g].reserved &&
              h.tmem.partitions[g].ports[3].writes.send({r.tag, a.encode(), r.value, p.operand}),
          "invalid producer transfer");
    --partitions[g].reserved;
    return true;
  }
  void advance(auto& h) {
    unsigned delivered = 0;
    for (unsigned g = 0; g < 4; ++g) {
      auto& port = h.tmem.partitions[g].ports[3];
      auto& p    = partitions[g];
      issue(h, g, port, p);
      delivered += commit(h, g, p);
      receive(h, g, port, p);
      finish_copy(h, g, port);
    }
    auto& peak = h.stats.tmem_a.peak_delivered;
    peak       = std::max<std::uint64_t>(peak, delivered);
  }
};
}
