#pragma once
#include <bitset>
#include <deque>
#include <tcmodel/fmodel/global_memory.hpp>
namespace tcmodel::detail {
struct GlobalCommand {
  GlobalMmaImage image;
  std::size_t    ab_sent{}, ab_ack{}, c_sent{}, c_ack{}, d_read{}, d_ack{};
  // Assertion-only maps check transfer identities, not flow control.
  std::bitset<3072>  ab_seen;
  std::bitset<32768> c_seen;
  bool operands_ready() const { return ab_ack == image.operands.size(); }
  bool c_ready() const { return c_ack == image.c.size(); }
  bool done() const { return d_ack == image.d.size(); }
};
class GlobalTransport {
  enum class Kind { operands, c, d };
  using Sector = std::array<std::uint32_t, 32>;
  struct Packet {
    std::uint64_t seq, due;
    Kind          kind;
    std::size_t   start;
    Sector        data;
  };
  struct Return {
    std::uint64_t   seq{};
    std::size_t     start{};
    Sector          data{};
    std::bitset<32> valid;
  };
  std::deque<Packet>    flight;
  std::array<Return, 8> gathers{};
  std::size_t           head{}, live{};
  std::uint64_t         next{};
  static void check(bool ok, const char* msg) {
    if (!ok)
      SC_REPORT_FATAL("tcmodel/Global", msg);
  }
  static auto& lookup(auto& h, std::uint64_t seq) {
    for (auto& p : h.queue)
      if (p.t.sequence == seq)
        return p;
    check(h.staged && h.staged->t.sequence == seq, "expired DMA descriptor");
    return *h.staged;
  }
  static std::size_t index(const auto& p, std::size_t i) {
    return GlobalMmaImage::element(p.t.shape, i);
  }
  static std::uint32_t address(const auto& p, std::size_t i) {
    auto a = p.layout.address(p.allocation, index(p, i));
    check(a.partition() == (i % 32) / 8, "cross-partition DMA");
    return a.encode();
  }
  // Service reserves the common half-duplex bandwidth up front. No input
  // payload is stored on-chip while a sector is being read from the host image.
  void launch(auto& h) {
    auto  now = h.stats.cycles;
    auto& s   = h.stats.transport;
    auto  cfg = h.cfg.transport;
    if (now < next)
      return;
    if (flight.size() == cfg.outstanding) {
      ++s.full;
      return;
    }
    auto ticks = 128 / cfg.bytes;
    auto issue = [&](auto& p, Kind k, std::size_t start) {
      auto& f = flight.emplace_back();
      f.seq   = p.t.sequence;
      f.start = start;
      f.kind  = k;
      next    = now + ticks;
      f.due   = next + cfg.latency;
      s.peak  = std::max<std::uint64_t>(s.peak, flight.size());
      s.busy += ticks;
    };
    if (live && gathers[head].valid.all()) {
      auto& r = gathers[head];
      auto& p = lookup(h, r.seq);
      issue(p, Kind::d, r.start);
      flight.back().data = r.data;
      s.d += 32;
      head = (head + 1) % 8;
      --live;
      return;
    }
    auto send = [&](auto& p) {
      auto& x = p.io;
      if (x.ab_sent < x.image.operands.size()) {
        issue(p, Kind::operands, x.ab_sent);
        s.ab += 32;
        x.ab_sent += 32;
        return true;
      }
      if (x.c_sent < x.image.c.size()) {
        issue(p, Kind::c, x.c_sent);
        s.c += 32;
        x.c_sent += 32;
        return true;
      }
      return false;
    };
    for (auto& p : h.queue)
      if (send(p))
        return;
    if (h.staged)
      send(*h.staged);
  }
  static bool credit(auto& h, bool write) {
    for (auto& part : h.tmem.partitions) {
      auto& port = part.ports[4];
      if ((write ? port.writes : port.reads).free() < 8)
        return false;
    }
    return true;
  }
  bool land(auto& h) {
    if (flight.empty() || flight.front().due > h.stats.cycles)
      return false;
    auto& s    = h.stats.transport;
    auto& f    = flight.front();
    auto& p    = lookup(h, f.seq);
    auto& x    = p.io;
    bool  smem = f.kind == Kind::operands;
    if (smem) {
      if (h.bus.writes.free() < 32) {
        ++s.blocked;
        return false;
      }
      for (unsigned k = 0; k < 32; ++k) {
        auto j = f.start + k;
        check(h.bus.writes.send({f.seq * 32768 + j, p.base + j * 4, x.image.operands.at(j)}),
              "SMEM transfer credit");
      }
    } else if (f.kind == Kind::c) {
      if (!credit(h, true)) {
        ++s.blocked;
        return false;
      }
      for (unsigned k = 0; k < 32; ++k) {
        auto j = f.start + k;
        check(h.tmem.partitions[k / 8].ports[4].writes.send(
                  {f.seq * 32768 + j, address(p, j), x.image.c.at(index(p, j)), p.allocation}),
              "C transfer credit");
      }
    } else {
      check(f.start == x.d_ack, "out-of-order global store");
      for (unsigned k = 0; k < 32; ++k)
        x.image.d.at(index(p, f.start + k)) = f.data[k];
      x.d_ack += 32;
      s.d_ack += 32;
    }
    flight.pop_front();
    return smem;
  }
  void export_d(auto& h) {
    if (h.queue.empty())
      return;
    auto& p = h.queue.front();
    auto& x = p.io;
    if (!p.done() || x.d_read == x.image.d.size())
      return;
    auto& s = h.stats.transport;
    if (live == gathers.size() || !credit(h, false)) {
      ++s.export_wait;
      return;
    }
    auto& r = gathers[(head + live++) % 8];
    r.valid.reset();
    r.seq   = p.t.sequence;
    r.start = x.d_read;
    for (unsigned k = 0; k < 32; ++k) {
      auto j = x.d_read + k;
      check(h.tmem.partitions[k / 8].ports[4].reads.send(
                {p.t.sequence * 32768 + j, address(p, j), 0, p.allocation}),
            "D read credit");
    }
    x.d_read += 32;
    s.peak_gather = std::max<std::uint64_t>(s.peak_gather, live);
  }

 public:
  void responses(auto& h) {
    auto&          s = h.stats.transport;
    MemoryResponse r;
    for (unsigned n = 0; n < 32 && h.bus.write_results.receive(r); ++n) {
      auto& p = lookup(h, r.tag / 32768);
      auto  j = r.tag % 32768;
      check(r.address == p.base + j * 4 && p.io.image.operands.at(j) == r.value &&
                !p.io.ab_seen.test(j),
            "SMEM write response");
      p.io.ab_seen.set(j);
      ++p.io.ab_ack;
      ++s.ab_ack;
    }
    if (h.cfg.transport.mode != TransportMode::full)
      return;
    for (unsigned g = 0; g < 4; ++g) {
      auto& port = h.tmem.partitions[g].ports[4];
      for (unsigned n = 0; n < 8 && port.write_results.receive(r); ++n) {
        auto& p = lookup(h, r.tag / 32768);
        auto  j = r.tag % 32768;
        check(j % 32 / 8 == g && address(p, j) == r.address &&
                  p.io.image.c.at(index(p, j)) == r.value && !p.io.c_seen.test(j),
              "C write response");
        p.io.c_seen.set(j);
        ++p.io.c_ack;
        ++s.c_ack;
      }
      for (unsigned n = 0; n < 8 && port.read_results.receive(r); ++n) {
        auto& p   = lookup(h, r.tag / 32768);
        auto  j   = r.tag % 32768;
        auto& dst = gathers[(j / 32) % 8];
        check(j % 32 / 8 == g && address(p, j) == r.address && p.t.sequence == dst.seq &&
                  dst.start == j / 32 * 32 && !dst.valid.test(j % 32),
              "D read response");
        dst.valid.set(j % 32);
        dst.data[j % 32] = r.value;
      }
    }
  }

  bool advance(auto& h) {
    if (h.cfg.transport.mode == TransportMode::full)
      export_d(h);
    launch(h);
    return land(h);
  }
};
}
