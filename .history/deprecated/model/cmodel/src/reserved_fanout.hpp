#pragma once
#include <algorithm>
#include <bit>
#include <optional>
#include <tcmodel/cmodel/cooperative_mma.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>

namespace tcmodel::detail {
// One fully multicast K16 root. The flight registers cannot stall. Reserve
// space for all readers before launch and release it after the last read.
class ReservedFanout final : public sc_core::sc_prim_channel {
  struct Reader final : ReceiveIf<OperandFlit> {
    ReservedFanout* owner{};
    unsigned        head{}, unread{};
    bool            consumed{};
    std::size_t available() const override { return consumed ? 0 : unread; }
    const OperandFlit& peek() const override {
      if (!available())
        throw std::logic_error("empty reserved multicast");
      return owner->slots[head];
    }
    bool receive(OperandFlit& value) override {
      if (!available())
        return false;
      value    = peek();
      consumed = true;
      return true;
    }
    void clear() override { owner->clear(); }
  };
  PipelineChannel<OperandFlit>&           input;
  OperandTreeStats&                       stats;
  std::vector<Reader>                     readers;
  std::vector<OperandFlit>                slots;
  std::vector<std::optional<OperandFlit>> flight;
  std::optional<OperandFlit>              launch;
  unsigned                                tail{};
  bool                                    clearing{};
  void clear() {
    clearing = true;
    request_update();
  }
  void update() override {
    if (clearing) {
      for (auto& r : readers) {
        r.unread = r.head = 0;
        r.consumed        = false;
      }
      for (auto& f : flight)
        f.reset();
      tail = 0;
      launch.reset();
      clearing = false;
      return;
    }
    const auto before    = live();
    unsigned   addresses = 0;
    for (auto& r : readers) {
      if (!r.consumed)
        continue;
      addresses |= 1U << r.head;
      r.head = (r.head + 1) % depth();
      --r.unread;
      r.consumed = false;
      ++stats.delivered;
      ++stats.retired[2];
    }
    const auto after = live();
    stats.land_releases += before - after;
    const unsigned distinct = std::popcount(addresses);
    if (distinct) {
      ++stats.land_reads[distinct - 1];
      stats.land_rw += flight.back().has_value();
    }
    if (flight.back()) {
      if (before == depth() || (addresses & (1U << tail)))
        throw std::logic_error("reserved multicast landing collision");
      slots[tail] = std::move(*flight.back());
      tail        = (tail + 1) % depth();
      for (auto& r : readers)
        ++r.unread;
      ++stats.retired[0];
      stats.enqueued[2] += readers.size();
    }
    for (auto i = flight.size() - 1; i; --i)
      flight[i] = std::move(flight[i - 1]);
    flight[0] = std::move(launch);
    launch.reset();
    const auto credit = live() + in_flight();
    if (credit > depth())
      throw std::logic_error("reserved multicast credit overflow");
    stats.land_credit = std::max<std::uint64_t>(stats.land_credit, credit);
  }
  unsigned depth() const { return static_cast<unsigned>(slots.size()); }

 public:
  ReservedFanout(PipelineChannel<OperandFlit>& root, OperandTreeStats& counters, unsigned leaves,
                 bool short_credit)
      : sc_prim_channel(sc_core::sc_gen_unique_name("reserved")),
        input(root),
        stats(counters),
        readers(leaves),
        slots((leaves == 2 ? 4 : 5) - unsigned(short_credit)),
        flight(leaves == 2 ? 2 : 3) {
    if (leaves != 2 && leaves != 4)
      throw std::invalid_argument("invalid multicast fanout");
    for (auto& r : readers)
      r.owner = this;
  }
  ReceiveIf<OperandFlit>& tap(unsigned i) { return readers.at(i); }
  unsigned in_flight() const {
    return static_cast<unsigned>(
        std::count_if(flight.begin(), flight.end(), [](auto& f) { return f.has_value(); }));
  }
  unsigned live() const {
    unsigned n = 0;
    for (auto& r : readers)
      n = std::max(n, r.unread);
    return n;
  }
  unsigned pending_reads() const {
    unsigned n = 0;
    for (auto& r : readers)
      n += r.unread;
    return n;
  }
  // Called by the cooperative clock process. Reader consumption on this edge
  // remains invisible until SystemC's update phase, irrespective of process order.
  void advance(bool reset) {
    if (reset) {
      input.clear();
      clear();
      return;
    }
    request_update();
    if (!input.available())
      return;
    if (live() + in_flight() == depth()) {
      ++stats.input_wait;
      ++stats.blocked[0];
      return;
    }
    auto& f = launch.emplace();
    if (!input.receive(f) || f.count != 16 || f.offset || f.batch.lanes != 16 ||
        f.destinations != (1U << readers.size()) - 1)
      throw std::logic_error("expected full K16 multicast");
    stats.land_credit = std::max<std::uint64_t>(stats.land_credit, live() + in_flight() + 1);
    ++stats.injected;
    ++stats.enqueued[0];
    stats.targets += readers.size();
  }
};
}
