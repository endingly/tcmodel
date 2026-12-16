#include <algorithm>
#include <bit>
#include <stdexcept>
#include <tcmodel/cmodel/broadcast_network.hpp>
#include "shared_leaf.hpp"
namespace tcmodel {
struct BroadcastNetwork::Impl {
  struct Flight {
    OperandFlit   flit;
    std::uint64_t due{};
  };
  struct Node {
    std::size_t              first{}, count{};
    std::vector<std::size_t> children;
    std::deque<Flight>       queue;
  };
  BroadcastConfig                   config;
  std::vector<detail::SharedLeaf>   pairs;
  std::optional<detail::SharedLeaf> branches;
  std::size_t size(const Node& n) const {
    if (branches && n.count == 2)
      return branches->unread(n.first / 2);
    if (!pairs.empty() && n.count == 1)
      return pairs[n.first / 2].unread(n.first % 2);
    return n.queue.size();
  }
  std::vector<Node>                                     nodes;
  std::uint64_t                                         cycle{};
  BroadcastStatistics                                   stats;
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> occupancy;
  sc_core::sc_vector<sc_core::sc_signal<bool>>          transfer;
  bool folded() const {
    return config.mode == BroadcastMode::folded || config.mode == BroadcastMode::compact ||
           config.mode == BroadcastMode::retimed;
  }
  bool refill() const {
    return config.mode == BroadcastMode::elastic || config.mode == BroadcastMode::fixed ||
           config.mode == BroadcastMode::compact || config.mode == BroadcastMode::retimed;
  }
  std::size_t level(std::size_t i) const { return !i ? 0 : nodes[i].count == 1 ? 2 : 1; }
  // Retiming keeps two registered stages on the last shared link before fan-out.
  bool paired(std::size_t i) const {
    return config.mode == BroadcastMode::retimed && nodes[i].children.empty();
  }
  std::size_t depth(std::size_t i) const {
    if (paired(i))
      return 2;
    return (refill() || config.mode == BroadcastMode::shallow) ? 1 : config.depth;
  }
  void enqueue(std::size_t i, const OperandFlit& f, std::uint64_t now) {
    nodes[i].queue.push_back({f, now + (paired(i) ? 2 : config.latency)});
    ++stats.enqueued[level(i)];
  }
  std::size_t build(std::size_t first, std::size_t count) {
    const auto id = nodes.size();
    nodes.push_back({first, count, {}, {}});
    if (count > (folded() ? 2U : 1U)) {
      const auto parts = std::min(count, config.fanout);
      for (std::size_t i = 0, start = first; i < parts; ++i) {
        const auto n     = count / parts + (i < count % parts ? 1 : 0);
        const auto child = build(start, n);
        nodes[id].children.push_back(child);
        start += n;
      }
    }
    return id;
  }
  explicit Impl(BroadcastConfig c)
      : config(c), occupancy("node_occupancy"), transfer("node_transfer") {
    build(0, c.leaves);
    if (c.mode == BroadcastMode::shared_leaf || c.mode == BroadcastMode::direct_leaf ||
        c.mode == BroadcastMode::shared_tree)
      pairs.resize(c.leaves / 2, detail::SharedLeaf(c.mode != BroadcastMode::shared_leaf));
    if (c.mode == BroadcastMode::shared_tree && c.leaves == 4)
      branches.emplace(true);
    occupancy.init(nodes.size());
    transfer.init(nodes.size());
  }
  static void commit_pair(detail::SharedLeaf& pair, const OperandFlit* push,
                          std::array<bool, 2> pop, SharedLeafStats& s) {
    const auto                    before = pair.occupied();
    const std::array<unsigned, 2> count{pair.unread(0), pair.unread(1)};
    if (pop[0] && pop[1]) {
      if (pair.index(0) == pair.index(1))
        ++s.same;
      else
        ++s.different;
    } else if (pop[0] || pop[1])
      ++s.single;
    s.read_write += push && (pop[0] || pop[1]);
    s.writes += push != nullptr;
    pair.advance(push, pop);
    s.releases += before + (push != nullptr) - pair.occupied();
    for (unsigned j = 0; j < 2; ++j) {
      const auto diff = count[j] ^ pair.unread(j);
      s.full_flips += diff >> 1;
      s.parity_flips += diff & 1;
      s.head_flips += pop[j];
    }
  }
  // Both readers observe their old heads. The offer may originate from
  // either a conventional FIFO or one of the two shared branch readers.
  bool advance_leaves(std::size_t i, const OperandFlit* offer, BroadcastNetwork& tree) {
    auto&      n    = nodes[i];
    auto&      pair = pairs[n.first / 2];
    const bool push = offer && pair.writable();
    if (offer && !push) {
      ++stats.pair_wait;
      stats.pair_split += (pair.unread(0) == 2) != (pair.unread(1) == 2);
      ++stats.stalls;
      ++stats.blocked[level(i)];
    }
    std::array<bool, 2> pop{};
    for (unsigned j = 0; j < 2; ++j) {
      if (!pair.unread(j))
        continue;
      pop[j] = tree.outputs[n.first + j]->send(pair.front(j));
      if (pop[j]) {
        ++stats.delivered;
        ++stats.retired[2];
        transfer[n.children[j]].write(true);
      } else {
        ++stats.stalls;
        ++stats.blocked[2];
      }
    }
    commit_pair(pair, push ? offer : nullptr, pop, stats.shared);
    if (push)
      forward_pair(i, 2);
    return push;
  }
  void forward_pair(std::size_t i, unsigned destination) {
    ++stats.retired[level(i)];
    stats.enqueued[destination] += 2;
    stats.forwarded += 2;
    transfer[i].write(true);
  }
  void advance_pair(std::size_t i, std::uint64_t now, BroadcastNetwork& tree) {
    auto&              n = nodes[i];
    const OperandFlit* offer =
        (!n.queue.empty() && n.queue.front().due <= now) ? &n.queue.front().flit : nullptr;
    if (!branches) {
      if (advance_leaves(i, offer, tree))
        n.queue.pop_front();
      return;
    }
    // Capture root credit before either branch reader progresses. A leaf
    // consumes only the old branch head, never this edge's root offer.
    const bool          push = offer && branches->writable();
    std::array<bool, 2> pop{};
    for (unsigned j = 0; j < 2; ++j) {
      auto* old = branches->unread(j) ? &branches->front(j) : nullptr;
      pop[j]    = advance_leaves(n.children[j], old, tree);
    }
    commit_pair(*branches, push ? offer : nullptr, pop, stats.branches);
    if (push) {
      forward_pair(i, 1);
      n.queue.pop_front();
    } else if (offer) {
      ++stats.stalls;
      ++stats.blocked[0];
    }
  }
  bool targeted(const OperandFlit& f, const Node& n) const {
    for (std::size_t i = n.first; i < n.first + n.count; ++i)
      if (f.destinations & (std::uint64_t{1} << i))
        return true;
    return false;
  }
};
BroadcastNetwork::BroadcastNetwork(sc_core::sc_module_name n, BroadcastConfig c)
    : sc_module(n), outputs("outputs", c.leaves) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
BroadcastNetwork::~BroadcastNetwork() = default;
BroadcastStatistics BroadcastNetwork::statistics() const {
  return impl_->stats;
}
std::size_t BroadcastNetwork::node_count() const {
  return impl_->nodes.size();
}
std::array<std::uint64_t, 3> BroadcastNetwork::occupancy() const {
  std::array<std::uint64_t, 3> used{};
  for (std::size_t i = 0; i < impl_->nodes.size(); ++i)
    used[impl_->level(i)] += impl_->occupancy[i].read();
  return used;
}
std::uint64_t BroadcastNetwork::physical_leaves() const {
  auto& p = *impl_;
  if (p.pairs.empty())
    return occupancy()[2];
  std::uint64_t result = 0;
  for (const auto& n : p.nodes)
    if (n.count == 2)
      result += std::max(p.occupancy[n.children[0]].read(), p.occupancy[n.children[1]].read());
  return result;
}
std::uint64_t BroadcastNetwork::physical_branches() const {
  auto& p = *impl_;
  if (!p.branches)
    return occupancy()[1];
  const auto& children = p.nodes.front().children;
  return std::max(p.occupancy[children[0]].read(), p.occupancy[children[1]].read());
}
void BroadcastNetwork::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  for (auto& t : p.transfer)
    t.write(false);
  if (reset.read()) {
    p.cycle = 0;
    p.stats = {};
    for (auto& n : p.nodes)
      n.queue.clear();
    for (auto& pair : p.pairs)
      pair.reset();
    if (p.branches)
      p.branches->reset();
    input->clear();
    for (auto& o : outputs)
      o->clear();
  } else {
    const auto               now = p.cycle++;
    std::vector<std::size_t> free(p.nodes.size());
    for (std::size_t i = 0; i < p.nodes.size(); ++i)
      free[i] = p.depth(i) - p.size(p.nodes[i]);
    // Fixed registers share one enable per tree. No sibling may advance during a freeze.
    bool frozen = false;
    if (c.mode == BroadcastMode::fixed) {
      for (const auto& n : p.nodes)
        if (n.children.empty() && !n.queue.empty() && !outputs[n.first]->free())
          frozen = true;
      p.stats.freezes += frozen;
    }
    // A reverse walk propagates only internal ready. Due dates prevent data bypass.
    // External channels always use their registered, beginning-of-cycle credit.
    for (std::size_t step = 0; step < p.nodes.size(); ++step) {
      const auto i = p.refill() ? p.nodes.size() - 1 - step : step;
      auto&      n = p.nodes[i];
      if (p.branches && i)
        continue;  // root handles the complete two-level multicast
      if (p.branches || (!p.pairs.empty() && n.count == 2)) {
        p.advance_pair(i, now, *this);
        continue;
      }
      if (n.queue.empty() || n.queue.front().due > now)
        continue;
      const auto f     = n.queue.front().flit;
      bool       ready = !frozen;
      // Observe the same logical two-way fork before and after removing the leaf FIFOs.
      // A split opportunity counts once even when a global freeze also prevents issue.
      if (n.count == 2 && ((f.destinations >> n.first) & 3) == 3) {
        auto credit = [&](unsigned j) {
          return n.children.empty() ? outputs[n.first + j]->free() != 0 : free[n.children[j]] != 0;
        };
        const bool left = credit(0), right = credit(1);
        p.stats.pair_wait += !left || !right;
        p.stats.pair_split += left != right;
      }
      if (n.children.empty()) {
        // A folded fork must reserve every targeted DP link before sending any copy.
        for (std::size_t j = n.first; j < n.first + n.count; ++j)
          if ((f.destinations & (std::uint64_t{1} << j)) && !outputs[j]->free())
            ready = false;
        if (ready)
          for (std::size_t j = n.first; j < n.first + n.count; ++j)
            if (f.destinations & (std::uint64_t{1} << j)) {
              if (!outputs[j]->send(f))
                SC_REPORT_FATAL("tcmodel/BroadcastNetwork", "lost reserved output");
              ++p.stats.delivered;
            }
      } else {
        for (auto child : n.children)
          if (p.targeted(f, p.nodes[child]) && !free[child])
            ready = false;
        if (ready)
          for (auto child : n.children)
            if (p.targeted(f, p.nodes[child])) {
              p.enqueue(child, f, now);
              --free[child];
              ++p.stats.forwarded;
            }
      }
      if (ready) {
        n.queue.pop_front();
        ++p.stats.retired[p.level(i)];
        if (p.refill())
          ++free[i];
        p.transfer[i].write(true);
      } else {
        ++p.stats.stalls;
        ++p.stats.blocked[p.level(i)];
      }
    }
    if (!frozen && free[0]) {
      OperandFlit f;
      if (input->receive(f)) {
        if (!f.count || f.count > c.width || f.offset >= f.batch.lanes ||
            f.count > f.batch.lanes - f.offset || !f.destinations ||
            (c.leaves < 64 && (f.destinations >> c.leaves) != 0))
          SC_REPORT_FATAL("tcmodel/BroadcastNetwork", "广播片段范围或目标掩码无效");
        if (!p.pairs.empty() && f.destinations != ((std::uint64_t{1} << c.leaves) - 1))
          SC_REPORT_FATAL("tcmodel/BroadcastNetwork", "shared leaves require full multicast");
        p.enqueue(0, f, now);
        p.stats.targets += std::popcount(f.destinations);
        ++p.stats.injected;
      }
    } else if (input->available())
      ++p.stats.input_wait;
  }
  std::size_t total = 0;
  for (std::size_t i = 0; i < p.nodes.size(); ++i) {
    const auto used = p.size(p.nodes[i]);
    p.occupancy[i].write(used);
    total += used;
  }
  p.stats.peak_occupancy = std::max(p.stats.peak_occupancy, total);
}
void BroadcastNetwork::trace(sc_core::sc_trace_file* f) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  for (std::size_t i = 0; i < impl_->nodes.size(); ++i) {
    const auto root = std::string(name()) + ".node" + std::to_string(i);
    sc_core::sc_trace(f, impl_->occupancy[i], root + ".occupancy");
    sc_core::sc_trace(f, impl_->transfer[i], root + ".transfer");
  }
}
}
