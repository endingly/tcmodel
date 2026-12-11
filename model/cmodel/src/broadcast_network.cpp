#include <algorithm>
#include <stdexcept>
#include <tcmodel/cmodel/broadcast_network.hpp>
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
  BroadcastConfig                                       config;
  std::vector<Node>                                     nodes;
  std::uint64_t                                         cycle{};
  BroadcastStatistics                                   stats;
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> occupancy;
  sc_core::sc_vector<sc_core::sc_signal<bool>>          transfer;
  std::size_t build(std::size_t first, std::size_t count) {
    const auto id = nodes.size();
    nodes.push_back({first, count, {}, {}});
    if (count > 1) {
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
    occupancy.init(nodes.size());
    transfer.init(nodes.size());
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
    input->clear();
    for (auto& o : outputs)
      o->clear();
  } else {
    const auto               now = p.cycle++;
    std::vector<std::size_t> free(p.nodes.size());
    for (std::size_t i = 0; i < p.nodes.size(); ++i)
      free[i] = c.depth - p.nodes[i].queue.size();
    /// 只利用拍初空闲量；新加入的片段 due 至少为下一拍，不能穿透后续节点。
    for (std::size_t i = 0; i < p.nodes.size(); ++i) {
      auto& n = p.nodes[i];
      if (n.queue.empty() || n.queue.front().due > now)
        continue;
      const auto f     = n.queue.front().flit;
      bool       ready = true;
      if (n.children.empty()) {
        ready = outputs[n.first]->send(f);
        if (ready)
          ++p.stats.delivered;
      } else {
        for (auto child : n.children)
          if (p.targeted(f, p.nodes[child]) && !free[child])
            ready = false;
        if (ready)
          for (auto child : n.children)
            if (p.targeted(f, p.nodes[child])) {
              p.nodes[child].queue.push_back({f, now + c.latency});
              --free[child];
              ++p.stats.forwarded;
            }
      }
      if (ready) {
        n.queue.pop_front();
        p.transfer[i].write(true);
      } else
        ++p.stats.stalls;
    }
    if (free[0]) {
      OperandFlit f;
      if (input->receive(f)) {
        if (!f.count || f.count > c.width || f.offset >= f.batch.lanes ||
            f.count > f.batch.lanes - f.offset || !f.destinations ||
            (c.leaves < 64 && (f.destinations >> c.leaves) != 0))
          SC_REPORT_FATAL("tcmodel/BroadcastNetwork", "广播片段范围或目标掩码无效");
        p.nodes[0].queue.push_back({f, now + c.latency});
        ++p.stats.injected;
      }
    }
  }
  std::size_t total = 0;
  for (std::size_t i = 0; i < p.nodes.size(); ++i) {
    p.occupancy[i].write(p.nodes[i].queue.size());
    total += p.nodes[i].queue.size();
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
