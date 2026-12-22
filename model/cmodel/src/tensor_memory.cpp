#include <deque>
#include <tcmodel/cmodel/tensor_memory.hpp>
namespace tcmodel {
void TensorMemoryConfig::validate() const {
  if (*this != blackwell() && *this != single_pipeline())
    throw std::invalid_argument("非法 TMEM 服务配置");
}
std::size_t TensorMemoryConfig::bank(TmemAddress a) const {
  const auto lane = a.local_lane();
  if (service == TmemService::pair64)
    return (lane ^ ((a.column >> 1) << 2)) & 31;
  return ((a.column & 1) << 5) | ((lane ^ (a.column << 2)) & 31);
}
struct TensorMemoryPartition::Impl {
  struct Flight {
    MemoryResponse response;
    TmemAllocation h;
    // 写列对的首项记本次合并的逻辑字数。读和普通 32 位写不使用。
    unsigned pair_count{};
  };
  struct Source {
    std::vector<std::deque<MemoryRequest>> queue;
    std::deque<Flight>                     flight;
    std::size_t                            pending{};
    bool                                   granted{};
    explicit Source(std::size_t n) : queue(n) {}
  };
  const std::size_t          id;
  std::vector<std::uint64_t> gap;

  TmemStorage&             memory;
  TensorMemoryConfig       c;
  std::vector<Source>      sources;
  std::array<unsigned, 32> next{};  // 共享写口逐 bank 轮询
  MemoryStatistics         stats;
  TmemPairStats            pair_stats;
  void grant_pairs(std::uint64_t now);
  std::size_t commit(std::uint64_t now);
  std::uint64_t                     now{};
  sc_core::sc_signal<std::uint64_t> reads{"reads"}, writes{"writes"}, commits{"commits"},
      busy{"pending"};

  Impl(std::size_t index, TmemStorage& m, TensorMemoryConfig cfg, std::size_t count)
      : id(index), memory(m), c(cfg) {
    if (index >= TmemGeometry::partitions || !count || count > SIZE_MAX / 2)
      throw std::invalid_argument("非法 TMEM 分区或客户端数");
    for (std::size_t i = 0; i < 2 * count; ++i)
      sources.emplace_back(c.banks);
    clear();
  }
  void clear() {
    for (auto& s : sources) {
      for (auto& q : s.queue)
        q.clear();
      s.flight.clear();
      s.pending = 0;
      s.granted = false;
    }
    now = 0;
    next.fill(0);
    stats      = {};
    pair_stats = {};
    gap.assign(sources.size() / 2, 0);
    stats.client_lost.resize(gap.size());
    stats.client_max_gap.resize(sources.size() / 2);
    stats.client_response_stalls.resize(sources.size() / 2);
    stats.client_wait.resize(sources.size() / 2);
    stats.client_reads.resize(sources.size() / 2);
    stats.client_writes.resize(sources.size() / 2);
  }
};
TensorMemoryPartition::TensorMemoryPartition(sc_core::sc_module_name n, std::size_t index,
                                             TmemStorage& mem, TensorMemoryConfig c,
                                             std::size_t clients, std::size_t mma_read_depth)
    : sc_module(n), ports("port") {
  c.validate();
  if (mma_read_depth < 2 * c.mma_width)
    throw std::invalid_argument("TMEM 预约返回通道不足两拍");
  if (clients > 2 || (c.service == TmemService::single && clients != 1))
    throw std::invalid_argument("TMEM 客户端数量与配置不符");
  impl_ = std::make_unique<Impl>(index, mem, c, clients);
  ports.init(clients, [&](const char* name, std::size_t i) {
    return new TmemPort(name, i ? 128 : mma_read_depth);
  });
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
TensorMemoryPartition::~TensorMemoryPartition() = default;
MemoryStatistics TensorMemoryPartition::statistics() const {
  return impl_->stats;
}
TmemPairStats TensorMemoryPartition::pair_statistics() const {
  return impl_->pair_stats;
}
std::size_t TensorMemoryPartition::index() const {
  return impl_->id;
}
bool TensorMemoryPartition::idle() const {
  for (auto& s : impl_->sources)
    if (s.pending)
      return false;
  for (const auto& p : ports)
    if (p.reads.free() != p.reads.capacity() || p.writes.free() != p.writes.capacity() ||
        p.read_results.free() != p.read_results.capacity() ||
        p.write_results.free() != p.write_results.capacity())
      return false;
  return true;
}
// 双读、逐 bank 共享一写。bank 队头只看前两项，不跨重复半字合并。
void TensorMemoryPartition::Impl::grant_pairs(std::uint64_t now) {
  auto issue = [&](unsigned bank, unsigned src) {
    auto& s = sources[src];
    auto& q = s.queue[bank];
    if (q.empty())
      return;
    const bool     write  = src % 2;
    const unsigned client = src / 2;
    const auto&    head   = q.front();
    const unsigned count =
        q.size() > 1 && q[1].allocation == head.allocation && q[1].address == (head.address ^ 1u)
            ? 2
            : 1;
    auto& full    = write ? pair_stats.writes : pair_stats.reads;
    auto& partial = write ? pair_stats.partial_writes : pair_stats.partial_reads;
    ++full[client];
    partial[client] += count == 1;
    const auto even = TmemAddress::decode(static_cast<std::uint32_t>(head.address) & ~1u);
    const auto data = write ? 0 : memory.read_pair(head.allocation, even);
    s.granted       = true;
    for (unsigned j = 0; j < count; ++j) {
      auto r = q.front();
      q.pop_front();
      if (!write)
        r.value = static_cast<std::uint32_t>(data >> (32 * (r.address & 1)));
      s.flight.push_back(
          {{r.tag, r.address, r.value, now + (write ? c.write_latency : c.read_latency)},
           r.allocation,
           write && j == 0 ? count : 0});
    }
    (write ? stats.writes : stats.reads) += count;
    (write ? stats.client_writes : stats.client_reads)[client] += count;
  };
  for (unsigned b = 0; b < c.banks; ++b) {
    issue(b, 0);
    if (sources.size() == 2) {
      issue(b, 1);
      continue;
    }
    issue(b, 2);
    auto& a = sources[1].queue[b];
    auto& w = sources[3].queue[b];
    if (!a.empty() && !w.empty()) {
      const bool collision = (a.front().address >> 1) == (w.front().address >> 1);
      auto&      turn      = next[b];
      issue(b, turn ? 3 : 1);
      turn ^= 1;
      pair_stats.write_collisions += collision;
      ++stats.client_lost[turn];
      ++(turn ? stats.peer_lost : stats.mma_lost);
    } else {
      issue(b, 1);
      issue(b, 3);
    }
  }
}
// 先提交到期物理写，再进行本沿读授权。停收的确认仍留在 flight，不重复提交。
std::size_t TensorMemoryPartition::Impl::commit(std::uint64_t now) {
  std::size_t commits = 0;
  for (std::size_t i = 1; i < sources.size(); i += 2) {
    const auto& q = sources[i].flight;
    for (std::size_t j = 0; j < q.size(); ++j) {
      const auto& f = q[j];
      const auto& r = f.response;
      if (r.cycle > now)
        break;
      if (r.cycle < now)
        continue;
      auto a = TmemAddress::decode(static_cast<std::uint32_t>(r.address));
      if (c.service != TmemService::pair64) {
        memory.write(f.h, a, r.value);
        ++commits;
        continue;
      }
      if (!f.pair_count)
        throw std::logic_error("TMEM 列对缺失首项");
      unsigned      mask = 0;
      std::uint64_t data = 0;
      for (unsigned k = 0; k < f.pair_count; ++k) {
        const auto& half = q.at(j + k).response;
        const auto  bit  = half.address & 1;
        mask |= 1u << bit;
        data |= std::uint64_t{half.value} << (32 * bit);
      }
      a.column &= ~std::size_t{1};
      memory.write_pair(f.h, a, data, mask);
      commits += f.pair_count;
      j += f.pair_count - 1;
    }
  }
  return commits;
}
void TensorMemoryPartition::tick() {
  auto& p = *impl_;
  if (reset.read()) {
    p.clear();

    for (auto& a : ports) {
      a.reads.clear();
      a.writes.clear();
      a.read_results.clear();
      a.write_results.clear();
    }
    p.reads   = 0;
    p.writes  = 0;
    p.commits = 0;
    p.busy    = 0;
    return;
  }
  auto now = p.now++;
  if (idle())
    return;
  const bool paired = p.c.service == TmemService::pair64;
  const auto width  = p.c.mma_width;
  p.commits         = p.commits.read() + p.commit(now);
  // 两个客户端的方向通道相互独立，各自受有限入口和返回带宽约束。
  for (std::size_t i = 0; i < p.sources.size(); ++i) {
    auto& s    = p.sources[i];
    auto& port = ports[i / 2];
    auto& out  = i % 2 ? port.write_results : port.read_results;
    for (unsigned n = 0; n < width && !s.flight.empty(); ++n) {
      auto result = s.flight.front().response;
      if (result.cycle > now)
        break;
      if (i == 1)
        result.address = result.value = 0;
      if (!out.send(result)) {
        if (paired && i % 2 == 0)
          ++p.pair_stats.read_response_stalls[i / 2];
        ++p.stats.response_stalls;
        ++p.stats.client_response_stalls[i / 2];
        break;
      }
      s.flight.pop_front();
      --s.pending;
    }
  }
  if (paired)
    p.grant_pairs(now);
  else {
    // 单流水的独立两拍 1R1W 对照。每个 bank 各方向每拍至多处理一个字。
    for (unsigned dir = 0; dir < 2; ++dir) {
      auto&    s       = p.sources[dir];
      unsigned granted = 0;
      for (auto& q : s.queue) {
        if (q.empty())
          continue;
        auto r = q.front();
        q.pop_front();
        s.granted = true;
        if (dir) {
          ++p.stats.writes;
          ++p.stats.client_writes[0];
        } else {
          ++p.stats.reads;
          ++p.stats.client_reads[0];
          r.value = p.memory.read(r.allocation,
                                  TmemAddress::decode(static_cast<std::uint32_t>(r.address)));
        }
        s.flight.push_back(
            {{r.tag, r.address, r.value, now + (dir ? p.c.write_latency : p.c.read_latency)},
             r.allocation});
        if (++granted == width)
          break;
      }
    }
  }
  for (std::size_t i = 0; i < p.sources.size(); ++i) {
    const auto& s    = p.sources[i];
    const auto  wait = s.pending - s.flight.size();
    p.stats.bank_conflicts += wait;
    p.stats.client_wait[i / 2] += wait;
  }
  for (std::size_t i = 0; i < ports.size(); ++i) {
    auto& r = p.sources[2 * i];
    auto& w = p.sources[2 * i + 1];
    if (r.granted || w.granted || (r.pending == r.flight.size() && w.pending == w.flight.size()))
      p.gap[i] = 0;
    else
      p.stats.client_max_gap[i] = std::max(p.stats.client_max_gap[i], ++p.gap[i]);
    r.granted = w.granted = false;
  }
  // 本沿进入候选队列，最早下一沿参与仲裁。
  for (std::size_t i = 0; i < p.sources.size(); ++i) {
    auto&         s    = p.sources[i];
    auto&         port = ports[i / 2];
    auto&         in   = i % 2 ? port.writes : port.reads;
    MemoryRequest r;
    for (unsigned n = 0; n < width && s.pending < p.c.pending && in.receive(r); ++n) {
      if (r.address > UINT32_MAX)
        SC_REPORT_FATAL("tcmodel/TMEM", "地址过宽");
      const auto addr = TmemAddress::decode(static_cast<std::uint32_t>(r.address));
      if (addr.partition() != p.id)
        SC_REPORT_FATAL("tcmodel/TMEM", "访问了其他分区");
      p.memory.check(r.allocation, addr);
      s.queue[p.c.bank(addr)].push_back(r);
      ++s.pending;
    }
    if (paired && i % 2 == 0) {
      auto& peak = p.pair_stats.peak_read_pending[i / 2];
      peak = std::max<std::size_t>(peak, s.pending);
    }
  }
  std::size_t pending = 0;
  for (auto& s : p.sources)
    pending += s.pending;
  p.stats.pending_writes      = p.sources[1].pending;
  p.stats.peak_pending_writes = std::max(p.stats.pending_writes, p.stats.peak_pending_writes);
  p.stats.peak_pending        = std::max(p.stats.peak_pending, pending);
  p.busy                      = pending;
  p.reads                     = p.stats.reads;
  p.writes                    = p.stats.writes;
}
void TensorMemoryPartition::trace(sc_core::sc_trace_file* file) const {
  const std::string root = name();
  auto&             p    = *impl_;
  sc_core::sc_trace(file, p.reads, root + ".reads");
  sc_core::sc_trace(file, p.writes, root + ".writes");
  sc_core::sc_trace(file, p.commits, root + ".commits");
  sc_core::sc_trace(file, p.busy, root + ".pending");
}
TensorMemory::TensorMemory(sc_core::sc_module_name n, TensorMemoryConfig c, std::size_t clients,
                           std::size_t mma_read_depth)
    : sc_module(n), config_(c), partitions("partition") {
  c.validate();
  if (!mma_read_depth)
    throw std::invalid_argument("TMEM 返回容量无效");
  partitions.init(TmemGeometry::partitions, [&](const char* name, std::size_t i) {
    return new TensorMemoryPartition(name, i, memory_, c, clients, mma_read_depth);
  });
  for (auto& part : partitions) {
    part.clk(clk);
    part.reset(reset);
  }
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
void TensorMemory::tick() {
  if (reset.read()) {
    memory_.reset();
    peak_ = 0;
  }
}
bool TensorMemory::available() const {
  return memory_.allocator.fits(32);
}
TmemAllocation TensorMemory::reserve(std::uint64_t owner) {
  return allocate(32, owner);
}
TmemAllocation TensorMemory::allocate(std::size_t n, std::uint64_t owner, bool half) {
  auto h = memory_.allocator.allocate(n, owner, half);
  peak_  = std::max(peak_, allocated_bytes());
  return h;
}
void TensorMemory::release(TmemAllocation h) {
  memory_.allocator.release(h);
}
std::size_t TensorMemory::allocated_bytes() const {
  return memory_.allocator.used_bytes();
}
void TensorMemory::initialize(TmemAllocation h, TmemLayout l, std::span<const Fp32Bits> data) {
  memory_.store(h, l, data);
}
void TensorMemory::trace(sc_core::sc_trace_file* f) const {
  for (auto& p : partitions)
    p.trace(f);
}
}
