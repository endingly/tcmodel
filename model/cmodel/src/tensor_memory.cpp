#include <deque>
#include <tcmodel/cmodel/tensor_memory.hpp>
namespace tcmodel {
void TensorMemoryConfig::validate() const {
  if ((arbitration != TmemArbitration::source &&
       (arbitration != TmemArbitration::direction || mode != BankPortMode::shared)) ||
      xor_shift > 4 || (mapping != TmemMapping::xor_lane && xor_shift != 2))
    throw std::invalid_argument("方向轮询仅适用于 1RW，列移位 0～4 仅用于 XOR 映射");
  if (mma_width > banks || banks < 16 || banks > 128 || !std::has_single_bit(banks) ||
      !read_latency || !write_latency || read_latency > UINT32_MAX || write_latency > UINT32_MAX ||
      !pending ||
      (mapping != TmemMapping::lane && mapping != TmemMapping::linear &&
       mapping != TmemMapping::xor_lane) ||
      (mode != BankPortMode::shared && mode != BankPortMode::separate))
    throw std::invalid_argument("TMEM bank、端口、地址映射或延迟非法");
}
std::size_t TensorMemoryConfig::bank(TmemAddress a) const {
  if (!banks || xor_shift > 4)
    throw std::invalid_argument("TMEM bank 数或列移位非法");
  const auto lane  = a.local_lane();
  const auto index = mapping == TmemMapping::linear ? lane * TmemGeometry::columns + a.column
                     : mapping == TmemMapping::lane ? lane + 32 * a.column
                                                    : lane ^ (a.column << xor_shift);
  return index % banks;
}
struct TensorMemoryPartition::Impl {
  struct Flight {
    MemoryResponse response;
    TmemAllocation h;
  };
  struct Source {
    std::vector<std::deque<MemoryRequest>> queue;
    std::deque<Flight>                     flight;
    std::size_t                            pending{};
    std::uint64_t                          last_blocked{no_cycle};
    bool                                   granted{};
    explicit Source(std::size_t n) : queue(n) {}
  };
  const std::size_t          id, mma_clients;
  std::vector<std::uint64_t> gap;

  TmemStorage&                      memory;
  TensorMemoryConfig                c;
  std::vector<Source>               sources;
  std::vector<std::size_t>          next;
  std::vector<unsigned>             prefer;  ///< 各共享 bank 下次优先方向，0 读 1 写。
  std::array<std::size_t, 2>        accept{}, respond{};
  std::size_t                       first_bank{};
  MemoryStatistics                  stats;
  std::uint64_t                     now{};
  sc_core::sc_signal<std::uint64_t> reads{"reads"}, writes{"writes"}, commits{"commits"},
      busy{"pending"};

  Impl(std::size_t index, TmemStorage& m, TensorMemoryConfig cfg, std::size_t count)
      : id(index),
        mma_clients(1),
        memory(m),
        c(cfg),
        next(2 * cfg.banks),
        prefer(cfg.arbitration == TmemArbitration::direction ? cfg.banks : 0) {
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
      s.pending      = 0;
      s.granted      = false;
      s.last_blocked = no_cycle;
    }
    now        = 0;
    accept     = {};
    respond    = {};
    first_bank = 0;
    std::fill(next.begin(), next.end(), 0);
    std::fill(prefer.begin(), prefer.end(), 0);
    stats = {};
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
  const auto width  = p.c.banks;
  const auto fabric = width;
  // 到期写只提交一次。确认端反压不延迟可见性，本拍读授权可观察新值。
  std::size_t commits = 0;
  for (std::size_t i = 1; i < p.sources.size(); i += 2)
    for (const auto& f : p.sources[i].flight) {
      const auto& r = f.response;
      if (r.cycle > now)
        break;
      if (r.cycle == now) {
        p.memory.write(f.h, TmemAddress::decode(static_cast<std::uint32_t>(r.address)), r.value);
        ++commits;
      }
    }
  p.commits = p.commits.read() + commits;
  // MMA 客户端的接入宽度独立于分区物理 bank 数，其他客户端可使用剩余带宽。
  std::array<std::size_t, 4> granted{};
  for (unsigned dir = 0; dir < 2; ++dir) {
    std::array<std::size_t, 2> responded{};
    auto&                      cursor = p.respond[dir];
    for (std::size_t n = 0; n < fabric; ++n) {
      bool sent = false;
      for (std::size_t k = 0; k < ports.size(); ++k) {
        auto  i = (cursor + k) % ports.size();
        auto& s = p.sources[2 * i + dir];
        if ((i < p.mma_clients && responded[i] >= p.c.width()) || s.flight.empty() ||
            s.flight.front().response.cycle > now)
          continue;
        auto& out      = dir ? ports[i].write_results : ports[i].read_results;
        auto  response = s.flight.front().response;
        if (i < p.mma_clients && dir && p.c.tag_ack)
          response.address = response.value = 0;
        if (!out.send(response)) {
          if (s.last_blocked != now) {
            s.last_blocked = now;
            ++p.stats.response_stalls;
            ++p.stats.client_response_stalls[i];
          }
          continue;
        }
        if (i < p.mma_clients)
          ++responded[i];
        s.flight.pop_front();
        --s.pending;
        cursor = (i + 1) % ports.size();
        sent   = true;
        break;
      }
      if (!sent)
        break;
    }
  }
  for (std::size_t offset = 0; offset < width; ++offset) {
    const auto b = (p.first_bank + offset) % width;
    // 共享端口轮询所有来源；独立读写各自只授权一次。
    const bool split = p.c.mode == BankPortMode::separate;
    for (unsigned dir = 0; dir <= (split ? 1u : 0u); ++dir) {
      auto& cursor = p.next[b * 2 + dir];
      for (std::size_t k = 0; k < p.sources.size(); ++k) {
        // 1RW 方向模式先试优先方向的所有客户端，再试另一个方向。
        // 只在授权成功后更新该方向的游标和下一次优先方向。
        auto i = (cursor + k) % p.sources.size();
        if (!p.prefer.empty()) {
          const auto d      = p.prefer[b] ^ (k / ports.size());
          const auto client = (p.next[2 * b + d] + k) % ports.size();
          i                 = 2 * client + d;
        }
        if ((i < 2 * p.mma_clients && granted[i] >= p.c.width()) || (split && i % 2 != dir))
          continue;
        auto& s = p.sources[i];
        auto& q = s.queue[b];
        if (q.empty())
          continue;
        // 按发生授权的 bank 端口计一次。排除 MMA 已用尽本拍接入配额的方向。
        // A client loses at most once per grant even if both directions were eligible.
        bool other = false;
        for (std::size_t client = 0; client < ports.size(); ++client) {
          if (client == i / 2)
            continue;
          for (auto j = 2 * client; j < 2 * client + 2; ++j) {
            if ((split && j % 2 != dir) || (j < 2 * p.mma_clients && granted[j] >= p.c.width()) ||
                p.sources[j].queue[b].empty())
              continue;
            ++p.stats.client_lost[client];
            other = true;
            break;
          }
        }
        if (other && ports.size() == 2)
          ++(i < 2 ? p.stats.peer_lost : p.stats.mma_lost);
        s.granted = true;
        auto r    = q.front();
        q.pop_front();
        const auto addr = TmemAddress::decode(static_cast<std::uint32_t>(r.address));
        if (i < 2 * p.mma_clients)
          ++granted[i];
        const bool write = i % 2;
        if (write) {
          ++p.stats.writes;
          ++p.stats.client_writes[i / 2];
        } else {
          ++p.stats.reads;
          ++p.stats.client_reads[i / 2];
          r.value = p.memory.read(r.allocation, addr);
        }
        s.flight.push_back(
            {{r.tag, r.address, r.value, now + (write ? p.c.write_latency : p.c.read_latency)},
             r.allocation});
        if (p.prefer.empty()) {
          cursor = (i + 1) % p.sources.size();
        } else {
          p.next[2 * b + i % 2] = (i / 2 + 1) % ports.size();
          p.prefer[b]           = write ? 0 : 1;
        }
        break;
      }
    }
  }
  if (p.c.width() < width)
    p.first_bank = (p.first_bank + 1) % width;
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
  for (unsigned dir = 0; dir < 2; ++dir) {
    std::array<std::size_t, 2> accepted{};
    auto&                      cursor = p.accept[dir];
    for (std::size_t n = 0; n < fabric; ++n) {
      bool got = false;
      for (std::size_t k = 0; k < ports.size(); ++k) {
        auto          i  = (cursor + k) % ports.size();
        auto&         s  = p.sources[2 * i + dir];
        auto&         in = dir ? ports[i].writes : ports[i].reads;
        MemoryRequest r;

        const auto limit = p.c.pending;
        if ((i < p.mma_clients && accepted[i] >= p.c.width()) || s.pending >= limit ||
            !in.receive(r))
          continue;
        if (r.address > UINT32_MAX)
          SC_REPORT_FATAL("tcmodel/TMEM", "地址过宽");
        const auto addr = TmemAddress::decode(static_cast<std::uint32_t>(r.address));
        if (addr.partition() != p.id)
          SC_REPORT_FATAL("tcmodel/TMEM", "访问了其他分区");

        p.memory.check(r.allocation, addr);
        s.queue[p.c.bank(addr)].push_back(r);
        if (i < p.mma_clients)
          ++accepted[i];
        ++s.pending;
        cursor = (i + 1) % ports.size();
        got    = true;
        break;
      }
      if (!got)
        break;
    }
  }
  std::size_t pending = 0;
  for (auto& s : p.sources)
    pending += s.pending;
  p.stats.pending_writes = 0;
  for (std::size_t i = 0; i < p.mma_clients; ++i)
    p.stats.pending_writes += p.sources[2 * i + 1].pending;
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
    : sc_module(n), partitions("partition") {
  c.validate();
  if (!mma_read_depth)
    throw std::invalid_argument("TMEM 返回容量无效");
  partitions.init(TmemGeometry::partitions, [&](const char* name, std::size_t i) {
    return new TensorMemoryPartition(name, i, memory_, c, clients, i == 0 ? mma_read_depth : 128);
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
