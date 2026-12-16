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
    bool           local{};
  };
  struct Source {
    std::vector<std::deque<MemoryRequest>> queue;
    std::deque<Flight>                     flight;
    std::size_t                            pending{};
    std::uint64_t                          last_blocked{no_cycle};
    bool                                   granted{};
    explicit Source(std::size_t n) : queue(n) {}
  };
  struct PrivateWord {
    TmemAllocation lease{};
    std::uint64_t  step{};
    std::size_t    address{};
    Fp32Bits       data{};
    bool           valid{};
  };
  struct PrivateBank {
    std::array<std::deque<MemoryRequest>, 4> queue;
    unsigned                                 cursor{};
  };
  std::vector<PrivateWord>                  local;
  std::vector<PrivateBank>                  banks;
  std::size_t                               words{}, extra{};
  bool                                      ideal{};
  std::function<void(const MemoryRequest&)> observe;
  const std::size_t                         id, mma_clients;
  const bool                                cooperative;
  std::vector<std::uint64_t>                gap;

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
  Impl(std::size_t index, TmemStorage& m, TensorMemoryConfig cfg, std::size_t count, bool dual,
       bool coop)
      : id(index),
        mma_clients(dual ? 2 : 1),
        cooperative(coop),
        memory(m),
        c(cfg),
        next(2 * cfg.banks),
        prefer(cfg.arbitration == TmemArbitration::direction ? cfg.banks : 0) {
    if (index >= 4 || !count || (coop && !dual) ||
        (dual && count != 2 && count != 3 && !(coop && (count == 4 || count == 5))))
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
    for (auto& b : banks)
      b = {};
    std::fill(local.begin(), local.end(), PrivateWord{});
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
                                             std::size_t clients, std::size_t mma_read_depth,
                                             std::size_t mma_depth, bool dual_mma, bool cooperative)
    : sc_module(n), ports("port") {
  ports.init(clients, [&](const char* name, std::size_t i) {
    if (cooperative && i >= 3)
      return new TmemPort(name, 16, 16);
    return (i == 0 || (dual_mma && i == 1)) ? new TmemPort(name, mma_read_depth, mma_depth)
                                            : new TmemPort(name);
  });
  c.validate();
  impl_ = std::make_unique<Impl>(index, mem, c, clients, dual_mma, cooperative);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
TensorMemoryPartition::~TensorMemoryPartition() = default;
void TensorMemoryPartition::study(std::size_t words, std::size_t planes, std::size_t extra,
                                  bool ideal, std::function<void(const MemoryRequest&)> observe) {
  auto& p = *impl_;
  if (sc_core::sc_is_running() || !p.cooperative || (words == 0) != (planes == 0) || planes > 2 ||
      words > 8192 || words % 256 || (extra && words) || (ideal && (words || extra)))
    throw std::invalid_argument("invalid TMEM experiment");
  p.ideal   = ideal;
  p.extra   = extra;
  p.words   = words;
  p.observe = std::move(observe);
  p.local.resize(words * planes);
  p.banks.resize(p.c.banks * planes);
}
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
  const auto fabric = p.ideal ? width * ports.size() : width;
  // 到期写只提交一次。确认端反压不延迟可见性，本拍读授权可观察新值。
  std::size_t commits = 0;
  for (std::size_t i = 1; i < p.sources.size(); i += 2)
    for (const auto& f : p.sources[i].flight) {
      const auto& r = f.response;
      if (r.cycle > now)
        break;
      if (r.cycle == now && !f.local) {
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
  // The ideal control removes bank conflicts and the common fabric limit,
  // preserving the same registered request/response and per-MMA link widths.
  if (p.ideal) {
    for (std::size_t i = 0; i < p.sources.size(); ++i) {
      auto&      s     = p.sources[i];
      auto&      q     = s.queue[0];
      const bool write = i % 2;
      const auto n     = i < 2 * p.mma_clients ? p.c.width() : width;
      for (std::size_t j = 0; j < n && !q.empty(); ++j) {
        auto r = q.front();
        q.pop_front();
        s.granted = true;
        if (write) {
          ++p.stats.writes;
          ++p.stats.client_writes[i / 2];
        } else {
          ++p.stats.reads;
          ++p.stats.client_reads[i / 2];
          r.value = p.memory.read(r.allocation,
                                  TmemAddress::decode(static_cast<std::uint32_t>(r.address)));
        }
        s.flight.push_back(
            {{r.tag, r.address, r.value, now + (write ? p.c.write_latency : p.c.read_latency)},
             r.allocation});
      }
    }
  }
  for (std::size_t offset = 0; !p.ideal && offset < width; ++offset) {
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
  // Private grants use the remaining client quota. The local data is reserved
  // at grant, but a dependent panel cannot issue until all timed acks return.
  for (std::size_t n = 0; n < p.banks.size(); ++n) {
    auto&      bank  = p.banks[(n + p.first_bank) % p.banks.size()];
    bool       used  = false;
    const auto start = bank.cursor;
    for (unsigned j = 0; j < 4; ++j) {
      const auto i = (start + j) % 4;
      auto&      q = bank.queue[i];
      if (q.empty())
        continue;
      if (used || granted[i] >= p.c.width()) {
        p.stats.local_conflicts += q.size();
        continue;
      }
      auto r = q.front();
      q.pop_front();
      p.stats.local_conflicts += q.size();
      used = true;
      ++granted[i];
      bank.cursor      = (i + 1) % 4;
      auto& s          = p.sources[i];
      s.granted        = true;
      auto&      word  = p.local.at(r.private_word);
      const bool write = i % 2;
      if (write) {
        if (word.valid)
          SC_REPORT_FATAL("tcmodel/TMEM", "private overwrite before consumption");
        word = {r.allocation, r.step, r.address, r.value, true};
        ++p.stats.local_writes;
        ++p.stats.local_live;
        p.stats.local_peak = std::max(p.stats.local_live, p.stats.local_peak);
      } else {
        if (!word.valid || word.lease != r.allocation || word.step + 1 != r.step ||
            word.address != r.address)
          SC_REPORT_FATAL("tcmodel/TMEM", "stale private operand");
        r.value    = word.data;
        word.valid = false;
        ++p.stats.local_reads;
        --p.stats.local_live;
      }
      s.flight.push_back(
          {{r.tag, r.address, r.value, now + (write ? p.c.write_latency : p.c.read_latency)},
           r.allocation,
           true});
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
        // A's ingress and return FIFOs have 16 entries per direction.
        // Bound the separate candidate + flight pool as well.
        const auto limit = p.cooperative && i >= 3
                               ? std::min<std::size_t>(16, p.c.pending)
                               : p.c.pending + (dir && i < p.mma_clients ? p.extra : 0);
        if ((i < p.mma_clients && accepted[i] >= p.c.width()) || s.pending >= limit ||
            !in.receive(r))
          continue;
        if (r.address > UINT32_MAX)
          SC_REPORT_FATAL("tcmodel/TMEM", "地址过宽");
        const auto addr = TmemAddress::decode(static_cast<std::uint32_t>(r.address));
        if (addr.partition() != p.id)
          SC_REPORT_FATAL("tcmodel/TMEM", "访问了其他分区");
        const auto expected = p.cooperative && (i < 2 || i == 4) ? 0 : i;
        if (p.mma_clients == 2 && (r.allocation.owner & (ports.size() >= 3 ? 3u : 1u)) != expected)
          SC_REPORT_FATAL("tcmodel/TMEM", "错误的 MMA 客户端凭据");
        p.memory.check(r.allocation, addr);
        if (i < p.mma_clients && dir && p.observe)
          p.observe(r);
        if (r.private_word != UINT32_MAX) {
          if (i >= p.mma_clients || r.private_word >= p.local.size())
            SC_REPORT_FATAL("tcmodel/TMEM", "invalid private address");
          const auto plane = r.private_word / p.words;
          p.banks[plane * width + p.c.bank(addr)].queue[2 * i + dir].push_back(r);
        } else
          s.queue[p.ideal ? 0 : p.c.bank(addr)].push_back(r);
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
                           std::size_t mma_read_depth, bool stripe_mma, bool dual_mma,
                           bool cooperative)
    : sc_module(n), partitions("partition") {
  c.validate();
  if (cooperative && !dual_mma)
    throw std::invalid_argument("协作模式需要两个 MMA 端口");
  if (dual_mma && (!stripe_mma || (clients != 2 && clients != 3 &&
                                   !(cooperative && (clients == 4 || clients == 5)))))
    throw std::invalid_argument("双 MMA 需要两个四分区端口");
  if (stripe_mma && (!mma_read_depth || mma_read_depth % TmemGeometry::partitions))
    throw std::invalid_argument("TMEM MMA 返回容量必须可均分");
  partitions.init(TmemGeometry::partitions, [&](const char* name, std::size_t i) {
    if (stripe_mma)
      return new TensorMemoryPartition(name, i, memory_, c, clients,
                                       mma_read_depth / TmemGeometry::partitions,
                                       128 / TmemGeometry::partitions, dual_mma, cooperative);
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
