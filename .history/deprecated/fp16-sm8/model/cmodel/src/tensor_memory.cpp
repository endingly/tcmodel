#include <deque>
#include <tcmodel/cmodel/tensor_memory.hpp>
namespace tcmodel {
TensorMemoryConfig TensorMemoryConfig::blackwell() {
  TensorMemoryConfig c;
  c.banks       = 64;
  c.mapping     = TmemMapping::column_pair;
  c.pending     = 192;
  c.arbitration = TmemArbitration::mma_read_first;
  return c;
}
TensorMemoryConfig TensorMemoryConfig::pair64() {
  return pair64(2, 2);
}
TensorMemoryConfig TensorMemoryConfig::pair64(unsigned read_cycles, unsigned write_cycles) {
  auto c          = blackwell();
  c.banks         = 32;
  c.mma_width     = 64;
  c.mapping       = TmemMapping::packed_pair;
  c.arbitration   = TmemArbitration::dedicated;
  c.service       = TmemService::pair64;
  c.read_latency  = read_cycles;
  c.write_latency = write_cycles;
  c.pending       = 64 * (1 + std::max(c.read_latency, c.write_latency));
  c.validate();
  return c;
}
TensorMemoryConfig TensorMemoryConfig::shared32(bool protect) {
  auto c         = blackwell();
  c.protect_warp = protect;
  c.mma_width    = 32;
  c.service      = TmemService::shared32;
  return c;
}
TensorMemoryConfig TensorMemoryConfig::window64(unsigned mma, unsigned warp) {
  auto c        = blackwell();
  c.mma_width   = 64;
  c.service     = TmemService::window64;
  c.mma_cycles  = mma;
  c.warp_cycles = warp;
  c.validate();
  return c;
}
void TensorMemoryConfig::validate() const {
  if (pair_ports != PairPorts::two_read_two_write &&
      (service != TmemService::pair64 || (pair_ports != PairPorts::two_read_one_write &&
                                          pair_ports != PairPorts::one_read_one_write)))
    throw std::invalid_argument("非法列对端口组合");
  if (service == TmemService::pair64) {
    if (banks != 32 || mapping != TmemMapping::packed_pair ||
        arbitration != TmemArbitration::dedicated || mode != BankPortMode::separate ||
        mma_width != 64 || pending < 192 || read_latency < 2 || read_latency > 4 ||
        write_latency < 2 || write_latency > 4 || mma_cycles || warp_cycles || protect_warp ||
        xor_shift != 2)
      throw std::invalid_argument("pair64 要求 32 个 64 位 bank 和 2～4 拍独立服务");
    return;
  }
  if ((protect_warp && service != TmemService::shared32) || service < TmemService::legacy ||
      service > TmemService::window64 ||
      (service == TmemService::window64 ? (!mma_cycles || !warp_cycles)
                                        : (mma_cycles || warp_cycles)))
    throw std::invalid_argument("非法 TMEM 服务窗口");
  if (service != TmemService::legacy &&
      (mapping != TmemMapping::column_pair || mode != BankPortMode::separate ||
       arbitration != TmemArbitration::mma_read_first || read_latency != 2 || write_latency != 2 ||
       width() != (service == TmemService::shared32 ? 32u : 64u) || pending < 3 * width()))
    throw std::invalid_argument("预约服务要求列对映射、两拍 1R1W 和足够信用");
  if ((arbitration != TmemArbitration::source &&
       (arbitration != TmemArbitration::direction || mode != BankPortMode::shared) &&
       (arbitration != TmemArbitration::mma_read_first || mode != BankPortMode::separate)) ||
      xor_shift > 4 || (mapping != TmemMapping::xor_lane && xor_shift != 2))
    throw std::invalid_argument("仲裁与端口模式不匹配，列移位 0～4 仅用于 XOR 映射");
  if (mma_width > banks || banks < 16 || banks > 128 || !std::has_single_bit(banks) ||
      !read_latency || !write_latency || read_latency > UINT32_MAX || write_latency > UINT32_MAX ||
      !pending ||
      (mapping != TmemMapping::lane && mapping != TmemMapping::linear &&
       mapping != TmemMapping::xor_lane && (mapping != TmemMapping::column_pair || banks != 64)) ||
      (mode != BankPortMode::shared && mode != BankPortMode::separate))
    throw std::invalid_argument("TMEM bank、端口、地址映射或延迟非法");
}
std::size_t TensorMemoryConfig::bank(TmemAddress a) const {
  if (!banks || xor_shift > 4)
    throw std::invalid_argument("TMEM bank 数或列移位非法");
  const auto lane = a.local_lane();
  if (mapping == TmemMapping::packed_pair)
    return (lane ^ ((a.column >> 1) << 2)) & 31;
  // 相邻两列各占 32 个 bank，保留原 4×2 批次的低五位冲突分组。
  if (mapping == TmemMapping::column_pair)
    return ((a.column & 1) << 5) | ((lane ^ (a.column << 2)) & 31);
  const auto index = mapping == TmemMapping::linear ? lane * TmemGeometry::columns + a.column
                     : mapping == TmemMapping::lane ? lane + 32 * a.column
                                                    : lane ^ (a.column << xor_shift);
  return index % banks;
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
    std::uint64_t                          last_blocked{no_cycle};
    bool                                   granted{};
    explicit Source(std::size_t n) : queue(n) {}
  };
  const std::size_t          id, mma_clients;
  std::vector<std::uint64_t> gap;

  TmemStorage&               memory;
  TensorMemoryConfig         c;
  std::vector<Source>        sources;
  std::vector<std::size_t>   next;
  std::vector<unsigned>      prefer;  ///< 各共享 bank 下次优先方向，0 读 1 写。
  std::array<std::size_t, 2> accept{}, respond{};
  std::size_t                first_bank{};
  // bit0 读、bit1 写。沿前发布，避免生产者与 TMEM 进程的执行顺序影响仲裁。
  sc_core::sc_signal<unsigned> open{"mma_open", 3u};
  std::array<std::uint64_t, 2> denied{};
  std::array<unsigned, 4>      prior{3, 3, 3, 3};
  MemoryStatistics             stats;
  TmemPairStats                pair_stats;
  void grant_pairs(std::uint64_t now);
  std::size_t commit(std::uint64_t now);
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
    prior.fill(3);
    denied.fill(0);
    std::fill(next.begin(), next.end(), 0);
    std::fill(prefer.begin(), prefer.end(), 0);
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
  if (c.service != TmemService::legacy && mma_read_depth < 2 * c.width())
    throw std::invalid_argument("TMEM 预约返回通道不足两拍");
  if ((c.arbitration == TmemArbitration::mma_read_first || c.service == TmemService::pair64) &&
      clients > 2)
    throw std::invalid_argument("该 TMEM 配置最多支持两个客户端");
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
bool TensorMemoryPartition::mma_open(bool write) const {
  return impl_->open.read() & (1u << write);
}
bool TensorMemoryPartition::column_pairs() const {
  return impl_->c.mapping == TmemMapping::column_pair;
}
bool TensorMemoryPartition::fixed_mma_reads() const {
  const auto& c      = impl_->c;
  const bool  layout = (c.banks == 32 && c.mapping == TmemMapping::xor_lane && c.xor_shift == 2) ||
                      c.mapping == TmemMapping::column_pair;
  // 不查询沿前许可的旧生产者在分时模式下必须等数据实际到齐。
  return !c.protect_warp && c.service != TmemService::window64 && layout &&
         c.mode == BankPortMode::separate && c.read_latency == 2 && c.width() >= 16 &&
         c.pending >= 48 && ports[0].read_results.capacity() >= 32 &&
         (ports.size() == 1 || c.arbitration == TmemArbitration::mma_read_first);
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
// 默认两路独立 1R1W。bank 队头只看前两项，不跨重复半字合并。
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
    const bool mma_read = !sources[0].queue[b].empty();
    issue(b, 0);
    if (sources.size() == 2) {
      issue(b, 1);
      continue;
    }
    if (c.pair_ports != PairPorts::one_read_one_write || !mma_read)
      issue(b, 2);
    else if (!sources[2].queue[b].empty()) {
      ++stats.client_lost[1];
      ++stats.peer_lost;
    }
    auto& a = sources[1].queue[b];
    auto& w = sources[3].queue[b];
    // 对同一物理行的双写按 bank 轮转，即使两个掩码互补也不并写。
    const bool collision =
        !a.empty() && !w.empty() && (a.front().address >> 1) == (w.front().address >> 1);
    if (collision || (c.pair_ports != PairPorts::two_read_two_write && !a.empty() && !w.empty())) {
      auto& turn = next[2 * b + 1];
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
    p.open.write(3);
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
  auto       now      = p.now++;
  const bool reserved = p.c.service != TmemService::legacy;
  // 请求 t 发起，t+1 接入，t+2 授权，t+4 返回通道写入，t+5 由 MMA 采样。
  const auto admit = p.prior[0], grant = p.prior[1], result = p.prior[3];
  if (reserved)
    p.prior = {p.open.read(), p.prior[0], p.prior[1], p.prior[2]};
  if (p.c.service == TmemService::window64) {
    const auto period = std::uint64_t{p.c.mma_cycles} + p.c.warp_cycles;
    unsigned   next   = 3;
    if (ports.size() == 2 && (now + 1) % period >= p.c.mma_cycles) {
      for (unsigned dir = 0; dir < 2; ++dir) {
        auto& q = dir ? ports[1].writes : ports[1].reads;
        if (q.available() || p.sources[2 + dir].pending)
          next &= ~(1u << dir);
      }
    }
    p.open.write(next);
  }
  if (idle()) {
    if (p.c.protect_warp) {
      p.denied.fill(0);
      p.open.write(3);
    }
    return;
  }
  std::array<std::uint64_t, 2> blocked{};
  const auto                   width  = p.c.banks;
  const bool                   paired = p.c.service == TmemService::pair64;
  const auto                   fabric = paired ? ports.size() * p.c.width() : width;
  p.commits                           = p.commits.read() + p.commit(now);
  // MMA 客户端的接入宽度独立于分区物理 bank 数，其他客户端可使用剩余带宽。
  std::array<std::size_t, 4> granted{};
  for (unsigned dir = 0; dir < 2; ++dir) {
    std::array<std::size_t, 2> responded{};
    auto&                      cursor = p.respond[dir];
    for (std::size_t n = 0; n < fabric; ++n) {
      bool sent = false;
      for (std::size_t k = 0; k < ports.size(); ++k) {
        auto  i = reserved ? k : (cursor + k) % ports.size();
        auto& s = p.sources[2 * i + dir];
        if (((paired || i < p.mma_clients) &&
             (!(result & (1u << dir)) || responded[i] >= p.c.width())) ||
            s.flight.empty() || s.flight.front().response.cycle > now)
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
        if (paired || i < p.mma_clients)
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
  if (paired)
    p.grant_pairs(now);
  for (std::size_t offset = 0; !paired && offset < width; ++offset) {
    const auto b = (p.first_bank + offset) % width;
    // 共享端口轮询所有来源；独立读写各自只授权一次。
    const bool split = p.c.mode == BankPortMode::separate;
    for (unsigned dir = 0; dir <= (split ? 1u : 0u); ++dir) {
      auto& cursor = p.next[b * 2 + dir];
      for (std::size_t k = 0; k < p.sources.size(); ++k) {
        // 1RW 方向模式先试优先方向的所有客户端，再试另一个方向。
        // 只在授权成功后更新该方向的游标和下一次优先方向。
        const bool priority =
            reserved || (!dir && p.c.arbitration == TmemArbitration::mma_read_first);
        auto i = priority ? k : (cursor + k) % p.sources.size();
        if (!p.prefer.empty()) {
          const auto d      = p.prefer[b] ^ (k / ports.size());
          const auto client = (p.next[2 * b + d] + k) % ports.size();
          i                 = 2 * client + d;
        }
        if ((i < 2 * p.mma_clients && (!(grant & (1u << dir)) || granted[i] >= p.c.width())) ||
            (split && i % 2 != dir))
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
            if ((split && j % 2 != dir) ||
                (j < 2 * p.mma_clients && (!(grant & (1u << dir)) || granted[j] >= p.c.width())) ||
                p.sources[j].queue[b].empty())
              continue;
            ++p.stats.client_lost[client];
            other = true;
            break;
          }
        }
        if (p.c.protect_warp && i < 2 && ports.size() == 2 && !p.sources[2 + dir].queue[b].empty())
          blocked[dir] |= std::uint64_t{1} << b;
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
  if (p.c.protect_warp) {
    // 四拍对齐窗口内，若同一个 bank 的 warp 请求连续四次输给 MMA，
    // 下一拍暂停该方向发起，已经预约的事务继续按原许可推进。
    unsigned next = 3;
    for (unsigned dir = 0; dir < 2; ++dir) {
      p.denied[dir] = (now % 4 == 0) ? blocked[dir] : p.denied[dir] & blocked[dir];
      if (now % 4 == 3 && p.denied[dir])
        next &= ~(1u << dir);
    }
    p.open.write(next);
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
        auto          i  = reserved ? k : (cursor + k) % ports.size();
        auto&         s  = p.sources[2 * i + dir];
        auto&         in = dir ? ports[i].writes : ports[i].reads;
        MemoryRequest r;

        const auto limit = p.c.pending;
        if (((paired || i < p.mma_clients) &&
             (!(admit & (1u << dir)) || accepted[i] >= p.c.width())) ||
            s.pending >= limit || !in.receive(r))
          continue;
        if (r.address > UINT32_MAX)
          SC_REPORT_FATAL("tcmodel/TMEM", "地址过宽");
        const auto addr = TmemAddress::decode(static_cast<std::uint32_t>(r.address));
        if (addr.partition() != p.id)
          SC_REPORT_FATAL("tcmodel/TMEM", "访问了其他分区");

        p.memory.check(r.allocation, addr);
        s.queue[p.c.bank(addr)].push_back(r);
        if (paired || i < p.mma_clients)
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
