#include <tcmodel/cmodel/banked_memory.hpp>

#include <algorithm>
#include <functional>
#include <map>
#include <stdexcept>
namespace tcmodel {
/** @brief 队列和在途响应按客户端隔离，物理 bank 与数据阵列只有一份。 */
struct BankedMemory::Impl {
  /** @brief 分配释放在更新阶段提交，避免时钟进程顺序改变下一条命令的物理地址。 */
  struct AllocationCommit : sc_core::sc_prim_channel {
    std::vector<std::function<void()>> actions;
    AllocationCommit() : sc_prim_channel("allocation_commit") {}
    void erase(std::function<void()> action) {
      actions.push_back(std::move(action));
      request_update();
    }
    void update() override {
      for (auto& action : actions)
        action();
      actions.clear();
    }
  };
  AllocationCommit allocation_commit;
  struct Flight {
    MemoryResponse response;
    std::uint64_t  due{};
  };
  struct Client {
    std::deque<MemoryRequest> reads, writes;
    std::deque<Flight>        rf, wf;
  };
  BankedMemoryConfig                                    config;
  std::vector<std::uint32_t>                            data;
  std::map<std::size_t, std::size_t>                    allocations;
  std::vector<std::pair<std::size_t, sc_core::sc_time>> released;
  std::vector<Client>                                   clients;
  std::vector<std::size_t>                              next_bank;
  std::size_t                                           next_read{}, next_write{}, next_accept{};
  std::uint64_t                                         cycle{};
  MemoryStatistics                                      stats;
  sc_core::sc_vector<sc_core::sc_signal<bool>>          rv, wv, cv;
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> ra, wa, ca, rt, wt, ct, rc, wc, cc;
  sc_core::sc_vector<sc_core::sc_signal<std::uint32_t>> rd, wd, cd;
  explicit Impl(BankedMemoryConfig c)
      : config(c),
        data(c.capacity / 4),
        clients(c.clients),
        next_bank(c.bank.banks),
        rv("read_valid", c.read_bandwidth),
        wv("write_valid", c.write_bandwidth),
        cv("commit_valid", c.write_bandwidth),
        ra("read_address", c.read_bandwidth),
        wa("write_address", c.write_bandwidth),
        ca("commit_address", c.write_bandwidth),
        rt("read_tag", c.read_bandwidth),
        wt("write_tag", c.write_bandwidth),
        ct("commit_tag", c.write_bandwidth),
        rc("read_client", c.read_bandwidth),
        wc("write_client", c.write_bandwidth),
        cc("commit_client", c.write_bandwidth),
        rd("read_value", c.read_bandwidth),
        wd("write_value", c.write_bandwidth),
        cd("commit_value", c.write_bandwidth) {
    clear_stats();
  }
  void clear_stats() {
    stats = {};
    stats.client_reads.resize(config.clients);
    stats.client_writes.resize(config.clients);
  }
  std::optional<std::size_t> find(std::size_t bytes) const {
    if (!bytes || bytes % 4 || bytes > config.capacity)
      return std::nullopt;
    std::size_t base = 0;
    for (auto [start, count] : allocations) {
      if (bytes <= start - base)
        return base;
      base = start + count;
    }
    if (bytes <= config.capacity - base)
      return base;
    return std::nullopt;
  }
};
BankedMemory::BankedMemory(sc_core::sc_module_name name, BankedMemoryConfig c)
    : sc_module(name),
      reads("reads", c.clients),
      writes("writes", c.clients),
      read_results("read_results", c.clients),
      write_results("write_results", c.clients) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  control.bind(*this);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
BankedMemory::~BankedMemory() = default;
bool BankedMemory::can_allocate(std::size_t size) const {
  return impl_->find(size).has_value();
}
bool BankedMemory::contains(std::size_t base, std::size_t bytes) const {
  auto it = impl_->allocations.upper_bound(base);
  if (it == impl_->allocations.begin() || !bytes)
    return false;
  const auto [first, size] = *std::prev(it);
  return base - first < size && bytes <= size - (base - first) &&
         std::none_of(impl_->released.begin(), impl_->released.end(),
                      [first](const auto& r) { return r.first == first; });
}
std::size_t BankedMemory::allocate(std::size_t size) {
  auto base = impl_->find(size);
  if (!base)
    throw std::length_error("局部存储无连续的四字节对齐空间");
  impl_->allocations.emplace(*base, size);
  impl_->stats.allocated_bytes += size;
  impl_->stats.peak_allocated_bytes =
      std::max(impl_->stats.peak_allocated_bytes, impl_->stats.allocated_bytes);
  return *base;
}
void BankedMemory::initialize(std::size_t base, std::span<const std::uint32_t> values) {
  const auto it = impl_->allocations.upper_bound(base);
  if (it == impl_->allocations.begin() || base % 4)
    throw std::invalid_argument("初始化基址未预留或未对齐");
  const auto region = std::prev(it);
  if (base - region->first > region->second ||
      values.size() > (region->second - (base - region->first)) / 4)
    throw std::invalid_argument("初始化超过预留区域");
  std::copy(values.begin(), values.end(),
            impl_->data.begin() + static_cast<std::ptrdiff_t>(base / 4));
}
void BankedMemory::release(std::size_t base) {
  if (!impl_->allocations.contains(base) ||
      std::any_of(impl_->released.begin(), impl_->released.end(),
                  [&](const auto& r) { return r.first == base; }))
    throw std::invalid_argument("释放未预留的区域");
  impl_->released.emplace_back(base, sc_core::sc_time_stamp());
}
MemoryStatistics BankedMemory::statistics() const {
  return impl_->stats;
}
void BankedMemory::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  for (auto& v : p.rv)
    v.write(false);
  for (auto& v : p.wv)
    v.write(false);
  for (auto& v : p.cv)
    v.write(false);
  if (reset.read()) {
    p.clients.assign(c.clients, {});
    p.allocations.clear();
    p.allocation_commit.actions.clear();
    p.released.clear();
    std::fill(p.data.begin(), p.data.end(), 0);
    std::fill(p.next_bank.begin(), p.next_bank.end(), 0);
    p.next_read = p.next_write = p.next_accept = 0;
    p.cycle                                    = 0;
    p.clear_stats();
    for (std::size_t i = 0; i < c.clients; ++i) {
      reads[i]->clear();
      writes[i]->clear();
      read_results[i]->clear();
      write_results[i]->clear();
    }
    return;
  }
  for (auto it = p.released.begin(); it != p.released.end();) {
    if (it->second < sc_core::sc_time_stamp()) {
      p.allocation_commit.erase([&p, base = it->first] {
        p.stats.allocated_bytes -= p.allocations.at(base);
        p.allocations.erase(base);
      });
      it = p.released.erase(it);
    } else
      ++it;
  }
  const auto  now       = p.cycle++;
  std::size_t committed = 0;
  /// 到期写入先提交一次，确认阻塞不改变写入可见拍；同拍授权的读采用写优先。
  for (std::size_t i = 0; i < c.clients; ++i)
    for (auto& f : p.clients[i].wf)
      if (f.due == now) {
        p.data[f.response.address / 4] = f.response.value;
        f.response.cycle               = now;
        p.cv[committed].write(true);
        p.ca[committed].write(f.response.address);
        p.cd[committed].write(f.response.value);
        p.ct[committed].write(f.response.tag);
        p.cc[committed].write(i);
        ++committed;
      }
  auto respond = [&](bool write) {
    std::vector<bool> blocked(c.clients);
    const auto        quota  = write ? c.write_bandwidth : c.read_bandwidth;
    auto&             cursor = write ? p.next_write : p.next_read;
    for (std::size_t n = 0; n < quota; ++n) {
      bool       sent  = false;
      const auto start = cursor;
      for (std::size_t k = 0; k < c.clients; ++k) {
        const auto i      = (start + k) % c.clients;
        auto&      client = p.clients[i];
        auto&      flight = write ? client.wf : client.rf;
        auto&      port   = write ? write_results[i] : read_results[i];
        if (flight.empty() || flight.front().due > now)
          continue;
        if (port->send(flight.front().response)) {
          flight.pop_front();
          cursor = (i + 1) % c.clients;
          sent   = true;
          break;
        }
        if (!blocked[i]) {
          ++p.stats.response_stalls;
          blocked[i] = true;
        }
      }
      if (!sent)
        break;
    }
  };
  respond(false);
  respond(true);
  std::size_t              nr = 0, nw = 0;
  std::vector<std::size_t> used_r(c.bank.banks), used_w(c.bank.banks);
  /// 每个 bank 在所有客户端与读写方向之间轮询，避免读流或单个客户端饿死写回。
  for (std::size_t bank = 0; bank < c.bank.banks; ++bank) {
    const auto slots = c.bank.mode == BankPortMode::shared ? std::size_t{1}
                                                           : c.bank.read_ports + c.bank.write_ports;
    for (std::size_t port = 0; port < slots; ++port) {
      bool       granted = false;
      const auto start   = p.next_bank[bank];
      for (std::size_t k = 0; k < 2 * c.clients; ++k) {
        const auto source = (start + k) % (2 * c.clients), client = source / 2;
        const bool write = source % 2 != 0;
        auto&      count = write ? nw : nr;
        const auto quota = write ? c.write_bandwidth : c.read_bandwidth;
        auto&      used  = write ? used_w[bank] : used_r[bank];
        const auto ports = write ? c.bank.write_ports : c.bank.read_ports;
        if (count == quota || used == ports)
          continue;
        auto&      queue = write ? p.clients[client].writes : p.clients[client].reads;
        const auto it    = std::find_if(queue.begin(), queue.end(), [&](const auto& r) {
          return (r.address / 4) % c.bank.banks == bank;
        });
        if (it == queue.end())
          continue;
        MemoryResponse r{it->tag, it->address, write ? it->value : p.data[it->address / 4],
                         now + (write ? c.write_latency : c.read_latency)};
        if (write) {
          p.clients[client].wf.push_back({r, r.cycle});
          p.wv[count].write(true);
          p.wa[count].write(r.address);
          p.wd[count].write(r.value);
          p.wt[count].write(r.tag);
          p.wc[count].write(client);
          ++p.stats.writes;
          ++p.stats.client_writes[client];
        } else {
          p.clients[client].rf.push_back({r, r.cycle});
          p.rv[count].write(true);
          p.ra[count].write(r.address);
          p.rd[count].write(r.value);
          p.rt[count].write(r.tag);
          p.rc[count].write(client);
          ++p.stats.reads;
          ++p.stats.client_reads[client];
        }
        queue.erase(it);
        ++count;
        ++used;
        p.next_bank[bank] = (source + 1) % (2 * c.clients);
        granted           = true;
        break;
      }
      if (!granted)
        break;
    }
  }
  bool rb = false, wb = false;
  for (const auto& client : p.clients) {
    if (nr == c.read_bandwidth)
      rb = rb || !client.reads.empty();
    else
      p.stats.bank_conflicts += client.reads.size();
    if (nw == c.write_bandwidth)
      wb = wb || !client.writes.empty();
    else
      p.stats.bank_conflicts += client.writes.size();
  }
  if (rb)
    ++p.stats.read_bandwidth_stalls;
  if (wb)
    ++p.stats.write_bandwidth_stalls;
  /// 接收只占用该客户端已预留的有限项；一个响应端阻塞不会占用其他客户端的预留。
  auto accept = [&](bool write) {
    const auto quota = write ? c.write_bandwidth : c.read_bandwidth;
    for (std::size_t n = 0; n < quota; ++n) {
      bool       accepted = false;
      const auto start    = p.next_accept;
      for (std::size_t k = 0; k < c.clients; ++k) {
        const auto i      = (start + k) % c.clients;
        auto&      client = p.clients[i];
        auto&      queue  = write ? client.writes : client.reads;
        auto&      flight = write ? client.wf : client.rf;
        auto&      source = write ? writes[i] : reads[i];
        if (queue.size() + flight.size() >= c.pending)
          continue;
        MemoryRequest r;
        if (!source->receive(r))
          continue;
        if (r.address % 4 || r.address >= c.capacity)
          SC_REPORT_FATAL("tcmodel/BankedMemory", "字节地址未按四字节对齐或越界");
        queue.push_back(r);
        p.next_accept = (i + 1) % c.clients;
        accepted      = true;
        break;
      }
      if (!accepted)
        break;
    }
  };
  accept(false);
  accept(true);
  std::size_t pending = 0;
  for (const auto& client : p.clients)
    pending += client.reads.size() + client.writes.size() + client.rf.size() + client.wf.size();
  p.stats.peak_pending = std::max(p.stats.peak_pending, pending);
}
void BankedMemory::trace(sc_core::sc_trace_file* f) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto  root  = std::string(name());
  const auto& p     = *impl_;
  auto        ports = [&](const std::string& kind, const auto& valid, const auto& address,
                   const auto& value, const auto& tag, const auto& client) {
    for (std::size_t i = 0; i < valid.size(); ++i) {
      const auto n = root + "." + kind + ".port" + std::to_string(i);
      sc_core::sc_trace(f, valid[i], n + ".valid");
      sc_core::sc_trace(f, address[i], n + ".address");
      sc_core::sc_trace(f, value[i], n + ".value");
      sc_core::sc_trace(f, tag[i], n + ".tag");
      sc_core::sc_trace(f, client[i], n + ".client");
    }
  };
  ports("read", p.rv, p.ra, p.rd, p.rt, p.rc);
  ports("write", p.wv, p.wa, p.wd, p.wt, p.wc);
  ports("commit", p.cv, p.ca, p.cd, p.ct, p.cc);
}
}
