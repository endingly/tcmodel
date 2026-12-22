// 单分区同址 K16 指令链。只有此实验使用预约发射和一次性 C 槽。
#include <bitset>
#include <climits>
#include <deque>
#include <iostream>
#include "../src/partition_feed.hpp"
#include "../src/resident_pack.hpp"
#include "partition_workload.hpp"

namespace {
using namespace partition_workload;
using namespace tcmodel::resident;
constexpr unsigned   batches_per_pipe = 32;
constexpr TmemLayout layout{0, 0, 16, 32};
struct Config {
  unsigned latency, depth;
  bool     early, priority;
  unsigned peer{}, pressure{}, hold{}, extra{};
  unsigned lead() const { return (latency == 8 ? 1u : 0u) + extra; }
};
struct Metrics {
  unsigned cycles{}, issued{}, dual{}, early{}, same{}, c_wait{}, credit_wait{}, blocked{},
      peak_c{}, peak_d{}, max_age{}, peer_age{}, gap{}, gap_max{}, last{}, ack{}, read_words{},
      write_words{};
  unsigned port_blocks{}, max_grant_age{};
  unsigned first = UINT_MAX, slack = UINT_MAX;
  bool     miss{};
};

// 时间戳仅作仿真检查。每个槽有独立的八字有效位，读后下拍才释放信用。
struct Window {
  static constexpr unsigned batches = batches_per_pipe;
  struct Slot {
    Line               data{};
    std::bitset<lanes> mask;
    unsigned           sent{}, ready{}, due{};
  };
  std::vector<Slot> slots;
  unsigned          sent{}, used{}, now{};
  Metrics&          stats;
  Window(unsigned depth, Metrics& m) : slots(depth), stats(m) {}
  Slot& at(unsigned b) { return slots[b % slots.size()]; }
  Line read(unsigned b) {
    auto& s = at(b);
    check(b == used && b < sent && now == s.due, "C 读点或顺序错误");
    if (!s.mask.all()) {
      stats.miss = true;
      return {};  // 本拍终止负例，禁止产生或退休错误 D。
    }
    stats.slack = std::min(stats.slack, now - s.ready);
    ++used;
    return s.data;
  }
};

struct Pipe {
  unsigned                                         id;
  Array                                            array;
  Window                                           c;
  unsigned                                         issued{}, completed{}, sent_d{}, confirmed{};
  std::array<unsigned, batches_per_pipe>           result_due{};
  std::array<std::bitset<lanes>, batches_per_pipe> ack{};
  std::deque<Result>                               writes;
  Pipe(unsigned i, Config cfg, Metrics& m)
      : id(i),
        array(cfg.latency == 8 ? Fp16Finalization::cpa_lza : Fp16Finalization::baseline),
        c(cfg.depth, m) {}
  static unsigned row(unsigned b) { return b / 8 * 4; }
  unsigned col(unsigned b) const { return 2 * ((b % 8) ^ (row(b) >> 3) ^ (id * 2)); }
  unsigned group(unsigned b) const { return (b % 4) ^ (id * 2); }
  auto address(TmemAllocation h, unsigned b, unsigned j) const {
    return layout.address(h, (row(b) + j / 2) * 32 + id * 16 + col(b) + j % 2);
  }
  void next(bool load) {
    check(completed == batches_per_pipe && issued == completed && sent_d == completed &&
              writes.empty() && c.used == c.sent && c.used == (load ? completed : 0),
          "K16 未排空");
    issued = completed = sent_d = confirmed = c.sent = c.used = 0;
    ack                                                       = {};
  }
};

struct Chain {
  Config              cfg;
  Metrics             m;
  PartitionStats      traffic;
  PartitionFeed       feed;
  TmemAllocation      h;
  bool                initial_load;
  std::array<Pipe, 2> pipes;
  unsigned            step{}, previous_groups{}, turn[2]{}, a_turn{}, start{};
  Chain(const MmaRequest& r, Config config, std::size_t base, TmemAllocation handle)
      : cfg(config),
        feed(r.shape, base, false),
        h(handle),
        initial_load(!r.c.empty()),
        pipes{Pipe(0, cfg, m), Pipe(1, cfg, m)} {}
  bool load() const { return step || initial_load; }
  auto tag(unsigned i, unsigned b, unsigned j) const {
    return ((step * 2 + i) * batches_per_pipe + b) * lanes + j;
  }
  void send(TmemPort& port, bool write) {
    auto&      q      = write ? port.writes : port.reads;
    unsigned   groups = 0;
    const auto first  = turn[write];
    for (unsigned k = 0; k < 2; ++k) {
      auto& p = pipes[first ^ k];
      auto& c = p.c;
      if (write ? p.writes.empty()
                : (!load() || c.sent == c.batches || c.sent - c.used == c.slots.size() ||
                   (cfg.pressure && m.cycles % 19 < 5)))
        continue;
      const auto b = write ? p.sent_d : c.sent, bit = 1u << p.group(b);
      if (!write && cfg.priority && (previous_groups & bit)) {
        ++m.blocked;
        continue;
      }
      if (q.free() < lanes || (groups & bit)) {
        turn[write] = p.id;
        continue;
      }
      groups |= bit;
      for (unsigned j = 0; j < lanes; ++j) {
        const auto addr = p.address(h, b, j);
        check(TensorMemoryConfig{}.bank(addr) / 8 == p.group(b), "bank 组映射错误");
        check(q.send({tag(p.id, b, j), addr.encode(), write ? p.writes.front().d[j] : 0u, h}),
              "入口信用错误");
      }
      if (write) {
        check(p.writes.front().batch == p.sent_d++, "D 发送乱序");
        p.writes.pop_front();
      } else {
        auto& slot = c.at(c.sent++);
        slot       = {};
        slot.sent  = m.cycles;
        m.peak_c   = std::max(m.peak_c, c.sent - c.used);
      }
    }
    if (!write)
      previous_groups = groups;
  }

  void receive(TmemPort& port, bool write) {
    auto&                             q = write ? port.write_results : port.read_results;
    std::array<std::bitset<lanes>, 2> used{};
    for (unsigned k = 0; k < 16 && q.available(); ++k) {
      auto  r = q.peek();
      auto  i = unsigned(r.tag >> 8) & 1, b = unsigned(r.tag >> 3) & 31, j = unsigned(r.tag) & 7;
      auto& p = pipes[i];
      check(r.tag == tag(i, b, j), "跨步标签错误");
      if (write) {
        check(b < p.sent_d && !p.ack[b][j], "D 确认越界或重复");
        p.ack[b].set(j);
        ++p.confirmed;
        ++m.write_words;
      } else {
        auto& c = p.c;
        check(b >= c.used && b < c.sent && r.address == p.address(h, b, j).encode(), "C 响应越界");
        auto& s = c.at(b);
        check(!s.mask[j], "C 重复返回");
        if (used[i][j]) {
          ++m.port_blocks;
          break;
        }
        // 分区时钟从 0 开始计，写入槽的拍号从 1 开始。r.cycle 为授权后两拍。
        auto grant_age  = unsigned(r.cycle + 1 - s.sent - 2);
        m.max_grant_age = std::max(m.max_grant_age, grant_age);
        if (cfg.priority)
          check(grant_age == 2, "未按预约授权");
        used[i].set(j);
        s.data[j] = r.value;
        s.mask.set(j);
        ++m.read_words;
        auto age  = m.cycles - s.sent;
        m.max_age = std::max(m.max_age, age);
        if (cfg.priority && !cfg.hold)
          check(age == 5, "预约服务失约");
        if (s.mask.all())
          s.ready = m.cycles + 1;
      }
      q.receive(r);
    }
    if (!write && cfg.priority && !cfg.hold)
      check(!q.available(), "C 预约返回未收完");
  }

  bool tick(detail::MemoryLinks& ab, TmemPort& port) {
    const auto now = m.cycles++;
    auto&      s   = feed.slots[step % 2];
    send(port, false);
    bool issue[2]{}, head[2]{};
    for (auto& p : pipes) {
      const auto i = p.id, b = p.issued;
      if (b == batches_per_pipe || !(s.consumers & (1u << i)) || s.panel != step ||
          !s.a.ready(p.row(b), 4) || !s.b[i].ready(p.col(b), 2) ||
          (cfg.pressure && (i ? now % 29 >= 21 : now % 23 < 4)))
        continue;
      if (p.issued - p.sent_d == 16) {
        ++m.credit_wait;
        continue;
      }
      if (load()) {
        auto& slot = p.c.at(b);
        // send() 已在本沿预留。时间戳与 cycles 同为从 1 起算的拍号。
        if (b >= p.c.sent || (cfg.early ? (slot.sent + cfg.lead() > m.cycles) : !slot.mask.all())) {
          ++m.c_wait;
          continue;
        }
      }
      issue[i] = true;
      head[i]  = b % 8 == 0;
    }
    if (head[0] && head[1] && pipes[0].issued != pipes[1].issued) {
      issue[1 - a_turn] = false;
      a_turn ^= 1;
    }
    m.dual += issue[0] && issue[1];
    if (!cfg.pressure || now % 100 >= 62)
      send(port, true);
    for (auto& p : pipes) {
      const auto b = p.issued, i = p.id;
      auto&      c   = p.c;
      c.now          = m.cycles;
      const auto* a  = issue[i] && head[i] ? &s.a.data[p.row(b)] : nullptr;
      const auto* bv = issue[i] ? &s.b[i].data[p.col(b)] : nullptr;
      if (issue[i]) {
        if (load()) {
          auto& slot = c.at(b);
          slot.due   = m.cycles + cfg.latency - 3;
          m.early += !slot.mask.all();
          m.same += slot.sent == m.cycles;
        }
        if (step && !pipes[0].issued && !pipes[1].issued) {
          unsigned gap = m.cycles - m.last - 1;
          m.gap += gap;
          m.gap_max = std::max(m.gap_max, gap);
        }
        m.first = std::min(m.first, m.cycles);
        m.last  = m.cycles;
        ++m.issued;
        p.result_due[b] = m.cycles + cfg.latency;
        if (++p.issued == batches_per_pipe)
          s.consumers &= ~(1u << i);
        m.peak_d = std::max(m.peak_d, p.issued - p.sent_d);
      }
      auto out = p.array.tick_vectors(a, bv, b, !load(), c);
      if (m.miss)
        return true;
      if (out) {
        check(out->batch == p.completed++ && p.result_due[out->batch] == m.cycles &&
                  p.writes.size() < 16,
              "D 时序错误");
        p.writes.push_back(*out);
      }
    }
    // 故障注入只对第二条指令的首批返回停收，不改正常预约入场规则。
    if (step != 1 || now < start + 5 || now >= start + 5 + cfg.hold)
      receive(port, false);
    if (!cfg.pressure || now % 31 >= 12)
      receive(port, true);
    feed.send(ab, 0, true, traffic);
    feed.receive(ab);
    for (auto& p : pipes)
      if (p.confirmed != 256)
        return false;
    for (auto& p : pipes)
      p.next(load());
    start = m.ack = m.cycles;
    return ++step == feed.steps;
  }
};

// 每步独立调用 fmodel，只有收齐确认后才在拍间读取 TMEM 做比对。
std::vector<Fp32Bits> reference(const MmaRequest& r, unsigned step, std::vector<Fp32Bits> c) {
  std::vector<Fp16Bits> a;
  for (unsigned i = 0; i < 16; ++i) {
    auto row = r.a.begin() + i * r.shape.k + step * 16;
    a.insert(a.end(), row, row + 16);
  }
  const auto b = r.b.begin() + 512 * step;
  return evaluate_fp16({16, 32, 16}, a, std::vector<Fp16Bits>(b, b + 512), c,
                       step ? AccumulatorMode::accumulate : r.mode);
}
struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool> clk, reset;
  BankedMemory             smem{"smem"};
  detail::MemoryLinks      ab{"ab", 128};
  TensorMemory             rr{"rr", {}, 2},
      priority{"priority", {.arbitration = TmemArbitration::mma_read_first}, 2};
  TensorMemory*        mem{};
  std::optional<Chain> job;
  Peer                 peer;
  bool                 done{};
  SC_HAS_PROCESS(Bench);
  explicit Bench(sc_core::sc_module_name name) : sc_module(name) {
    smem.clk(clk);
    smem.reset(reset);
    ab.bind(smem);
    for (auto* t : {&rr, &priority}) {
      t->clk(clk);
      t->reset(reset);
    }
    SC_METHOD(tick);
    sensitive << clk.posedge_event();
    dont_initialize();
  }
  void tick() {
    if (reset.read()) {
      job.reset();
      peer = {};
      done = false;
      return;
    }
    auto& ports = mem->partitions[0].ports;
    if (job->cfg.peer)
      peer.tick(ports[1], !done, job->cfg.peer);
    if (!done)
      done = job->tick(ab, ports[0]);
  }
  void cycle() {
    clk = false;
    sc_core::sc_start(1, sc_core::SC_NS);
    clk = true;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  Metrics run(const char* name, Config cfg, unsigned steps, bool load = true, bool special = false,
              unsigned abort_at = 0) {
    reset = true;
    cycle();
    reset      = false;
    mem        = cfg.priority ? &priority : &rr;
    auto& part = mem->partitions[0];
    check(part.idle() && !mem->allocated_bytes() && !smem.statistics().allocated_bytes, "复位残留");
    const auto r    = make_request(16, 32, 16 * steps, load, special);
    auto       ref  = r.c;
    const auto data = pack_operands(r);
    const auto base = smem.allocate(data.size() * 4);
    smem.initialize(base, data);
    if (cfg.peer)
      peer.h = mem->reserve(99);
    const auto h = mem->reserve(1);
    if (load)
      mem->initialize(h, layout, r.c);
    auto& j = job.emplace(r, cfg, base, h);
    auto& m = j.m;
    while (!done) {
      auto step = j.step;
      cycle();
      if (abort_at && m.cycles == abort_at)
        return m;
      check(m.cycles < steps * 1000, "指令链超时");
      if (step != j.step) {
        ref = reference(r, step, ref);
        check(mem->snapshot(h, layout) == ref, "逐步 FP32 校验失败");
      }
    }
    const auto stats = part.statistics();
    m.peer_age       = peer.max_latency;
    if (!m.miss) {
      check(m.issued == 64 * steps && m.write_words == 512 * steps &&
                m.read_words == 512 * (steps - !load) && stats.client_reads[0] == m.read_words &&
                stats.client_writes[0] == m.write_words && j.traffic.ab_words == steps * 384 &&
                m.peak_c <= cfg.depth && m.peak_d <= 16,
            "流量或信用不守恒");
      if (cfg.peer)
        check(stats.client_reads[1] && stats.client_writes[1], "第三方没有进展");
      for (unsigned i = 0; i < 1000 && !part.idle(); ++i)
        cycle();
      check(part.idle() && peer.sent == peer.received, "第三方未排空");
      if (cfg.peer)
        mem->release(peer.h);
      mem->release(h);
      smem.release(base);
    }
    const double work = 1.5 * 16 * 32 * 32 * steps;
    std::cout << name << ',' << steps << ',' << load << ',' << cfg.latency << ',' << cfg.depth
              << ',' << cfg.early << ',' << cfg.priority << ',' << cfg.peer << ',' << cfg.pressure
              << ',' << cfg.hold << ',' << (cfg.early ? int(cfg.lead()) : -1) << ',' << m.miss
              << ',' << m.cycles << ',' << m.first << ',' << m.last << ',' << m.dual << ','
              << m.early << ',' << m.same << ',' << m.c_wait << ',' << m.credit_wait << ','
              << m.blocked << ',' << m.peak_c << ',' << m.peak_d << ',' << m.max_age << ','
              << m.max_grant_age << ',' << m.port_blocks << ','
              << (m.slack == UINT_MAX ? -1 : int(m.slack)) << ',' << m.gap << ',' << m.gap_max
              << ',' << m.read_words << ',' << m.write_words << ',' << stats.client_reads[1] << ','
              << stats.client_writes[1] << ',' << m.peer_age << ','
              << (m.miss ? 0 : work / (m.last - m.first + 1)) << ',' << (m.miss ? 0 : work / m.ack)
              << '\n';
    return m;
  }
};

void suite(Bench& bench, bool quick) {
  auto pass = [&](const char* name, Config cfg, unsigned steps, bool load = true,
                  bool special = false) {
    auto m = bench.run(name, cfg, steps, load, special);
    check(!m.miss, "C 截止拍失约");
    return m;
  };
  for (unsigned lat : {8u, 10u}) {
    bench.run("reset", {lat, 8, true, true, 32}, 4, true, false, 36);
    for (unsigned depth : {8u, 16u}) {
      for (unsigned peer : {0u, 32u}) {
        for (auto cfg :
             {Config{lat, depth, false, false, peer}, Config{lat, depth, false, true, peer},
              Config{lat, depth, true, true, peer}}) {
          for (auto steps : {1u, 2u, quick ? 8u : 128u}) {
            auto m = pass("chain", cfg, steps);
            if (cfg.early && !peer && steps > 1)
              check(m.early && (lat == 8 ? !m.same : m.same > 0) && m.slack == lat / 2 - 4,
                    "未覆盖临界取数");
          }
          pass("overwrite", cfg, 4, false);
        }
      }
    }
    for (unsigned peer : {0u, 19u, 32u}) {
      for (bool early : {false, true})
        pass("pressure", {lat, 8, early, true, peer, 1}, quick ? 4 : 16, true, true);
    }
    for (unsigned hold : {1u, 2u}) {
      auto m = bench.run("hold", {lat, 8, true, true, 32, 0, hold}, 4);
      check(m.miss == (lat == 8 || hold == 2), "停收边界未命中");
      pass("hold", {lat, 8, false, true, 32, 0, hold}, 4);
    }
    // 失去预约时只作反例探测，首次逾期即终止，下一例重新复位。
    for (unsigned peer = 1; peer <= 32; ++peer) {
      const unsigned steps = quick ? 4 : 8;
      const auto     rr    = bench.run("unguarded", {lat, 8, true, false, peer}, steps);
      if (peer == 7)
        check(rr.miss && rr.port_blocks, "未命中局部返回端口冲突反例");
      pass("reserved", {lat, 8, true, true, peer}, steps);
      if (peer == 7) {
        pass("ready", {lat, 8, false, false, peer}, steps);
        pass("ready", {lat, 16, false, false, peer}, steps);
      }
    }
    if (lat == 8) {
      // 同样保留一拍裕量，代价是指令起步时多等一拍。
      for (unsigned peer : {0u, 7u, 32u}) {
        for (unsigned steps : {2u, quick ? 8u : 128u})
          check(pass("extra_lead", {8, 8, true, true, peer, 0, 0, 1}, steps).slack == 1,
                "提前两拍裕量错误");
        pass("extra_lead", {8, 8, true, true, peer, 1, 0, 1}, quick ? 4 : 16, true, true);
      }
      for (unsigned hold : {1u, 2u})
        check(bench.run("hold", {8, 8, true, true, 32, 0, hold, 1}, 4).miss == (hold == 2),
              "八拍前置两拍边界错误");
    }
  }
}
}
int sc_main(int argc, char** argv) {
  try {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--test"))
      throw std::invalid_argument("guaranteed_c [--test]");
    Bench bench("bench");
    std::cout << "case,steps,load,latency,slots,early,priority,peer,pressure,hold,lead,miss,cycles,"
                 "first,last,"
                 "dual,early_batches,same_cycle,c_wait,d_wait,cooldown,peak_c,peak_d,max_c_age,max_"
                 "grant_age,port_blocks,min_slack,"
                 "gap_sum,"
                 "gap_max,c_words,d_words,peer_reads,peer_writes,peer_age,span_GFLOPs,ack_GFLOPs\n";
    suite(bench, argc == 2);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
