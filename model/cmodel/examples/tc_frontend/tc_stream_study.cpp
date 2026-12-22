#include <algorithm>
#include <bit>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tcmodel/cmodel/sm/tc_sm_datapath.hpp>
#include <tcmodel/cmodel/tmem_warp.hpp>
#include "../../src/resident_pack.hpp"
#include "supply_peers.hpp"

namespace {
using namespace tcmodel;
void check(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

struct Step {
  unsigned accepted{}, fetch{}, first{}, last{}, ack{}, response{};
};
struct Trace {
  unsigned now{}, per{}, windows{}, base{}, next{}, gaps{}, peak{}, blocked{}, starved{}, held{};
  std::array<unsigned, 4> last_fire{};
  unsigned                backlog{}, d_full{}, ack_full{};
  std::vector<Step>       steps;
};

// 两个入口使用同一阵列。整链预先线性打包，逐条入口按 K-major SW32 打包。
// 从执行动作获取真实退休时间，响应停收期间也观测每条指令的完成。
struct ObservedData : TcSmDatapath {
  using TcSmDatapath::TcSmDatapath;
  TmemAllocation h;
  Trace          t;
  void begin(const TcWork& w) override {
    ++t.windows;
    t.base = t.next;
    if (w.sw32)
      TcSmDatapath::begin(w);
    else
      start(w, h, 0);
  }
  void apply(const TcCycle& c) override {
    const auto q = credit();
    if (!t.backlog && q.capacity - q.free > 32)
      t.backlog = t.now;
    TcSmDatapath::apply(c);
    for (unsigned j = 0; j < c.fetch.count; ++j) {
      auto& s = t.steps.at(t.base + c.fetch.lines[j].step);
      if (!s.fetch)
        s.fetch = t.now;
    }
    unsigned retired = ~0u;
    for (unsigned p = 0; p < c.parts.size(); ++p) {
      const auto& a = c.parts[p];
      t.d_full += a.credit_wait && a.before.booked - a.before.sent == TcIssueController::d_depth;
      t.ack_full += a.write_wait && a.before.sent - a.before.retired == 8;
      retired = std::min(retired, a.after.retired);
      if (!a.fire)
        continue;
      const auto index = t.base + a.before.issued / t.per;
      auto&      s     = t.steps.at(index);
      if (!s.first)
        s.first = t.now;
      if (index && a.before.issued % t.per == 0)
        t.gaps += t.now - t.last_fire[p] - 1;
      t.last_fire[p] = t.now;
      s.last         = t.now;
    }
    if (t.base + retired / t.per > t.next) {
      check(t.base + retired / t.per == t.next + 1, "完成跳步");
      t.steps.at(t.next++).ack = t.now;
    }
  }
};

struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool>         clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>     pause;
  sc_core::sc_signal<TcCommand>    input;
  sc_core::sc_signal<TcResponse>   output;
  BankedMemory                     smem{"smem", {.clients = 2}};
  detail::MemoryLinks              peer{"peer", 128};
  TensorMemory                     tmem{"tmem"};
  ObservedData                     data{"data", smem, tmem};
  TcFrontend                       front;
  sc_core::sc_vector<TmemWarpPort> warp{"warp"};
  int                              depth;
  Bench(sc_core::sc_module_name name, int d)
      : sc_module(name), front("frontend", d < 0 ? 0 : static_cast<unsigned>(d)), depth(d) {
    front.clk(clk);
    front.reset(reset);
    front.in_valid(iv);
    front.in_ready(ir);
    front.out_valid(ov);
    front.out_ready(ready);
    front.input(input);
    front.output(output);
    front.pause(pause);
    front.execution(data);
    peer.bind(smem, 1);
    smem.clk(clk);
    smem.reset(reset);
    tmem.clk(clk);
    tmem.reset(reset);
    warp.init(
        4, [&](const char* n, std::size_t p) { return new TmemWarpPort(n, tmem.partitions[p]); });
    for (auto& w : warp) {
      w.clk(clk);
      w.reset(reset);
    }
  }
  void edge(bool high) {
    clk = high;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void run(unsigned m, unsigned n, unsigned steps, const std::string& mode, unsigned delay,
           study::Peers peers = {}) {
    const bool     supply = mode == "supply";
    const bool     whole = depth < 0, write = mode == "write";
    const unsigned per = n / 2, k = steps * 16, stride = 32 * (m + n),
                   commands = whole ? 1u : steps;
    const bool load         = mode != "overwrite";
    check((mode == "continuous" || mode == "overwrite" || mode == "late" || mode == "burst" ||
           mode == "hold" || write || supply) &&
              TcResidentChain{m, n, steps, load}.valid(),
          "非法实验配置");
    reset = true;
    iv    = false;
    ready = false;
    edge(false);
    edge(true);
    reset = false;
    edge(false);
    MmaRequest r;
    r.shape = {m, n, k};
    r.mode  = load ? AccumulatorMode::accumulate : AccumulatorMode::overwrite;
    std::mt19937 rng(m * 100000 + n * 100 + steps);
    r.a.resize(m * k);
    r.b.resize(n * k);
    auto sample = [&]() {
      return static_cast<Fp16Bits>((rng() & 0x8000) | (rng() % 0x4800));
    };
    std::generate(r.a.begin(), r.a.end(), sample);
    std::generate(r.b.begin(), r.b.end(), sample);
    if (load)
      r.c.assign(m * n, 0x3f800000u);
    auto packed = resident::pack_operands(r);
    if (!whole)
      for (unsigned i = 0; i < packed.size(); ++i)
        if ((i & 32u) && !(i & 4u))  // SW32 将行号位 2 异或到字索引位 2。
          std::swap(packed[i], packed[i + 4]);
    check(smem.allocate(steps * stride) == 0, "SMEM 基址");
    smem.initialize(0, packed);
    if (write)
      peers.op = "write";
    peers.setup(smem, tmem, supply);
    data.h = tmem.allocate(std::max(32u, std::bit_ceil(n)), 1);
    data.set_allocation(data.h);
    const TmemLayout layout{0, 0, m, n, m == 64};
    if (load)
      tmem.initialize(data.h, layout, r.c);
    auto& t = data.t;
    t       = {};
    t.per   = per;
    t.steps.resize(steps);
    unsigned in = 0, out = 0;
    unsigned response = 0;
    for (t.now = 0; out != commands || !peers.finished(); ++t.now) {
      check(t.now < 50000, "指令流超时");
      const unsigned when  = mode == "late" ? in * delay : mode == "burst" ? (in / 4) * delay : in;
      const bool     valid = in < commands && t.now >= when;
      if (valid) {
        if (whole)
          input = TcCommand{TcResidentChain{m, n, steps, load}, 1};
        else
          input = TcCommand{make_fp16_ss(m, n, in * stride, in * stride + 32 * m, {0, data.h.base},
                                         load || in > 0),
                            in + 1};
      }
      iv    = valid;
      ready = mode != "hold" || t.now >= delay;
      edge(false);
      peers.drive(t.now, peer, warp);
      if (valid && ir.read()) {
        t.steps.at(in).accepted = t.now;
        ++in;
      } else if (valid)
        ++t.blocked;
      else if (in < commands)
        ++t.starved;
      if (ov.read()) {
        check(out < in && output.read() == TcResponse{out + 1, TcDecodeStatus::executable},
              "响应状态或顺序错误");
        if (ready.read()) {
          response                                     = t.now;
          t.steps.at(whole ? steps - 1 : out).response = response;
          ++out;
        } else
          ++t.held;
      }
      t.peak = std::max(t.peak, in - out);
      edge(true);
    }
    check(t.next == steps && t.steps.back().ack < response &&
              smem.statistics().client_reads.at(0) == steps * stride / 4 &&
              smem.statistics().client_reads.at(1) == peers.beats * 32,
          "供数或完成计数错误");
    check(tmem.snapshot(data.h, layout) == evaluate_fp16_sm(r.shape, r.a, r.b, r.c, r.mode),
          "FP32 结果错误");
    peers.verify(tmem);
    std::uint64_t mma_lost = 0, peer_lost = 0;
    for (auto& p : tmem.partitions) {
      const auto stats = p.statistics();
      check(!p.pair_statistics().write_collisions &&
                stats.client_reads.at(0) == m * n / 4 * (steps - !load) &&
                stats.client_writes.at(0) == m * n / 4 * steps,
            "TMEM 地址冲突或流量错误");
      mma_lost += stats.mma_lost;
      peer_lost += stats.peer_lost;
      if (supply) {
        const auto pairs = p.pair_statistics();
        check(pairs.reads[0] * 2 == stats.client_reads[0] &&
                  pairs.writes[0] * 2 == stats.client_writes[0] &&
                  pairs.reads[1] * 2 == stats.client_reads[1] &&
                  pairs.writes[1] * 2 == stats.client_writes[1],
              "TMEM 列对未合并");
      }
    }
    for (unsigned i = 0; i < steps; ++i) {
      const auto& s = t.steps[i];
      check(s.fetch > s.accepted && s.first > s.fetch && s.ack > s.last &&
                (whole || s.response > s.ack),
            "提前访存或响应");
      if (supply)
        continue;
      std::cout << depth << ',' << m << ',' << n << ',' << steps << ',' << mode << ',' << delay
                << ',' << i << ',' << s.accepted << ',' << s.fetch << ',' << s.first << ','
                << s.last << ',' << s.ack << ',' << s.response << ',' << t.windows << ',' << t.peak
                << ',' << t.blocked << ',' << t.starved << ',' << t.held << ',' << t.gaps << ','
                << mma_lost << '\n';
    }
    if (supply) {
      const auto& stats = data.counters();
      unsigned    ab = 0, dep = 0, credit = 0, wr = 0, c_rows = 0, d_rows = 0;
      for (const auto& p : stats.parts) {
        ab += p.ab_wait;
        dep += p.dependency_wait;
        credit += p.credit_wait;
        wr += p.write_wait;
        c_rows = std::max(c_rows, p.peak_c_rows);
        d_rows = std::max(d_rows, p.peak_d_rows);
      }
      unsigned issued = 0, partial = 0;
      for (unsigned i = 1; i <= 32; ++i) {
        issued += i * stats.issue_cycles[i];
        if (i < 32)
          partial += stats.issue_cycles[i];
      }
      check(t.windows == 1 && issued == 32 * per * steps, "供数实验窗口或发射数错误");
      const auto& f = t.steps.front();
      const auto& l = t.steps.back();
      std::cout << m << ',' << n << ',' << steps << ',' << peers.beats << ',' << peers.period << ','
                << peers.sm_start << ',' << peers.op << ',' << peers.tm_start << ',' << peers.sm_end
                << ',' << peers.tm_end << ',' << t.backlog << ',' << f.first << ',' << f.ack << ','
                << l.first << ',' << l.last << ',' << l.ack << ',' << response << ',' << t.gaps
                << ',' << stats.max_full_run << ',' << ab << ',' << dep << ',' << credit << ','
                << t.d_full << ',' << wr << ',' << t.ack_full << ',' << c_rows << ',' << d_rows
                << ',' << mma_lost << ',' << peer_lost << ',' << stats.issue_cycles[32] << ','
                << partial << '\n';
    }
  }
};
}

int sc_main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("tc_stream_study {-1|0|1|2|3|4|8|--supply}");
    const bool  supply = std::string(argv[1]) == "--supply";
    Bench       bench("bench", supply ? 4 : std::stoi(argv[1]));
    unsigned    m, n, steps, delay;
    std::string mode;
    if (supply) {
      std::cout << "m,n,steps,beats,period,sm_start,op,tm_start,sm_end,tm_end,backlog,first,first_"
                   "ack,last_first,last,ack,response,gaps,max_run,ab,dep,credit,d_full,write_wait,"
                   "ack_full,c_rows,d_rows,mma_lost,peer_lost,full,partial\n";
      while (std::cin >> m) {
        study::Peers p;
        if (!(std::cin >> n >> steps >> p.beats >> p.period >> p.sm_start >> p.op >> p.tm_start) ||
            m != 128)
          throw std::invalid_argument(
              "供数实验需要 M128 N steps beats period sm_start op tm_start");
        bench.run(m, n, steps, "supply", 0, p);
      }
      return 0;
    }
    std::cout << "depth,m,n,steps,mode,delay,step,accept,fetch,first,last,ack,response,windows,"
                 "peak,blocked,starved,held,gaps,mma_lost\n";
    while (std::cin >> m >> n >> steps >> mode >> delay)
      bench.run(m, n, steps, mode, delay);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
