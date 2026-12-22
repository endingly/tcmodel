// 单分区负载及有界第三方客户端。只通过公开接口观察结果和计数器。
#include <iostream>
#include "partition_workload.hpp"

namespace {
using namespace partition_workload;
struct Bench {
  sc_core::sc_signal<bool>        clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>    pause;
  sc_core::sc_signal<MmaRequest>  input;
  sc_core::sc_signal<MmaResponse> output;
  BankedMemory                    smem{"smem"};
  TensorMemory                    tmem{"tmem", {}, 2};
  unsigned                        index;
  Fp16Partition                   dut;
  explicit Bench(unsigned p) : index(p), dut("partition", smem, tmem, p) {
    smem.clk(clk);
    smem.reset(reset);
    tmem.clk(clk);
    tmem.reset(reset);
    dut.clk(clk);
    dut.reset(reset);
    dut.in_valid(iv);
    dut.in_ready(ir);
    dut.out_valid(ov);
    dut.out_ready(ready);
    dut.input(input);
    dut.output(output);
    dut.pause(pause);
  }
  void edge(bool up) {
    clk = up;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void clear() {
    iv    = false;
    ready = false;
    reset = true;
    pause = 0;
    edge(false);
    require(!ir.read() && !ov.read(), "复位未屏蔽握手");
    edge(true);
    require(
        !dut.statistics().cycles && !tmem.allocated_bytes() && !smem.statistics().allocated_bytes,
        "复位残留");
    reset = false;
  }
  void accept(const MmaRequest& r) {
    iv    = true;
    input = r;
    ready = false;
    pause = 0;
    edge(false);
    require(ir.read() && !ov.read(), "作业未接收");
    edge(true);
    iv = false;
  }
  void abort(const MmaRequest& r, unsigned cycle) {
    clear();
    accept(r);
    for (unsigned i = 0; i < cycle; ++i) {
      edge(false);
      edge(true);
    }
    clear();
  }
  PartitionStats run(const char* name, const MmaRequest& r, PartitionConfig cfg = {},
                     unsigned skew = 0, bool peer_on = false, unsigned pressure = 0,
                     bool restart = true) {
    const auto [m, n, k] = r.shape;
    const MmaResponse ref{r.shape, evaluate_fp16(r.shape, r.a, r.b, r.c, r.mode), r.tag};
    if (restart)
      clear();
    cfg.resident_control = true; // 复现历史封闭作业对照。
    dut.configure(cfg);
    Peer peer{};
    if (peer_on) {
      peer.h    = tmem.reserve(99);
      peer.lane = index * 32;
    }
    auto&      part     = tmem.partitions[index];
    const auto old      = part.statistics();
    const auto old_smem = smem.statistics();
    const auto old_jobs = dut.statistics().accepted;
    accept(r);
    const auto bytes = tmem.allocated_bytes();
    require(bytes == (peer_on ? 32768u : 16384u), "TMEM 列分配错误");
    unsigned   stalls = 0;
    const auto limit  = 2000 + 16 * m * n * k / 128;
    for (unsigned t = 0;; ++t) {
      require(t < limit, "分区超时");
      const auto before = dut.statistics();
      // P0 首发后再放行 P1，skew 只限定发射，不改变 C 读请求。
      unsigned stop =
          skew && (before.first == no_cycle || before.cycles - before.first < skew) ? 2u : 0u;
      if (pressure == 1) {
        if (t % 23 < 4)
          stop |= 1;
        if (t % 29 >= 21)
          stop |= 2;
        if (t % 19 < 5)
          stop |= 4;
        if (t % 31 < 12)
          stop |= 8;
        if (t % 100 < 62)
          stop |= 16;
      }
      // 前 160 拍互补停收，随后解除，便于测量锁步对照的等待时间。
      if (pressure == 2 && t < 160)
        stop |= 1u << (t % 2);
      // 填满 C 返回和 D 确认通道，检验部分响应及出口信用回收。
      if (pressure == 3) {
        if (t < 60)
          stop |= 4;
        if (t < 210)
          stop |= 8;
      }
      pause = stop;
      if (peer_on)
        peer.tick(part.ports[1], true);
      edge(false);
      require(!ir.read(), "忙时接受另一作业");
      if (ov.read()) {
        require(output.read() == ref && tmem.allocated_bytes() == bytes, "结果、标签或分配错误");
        if (stalls++ == 5)
          break;
      }
      edge(true);
    }
    ready = true;
    edge(true);
    const auto s = dut.statistics();
    require(s.accepted == old_jobs + 1 && s.retired == s.accepted && s.blocks == m / 16 &&
                s.results == s.issued &&
                s.issued[0] == m * std::min(n, std::size_t{16}) * k / 128 &&
                s.issued[1] == m * (n - std::min(n, std::size_t{16})) * k / 128,
            "批次或退休计数");
    require(s.last_result == s.last_issue + 8 && s.commit > s.last_result && s.ack > s.commit &&
                s.response_stalls == 5 && s.retire == s.ack + 6,
            "流水或退休时刻");
    require(s.ab_words == (m + (m / 16) * n) * k / 2 && s.c_words == (r.c.empty() ? 0 : m * n) &&
                s.d_words == m * n,
            "共享流量不守恒");
    const auto mem = part.statistics();
    require(s.ab_words == smem.statistics().reads - old_smem.reads &&
                s.c_words == mem.reads - old.reads - (peer_on ? mem.client_reads[1] : 0) &&
                s.d_words == mem.writes - old.writes - (peer_on ? mem.client_writes[1] : 0),
            "存储端口计数不符");
    require(tmem.allocated_bytes() == (peer_on ? 16384u : 0u), "确认后分配未归还");
    if (pressure == 3)
      require(mem.client_response_stalls[0] > 0 && s.ack - s.accept > 210, "未压满返回通道");
    if (peer_on) {
      require(
          mem.client_reads[1] && mem.client_writes[1] && (mem.client_lost[0] || mem.client_lost[1]),
          "未形成真实第三方竞争");
      for (unsigned wait = 0; peer.sent != peer.received; ++wait) {
        require(wait < 500, "第三方未排空");
        peer.tick(part.ports[1], false);
        edge(false);
        edge(true);
      }
      tmem.release(peer.h);
    }
    const auto span  = s.last_issue - s.first + 1;
    const auto ticks = s.ack - s.accept;
    std::cout << name << ',' << m << ',' << n << ',' << k << ',' << !r.c.empty() << ',' << skew
              << ',' << peer_on << ',' << pressure << ',' << s.first - s.accept << ',' << span
              << ',' << s.dual << ',' << s.max_dual_run << ',' << s.gap << ',' << ticks << ','
              << 3.0 * m * n * k / span << ',' << 3.0 * m * n * k / ticks << ',' << s.ab_words * 4
              << ',' << s.c_words * 4 << ',' << s.d_words * 4 << ',' << s.broadcasts << ','
              << s.a_conflicts << ',' << s.read_conflicts << ',' << s.write_conflicts << ','
              << s.return_stalls << ',' << s.ab_wait[0] << ',' << s.ab_wait[1] << ',' << s.c_wait[0]
              << ',' << s.c_wait[1] << ',' << s.output_wait[0] + s.output_wait[1] << ','
              << s.sync_wait[0] + s.sync_wait[1] << ',' << s.prefetch_ab_words * 4 << ','
              << s.preloaded_c << ',' << mem.mma_lost << ',' << mem.peer_lost << ','
              << mem.client_max_gap[1] << ',' << s.last_result - s.accept << ','
              << s.commit - s.accept << ',' << s.retire - s.accept << ',' << peer.max_latency << ','
              << mem.client_response_stalls[0] << '\n';
    return s;
  }
};

void suite(Bench& b) {
  auto r = make_request(16, 32, 16, true);
  for (unsigned t : {1u, 7u, 31u, 44u, 76u, 90u, 150u})
    b.abort(r, t);
  require(!Fp16Partition::legal(make_request(8, 32, 16, true)), "不接受 8 行");
  auto invalid     = r;
  invalid.a_source = OperandSource::tmem;
  require(!Fp16Partition::legal(invalid), "非法 TMEM A");
  auto s = b.run("recovery", r, {}, 0, false, false, false);
  b.run("reuse", r, {}, 0, false, false, false);
  require(s.dual == 32 && !s.read_conflicts && !s.write_conflicts, "满宽同步冲突");
  for (unsigned n : {8u, 16u, 24u, 32u}) {
    for (unsigned k : {16u, 32u, 128u}) {
      for (bool load : {false, true}) {
        auto       job   = make_request(16, n, k, load);
        const auto stats = b.run("base", job);
        if (n == 32)
          require(stats.max_dual_run == 32 * k / 16, "满宽未连续发射");
        b.run("copy", job, {.copy_a = true});
        b.run("lock", job, {.lockstep = true});
        b.run("stress", job, {}, 0, true, true);
        job        = make_request(32, n, k, load);
        auto drain = b.run("drain", job, {.overlap = PartitionOverlap::drain});
        auto ahead = b.run("ab", job);
        auto next  = b.run("ab_c", job, {.overlap = PartitionOverlap::ab_c});
        require(!drain.prefetch_ab_words && ahead.prefetch_ab_words && !ahead.preloaded_c &&
                    (load ? next.preloaded_c != 0 : next.preloaded_c == 0),
                "跨块预取未生效");
      }
    }
    b.run("special", make_request(32, n, 48, true, true), {.overlap = PartitionOverlap::ab_c}, 1,
          true, true);
  }
  for (unsigned n : {24u, 32u}) {
    for (unsigned skew : {0u, 1u, 2u, 3u}) {
      auto job = make_request(16, n, 16, true);
      b.run("natural", job, {.order = PairOrder::natural}, skew);
      b.run("swap", job, {.order = PairOrder::swap}, skew);
      b.run("row", job, {}, skew);
    }
    for (bool peer : {false, true}) {
      auto job = make_request(32, n, 32, true);
      for (unsigned d : {4u, 8u, 16u})
        b.run(d == 4   ? "c4"
              : d == 8 ? "c8"
                       : "c16",
              job, {.overlap = PartitionOverlap::ab_c, .c_depth = d}, 0, peer);
      for (bool pressure : {false, true}) {
        b.run("independent", job, {}, 0, peer, pressure);
        b.run("duplicate", job, {.copy_a = true}, 0, peer, pressure);
        b.run("synchronous", job, {.lockstep = true}, 0, peer, pressure);
      }
    }
  }
  auto blocked = make_request(32, 32, 32, true);
  for (bool peer : {false, true}) {
    b.run("blocked", blocked, {.overlap = PartitionOverlap::ab_c, .c_depth = 16}, 0, peer, 3);
    b.run("mixed_prefetch", blocked, {.overlap = PartitionOverlap::ab_c}, 0, peer, 1);
  }
  const auto alternating = make_request(16, 32, 128, true);
  auto       ind         = b.run("alternating", alternating, {}, 0, false, 2);
  auto       sync        = b.run("alternating_lock", alternating, {.lockstep = true}, 0, false, 2);
  require(ind.first < 160 && sync.first >= 160 && ind.ack < sync.ack, "两路独立发射退化");
  for (bool load : {false, true}) {
    auto long_job = make_request(16, 32, 2720, load);
    auto stats    = b.run("long", long_job);
    require(stats.max_dual_run == 5440, "长链未满发");
    b.run("long_peer", long_job, {}, 0, true);
    b.run("capacity", make_request(32, 32, 2048, load), {.overlap = PartitionOverlap::ab_c}, 0,
          true, true);
  }
}
}
int sc_main(int argc, char** argv) {
  try {
    if (argc > 2)
      throw std::invalid_argument("partition_study [partition]");
    Bench b(argc == 2 ? static_cast<unsigned>(std::stoul(argv[1])) : 0);
    std::cout << "case,m,n,k,load,skew,peer,pressure,first,span,dual,max_dual,gap,ack,issue_GFLOPs,"
                 "ack_GFLOPs,ab_B,c_B,d_B,broadcast,a_conflicts,read_conflicts,write_conflicts,"
                 "return_stalls,ab_wait0,ab_wait1,c_wait0,c_wait1,credit_wait,sync_wait,prefetch_B,"
                 "preloaded_c,peer_wins,peer_losses,peer_max_gap,last_result,commit,retire,peer_"
                 "max_latency,port_stalls\n";
    suite(b);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
