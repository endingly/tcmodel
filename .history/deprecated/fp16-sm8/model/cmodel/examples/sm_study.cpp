#include <iostream>
#include <numeric>
#include <tcmodel/cmodel/fp16_sm.hpp>
#include <tcmodel/cmodel/tmem_warp.hpp>
#include <unordered_map>
#include "../src/pipeline_links.hpp"
#include "partition_workload.hpp"

namespace {
using namespace partition_workload;
struct Bench {
  sc_core::sc_signal<bool>         clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>     pause;
  sc_core::sc_signal<MmaRequest>   input;
  sc_core::sc_signal<MmaResponse>  output;
  BankedMemory                     smem{"smem", BankedMemoryConfig{.clients = 2}};
  tcmodel::detail::MemoryLinks     side{"side", 128};
  TensorMemory                     tm;
  Fp16Sm                           sm{"sm", smem, tm};
  sc_core::sc_vector<TmemWarpPort> warp{"warp"};
  bool                             tail_report{}, replay_fixed{}, feed_report{}, reuse_report{};
  bool                             pressure_report{};
  unsigned                         pause_mask{31}, phase{};
  explicit Bench(TensorMemoryConfig cfg = TensorMemoryConfig::blackwell()) : tm("tm", cfg) {
    side.bind(smem, 1);
    smem.clk(clk);
    smem.reset(reset);
    tm.clk(clk);
    tm.reset(reset);
    sm.clk(clk);
    sm.reset(reset);
    sm.in_valid(iv);
    sm.in_ready(ir);
    sm.out_valid(ov);
    sm.out_ready(ready);
    sm.input(input);
    sm.output(output);
    sm.pause(pause);
    warp.init(4, [&](const char* name, std::size_t p) {
      return new TmemWarpPort(name, tm.partitions[p]);
    });
    for (auto& w : warp) {
      w.clk(clk);
      w.reset(reset);
    }
  }
  void edge(bool up) {
    clk = up;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void cycle() {
    edge(false);
    edge(true);
  }
  void clear() {
    reset = true;
    ready = iv = false;
    pause      = 0;
    cycle();
    require(!ir.read() && !ov.read() && !sm.statistics().accepted && !tm.allocated_bytes() &&
                !smem.statistics().allocated_bytes,
            "复位残留");
    for (auto& p : tm.partitions)
      require(p.idle(), "分区未清空");
    reset = false;
  }
  void limits() {
    clear();
    for (auto r : {make_request(16, 32, 16, false), make_request(64, 12, 16, true),
                   make_request(128, 264, 16, true), make_request(128, 256, 352, true),
                   make_request(64, 32, 24, true)})
      require(!Fp16Sm::legal(r), "非法形状");
    auto valid = make_request(128, 256, 336, false);
    require(Fp16Sm::legal(valid), "合法容量边界");
    input     = valid;
    auto busy = tm.allocate(512, 1);
    cycle();
    require(!ir.read(), "TMEM 已满仍接收");
    tm.release(busy);
    cycle();
    require(ir.read(), "TMEM 释放后未恢复");
    valid.a_source = OperandSource::tmem;
    require(!Fp16Sm::legal(valid), "暂不支持 TS");
  }
  Fp16SmStats run(const char* name, const MmaRequest& r, Fp16SmConfig cfg = {},
                  unsigned traffic = 0, unsigned stress = 0, unsigned abort = 0,
                  bool restart = true, bool hot_bank = false) {
    if (restart)
      clear();
    if (replay_fixed)
      cfg.tail = SmTail::fixed;
    sm.configure(cfg);
    const auto [m, n, k] = r.shape;
    const bool ts        = cfg.reuse == SmReuse::ts;
    const auto width     = cfg.command_n ? cfg.command_n : n;
    const auto steps = cfg.command_n ? n / width : k / 16, panels = (width + 31) / 32 * m / 64;
    const auto old       = sm.statistics();
    auto       prev      = smem.statistics().client_reads[0];
    const auto base      = pressure_report ? smem.allocate(128 + 4 * ((m / 64 + n / 8) % 32))
                           : hot_bank      ? smem.allocate(128)
                                           : 0;
    unsigned   side_sent = 0, side_done = 0;
    std::unordered_map<unsigned, std::size_t> pending;
    auto                                      smem_peer = [&](bool active, unsigned t = 0) {
      MemoryResponse ret;
      while (side.read_results.receive(ret)) {
        require(ret.value == 0 && (pressure_report || ret.tag == side_done) &&
                                                         pending.at(ret.tag) == ret.address,
                                                     "SMEM 竞争读返回错误");
        pending.erase(ret.tag);
        ++side_done;
      }
      for (unsigned j = 0; active && j < (pressure_report ? 6u : 1u) && side.reads.free(); ++j) {
        auto addr = base + (pressure_report ? 4 * ((3 * j + 7 * (t / 31)) % 32) : 0);
        pending.emplace(side_sent, addr);
        require(side.reads.send({side_sent++, addr, 0}), "SMEM 竞争读未接收");
      }
    };
    TmemAllocation other;
    if (traffic || pressure_report)
      other = tm.reserve(2026);
    std::array<unsigned, 4> sent{}, received{};
    std::vector<Fp32Bits>   regs(512, traffic == 2 ? 0x44123456u : 0u);
    auto                    transfer = [&](bool active) {
      if (!traffic)
        return;
      for (unsigned p = 0; p < (tail_report ? 1u : 4u); ++p) {
        auto& w = warp[p];
        if (active && w.requests.free())
          require(
              w.requests.send(
                  {other, {p, 0, 16}, traffic == 2 ? regs : std::vector<Fp32Bits>{}, sent[p]++}),
              "warp 入口错误");
        WarpCompletion done;
        if (w.results.receive(done))
          require(
              done.tag == received[p]++ && (traffic == 2 ? done.data.empty() : done.data == regs),
              "warp 返回错误");
      }
    };
    input = r;
    iv    = true;
    ready = false;
    pause = 0;
    edge(false);
    require(ir.read() && !ov.read(), "指令链未接收");
    edge(true);
    iv                    = false;
    const auto bytes      = tm.allocated_bytes();
    const auto cd_columns = std::max(std::size_t{32}, std::bit_ceil(n));
    const auto a_columns  = ts ? std::max(std::size_t{32}, std::bit_ceil(k / 2)) : 0;
    require(bytes == (cd_columns + a_columns) * 512 + (traffic || pressure_report ? 16384 : 0),
            "TMEM 未按整列分配");
    std::size_t peak_in = 0, peak_pending = 0, peak_ack = 0;
    for (unsigned t = 0; !ov.read(); ++t) {
      if (t == abort && abort)
        return {};
      require(t < 5000 + steps * panels * 800, "SM 超时");
      transfer(true);
      if (hot_bank)
        smem_peer(true, t);
      unsigned stop = 0;
      if (stress == 1)
        for (unsigned p = 0; p < 4; ++p) {
          unsigned v    = t + 13 * p + phase;
          unsigned mask = (v % 23 < 4) | ((v % 29 >= 21) << 1) | ((v % 19 < 5) << 2) |
                          ((v % 87 < 24) << 3) | ((v % 101 < 63) << 4);
          stop |= (mask & pause_mask) << (5 * p);
        }
      // 强制分区 0 的右路晚两拍，造成一次 D 同组冲突，再切到只有左路的尾片。
      if (stress == 2 && t < 26)
        stop = 2;
      if ((stress == 8 || stress == 16) && t >= 32 && t < 32 + stress)
        stop = 3;  // 仅 P0 双路在相对拍 33 起停发。
      pause = stop;
      cycle();
      if (pressure_report)
        for (auto& p : tm.partitions) {
          auto& port = p.ports[0];
          peak_in    = std::max(peak_in, port.writes.available());
          peak_ack   = std::max(peak_ack, port.write_results.available());
        }
      require(!ir.read(), "执行中重复接收");
    }
    const auto  s      = sm.statistics();
    const auto& first  = s.instructions.front();
    const auto& last   = s.instructions.back();
    const auto  ticks  = last.ack - s.accept;
    const auto  writes = m * width * steps;
    const auto  reads  = r.c.empty() ? (cfg.command_n ? 0 : writes - m * n) : writes;
    unsigned    a_wait = 0, c_wait = 0, d_wait = 0, c_words = 0, d_words = 0, early = 0,
             peer_words = 0;
    for (unsigned p = 0; p < 4; ++p) {
      auto& x      = s.parts[p];
      auto  mem    = tm.partitions[p].statistics();
      peak_pending = std::max(peak_pending, mem.peak_pending_writes);
      require(x.k16_steps == steps && (x.fixed_reads || (ts && !reads && s.tmem_a_credit_wait)) &&
                  x.min_slack >= 1 && !x.return_stalls && x.issued == x.results &&
                  (x.issued[0] + x.issued[1]) * 8 == writes / 4 && x.c_words == reads / 4 &&
                  x.d_words == writes / 4 && x.peak_c_rows <= 3 && x.peak_c_credits <= 8 &&
                  x.peak_d_rows <= 16 && x.peak_d_credits <= 16 &&
                  x.last_result == x.last_issue + 8 && x.commit < x.ack,
              "分区发射、存储或时序错误");
      if (restart)
        require(mem.client_reads[0] == x.c_words + s.tmem_a_words / 4 &&
                    mem.client_writes[0] == x.d_words,
                "物理 TMEM 计数错误");
      auto peer = mem.client_reads[1] + mem.client_writes[1];
      if (traffic)
        require((peer > 0) == (!tail_report || !p), "第三方流量分区错误");
      if (cfg.tail != SmTail::fixed)
        require(x.issued[0] == x.issued[1], "尾块未均分");
      peer_words += static_cast<unsigned>(peer);
      c_words += x.c_words;
      d_words += x.d_words;
      early += x.early_c;
      for (unsigned i = 0; i < 2; ++i) {
        a_wait += x.ab_wait[i];
        c_wait += x.c_wait[i];
        d_wait += x.output_wait[i];
      }
    }
    const auto ab     = smem.statistics();
    const auto aw     = cfg.reuse == SmReuse::none
                            ? panels * 64 * 8 * steps
                            : m * 8 * (cfg.reuse == SmReuse::collector ? 1 : steps);
    const auto copies = cfg.reuse == SmReuse::none || cfg.reuse == SmReuse::a ? m / 64 : 1;
    require(
        s.a_words == (ts ? 0 : aw) && s.tmem_a_words == (ts ? aw : 0) &&
            s.b_words == copies * width * 8 * steps * (cfg.unicast_b ? 4 : 1) &&
            ab.client_reads[0] - prev == s.a_words + s.b_words && s.instructions.size() == steps &&
            s.barriers == steps * (cfg.drain_panels ? panels : 1) && s.accepted == old.accepted + 1,
        "物理 SMEM 或指令计数错误");
    const auto extra = cfg.tail == SmTail::rows ? (n % 32 == 24 ? 8 : n % 32) : 0;
    require(s.peak_b_stage_words <= (cfg.unicast_b ? 32u : 16u), "B 返回级超量");
    require(s.local_b_words == 4 * copies * (width + extra) * 8 * steps, "本地 B 写量错误");
    unsigned total = 0, gap = 0;
    for (unsigned i = 0; i <= 8; ++i)
      total += s.issue_cycles[i] * i;
    require(total * 8 == writes &&
                std::accumulate(s.issue_cycles.begin(), s.issue_cycles.end(), 0u) == ticks,
            "发射直方图不守恒");
    for (unsigned i = 0; i < steps; ++i) {
      auto& inst = s.instructions[i];
      require(inst.first <= inst.last && inst.ack >= inst.last + 14, "提前确认");
      if (i) {
        auto& prior = s.instructions[i - 1];
        require(inst.first >= prior.ack + (cfg.command_n && r.c.empty() ? 1 : 3), "跨指令依赖错误");
        gap = std::max(gap, static_cast<unsigned>(inst.first - prior.last - 1));
      }
    }
    const MmaResponse ref{r.shape, evaluate_fp16_sm(r.shape, r.a, r.b, r.c, r.mode, r.a_source),
                          r.tag};
    for (unsigned i = 0; i < 3; ++i) {
      require(ov.read() && output.read() == ref && !ir.read() && tm.allocated_bytes() == bytes,
              "FP32 结果、标签或反压错误");
      transfer(false);
      cycle();
    }
    ready = true;
    cycle();
    auto retired = sm.statistics();
    require(!ov.read() && retired.retired == s.accepted && retired.response_stalls == 3 &&
                retired.retire == last.ack + 4,
            "退休时序错误");
    for (unsigned i = 0; received != sent; ++i) {
      require(i < 1000, "warp 排空超时");
      transfer(false);
      cycle();
    }
    if (hot_bank) {
      for (unsigned i = 0; side_done != side_sent; ++i) {
        require(i < 1000, "SMEM 竞争端排空超时");
        smem_peer(false);
        cycle();
      }
      require(ab.client_reads[1] && smem.statistics().client_reads[1] == side_done,
              "SMEM 竞争计数错误");
    }
    if (hot_bank || pressure_report)
      smem.release(base);
    for (unsigned p = 0; p < 4; ++p) {
      require(tm.partitions[p].idle(), "残留 TMEM 事务");
      if (traffic == 2 && sent[p])
        require(tm.snapshot(other, {32 * p, 0, 32, 16}) == regs, "warp 写入错误");
    }
    if (traffic || pressure_report)
      tm.release(other);
    require(!tm.allocated_bytes(), "TMEM 释放错误");
    const auto span = last.last - first.first + 1;
    double     work = 3.0 * m * n * k;
    if (pressure_report) {
      require(s.buffer_words == (cfg.feed == SmFeed::buffered ? 512 * steps : 0), "B 暂存写量错误");
      if (cfg.feed == SmFeed::buffered)
        require(s.fetch_beats == steps * n / 2, "2A+2B 请求守恒错误");
      if (cfg.feed == SmFeed::paired_rows && m == 128 && n == 256)
        require(s.fetch_beats == steps * 144, "双组装填拍数错误");
      unsigned collisions = 0, conflicts = 0, cooldown = 0;
      for (auto& p : s.parts) {
        collisions += p.a_conflicts;
        conflicts += p.write_conflicts;
        cooldown += p.cooldown;
      }
      require(s.fetch_span == s.fetch_beats + s.slot_wait + s.fetch_credit_wait + s.buffer_wait &&
                  s.last_b <= ticks && pending.empty(),
              "装填跨度或竞争端计数错误");
      std::cout << name << ',' << m << ',' << n << ',' << k << ',' << !r.c.empty() << ',' << traffic
                << ',' << hot_bank << ',' << (stress ? pause_mask : 0) << ',' << phase << ','
                << static_cast<unsigned>(cfg.reuse) << ',' << static_cast<unsigned>(cfg.feed) << ','
                << first.first - s.accept << ',' << first.last - s.accept << ','
                << first.ack - s.accept << ',' << last.last - s.accept << ',' << ticks << ','
                << work / ticks << ',' << s.max_full_run << ',' << gap << ',' << s.fetch_beats
                << ',' << s.fetch_span << ',' << s.last_b << ',' << s.slot_wait << ',' << s.slot_a
                << ',' << s.slot_b << ',' << s.slot_single;
      for (auto t : s.last_blocker)
        std::cout << ',' << t;
      std::cout << ',' << s.fetch_credit_wait << ',' << s.return_port_wait << ',' << a_wait << ','
                << c_wait << ',' << d_wait << ',' << collisions << ',' << conflicts << ','
                << cooldown << ',' << s.max_lane_skew << ',' << s.max_ack_skew << ','
                << s.a_words * 4 << ',' << s.b_words * 4 << ',' << peer_words << ','
                << ab.client_reads[1] << ',' << static_cast<unsigned>(cfg.write) << ',' << peak_in
                << ',' << peak_pending << ',' << peak_ack << ',' << s.buffer_wait << ','
                << s.buffer_words * 4 << ',' << s.first_step_span << ',' << s.first_step_last_b
                << ',' << cfg.start_b << ',' << s.issue_cycles[8] << '\n';
      return s;
    }
    if (reuse_report) {
      static constexpr const char* labels[] = {"none", "a", "ab", "collector", "ts"};
      std::cout << name << ',' << m << ',' << n << ',' << k << ',' << cfg.command_n << ','
                << !r.c.empty() << ',' << labels[static_cast<unsigned>(cfg.reuse)] << ','
                << static_cast<unsigned>(cfg.feed) << ',' << first.first - s.accept << ','
                << last.last - s.accept << ',' << ticks << ',' << work / ticks << ','
                << s.issue_cycles[8] << ',' << s.max_full_run << ',' << gap << ',' << s.fetch_beats
                << ',' << s.slot_wait << ',' << s.fetch_credit_wait << ',' << s.return_port_wait
                << ',' << a_wait << ',' << c_wait << ',' << d_wait << ',' << 4 * s.a_words << ','
                << 4 * s.b_words << ',' << 4 * s.local_b_words << ',' << 4 * s.tmem_a_words << ','
                << s.tmem_a_cycles << ',' << (cd_columns + a_columns) * 512 << ',' << 4 * c_words
                << ',' << 4 * d_words << ',' << peer_words << ',' << ab.client_reads[1] << ','
                << s.max_lane_skew << ',' << s.max_ack_skew << '\n';
      return s;
    }
    if (feed_report) {
      unsigned beats = 0;
      for (unsigned col = 0; col < n; col += 32) {
        const unsigned     width     = std::min(32u, static_cast<unsigned>(n) - col);
        constexpr unsigned cost[][4] = {{24, 32, 32, 32},
                                        {20, 24, 28, 32},
                                        {20, 24, 28, 32},
                                        {18, 20, 22, 24},
                                        {18, 20, 22, 32}};
        beats += cost[static_cast<unsigned>(cfg.feed)][width / 8 - 1];
      }
      require(s.fetch_beats == beats * (m / 64) * steps, "装填拍数错误");
      std::cout << name << ',' << m << ',' << n << ',' << k << ',' << !r.c.empty() << ','
                << static_cast<unsigned>(cfg.feed) << ',' << first.first - s.accept << ','
                << last.last - s.accept << ',' << ticks << ',' << work / ticks << ','
                << s.issue_cycles[8] << ',' << s.max_full_run << ',' << gap << ',' << s.fetch_beats
                << ',' << s.fetch_credit_wait << ',' << s.return_port_wait << ',' << s.slot_wait
                << ',' << s.max_lane_skew << ',' << s.max_issue_skew << ',' << s.max_ack_skew << ','
                << a_wait << ',' << c_wait << ',' << d_wait << ',' << 4 * s.a_words << ','
                << 4 * s.b_words << ',' << 4 * s.local_b_words << ',' << 4 * s.peak_b_stage_words
                << ',' << ab.bank_conflicts << ',' << ab.client_reads[1] << ',' << peer_words
                << '\n';
      return s;
    }
    if (tail_report) {
      unsigned conflicts = 0, broadcasts = 0;
      for (auto& part : s.parts) {
        conflicts += part.a_conflicts;
        broadcasts += part.broadcasts;
      }
      const auto& x = s.parts[0];
      std::cout << name << ',' << m << ',' << n << ',' << k << ',' << !r.c.empty() << ','
                << static_cast<unsigned>(cfg.tail) << ',' << traffic << ',' << stress << ','
                << cfg.drain_panels << ',' << cfg.unicast_b << ',' << x.issued[0] << ','
                << x.issued[1] << ',' << ticks << ',' << work / ticks << ',' << s.issue_cycles[8]
                << ',' << s.max_lane_skew << ',' << s.max_issue_skew << ',' << s.max_ack_skew << ','
                << s.slot_wait << ',' << a_wait << ',' << c_wait << ',' << d_wait << ','
                << conflicts << ',' << broadcasts << ',' << 4 * s.a_words << ',' << 4 * s.b_words
                << ',' << 4 * s.local_b_words << ',' << peer_words << ',' << ab.client_reads[1]
                << '\n';
      return s;
    }
    std::cout << name << ',' << m << ',' << n << ',' << k << ',' << !r.c.empty() << ','
              << cfg.drain_panels << ',' << cfg.unicast_b << ',' << traffic << ',' << stress << ','
              << first.first - s.accept << ',' << first.last - s.accept << ','
              << first.ack - s.accept << ',' << (steps > 1 ? s.instructions[1].first - s.accept : 0)
              << ',' << last.last - s.accept << ',' << ticks << ',' << gap << ',' << s.barriers
              << ',' << s.issue_cycles[8] << ',' << s.max_full_run << ',' << s.issue_cycles[0]
              << ',' << s.slot_wait << ',' << a_wait << ',' << c_wait << ',' << d_wait << ','
              << early << ',' << 4 * s.a_words << ',' << 4 * s.b_words << ',' << 4 * c_words << ','
              << 4 * d_words << ',' << peer_words << ',' << work / span << ',' << work / ticks
              << '\n';
    return s;
  }
  void pressure(unsigned mode, bool quick) {
    pressure_report = true;
    std::cout << "case,m,n,k,load,warp,hot,pause,phase,reuse,feed,first,last0,ack0,last,ack,GFLOPs,"
                 "max_eight,gap,fetch,span,last_b,slot_wait,slot_a,slot_b,single,p0,p1,p2,p3,"
                 "credit,ret,ab_wait,c_wait,d_wait,a_conflicts,d_conflicts,cooldown,skew,ack_skew,"
                 "a_B,b_B,peer_words,smem_peer_words,write,peak_in,peak_pending,peak_ack,buffer_"
                 "wait,buffer_B,span0,last_b0,start_b,eight\n";
    if (mode == 20) {
      for (unsigned k : {16u, 32u})
        for (auto feed : {SmFeed::packed_tail, SmFeed::paired_rows, SmFeed::buffered}) {
          auto r   = make_request(128, 256, k, true);
          auto cfg = Fp16SmConfig{.feed = feed, .reuse = SmReuse::ab};
          if (feed != SmFeed::packed_tail)
            for (unsigned count : {8u, 10u, 12u, 14u, 16u}) {
              cfg.start_b = count;
              auto trial  = run("target", r, cfg);
              if (count == (feed == SmFeed::buffered ? 12 : 16))
                require(trial.max_full_run == 512 && trial.issue_cycles[8] == 512 * k / 16,
                        "推迟首发后未能持续满发");
            }
          cfg.start_b = 0;
          auto s      = run("target", r, cfg);
          if (feed == SmFeed::packed_tail)
            require(s.max_full_run == 512 && s.issue_cycles[8] == 512 * k / 16, "对照满发不足");
        }
      return;
    }
    auto run_pair = [&](const char* name, unsigned m, unsigned n, unsigned flags, unsigned mask,
                        unsigned offset) {
      const auto r       = make_request(m, n, 48, (n / 8 + 5) % 2, (n / 8 + m / 64 + 4) % 3 == 0);
      pause_mask         = mask;
      phase              = offset;
      const auto traffic = (flags & 4) ? 1 + (n / 8 + m / 64 + 4) % 2 : 0;
      for (auto reuse : {SmReuse::none, SmReuse::ab}) {
        auto cfg = Fp16SmConfig{.feed = SmFeed::packed_tail, .reuse = reuse};
        if (mode == 10 || mode == 11)
          cfg.write = SmWrite::exact;
        if (mode == 12 || mode == 13)
          cfg.write = SmWrite::queued;
        if (mode == 14 || mode == 15) {
          if (reuse == SmReuse::none)
            continue;
          cfg.feed = SmFeed::paired_rows;
        }
        if (mode == 16 || mode == 17 || mode == 21 || mode == 22) {
          if (reuse == SmReuse::none || m != 128 || n < 128)
            continue;
          cfg.feed = SmFeed::buffered;
          if (mode >= 21)
            cfg.start_b = 12;
        }
        if (mode == 18 || mode == 19)
          cfg.write = SmWrite::queued;
        if (mode == 19) {
          if (reuse == SmReuse::none)
            continue;
          cfg.feed = SmFeed::paired_rows;
        }
        if (quick && n == 256)
          for (unsigned abort : {8u, 61u, 110u, 310u})
            run("reset", r, cfg, traffic, flags & 1, abort, true, flags & 2);
        run(name, r, cfg, traffic, flags & 1, 0, true, flags & 2);
      }
    };
    for (unsigned n = 8; n <= 256; n += 8)
      for (unsigned m : {64u, 128u}) {
        if (quick && n != 16 && n != 40 && n != 256)
          continue;
        if (mode < 8)
          run_pair("grid", m, n, mode, 31, 0);
        if (mode == 8)
          for (unsigned mask : {3u, 4u, 8u, 16u, 15u, 24u})
            run_pair("cut", m, n, 7, mask, 0);
        if (mode == 18)
          for (unsigned offset : {11u, 37u, 67u})
            run_pair("shift", m, n, 7, 31, offset);
        if (mode >= 10 && mode != 18)
          run_pair(mode % 2 ? "mixed" : "clean", m, n, mode % 2 ? 7 : 0, 31, 0);
        if (mode == 9)
          for (unsigned offset : {11u, 37u, 67u})
            run_pair("shift", m, n, 7, 31, offset);
      }
  }
  void reuse(bool quick) {
    reuse_report = tail_report = true;
    using R                    = SmReuse;
    auto config                = [](R reuse, unsigned sub = 0, SmFeed feed = SmFeed::packed_tail) {
      return Fp16SmConfig{.feed = feed, .reuse = reuse, .command_n = sub};
    };
    auto small = make_request(64, 24, 16, true);
    for (auto bad : {config(R::collector), config(R::ab, 6), config(R::a, 8), config(R::ts, 8),
                     Fp16SmConfig{.unicast_b = true, .reuse = R::a},
                     Fp16SmConfig{.drain_panels = true, .reuse = R::ab}}) {
      require(!Fp16Sm::legal(small, bad), "非法候选可接收");
      bool rejected = false;
      try {
        sm.configure(bad);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "非法候选可配置");
    }
    require(!Fp16Sm::legal(small, config(R::collector, 16)) &&
                !Fp16Sm::legal(make_request(64, 24, 32, true), config(R::collector, 8)) &&
                !Fp16Sm::legal(small, config(R::ts)),
            "非法共享或来源");
    auto ts        = config(R::ts);
    auto limit     = make_request(128, 256, 512, true);
    limit.a_source = OperandSource::tmem;
    auto over      = make_request(64, 8, 528, true);
    over.a_source  = OperandSource::tmem;
    require(Fp16Sm::legal(limit, ts) && !Fp16Sm::legal(limit) && !Fp16Sm::legal(over, ts),
            "TS 容量边界");
    clear();
    sm.configure(ts);
    input     = limit;
    auto peer = tm.reserve(200);
    cycle();
    require(!ir.read() && tm.allocated_bytes() == 16384, "TS 预留失败仍接收");
    tm.release(peer);
    cycle();
    require(ir.read(), "TS 未恢复");
    std::cout << "case,m,n,k,command_n,load,reuse,feed,first,last,ack,ack_GFLOPs,eight,max_eight,"
                 "gap,fetch,slot_wait,credit_wait,return_wait,ab_wait,c_wait,d_wait,a_B,b_B,local_"
                 "b_B,tmem_a_B,tmem_a_cycles,tmem_alloc_B,c_B,d_B,peer_words,smem_peer_words,max_"
                 "lane_skew,max_ack_skew\n";
    for (unsigned m : {64u, 128u})
      for (unsigned n = 8; n <= 256; n += 8) {
        if (quick && n > 40 && n != 56 && n != 256)
          continue;
        auto r = make_request(m, n, 32, true);
        for (auto reuse : {R::none, R::a, R::ab}) {
          auto cfg = config(reuse);
          auto x   = run("grid", r, cfg);
          if (m == 128 && n == 256)
            require(x.max_full_run == 512 && x.issue_cycles[8] == 1024, "满宽发射中断");
          if (!quick) {
            run("serial", r, config(reuse, 0, SmFeed::serial));
            run("hot", r, cfg, 0, 0, 0, true, true);
          }
        }
      }
    std::array<std::array<bool, 257>, 2> seen{};
    for (unsigned m : {64u, 128u})
      for (unsigned sub : {8u, 16u, 24u, 40u, 64u})
        for (unsigned count : {2u, 3u, 4u}) {
          if (quick && (sub == 16 || sub == 64 || count != 3))
            continue;
          auto r = make_request(m, sub * count, 16, true);
          run("split", r, config(R::ab, sub));
          run("split", r, config(R::collector, sub));
          auto& wide = seen[m / 64 - 1][sub * count];
          if (!wide)
            run("wide", r, config(R::ab));
          wide = true;
        }
    for (unsigned m : {64u, 128u})
      for (unsigned n : {8u, 16u, 24u, 32u, 48u, 56u, 128u, 256u})
        for (unsigned k : {16u, 32u, 128u}) {
          if (quick && (k != 32 || (n > 24 && n != 256)))
            continue;
          auto r = make_request(m, n, k, true);
          for (auto reuse : {R::ab, R::ts}) {
            r.a_source = reuse == R::ts ? OperandSource::tmem : OperandSource::smem;
            auto cfg   = config(reuse);
            run("source", r, cfg);
            if (k == 32) {
              run("read", r, cfg, 1);
              run("write", r, cfg, 2);
              run("contended", r, cfg, 1, 0, 0, true, true);
            }
          }
        }
    if (!quick)
      run("limit", limit, ts);
    for (auto reuse : {R::a, R::ab, R::collector, R::ts}) {
      for (auto order :
           {SmFeed::serial, SmFeed::paired, SmFeed::striped, SmFeed::packed, SmFeed::packed_tail}) {
        if (quick && order != SmFeed::packed_tail)
          continue;
        bool bundle = reuse == R::collector;
        auto cfg    = config(reuse, bundle ? 56 : 0, order);
        auto r      = make_request(128, bundle ? 168 : 56, bundle ? 16 : 48, false, true);
        if (reuse == R::ts)
          r.a_source = OperandSource::tmem;
        for (auto t : {5u, 34u, 96u})
          run("reset", r, cfg, 2, 1, t);
        run("mixed", r, cfg, 2, 1, 0, true, true);
        r.mode = AccumulatorMode::accumulate;
        r.c.resize(r.shape.m * r.shape.n, 0x3f800000u);
        run("pause", r, cfg, 1, 16);
      }
    }
  }
  void feeds(bool quick) {
    feed_report = true;
    tail_report = true;  // 保持与尾块实验相同的 P0 竞争范围。
    for (auto bad : {Fp16SmConfig{false, true, SmTail::columns, SmFeed::packed},
                     Fp16SmConfig{false, false, SmTail::rows, SmFeed::paired},
                     Fp16SmConfig{false, false, SmTail::columns, static_cast<SmFeed>(99)},
                     Fp16SmConfig{false, false, static_cast<SmTail>(9)}}) {
      bool rejected = false;
      try {
        sm.configure(bad);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "非法装填配置");
    }
    std::cout
        << "case,m,n,k,load,feed,first,last,ack,GFLOPs,eight,max_eight,gap,fetch,"
           "credit_wait,return_wait,slot_wait,lane_skew,issue_skew,ack_skew,ab_wait,c_wait,"
           "d_wait,a_B,b_B,local_b_B,peak_stage_B,bank_conflicts,smem_peer_words,peer_words\n";
    for (auto feed :
         {SmFeed::serial, SmFeed::paired, SmFeed::striped, SmFeed::packed, SmFeed::packed_tail}) {
      Fp16SmConfig cfg;
      cfg.feed = feed;
      for (unsigned m : {64u, 128u})
        for (unsigned n = 8; n <= 256; n += 8) {
          if (quick && n > 64 && n != 112 && n != 256)
            continue;
          auto r     = make_request(m, n, 32, true);
          auto clean = run("grid", r, cfg);
          require(!clean.max_lane_skew && !clean.max_ack_skew, "无竞争分区进度差");
          if (n == 256 && m == 128 && feed == SmFeed::serial)
            require(
                clean.max_full_run == 512 && clean.instructions.back().ack - clean.accept == 1078,
                "默认满宽基线变化");
          if (quick && n != 24 && n != 56 && n != 112)
            continue;
          run("hot", r, cfg, 0, 0, 0, true, true);
          if (n <= 64 || n == 256) {
            run("write", r, cfg, 2);
            run("overwrite", make_request(m, n, 32, false), cfg);
          }
        }
      for (unsigned n : {8u, 16u, 24u, 32u, 40u, 48u, 56u, 256u}) {
        auto r = make_request(128, n, 48, true, true);
        run("reset", r, cfg, 2, 1, 19);
        run("mixed", r, cfg, 2, 1);
        if (!quick) {
          run("short", make_request(128, n, 16, true), cfg);
          run("long", make_request(128, n, 128, true), cfg);
        }
      }
    }
  }
  void tails(bool quick) {
    tail_report = true;
    std::cout << "case,m,n,k,load,map,p0_peer,stress,drain,unicast,left,right,ack,GFLOPs,eight,"
                 "lane_skew,issue_skew,ack_skew,slot_wait,ab_wait,c_wait,d_wait,a_conflicts,"
                 "broadcasts,a_B,b_B,local_b_B,peer_words,smem_peer_words\n";
    for (auto mode : {SmTail::fixed, SmTail::columns, SmTail::rows}) {
      Fp16SmConfig cfg{false, false, mode};
      for (unsigned m : {64u, 128u})
        for (unsigned n = 8; n <= 256; n += 8) {
          if (quick && n > 64 && n != 248 && n != 256)
            continue;
          auto r     = make_request(m, n, 32, true);
          auto clean = run("grid", r, cfg);
          require(!clean.max_lane_skew && !clean.max_ack_skew, "无干预时分区未同步");
          if (!quick || (m == 128 && n == 56))
            run("hot", r, cfg, 0, 0, 0, true, true);
          if (quick)
            continue;
          run("read", r, cfg, 1);
          run("write", r, cfg, 2);
          run("overwrite", make_request(m, n, 32, false), cfg);
        }
      for (unsigned n : {8u, 16u, 24u, 40u, 48u, 56u}) {
        auto r = make_request(128, n, 48, true, true);
        run("reset", r, cfg, 2, 1, 37);
        run("mixed", r, cfg, 2, 1);
        run("drain", r, {true, true, mode}, 0, 2);
      }
      for (unsigned delay : {8u, 16u})
        run("pause", make_request(128, 256, 32, true), cfg, 0, delay);
    }
  }
};
}
int sc_main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--pressure-test") {
      Bench b;
      auto  bad = make_request(64, 128, 16, true);
      require(!Fp16Sm::legal(bad, {.feed = SmFeed::buffered, .reuse = SmReuse::ab}) &&
                  !Fp16Sm::legal(bad, {.feed = SmFeed::paired_rows}) &&
                  !Fp16Sm::legal(bad, {.write = static_cast<SmWrite>(99)}),
              "非法压力配置");
      for (unsigned mode : {7u, 11u, 13u, 14u, 15u, 16u, 17u, 19u, 20u, 21u})
        b.pressure(mode, true);
      return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--pressure") {
      unsigned mode = std::stoul(argv[2]);
      require(mode <= 22, "压力选择越界");
      Bench b;
      b.pressure(mode, false);
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--ts-credit-test") {
      auto cfg      = TensorMemoryConfig::blackwell();
      cfg.mma_width = 1;
      Bench b(cfg);
      auto  r    = make_request(128, 8, 16, false);
      r.a_source = OperandSource::tmem;
      auto s     = b.run("narrow", r, {.reuse = SmReuse::ts});
      require(s.tmem_a_credit_wait > 0, "TS 未触发请求信用反压");
      return 0;
    }
    const bool quick = argc == 2 && std::string(argv[1]) == "--test";
    const bool tail =
        argc == 2 && (std::string(argv[1]) == "--tail" || std::string(argv[1]) == "--tail-test");
    const bool fixed = argc == 2 && std::string(argv[1]) == "--fixed";
    const bool feed =
        argc == 2 && (std::string(argv[1]) == "--feed" || std::string(argv[1]) == "--feed-test");
    const bool reuse =
        argc == 2 && (std::string(argv[1]) == "--reuse" || std::string(argv[1]) == "--reuse-test");
    require(quick || tail || fixed || feed || reuse || argc == 1,
            "sm_study "
            "[--test|--fixed|--tail|--tail-test|--feed|--feed-test|--reuse|--reuse-test|--ts-"
            "credit-test]");
    Bench b;
    b.replay_fixed = fixed;
    b.limits();
    if (reuse) {
      b.reuse(std::string(argv[1]) == "--reuse-test");
      return 0;
    }
    if (feed) {
      b.feeds(std::string(argv[1]) == "--feed-test");
      return 0;
    }
    if (tail) {
      b.tails(std::string(argv[1]) == "--tail-test");
      return 0;
    }
    std::cout
        << "case,m,n,k,load,drain,unicast,peer,stress,first,last0,ack0,first1,last,ack,gap,"
           "barriers,eight,max_eight,idle,slot_wait,ab_wait,c_wait,d_wait,early,a_B,b_B,c_B,d_B,"
           "peer_words,span_GFLOPs,ack_GFLOPs\n";
    static_assert(Fp16SmConfig{}.tail == SmTail::columns);
    auto target = make_request(128, 256, 32, true);
    for (unsigned t : {2u, 29u, 60u, 545u, 600u})
      b.run("reset", target, {}, 1, false, t);
    for (auto d : {false, true})
      for (auto u : {false, true}) {
        auto x = b.run("target", target, {d, u});
        if (!d && !u)
          require(x.max_full_run == 512 && x.issue_cycles[8] == 1024, "满宽未连续双发");
      }
    for (unsigned m : {64u, 128u})
      for (unsigned n = 8; n <= 256; n += 8) {
        if (quick && n > 64 && n != 248 && n != 256)
          continue;
        for (auto d : {false, true})
          b.run("grid", make_request(m, n, 32, false), {d, false});
      }
    for (unsigned n : {8u, 24u, 40u, 48u, 56u, 256u}) {
      b.run("stalls", make_request(128, n, 32, true, true), {}, 2, true);
      b.run("unicast_tail", make_request(128, n, 32, false), {false, true});
    }
    for (unsigned m : {64u, 128u})
      for (unsigned n : {40u, 48u})
        for (unsigned stress : {1u, 2u})
          b.run("drain_tail", make_request(m, n, 32, true), {true, false}, 0, stress);
    for (unsigned peer : {1u, 2u})
      b.run("peer", target, {}, peer);
    b.run("short", make_request(128, 256, 16, false));
    b.run("repeat", target, {}, 0, false, 0, false);
    if (!quick) {
      b.run("long", make_request(128, 256, 336, true));
      for (unsigned n : {8u, 24u, 40u, 48u, 56u, 256u})
        b.run("skew", make_request(128, n, 32, true), {}, 0, true);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
