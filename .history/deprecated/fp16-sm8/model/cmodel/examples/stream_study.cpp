#include <iostream>
#include <tcmodel/cmodel/tmem_warp.hpp>
#include "partition_workload.hpp"

namespace {
using namespace partition_workload;
struct Bench {
  sc_core::sc_signal<bool>        clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>    pause;
  sc_core::sc_signal<MmaRequest>  input;
  sc_core::sc_signal<MmaResponse> output;
  BankedMemory                    smem{"smem"};
  TensorMemory                    tmem;
  unsigned                        index;
  Fp16Partition                   dut;
  TmemWarpPort                    warp;
  explicit Bench(unsigned p, TensorMemoryConfig cfg)
      : tmem("tmem", cfg, 2),
        index(p),
        dut("partition", smem, tmem, p),
        warp("warp", tmem.partitions[p]) {
    smem.clk(clk);
    smem.reset(reset);
    tmem.clk(clk);
    tmem.reset(reset);
    warp.clk(clk);
    warp.reset(reset);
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
  void cycle() {
    clk = false;
    sc_core::sc_start(1, sc_core::SC_NS);
    clk = true;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void clear() {
    reset = true;
    iv = ready = false;
    pause      = 0;
    cycle();
    require(!ir.read() && !ov.read() && tmem.partitions[index].idle() && !tmem.allocated_bytes() &&
                !warp.results.available(),
            "复位残留");
    reset = false;
  }
  WarpCompletion transfer(WarpTransfer op) {
    require(warp.requests.send(op), "显式请求阻塞");
    for (unsigned t = 0; t < 1000; ++t) {
      cycle();
      WarpCompletion done;
      if (warp.results.receive(done)) {
        require(done.tag == op.tag, "显式标签错误");
        return done;
      }
    }
    throw std::logic_error("显式请求超时");
  }
  // 串行 load-use 与并行的全速搬运分开测量。
  void transfers() {
    clear();
    auto        h = tmem.allocate(128, 99);
    TmemStorage ref;
    auto        rh = ref.allocator.allocate(128, 99);
    std::cout << "width,bytes,load_use,store_ack,stream_B_per_cycle\n";
    for (unsigned width = 1; width <= 128; width *= 2) {
      TmemWarpFragment      f{index, 128 - width, width};
      std::vector<Fp32Bits> regs(f.words());
      for (unsigned j = 0; j < regs.size(); ++j)
        regs[j] = j ^ 0x81234567u;
      ref.store_warp(rh, f, regs);
      auto st = transfer({h, f, regs, 3});
      require(
          st.data.empty() && tmem.snapshot(h, {0, 0, 128, 128}) == ref.load(rh, {0, 0, 128, 128}),
          "warp 写值或区域错误");
      auto       ld      = transfer({h, f, {}, 4});
      const auto latency = ld.available - ld.start;
      require(ld.data == regs && latency == 33 + (width + 1) / 2 + (width >= 64 ? 11 : 0),
              "load-use 校准失败");
      unsigned      sent = 0, returned = 0;
      std::uint64_t first = 0, last = 0;
      // 每个宽度独立测量 31 个连续完成间隔。
      for (unsigned t = 0; returned < 80; ++t) {
        require(t < 10000, "warp 流量超时");
        if (sent < 80 && warp.requests.free())
          warp.requests.send({h, f, {}, sent++});
        cycle();
        WarpCompletion done;
        if (warp.results.receive(done)) {
          require(done.tag == returned && done.data == regs, "warp 流量错序");
          if (returned == 48)
            first = done.available;
          last = done.available;
          ++returned;
        }
      }
      auto rate = 31.0 * f.words() * 4 / (last - first);
      require(rate == (width == 1 ? 128 : 256), "稳定带宽偏离");
      std::cout << width << ',' << 4 * f.words() << ',' << latency << ',' << st.available - st.start
                << ',' << rate << '\n';
    }
    // 另测长时间停收。将测量窗口与积压后的突发排空分开。
    unsigned sent = 0, received = 0;
    for (unsigned t = 0; received < 96; ++t) {
      require(t < 1000, "warp 返回反压后未恢复");
      if (sent < 96 && warp.requests.free())
        warp.requests.send({h, {index, 0, 1}, {}, sent++});
      cycle();
      WarpCompletion done;
      if (t > 150 && warp.results.receive(done))
        require(done.tag == received++ && done.data == ref.load_warp(rh, {index, 0, 1}),
                "反压返回值或标签错误");
    }
    tmem.release(h);
  }
  void run(unsigned m, unsigned n, unsigned steps, bool load, unsigned peer, bool stress,
           unsigned d, unsigned c, unsigned abort_at = 0) {
    clear();
    const auto r   = make_request(m, n, steps * 16, load, stress);
    const auto ref = evaluate_fp16(r.shape, r.a, r.b, r.c, r.mode);
    dut.configure({.c_rows = c, .d_depth = d});
    TmemAllocation h;
    if (peer)
      h = tmem.reserve(90);
    const TmemWarpFragment f{index, 0, 16};
    std::vector<Fp32Bits>  regs(f.words(), peer == 2 ? 0x7fc12345u : 0u);
    input = r;
    iv    = true;
    cycle();
    require(dut.statistics().accepted == 1, "作业拒绝");
    iv                 = false;
    unsigned      sent = 0, received = 0;
    std::uint64_t max_age = 0;
    auto          traffic = [&](bool inject) {
      if (!peer)
        return;
      if (inject && warp.requests.free())
        require(warp.requests.send({h, f, peer == 2 ? regs : std::vector<Fp32Bits>{}, sent++}),
                         "入口阻塞");
      WarpCompletion done;
      if (warp.results.receive(done)) {
        require(done.tag == received++ && (peer == 2 ? done.data.empty() : done.data == regs),
                         "共享端口数据错误");
        max_age = std::max(max_age, done.available - done.start);
      }
    };
    for (unsigned t = 0; !ov.read(); ++t) {
      require(t < 2000 + steps * 1200, "流式死锁");
      if (abort_at && t == abort_at)
        return;
      traffic(true);
      pause = stress ? unsigned((t % 23 < 4) | ((t % 29 >= 21) << 1) | ((t % 19 < 5) << 2) |
                                ((t % 31 < 12) << 3) | ((t % 100 < 62) << 4))
                     : 0u;
      cycle();
    }
    const auto s            = dut.statistics();
    const auto mem          = tmem.partitions[index].statistics();
    auto       check_result = [&] {
      require(ov.read() && !ir.read() && output.read() == MmaResponse{r.shape, ref, r.tag},
                    "逐步结果或退休握手错误");
    };
    for (unsigned i = 0; i < 4; ++i) {
      check_result();
      traffic(false);
      cycle();
    }
    check_result();
    ready = true;
    cycle();
    require(!ov.read() && dut.statistics().retired == 1, "退休错误");
    for (unsigned t = 0; received < sent; ++t) {
      require(t < 1000, "共享端口未排空");
      traffic(false);
      cycle();
    }
    require(tmem.partitions[index].idle(), "TMEM 残留");
    if (peer) {
      require(mem.client_reads[1] + mem.client_writes[1] > 0, "第三方无进展");
      if (peer == 2)
        require(tmem.snapshot(h, {32 * index, 0, 32, 16}) == regs, "共享写未提交");
      tmem.release(h);
    }
    require(!tmem.allocated_bytes() && s.k16_steps == m / 16 * steps &&
                s.c_words == m * n * (steps - !load) && s.d_words == m * n * steps &&
                s.ab_words == (m + m / 16 * n) * steps * 8 && s.d_words == mem.client_writes[0] &&
                s.c_words == mem.client_reads[0] && s.results == s.issued &&
                s.results[0] + s.results[1] == s.d_words / 8 && s.last_result == s.last_issue + 8 &&
                s.ack > s.commit && s.peak_c_rows <= c && s.peak_c_credits <= 8 &&
                s.peak_d_rows <= d && s.peak_d_credits <= d,
            "资源或时序不守恒");
    if (s.fixed_reads)
      require(s.min_slack >= 1 && !s.return_stalls, "C 保证失效");
    else
      require(!s.early_c, "保守路径提前发射");
    if (m == 16 && n == 32 && steps > 1 && !stress && !peer && s.fixed_reads && d >= 10) {
      require(
          s.early_c && s.gap == 16 && s.dual == 32 * steps && s.ack - s.accept == 48 * steps + 22,
          "稳定双发或步间隔退化");
    }
    auto ticks = s.ack - s.accept;
    std::cout << m << ',' << n << ',' << steps << ',' << load << ',' << peer << ',' << stress << ','
              << c << ',' << d << ',' << s.fixed_reads << ',' << ticks << ',' << s.dual << ','
              << s.gap << ',' << s.early_c << ',' << (s.c_words ? int(s.min_slack) : -1) << ','
              << s.peak_c_credits << ',' << s.peak_c_rows << ',' << s.peak_d_credits << ','
              << s.peak_d_rows << ',' << s.c_words << ',' << s.d_words << ','
              << mem.client_reads[1] + mem.client_writes[1] << ',' << max_age << ','
              << 3.0 * m * n * steps * 16 / ticks << '\n';
  }
};
}
int sc_main(int argc, char** argv) {
  try {
    const std::string mode  = argc == 1 ? "full" : argv[1];
    const bool        quick = mode == "--test", fallback = mode == "--rr";
    unsigned          index = argc >= 3 ? static_cast<unsigned>(std::stoul(argv[2])) : 0;
    require(index < 4 && argc <= 3 &&
                (quick || fallback || mode == "--bank32" || mode == "--slow" || mode == "full" ||
                 mode == "--warp"),
            "stream_study [full|--test|--rr|--bank32|--slow|--warp] [0..3]");
    auto cfg =
        fallback || mode == "--bank32" ? TensorMemoryConfig{} : TensorMemoryConfig::blackwell();
    if (mode == "--bank32")
      cfg.arbitration = TmemArbitration::mma_read_first;
    if (mode == "--slow")
      cfg.read_latency = 4;
    Bench b(index, cfg);
    require(b.tmem.partitions[index].fixed_mma_reads() == (!fallback && mode != "--slow"),
            "读预约能力判断错误");
    if (mode == "--warp") {
      b.transfers();
      return 0;
    }
    std::cout << "m,n,steps,load,peer,stress,c_rows,d_depth,fixed,ack,dual,gap,early,min_slack,"
                 "peak_c_credits,peak_c_rows,peak_d_credits,peak_d_rows,c_words,d_words,peer_words,"
                 "peer_max_age,ack_GFLOPs\n";
    for (unsigned abort : {4u, 26u, 41u, 89u})
      b.run(32, 24, 4, true, 1, true, 16, 3, abort);
    for (unsigned m : {16u, 32u})
      for (unsigned n : {8u, 16u, 24u, 32u})
        for (bool load : {false, true})
          for (unsigned peer : {0u, 1u, 2u})
            for (bool stress : {false, true})
              b.run(m, n, quick ? 2 : 4, load, peer, stress, 16, 3);
    for (unsigned d : {8u, 9u, 10u, 12u, 16u})
      for (unsigned c : {3u, 4u, 8u})
        for (bool stress : {false, true})
          b.run(16, 32, quick ? 2 : 16, true, 0, stress, d, c);
    for (unsigned peer : {0u, 1u, 2u})
      b.run(16, 32, quick ? 8 : 128, true, peer, false, 16, 3);
    b.run(16, 32, 1, false, 0, false, 16, 3);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
