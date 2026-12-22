#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>
#include <iostream>
#include <random>
#include <string_view>
#include <tcmodel/cmodel/fp16_sm.hpp>
#include <tcmodel/cmodel/tmem_warp.hpp>
#include <tcmodel/cmodel/tensor_core/fp16_timing.hpp>
#include "../src/pipeline_links.hpp"

namespace {
using namespace tcmodel;
constexpr unsigned parts = 4;
inline void require(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

inline MmaRequest make_request(unsigned m, unsigned n, unsigned k, bool load,
                               bool special = false) {
  MmaRequest r;
  r.tag   = 7;
  r.mode  = load ? AccumulatorMode::accumulate : AccumulatorMode::overwrite;
  r.shape = {m, n, k};
  std::mt19937 rng(20261216 + m * 10000 + n * 100 + k);
  r.a.resize(m * k);
  r.b.resize(k * n);
  auto sample = [&]() {
    const auto bits = rng();
    return static_cast<Fp16Bits>(special ? bits : ((bits & 0x8000u) | (rng() % 0x5000u)));
  };
  std::generate(r.a.begin(), r.a.end(), sample);
  std::generate(r.b.begin(), r.b.end(), sample);
  if (load) {
    r.c.resize(m * n);
    for (auto& v : r.c)
      v = static_cast<Fp32Bits>(special ? rng() : 0x3f000000u + (rng() & 0x7fffffu));
  }
  return r;
}

enum class Traffic {
  idle,
  read,
  write,
  pulse_read,
  pulse_write,
  fixed_read,
  fixed_write,
  split,
  tile_read,
  tile_write
};

struct Work {
  unsigned m = 128, n = 256, steps = 2;
  bool     load = true;
  unsigned traffic_id{}, phase{}, stall{}, pressure{}, side_delay{}, late_word{};
  Traffic traffic() const { return static_cast<Traffic>(traffic_id); }
  static constexpr unsigned fragment = 16, warp_offset = 0;
  unsigned warm() const { return 64 + phase; }
  bool tile() const { return traffic() == Traffic::tile_read || traffic() == Traffic::tile_write; }
  bool fixed() const {
    return tile() || traffic() == Traffic::fixed_read || traffic() == Traffic::fixed_write;
  }
  bool write(unsigned p) const {
    return traffic() == Traffic::tile_write || traffic() == Traffic::write ||
           traffic() == Traffic::pulse_write || traffic() == Traffic::fixed_write ||
           (traffic() == Traffic::split && p % 2);
  }
};

struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool>         clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>     pause;
  sc_core::sc_signal<MmaRequest>   input;
  sc_core::sc_signal<MmaResponse>  output;
  BankedMemory                     smem{"smem", BankedMemoryConfig{.clients = 2}};
  tcmodel::detail::MemoryLinks     side{"side", 128};
  TensorMemory                     tm;
  Fp16Sm                           sm{"sm", smem, tm};
  sc_core::sc_vector<TmemWarpPort> warp{"warp"};

  Work                    work;
  TmemAllocation          other;
  std::array<unsigned, 4> sent{}, done{};
  std::vector<Fp32Bits>   regs, zeros;
  unsigned                t{}, ack{}, warp_end{}, side_sent{}, side_done{};
  std::size_t             other_addr{};
  SC_HAS_PROCESS(Bench);
  explicit Bench(sc_core::sc_module_name name) : sc_module(name), tm("tm") {
    SC_METHOD(tick);
    sensitive << clk.posedge_event();
    dont_initialize();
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
  // 固定压力向上取整到整个 warp 搬运指令。默认 .x16 每笔 512 字。
  unsigned count() const {
    if (work.tile())
      return work.n / work.fragment;
    return (work.n * work.steps + work.fragment - 1) / work.fragment;
  }
  static std::vector<Fp32Bits> pattern(unsigned part, unsigned packet) {
    return std::vector<Fp32Bits>(32 * 16, 0x3f800000u + part * 16 + packet);
  }
  void traffic(unsigned p) {
    if (work.traffic() == Traffic::idle)
      return;
    auto& w      = warp[p];
    bool  active = work.fixed() ? t >= work.warm() && sent[p] < count() : !ack;
    if (work.traffic() == Traffic::pulse_read || work.traffic() == Traffic::pulse_write)
      active &= (t + 7 * p) % 53 == 0;
    if (active && w.requests.free()) {
      unsigned   i      = sent[p]++;
      const auto offset = work.tile() ? i * work.fragment : work.warp_offset;
      require(w.requests.send(
                  {other,
                   {p, offset, work.fragment},
                   work.write(p) ? (work.tile() ? pattern(p, i) : regs) : std::vector<Fp32Bits>{},
                   i}),
              "warp 发送失败");
    }
    WarpCompletion result;
    if (w.results.receive(result)) {
      unsigned   i     = done[p]++;
      const bool valid = work.write(p)
                             ? result.data.empty()
                             : (work.tile() ? result.data == pattern(p, i) : result.data == zeros);
      require(result.tag == i && valid, "warp 完成错误");
      warp_end = t + 1;
    }
  }

  void tick() {
    if (reset.read()) {
      t = ack = warp_end = side_sent = side_done = 0;
      sent = done = {};
      return;
    }
    for (unsigned p = 0; p < parts; ++p)
      traffic(p);
    if (work.pressure) {
      if (t >= work.warm() + work.side_delay && !ack && side.reads.free() >= 32) {
        for (unsigned i = 0; i < 32; ++i) {
          require(side.reads.send({side_sent++, other_addr + 4 * i}), "SMEM 旁路请求失败");
        }
      }
      MemoryResponse r;
      while (side.read_results.receive(r)) {
        require(r.tag < side_sent && r.address == other_addr + 4 * (r.tag % 32) &&
                    r.value == r.tag % 32 + 1,
                "SMEM 旁路数据错误");
        ++side_done;
      }
    }

    ++t;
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
  void run(Work w, unsigned abort = 0, bool skew = false, bool reuse = false) {
    if (!reuse)
      clear();
    else {
      require(work.traffic() == Traffic::idle && !work.pressure, "连续作业只测空载");
      t = ack = 0;
    }
    work   = w;
    auto r = make_request(w.m, w.n, w.steps * 16, w.load, w.stall || skew);
    require(Fp16Sm::legal(r), "非法用例");
    regs.assign(512, 0x44123456u);
    zeros.assign(512, 0);
    other = tm.allocate(w.tile() ? 256 : 32, 2);
    if (w.tile() && !w.write(0))
      for (unsigned p = 0; p < parts; ++p)
        for (unsigned i = 0; i < count(); ++i)
          tm.initialize(other, {32 * p, i * 16, 32, 16}, pattern(p, i));
    while (t + 1 < w.warm())
      cycle();
    input = r;
    iv    = true;
    ready = false;
    edge(false);
    require(ir.read(), "可接收作业未就绪");
    edge(true);
    input = MmaRequest{};
    iv    = false;
    if (w.pressure) {
      std::array<std::uint32_t, 32> pattern{};
      for (unsigned i = 0; i < 32; ++i)
        pattern[i] = i + 1;
      other_addr = smem.allocate(128);
      smem.initialize(other_addr, pattern);
    }
    std::optional<MemoryResponse> held;
    while (!ov.read()) {
      const unsigned now = t - w.warm() + 1;
      require(now < 10000 && !ir.read(), "作业超时或重复接收");
      pause = w.stall && now <= 190 ? 8 : 0;
      if (skew)
        pause = (now >= 40 && now < 96 ? 16u << 10 : 0) | (now % 7 == 0 ? 7u << 5 : 0);
      // 仅在测试台拦下首个确认字。第 99 拍后放回，验证最终补洞仍需逐拍退休。
      auto& q = tm.partitions[0].ports[0].write_results;
      if (w.late_word && !held && now < 99 && q.available() && !q.peek().tag) {
        MemoryResponse item;
        require(q.receive(item), "补洞注入失败");
        held = item;
      }
      cycle();
      if (w.late_word && now == 99) {
        require(held && q.send(*held), "补洞返回失败");
        held.reset();
      }
      if (abort == now) {
        clear();
        return;
      }
    }
    ack               = t - w.warm();
    const auto  s     = sm.statistics();
    const auto& steps = s.instructions;
    require(steps.size() == w.steps && steps.back().ack == ack &&
                s.smem_words == (w.m + w.n) * 8 * w.steps && s.peak_b_pairs <= 12,
            "作业统计错误");
    unsigned peak = 0;
    for (unsigned p = 0; p < 4; ++p) {
      auto&      x     = s.parts[p];
      const auto words = w.m / 4 * w.n;
      require(x.issued == w.n / 2 * w.steps && x.retired == x.issued &&
                  x.c_words == words * (w.steps - !w.load) && x.d_words == words * w.steps &&
                  x.peak_c_rows <= 2 && x.peak_c_credits <= 9 && x.peak_d_credits <= TcIssueController::d_depth &&
                  x.peak_d_rows <= TcIssueController::d_depth,
              "分区事务或信用错误");
      peak = std::max(peak, x.peak_d_rows);
    }
    if (!skew && w.m == 128 && w.n == 256 && !w.traffic_id && !w.pressure && !w.stall)
      require(ack == 45 + Fp16Timing::result_age + 128 * w.steps && s.max_full_run == 128 * w.steps &&
                  steps[0].first == 39 + Fp16Timing::fire_age &&
                  (w.steps == 1 || steps[1].first == 167 + Fp16Timing::fire_age),
              "满宽连续发射退化");
    auto result = output.read();
    require(result.tag == r.tag && result.shape.m == r.shape.m && result.shape.n == r.shape.n &&
                result.shape.k == r.shape.k &&
                result.d == evaluate_fp16_sm(r.shape, r.a, r.b, r.c, r.mode),
            "FP32 逐字对照失败");
    while (sent != done || (work.fixed() && sent[0] < count())) {
      require(t < 20000, "warp 超时");
      cycle();
    }
    const auto both = t - w.warm();
    while (side_sent != side_done) {
      require(t < 21000, "SMEM 旁路超时");
      cycle();
    }
    if (w.tile() && w.write(0))
      for (unsigned p = 0; p < 4; ++p)
        for (unsigned i = 0; i < count(); ++i)
          require(tm.snapshot(other, {32 * p, i * 16, 32, 16}) == pattern(p, i),
                  "warp 写回数据错误");
    if (w.pressure)
      smem.release(other_addr);
    tm.release(other);
    cycle();
    require(ov.read() && output.read() == result && !ir.read() && tm.allocated_bytes() &&
                !smem.statistics().allocated_bytes,
            "输出反压错误");
    ready = true;
    cycle();
    require(
        !ov.read() && !tm.allocated_bytes() && sm.statistics().accepted == sm.statistics().retired,
        "退休泄漏");
    std::cout << w.m << ',' << w.n << ',' << 16 * w.steps << ',' << steps.front().first << ','
              << steps.back().last << ',' << ack << ',' << steps.front().last << ','
              << steps.front().ack << ',' << (w.steps > 1 ? steps[1].first : 0) << ','
              << s.smem_words << ',' << s.peak_b_pairs << ',' << peak << ','
              << (w.fixed() ? both : 0) << ',' << 3.0 * w.m * w.n * 16 * w.steps / ack << '\n';
  }
};
}
int sc_main(int argc, char** argv) {
  try {
    Bench b("bench");
    std::cout << "m,n,k,first,last,ack,first_last,first_ack,next_fire,sm_words,b_peak,d_rows,both,"
                 "GFLOPs\n";
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (mode == "--replay") {
      Work w;
      while (std::cin >> w.n >> w.steps >> w.load >> w.traffic_id >> w.phase >> w.stall >>
             w.pressure >> w.side_delay >> w.late_word)
        b.run(w);
      require(std::cin.eof(), "回放参数错误");
      return 0;
    }
    if (mode == "--test") {
      b.limits();
      for (auto m : {64u, 128u})
        for (auto n : {8u, 24u, 64u, 128u, 256u})
          for (bool load : {false, true})
            b.run({m, n, 3, load}, 0, true);
      for (auto cycle : {1u, 42u, 60u, 169u, 187u, 300u})
        b.run({.traffic_id = 2, .stall = 1, .pressure = 1}, cycle);
      b.run({.n = 8, .steps = 1, .late_word = 1});
      b.run({.n = 8, .steps = 3, .late_word = 1});
      b.run({});
      b.run({64, 24, 4, false}, 0, false, true);
      b.run({.pressure = 1});
      b.run({.traffic_id = 8});
      b.run({.traffic_id = 9});
    } else
      require(mode.empty(), "sm_study [--test|--replay]");
    for (unsigned k : {16, 32, 48, 64, 128, 160, 336})
      b.run({128, 256, k / 16});
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
