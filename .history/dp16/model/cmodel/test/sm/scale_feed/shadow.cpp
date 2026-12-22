#include <algorithm>
#include <bit>
#include <iostream>
#include <string>
#include <tcmodel/cmodel/sm/tc_sm_datapath.hpp>
#include <tcmodel/cmodel/tmem_warp.hpp>
#include "tensor_core/scale_feed/scale_feed.hpp"

namespace {
using namespace tcmodel;
using namespace tcmodel::resident;
using Words = std::vector<std::uint32_t>;
using Side  = TcScaleLayout::Operand;

void check(bool ok, const char* reason) {
  if (!ok)
    throw std::logic_error(reason);
}
template <class Fn>
void reject(Fn fn) {
  try {
    fn();
  } catch (const std::logic_error&) {
    return;
  }
  throw std::logic_error("错误输入没有被拒绝");
}

struct Case {
  unsigned    n, steps, format, odd;
  std::string mode;
  ScalePolicy policy;
  bool overwrite() const { return mode == "overwrite" || mode == "overlap"; }
  unsigned groups() const { return format == 3 ? 4 : format; }
  TcScaleType type() const { return format == 3 ? TcScaleType::ue4m3 : TcScaleType::ue8m0; }
  unsigned id(unsigned s, bool right) const {
    return (right ? s / 4 + 1 : s) % (4 / groups()) * groups();
  }
  // 从逻辑行列生成检查值，故意让未选择的字节也不相同。
  unsigned word(unsigned s, bool right, unsigned i) const {
    unsigned word = 0;
    for (unsigned b = 0; b < 4; ++b) {
      unsigned v = (i * 73 + s * 41 + right * 103 + b * 29) & (format == 3 ? 127u : 255u);
      word |= v << (8 * b);
    }
    return word;
  }
  unsigned expected(unsigned s, bool right, unsigned i) const {
    const auto mask = 0xffffffffu >> (32 - 8 * groups());
    return (word(s, right, i) >> (8 * id(s, right))) & mask;
  }
  TcInstruction raw(unsigned s) const {
    auto       r = make_fp16_ss(128, n, s * 4096, 21 * 4096 + s * 8192, {0, 0}, s || !overwrite());
    const auto input = format == 1 ? TcType::e4m3 : TcType::e2m1;
    r.kind           = format == 1                    ? TcKind::mxf8f6f4
                       : format == 2 && mode != "nv2" ? TcKind::mxf4
                                                      : TcKind::mxf4nvf4;
    TcInstructionDescriptor d{r.kind, input, input, TcType::f32, 128, n};
    d.scale_type    = type();
    d.scale_a_id    = id(s, false);
    d.scale_b_id    = id(s, true);
    r.idesc         = d.encode();
    r.scale         = groups() == 4 ? TcScale::block16 : TcScale::block32;
    r.scale_a       = 256 + odd + s * 12;
    r.scale_b       = *r.scale_a + 4;
    r.disable_count = 0;
    return r;
  }
};

void check_layout() {
  for (unsigned format = 1; format <= 4; ++format) {
    Case c{256, 16, format, 0, "main", ScalePolicy::interleave};
    for (unsigned s = 0; s < 16; ++s) {
      const auto raw = c.raw(s);
      check(decode_tc_early12(raw).status == TcDecodeStatus::unsupported, "白名单泄漏");
      const TcScaleLayout l(raw);
      for (unsigned p = 0; p < 4; ++p)
        for (auto x : {Side::a, Side::b})
          for (unsigned i = 0; i < (x == Side::a ? 128u : 256u); ++i) {
            const auto address = l.address(p, x, i);
            check(address.lane == p * 32 + i % 32 &&
                      address.column == (x == Side::a ? *raw.scale_a : *raw.scale_b) + i / 32,
                  "尺度位置");
            const auto word = c.word(s, x == Side::b, i);
            for (unsigned g = 0; g < c.groups(); ++g)
              check(l.extract(x, g, word) == ((c.expected(s, x == Side::b, i) >> (g * 8)) & 255),
                    "尺度字节");
          }
      reject([&] { l.address(4, Side::a, 0); });
      reject([&] { l.extract(Side::b, l.groups(), 0); });
      if (format == 3)
        reject([&] { l.extract(Side::a, 0, 128); });
    }
    auto r    = c.raw(0);
    r.scale_a = 509;
    reject([&] { TcScaleLayout l(r); });
    r         = c.raw(0);
    r.scale_b = 505;
    reject([&] { TcScaleLayout l(r); });
    r         = c.raw(0);
    r.scale_b = TmemAddress{32, 0}.encode();
    reject([&] { TcScaleLayout l(r); });
    if (c.groups() == 4) {
      r = c.raw(0);
      r.idesc |= 2u << 29;
      reject([&] { TcScaleLayout l(r); });
    }
  }
}

struct Measurements {
  std::vector<unsigned> starts;
  unsigned last{}, ack{}, returns{}, reads{}, issues{}, checks{}, ab{}, dep{}, credit{}, write{},
      both{};
};

// 调度器只见真实可执行的等量 FP16 代理。伴随指令在同一握手沿进入四槽窗口。
struct Path : TcSmDatapath {
  TensorMemory&                tm;
  Case                         job{};
  TmemAllocation               sf, dst;
  std::optional<TcInstruction> offered;
  ScaleWindow                  window;
  std::vector<ScaleFeed>       feeds;
  std::array<Measurements, 4>  obs;
  unsigned                     now{}, accepted{}, full{}, base{}, origin{}, windows{};
  std::array<ScaleCounters, 4> total{};
  Path(sc_core::sc_module_name name, BankedMemory& sm, TensorMemory& t)
      : TcSmDatapath(name, sm, t), tm(t) {}
  void cancel() override {
    TcSmDatapath::cancel();
    window = {};
    feeds.clear();
    obs = {};
    now = accepted = full = 0;
    offered.reset();
  }
  void latch(const TcWork& w) {
    const auto local = accepted - base;
    check(offered && w.window && w.steps == local + 1 &&
              w.window->at(local).tag == 0x100000000ull + accepted,
          "窗口握手错位");
    const auto& raw   = *offered;
    const auto  d     = decode_tc_instruction(raw);
    const auto  bases = w.bases(local);
    check(d.status == TcDecodeStatus::unsupported && d.n == w.n && d.m == w.m &&
              bases.a == d.a.base && bases.b == d.b.base && bases.column == d.d.column &&
              (raw.enable_input_d == (local > 0 || !w.skip)),
          "代理与因子指令不匹配");
    window.push(ScaleBinding(tm, raw, local, sf, sf, dst));
    ++accepted;
  }
  void begin(const TcWork& w) override {
    check(window.empty(), "旧窗口未释放");
    feeds.clear();
    window = {};
    // 晚输入或长时间停收可导致一次作业跨多个窗口。绝对步和作业时钟不能清零。
    if (!now) {
      accepted = full = windows = 0;
      obs                       = {};
      total                     = {};
    }
    ++windows;
    base   = accepted;
    origin = now;
    for (unsigned i = 0; i < 4; ++i)
      feeds.emplace_back(i, w.n, job.policy);
    latch(w);
    TcSmDatapath::begin(w);
  }
  void retire() override {
    for (unsigned p = 0; p < 4; ++p) {
      check(feeds[p].drained(), "窗口释放仍有尺度在途");
      const auto& f = feeds[p].counters();
      auto&       t = total[p];
      t.packets += f.packets;
      t.words += f.words;
      t.grants += f.grants;
      t.partial += f.partial;
      t.wait += f.wait;
      t.conflict += f.conflict;
      t.tail_no_next += f.tail_no_next;
      t.no_slot += f.no_slot;
      t.peak_words  = std::max(t.peak_words, f.peak_words);
      t.peak_flight = std::max(t.peak_flight, f.peak_flight);
    }
    TcSmDatapath::retire();
  }
  void extend(const TcWork& w) override {
    latch(w);
    TcSmDatapath::extend(w);
  }
  TcIssueFeedback sample(unsigned p, TcProgress q, unsigned pause, unsigned step) const override {
    auto       f    = TcSmDatapath::sample(p, q, pause, step);
    const bool stop = (job.mode == "skew" && p == 3 && now % 31 < 9) ||
                      (job.mode == "cold" && now < 50) ||
                      (job.mode == "tail" && now >= 6 && now < 165);
    feeds[p].sample(f, q, window, stop);
    return f;
  }
  void verify(unsigned p, const ScalePayload& v) {
    const auto step = v.batch / (job.n / 2);
    check(v.step == step && base + step < accepted && v.groups == job.groups() &&
              v.type == job.type(),
          "尺度标签错误");
    for (unsigned i = 0; i < 32; ++i)
      check(v.a[i] == job.expected(base + step, false, 32 * p + i), "A 尺度或广播错误");
    for (unsigned i = 0; i < 2; ++i)
      check(v.b[i] == job.expected(base + step, true, 2 * (v.batch % (job.n / 2)) + i),
            "B 尺度或广播错误");
    ++obs[p].checks;
  }
  void apply(const TcCycle& cycle) override {
    check(cycle.now + origin == now, "时钟不一致");
    unsigned active = 0;
    for (unsigned p = 0; p < 4; ++p) {
      auto&       f    = feeds[p];
      auto&       m    = obs[p];
      auto&       port = tm.partitions[p].ports[0];
      const auto& a    = cycle.parts[p];
      check(!a.scale_send || !a.load, "同沿双发");
      f.apply(a, window, port, now);
      // 旁路观测不向运算器注入测试期望值。
      for (unsigned age : {0u, 1u, 6u})
        if (const auto& v = f.at(age))
          verify(p, *v);
      if (a.fire) {
        if (a.before.issued % (job.n / 2) == 0)
          m.starts.push_back(now);
        ++active;
        ++m.issues;
        m.last = now;
      }
      m.ab += a.ab_wait;
      m.dep += a.dependency_wait;
      m.credit += a.credit_wait;
      m.write += a.write_wait;
      m.both += a.book && a.scale_send;
      m.returns += bool(a.c_return);
      m.reads += a.load;
      if (a.before.retired != a.after.retired)
        m.ack = now;
      if (cycle.complete)
        check(f.drained(), "末确认仍有尺度在途");
    }
    full += active == 4;
    TcSmDatapath::apply(cycle);
  }
};

struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool>         clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>     pause;
  sc_core::sc_signal<TcCommand>    input;
  sc_core::sc_signal<TcResponse>   output;
  BankedMemory                     sm{"sm"};
  TensorMemory                     tm{"tm"};
  Path                             path{"path", sm, tm};
  TcFrontend                       front{"front", 4};
  sc_core::sc_vector<TmemWarpPort> warp{"warp"};
  explicit Bench(sc_core::sc_module_name name) : sc_module(name) {
    sm.clk(clk);
    sm.reset(reset);
    tm.clk(clk);
    tm.reset(reset);
    front.clk(clk);
    front.reset(reset);
    front.in_valid(iv);
    front.in_ready(ir);
    front.out_valid(ov);
    front.out_ready(ready);
    front.input(input);
    front.output(output);
    front.pause(pause);
    front.execution(path);
    warp.init(4,
              [&](const char* n, std::size_t p) { return new TmemWarpPort(n, tm.partitions[p]); });
    for (auto& w : warp) {
      w.clk(clk);
      w.reset(reset);
    }
  }
  void edge(bool high) {
    clk = high;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void clear() {
    reset = true;
    iv = ready = false;
    pause      = 0;
    edge(false);
    edge(true);
    reset = false;
    edge(false);
    check(ir.read() && !ov.read() && !path.accepted && path.feeds.empty(), "复位未清空");
  }
  void invalid() {
    clear();
    auto d     = tm.allocate(256, 1);
    auto wrong = tm.allocate(256, 2);
    Case c{256, 1, 4, 0, "main", ScalePolicy::interleave};
    auto r = c.raw(0);
    reject([&] { ScaleBinding b(tm, r, 0, wrong, wrong, d); });
    tm.release(wrong);
    auto h       = tm.allocate(256, 1);
    auto expired = h;
    tm.release(h);
    h = tm.allocate(256, 1);
    reject([&] { ScaleBinding b(tm, r, 0, expired, h, d); });
    auto alias    = r;
    alias.scale_b = 259;
    reject([&] { ScaleBinding b(tm, alias, 0, h, h, d); });
    ScaleWindow w;
    w.push(ScaleBinding(tm, r, 0, h, h, d));
    auto next           = c.raw(1);
    next.enable_input_d = false;
    reject([&] { w.push(ScaleBinding(tm, next, 1, h, h, d)); });
    auto other   = c;
    other.format = 3;
    reject([&] { w.push(ScaleBinding(tm, other.raw(1), 1, h, h, d)); });
    other   = c;
    other.n = 128;
    reject([&] { w.push(ScaleBinding(tm, other.raw(1), 1, h, h, d)); });
    other        = c;
    other.format = 1;
    reject([&] { w.push(ScaleBinding(tm, other.raw(1), 1, h, h, d)); });
    for (unsigned i = 1; i < 4; ++i)
      w.push(ScaleBinding(tm, c.raw(i), i, h, h, d));
    reject([&] { w.push(ScaleBinding(tm, c.raw(4), 4, h, h, d)); });
    w.pop(tm);
    reject([&] { (void)w.at(0); });
    w.push(ScaleBinding(tm, c.raw(4), 4, h, h, d));
    r.scale_b = 0;
    reject([&] { ScaleBinding b(tm, r, 0, h, d, d); });
    tm.release(h);
    reject([&] { w.pop(tm); });
    auto short_range = tm.allocate(32, 1);
    r.scale_b        = 284;
    reject([&] { ScaleBinding b(tm, r, 0, short_range, short_range, d); });
  }
  // 在前一次链完全应答后，不复位、不重新分配，提交新窗口的步 0。
  void reopen() {
    auto& c      = path.job;
    path.offered = c.raw(0);
    path.now     = 0;
    input = TcCommand{make_fp16_ss(128, c.n, 0, 21 * 4096, {0, 0}, !c.overwrite()), 0x100000000ull};
    iv = ready = true;
    pause      = 0;
    edge(false);
    check(ir.read(), "窗口未重新开放");
    edge(true);
    iv = false;
    for (path.now = 1; path.now < 1000; ++path.now) {
      edge(false);
      bool pop = ov.read();
      if (pop)
        check(output.read() == TcResponse{0x100000000ull, TcDecodeStatus::executable}, "重开响应");
      edge(true);
      if (pop) {
        path.window.pop(tm);
        check(path.window.empty() && path.accepted == 1 && path.obs[0].issues == c.n / 2,
              "重开窗口残留");
        return;
      }
    }
    throw std::logic_error("重开超时");
  }

  void run(Case c, unsigned interrupt = 0) {
    clear();
    path.job         = c;
    const auto n     = c.n;
    const auto count = c.steps;
    const bool peer  = c.mode == "warp_r" || c.mode == "warp_w";
    const bool write = c.mode == "warp_w";
    check(count && count <= 21 && (!peer || count <= 8), "测试容量越界");
    auto d = path.dst = tm.allocate(256, 1);
    auto h = path.sf = tm.allocate(256, 1);
    path.set_allocation(d);
    check(h.base == 256 && sm.allocate(fp16_smem_bytes) == 0, "测试分配失败");
    Words scale(128 * 256, 0);
    for (unsigned s = 0; s < count; ++s) {
      // 独立生成四份副本；不调用被测地址函数。
      for (unsigned lane = 0; lane < 128; ++lane) {
        const unsigned base = lane * 256 + c.odd + s * 12;
        for (unsigned i = 0; i < 4; ++i)
          scale[base + i] = c.word(s, false, 32 * i + lane % 32);
        for (unsigned i = 0; i < 8 && 32 * i + lane % 32 < n; ++i)
          scale[base + 4 + i] = c.word(s, true, 32 * i + lane % 32);
      }
      sm.initialize(s * 4096, Words(128 * 8, 0x3c003c00));
      sm.initialize(21 * 4096 + s * 8192, Words(n * 8, 0x3c003c00));
    }
    const TmemLayout all{0, 0, 128, 256};
    tm.initialize(h, all, scale);
    Words initial(128 * 256);
    for (unsigned i = 0; i < initial.size(); ++i)
      initial[i] = std::bit_cast<unsigned>(float(i % 251));
    tm.initialize(d, all, initial);
    std::array<unsigned, 4> sent{}, done{};
    unsigned                pushes = 0, pops = 0, held = 0, last_response = 0, join = 0;
    for (unsigned now = 0;; ++now) {
      check(now < 20000, "超时");
      path.now = now;
      if (interrupt && now == interrupt) {
        check(path.accepted && !path.feeds[0].drained(), "复位没有覆盖在途包");
        return;  // 下一次 run 首沿执行联合复位
      }
      const bool offer = pushes < count && !(c.mode == "late" && pushes == 1 && now < 166) &&
                         !(c.mode == "overlap" && pushes == 1 && now < 75) &&
                         !(c.mode == "join" && pushes == 2 && !pops && !ov.read());
      iv           = offer;
      ready        = c.mode != "hold" || now >= 400;
      pause        = c.mode == "skew" ? ((now < 106 ? 16u : 0u) | (now % 7 == 0 ? 1u << 5 : 0u) |
                                  (now % 31 < 12 ? 8u << 10 : 0u))
                                      : 0;
      path.offered = offer ? std::optional{c.raw(pushes)} : std::nullopt;
      input = offer ? TcCommand{make_fp16_ss(128, n, pushes * 4096, 21 * 4096 + pushes * 8192,
                                             {0, 0}, pushes || !c.overwrite()),
                                0x100000000ull + pushes}
                    : TcCommand{};
      edge(false);
      const bool push = iv.read() && ir.read(), pop = ov.read() && ready.read();
      if (ov.read()) {
        check(pops < pushes &&
                  output.read() == TcResponse{0x100000000ull + pops, TcDecodeStatus::executable},
              "代理响应错序");
        held += !ready.read();
      }
      join += push && pop;
      if (peer && now >= 260)
        for (unsigned p = 0; p < 4; ++p) {
          auto& w = warp[p];
          if (sent[p] < 8 && w.requests.free()) {
            const auto i = sent[p]++;
            check(w.requests.send(
                      {h, {p, 128 + 16 * i, 16}, write ? Words(512, 0x42000000 + i) : Words{}, i}),
                  "warp 请求");
          }
          WarpCompletion r;
          if (w.results.receive(r)) {
            check(r.tag == done[p]++ && r.data == (write ? Words{} : Words(512, 0)), "warp 响应");
          }
        }
      edge(true);
      pushes += push;
      check(path.accepted == pushes, "未握手预取");
      if (pop) {
        path.window.pop(tm);
        ++pops;
        last_response = now;
      }
      if (pops == count && (!peer || std::ranges::all_of(done, [](auto x) { return x == 8; })))
        break;
    }
    check(c.mode != "join" || join, "未覆盖同沿加入与应答");
    check(path.window.empty() && !ov.read() && (c.mode != "hold" || held), "窗口或停收");
    check(sm.statistics().reads == count * (128 + n) * 8, "SMEM 流量改变");
    const auto actual = tm.snapshot(d, all);
    for (unsigned i = 0; i < actual.size(); ++i) {
      if (i % 256 < n)
        initial[i] = std::bit_cast<unsigned>(
            (c.overwrite() ? 0.0f : std::bit_cast<float>(initial[i])) + float(count * 16));
    }
    check(actual == initial, "代理 D 与期望不符或越界");
    if (write)
      for (unsigned i = 0; i < 8; ++i)
        for (unsigned lane = 0; lane < 128; ++lane)
          std::fill_n(&scale[lane * 256 + 128 + i * 16], 16, 0x42000000 + i);
    check(tm.snapshot(h, all) == scale, "尺度区被改写或 warp 写丢失");
    for (unsigned p = 0; p < 4; ++p) {
      const auto&    m     = path.obs[p];
      const auto&    f     = path.total[p];
      const auto&    part  = tm.partitions[p];
      auto           mem   = part.statistics();
      auto           pair  = part.pair_statistics();
      const unsigned loads = (count - c.overwrite()) * n / 2;
      check(m.issues == count * n / 2 && m.checks == 3 * m.issues && m.starts.size() == count &&
                m.reads == loads && m.returns == loads && f.peak_flight <= 6 && f.peak_words <= 384,
            "批数、读票据或返回守恒");
      if (c.mode == "cold" && n == 256 && !c.odd)
        check(m.starts[0] == 62, "不得同沿旁路末个因子包");
      if (c.mode == "tail" && n == 256 && !c.odd && count > 1 &&
          c.policy == ScalePolicy::interleave)
        check(m.starts.at(1) == 177 && f.wait == 4, "剩余两批未能隐藏四拍回程");
      const unsigned packets = 1 + (c.odd + (n + 31) / 32 + 1) / 2;
      check(f.packets == packets * count && f.words == count * (n + 32) &&
                pair.reads[0] == 32 * loads + f.grants && pair.partial_reads[0] == f.partial &&
                mem.client_reads[0] == loads * 64 + f.words &&
                mem.client_writes[0] == count * 32 * n && pair.read_response_stalls[0] == 0 &&
                pair.peak_read_pending[0] <= 256 &&
                mem.client_reads[1] == (peer && !write ? 4096u : 0u) &&
                mem.client_writes[1] == (write ? 4096u : 0u) && part.idle(),
            "TMEM 物理授权或字流量错误");
      std::cout << (c.policy == ScalePolicy::drain ? "A0" : "A1") << ',' << n << ',' << count << ','
                << c.format << ',' << c.odd << ',' << c.mode << ',' << p << ',' << m.starts.front()
                << ',' << m.last << ',' << m.ack << ',' << last_response << ',' << path.full << ','
                << f.packets << ',' << f.words << ',' << f.grants << ',' << f.partial << ','
                << f.wait << ',' << f.conflict << ',' << f.tail_no_next << ',' << f.no_slot << ','
                << f.peak_flight << ',' << f.peak_words << ',' << m.ab << ',' << m.dep << ','
                << m.credit << ',' << m.write << ',' << m.both << ',' << pair.write_collisions
                << ',' << m.checks << ',' << m.returns << ',' << held << ','
                << (count >= 3 ? m.starts.back() - m.starts[1] : 0) << ','
                << pair.peak_read_pending[0] << ',' << pair.read_response_stalls[0] << ','
                << mem.client_response_stalls[0] << ',' << mem.mma_lost << ',' << mem.peer_lost
                << ',' << join << ',' << path.windows << '\n';
    }
  }
};
}
int sc_main(int, char**) {
  try {
    check_layout();
    Bench b("bench");
    b.invalid();
    std::cout << "policy,n,steps,format,odd,mode,part,first,last,ack,response,full,packets,words,"
                 "grants,partial,wait,conflict,tail_no_next,no_slot,peak_packets,peak_words,ab,dep,"
                 "credit,"
                 "write,overlap,collisions,checks,returns,held,span,pending,read_stalls,all_stalls,"
                 "mma_lost,warp_lost,join,windows\n";
    for (unsigned t : {4, 46, 167})
      b.run({256, 4, 4, 0, "main", ScalePolicy::interleave}, t);
    Case     c{};
    unsigned policy;
    while (std::cin >> policy >> c.n >> c.steps >> c.format >> c.odd >> c.mode) {
      c.policy = policy ? ScalePolicy::interleave : ScalePolicy::drain;
      b.run(c);
      if (c.mode == "join")
        b.reopen();
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
