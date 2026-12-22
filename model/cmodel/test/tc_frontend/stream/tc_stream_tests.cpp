#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tcmodel/cmodel/sm/tc_sm_datapath.hpp>

namespace {
using namespace tcmodel;
using enum TcDecodeStatus;
void check(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

struct Observer : TcSmDatapath {
  using TcSmDatapath::TcSmDatapath;
  std::optional<TcCycle> edge;
  unsigned               windows{};
  // 独立从实际发射沿重建延迟，含气泡、覆盖和暂停。每个新窗口清空。
  std::array<std::vector<std::optional<unsigned>>, 4> fires;
  struct Booking {
    std::optional<unsigned> batch;
    bool                    load;
  };
  std::array<std::vector<Booking>, 4> bookings;
  void begin(const TcWork& w) override {
    check(w.steps == 1, "首拍预知未接收的 K16 指令");
    for (auto& f : fires)
      f.clear();
    for (auto& b : bookings)
      b.clear();
    ++windows;
    TcSmDatapath::begin(w);
  }
  void apply(const TcCycle& c) override {
    check(!edge, "同一沿提交两次动作");
    for (unsigned p = 0; p < fires.size(); ++p) {
      auto&       f       = fires[p];
      const auto& a       = c.parts[p];
      auto&       history = bookings[p];
      auto        due = [&](unsigned age, bool require_load = false) -> std::optional<unsigned> {
        if (history.size() < age)
          return {};
        const auto& b = history[history.size() - age];
        return require_load && !b.load ? std::nullopt : b.batch;
      };
      const auto issued = a.fire ? std::optional{a.before.issued} : std::nullopt;
      check(issued == due(Fp16Timing::fire_age), "预约至发射时限错误");
      check(a.c_return == due(6, true) && a.c_read == due(8, true) && a.stages.back() == due(Fp16Timing::result_age),
            "预约至 C/D 的时限改变");
      history.push_back({a.book ? std::optional{a.before.booked} : std::nullopt, a.load});
      for (unsigned i = 0; i < a.stages.size(); ++i) {
        const auto expected = f.size() > i ? f[f.size() - 1 - i] : std::nullopt;
        check(a.stages[i] == expected, "分区流水使能或批号未跟随实际发射");
      }
      f.push_back(issued);
    }
    edge = c;
    TcSmDatapath::apply(c);
  }
};

struct Op {
  TcCommand      cmd;
  TcDecodeStatus status;
};
struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool>       clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>   pause;
  sc_core::sc_signal<TcCommand>  input;
  sc_core::sc_signal<TcResponse> output;
  BankedMemory                   smem{"smem"};
  TensorMemory                   tmem{"tmem"};
  Observer                       data{"data", smem, tmem};
  TcFrontend                     frontend;
  const unsigned                 depth;
  TmemStorage                    reference;
  TmemAllocation                 h, ref;
  const TmemLayout               all{0, 0, 128, 256};
  std::vector<Op>                ops;
  std::uint64_t                  tag{1ULL << 40};
  unsigned                       accepted{}, returned{}, complete{}, first{}, peak{}, stalls{};
  unsigned                       ab_words{}, c_words{}, d_words{};
  bool                           skew{}, overlap{}, stop_write{}, stop_ack{};
  explicit Bench(sc_core::sc_module_name name, unsigned size)
      : sc_module(name), frontend("frontend", size), depth(size) {
    smem.clk(clk);
    smem.reset(reset);
    tmem.clk(clk);
    tmem.reset(reset);
    frontend.clk(clk);
    frontend.reset(reset);
    frontend.in_valid(iv);
    frontend.in_ready(ir);
    frontend.out_valid(ov);
    frontend.out_ready(ready);
    frontend.input(input);
    frontend.output(output);
    frontend.pause(pause);
    frontend.execution(data);
  }
  void edge(bool up) {
    clk = up;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void init() {
    reset = true;
    iv = ready = false;
    pause      = 0;
    edge(false);
    check(!ir.read() && !ov.read(), "复位未屏蔽握手");
    edge(true);
    reset = false;
    edge(false);
    check(ir.read() && !ov.read(), "复位残留响应或未释放信用");
    reference.reset();
    data.windows = 0;
    ops.clear();
    accepted = returned = complete = first = peak = stalls = 0;
    ab_words = c_words = d_words = 0;
    skew = overlap = stop_write = stop_ack = false;
    check(smem.allocate(fp16_smem_bytes) == 0, "SMEM 分配异常");
    h   = tmem.allocate(256, 1);
    ref = reference.allocator.allocate(256, 1);
    data.set_allocation(h);
    std::vector<Fp32Bits> seed(128 * 256, 0x3f000000);
    tmem.initialize(h, all, seed);
    reference.store(ref, all, seed);
  }

  // 每条指令独立选择两份非连续基址。行 4..7 的两个 16 B 半行交换。
  void add(unsigned m, unsigned n, unsigned col, bool load, TcDecodeStatus status = executable) {
    const auto     i  = static_cast<unsigned>(ops.size() % 16);
    const unsigned a0 = (i * 7 % 16) * 4096, b0 = 131072 + (i * 3 % 16) * 8192;
    auto           raw = make_fp16_ss(m, n, a0, b0, {0, col}, load);
    if (status == illegal)
      raw.a |= 1ULL << 14;
    if (status == unsupported)
#ifdef TCMODEL_TC_EARLY12
      raw.disable_output_lane[0] = 1;
#else
      raw.idesc |= 1U << 13;
#endif
    ops.push_back({{raw, ++tag}, status});
    if (status != executable)
      return;
    std::mt19937 random(311 + i);
    auto         pack = [&](unsigned base, unsigned rows, bool b) {
      std::vector<Fp16Bits>      values(rows * 16);
      std::vector<std::uint32_t> words(rows * 8);
      for (unsigned row = 0; row < rows; ++row)
        for (unsigned k = 0; k < 16; ++k) {
          const auto v = static_cast<Fp16Bits>((random() & 0x8000u) | (random() % 0x5000u));
          values[b ? k * rows + row : row * 16 + k] = v;
          unsigned j                                = (row % 8 >= 4) ? (k ^ 8) : k;
          words[row * 8 + j / 2] |= std::uint32_t{v} << (16 * (j % 2));
        }
      smem.initialize(base, words);
      return values;
    };
    auto a = pack(a0, m, false), b = pack(b0, n, true);
    reference.mma_fp16_k16(ref, {0, col, m, n, m == 64}, a, b,
                           load ? AccumulatorMode::accumulate : AccumulatorMode::overwrite);
    ab_words += (m + n) * 8;
    c_words += load ? m * n / 4 : 0;
    d_words += m * n / 4;
  }

  // 先用沿前已经握手的命令数检查真实动作。再计入本沿进入的描述符。
  void observe(const TcCycle& c, unsigned stop) {
    check(first < accepted, "无在途作业却出现动作");
    const auto     raw   = std::get<TcInstruction>(ops[first].cmd.payload);
    const auto     per   = static_cast<unsigned>(decode_tc_instruction(raw).n / 2);
    const unsigned known = accepted - first;
    for (unsigned i = 0; i < c.fetch.count; ++i)
      check(c.fetch.lines[i].step < known, "未握手的描述符触发了预取");
    unsigned retired = known * per;
    for (unsigned p = 0; p < 4; ++p) {
      const auto& a    = c.parts[p];
      const auto  mask = (stop >> (5 * p)) & 31;
      check(a.after.booked <= known * per, "未握手的描述符触发了预约");
      check(!a.book || a.before.booked < a.before.retired + per,
            "跨步 RAW 使用了本沿或未来的写确认");
      check(a.load == (a.book && (a.before.booked >= per || raw.enable_input_d)),
            "覆盖与累加切换错误");
      if (mask & 16) {
        check(!a.send, "D 停发期间仍发送");
        stop_write |= a.write_wait;
      }
      if (mask & 8) {
        check(!a.ack_count, "确认停收期间仍消费");
        stop_ack |= a.before.sent > a.before.retired;
      }
      retired = std::min(retired, a.after.retired);
      skew |= a.after.issued != c.parts[0].after.issued;
    }
    for (const auto& a : c.parts)
      overlap |= a.fire && a.before.issued >= per && retired < per;
    complete = first + retired / per;
  }

  void tick(bool offer = true, bool consume = true, unsigned stop = 0, bool serial = false) {
    const bool offer_valid = offer && accepted < ops.size();
    input                  = accepted < ops.size() ? ops[accepted].cmd : TcCommand{};
    iv                     = offer_valid;
    ready                  = consume;
    pause                  = stop;
    edge(false);
    const bool push = offer_valid && ir.read(), pop = ov.read() && consume;
    if (accepted - returned == depth || (serial && accepted != returned))
      check(!push, "队满或不兼容时提前接收");
    if (ov.read()) {
      check(returned < accepted, "多余响应");
      const auto& op = ops[returned];
      check(output.read() == TcResponse{op.cmd.tag, op.status}, "响应乱序、标签或状态错误");
      check(op.status != executable || complete > returned, "四区退休以前发出响应");
      stalls += !consume;
    }
    const bool held     = ov.read() && !consume;
    const auto response = output.read();
    const auto before   = data.windows;
    data.edge.reset();
    edge(true);
    if (data.edge)
      observe(*data.edge, stop);
    if (held)
      check(ov.read() && output.read() == response, "响应停收期间标签改变");
    if (data.windows != before) {
      check(push && accepted == returned && ops[accepted].status == executable,
            "新窗口越过未退休响应");
      first = complete = accepted;
    }
    returned += pop;
    accepted += push;
    peak = std::max(peak, accepted - returned);
  }
  void drain(bool serial = false) {
    for (unsigned t = 0; returned != ops.size(); ++t) {
      check(t < 6000, "指令未完成");
      tick(true, true, 0, serial);
    }
    check(!ov.read() && tmem.snapshot(h, all) == reference.load(ref, all),
          "TMEM 位结果或未选择区域有误");
    check(smem.statistics().reads == ab_words, "SMEM 访问不守恒");
    for (const auto& p : tmem.partitions) {
      auto s = p.statistics();
      check(p.idle() && s.reads == c_words && s.writes == d_words, "C/D 访问不守恒");
    }
  }
  void shared_rows() {
    for (unsigned m : {64u, 128u}) {
      init();
      add(m, 128, 0, true);
      add(m, 128, 0, true);
      bool reuse = false, different = false;
      bool bubble = false;
      for (unsigned t = 0; t < 115; ++t) {
        // 区 0 长停写使 D 满，区 1 每七拍暂停一次新预约，区 2/3 连续发射。
        unsigned stop = (t < 86 ? 16u : 0u) | (t % 7 == 0 ? 1u << 5 : 0u);
        tick(true, true, stop);
        if (!data.edge)
          continue;
        for (const auto& a : data.edge->parts) {
          if (a.c_read && a.c_return) {
            // 两拍之间若缺一次预约，则批号只差一，读写不同的行。
            const auto delta = *a.c_return - *a.c_read;
            check(delta == 1 || delta == 2, "同沿 C 返回与读取批号错误");
            reuse |= delta == 2;
            different |= delta == 1;
          }
          if (a.c_read && !a.c_return)
            bubble = true;
        }
      }
      const auto& parts = data.counters().parts;
      check(reuse && different && bubble && skew && parts[0].peak_c_rows == 2 &&
                parts[0].peak_d_rows == TcIssueController::d_depth,
            "未覆盖 C2 同行复用、气泡、错峰和 D 满队列");
      drain();
    }
  }
  void pressure() {
    init();
    for (unsigned i = 0; i < 13; ++i)
      add(128, 128, 4, i != 0);
    for (unsigned t = 0; t < 200; ++t) {
      const unsigned stop = t >= 55 && t < 80 ? 16 : t >= 90 && t < 110 ? 8u << 5 : 0;
      tick(true, false, stop);
    }
    check(peak == depth && stalls && stop_ack && stop_write && skew,
          "队满、停收或单区 D 反压未覆盖");
    drain();
    check((depth == 1 ? data.windows == ops.size() : data.windows < ops.size()) &&
              overlap == (depth > 1),
          "窗口深度未体现跨步发射差异");
  }
  void stalled_output() {
    init();
    // 窗内有余位时，尾条退休也必须关闭接收。已握手的后继无需等待首响应握手。
    const unsigned pending = std::min(depth, 3u);
    for (unsigned i = 0; i <= pending; ++i)
      add(64, 8, 2, i != 0);
    for (unsigned t = 0; complete < pending; ++t) {
      check(t < 500, "响应停收阻塞了在途命令");
      tick(accepted < pending, false);
    }
    for (unsigned t = 0; t < 5; ++t) {
      tick(true, false);
      check(ov.read() && accepted == pending && !returned, "已关闭窗口重新接收");
    }
    for (unsigned i = 1; i <= pending; ++i) {
      tick();
      check(accepted == pending && returned == i, "已收齐的响应未连续出队");
    }
    drain();
    check(data.windows == 2, "尾条响应后未重启窗口");
  }
  void switching() {
    init();
    add(64, 24, 2, false);
    add(64, 24, 4, true);
    add(128, 24, 4, true);
    add(128, 40, 4, true);
    add(128, 40, 4, false);
    add(128, 40, 4, true, illegal);
    add(128, 40, 4, true, unsupported);
    add(128, 40, 4, true);
    drain(true);
    check(data.windows == 6, "异址、异形、覆盖或拒绝指令未隔离");
  }
  void boundary() {
    init();
    add(64, 8, 0, true);
    tick();
    unsigned length = 0;
    while (!ov.read()) {
      check(++length < 500, "测量单条时延失败");
      tick();
    }
    drain();
    // 在旧尾退休前一拍、同拍、后一拍提供追加命令。首次握手后才可取数。
    for (unsigned arrival : {length - 1, length, length + 1}) {
      init();
      add(64, 8, 0, true);
      add(64, 8, 0, true);
      tick();
      for (unsigned t = 1; t < arrival; ++t)
        tick(false);
      tick();
      const bool joins = depth > 1 && arrival <= length;
      check(accepted == (joins ? 2u : 1u), "末确认附近接收判定错误");
      drain();
      check(data.windows == (joins ? 1u : 2u), "末确认附近错误追加或意外截断");
    }
  }
  void late_ack() {
    init();
    add(64, 8, 0, false);
    add(64, 8, 0, true);
    std::optional<MemoryResponse> held;
    auto&                         q = tmem.partitions[0].ports[0].write_results;
    for (unsigned t = 0; t < 110; ++t) {
      if (!held && q.available() && !q.peek().tag)
        check(q.receive(held.emplace()), "未能截留首个确认字");
      tick();
      check(!ov.read(), "确认有空洞时完成");
    }
    const auto& parts = data.counters().parts;
    check(held && parts[0].retired == 0 && parts[0].issued == 4, "局部确认空洞未阻塞后继读");
    check(parts[1].issued == (depth == 1 ? 4u : 8u), "单区停顿影响其他区");
    check(q.send(*held), "确认补回失败");
    drain();
  }
  void cutoff() {
    init();
    // 复用 16 套输入。M128N256 的驻留几何上限为 21 步，末条必须单独接收。
    for (unsigned i = 0; i < 22; ++i)
      add(128, 256, 0, i != 0);
    drain();
    check(data.windows == (depth == 1 ? 22u : 2u) && first == 21, "22 步窗口拆分错误");
  }
  void cancel() {
    for (bool held : {false, true}) {
      init();
      for (unsigned i = 0; i < depth; ++i)
        add(64, 24, 2, i != 0);
      for (unsigned t = 0; t < 35 || (held && !ov.read()); ++t) {
        check(t < 500, "复位场景未覆盖");
        tick(true, false);
      }
      check(ov.read() == held && accepted == depth, "未在指定阶段触发复位");
      init();
      add(64, 8, 0, false);
      drain();
    }
  }
};
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 2, "需要队列深度");
    Bench bench("bench", static_cast<unsigned>(std::stoul(argv[1])));
    bench.shared_rows();
    bench.pressure();
    bench.stalled_output();
    bench.switching();
    bench.boundary();
    bench.late_ack();
    bench.cutoff();
    bench.cancel();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
