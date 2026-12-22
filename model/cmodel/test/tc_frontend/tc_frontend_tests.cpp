#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <tcmodel/cmodel/tc_frontend/tc_frontend.hpp>

namespace {
using namespace tcmodel;
void check(bool ok, const char* what) {
  if (!ok)
    throw std::runtime_error(what);
}

// 没有存储或算术单元。A/B 请求后隔一拍可用，D 发送下一沿起可收确认。
struct Mock : TcExecutionIf {
  TcWork                                    w;
  std::uint64_t                             now{};
  unsigned                                  opened{}, issued{}, starts{}, retires{};
  std::array<std::vector<std::uint64_t>, 4> booked;
  bool                                      active{}, skew{}, paused_fire{}, recycled{};
  void cancel() override {
    active = false;
    now = opened = issued = 0;
    booked                = {};
  }
  void begin(const TcWork& work) override {
    check(!active, "覆盖在途上下文");
    cancel();
    active = true;
    w      = work;
    ++starts;
  }
  void extend(const TcWork& next) override {
    check(active && next.steps == w.steps + 1 && next.tag == w.tag, "追加时覆盖首条上下文");
    w = next;
  }
  TcSmemCredit credit() const override { return {now < 3 ? 0u : 128u, 128}; }
  TcIssueFeedback sample(unsigned p, TcProgress q, unsigned stop, unsigned) const override {
    TcIssueFeedback f;
    f.ab_ready  = q.booked < opened;
    f.read_free = f.write_free = w.width;
    f.d_ready                  = q.sent < q.issued && now + 1 >= booked[p][q.sent] + Fp16Timing::result_age + 1;
    if (q.retired < q.sent && !(stop & 8)) {
      f.ack_count = w.width;
      std::iota(f.ack_tags.begin(), f.ack_tags.begin() + w.width, q.retired * w.width);
    }
    return f;
  }
  unsigned pause{};
  void apply(const TcCycle& x) override {
    check(active && x.now == ++now, "接收沿或动作拍错位");
    check(x.fetch.count <= 4 && (now > 3 || !x.fetch.count), "SMEM 背压失效");
    if (x.fetch.open_b)
      check(*x.fetch.open_b == opened++, "B 重复请求");
    if (x.fetch.recycle_a) {
      recycled = true;
      for (auto& a : x.parts)
        check(a.before.issued > 0, "A 提前回收");
    }
    for (unsigned p = 0; p < 4; ++p) {
      auto&      a     = x.parts[p];
      auto&      dates = booked[p];
      const auto stop  = (pause >> (5 * p)) & 31;
      if (a.book) {
        check(!(stop & 7) && dates.size() == a.before.booked, "预约越过暂停或乱序");
        dates.push_back(now);
      }
      bool due = a.before.issued < dates.size() && dates[a.before.issued] + Fp16Timing::fire_age == now;
      check(a.fire == due && a.load == (a.book && a.before.booked >= w.skip), "承诺或首步覆盖错误");
      issued += a.fire;
      paused_fire |= a.fire && (stop & 7);
      skew |= a.after.issued != x.parts[0].after.issued;
      if (x.complete)
        check(a.after.retired == w.groups, "提前汇合");
    }
  }
  void retire() override {
    check(active && issued == 4 * w.groups, "未完成即退休");
    ++retires;
    active = false;
  }
};
}
int sc_main(int, char**) {
  auto bf_raw    = make_fp16_ss(128, 64, 0, 4096, {0, 0}, true);
  auto desc   = TcInstructionDescriptor::decode(bf_raw.kind, bf_raw.idesc);
  desc.a_type = desc.b_type = TcType::bf16;
  bf_raw.idesc                 = desc.encode();
  TcDecodedCommand direct{
      0, TcDecodeStatus::executable, decode_tc_early12(bf_raw), {128, 64, 1, true}};
#ifdef TCMODEL_TC_EARLY12
  check(direct.valid_execution(), "未接受候选译码");
#else
  check(!direct.valid_execution(), "手工注入绕过默认执行范围");
#endif
  direct.instruction->k = 8;
  check(!direct.valid_execution(), "接受了不一致的 K");
  using namespace sc_core;
  sc_signal<bool>             clk, reset, iv, ir, ov, ready;
  sc_signal<unsigned>         pause;
  sc_signal<TcCommand>        input;
  sc_signal<TcResponse>       output;
  sc_signal<TcDecodedCommand> decoded;
  Mock                        port;
  TcFrontend                  f("frontend");
  TcDecoder                   observer("decode");
  observer.input(input);
  observer.output(decoded);
  f.clk(clk);
  f.reset(reset);
  f.in_valid(iv);
  f.in_ready(ir);
  f.out_valid(ov);
  f.out_ready(ready);
  f.pause(pause);
  f.input(input);
  f.output(output);
  f.execution(port);
  auto tick = [&](unsigned stop = 0) {
    pause = port.pause = stop;
    clk                = false;
    sc_start(1, SC_NS);
    clk = true;
    sc_start(1, SC_NS);
  };
  reset = true;
  tick();
  reset    = false;
  iv       = true;
  auto raw = make_fp16_ss(128, 256, 256, 8192, {0, 0}, true);
  input    = TcCommand{raw, 7};
  tick();
  check(port.starts == 1 && port.w.lane_mask == 255 && !port.now && ir.read(),
        "原始描述符未在握手沿接收");
  check(decoded.read().instruction == decode_tc_instruction(raw), "组合译码与 fmodel 不一致");
  // 同一条合法指令连续提供。默认窗口前三沿仍可追加，第四沿后必须反压。
  for (unsigned i = 2; i <= 4; ++i) {
    input = TcCommand{raw, 6 + i};
    tick();
    check(port.w.steps == i && ir.read() == (i < 4), "默认窗口未按四项接收");
  }
  input = TcCommand{raw, 11};
  tick();
  check(port.w.steps == 4 && !ir.read(), "第五条越过窗口上限");
  for (unsigned t = 0; t < 42; ++t)
    tick();
  check(port.w.tag == 7 && port.issued && !ov.read(), "等待命令污染上下文");
  reset = true;
  tick();
  check(!ir.read() && !ov.read() && !port.active, "复位握手或取消错误");
  input = TcCommand{TcResidentChain{64, 32, 2, false}, 19};
  reset = false;
  tick();
  check(port.starts == 2 && port.w.lane_mask == 15 && port.w.per == 16 && port.w.groups == 32,
        "M64 展开错误");
  input = TcCommand{raw, 25};
  for (unsigned t = 0; !ov.read(); ++t) {
    check(t < 500 && !ir.read(), "四区轮换暂停失去进展");
    tick(1u << (5 * (t % 4)));
  }
  check(port.skew && port.paused_fire && port.recycled && port.issued == 128, "定向分区覆盖不足");
  for (int i = 0; i < 5; ++i) {
    tick();
    check(output.read() == TcResponse{19, TcDecodeStatus::executable} && ov.read() && !ir.read() &&
              port.starts == 2,
          "停收丢失标签或提前接收");
  }
  ready = true;
  tick();
  check(port.retires == 1 && ir.read() && !ov.read() && port.starts == 2, "错误的同沿重用");
  tick();
  check(port.starts == 3 && port.w.tag == 25, "重启失败");
  iv    = false;
  ready = false;
  while (!ov.read()) {
    check(port.now < 500, "未完成");
    tick();
  }
  reset = true;
  tick();
  reset = false;
  tick();
  check(port.retires == 1 && !ov.read() && ir.read(), "停收复位产生幽灵响应");
  return 0;
}
