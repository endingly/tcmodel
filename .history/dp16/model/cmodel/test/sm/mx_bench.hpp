#pragma once
#include <bit>
#include <functional>
#include <iostream>
#include <random>
#include <tcmodel/cmodel/sm/tc_sm_datapath.hpp>
#include <tcmodel/fmodel/tensor_core/dp16/tc_dot.hpp>

namespace {
using namespace tcmodel;
using enum TcType;
using Words = std::vector<std::uint32_t>;
using Bytes = std::vector<std::uint8_t>;
void check(bool ok, const char* msg) {
  if (!ok)
    throw std::logic_error(msg);
}
struct Step {
  TcInstructionDescriptor d;
  Words                   a, b;
  Bytes                   sa, sb;
  bool                    load;
  unsigned                groups{1};
  Step(unsigned n, TcType x, TcType y, bool use = true)
      : d{TcKind::mxf8f6f4, x, y, f32, 128, n},
        a(128 * 32),
        b(n * 32),
        sa(128, 127),
        sb(n, 127),
        load(use) {
    d.scale_type = TcScaleType::ue8m0;
  }
  Step(unsigned n, TcKind kind, bool use = true, unsigned count = 2) : Step(n, e2m1, e2m1, use) {
    check(count == 2 || count == 4, "测试尺度组数越界");
    groups = count;
    d.kind = kind;
    a.resize(128 * 64);
    b.resize(n * 64);
    sa.resize(128 * groups, 127);
    sb.resize(n * groups, 127);
  }
  TcInstruction raw(unsigned s, unsigned ac, unsigned bc) const {
    auto r  = make_fp16_ss(128, d.n, s * 4096, 21 * 4096 + s * 8192, {0, 0}, load);
    r.kind  = d.kind;
    r.idesc = d.encode();
    if (!d.block_scaled())
      return r;
    r.scale_a       = ac;
    r.scale_b       = bc;
    r.disable_count = 0;
    r.scale         = s % 3 == 0 ? TcScale::implicit : s % 3 == 1 ? TcScale::x1 : TcScale::block32;
    if (groups == 4)
      r.scale = s % 2 ? TcScale::x4 : TcScale::block16;
    else if (d.k() == 64)
      r.scale = (s % 2 ? TcScale::x2 : TcScale::block32);
    return r;
  }
};

// 不调用被测 SW32 地址生成器；后四行交换两个半行。
Words pack(const Words& values, unsigned k) {
  const auto slots = k / 8;
  Words      out(values.size() / slots);
  for (unsigned i = 0; i < values.size(); ++i)
    out[(i / slots) ^ ((i / k) & 4)] |= values[i] << ((32 / slots) * (i % slots));
  return out;
}
struct Observer : TcSmDatapath {
  using TcSmDatapath::TcSmDatapath;
  unsigned windows{}, binds{}, pops{}, issues{}, returns{}, sends{}, conflicts{}, wait{}, full{};
  std::array<std::optional<unsigned>, 4> writes;
  unsigned issue_skew{}, retire_skew{}, last_response{}, held_cycles{}, tick{}, last_ack{};
  std::array<std::vector<std::uint64_t>, 4> bookings;
  void cancel() override {
    issue_skew = retire_skew = last_response = held_cycles = tick = last_ack = 0;
    writes                                                                   = {};
    windows = binds = pops = issues = returns = sends = conflicts = wait = full = 0;
    TcSmDatapath::cancel();
  }
  void begin(const TcWork& w) override {
    bookings = {};
    ++windows;
    TcSmDatapath::begin(w);
  }
  void bind_scale(const TcInstruction& r, unsigned step) override {
    ++binds;
    TcSmDatapath::bind_scale(r, step);
  }
  void release_scale() override {
    ++pops;
    TcSmDatapath::release_scale();
  }
  void apply(const TcCycle& cycle) override {
    for (unsigned i = 0; i < 4; ++i)
      if (cycle.parts[i].send)
        writes[i] = cycle.parts[i].before.sent;
    // 算术票据相对窗口内预约时间核对，不能借另一分区的进度。
    unsigned min_i = ~0u, min_r = ~0u, max_i = 0, max_r = 0;
    for (unsigned i = 0; i < 4; ++i) {
      const auto& a       = cycle.parts[i];
      auto&       history = bookings[i];
      if (a.book) {
        check(a.before.booked == history.size(), "预约乱序");
        history.push_back(cycle.now);
      }
      if (a.fire)
        check(history.at(a.before.issued) + 1 == cycle.now, "F 错拍");
      if (a.c_return)
        check(history.at(*a.c_return) + 6 == cycle.now, "C 返回错拍");
      if (a.c_read)
        check(history.at(*a.c_read) + 8 == cycle.now, "C 复核错拍");
      if (a.stages.back())
        check(history.at(*a.stages.back()) + 13 == cycle.now, "D 入队错拍");
      if (a.before.retired != a.after.retired)
        last_ack = tick;
      min_i = std::min(min_i, a.after.issued);
      max_i = std::max(max_i, a.after.issued);
      min_r = std::min(min_r, a.after.retired);
      max_r = std::max(max_r, a.after.retired);
    }
    issue_skew      = std::max(issue_skew, max_i - min_i);
    retire_skew     = std::max(retire_skew, max_r - min_r);
    unsigned active = 0;
    for (const auto& p : cycle.parts) {
      check(!(p.load && p.scale_send), "同沿 C/SF 双发");
      active += p.fire;
      returns += bool(p.c_return);
      sends += p.scale_send;
      conflicts += p.scale_conflict;
      wait += p.scale_wait;
    }
    full += active == 4;
    issues += active;
    TcSmDatapath::apply(cycle);
  }
};

struct MxBench : sc_core::sc_module {
  sc_core::sc_signal<bool>       clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>   pause;
  sc_core::sc_signal<TcCommand>  input;
  sc_core::sc_signal<TcResponse> output;
  BankedMemory                   sm{"sm"};
  TensorMemory                   tm{"tm"};
  Observer                       path{"path", sm, tm};
  TcFrontend                     front;
  std::mt19937                   rng{20261222};
  unsigned                       depth, tiles{}, outputs{}, checked_words{};
  explicit MxBench(sc_core::sc_module_name name, unsigned size)
      : sc_module(name), front("front", size), depth(size) {
    sm.clk(clk);
    sm.reset(reset);
    tm.clk(clk);
    tm.reset(reset);
    front.clk(clk);
    front.reset(reset);
    front.input(input);
    front.output(output);
    front.in_valid(iv);
    front.in_ready(ir);
    front.out_valid(ov);
    front.out_ready(ready);
    front.pause(pause);
    front.execution(path);
  }
  void edge(bool up) {
    clk = up;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  // 可选独立 warp 客户端，单独分配 128 列，不和尺度子区混写。
  std::function<void(unsigned, TmemAllocation)> peer;
  Words run(const std::vector<Step>& chain, Words ref, unsigned odd = 0, bool stress = false,
            unsigned stop = 0, bool split = false) {
    reset = true;
    iv = ready = false;
    pause      = 0;
    edge(false);
    edge(true);
    reset = false;
    edge(false);
    const unsigned n     = chain.front().d.n;
    const unsigned steps = chain.size();
    check(ref.size() == 128 * n && steps <= 21 && (!split || steps <= 8), "用例尺寸");
    check(sm.allocate(fp16_smem_bytes) == 0, "SMEM 分配");
    auto d = tm.allocate(256, 9);
    check(!peer || (!split && steps <= 8), "旁路分配");
    auto       left  = tm.allocate((split || peer) ? 128 : 256, 9);
    auto       right = split ? tm.allocate(128, 9) : left;
    const auto side  = peer ? tm.allocate(128, 10) : TmemAllocation{};
    path.set_allocation(d);
    path.set_scale_allocations(left, right);
    TmemLayout all{0, 0, 128, 256};
    Words      image(128 * 256, 0xdeadbeef);
    for (unsigned i = 0; i < ref.size(); ++i)
      image[i / n * 256 + i % n] = ref[i];
    tm.initialize(d, all, image);
    std::vector<TcCommand>  requests;
    std::vector<Words>      step_d;
    std::array<unsigned, 4> next_pair{};
    unsigned                loads = 0, scaled = 0;
    for (unsigned s = 0; s < steps; ++s) {
      const auto&    step = chain[s];
      const unsigned ac = odd + (split ? 4 : 12) * s, bc = split ? 8 * s : ac + 4;
      const auto     r = step.raw(s, left.base + ac, right.base + bc);
      check(TcDecodedCommand::decode(r).status == TcDecodeStatus::executable, "MX 被拒");
      const unsigned k = step.d.k(), groups = step.groups;
      requests.push_back({r, (1ull << 44) + s});
      sm.initialize(s * 4096, pack(step.a, k));
      sm.initialize(21 * 4096 + s * 8192, pack(step.b, k));
      // 未选字节置 NaN，独立装箱四副本。
      auto prepare = [&](TmemAllocation h, unsigned off, unsigned id, const Bytes& factors) {
        const unsigned cols = (factors.size() / groups + 31) / 32;
        Words          raw(128 * cols, 0xffffffff);
        for (unsigned i = 0; i < factors.size() / groups; ++i)
          for (unsigned p = 0; p < 4; ++p)
            for (unsigned g = 0; g < groups; ++g)
              raw[(32 * p + i % 32) * cols + i / 32] ^= unsigned(255 ^ factors[groups * i + g])
                                                        << (8 * (id + g));
        tm.initialize(h, {0, off, 128, cols}, raw);
      };
      if (step.d.block_scaled()) {
        ++scaled;
        prepare(left, ac, step.d.scale_a_id, step.sa);
        prepare(right, bc, step.d.scale_b_id, step.sb);
      }
      loads += step.load;
      if (!stop)
        for (unsigned i = 0; i < ref.size(); ++i) {
          const unsigned row = i / n, col = i % n;
          TcDotOperands  op{std::span(step.a).subspan(row * k, k),
                           std::span(step.b).subspan(col * k, k)};
          if (step.load)
            op.c = ref[i];
          if (step.d.block_scaled()) {
            op.scale_a = std::span(step.sa).subspan(row * groups, groups);
            op.scale_b = std::span(step.sb).subspan(col * groups, groups);
          }
          ref[i] = evaluate_tc_dot(step.d, op).reference;
        }
      if (!stop)
        step_d.push_back(ref);
    }
    unsigned sent = 0, received = 0, held = 0, accepted_sf = 0, released_sf = 0;
    for (unsigned t = 0; received < steps; ++t) {
      check(t < 18000, "失去进展");
      if (t == stop && stop) {
        check(path.sends && path.binds && received < steps, "复位未覆盖在途事务");
        return {};
      }
      iv    = sent < steps;
      input = sent < steps ? requests[sent] : TcCommand{};
      ready = !stress || (t > 140 && t % 17 >= 8);
      pause =
          stress
              ? ((t < 99 ? 16u : 0u) | (t % 7 == 0 ? 1u << 5 : 0u) | (t % 29 < 10 ? 8u << 10 : 0u))
              : 0;
      edge(false);
      path.tick = t;
      if (peer)
        peer(t, side);
      const bool push = iv.read() && ir.read(), pop = ov.read() && ready.read();
      if (ov.read()) {
        check(received < sent &&
                  output.read() == TcResponse{requests[received].tag, TcDecodeStatus::executable},
              "响应标签或状态");
        if (!ready.read())
          ++held;
        else
          path.last_response = t;
      }
      edge(true);
      // 只读观察更新阶段刚提交的 64 字，旧事务可能尚未离开 FIFO，不代替 TMEM。
      for (unsigned p = 0; p < 4; ++p) {
        auto& tag = path.writes[p];
        if (!tag)
          continue;
        if (!stop) {
          auto& q = tm.partitions[p].ports[0].writes;
          check(q.available() >= 64, "D 未整包提交");
          const unsigned pair = next_pair[p]++, step = pair / (n / 2);
          for (unsigned j = 0; j < 64; ++j) {
            const auto&    tx  = q.peek_at(q.available() - 64 + j);
            const unsigned row = p * 32 + j / 2, col = (2 * pair) % n + j % 2;
            check(tx.tag == *tag * 64 + j && tx.address == TmemAddress{row, col}.encode() &&
                      tx.allocation == d && tx.value == step_d.at(step)[row * n + col],
                  "逐步 D 出口不匹配");
            ++checked_words;
          }
        }
        tag.reset();
      }
      if (push)
        accepted_sf += chain[sent].d.block_scaled();
      if (pop)
        released_sf += chain[received].d.block_scaled();
      sent += push;
      received += pop;
      check(path.binds == accepted_sf && path.pops == released_sf, "伴随窗口握手不一致");
    }
    for (auto batches : next_pair)
      check(batches == steps * n / 2, "D 发包不守恒");
    check(path.last_ack < path.last_response, "完成早于最后写确认");
    path.held_cycles = held;
    check(!stress || held, "未覆盖响应停收");
    check(!ov.read() && path.issues == steps * n * 2 && path.returns == loads * n * 2,
          "C 或发射计数");
    const unsigned packets = 1 + ((split ? 0 : odd) + (n + 31) / 32 + 1) / 2;
    check(path.sends == 4 * scaled * packets && sm.statistics().reads == steps * (128 + n) * 8,
          "SF/SMEM 计数");
    for (const auto& p : tm.partitions) {
      const auto mem = p.statistics();
      check(p.idle() && !p.pair_statistics().read_response_stalls[0] &&
                mem.client_reads[0] == loads * n * 32 + scaled * (n + 32) &&
                mem.client_writes[0] == steps * n * 32,
            "TMEM 流量");
    }
    const auto actual = tm.snapshot(d, all);
    for (unsigned i = 0; i < ref.size(); ++i) {
      const auto idx = i / n * 256 + i % n;
      if (ref[i] != actual[idx]) {
        std::cerr << "mismatch " << steps << " " << n << " " << i << " " << std::hex << ref[i]
                  << " " << actual[idx] << std::dec << "\n";
        throw std::logic_error("MX 结果错误");
      }
      image[idx] = ref[i];
    }
    check(actual == image, "越界写");
    tiles++;
    outputs += ref.size();
    if (n == 256 && steps >= 8 && !stress && !peer) {
      const auto  ack    = path.last_ack;
      const auto& timing = path.counters().instructions;
      check(path.windows == 1 && timing.front().first == 40 && timing.back().ack == ack &&
                ack == 58 + steps * 128 + (steps - 2) * packets && path.full == steps * 128 &&
                path.conflicts == 4 * (steps - 2) * packets && !path.wait,
            "A1 真实执行时序漂移");
      std::cout << "peak," << steps << ',' << odd << ',' << timing.front().first << ','
                << timing.back().last << ',' << ack << ',' << path.conflicts / 4 << '\n';
    }
    return ref;
  }
};
}
