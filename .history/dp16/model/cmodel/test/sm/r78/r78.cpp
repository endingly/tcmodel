#include "../mx_warp_bench.hpp"

namespace {
constexpr auto fp4_kind = TcKind::mxf4nvf4;

Step quad(unsigned n, bool load = true) {
  return Step(n, fp4_kind, load, 4);
}

void profile() {
  using enum TcDecodeStatus;
  Step t = quad(64);
  for (unsigned s : {0u, 1u}) {
    const auto raw     = t.raw(s, 256, 260);
    const auto decoded = TcDecodedCommand::decode(raw);
    check(decoded.status == executable && decoded.scale_vectors == 4 &&
              decode_tc_mx64(raw).status == unsupported &&
              decode_tc_mx32(raw).status == unsupported &&
              decode_tc_instruction(raw).status == unsupported,
          "四块构建能力泄漏");
    auto bad = raw;
    bad.idesc |= 2u << 29;
    check(decode_tc_r78(bad).status == illegal, "错误的字节 ID");
    bad         = raw;
    bad.scale_b = 511;
    check(decode_tc_r78(bad).status == illegal, "越界 SFB");
    bad = raw;
    bad.scale_a.reset();
    check(decode_tc_r78(bad).status == illegal, "缺少 SFA");
    bad               = raw;
    bad.scale_input_d = 0;
    check(decode_tc_r78(bad).status == illegal, "块尺度与 C 移位混用");
    bad   = raw;
    bad.d = 1;
    check(decode_tc_r78(bad).status == unsupported, "非偶列 D");
    bad = raw;
    bad.idesc &= ~(1u << 23);
    check(decode_tc_r78(bad).status == unsupported, "UE4M3 误放行");
    TcDecodedCommand external{7, executable, decoded, {128, 64, 1, true}};
    check(external.valid_execution(), "手工入口拒绝有效命令");
    external.instruction->scale_vectors = 2;
    check(!external.valid_execution(), "篡改尺度组数");
  }
}

// 每块一项 ±0.5×0.5，整数为 ±1，实际值为 ±2^e。
void powers(Step& t, std::array<int, 4> coeff, std::array<int, 4> exp) {
  for (unsigned g = 0; g < 4; ++g) {
    const unsigned sum = exp[g] + 256;
    check(sum <= 508, "指数越界");
    for (unsigned m = 0; m < 128; ++m) {
      t.a[m * 64 + g * 16] = coeff[g] == 0 ? 0 : coeff[g] > 0 ? 1 : 9;
      t.sa[m * 4 + g]      = sum / 2;
    }
    for (unsigned n = 0; n < t.d.n; ++n) {
      t.b[n * 64 + g * 16] = 1;
      t.sb[n * 4 + g]      = sum - sum / 2;
    }
  }
}

struct Bench : MxWarpBench {
  using MxWarpBench::MxWarpBench;
  void contention(bool write) {
    MxWarpBench::contention(write, [&] { stream(256, 8); });
  }

  void directed() {
    Step t = quad(8);
    powers(t, {1, -1, 1, 1}, {252, 252, -150, -256});
    t.a[64 + 48]    = 9;
    const auto tiny = run({t}, Words(1024, 0x007fffff));
    check(tiny[0] == 0x00800000 && tiny[8] == 0x007fffff, "双抵消跨次正规边界");
    powers(t, {1, 1, 1, 0}, {0, -24, -25, 0});
    check(run({t}, Words(1024))[0] == 0x3f800001, "跨三个分段取 sticky");
    powers(t, {1, -1, 0, 0}, {0, -100, 0, 0});
    check(run({t}, Words(1024))[0] == 0x3f800000, "复制位恰为首位");
    powers(t, {1, 1, -1, 0}, {0, -100, 0, 0});
    check(run({t}, Words(1024))[0] == (27u << 23), "跨对抵消");
    powers(t, {1, -1, 1, 0}, {100, 100, -120, 0});
    check(run({t}, Words(1024, 0x80000000))[0] == (7u << 23), "高位抵消");
    powers(t, {1, 1, 0, 0}, {-24, -256, 0, 0});
    Step u = quad(8);
    powers(u, {-1, 0, 0, 0}, {0, 0, 0, 0});
    check(run({t, u}, Words(1024, 0x3f800000))[0] == 0x34000000, "跨指令必须逐步舍入");
    check(path.windows == 1, "4X 与 block16 应同窗");
    Step two(8, fp4_kind);
    two.a.assign(128 * 64, 2);
    two.b.assign(8 * 64, 2);
    run({two, t, u, two}, Words(1024));
    check(path.windows == 3, "同 fp4_kind 的不同块长必须切窗");
    Step z = quad(8, false);
    z.a.assign(128 * 64, 8);
    z.b.assign(8 * 64, 2);
    for (unsigned g = 0; g < 4; ++g) {
      z.sa[(g + 1) * 4 + g] = 255;
      z.sb[(g + 1) * 4 + g] = 255;
    }
    const auto covered = run({z}, Words(1024, 0x7fc00000));
    check(covered[0] == 0x80000000, "覆盖负零");
    for (unsigned i = 1; i <= 4; ++i)
      check(covered[i] == 0x7fc00000 && covered[8 * i] == 0x7fc00000, "尺度 NaN 旁路");
    z.load = true;
    Words c(1024);
    c[5]               = 0x7f800000;
    c[6]               = 0xff800000;
    c[7]               = 0x7fc01234;
    const auto special = run({z}, c);
    check(!special[0] && special[5] == 0x7f800000 && special[6] == 0xff800000 &&
              special[7] == 0x7fc00000,
          "C 零符号或特殊值");
    z = quad(8);
    z.a.assign(128 * 64, 7);
    z.b.assign(8 * 64, 7);
    for (unsigned i = 64; i < 128; ++i)
      z.a[i] = 15;
    const auto max = run({z}, Words(1024));
    check(max[0] == std::bit_cast<unsigned>(2304.0f) && max[8] == std::bit_cast<unsigned>(-2304.0f),
          "四槽同号端点");
  }

  void midpoints() {
    // 每行与每列的四对尺度均由实际 A1 入口提供。
    // 以对角线控制 C 的指数和半 ulp，其他点也和 fmodel 比对。
    for (unsigned top : {0u, 128u}) {
      auto t = quad(128);
      powers(t, {1, -1, 1, 1}, {252, 252, 0, -256});
      Words c(128 * 128);
      for (unsigned i = 0; i < 128; ++i) {
        const unsigned field = std::min(254u, i + top);
        const unsigned sum   = std::max(1u, field) + 105;
        t.sa[4 * i + 2]      = sum / 2;
        t.sb[4 * i + 2]      = sum - sum / 2;
        c[i * 129]           = (field << 23) | (i % 2 ? 0x7fffff : 0u);
      }
      for (unsigned sign : {0u, 1u}) {
        t.d.negate_a = sign;
        for (auto& v : c)
          v = (v & 0x7fffffff) | (sign << 31);
        for (unsigned delta : {0u, 1u, 9u}) {
          for (unsigned i = 0; i < 128; ++i)
            t.a[i * 64 + 48] = delta;
          auto result = run({t}, c);
          for (unsigned i = 0; i < 128; ++i) {
            const bool up = delta == 1 || (!delta && i % 2);
            check(result[i * 129] == c[i * 129] + up, "半 ulp 和深尾舍入方向");
          }
        }
      }
    }
  }

  void stream(unsigned n, unsigned steps, bool stress = false, unsigned odd = 0, unsigned stop = 0,
              bool extreme = false) {
    std::vector<Step> chain;
    for (unsigned s = 0; s < steps; ++s) {
      auto& t      = chain.emplace_back(n, fp4_kind, !extreme || s != 0, 4);
      t.d.negate_a = s & 1;
      t.d.negate_b = s & 2;
      for (auto& v : t.a)
        v = rng() % 16;
      for (auto& v : t.b)
        v = rng() % 16;
      for (auto& v : t.sa)
        v = extreme ? rng() % 256 : 80 + rng() % 95;
      for (auto& v : t.sb)
        v = extreme ? rng() % 256 : 80 + rng() % 95;
    }
    Words c(n * 128, 0x3f000000);
    if (extreme)
      for (auto& v : c)
        v = rng();
    run(chain, c, odd, stress, stop, n == 40);
    if (stop)
      return;
    if (stress) {
      check(path.issue_skew > 0 && path.retire_skew > 0 && path.held_cycles, "错峰或停收未命中");
      std::cout << "stress," << depth << ',' << n << ',' << steps << ',' << path.windows << ','
                << path.issue_skew << ',' << path.retire_skew << ',' << path.held_cycles << ','
                << path.last_ack << ',' << path.last_response << '\n';
    }
    if (n == 256 && steps >= 8 && !stress && !peer) {
      const auto& trace = path.counters().instructions;
      for (unsigned s = 1; s < steps; ++s)
        check(trace[s].first - trace[s - 1].first == (s == 1 ? 128 : 133 + odd), "稳态步距漂移");
      std::cout << "interval," << steps << ',' << odd << ',' << trace[2].first - trace[1].first
                << ',' << path.full << ',' << path.sends / 4 << ',' << path.returns / 4 << ','
                << path.last_response << '\n';
    }
  }
};
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 2, "depth");
    const auto depth = std::stoul(argv[1]);
    profile();
    Bench b("bench", depth);
    if (depth == 4) {
      b.directed();
      b.midpoints();
      for (unsigned n = 8; n <= 256; n += 8)
        b.stream(n, 1, false, n / 8 % 2, 0, true);
      for (unsigned t : {4, 45, 167, 512})
        b.stream(256, 8, false, 0, t);
      b.stream(256, 8, false);
      b.stream(256, 21, false);
      b.stream(256, 21, false, 1);
      b.stream(256, 8, true);
      b.contention(false);
      b.contention(true);
    }
    b.stream(40, 8, true, 1);
    b.stream(8, 10, false);
    b.stream(72, 4, false, 1, 0, true);
    std::cout << "depth," << depth << ',' << b.tiles << ',' << b.outputs << ',' << b.checked_words
              << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
