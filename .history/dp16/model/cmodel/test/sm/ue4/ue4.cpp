#include <string_view>
#include "../mx_warp_bench.hpp"

namespace {
using enum TcScaleType;
using Pattern = std::string_view;

Step quad(unsigned n, bool small = true, bool load = true) {
  Step t(n, TcKind::mxf4nvf4, load, 4);
  if (small) {
    t.d.scale_type = ue4m3;
    std::ranges::fill(t.sa, 0x38);
    std::ranges::fill(t.sb, 0x38);
  }
  return t;
}

void profile() {
  using enum TcDecodeStatus;
  for (unsigned s : {0u, 1u}) {
    const auto raw = quad(64).raw(s, 256, 260);
    auto       d   = TcDecodedCommand::decode(raw);
    check(d.status == executable && d.scale_vectors == 4 && d.idesc.scale_type == ue4m3 &&
              decode_tc_r78(raw).status == unsupported &&
              decode_tc_mx64(raw).status == unsupported &&
              decode_tc_mx32(raw).status == unsupported &&
              decode_tc_instruction(raw).status == unsupported,
          "UE4 能力集泄漏");
    TcDecodedCommand external{7, executable, d, {128, 64, 1, true}};
    check(external.valid_execution(), "有效 UE4 被拒");
    external.instruction->idesc.scale_type = ue8m0;
    check(!external.valid_execution(), "篡改尺度类型");
    auto bad  = raw;
    bad.scale = TcScale::x2;
    check(decode_tc_ue4(bad).status == illegal, "UE4 双块");
    bad = raw;
    bad.idesc |= 2u << 29;
    check(decode_tc_ue4(bad).status == illegal, "UE4 非零字节 ID");
    bad         = raw;
    bad.scale_b = 511;
    check(decode_tc_ue4(bad).status == illegal, "UE4 SFB 越界");
    bad   = raw;
    bad.d = 1;
    check(decode_tc_ue4(bad).status == unsupported, "UE4 非偶列 D");
  }
}

struct Bench : MxWarpBench {
  using MxWarpBench::MxWarpBench;

  void directed() {
    // 同一槽再次使用时必须能更换尺度类型。首步覆盖旧 NaN。
    std::vector<Step> chain;
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned i = j % 4;
      auto&          t = chain.emplace_back(quad(8, i == 1 || i == 2, j != 0));
      t.a[0]           = i == 3 ? 10 : 2;
      t.b[0]           = 2;
      t.sa[0]          = i == 3 ? 0x80 : 0x38;
      t.sb[0]          = i == 3 ? 0x7f : 0x38;
    }
    check(run(chain, Words(1024, 0x7fc00000))[0] == 0 && path.windows == 1, "同窗换型");
    auto t = quad(8, false);
    Step two(8, TcKind::mxf4nvf4);
    run({two, quad(8), t, two}, Words(1024));
    check(path.windows == 3, "换块长必须切窗");

    auto v = quad(8);
    v.a[0] = v.b[0] = v.a[16] = v.b[16] = 1;
    v.sa[0] = v.sb[0] = 0x50;
    v.sa[1] = v.sb[1] = 1;
    check(run({v}, Words(1024, 1))[0] == 0x41800001, "正微扰");
    check(run({v}, Words(1024, 0x80000001))[0] == 0x41800000, "负微扰");
    auto cancel  = quad(8);
    cancel.a[0]  = 9;
    cancel.b[0]  = 1;
    cancel.sa[0] = cancel.sb[0] = 0x50;
    check(run({v, cancel}, Words(1024, 1))[0] == 0x36000000, "跨步只反馈舍入后的 D");

    auto z = quad(8, true, false);
    std::ranges::fill(z.a, 10);
    std::ranges::fill(z.b, 2);
    std::ranges::fill(z.sa, 0);
    z.a[64] = 13;
    z.a[65] = 2;
    for (unsigned g = 0; g < 4; ++g) {
      z.sa[4 * (g + 2) + g] = 127;
      z.sb[4 * (g + 2) + g] = 127;
    }
    auto result = run({z}, Words(1024, 0x7fc00000));
    check(result[0] == 0x80000000 && !result[8], "零尺度不能从块和推断零符号");
    for (unsigned j = 2; j < 6; ++j)
      check(result[j] == 0x7fc00000 && result[8 * j] == 0x7fc00000, "尺度 NaN");
    z.load = true;
    Words c(1024);
    c[1]   = 0xff800000;
    c[2]   = 0x7f800000;
    c[6]   = 0x7fa00001;
    result = run({z}, c);
    check(!result[0] && result[1] == c[1] && result[2] == 0x7fc00000 && result[6] == 0x7fc00000,
          "C 分类");
    auto x = quad(8);
    std::ranges::fill(x.a, 15);
    std::ranges::fill(x.b, 7);
    std::ranges::fill(x.sa, 0);
    x.sa[0] = x.sb[0] = 0x77;
    check(run({x}, Words(1024))[0] == 0xcbfd2000, "20 位补码必须在 CPA 后符号扩展");
    std::ranges::fill(x.sa, 126);
    std::ranges::fill(x.sb, 126);
    std::fill_n(x.a.begin(), 64, 7);
    result         = run({x}, Words(1024));
    const auto max = std::bit_cast<unsigned>(float(2304 * 448 * 448));
    check(result[0] == max && result[8] == (max | 0x80000000), "同号极值");
    for (unsigned field = 0; field < 256; ++field)
      c[field] = field << 23 | (field & 1 ? 0x807fffffu : 0);
    run({v}, c);
  }

  void stream(Pattern pattern, unsigned n, unsigned steps, unsigned odd = 0, bool stress = false,
              unsigned stop = 0, bool extreme = false) {
    std::vector<Step> chain;
    for (unsigned s = 0; s < steps; ++s) {
      const bool small = pattern[s % pattern.size()] == '4';
      auto&      t     = chain.emplace_back(quad(n, small, !extreme || s != 0));
      t.d.negate_a     = s & 1;
      t.d.negate_b     = s & 2;
      for (auto& v : t.a)
        v = rng() % 16;
      for (auto& v : t.b)
        v = rng() % 16;
      for (auto* side : {&t.sa, &t.sb})
        for (auto& v : *side)
          v = small ? rng() % (extreme ? 128 : 127) : (extreme ? rng() % 256 : 115 + rng() % 25);
    }
    Words c(n * 128, 0x3f000000);
    if (extreme)
      for (auto& v : c)
        v = rng();
    run(chain, c, odd, stress, stop, n == 40);
    if (stop || peer)
      return;
    if (steps > 1)
      check(path.windows == (depth <= 1 ? steps : 1), "四块换型意外切窗");
    if (stress) {
      check(path.issue_skew && path.retire_skew && path.held_cycles, "未命中反压");
      std::cout << "stress," << depth << ',' << n << ',' << steps << ',' << path.windows << ','
                << path.issue_skew << ',' << path.retire_skew << ',' << path.held_cycles << ','
                << path.last_ack << ',' << path.last_response << '\n';
    } else if (n == 256 && steps >= 8) {
      const auto& trace = path.counters().instructions;
      for (unsigned s = 1; s < steps; ++s)
        check(trace[s].first - trace[s - 1].first == (s == 1 ? 128 : 133 + odd), "稳态步距");
      std::cout << "interval," << pattern << ',' << steps << ',' << odd << ','
                << trace[2].first - trace[1].first << ',' << path.full << ',' << path.sends / 4
                << ',' << path.returns / 4 << ',' << path.last_response << '\n';
    }
  }

  void invalid(bool right) {
    auto t                       = quad(256);
    (right ? t.sb : t.sa).back() = 0x80;
    // 故意禁用预先数值求值，在真实预约入口触发填充错误。
    try {
      run({t}, Words(128 * 256), 0, false, 500);
    } catch (const std::exception& ex) {
      check(std::string_view(ex.what()).find("UE4M3 高位非零") != Pattern::npos &&
                path.binds == 1 && path.sends && !path.pops,
            "未由真实 A1 入口拒绝");
      std::cout << "invalid," << (right ? "b" : "a") << ',' << path.tick << ',' << path.issues
                << '\n';
      return;
    }
    throw std::logic_error("UE4 非法填充误放行");
  }
};
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 2, "depth");
    profile();
    Pattern arg = argv[1];
    if (arg == "invalid-a" || arg == "invalid-b") {
      Bench b("bench", 4);
      b.invalid(arg == "invalid-b");
      return 0;
    }
    const auto depth = std::stoul(argv[1]);
    Bench      b("bench", depth);
    if (depth == 4) {
      b.directed();
      for (unsigned n = 8; n <= 256; n += 8)
        b.stream("4", n, 1, n / 8 % 2, false, 0, true);
      for (unsigned t : {4u, 45u, 167u, 512u})
        b.stream("4884", 256, 8, 0, false, t);
      for (auto pattern : {"4", "84", "4884"}) {
        b.stream(pattern, 256, 8);
        b.stream(pattern, 256, 21);
        b.stream(pattern, 256, 21, 1);
      }
      b.stream("8448", 256, 8, 0, true);
      for (bool write : {false, true})
        b.contention(write, [&] { b.stream("4884", 256, 8); });
    }
    b.stream("4884", 40, 8, 1, true);
    b.stream("8448", 8, 10);
    b.stream("48", 72, 4, 1, false, 0, true);
    std::cout << "depth," << depth << ',' << b.tiles << ',' << b.outputs << ',' << b.checked_words
              << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
