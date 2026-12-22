#include "../mx_bench.hpp"

namespace {
struct Bench : MxBench {
  using MxBench::MxBench;
  void stream(unsigned n, unsigned steps, TcKind kind, bool stress = false, unsigned odd = 0,
              unsigned stop = 0) {
    std::vector<Step> ops;
    for (unsigned i = 0; i < steps; ++i) {
      auto& t        = ops.emplace_back(n, kind, true);
      t.d.scale_a_id = (i % 2) * 2;
      t.d.scale_b_id = (i / 2 % 2) * 2;
      t.d.negate_a   = i & 2;
      t.d.negate_b   = i & 1;
      for (auto& v : t.a)
        v = rng() % 16;
      for (auto& v : t.b)
        v = rng() % 16;
      for (auto& v : t.sa)
        v = 80 + rng() % 95;
      for (auto& v : t.sb)
        v = 80 + rng() % 95;
    }
    run(ops, Words(n * 128, 0x3f000000), odd, stress, stop, n == 40);
  }
  void directed() {
    Step t(8, TcKind::mxf4);
    // 第一项 0.5*0.5 的 14 位整数为 1；两块底指数分别为 0、-100。
    for (unsigned i = 0; i < 128; ++i) {
      t.a[64 * i] = t.a[64 * i + 32] = 1;
      t.sa[2 * i]                    = 128;
      t.sa[2 * i + 1]                = 78;
    }
    for (unsigned i = 0; i < 8; ++i) {
      t.b[64 * i] = t.b[64 * i + 32] = 1;
      t.sb[2 * i]                    = 128;
      t.sb[2 * i + 1]                = 78;
    }
    t.a[64 + 32]  = 9;  // -0.5
    t.a[128]      = 0;
    t.a[192]      = 3;  // H=3，比较器若截掉高位，会把 -1 误判为全抵消
    t.sa[8]       = 255;
    t.sa[11]      = 255;
    t.a[384 + 32] = 0;
    t.sb[2]       = 191;
    t.sb[3]       = 255;
    Words c(1024, 0xbf800000);
    c[16]        = 0;
    c[32]        = 0x7f800000;
    const auto d = run({t}, c);
    check(d[0] == (27u << 23) && d[8] == (0x80000000u | (27u << 23)) && d[16] == d[0] &&
              d[24] == 0x40000000 && d[32] == 0x7fc00000 && d[40] == 0x7fc00000 && d[48] == 0 &&
              d[1] == 0x7fc00000,
          "远块恢复、NaN 或比较器错误");
    // 低项改变精确中点的舍入方向，不能把远块简单丢掉。
    auto mid = run({t}, Words(1024, 103u << 23));
    check(mid[0] == 0x3f800001 && mid[8] == 0x3f800000, "中点方向错误");
    Step z(8, TcKind::mxf4nvf4, false);
    z.a.assign(128 * 64, 8);
    z.b.assign(8 * 64, 2);
    z.sa[2]   = 255;
    auto zero = run({z}, Words(1024, 0x7fc00000));
    check(zero[0] == 0x80000000 && zero[8] == 0x7fc00000, "覆盖负零或 NaN");
    z.load = true;
    check(run({z}, Words(1024))[0] == 0, "显式 +0");
    z.a.assign(128 * 64, 7);
    z.b.assign(8 * 64, 7);
    for (unsigned i = 0; i < 64; ++i)
      z.a[i + 64] = 15;
    z.sa.assign(128 * 2, 127);
    auto max = run({z}, Words(1024));
    check(max[0] == std::bit_cast<unsigned>(2304.0f) && max[8] == std::bit_cast<unsigned>(-2304.0f),
          "槽端点");
    Step k32(8, e2m1, e2m1);
    run({k32, z, t, k32}, Words(1024));
    check(path.windows == 4, "K32/K64 或不同 kind 混窗");
  }
  void limits() {
    // 在同一个 tile 的对角线上独立控制两个指数；其余输出也逐字验算。
    constexpr unsigned n = 128;
    Step               t(n, TcKind::mxf4nvf4);
    t.d.scale_a_id = 2;
    Words c(n * n, 0);
    auto  scale = [&](unsigned i, unsigned g, int e) {
      const unsigned sum = static_cast<unsigned>(e + 256);
      t.sa[2 * i + g]    = sum / 2;
      t.sb[2 * i + g]    = sum - sum / 2;
    };
    for (unsigned i = 0; i < n; ++i) {
      t.a[64 * i] = t.b[64 * i] = t.b[64 * i + 32] = 1;
      t.a[64 * i + 32]                             = 9;
      if (i < 14) {
        // H = 28*144+64 = 4096，C 为反号次正规数，比较范围含 q=-12 和 -13。
        int h = -162 + int(i);
        for (unsigned k = 0; k < 28; ++k)
          t.a[64 * i + k] = t.b[64 * i + k] = 7;
        t.a[64 * i + 28] = t.b[64 * i + 28] = 6;
        scale(i, 0, h);
        scale(i, 1, h - 80);
        c[i * n + i] = 0x80000000u | (i ? 1u << (i - 1) : 1u);
      } else if (i < 44) {
        // 移位量过大且 C 是 -0，不得因截断到零而假匹配。
        scale(i, 0, int(i) - 140);
        scale(i, 1, -230);
        c[i * n + i] = 0x80000000;
      } else {
        const unsigned gaps[] = {0, 1, 12, 13, 14, 62, 63, 64, 65, 100, 254, 508};
        const int      gap = gaps[(i / 2) % 12], h = gap > 256 ? 252 : 0;
        scale(i, i % 2, h);
        scale(i, 1 - i % 2, h - gap);
        c[i * n + i] = i % 4 < 2 ? 0xbf800000 : 0x3f800000;
      }
    }
    scale(127, 0, -150);
    t.a[64 * 127 + 32] = 0;
    c.back()           = 0x007fffff;
    const auto out     = run({t}, c);
    for (unsigned i = 1; i < 14; ++i)
      check(out[i * n + i] == 0x80000000u, "次正规抵消后远块符号丢失");
    for (unsigned i = 14; i < 44; ++i)
      check(out[i * n + i] == ((i - 13) << 23), "超界判等误触发");
    check(out.back() == 0x00800000u, "次正规 RNE 进位");
  }
  void random() {
    for (auto kind : {TcKind::mxf4, TcKind::mxf4nvf4})
      for (unsigned j = 0; j < 8; ++j) {
        Step t(72, kind, j % 2);
        t.d.scale_a_id = (j & 1) * 2;
        t.d.scale_b_id = j & 2;
        t.d.negate_a   = j & 4;
        t.d.negate_b   = j & 2;
        Words c(128 * 72);
        for (auto& v : c)
          v = rng();
        for (auto& v : t.a)
          v = rng() % 16;
        for (auto& v : t.b)
          v = rng() % 16;
        for (auto& v : t.sa)
          v = rng();
        for (auto& v : t.sb)
          v = rng();
        run({t}, c, j % 2);
      }
  }
};

void profile() {
  for (auto kind : {TcKind::mxf4, TcKind::mxf4nvf4}) {
    Step t(64, kind);
    auto r = t.raw(0, 64, 68);
    check(decode_tc_mx32(r).status == TcDecodeStatus::unsupported &&
              TcDecodedCommand::decode(r).status == TcDecodeStatus::executable,
          "能力集");
    if (kind == TcKind::mxf4) {
      r.scale = TcScale::implicit;
      check(decode_tc_mx64(r).status == TcDecodeStatus::executable, "隐式 2X");
    } else {
      r.scale = TcScale::block16;
      check(decode_tc_mx64(r).status == TcDecodeStatus::unsupported, "误开 block16");
      t.d.scale_type = TcScaleType::ue4m3;
      r.idesc        = t.d.encode();
      check(decode_tc_mx64(r).status == TcDecodeStatus::unsupported, "误开 UE4M3");
    }
  }
}
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 2, "depth");
    const auto depth = std::stoul(argv[1]);
    profile();
    Bench b("bench", depth);
    if (depth == 4) {
      b.directed();
      b.limits();
      b.random();
      for (unsigned t : {4, 45, 167})
        b.stream(256, 4, TcKind::mxf4, false, 0, t);
      b.stream(256, 8, TcKind::mxf4);
      b.stream(256, 21, TcKind::mxf4);
      b.stream(256, 21, TcKind::mxf4nvf4, false, 1);
    }
    b.stream(40, 8, TcKind::mxf4nvf4, true, 1);
    b.stream(8, 10, TcKind::mxf4);
    std::cout << "depth," << depth << ',' << b.tiles << ',' << b.outputs << ',' << b.checked_words
              << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
