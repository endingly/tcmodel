#include "../mx_bench.hpp"
namespace {
void profile() {
  Step step(64, e4m3, e5m2);
  auto r = step.raw(0, 64, 68);
  using enum TcDecodeStatus;
  check(decode_tc_instruction(r).status == unsupported &&
            decode_tc_early12(r).status == unsupported &&
            TcDecodedCommand::decode(r).status == executable,
        "执行能力集泄漏");
  auto reject = [&](TcInstruction bad, TcDecodeStatus status) {
    check(decode_tc_mx32(bad).status == status, "非法或未支持的操作误放行");
  };
  auto bad = r;
  bad.scale_a.reset();
  reject(bad, illegal);
  bad         = r;
  bad.scale_b = 511;
  reject(bad, illegal);
  bad         = r;
  bad.scale_a = 509;
  reject(bad, illegal);
  bad               = r;
  bad.scale_input_d = 1;
  reject(bad, illegal);
  bad   = r;
  bad.d = 3;
  reject(bad, unsupported);
  bad   = r;
  bad.a = make_sw32(fp16_smem_bytes - 256).encode();
  reject(bad, illegal);
  bad           = r;
  bad.collector = TcCollector::fill;
  reject(bad, unsupported);
  step.d.a_type = step.d.b_type = e2m1;
  for (auto k : {TcKind::mxf4, TcKind::mxf4nvf4}) {
    step.d.kind = k;
    bad         = step.raw(0, 64, 68);
    bad.scale   = TcScale::block32;
    reject(bad, unsupported);
  }
}

struct Bench : MxBench {
  using MxBench::MxBench;
  void pairs() {
    for (auto x : {e4m3, e5m2, e2m3, e3m2, e2m1})
      for (auto y : {e4m3, e5m2, e2m3, e3m2, e2m1}) {
        Step step(8, x, y);
        auto randomize = [&](TcType t, Words& values) {
          unsigned mask = t == e2m1 ? 15 : t == e2m3 || t == e3m2 ? 63 : 255;
          for (auto& v : values)
            v = rng() & mask;
        };
        randomize(x, step.a);
        randomize(y, step.b);
        for (auto& v : step.sa)
          v = rng();
        for (auto& v : step.sb)
          v = rng();
        Words c(1024);
        for (auto& v : c)
          v = rng();
        for (unsigned i = 0; i < 4; ++i) {
          step.load         = i != 0;
          step.d.negate_a   = i & 1;
          step.d.negate_b   = i & 2;
          step.d.scale_a_id = i;
          step.d.scale_b_id = (i + unsigned(x) + unsigned(y)) % 4;
          run({step}, c, i % 2);
        }
      }
  }

  void directed() {
    // A 的行枚举因子高/低半，B 的列枚举全部 256 个值，精确和为 1×2^delta。
    for (unsigned part = 0; part < 2; ++part) {
      Step s(256, e4m3, e4m3, false);
      for (unsigned i = 0; i < 128; ++i) {
        s.a[32 * i] = 0x38;
        s.sa[i]     = 128 * part + i;
      }
      for (unsigned i = 0; i < 256; ++i) {
        s.b[32 * i] = 0x38;
        s.sb[i]     = i;
      }
      const auto d = run({s}, Words(128 * 256, 0x7fc00000), part);
      for (unsigned i = 0; i < d.size(); ++i) {
        const int      a = s.sa[i / 256], b = s.sb[i % 256], e = a + b - 254;
        const unsigned expected = a == 255 || b == 255 ? 0x7fc00000u
                                  : e > 127            ? 0x7f800000u
                                  : e >= -126          ? unsigned(e + 127) << 23
                                  : e >= -149          ? 1u << (e + 149)
                                                       : 0;
        check(d[i] == expected, "UE8M0 全组合");
      }
    }
    // 精确点积为 1，调整后为 2^128。不能在加上 -2^127 之前溢出。
    Step t(8, e5m2, e5m2);
    for (unsigned i = 0; i < 128; ++i)
      t.a[32 * i] = 0x3c;
    for (unsigned i = 0; i < 8; ++i)
      t.b[32 * i] = 0x3c;
    t.sa[0]  = 254;
    t.sb[0]  = 128;
    t.sa[1]  = 0;
    t.sb[1]  = 104;
    t.sa[2]  = 255;
    t.a[64]  = 0;
    t.sa[3]  = 255;
    t.a[96]  = 0x7c;
    t.sa[4]  = 0;
    t.a[128] = 1;
    t.sb[4]  = 0;
    t.b[128] = 1;
    t.sa[5]  = 254;
    t.sb[5]  = 254;
    for (unsigned k = 0; k < 32; ++k)
      t.a[160 + k] = t.b[160 + k] = 0x7b;
    t.sa[7]      = 254;
    t.sb[7]      = 128;
    t.sa[6]      = 255;
    t.a[192 + 1] = 0xbc;
    t.b[192 + 1] = 0x3c;
    Words c(1024);
    c[63]             = 0xff7fffff;  // 2^128 与最大负有限 FP32 相消，留下 2^104
    c[0]              = 0xff000000;
    c[9]              = 1;
    c[18]             = 0x7f800000;
    c[7]              = 0xff800000;
    const auto result = run({t}, c);
    check(result[0] == 0x7f000000 && result[9] == 2 && result[18] == 0x7fc00000 &&
              result[27] == 0x7fc00000 && !result[36] && result[45] == 0x7f800000 &&
              result[54] == 0x7fc00000 && result[63] == 0x73800000,
          "移位边界或 NaN 优先级");
  }

  void boundaries() {
    // 依赖链跨缩放/无缩放、同族异格式。旧窗口必须排空，C 来自上一窗口。
    Step a(8, e4m3, e5m2);
    for (unsigned i = 0; i < 128; ++i)
      a.a[32 * i] = 0x38;
    for (unsigned i = 0; i < 8; ++i)
      a.b[32 * i] = 0x3c;
    a.sa.assign(128, 128);
    Step b         = a;
    b.d.kind       = TcKind::f8f6f4;
    b.d.scale_type = TcScaleType::none;
    Step c         = a;
    c.d.a_type     = e2m1;
    for (unsigned i = 0; i < 128; ++i)
      c.a[32 * i] = 2;
    const auto total = run({a, b, a, c}, Words(1024));
    check(path.windows == 4 && total[0] == 0x40e00000, "缩放窗口混接");
    // 显式 +0 和覆盖模式对全负零的处理不同。非零抵消保留 +0。
    Step z(8, e4m3, e4m3, false);
    z.a.assign(128 * 32, 0x80);
    z.b.assign(8 * 32, 0x38);
    z.sa.assign(128, 0);
    z.sb.assign(8, 254);
    z.a[32]    = 0x38;
    z.a[33]    = 0xb8;
    z.a[64]    = 0xb8;
    z.sa[2]    = 0;
    z.sb[2]    = 0;
    z.sa[3]    = 255;
    auto zeros = run({z}, Words(1024, 0x7f800000));
    check(zeros[0] == 0x80000000 && zeros[8] == 0 && zeros[18] == 0x80000000 &&
              zeros[24] == 0x7fc00000,
          "负零、抵消或尺度异常");
    z.load = true;
    zeros  = run({z}, Words(1024));
    check(!zeros[0] && !zeros[8], "显式零未参与累加");
  }

  void stream(unsigned n, unsigned steps, bool stress, unsigned odd = 0, unsigned stop = 0) {
    std::vector<Step> ops;
    for (unsigned i = 0; i < steps; ++i) {
      auto& t        = ops.emplace_back(n, e4m3, e5m2);
      t.d.scale_a_id = i % 4;
      t.d.scale_b_id = (i / 4) % 4;
      t.d.negate_a   = i & 1;
      t.d.negate_b   = i & 2;
      for (auto& v : t.a)
        v = (rng() & 128) | (rng() % 0x40);
      for (auto& v : t.b)
        v = (rng() & 128) | (rng() % 0x40);
      for (auto& v : t.sa)
        v = 119 + rng() % 17;
      for (auto& v : t.sb)
        v = 119 + rng() % 17;
    }
    run(ops, Words(n * 128, 0x3f000000), odd, stress, stop, n == 40);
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
      b.pairs();
      b.directed();
      for (unsigned t : {4, 45, 167})
        b.stream(256, 4, false, 0, t);
      b.stream(256, 8, false);
      b.stream(256, 21, false);
      b.stream(256, 21, false, 1);
    }
    b.boundaries();
    b.stream(40, 8, true, 1);
    b.stream(8, 10, false);
    std::cout << "depth," << depth << ',' << b.tiles << ',' << b.outputs << ',' << b.checked_words
              << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
