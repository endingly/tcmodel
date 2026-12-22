#include <tcmodel/fmodel/tensor_core/dp16/tc_dot.hpp>

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace tcmodel;
using enum TcType;

void check(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

void reject(auto call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("expected invalid_argument");
}

TcInstructionDescriptor format(TcKind kind, TcType a, TcType b, TcType d) {
  return {kind, a, b, d, 128, 128};
}

void encodings() {
  check(decode_tc_float(bf16, 0x7f80).classification == FloatClass::infinity, "BF16 infinity");
  check(decode_tc_float(bf16, 0xff81).classification == FloatClass::nan, "BF16 NaN");
  check(decode_tc_float(tf32, 0x2000).exponent == -136, "TF32 minimum");
  check(decode_tc_float(e4m3, 0x7e).classification == FloatClass::normal, "E4M3 maximum");
  check(decode_tc_float(e4m3, 0xff).classification == FloatClass::nan, "E4M3 NaN");
  check(decode_tc_float(e5m2, 0xfd).classification == FloatClass::nan, "E5M2 NaN");
  for (auto type : {e2m3, e3m2, e2m1}) {
    auto x = decode_tc_float(type, type == e2m1 ? 15 : 63);
    check(x.sign && x.classification == FloatClass::normal, "finite-only maximum");
  }
  const auto min_scale = decode_tc_scale(TcScaleType::ue8m0, 0);
  check(min_scale.significand == 1 && min_scale.exponent == -127, "UE8M0 minimum");
  reject([] { (void)decode_tc_scale(TcScaleType::none, 0); });
  reject([] { (void)decode_tc_float(s8, 0); });
}

void floats() {
  auto                          d = format(TcKind::f16, f16, f16, f32);
  std::array<std::uint32_t, 16> a{}, b{};
  TcDotOperands                 op{a, b};
  auto                          dot = [&] {
    return evaluate_tc_dot(d, op);
  };
  a[0] = b[0] = 0x3c00;
  a[1] = b[1] = 1;
  op.c        = 0xbf800000;
  check(dot().reference == 0x27800000 && dot().fp16_baseline == 0, "root cancellation");
  op.c.reset();
  a[2]     = 0x1000;
  b[2]     = 0x3c00;
  d.d_type = f16;
  check(dot().reference == 0x3c01 && !dot().fp16_baseline, "direct RNE above midpoint");
  a[1] = 0;
  check(dot().reference == 0x3c00, "tie to even below");
  op.c = 0x1400;
  check(dot().reference == 0x3c02, "tie to even above");
  op.c = 65536;
  reject(dot);
  op.c.reset();
  a    = {};
  b    = {};
  a[0] = 1;
  b[0] = 0xb800;
  check(dot().reference == 0x8000, "negative underflow midpoint");
  op.c = 0x400;
  check(dot().reference == 0x400, "tie to minimum normal");
  op.c.reset();
  a[0] = 0x7bff;
  b[0] = 0x3c00;
  op.c = 0x4c00;
  check(dot().reference == 0x7c00, "half overflow tie");
  op.c.reset();
  a[0] = 0x7c00;
  b[0] = 0;
  check(dot().reference == 0x7e00, "half invalid product");
  d.d_type = f32;
  a.fill(0x8000);
  b.fill(0x3c00);
  check(dot().reference == 0x80000000 && dot().fp16_baseline == 0x80000000, "negative zeros");
  op.c = 0;
  check(!dot().reference && dot().fp16_baseline == 0, "explicit positive zero");
  op.c = 0x80000000;
  check(dot().reference == 0x80000000, "negative C zero");
  op.c             = 3;
  op.scale_input_d = 1;
  check(dot().reference == 2 && !dot().fp16_baseline, "C subnormal shift");
  op.scale_input_d = 16;
  reject(dot);
  op.scale_input_d.reset();
  op.c.reset();
  a[0] = 0x7c00;
  a[1] = 0xfc00;
  check(dot().reference == canonical_nan && dot().fp16_baseline == canonical_nan,
        "opposite infinities");
  a[1]       = 0x7c00;
  d.negate_b = true;
  check(dot().reference == 0xff800000, "negate infinity");
  op.c = 0x7f800001;
  check(dot().reference == canonical_nan, "NaN C");
  a[15] = 65536;
  reject(dot);
  d.sparse = true;
  reject(dot);
}

void wide() {
  auto                         d = format(TcKind::tf32, tf32, tf32, f32);
  std::array<std::uint32_t, 8> a{0x7f7fe000, 0x3f800000, 0xff7fe000},
      b{0x7f7fe000, 0x3f800000, 0x7f7fe000};
  TcDotOperands op{a, b};
  check(evaluate_tc_dot(d, op).reference == 0x3f800000, "TF32 product overflow cancels");
  a[2] |= 1;
  reject([&] { (void)evaluate_tc_dot(d, op); });
  std::array<std::uint32_t, 32> x{}, y{};
  d            = format(TcKind::mxf8f6f4, e5m2, e5m2, f32);
  d.scale_type = TcScaleType::ue8m0;
  std::array<std::uint8_t, 1> sa{0}, sb{0};
  op       = {x, y, {}, sa, sb};
  auto dot = [&] {
    return evaluate_tc_dot(d, op).reference;
  };
  x[0] = 0x81;
  y[0] = 1;
  check(dot() == 0x80000000, "-2^-286");
  x.fill(0x7b);
  y.fill(0x7b);
  sa[0] = sb[0] = 254;
  check(dot() == 0x7f800000, "MX overflow");
  std::fill_n(x.begin(), 16, 0xfb);
  op.c = 1;
  check(dot() == 1, "recover smallest C after MX cancellation");
  sa[0] = 255;
  check(dot() == canonical_nan, "UE8M0 NaN");
  sa[0] = 0;
  x[0]  = 0x7c;
  y[0]  = 0;
  check(dot() == canonical_nan, "E5M2 infinity times zero");
  op.scale_input_d = 0;
  reject(dot);
  op.scale_input_d.reset();
  op.scale_b = {};
  reject(dot);
  d            = format(TcKind::mxf4nvf4, e2m1, e2m1, f32);
  d.scale_type = TcScaleType::ue4m3;
  std::array<std::uint32_t, 64> ones;
  ones.fill(2);
  std::array<std::uint8_t, 4> left{0, 0x38, 0x40, 0x48}, right{0x38, 0x40, 0x38, 0x38};
  op = {ones, ones, {}, left, right};
  check(dot() == 0x43000000, "four independently scaled groups");
  left[0] = 0x7f;
  check(dot() == canonical_nan, "UE4M3 NaN");
  left[0] = 0x80;
  reject(dot);
  left[0]      = 0;
  d.scale_a_id = 2;
  reject(dot);
  d.scale_a_id = 0;
  op.scale_a   = op.scale_a.first(2);
  op.scale_b   = op.scale_b.first(2);
  reject(dot);
  d.scale_type = TcScaleType::ue8m0;
  // 不同尺度的相邻块恰好抵消，保留一个最小非规格化 C。
  left  = {254, 253, 0, 0};
  right = {254, 254, 0, 0};
  std::array<std::uint32_t, 64> signs{};
  std::fill_n(signs.begin(), 16, 2);
  op.b = signs;
  op.c = 1;
  check(dot() == 0x7f800000, "first block alone overflows");
  // 块 0 为 16×1×2^254，块 1 为 16×(−2)×2^253。
  std::fill_n(signs.begin() + 32, 16, 12);
  check(dot() == 1, "cross-block cancellation");
  op.a = op.a.first(63);
  reject(dot);
  reject([] { (void)decode_tc_float(e2m3, 64); });
  reject([] { (void)decode_tc_float(e2m1, 16); });
}

void integers() {
  auto                          d = format(TcKind::i8, s8, u8, s32);
  std::array<std::uint32_t, 32> x{1, 255}, y{255, 255};
  TcDotOperands                 op{x, y, 0x7fffffff};
  auto                          dot = [&] {
    return evaluate_tc_dot(d, op).reference;
  };
  d.saturate = true;
  check(dot() == 0x7fffffff, "no intermediate saturation");
  x[1] = 0;
  check(dot() == 0x7fffffff, "positive clamp");
  d.saturate = false;
  check(dot() == 0x800000fe, "positive wrap");
  op.c = 0x80000000;
  x[0] = 255;
  check(dot() == 0x7fffff01, "negative wrap");
  d.saturate = true;
  check(dot() == 0x80000000, "negative clamp");
  x[0] = 256;
  reject(dot);
}

// 主线矩阵接口独立经历两次 K16 根舍入和 C 反馈，包含随机特殊值。
void compare_baseline() {
  std::mt19937              rng(20261218);
  auto                      d = format(TcKind::f16, f16, f16, f32);
  std::array<Fp16Bits, 256> a, b;
  std::array<Fp32Bits, 64>  c;
  for (unsigned t = 0; t < 64; ++t) {
    for (auto& x : a)
      x = rng();
    for (auto& x : b)
      x = rng();
    for (auto& x : c)
      x = rng();
    const auto expected = evaluate_fp16({8, 8, 32}, a, b, c);
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j) {
        auto acc = c[i * 8 + j];
        for (int k : {0, 16}) {
          std::array<std::uint32_t, 16> x, y;
          for (int l = 0; l < 16; ++l) {
            x[l] = a[i * 32 + k + l];
            y[l] = b[(k + l) * 8 + j];
          }
          acc = evaluate_tc_dot(d, {x, y, acc}).fp16_baseline.value();
        }
        check(acc == expected[i * 8 + j], "legacy FP16 chain mismatch");
      }
  }
}

// 仅测试用的逐行整数协议，由独立 Python 参考生成有限输入。
void vectors() {
  int          kind, at, bt, dt, st, groups, flags, shift;
  std::int64_t c;
  while (std::cin >> kind >> at >> bt >> dt >> st >> groups >> flags >> shift >> c) {
    auto d       = format(TcKind(kind), TcType(at), TcType(bt), TcType(dt));
    d.scale_type = TcScaleType(st);
    d.negate_a   = flags & 1;
    d.negate_b   = flags & 2;
    d.saturate   = flags & 4;
    std::vector<std::uint32_t> a(d.k()), b(d.k());
    std::vector<std::uint8_t>  sa(groups), sb(groups);
    for (auto* data : {&a, &b})
      for (auto& x : *data)
        std::cin >> x;
    for (auto* data : {&sa, &sb})
      for (auto& x : *data) {
        unsigned v{};
        std::cin >> v;
        x = static_cast<std::uint8_t>(v);
      }
    check(bool(std::cin), "truncated vector");
    TcDotOperands op{a, b, {}, sa, sb};
    if (c >= 0)
      op.c = static_cast<std::uint32_t>(c);
    if (shift >= 0)
      op.scale_input_d = shift;
    auto out = evaluate_tc_dot(d, op);
    std::cout << out.reference << ' ' << (out.fp16_baseline ? std::int64_t(*out.fp16_baseline) : -1)
              << '\n';
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--vectors")
    vectors();
  else {
    encodings();
    floats();
    wide();
    integers();
    compare_baseline();
  }
}
