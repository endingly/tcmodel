#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tcmodel/fmodel/tmem.hpp>

namespace {
using namespace tcmodel;
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("FP16 功能契约检查失败");
}
void test_sm_chain() {
  TmemStorage mem;
  (void)mem.allocator.allocate(32, 3);
  auto             h = mem.allocator.allocate(32, 4);
  const TmemLayout full{0, 0, 128, 32}, low{0, 4, 64, 24, true}, high{16, 4, 64, 24, true};
  const std::vector<Fp32Bits> sentinel(128 * 32, 0x3f800000);
  const std::vector<Fp32Bits> c(64 * 24, 0x3f800000);
  std::vector<Fp16Bits>       a(64 * 48, 0x3c00), b(48 * 24, 0x3c00);
  a[0] = 0x7c00;
  b[0] = 0;
  for (auto mode : {AccumulatorMode::overwrite, AccumulatorMode::accumulate}) {
    mem.store(h, full, sentinel);
    mem.mma_fp16_chain(h, low, 48, a, b, mode);
    auto expected = evaluate_fp16_sm(
        {64, 24, 48}, a, b, mode == AccumulatorMode::overwrite ? std::vector<Fp32Bits>{} : c, mode);
    check(mem.load(h, low) == expected && mem.load(h, high) == c);
    auto after = mem.load(h, full);
    for (std::size_t i = 0; i < after.size(); ++i)
      if (i % 32 < 4 || i % 32 >= 28)
        check(after[i] == sentinel[i]);
    for (auto k : {std::size_t{16}, std::size_t{48}, std::numeric_limits<std::size_t>::max()}) {
      bool rejected = false;
      try {
        mem.mma_fp16_chain(h, low, k, a, std::span(b).first(b.size() - 1), mode);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      check(rejected && mem.load(h, full) == after);
    }
  }
}
void test_step_rounding() {
  // 每步分别给出 2^24、1、-2^24。逐步 FP32 舍入得零，跨 K 融合会得一。
  const Shape           shape{8, 8, 48};
  std::vector<Fp16Bits> a(8 * 48), b(48 * 8);
  for (unsigned i = 0; i < 8; ++i) {
    a[i * 48]      = 0x6c00;
    a[i * 48 + 16] = 0x3c00;
    a[i * 48 + 32] = 0xec00;
    b[i] = b[32 * 8 + i] = 0x6c00;
    b[16 * 8 + i]        = 0x3c00;
  }
  auto result = evaluate_fp16(shape, a, b, {}, AccumulatorMode::overwrite);
  check(result == std::vector<Fp32Bits>(64, 0));
  // 扩展到一个 M64N8 的三条同址指令链，保留同样的逐步舍入。
  a.resize(64 * 48);
  for (unsigned i = 8; i < 64; ++i)
    std::copy_n(a.begin(), 48, a.begin() + 48 * i);
  check(evaluate_fp16_sm({64, 8, 48}, a, b, {}, AccumulatorMode::overwrite) ==
        std::vector<Fp32Bits>(64 * 8, 0));
  check(evaluate_fp16_sm({64, 8, 48}, a, b, {}, AccumulatorMode::overwrite, OperandSource::tmem) ==
        std::vector<Fp32Bits>(64 * 8, 0));
  check(!valid_fp16_sm_operands({64, 8, 48}, a, b, {}, AccumulatorMode::overwrite,
                                OperandSource::copy_to_tmem));
  check(!valid_fp16_operands({64, 8, 48}, a, b, {}, AccumulatorMode::overwrite));
  check(!valid_fp16_sm_operands({64, 8, 48}, a, b, {}, AccumulatorMode::accumulate));
  // 1+2^-28 正好在 36 位根的中点，先舍入到 1，再加 -1 得零。
  a.assign(128, 0);
  b.assign(128, 0);
  a[0] = b[0] = 0x3c00;
  a[1] = b[8] = 0x0400;
  const std::vector<Fp32Bits> c(64, 0xbf800000);
  check(evaluate_fp16({8, 8, 16}, a, b, c)[0] == 0);
  // 向上多一个 2^-48，应保留一个根 ULP。
  a[2] = b[16] = 1;
  check(evaluate_fp16({8, 8, 16}, a, b, c)[0] == 0x32000000);
  std::fill(a.begin(), a.end(), 0x8000);
  std::fill(b.begin(), b.end(), 0x3c00);
  check(evaluate_fp16({8, 8, 16}, a, b, {}, AccumulatorMode::overwrite)[0] == 0x80000000);
  a[0] = 0x7c00;
  check(evaluate_fp16({8, 8, 16}, a, b, c)[0] == 0x7f800000);
  a[1] = 0xfc00;
  check(evaluate_fp16({8, 8, 16}, a, b, c)[0] == canonical_nan);
  b[0] = 0;
  check(evaluate_fp16({8, 8, 16}, a, b, c)[0] == canonical_nan);
}
void test_shape() {
  std::vector<Fp16Bits> x(65536, 0);
  constexpr auto        overwrite = AccumulatorMode::overwrite;
  check(valid_fp16_operands({16, 16, 4096}, x, x, {}, overwrite));
  for (Shape s : {Shape{8, 8, 0}, Shape{0, 8, 16}, Shape{8, 40, 16}, Shape{32, 32, 2064},
                  Shape{8, 8, std::numeric_limits<std::size_t>::max() - 15}}) {
    bool rejected = false;
    try {
      (void)evaluate_fp16(s, x, x, {}, overwrite);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected);
  }
}
void test_sm_storage() {
  TmemStorage        memory;
  auto               guard    = memory.allocator.allocate(32, 1);
  auto               h        = memory.allocator.allocate(256, 2);
  constexpr Fp32Bits sentinel = 0xdeadbeef;
  const TmemLayout   full{0, 0, 128, 256};
  for (unsigned m : {64u, 128u})
    for (unsigned n : {8u, 16u, 24u, 40u, 48u, 56u, 256u}) {
      // 每一行和每一列均产生可辨认的结果，检查未使用的 lane 和前后补齐列。
      const TmemLayout l{0, n == 256 ? 0u : 8u, m, n, m == 64};
      memory.store(h, full, std::vector<Fp32Bits>(128 * 256, sentinel));
      std::vector<Fp16Bits> a(m * 16), b(16 * n);
      for (unsigned i = 0; i < m; ++i)
        a[i * 16] = static_cast<Fp16Bits>(0x3c00 + i);
      for (unsigned j = 0; j < n; ++j)
        b[j] = static_cast<Fp16Bits>(0x4000 + j);
      for (auto mode : {AccumulatorMode::overwrite, AccumulatorMode::accumulate}) {
        memory.mma_fp16_k16(h, l, a, b, mode);
        auto values = memory.load(h, full);
        for (unsigned r = 0; r < 128; ++r)
          for (unsigned j = 0; j < 256; ++j) {
            Fp32Bits expected = sentinel;
            if ((m == 128 || r % 32 < 16) && j >= l.offset && j < l.offset + n) {
              unsigned row = m == 128 ? r : r / 32 * 16 + r % 16;
              // (1024+i)*(1024+j)*2^-19 精确可表示，累加第二步只改变指数。
              const unsigned product = (1024 + row) * (1024 + j - static_cast<unsigned>(l.offset));
              expected = (mode == AccumulatorMode::overwrite ? 0x40000000u : 0x40800000u) +
                         ((product - (1u << 20)) << 3);
            }
            check(values[r * 256 + j] == expected);
          }
      }
      bool rejected = false;
      try {
        memory.mma_fp16_k16(h, l, a, {}, AccumulatorMode::overwrite);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      check(rejected);
    }
  memory.allocator.release(h);
  memory.allocator.release(guard);
}
void test_pairs() {
  TmemStorage       m;
  auto              h = m.allocator.allocate(512, 1);
  const TmemAddress last{127, 510};
  m.write_pair(h, last, 0xdeadbeef12345678ULL, 3);
  check(m.read(h, last) == 0x12345678 && m.read(h, {127, 511}) == 0xdeadbeef);
  m.write_pair(h, last, 0xabcd0000ULL, 1);
  check(m.read_pair(h, last) == 0xdeadbeefabcd0000ULL);
  m.write_pair(h, last, 0x56780000ffffffffULL, 2);
  check(m.read_pair(h, last) == 0x56780000abcd0000ULL);
  auto reject = [](auto op) {
    try {
      op();
    } catch (const std::logic_error&) {
      return;
    }
    check(false);
  };
  for (unsigned mask : {0u, 4u})
    reject([&] { m.write_pair(h, last, 0, mask); });
  reject([&] { m.write_pair(h, {127, 511}, 0, 3); });
  reject([&] { (void)m.read_pair(h, {0, 1}); });
  check(m.read_pair(h, last) == 0x56780000abcd0000ULL);
  m.allocator.release(h);
  reject([&] { (void)m.read_pair(h, last); });
  auto half = m.allocator.allocate(32, 2, true);
  reject([&] { m.write_pair(half, {16, 0}, 0, 3); });
}
void test_storage() {
  static_assert(TmemGeometry::bytes == 256 * 1024);
  TmemStorage           memory;
  auto                  h = memory.allocator.allocate(32, 1);
  TmemLayout            layout{0, 0, 24, 24};
  std::vector<Fp32Bits> data(24 * 24);
  for (unsigned i = 0; i < data.size(); ++i)
    data[i] = i;
  memory.store(h, layout, data);
  check(memory.load(h, layout) == data);
  for (unsigned warp = 0; warp < 4; ++warp) {
    TmemWarpFragment      f{warp, 1, 16};
    std::vector<Fp32Bits> regs(f.words());
    for (unsigned i = 0; i < regs.size(); ++i)
      regs[i] = warp * 512 + i;
    memory.store_warp(h, f, regs);
    check(memory.load_warp(h, f) == regs);
    for (unsigned i = 0; i < regs.size(); ++i)
      check(memory.read(h, {warp * 32 + i % 32, h.base + 1 + i / 32}) == regs[i]);
  }
  for (auto frag : {TmemWarpFragment{4, 0, 1}, {0, 0, 0}, {0, 0, 3}, {0, 0, 256}, {0, 31, 2}}) {
    bool rejected = false;
    try {
      (void)memory.load_warp(h, frag);
    } catch (const std::logic_error&) {
      rejected = true;
    }
    check(rejected);
  }
  std::vector<Fp16Bits> ones(128, 0x3c00);
  TmemLayout            area{32, 4, 8, 8};
  memory.mma_fp16_k16(h, area, ones, ones, AccumulatorMode::overwrite);
  check(memory.load(h, area) == std::vector<Fp32Bits>(64, 0x41800000));
  memory.mma_fp16_k16(h, area, ones, ones, AccumulatorMode::accumulate);
  check(memory.load(h, area) == std::vector<Fp32Bits>(64, 0x42000000));
  memory.allocator.release(h);
  auto next = memory.allocator.allocate(32, 1);
  check(next.base == h.base && next.generation != h.generation && !memory.allocator.valid(h));
  memory.reset();
  check(!memory.allocator.valid(next));
}
}
int main() {
  test_step_rounding();
  test_sm_chain();
  test_shape();
  test_pairs();
  test_storage();
  test_sm_storage();
}
