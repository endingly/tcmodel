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
  memory.allocator.release(h);
  auto next = memory.allocator.allocate(32, 1);
  check(next.base == h.base && next.generation != h.generation && !memory.allocator.valid(h));
  memory.reset();
  check(!memory.allocator.valid(next));
}
}
int main() {
  test_step_rounding();
  test_shape();
  test_storage();
}
