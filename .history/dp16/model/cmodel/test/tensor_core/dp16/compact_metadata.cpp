#include "compact_metadata.hpp"
#include <random>

using namespace tcmodel::dp_detail::multiplier_b;
namespace {
void require(bool ok) {
  if (!ok)
    throw std::logic_error("compact metadata mismatch");
}
void check(Mode m, Fields a, Fields b, std::uint64_t data) {
  auto meta = compact_product(compact_operand(a), compact_operand(b));
  auto word = CompactS1::pack(m, data, meta);
  require(word.rows(m) == (data & CompactS1::mask(m)));
  require(word.expand(m).bits() == product_metadata(a, b).bits());
}
Fields classes(unsigned value) {
  Fields x;
  for (unsigned i = 0; i < 2; ++i) {
    auto state = (value >> (i * 2)) & 3;
    x.zero |= unsigned(state == 1) << i;
    x.inf |= unsigned(state == 2) << i;
    x.nan |= unsigned(state == 3) << i;
  }
  return x;
}
}
int main() {
  static_assert(sizeof(CompactS1) == 8);
  // 每个低位独立覆盖 4×4 类别对，并让两个槽的类别不同。
  for (unsigned x = 0; x < 16; ++x)
    for (unsigned y = 0; y < 16; ++y)
      check(Mode::nibbles, classes(x), classes(y), ~std::uint64_t{0});
  for (unsigned x = 0; x < 2048; ++x)
    for (unsigned y = 0; y < 2048; ++y) {
      Fields a{}, b{};
      a.e = x;
      b.e = y;
      check(Mode::wide, a, b, ~std::uint64_t{0});
    }
  // 尾部 18 位在整数模式全部属于乘积。穷举其位图，防止误读成分类或指数。
  for (std::uint64_t tail = 0; tail < (1U << 18); ++tail) {
    Fields a{}, b{};
    a.sign = tail & 3;
    b.zero = (tail >> 2) & 3;
    check(Mode::bytes, a, b, (tail << 42) | 123);
  }
  std::mt19937_64 random(20261221);
  for (auto m : {Mode::wide, Mode::bytes, Mode::nibbles, Mode::pairs}) {
    Multiplier model(Layout::group);
    require(CompactS1::width(m) == model.bits(m));
    for (unsigned n = 0; n < 4096; ++n) {
      Fields a{}, b{};
      a.sign = random() & 3;
      b.zero = random() & 3;
      if (m == Mode::pairs) {
        a.sign |= 12;
        b.zero |= 12;
        a.e = b.e = 0x6db;
      }
      check(m, a, b, random());
    }
  }
}
