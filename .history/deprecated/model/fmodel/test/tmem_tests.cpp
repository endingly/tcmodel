#include <array>
#include <random>
#include <stdexcept>
#include <tcmodel/fmodel/global_memory.hpp>
#include <tcmodel/fmodel/tmem.hpp>
using namespace tcmodel;
namespace {
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("TMEM 功能测试失败");
}
template <class E = std::invalid_argument>
void rejects(auto f) {
  try {
    f();
  } catch (const E&) {
    return;
  }
  throw std::runtime_error("缺少预期错误");
}
}
void test_half_allocations() {
  TmemStorage mem;
  auto&       pool = mem.allocator;
  auto        low  = pool.allocate(256, 0, true);
  auto        high = pool.allocate(256, 1, true);
  check(low.base == 0 && high.base == 0 && low.lanes == TmemLanes::low &&
        high.lanes == TmemLanes::high);
  check(pool.used_bytes() == 128 * 1024 && pool.used_columns() == 256);
  auto full = pool.allocate(256, 2);
  check(full.base == 256 && !pool.fits(32, true) && pool.used_bytes() == TmemGeometry::bytes);
  const Shape                 s{64, 256, 16};
  const std::vector<Fp32Bits> small(64 * 256, 1), large(64 * 256, 2);
  mem.store(low, tcgen05_layout(s), small);
  mem.store(high, tcgen05_layout(s, 16), large);
  rejects<std::out_of_range>([&] { mem.store(low, {0, 0, 64, 256}, large); });
  rejects<std::out_of_range>([&] { mem.write(high, {64, 0}, 7); });
  rejects<std::out_of_range>([&] { (void)mem.read(low, {127, 0}); });
  check(mem.load(low, tcgen05_layout(s)) == small);
  auto forged  = high;
  forged.lanes = TmemLanes::full;
  check(!pool.valid(forged));
  pool.release(low);
  check(!pool.fits(32) && pool.fits(256, true) && pool.valid(high));
  auto next = pool.allocate(256, 0, true);
  check(next.base == low.base && next.generation != low.generation && !pool.valid(low));
  rejects([&] { pool.release(low); });
  check(mem.load(high, tcgen05_layout(s, 16)) == large);
  pool.release(next);
  pool.release(high);
  check(pool.allocate(256, 3).base == 0);
  mem.reset();
  check(!pool.valid(full) && pool.used_bytes() == 0);
  auto first = pool.allocate(32, 99, true);
  mem.reset();
  check(pool.allocate(32, 99, true).generation != first.generation && !pool.valid(first));
}
void test_tcgen05() {
  for (auto m : {64u, 128u})
    for (unsigned n = 8; n <= 256; n += 8) {
      Shape s{m, n, 16};
      check(is_tcgen05_fp16(s));
      const auto cols = tcgen05_columns(s);
      check(cols >= 32 && cols >= n && (cols == 32 || cols / 2 < n) && !(cols & (cols - 1)));
      for (unsigned first = 0; first <= (m == 64 ? 16 : 0); first += 16) {
        auto layout = tcgen05_layout(s, first);
        for (unsigned row = 0; row < m; ++row) {
          auto addr = layout.address({32, cols, 0, 1}, row * n + n - 1);
          check(addr.column == 32 + n - 1 && addr.partition() == row / (m / 4) &&
                addr.local_lane() == first + row % (m / 4));
        }
      }
    }
  for (auto s : {Shape{16, 8, 16}, Shape{256, 8, 16}, Shape{64, 0, 16}, Shape{128, 12, 16},
                 Shape{64, 264, 16}, Shape{128, 8, 32}}) {
    check(!is_tcgen05_fp16(s));
    rejects([&] { (void)tcgen05_layout(s); });
    rejects([&] { (void)evaluate_tcgen05_fp16({}, {}, {}, s); });
  }
  rejects([] { (void)tcgen05_layout({64, 8, 16}, 8); });
  rejects([] { (void)tcgen05_layout({128, 8, 16}, 16); });
  TmemStorage           memory;
  auto                  h = memory.allocator.allocate(32, 0);
  Shape                 s{64, 8, 16};
  std::vector<Fp16Bits> a(64 * 16, 0x3c00), b(16 * 8, 0x3c00);
  std::vector<Fp32Bits> c(64 * 8, 0x3f800000);
  memory.store(h, tcgen05_layout(s), c);
  auto result = evaluate_tmem_tcgen05_fp16(memory, h, a, b, s, AccumulatorMode::overwrite, 16);
  check(result.structural == std::vector<Fp32Bits>(512, 0x41800000) &&
        result.exact == result.structural);
  check(memory.load(h, tcgen05_layout(s, 16)) == result.structural);
  check(memory.load(h, tcgen05_layout(s)) == c);
  result = evaluate_tmem_tcgen05_fp16(memory, h, a, b, s);
  check(result.structural == std::vector<Fp32Bits>(512, 0x41880000));
  rejects([&] { (void)evaluate_mma(a, b, c, {s, 8}); });
  rejects([&] { (void)evaluate_tcgen05_fp16(a, b, c, s, AccumulatorMode::overwrite); });
}
void test_a_versions() {
  for (auto m : {64u, 128u}) {
    TmemStorage memory;
    auto&       pool = memory.allocator;
    Shape       shape{m, 8, 16};
    const auto  cd = pool.allocate(256, 0, m == 64);
    const auto  a  = pool.allocate(32, 3, m == 64);
    check(a.bytes() == m * 128);
    std::vector<Fp16Bits> data(m * 16);
    for (unsigned version : {0u, 1u}) {
      for (unsigned j = 0; j < data.size(); ++j)
        data[j] = static_cast<Fp16Bits>(j * 359 + version);
      auto layout = tmem_a_layout(shape, a, version);
      memory.store(a, layout, pack_tmem_a(shape, data));
    }
    for (unsigned version : {0u, 1u})
      for (unsigned i = 0; i < m * 8; ++i) {
        auto pos = tmem_a_layout(shape, a, version).address(a, i);
        check(pos.partition() == i / (2 * m) &&
              pos.local_lane() == (m == 64 ? 16 : 0) + i / 8 % (m / 4) &&
              pos.column == a.base + version * 8 + i % 8);
        auto value = memory.read(a, pos);
        for (unsigned k = 0; k < 2; ++k)
          check(((value >> (16 * k)) & 65535) == (((2 * i + k) * 359 + version) & 65535));
      }
    rejects([&] { (void)tmem_a_layout(shape, a, 2); });
    rejects([&] { (void)tmem_a_layout(shape, cd, 0); });
    rejects([&] { (void)pack_tmem_a(shape, {}); });
    pool.release(a);
    rejects([&] { (void)memory.read(a, {0, a.base}); });
  }
}
int main() {
  for (unsigned m : {64u, 128u})
    for (unsigned n = 8; n <= 256; n += 8) {
      Shape             shape{m, n, 16};
      std::vector<bool> seen(m * n);
      for (unsigned i = 0; i < m * n; ++i) {
        auto j = GlobalMmaImage::element(shape, i);
        check(!seen.at(j) && j / n / (m / 4) == i % 32 / 8 && j % n == i / m);
        seen[j] = true;
      }
      rejects<std::out_of_range>([&] { GlobalMmaImage::element(shape, m * n); });
    }
  rejects<std::out_of_range>([] { GlobalMmaImage::element({16, 8, 16}, 0); });
  test_a_versions();
  test_half_allocations();
  test_tcgen05();
  TmemStorage t;
  auto&       a   = t.allocator;
  auto        all = a.allocate(512, 1);
  for (std::size_t i = 0; i < 65536; ++i) {
    TmemAddress x{i / 512, i % 512};
    check(x.encode() == ((i / 512) << 16 | (i % 512)) && TmemAddress::decode(x.encode()) == x);
    check(x.partition() == i / 16384 && x.local_lane() == i / 512 % 32);
    t.write(all, x, static_cast<unsigned>(i));
  }
  const auto flat = t.load(all, {0, 0, 128, 512});
  for (std::size_t i = 0; i < 65536; ++i)
    check(flat[i] == i);
  rejects<std::out_of_range>([] { (void)TmemAddress::decode(128u << 16); });
  rejects<std::out_of_range>([] { (void)TmemAddress::decode(512); });
  rejects<std::length_error>([&] { (void)a.allocate(32, 3); });
  t.reset();
  check(!a.valid(all));
  rejects([&] { (void)a.allocate(96, 1); });
  std::array<TmemAllocation, 16> handles;
  for (auto& h : handles)
    h = a.allocate(32, 9);
  for (int i = 0; i < 16; i += 2)
    a.release(handles[i]);
  check(!a.fits(64) && a.used_columns() == 256);
  a.release(handles[1]);
  auto h = a.allocate(64, 9);
  check(!h.base && !a.valid(handles[0]));
  auto forged = h;
  ++forged.owner;
  rejects([&] { t.write(forged, {1, 1}, 0); });
  rejects<std::out_of_range>([&] { (void)t.read(h, {0, 64}); });
  rejects<std::out_of_range>([&] { (void)t.load(h, {127, 0, 2, 3}); });
  t.reset();
  auto old = h;
  h        = a.allocate(64, 9);
  rejects([&] { a.release(old); });
  const std::array<Fp16Bits, 1> neg{0x8000}, one{0x3c00};
  TmemMmaConfig c{{{1, 1, 1}, 8, Coordinate{0, 0}}, {32, 4, 1, 1}, AccumulatorMode::overwrite};
  t.write(h, {32, 4}, canonical_nan);
  auto v = evaluate_tmem_mma(t, h, neg, one, c);
  check(v.exact[0] == 0x80000000 && v.structural == v.exact && t.read(h, {32, 4}) == v.exact[0]);
  for (auto& n : v.trace)
    check(n.stage != Stage::accumulate && n.stage != Stage::decode_c);
  std::mt19937 rng(2026);
  for (std::size_t k = 1; k <= 64; ++k) {
    const std::size_t     m = 1 + rng() % 16, n = 1 + rng() % 8;
    TmemLayout            layout{96, 8, m, n};
    std::vector<Fp32Bits> ref(m * n);
    for (auto& bits : ref)
      bits = rng();
    t.store(h, layout, ref);
    for (int step = 0; step < 4; ++step) {
      std::vector<Fp16Bits> x(m * k), y(k * n);
      for (auto& bits : x)
        bits = rng();
      for (auto& bits : y)
        bits = rng();
      MmaConfig mc{{m, n, k}, 8, {}};
      ref    = evaluate_mma(x, y, ref, mc).structural;
      auto r = evaluate_tmem_mma(t, h, x, y, {mc, layout});
      check(ref == r.structural);
      for (std::size_t i = 0; i < m * n; ++i)
        check(t.read(h, {96 + i / n, 8 + i % n}) == ref[i]);
    }
  }
}
