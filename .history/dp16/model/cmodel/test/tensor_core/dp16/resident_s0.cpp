#include "resident_s0.hpp"
#include <random>

using namespace tcmodel::dp_detail::multiplier_b;
using Unit = ResidentS0;

namespace {
void check(bool pass) {
  if (!pass)
    throw std::logic_error("resident S0 mismatch");
}
void rejected(auto call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::logic_error("accepted invalid A lifetime");
}

void verify(Unit::Ports p, Mode m, unsigned x, unsigned y) {
  check(p.a == (x & 255) && p.b == (y & 255));
  const auto c = p.a * p.b;
  const auto l = p.la * p.lb;
  const auto h = (p.ha & 15) * (p.hb & 15) + 16 * (p.ha >> 4) * (p.hb >> 4);
  if (m == Mode::bytes) {
    check(l + 16 * h == (x >> 8) * (y >> 8));
  } else if (m == Mode::wide) {
    check(c + 256 * (l + h) + 65536 * (p.ha & 7) * (p.lb & 7) == (x & 2047) * (y & 2047));
  }
}

void stream() {
  std::mt19937               rng(241218);
  Unit                       s0;
  Unit::A                    a{};
  Unit::B                    b{};
  std::optional<Unit::Frame> prev;
  rejected([&] { s0.tick(0, Mode::wide, false, nullptr, &b); });
  std::uint64_t n = 0;
  for (unsigned inst = 0; inst < 128; ++inst) {
    const Mode mode = Mode(inst % 4);
    for (auto& row : a)
      for (auto& x : row)
        x = rng();
    const unsigned length = 1 + (inst * 19) % 128;
    for (unsigned t = 0; t < length; ++t) {
      for (auto& col : b)
        for (auto& y : col)
          y = rng();
      auto result = s0.tick(n, mode, t == 0, t == 0 ? &a : nullptr, &b);
      if (prev) {
        check(result && result->tag == prev->tag && result->mode == prev->mode);
        for (unsigned i = 0; i < 8; ++i)
          for (unsigned k = 0; k < 16; ++k) {
            const auto expected = prev->inputs[i][k];
            verify(result->inputs[i][k], prev->mode, expected.a, expected.b);
          }
      } else
        check(!result);
      prev.emplace();
      prev->tag  = n++;
      prev->mode = mode;
      for (unsigned i = 0; i < 8; ++i)
        for (unsigned k = 0; k < 16; ++k) {
          auto& pair = prev->inputs[i][k];
          pair.a     = a[i / 2][k];
          pair.b     = b[i % 2][k];
        }
    }
  }
  auto tail = s0.tick(0, Mode::wide, false, nullptr, nullptr);
  check(tail && tail->tag == n - 1);
  for (unsigned i = 0; i < 8; ++i)
    for (unsigned k = 0; k < 16; ++k)
      verify(tail->inputs[i][k], tail->mode, a[i / 2][k], b[i % 2][k]);
  check(!s0.tick(0, Mode::wide, false, nullptr, nullptr));
}

// 每批覆盖 4 个不同的 x 和 32 个不同的 y，按向量下标展开。
void exhaustive(Mode mode, unsigned n) {
  Unit    s0;
  Unit::A a{};
  Unit::B b{};
  auto    encode = [mode](unsigned v) {
    return mode == Mode::wide ? v : v * 257U;
  };
  for (unsigned x = 0; x < n; x += 4) {
    for (unsigned i = 0; i < 4; ++i)
      a[i].fill(encode(x + i));
    for (unsigned y = 0; y < n; y += 32) {
      for (unsigned j = 0; j < 32; ++j)
        b[j / 16][j % 16] = encode(y + j);
      auto frame = s0.tick(y, mode, y == 0, y == 0 ? &a : nullptr, &b);
      if (y == 0)
        check(!frame);
      else {
        check(frame && frame->tag == y - 32);
        for (unsigned i = 0; i < 4; ++i)
          for (unsigned j = 0; j < 32; ++j)
            verify(frame->inputs[2 * i + j / 16][j % 16], mode, encode(x + i), encode(y - 32 + j));
      }
    }
    auto frame = s0.tick(0, mode, false, nullptr, nullptr);
    check(frame && frame->tag == n - 32);
    for (unsigned i = 0; i < 4; ++i)
      for (unsigned j = 0; j < 32; ++j)
        verify(frame->inputs[2 * i + j / 16][j % 16], mode, encode(x + i), encode(n - 32 + j));
  }
}

void edges() {
  Unit    s0;
  Unit::A a{};
  Unit::B b{};
  a[0][0] = 257;
  b[0][0] = 1;
  check(!s0.tick(1, Mode::wide, true, &a, &b));
  auto r = s0.tick(0, Mode::wide, false, nullptr, nullptr);
  check(r && r->tag == 1);
  verify(r->inputs[0][0], r->mode, 257, 1);
  a[0][0] = 0;
  b[0][0] = 2;
  check(!s0.tick(2, Mode::wide, false, nullptr, &b));
  rejected([&] { s0.tick(3, Mode::bytes, false, nullptr, &b); });
  a[0][0] = 0x8000;
  b[0][0] = 0x2000;
  r       = s0.tick(3, Mode::bytes, true, &a, &b);
  check(r && r->tag == 2);
  verify(r->inputs[0][0], r->mode, 257, 2);
  r = s0.tick(4, Mode::bytes, false, nullptr, &b);
  check(r && r->tag == 3);
  verify(r->inputs[0][0], r->mode, 0x8000, 0x2000);
  s0.reset();
  rejected([&] { s0.tick(5, Mode::bytes, false, nullptr, &b); });
  check(!s0.tick(6, Mode::bytes, true, &a, &b));
}
}
int main() {
  static_assert(Unit::amplitude_bits == 1664);
  exhaustive(Mode::wide, 2048);
  exhaustive(Mode::bytes, 256);
  edges();
  stream();
}
