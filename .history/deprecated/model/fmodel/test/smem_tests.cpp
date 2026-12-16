#include <array>
#include <iostream>
#include <stdexcept>
#include <tcmodel/fmodel/smem.hpp>
#include <vector>

using namespace tcmodel;
namespace {
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("SMEM layout mismatch");
}
template <typename F>
void invalid(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid descriptor accepted");
}
// Walk 16-byte vectors in logical order. Derive the bank-side vector index
// from the absolute byte address, independently of the descriptor's phase.
void matrix(SmemMajor major, SmemSwizzle mode, unsigned width) {
  Fp16SmemLayout l{{major, mode}};
  for (unsigned extent = 8; extent <= 256; extent += 8) {
    const auto stride = width / 16;
    const auto rows   = major == SmemMajor::mn ? ((extent + 8 * stride - 1) / (8 * stride)) * 16
                                               : extent * (width == 16 ? 2 : 1);
    check(l.bytes(extent) == width * rows);
    for (unsigned start = 0; start < 1024; start += 128) {
      const auto d = l.descriptor(start);
      check(SmemDescriptor::decode(d.encode()) == d);
      std::vector<bool> used(l.bytes(extent) / 2);
      for (unsigned v = 0; v < 2 * extent; ++v) {
        unsigned outer, k, line, chunk;
        if (major == SmemMajor::mn) {
          outer = (v / 16) * 8;
          k     = v % 16;
          line  = (v / (16 * stride)) * 16 + k;
          chunk = (v / 16) % stride;
        } else {
          outer = v / 2;
          k     = 8 * (v % 2);
          line  = width == 16 ? (outer / 8) * 16 + (v % 2) * 8 + outer % 8 : outer;
          chunk = width == 16 ? 0 : v % 2;
        }
        const auto vector_base = start + width * line;
        const auto lane        = chunk ^ ((vector_base / 128) % stride);
        for (unsigned half = 0; half < 8; ++half) {
          const auto offset =
              fp16_smem_address(d, major, outer + (major == SmemMajor::mn ? half : 0),
                                k + (major == SmemMajor::k ? half : 0));
          check(offset == vector_base + 16 * lane + 2 * half && offset >= start &&
                offset < start + l.bytes(extent));
          check(!used[(offset - start) / 2]);
          used[(offset - start) / 2] = true;
        }
      }
    }
  }
}
}
int main() {
  try {
    using S = SmemSwizzle;
    for (auto major : {SmemMajor::mn, SmemMajor::k}) {
      matrix(major, S::none, 16);
      matrix(major, S::sw32, 32);
      matrix(major, S::sw64, 64);
      matrix(major, S::sw128, 128);
      invalid([&] { SmemFormat{major, S::sw128_32}.validate_fp16(); });
    }
    for (unsigned x = 0; x < 1024; ++x) {
      auto y = smem_swizzle(x, S::sw128_32, 0);
      check(y == (x ^ ((x & 384) >> 2)) && smem_swizzle(y, S::sw128_32, 0) == x);
    }
    const SmemDescriptor d{0x3fff0, 0x3fff0, 0x3fff0, 7, S::sw128};
    check(SmemDescriptor::decode(d.encode()) == d);
    for (unsigned bit : {14, 15, 30, 31, 46, 47, 48, 52, 53, 60})
      invalid([&] { (void)SmemDescriptor::decode(d.encode() ^ (1ULL << bit)); });
    for (auto bad : {3u, 5u, 7u})
      invalid([&] { (void)SmemDescriptor::decode((1ULL << 46) | (std::uint64_t{bad} << 61)); });
    for (auto bad : {4u, 0x40000u}) {
      invalid([&] { (void)SmemDescriptor{bad, 128, 256}.encode(); });
      invalid([&] { (void)SmemDescriptor{0, bad, 256}.encode(); });
      invalid([&] { (void)SmemDescriptor{0, 128, bad}.encode(); });
    }
    invalid([] { (void)Fp16SmemLayout{{SmemMajor::mn, S::sw32}}.descriptor(16); });
    invalid([] { (void)SmemDescriptor{0, 16, 128, 8, S::sw64}.encode(); });
    invalid([] { (void)Fp16SmemLayout{}.bytes(9); });
    // PTX Fig. 193, 16-bit MN-major interleaved with different valid strides.
    SmemDescriptor alt{16, 256, 128, 0, S::none};
    check(fp16_smem_address(alt, SmemMajor::mn, 9, 10) == 16 + 128 + 256 + 32 + 2);
    check(fp16_smem_address(alt, SmemMajor::k, 9, 10) == 16 + 128 + 16 + 256 + 4);
    // Nonzero pattern offset and absolute address must not both be XORed.
    auto phase = Fp16SmemLayout{{SmemMajor::mn, S::sw128}}.descriptor(384);
    check(phase.phase == 3 && fp16_smem_address(phase, SmemMajor::mn, 0, 0) == 432);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
