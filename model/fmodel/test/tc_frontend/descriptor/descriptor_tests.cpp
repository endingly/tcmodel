#include <tcmodel/fmodel/tc_frontend/descriptor/tc_smem.hpp>
#include <tcmodel/fmodel/tc_frontend/descriptor/tc_zero_mask.hpp>

#include <limits>
#include <stdexcept>

namespace {
using namespace tcmodel;

void check(bool ok) {
  if (!ok) {
    throw std::runtime_error("TC descriptor mismatch");
  }
}

template <class Error = std::invalid_argument>
void rejects(auto f) {
  try {
    f();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error("invalid TC descriptor accepted");
}

void smem() {
  constexpr std::uint64_t raw    = 0xc000401000010100ULL;
  auto                    packed = make_sw32(4096);
  check(packed.encode() == raw && TcSmemDescriptor::decode(raw) == packed);
  for (std::size_t code = 0; code < 8; ++code) {
    const auto word = (raw & ~(7ULL << 61)) | (std::uint64_t{code} << 61);
    if (code == 3 || code == 5 || code == 7) {
      rejects([&] { (void)TcSmemDescriptor::decode(word); });
    } else {
      check(TcSmemDescriptor::decode(word).swizzle == code);
    }
  }
  const TcSmemDescriptor max{0x3fff0, 0x3fff0, 0x3fff0, 7, 2};
  check(TcSmemDescriptor::decode(max.encode()) == max);
  for (int pos : {14, 15, 30, 31, 46, 47, 48, 52, 53, 54, 55, 56, 57, 58, 59, 60}) {
    rejects([&] { (void)TcSmemDescriptor::decode(raw ^ (1ULL << pos)); });
  }
  for (auto field :
       {&TcSmemDescriptor::base, &TcSmemDescriptor::leading, &TcSmemDescriptor::stride}) {
    for (auto bad : {1U, 0x40000U}) {
      auto d   = packed;
      d.*field = bad;
      rejects([&] { (void)d.encode(); });
    }
  }
  auto d   = packed;
  d.offset = 8;
  rejects([&] { (void)d.encode(); });
  rejects([&] { (void)fp16_sw32_address(d, 0, 0); });
  rejects([] { (void)make_sw32(128); });
  rejects([] { (void)make_sw32(0x40000); });
  for (std::size_t row = 0; row < 256; ++row) {
    for (std::size_t k = 0; k < 16; ++k) {
      const auto physical_k = row % 8 < 4 ? k : (k + 8) % 16;
      check(fp16_sw32_address(packed, row, k) == 4096 + 32 * row + 2 * physical_k);
    }
  }
  const auto last = make_sw32(0x3ff00);
  check(fp16_sw32_address(last, 7, 7) == 0x3fffe);
  rejects<std::out_of_range>([&] { (void)fp16_sw32_address(last, 8, 0); });
  rejects<std::out_of_range>([&] { (void)fp16_sw32_address(last, 0, 16); });
  rejects<std::out_of_range>(
      [&] { (void)fp16_sw32_address(last, std::numeric_limits<std::size_t>::max(), 0); });
}

void zero_columns() {
  // PTX §9.7.18.4.3 示例 1～4。每个子掩码从低位开始检查。
  TcZeroMaskDescriptor d;
  d.skip_span = 4;
  d.use_span  = 3;
  check(d.mask(128, 64).none());
  d.nonzero   = true;
  d.skip_span = 2;
  check((d.mask(128, 64).to_ullong() & 0x3fff) == 0b11100001110000);
  d.first[0] = true;
  auto bits  = d.mask(64, 64).to_ullong();
  check((bits & 0x7f) == 0b0000111 && ((bits >> 32) & 0x7f) == 0b1110000);
  d.first[1]                  = true;
  d.start                     = {0, 1, 2, 1};
  d.shift                     = 2;
  constexpr std::uint64_t raw = 0x0203028301020100ULL;
  check(d.encode() == raw && TcZeroMaskDescriptor::decode(raw) == d);
  auto mask = d.mask(32, 128);
  check(mask == [&] {
    auto unshifted  = d;
    unshifted.shift = 0;
    return unshifted.mask(32, 128);
  }());
  for (std::size_t i = 0; i < 4; ++i) {
    constexpr std::array<unsigned, 4> expected{0b0000111, 0b1000011, 0b0011100, 0b0111000};
    check(((mask >> (32 * i)) & std::bitset<256>(127)).to_ulong() == expected[i]);
  }
  check((mask >> 128).none());
  for (int pos : {36, 37, 38, 62, 63}) {
    rejects([&] { (void)TcZeroMaskDescriptor::decode(raw | (1ULL << pos)); });
  }
  d.skip_span = d.use_span = 255;
  d.shift                  = 32;
  check(d.mask(128, 256).all());
  rejects([&] { (void)d.mask(32, 64); });
  rejects([&] { (void)d.mask(16, 64); });
  rejects([&] { (void)d.mask(64, 32); });
  d.shift = 33;
  rejects([&] { (void)d.encode(); });
  rejects([] { (void)TcZeroMaskDescriptor::decode(33ULL << 56); });
}
}

int main() {
  smem();
  zero_columns();
}
