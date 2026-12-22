#include <tcmodel/fmodel/tc_frontend/descriptor/tc_zero_mask.hpp>

#include <stdexcept>

namespace tcmodel {
std::uint64_t TcZeroMaskDescriptor::encode() const {
  if (shift > 32) {
    throw std::invalid_argument("zero-column shift exceeds 32");
  }
  auto raw = (std::uint64_t{nonzero} << 39) | (std::uint64_t{skip_span} << 40) |
             (std::uint64_t{use_span} << 48) | (std::uint64_t{shift} << 56);
  for (std::size_t i = 0; i < start.size(); ++i) {
    raw |= (std::uint64_t{start[i]} << (8 * i)) | (std::uint64_t{first[i]} << (32 + i));
  }
  return raw;
}

TcZeroMaskDescriptor TcZeroMaskDescriptor::decode(std::uint64_t raw) {
  TcZeroMaskDescriptor desc;
  for (std::size_t i = 0; i < desc.start.size(); ++i) {
    desc.start[i] = static_cast<std::uint8_t>(raw >> (8 * i));
    desc.first[i] = ((raw >> (32 + i)) & 1) != 0;
  }
  desc.nonzero   = ((raw >> 39) & 1) != 0;
  desc.skip_span = static_cast<std::uint8_t>(raw >> 40);
  desc.use_span  = static_cast<std::uint8_t>(raw >> 48);
  desc.shift     = static_cast<std::size_t>((raw >> 56) & 63);
  if (desc.encode() != raw) {
    throw std::invalid_argument("invalid zero-column descriptor bits");
  }
  return desc;
}

std::bitset<256> TcZeroMaskDescriptor::mask(std::size_t m, std::size_t n) const {
  if ((m != 32 && m != 64 && m != 128) || (n != 64 && n != 128 && n != 256) ||
      shift > (m == 32 ? 16U : 32U)) {
    throw std::invalid_argument("invalid .ws shape or shift");
  }
  std::bitset<256> bits;
  if (nonzero) {
    const std::size_t width  = n / (128 / m);
    const std::size_t ones   = skip_span + 1U;
    const std::size_t period = ones + use_span + 1U;
    for (std::size_t col = 0; col < n; ++col) {
      const auto i     = col / width;
      const auto phase = first[i] ? 0 : ones;
      bits[col]        = (phase + start[i] + col % width) % period < ones;
    }
  }
  return bits;
}
}  // namespace tcmodel
