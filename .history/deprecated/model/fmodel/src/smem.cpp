#include <stdexcept>
#include <tcmodel/fmodel/smem.hpp>

namespace tcmodel {
namespace {
std::size_t width(SmemSwizzle mode) {
  switch (mode) {
    case SmemSwizzle::none:
      return 16;
    case SmemSwizzle::sw32:
      return 32;
    case SmemSwizzle::sw64:
      return 64;
    case SmemSwizzle::sw128:
    case SmemSwizzle::sw128_32:
      return 128;
  }
  throw std::invalid_argument("reserved SMEM swizzle code");
}
void fields(const SmemDescriptor& d) {
  (void)width(d.swizzle);
  if ((d.start | d.leading | d.stride) % 16 || d.start >= (1u << 18) || d.leading >= (1u << 18) ||
      d.stride >= (1u << 18) || d.phase > 7 || (d.swizzle == SmemSwizzle::none && d.phase))
    throw std::invalid_argument("invalid relative SMEM descriptor fields");
}
}
void SmemFormat::validate_fp16() const {
  (void)width(swizzle);
  if ((major != SmemMajor::k && major != SmemMajor::mn) || swizzle == SmemSwizzle::sw128_32)
    throw std::invalid_argument("unsupported FP16 SMEM atom");
}
std::size_t smem_swizzle(std::size_t offset, SmemSwizzle mode, unsigned phase) {
  if (phase > 7)
    throw std::invalid_argument("invalid SMEM phase");
  const auto atom = mode == SmemSwizzle::sw128_32 ? 32u : 16u;
  return offset ^ (((offset / 128 + phase) % (width(mode) / atom)) * atom);
}
std::uint64_t SmemDescriptor::encode() const {
  fields(*this);
  return start / 16 | (std::uint64_t{leading / 16} << 16) | (std::uint64_t{stride / 16} << 32) |
         (1ULL << 46) | (std::uint64_t{phase} << 49) | (static_cast<std::uint64_t>(swizzle) << 61);
}
SmemDescriptor SmemDescriptor::decode(std::uint64_t bits) {
  SmemDescriptor d{(bits & 0x3fff) * 16, ((bits >> 16) & 0x3fff) * 16, ((bits >> 32) & 0x3fff) * 16,
                   static_cast<unsigned>((bits >> 49) & 7), static_cast<SmemSwizzle>(bits >> 61)};
  if (d.encode() != bits)
    throw std::invalid_argument("unsupported SMEM descriptor bits");
  return d;
}
std::size_t Fp16SmemLayout::bytes(std::size_t extent) const {
  format.validate_fp16();
  if (!extent || extent > 256 || extent % 8)
    throw std::invalid_argument("invalid SMEM extent");
  const auto w = width(format.swizzle);
  if (format.swizzle == SmemSwizzle::none)
    return extent * 32;
  if (format.major == SmemMajor::k)
    return extent * w;
  return ((extent * 2 + w - 1) / w) * w * 16;
}
SmemDescriptor Fp16SmemLayout::descriptor(std::size_t start) const {
  format.validate_fp16();
  const auto mode = format.swizzle;
  const auto w    = width(mode);
  if (start >= (1u << 18) || start % (mode == SmemSwizzle::none ? 16 : 128))
    throw std::invalid_argument("invalid SMEM pattern origin");
  if (mode == SmemSwizzle::none)
    return {start, 128, 256, 0, mode};
  const auto phase = static_cast<unsigned>(start % (8 * w) ? (start >> 7) & 7 : 0);
  return {start, format.major == SmemMajor::k ? 16 : 16 * w, 8 * w, phase, mode};
}
std::size_t fp16_smem_address(const SmemDescriptor& d, SmemMajor major, std::size_t outer,
                              std::size_t k) {
  SmemFormat{major, d.swizzle}.validate_fp16();
  fields(d);
  if (k >= 16 || outer >= 256)
    throw std::out_of_range("FP16 SMEM coordinate");
  const auto  w           = width(d.swizzle);
  const bool  interleaved = d.swizzle == SmemSwizzle::none;
  std::size_t x;
  if (major == SmemMajor::k)
    x = outer / 8 * d.stride + outer % 8 * w + k / 8 * (interleaved ? d.leading : 16) + k % 8 * 2;
  else if (interleaved)
    x = outer / 8 * d.stride + outer % 8 * 2 + k / 8 * d.leading + k % 8 * 16;
  else
    x = outer * 2 / w * d.leading + outer * 2 % w + k / 8 * d.stride + k % 8 * w;
  return d.start + smem_swizzle(x, d.swizzle, d.phase);
}
}
