#pragma once
#include <cstddef>
#include <cstdint>

namespace tcmodel {
// Raw layout codes in bits 61..63 of a tcgen05 shared memory descriptor.
enum class SmemSwizzle : unsigned { none = 0, sw128_32 = 1, sw128 = 2, sw64 = 4, sw32 = 6 };
enum class SmemMajor { k, mn };
struct SmemFormat {
  SmemMajor   major{};
  SmemSwizzle swizzle{};
  void validate_fp16() const;
};
// Byte permutation relative to a 128-byte aligned pattern origin. The phase is
// applied once, independently of the matrix's absolute address.
std::size_t smem_swizzle(std::size_t offset, SmemSwizzle mode, unsigned phase);

// Relative byte offsets only. Major-ness belongs to the instruction descriptor.
struct SmemDescriptor {
  std::size_t start{}, leading{}, stride{};
  unsigned    phase{};
  SmemSwizzle swizzle{};
  [[nodiscard]] std::uint64_t encode() const;
  static SmemDescriptor decode(std::uint64_t bits);
  bool operator==(const SmemDescriptor&) const = default;
};

// One full dense K16 operand. The outer index is row M for A or column N for B.
struct Fp16SmemLayout {
  SmemFormat format{};
  [[nodiscard]] std::size_t bytes(std::size_t extent) const;
  [[nodiscard]] SmemDescriptor descriptor(std::size_t start) const;
};
// PTX canonical byte addressing. The caller supplies the logical extent and
// allocation bound separately when packing or reading the resident matrix.
std::size_t fp16_smem_address(const SmemDescriptor&, SmemMajor, std::size_t outer, std::size_t k);
}
