#pragma once
#include <tcmodel/fmodel/tmem.hpp>
namespace tcmodel {
// Candidate 128-byte transfer layout. A/B use an already packed SMEM image.
// Each C/D sector holds eight consecutive rows from each partition, one column.
struct GlobalMmaImage {
  static constexpr std::size_t words = 32;
  std::vector<std::uint32_t>   operands, c, d;
  static std::size_t element(Shape s, std::size_t word) {
    if (!is_tcgen05_fp16(s) || word >= s.m * s.n)
      throw std::out_of_range("invalid matrix transfer offset");
    auto sector = word / words;
    auto row    = (word % 32 / 8) * (s.m / 4) + (sector % (s.m / 32)) * 8 + word % 8;
    return row * s.n + sector / (s.m / 32);
  }
};
}
