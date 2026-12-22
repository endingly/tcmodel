#pragma once
#include <tcmodel/cmodel/mma_types.hpp>

namespace tcmodel::resident {
// 宿主初始化按 K16 步存放 A 行和 B 列，运行期只能通过 BankedMemory 读取。
inline std::vector<std::uint32_t> pack_operands(const MmaRequest& r) {
  const auto [m, n, k] = r.shape;
  std::vector<std::uint32_t> packed;
  const auto                 rows = r.a_source == OperandSource::tmem ? 0 : m;
  packed.reserve((rows + n) * k / 2);
  auto append = [&](Fp16Bits x, Fp16Bits y) {
    packed.push_back(x | (std::uint32_t{y} << 16));
  };
  for (std::size_t base = 0; base < k; base += 16) {
    for (std::size_t i = 0; i < rows; ++i)
      for (std::size_t u = 0; u < 16; u += 2) {
        const auto at = i * k + base + u;
        append(r.a[at], r.a[at + 1]);
      }
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t u = 0; u < 16; u += 2) {
        const auto at = (base + u) * n + j;
        append(r.b[at], r.b[at + n]);
      }
  }
  return packed;
}
}
