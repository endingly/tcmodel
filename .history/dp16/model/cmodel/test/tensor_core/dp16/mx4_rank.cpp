#include "mx4_rank.hpp"
#include <iostream>

int main() {
  using namespace tcmodel::dp_detail::mx4;
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  std::uint64_t slots, scales;
  unsigned      flags;
  std::int64_t  c;
  while (std::cin >> slots >> scales >> flags >> c) {
    const auto p = prepare(slots, scales, flags);
    const auto out =
        evaluate(p, c < 0 ? std::nullopt : std::optional{static_cast<std::uint32_t>(c)});
    const auto mag = static_cast<U>(out.packet.sum < 0 ? -out.packet.sum : out.packet.sum);
    std::cout << out.d << ' ' << (out.packet.sum < 0) << ' ' << static_cast<std::uint64_t>(mag)
              << ' ' << static_cast<std::uint64_t>(mag >> 64);
    for (int a : out.packet.base)
      std::cout << ' ' << a;
    std::cout << '\n';
  }
  return !std::cin.eof();
}
