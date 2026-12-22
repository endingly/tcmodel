#include "multiplier_b.hpp"

#include <iostream>
#include <random>
#include <string_view>

namespace tcmodel::dp_detail::multiplier_b {
struct ShiftProbe {
  // 在 8×4 的 21 根双行线上逐根置位，观察合并之前的完整输出列。
  static void impulses() {
    Multiplier m(Layout::group);
    Columns    half(11);
    for (unsigned i = 0; i < 21; ++i)
      half[(i + 1) / 2].push_back(i + 1);
    const auto shifted = m.offset4(half, true);
    m.values.resize(m.paths.size());
    for (unsigned i = 0; i < 21; ++i)
      m.values[i + 1] = Bits{1} << i;
    for (unsigned ctrl = 0; ctrl < 8; ++ctrl) {
      m.evaluate((ctrl & 4 ? 2 : 1) | ((ctrl & 3) << 4));
      const unsigned shift = std::min(4U, ctrl);
      for (unsigned col = 0; col < 15; ++col)
        for (unsigned r = 0; r < 2; ++r) {
          const int  source = col == shift ? -int(r) : 2 * (int(col) - int(shift)) + int(r) - 1;
          const Bits expect = source >= 0 && source < 21 ? Bits{1} << source : 0;
          const Bits got    = r < shifted.at(col).size() ? m.values[shifted[col][r]] : 0;
          if (expect != got)
            throw std::logic_error("shifted column");
        }
    }
  }
  static void dump(Layout layout, const char* name) {
    Multiplier  m(layout);
    const auto& cost = m.cost();
    std::cout << "layout " << name << " " << cost.mux[1] << " " << cost.mask[1] << " " << cost.depth
              << "\n";
    for (const auto& g : m.gates)
      std::cout << int(g.op) << " " << g.x << " " << g.y << " " << g.z << " " << g.select << "\n";
    std::cout << "out";
    for (auto w : m.output)
      std::cout << " " << w;
    std::cout << "\n";
    for (auto mode : {Mode::wide, Mode::bytes, Mode::nibbles, Mode::pairs}) {
      std::cout << "mode " << unsigned(mode);
      for (auto t : m.taps[unsigned(mode)])
        std::cout << " " << t.result << "," << t.bit;
      std::cout << "\n";
    }
  }
};
}  // namespace tcmodel::dp_detail::multiplier_b

int main(int argc, char** argv) {
  using namespace tcmodel::dp_detail::multiplier_b;
  ShiftProbe::impulses();
  Multiplier   group(Layout::group), barrel(Layout::barrel);
  std::mt19937 rng(7);
  Batch        a{}, b{};
  for (unsigned t = 0; t < 4096; ++t) {
    for (auto& x : a)
      x = rng() & 65535;
    for (auto& x : b)
      x = rng() & 65535;
    const auto mode = Mode(t % 4);
    if (group.run(mode, a, b).data != barrel.run(mode, a, b).data)
      throw std::logic_error("registered result changed");
  }
  if (argc == 2 && std::string_view(argv[1]) == "--dump") {
    ShiftProbe::dump(Layout::fork, "fork");
    ShiftProbe::dump(Layout::group, "group");
    ShiftProbe::dump(Layout::bit, "bit");
    ShiftProbe::dump(Layout::barrel, "barrel");
  }
}
