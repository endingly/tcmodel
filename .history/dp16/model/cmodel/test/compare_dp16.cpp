// Compare all registered payloads, including the two individual CSA rows.
#include <iostream>
#include <random>
#include "dp_stage.hpp"

int sc_main(int, char**) {
  using namespace tcmodel::dp_detail;
  std::mt19937       rng(0x16c5a);
  constexpr unsigned count = 65536;
  constexpr Step stages[]{{Unit::multiply}, {Unit::align}, {Unit::reduce, 0}, {Unit::reduce, 1}};
  for (unsigned i = 0; i < count; ++i) {
    Register x{};
    x.valid                = true;
    x.request.active_lanes = 16;
    x.request.tag          = i;
    x.mask                 = 0xffffU;
    for (unsigned j = 0; j < 16; ++j) {
      x.request.a[j] = static_cast<tcmodel::Fp16Bits>(rng());
      x.request.b[j] = static_cast<tcmodel::Fp16Bits>(rng());
    }
    Register y = x;
    for (auto step : stages) {
      execute_dp16(x, step);
      execute_k16(y, step, 85, true, true);
      if (x != y) {
        std::cerr << "Mismatch at input " << i << " unit " << static_cast<unsigned>(step.unit)
                  << " level " << step.level << '\n';
        return 1;
      }
    }
  }
  std::cout << count << " inputs matched at S1-S4 including raw Sum and Carry\n";
  return 0;
}
