#include <iostream>
#include <random>
#include <stdexcept>
#include <tcmodel/cmodel/mma_config.hpp>
#include "../src/deferred_cpa.hpp"

namespace {
using namespace tcmodel;
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("K16 最终化数值、时序或配置错误");
}

// 参考路径按 64+21 求和，独立于 43+42 切分和分拍规格化。
PartialBits expected(const CarrySavePair& p) {
  const auto lo = p.sum.low + p.carry.low;
  auto       hi = (p.sum.high + p.carry.high + (lo < p.sum.low)) & 0x1fffffU;
  if (hi & 0x100000U)
    hi |= 0x600000U;
  return round_csa87({lo, hi}, p);
}
void test(std::size_t depth, bool stalls) {
  detail::Finalizer f;
  f.reset(depth, 85);
  std::mt19937_64            rng(1627);
  constexpr std::uint64_t    cut = 1ULL << 43;
  std::vector<CarrySavePair> data{{},
                                  {{cut - 1, 0}, {2, 0}},
                                  {{~1ULL, 0}, {2, 0}},
                                  {{2, 0}, {~1ULL, 0x1fffff}},
                                  {{~0ULL, 0xfffff}},
                                  {{0, 0x100000}},
                                  {{}, {}, true},
                                  {{}, {}, false, true},
                                  {{}, {}, false, false, true},
                                  {{}, {}, false, true, true},
                                  {{}, {}, false, false, false, true}};
  for (unsigned i = 0; i < 2; ++i)
    for (int d = -1; d <= 1; ++d)
      data.push_back({{(1ULL << 60) + (std::uint64_t{2 * i + 1} << 32) + d, 0}});
  for (unsigned i = 0; i < 4096; ++i) {
    const auto word = [&]() {
      return WideWord{rng(), static_cast<std::uint32_t>(rng() & 0x1fffff)};
    };
    data.push_back({word(), word()});
    data.back().carry.low &= ~1ULL;
  }
  auto issue = [&](std::size_t i) {
    MmaWork w{};
    w.context.tree_size = 2;
    w.index             = 2 * i + 1;
    w.credit            = i + 1;
    f.issue(w, data[i]);
  };
  for (std::size_t i = 0; i < depth; ++i) {
    f.advance();
    issue(i);
  }
  check(!f.ready() && f.pending() == depth);
  f.reset(depth, 85);
  check(f.ready() && f.pending() == 0);
  std::size_t sent = 0, recv = 0;
  for (std::size_t t = 0; t < 20000 && recv < data.size(); ++t) {
    const bool ready = !stalls || (t % 97 >= 23 && rng() % 4);
    if (!stalls)
      check(f.result.has_value() == (t >= depth));
    if (f.result) {
      const auto& r = *f.result;
      check(r.work.index == recv && r.work.credit == recv + 1 && r.work.final &&
            r.value == expected(data[recv]));
      if (ready) {
        f.result.reset();
        ++recv;
      }
    }
    f.advance();
    if (sent < data.size() && f.ready())
      issue(sent++);
    check(f.pending() == sent - recv && f.pending() <= depth);
  }
  check(recv == data.size() && f.pending() == 0);
}
}
int sc_main(int, char**) {
  try {
    DpPipeline standalone("default_dp");
    const auto mma = MmaPipelineConfig::fp16_k16();
    check(standalone.latency() == 5 && mma.dp.latency() == 5 && mma.dp.native16 &&
          mma.dp.carry_first && mma.dp.k16_bits == 85 && mma.dp.dp_width == 16);
    auto legacy                  = MmaPipelineConfig::profile(16);
    legacy.hierarchy.root_layout = RootLayout::k16_banked;
    bool bad_layout              = false;
    try {
      legacy.validate();
    } catch (const std::invalid_argument&) {
      bad_layout = true;
    }
    check(bad_layout);
    for (unsigned depth : {2, 3, 4}) {
      auto c             = MmaPipelineConfig::fp16_k16();
      c.finalizer_stages = depth;
      c.validate();
      test(depth, false);
      test(depth, true);
      if (depth != 3) {
        for (bool paired : {false, true}) {
          auto invalid = c;
          if (paired)
            invalid.dp.native16 = invalid.dp.carry_first = false;
          else
            invalid.dp.k16_bits = 87;
          bool rejected = false;
          try {
            invalid.validate();
          } catch (const std::invalid_argument&) {
            rejected = true;
          }
          check(rejected);
        }
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
