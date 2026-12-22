#include <iostream>
#include <random>
#include "../src/resident_fp16.hpp"

namespace {
using namespace tcmodel;
using namespace tcmodel::resident;

// 用两段整数模加对照预测器和 CSA。参考路径独立检测幅值最高位。
void verify(const CarrySavePair& pair) {
  const auto result = anticipate(pair);
  const auto low    = pair.sum.low + pair.carry.low;
  const auto hi     = (pair.sum.high + pair.carry.high + (low < pair.sum.low)) & 0x1fffffu;
  const auto upper  = hi & 0x100000u ? hi | 0x600000u : hi;
  check(result.sum == WideWord{low, hi} && result.position <= 84, "预测位置或 CPA 和错误");
  check(correct_and_round(result) == round_csa87({low, upper}, pair), "根舍入错误");
}

void boundaries() {
  CarrySavePair pair{};
  for (unsigned i = 0; i < 85; ++i) {
    // 正负二次幂和相邻值，跨 63/64 位进位，预测修正以及极小负数。
    WideWord bit{};
    if (i < 64)
      bit.low = std::uint64_t{1} << i;
    else
      bit.high = 1u << (i - 64);
    for (bool neg : {false, true}) {
      pair.sum = neg ? WideWord{0 - bit.low, (~bit.high + unsigned(!bit.low)) & 0x1fffffu} : bit;
      for (auto d : {WideWord{}, WideWord{1, 0}, WideWord{~0ULL, 0x1fffffu}}) {
        pair.carry = d;
        verify(pair);
      }
    }
  }
  for (unsigned flags = 0; flags < 16; ++flags)
    verify({{}, {}, bool(flags & 8), bool(flags & 4), bool(flags & 2), bool(flags & 1)});
  for (unsigned top = 28; top <= 83; ++top) {
    for (unsigned tail : {0u, 2u}) {
      const auto half = std::uint64_t{1} << (top - 28);
      WideWord   bit{};
      if (top < 64)
        bit.low = std::uint64_t{1} << top;
      else
        bit.high = 1u << (top - 64);
      for (int d : {-1, 0, 1})
        verify({bit, {half * (1 + tail) + d, 0}});
    }
  }
  std::mt19937_64 random(20261216);
  auto            word = [&]() {
    return WideWord{random(), static_cast<unsigned>(random() & 0x1fffffu)};
  };
  for (unsigned i = 0; i < 50000; ++i)
    verify({word(), word()});
}

// 仅在测试端构造逐批 C 值，同时核对两个切分的取 C 时刻和连续输出。
struct TestC {
  unsigned                batches = 8;
  std::optional<unsigned> observed;
  Line read(unsigned batch) {
    check(!observed, "C 多读");
    observed = batch;
    Line data;
    data.fill(std::bit_cast<Fp32Bits>(float((batch / 8) * 16)));
    return data;
  }
};
void feedback(Fp16Finalization mode, unsigned latency) {
  const unsigned        read = latency - 3;
  std::array<Vector, 6> panel;
  for (auto& v : panel)
    v.fill(0x3c00);
  TestC              acc;
  Array              array(mode);
  constexpr unsigned count = 64;
  for (unsigned now = 0; now < count + latency; ++now) {
    acc.observed.reset();
    auto out =
        array.tick_vectors(panel.data(), now < count ? panel.data() + 4 : nullptr, now, true, acc);
    const bool reads = now >= 8 + read && now < count + read;
    check(acc.observed.has_value() == reads && (!reads || *acc.observed == now - read),
          "读 C 时刻错误");
    check(bool(out) == (now >= latency), "批次延迟错误");
    if (out) {
      check(out->batch == now - latency, "批次号错误");
      for (auto d : out->d)
        check(d == std::bit_cast<Fp32Bits>(float((out->batch / 8 + 1) * 16)), "逐批 C 错位");
    }
  }
}
}
int sc_main(int, char**) {
  try {
    boundaries();
    feedback(Fp16Finalization::cpa_lza, 8);
    feedback(Fp16Finalization::baseline, 10);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
