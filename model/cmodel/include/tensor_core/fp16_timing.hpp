#pragma once

namespace tcmodel {
// latency 保留给独立 FP16；SM 的发射与 C 时限不随十二拍候选后移。
struct Fp16Timing {
#ifdef TCMODEL_FP16_EIGHT_CYCLE
  static constexpr unsigned latency = 8;
#else
  static constexpr unsigned latency = 10;
#endif
  static constexpr unsigned return_age = 6, read_age = 8;
#ifdef TCMODEL_TC_EARLY12
  static constexpr unsigned sm_latency = 12, result_age = 13, fire_age = 1;
  static_assert(fire_age + 5 == return_age && fire_age + 7 == read_age);
#else
  static constexpr unsigned sm_latency = latency, result_age = 11;
  static constexpr unsigned fire_age = result_age - latency;
  static_assert(fire_age > 0 && fire_age + latency - 3 == read_age);
#endif
  static_assert(fire_age + sm_latency == result_age);
};
}
