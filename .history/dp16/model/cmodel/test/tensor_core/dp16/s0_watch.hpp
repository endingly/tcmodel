#pragma once

#include <algorithm>
#include <iostream>
#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>
#include "raw_unpack.hpp"
#include "sm_feed.hpp"

namespace tcmodel::resident {
struct S0Watch {
  using Stage = dp_detail::multiplier_b::ResidentS0;
  dp_detail::multiplier_b::RawS0 stage;
  std::optional<unsigned>        pending;
  Stage::A                       booked_a{}, reference_a{};
  Stage::B                       booked_b{}, reference_b{};
  static inline unsigned         heads{}, fires{}, checked{};

  // 快照和参考副本仅供验证。候选只在指令首批收到 A。
  void observe(const WideFeed& feed, unsigned part, unsigned lane, const TcIssueAction& action,
               const Vector* av, const Vector* bv) {
    static_assert(Fp16Timing::fire_age == 1);
    const auto per = feed.work.per;
    check(action.fire == pending.has_value() && bool(bv) == action.fire, "R/F 不匹配");
    const bool head = action.fire && action.before.issued % per == 0;
    check(bool(av) == head, "首批 A 有效性错误");
    if (action.fire) {
      check(*pending == action.before.issued && std::equal(booked_b.begin(), booked_b.end(), bv),
            "R 到 F 的 B 变化");
      if (head)
        check(std::equal(booked_a.begin(), booked_a.end(), av), "R 到 F 的 A 变化");
    }
    auto out = stage.tick(action.before.issued, {}, head, head ? &booked_a : nullptr,
                          action.fire ? &booked_b : nullptr);
    check(bool(out) == action.stages.front().has_value(), "S1 有效性错误");
    if (out) {
      check(out->ports.tag == *action.stages.front(), "S1 标签错误");
      for (unsigned i = 0; i < 8; ++i)
        for (unsigned k = 0; k < 16; ++k) {
          const auto& p = out->ports.inputs[i][k];
          const auto  prod =
              p.a * p.b +
              ((p.la * p.lb + (p.ha & 15) * (p.hb & 15) + 16 * (p.ha >> 4) * (p.hb >> 4)) << 8) +
              (((p.ha & 7) * (p.lb & 7)) << 16);
          const auto expected = multiply_fp16(reference_a[i / 2][k], reference_b[i % 2][k]);
          check(prod == expected.significand, "S1 幅值错误");
          const auto& meta = out->products[i][k];
          check(meta.sign == expected.sign &&
                    meta.nan == (expected.classification == FloatClass::nan) &&
                    meta.inf == (expected.classification == FloatClass::infinity) &&
                    meta.zero == (expected.classification == FloatClass::zero),
                "S1 分类或符号错误");
          if (expected.significand)
            check(int(meta.e) - out->exponent_base() == expected.exponent, "S1 指数错误");
        }
      ++checked;
    }
    if (head) {
      std::copy_n(av, 4, reference_a.begin());
      ++heads;
    }
    if (action.fire) {
      std::copy_n(bv, 2, reference_b.begin());
      ++fires;
    }
    pending.reset();
    if (action.book) {
      const unsigned tag = action.before.booked;
      pending            = tag;
      const auto& local  = feed.local[part];
      booked_b           = local.b[tag % WideFeed::pairs].data;
      if (tag % per == 0)
        std::copy_n(&local.a[lane / 4].data[(lane % 4) * 4], 4, booked_a.begin());
    }
  }
};
}  // namespace tcmodel::resident

namespace {
struct WatchReport {
  ~WatchReport() {
    using Counters = tcmodel::resident::S0Watch;
    std::cerr << "S0_CHECK " << Counters::heads << ' ' << Counters::fires << ' '
              << Counters::checked << '\n';
  }
} watch_report;
}  // namespace
