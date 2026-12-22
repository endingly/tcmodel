#pragma once
#include <tcmodel/cmodel/tc_frontend/command_controller/tc_command_controller.hpp>
#include <tcmodel/cmodel/tensor_core/fp16_timing.hpp>

namespace tcmodel {
struct TcFetchPlan {
  struct Line {
    unsigned step{}, row{};
  };
  std::array<Line, 4>     lines{};
  unsigned                count{}, a_step{}, b_occupied{};
  std::optional<unsigned> open_b;
  bool                    recycle_a{}, blocked{};
};

class TcOperandController : public sc_core::sc_module {
 public:
  static constexpr unsigned pairs = 12;
  explicit TcOperandController(sc_core::sc_module_name);
  void reset();
  unsigned generation() const { return a_step; }
  TcFetchPlan step(const TcWork&, unsigned oldest, std::size_t free, std::size_t capacity);
  void check_drained(const TcWork&) const;

 private:
  // 四区最慢的消费游标。回收保持原 R+3 节奏，避免提前触发 SMEM 跨步保护。
  std::array<unsigned, 3 - Fp16Timing::fire_age> release_delay_{};
  unsigned                                       step_{}, a_step{}, sent_b{};
  std::array<unsigned, 2>                        sent_a{};
  bool                                           guarded{};
  unsigned a_lines() const { return 2 * (sent_a[0] + sent_a[1]); }
};
}
