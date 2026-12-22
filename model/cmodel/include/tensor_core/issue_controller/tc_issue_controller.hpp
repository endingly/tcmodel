#pragma once
#include <array>
#include <bitset>
#include <cstdint>
#include <optional>
#include <systemc>
#include <tcmodel/cmodel/tensor_core/fp16_timing.hpp>

namespace tcmodel {
// 绝对列对序号，跨 K16 步递增。每个游标指向本事件尚未处理的第一组。
struct TcProgress {
  unsigned booked{}, issued{}, sent{}, retired{};
  bool operator==(const TcProgress&) const = default;
};

struct TcIssueFeedback {
  bool     ab_ready{}, d_ready{};
  unsigned read_free{}, write_free{}, pause{};
  // 本区沿前已提交且本沿实际消费的确认。暂停回收时 ack_count 必须为 0。
  unsigned                      ack_count{};
  std::array<std::uint64_t, 64> ack_tags{};
#ifdef TCMODEL_TC_EARLY12
  // 沿前反馈。scale_request 仅在整包和目的槽均有空间时有效。
  bool scale_ready{true}, scale_request{}, scale_priority{};
#endif
};

struct TcIssueAction {
  // book、fire、send 分别使用 before.booked、before.issued、before.sent。
  bool book{}, load{}, fire{}, send{};
#ifdef TCMODEL_TC_EARLY12
  bool scale_send{}, scale_wait{}, scale_conflict{};
#endif
  bool ab_wait{}, dependency_wait{}, credit_wait{}, write_wait{};
  // 预约后、释放前的当拍峰值。
  unsigned                c_credits{}, d_credits{};
  unsigned                ack_count{};
  TcProgress              before{}, after{};
  std::optional<unsigned> c_read, c_return;
  // 沿前发射后的各拍，空项表示气泡。全区共用，末项驱动 D 入队。
  std::array<std::optional<unsigned>, Fp16Timing::sm_latency> stages{};
};

// 分区内八路锁步，共用一组控制票据。由上层调度器在同一个时钟沿调用一次，
// 预约/发送只使用沿前状态。确认不旁路到本沿的依赖或信用判断。
class TcIssueController : public sc_core::sc_module {
 public:
  static constexpr unsigned c_rows = 2, d_depth = Fp16Timing::result_age + 2;
  explicit TcIssueController(sc_core::sc_module_name);
  void reset();
  void start(unsigned width, unsigned per, unsigned groups, unsigned skip);
  // 仅在追加指令的握手沿结束后提高可预约上界，保留票据、信用和退休前缀。
  void extend() { groups_ += per_; }
  [[nodiscard]] TcProgress progress() const { return cursor_; }
  [[nodiscard]] TcIssueAction step(const TcIssueFeedback&, std::uint64_t now);

 private:
  static constexpr unsigned fire_age   = Fp16Timing::fire_age;
  static constexpr unsigned return_age = Fp16Timing::return_age, read_age = Fp16Timing::read_age;
  static constexpr unsigned window = 8, c_limit = read_age + 1;
  // C2 使用寄存器，t+8 读出旧批，沿后才可见同一行的新批。
  static_assert(c_rows + return_age == read_age);
  unsigned   width_{}, per_{}, groups_{}, skip_{};
  TcProgress cursor_{};
  // 沿前保存至结果拍的预约。第 9 拍起只驱动算术尾段，不再占用 C 信用。
  static constexpr unsigned result_age = Fp16Timing::result_age;
  static_assert(result_age + 2 == d_depth);
  std::array<std::optional<unsigned>, result_age> tickets_{};
  unsigned                                        c_used_{};
  std::array<unsigned, window>                    counts_{};
  // 以下只用于模型断言，不参与调度。
  std::array<std::bitset<64>, window> seen_{};
  std::optional<std::uint64_t>        last_cycle_;
  void receive_acks(const TcIssueFeedback&);
};
}
