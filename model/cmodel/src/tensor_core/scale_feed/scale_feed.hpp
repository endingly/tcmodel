#pragma once
#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>
#include <tcmodel/cmodel/tensor_memory.hpp>
#include <tcmodel/fmodel/tensor_core/scale_feed/tc_scale_layout.hpp>
#include <vector>

namespace tcmodel::resident {
// 只读、预初始化的测试绑定。先验证整块授权，随后每次实际访存仍由 TMEM 核验。
struct ScaleBinding {
  TcScaleLayout  layout;
  TmemAllocation a, b;
  unsigned       step;
  struct Shape {
    TcKind         kind;
    TcType         at, bt;
    TcScaleType    scale;
    unsigned       groups, n, d;
    TmemAllocation dst;
    bool operator==(const Shape&) const = default;
  } shape;
  bool load;
  ScaleBinding(const TensorMemory&, const TcInstruction&, unsigned step, TmemAllocation a,
               TmemAllocation b, TmemAllocation d);
};

// 与指令窗口等深的伴随字段。只可查询已经握手且未释放的步。
class ScaleWindow {
 public:
  ScaleWindow() = default;
  explicit ScaleWindow(std::size_t depth, bool mixed_four = false)
      : bindings(depth), allow_mixed_four(mixed_four) {
    if (!depth)
      throw std::invalid_argument("尺度窗口深度为零");
  }
  void push(const ScaleBinding&);
  void pop(const TensorMemory&);
  const ScaleBinding& at(unsigned step) const;
  unsigned accepted() const { return end; }
  bool empty() const { return first == end; }

 private:
  std::vector<std::optional<ScaleBinding>> bindings{4};
  bool                                     allow_mixed_four{};
  std::optional<ScaleBinding::Shape>       shape;
  unsigned                                 first{}, end{};
};

enum class ScalePolicy { drain, interleave };
struct ScaleCounters {
  unsigned packets{}, words{}, grants{}, partial{}, wait{}, conflict{}, tail_no_next{}, no_slot{},
      peak_words{}, peak_flight{};
};
// A 每四行分属一条流水，B 每对只保存一份。批号及步号用于身份检查。
struct ScalePayload {
  unsigned                      step, batch, groups;
  TcScaleType                   type;
  std::array<std::uint32_t, 32> a;
  std::array<std::uint32_t, 2>  b;
};

class ScaleFeed {
 public:
  ScaleFeed(unsigned partition, unsigned n, ScalePolicy);
  void sample(TcIssueFeedback&, TcProgress, const ScaleWindow&, bool pause) const;
  // 在原数据通路接收 C 之前调用。只取走本模块所属的响应。
  void apply(const TcIssueAction&, const ScaleWindow&, TmemPort&, std::uint64_t now);
  const ScaleCounters& counters() const { return stats; }
  const std::optional<ScalePayload>& at(unsigned age) const { return stages.at(age); }
  bool drained() const;

 private:
  struct Slot {
    std::optional<ScaleBinding>    command;
    unsigned                       need{}, sent{}, received{};
    std::array<std::uint32_t, 32>  a{};
    std::array<std::uint32_t, 256> b{};
    bool holds(unsigned step) const { return command && command->step == step; }
    bool ready(unsigned step) const { return holds(step) && received == need; }
  };
  struct Packet {
    unsigned step, number, start, count;
    // SFA 编号 0；SFB 从 1 开始。start 是逻辑行或列。
    auto operand() const { return number ? TcScaleLayout::Operand::b : TcScaleLayout::Operand::a; }
  };
  struct Ticket {
    std::uint64_t         sent;
    unsigned              batch;
    std::optional<Packet> scale;  // 空为 C
  };
  unsigned                                   p, per;
  ScalePolicy                                policy;
  std::array<Slot, 2>                        slots;
  std::array<std::optional<Ticket>, 7>       tickets;
  std::array<std::optional<ScalePayload>, 7> stages;  // R, F, S1..S5
  ScaleCounters                              stats;
  std::array<std::uint32_t, 32>              held_a{};
  std::optional<unsigned>                    held_step;
  unsigned packets(const TcScaleLayout&) const;
  std::optional<Packet> candidate(unsigned batch, const ScaleWindow&) const;
  void send(const Packet&, const ScaleWindow&, TmemPort&, std::uint64_t now);
  void receive(const Ticket&, TmemPort&);
  void pipeline(const TcIssueAction&);
};
}
