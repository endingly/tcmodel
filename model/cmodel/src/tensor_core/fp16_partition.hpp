#pragma once
#include <bitset>
#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>
#include <type_traits>
#include "../resident_fp16.hpp"

#ifdef TCMODEL_TC_EARLY12
#include "early12/array.hpp"
#endif

namespace tcmodel::resident {
// 一个分区的宽行由八个本地 256 bit 切片组成。M64 只访问前四个切片。
// 同一批的有效性、行号与进出队动作全区共享。
class Fp16Partition {
  using Row  = std::array<Line, 8>;
#ifdef TCMODEL_TC_EARLY12
  using Pipe = Early12Array;
#else
  using Pipe = ArrayData<std::conditional_t<Fp16Timing::latency == 10, BaselineTail, JointTail>>;
#endif
  static_assert(Pipe::latency == std::tuple_size_v<decltype(TcIssueAction::stages)>);
  struct CRow {
    Row data{};
    // 批号、写入拍与去重掩码仅用于检查返回身份和读写顺序。
    unsigned        batch{};
    std::uint64_t   arrived{};
    std::bitset<64> mask;
  };
  std::array<CRow, TcIssueController::c_rows> c{};
  std::array<Row, TcIssueController::d_depth> d{};
  unsigned                                    occupied{}, produced{};

 public:
  std::vector<Pipe> pipes;
  unsigned c_size() const { return occupied; }
  unsigned d_size(unsigned sent) const {
    check(sent <= produced && produced - sent <= d.size(), "D 队列游标越界");
    return produced - sent;
  }
  const Row& front(unsigned sent) const {
    check(d_size(sent), "D 空队列发送");
    return d[sent % d.size()];
  }
  Row* push_due(const TcIssueAction& a) {
    if (!a.stages.back())
      return nullptr;
    check(*a.stages.back() == produced && d_size(a.after.sent) < d.size(), "D 缓冲溢出或乱序");
    return &d[produced++ % d.size()];
  }
  // 锁存旧值后才用本沿返回覆盖同一行。以下引用仅在接收新响应之前有效。
  const Row* read_c(std::optional<unsigned> batch, std::uint64_t now) {
    if (!batch)
      return nullptr;
    auto& r = c[*batch % c.size()];
    check(occupied && r.batch == *batch && r.mask.count() == pipes.size() * lanes &&
              r.arrived + 2 == now,
          "C 在根值读点未就绪");
    r.mask.reset();
    --occupied;
    return &r.data;
  }
  void put_c(unsigned batch, unsigned word, Fp32Bits value, std::uint64_t now) {
    auto& r = c[batch % c.size()];
    if (r.mask.none()) {
      r.batch   = batch;
      r.arrived = now;
      ++occupied;
    }
    check(r.batch == batch && r.arrived == now && word < pipes.size() * lanes && !r.mask.test(word),
          "C 数据行覆盖或重复返回");
    r.mask.set(word);
    r.data[word / lanes][word % lanes] = value;
  }
};
}
