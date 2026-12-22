#pragma once
#include <tcmodel/cmodel/tc_frontend/decoder/tc_decoder.hpp>
#include <vector>

namespace tcmodel {
struct TcWork;

// 单形状、同一 D 的顺序窗口。绝对步号仅在一轮排空后归零。
// 不逐地址搜索。每个分区沿用自己的连续退休前缀，跨区只汇合整步完成。
class TcScoreboard : public sc_core::sc_module {
 public:
  struct Entry {
    std::uint64_t tag{};
    std::size_t   a{}, b{};
#ifdef TCMODEL_TC_EARLY12
    TcArithmetic arithmetic{};
#endif
  };
  TcScoreboard(sc_core::sc_module_name, unsigned depth);
  void reset();
  bool accepts(const TcWork&, const TcDecodedCommand&) const;
  void push(const TcDecodedCommand&);
  const Entry& at(unsigned step) const;
  void observe(unsigned min_retired, unsigned per);
  std::size_t capacity() const { return slots_.size(); }
  bool closed() const { return completed_ == accepted_; }
  bool empty() const { return head_ == accepted_; }
  bool ready() const { return head_ < completed_; }
  std::uint64_t tag() const { return at(head_).tag; }
  void pop();

 private:
  std::vector<Entry> slots_;
  unsigned           head_{}, completed_{}, accepted_{};
};
}
