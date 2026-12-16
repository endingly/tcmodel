#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <optional>
#include <stdexcept>
#include <tcmodel/cmodel/cooperative_mma.hpp>
#include <vector>

namespace tcmodel::detail {
// Each parity has one grant stream and one ordered root. Four successive
// columns per bank are read twice, in order, before moving to the next panel.
class BRowBank {
 public:
  using Row = std::array<Fp16Bits, 16>;
  BRowBank(std::size_t depth, bool dynamic, BRowStats& stats)
      : data_(depth), dynamic_(dynamic), stats_(stats) {}
  void clear() {
    head_ = tail_ = used_ = 0;
    free_.set();
    owners_ = {};
    writing_.reset();
  }
  std::size_t size() const { return used_; }
  bool full() const { return used_ == data_.size(); }
  void begin(std::size_t panels, std::size_t requests) {
    writing_.reset();
    stats_.occupied += used_;
    stats_.full += full();
    stats_.peak         = std::max<std::uint64_t>(stats_.peak, used_);
    stats_.panel_peak   = std::max<std::uint64_t>(stats_.panel_peak, panels);
    stats_.request_peak = std::max<std::uint64_t>(stats_.request_peak, used_ + requests);
  }
  void blocked() { ++stats_.blocked; }
  void reserve(unsigned route) {
    check(!full());
    auto pos = tail_;
    if (dynamic_) {
      pos = 0;
      while (!free_.test(pos))
        ++pos;
      check(pos < data_.size());
      free_.reset(pos);
      map_.at(key(route)) = pos;
    } else {
      tail_ = wrap(tail_ + 1);
    }
    auto& owner = owners_.at(pos);
    check(!owner.valid);
    owner = {route, true, false, false};
    ++used_;
    ++stats_.reserved;
    stats_.credit = std::max<std::uint64_t>(stats_.credit, used_);
    if (++stats_.live > data_.size())
      throw std::logic_error("B row credit overflow");
  }
  Row& write(unsigned route) {
    // Drain the previous capture before selecting the next grant.
    auto  pos   = dynamic_ ? map_.at(key(route)) : (tail_ ? tail_ - 1 : data_.size() - 1);
    auto& owner = owners_.at(pos);
    check(owner.valid && !owner.written && owner.route == route && !writing_);
    writing_      = pos;
    owner.written = true;
    return data_.at(pos);
  }
  const Row& read(unsigned route, bool last) const {
    const auto  pos   = address(route, last);
    const auto& owner = owners_.at(pos);
    check(owner.valid && owner.written && owner.route == route && owner.once == last &&
          writing_ != pos);
    return data_.at(pos);
  }
  // Only a successful root handshake consumes a use. Arbitration has already
  // sampled the old credit, so this release is visible on the following edge.
  void sent(unsigned route, bool last) {
    const auto pos   = address(route, last);
    auto&      owner = owners_.at(pos);
    if (!last) {
      owner.once = true;
      ++stats_.first;
      return;
    }
    owner = {};
    if (dynamic_)
      free_.set(pos);
    else
      head_ = wrap(head_ + 1);
    check(used_ && stats_.live);
    --used_;
    --stats_.live;
    ++stats_.released;
  }

 private:
  static void check(bool ok) {
    if (!ok)
      throw std::logic_error("B row ownership or order");
  }
  static unsigned key(unsigned route) { return (route >> 4) * 4 + ((route & 7) >> 1); }
  std::size_t wrap(std::size_t n) const { return n >= data_.size() ? n - data_.size() : n; }
  std::size_t address(unsigned route, bool last) const {
    return dynamic_ ? map_.at(key(route)) : wrap(head_ + (last ? 0 : ((route & 7) >> 1)));
  }
  std::vector<Row> data_;
  bool             dynamic_;
  BRowStats&       stats_;
  std::size_t      used_{}, head_{}, tail_{};
  // The dynamic alternative replaces head/tail with a bitmap and a table.
  std::bitset<12>             free_{0xfff};
  std::array<std::size_t, 12> map_{};
  // Simulation probes only. Neither ownership nor write probes select data.
  struct Owner {
    unsigned route{};
    bool     valid{}, written{}, once{};
  };
  std::array<Owner, 12>      owners_{};
  std::optional<std::size_t> writing_;
};
}
