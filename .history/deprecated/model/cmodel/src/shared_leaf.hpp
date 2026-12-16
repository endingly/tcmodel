#pragma once
#include <stdexcept>
#include <tcmodel/cmodel/mma_types.hpp>

namespace tcmodel::detail {
/// Two consumers of the same ordered sequence, at leaf or branch level.
/// Each reader stores full plus either the head bit or the count parity.
/// direct_ selects a fixed hardware configuration, not another state bit.
class SharedLeaf {
 public:
  SharedLeaf() = default;
  explicit SharedLeaf(bool direct) : direct_(direct) {}
  unsigned unread(unsigned side) const {
    return full_[side] ? 2 : (low_[side] != (direct_ && write_));
  }
  unsigned occupied() const { return std::max(unread(0), unread(1)); }
  bool writable() const { return !full_[0] && !full_[1]; }
  unsigned index(unsigned side) const { return direct_ ? low_[side] : (write_ ^ low_[side]); }
  const OperandFlit& front(unsigned side) const {
    if (!unread(side))
      throw std::logic_error("empty shared leaf");
    return slots_[index(side)];
  }
  void reset() { *this = SharedLeaf(direct_); }
  // Pre-edge credit only. A last reader cannot free a full ring for a write
  // on the same edge. A simultaneous push/pop advances the head, not the count.
  void advance(const OperandFlit* push, std::array<bool, 2> pop) {
    if ((push && !writable()) || (pop[0] && !unread(0)) || (pop[1] && !unread(1)))
      throw std::logic_error("shared leaf credit");
    for (unsigned j = 0; j < 2; ++j) {
      const bool one = direct_ ? low_[j] != write_ : low_[j];
      full_[j]       = !pop[j] && (full_[j] || (push && one));
      low_[j] ^= direct_ ? pop[j] : pop[j] != (push != nullptr);
    }
    if (push) {
      slots_[write_] = *push;
      write_         = !write_;
    }
  }

 private:
  std::array<OperandFlit, 2> slots_{};
  std::array<bool, 2>        full_{}, low_{};
  bool                       write_{}, direct_{};
};
}
