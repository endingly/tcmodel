#pragma once
#include "multiplier_b.hpp"

namespace tcmodel::dp_detail::multiplier_b {

// 单条 M4N2 流水线的幅值输入。使用两字节打包，浮点已解包，TF32 上半位置由上游清零。
class ResidentS0 {
 public:
  using Vector = std::array<std::uint16_t, 16>;
  using A      = std::array<Vector, 4>;
  using B      = std::array<Vector, 2>;
  struct Ports {
    unsigned a, b;    // 8×8 核心输入
    unsigned la, lb;  // L 片的 8、4 位输入
    unsigned ha, hb;  // H 片的两对 4 位输入，分别按低段、高段相乘
  };
  struct Frame {
    std::uint64_t                        tag;
    Mode                                 mode;
    std::array<std::array<Ports, 16>, 8> inputs;
  };
  static constexpr unsigned amplitude_bits = 16 * (4 * 16 + 2 * 20);

  // F 沿先交付旧批 S1 输入，再锁存当前 S0。如果 b 为空，本沿不发射。
  // a 为空时只读取已有的四行，不能在新指令或换模式时继承旧 A。
  std::optional<Frame> tick(std::uint64_t tag, Mode mode, bool head, const A* a, const B* b) {
    if ((head && !b) || bool(a) != head || (b && !head && resident_mode != mode))
      throw std::invalid_argument("invalid S0 operand lifetime");
    std::optional<Frame> result;
    if (valid) {
      result.emplace();
      result->tag  = previous;
      result->mode = *resident_mode;
      for (unsigned lane = 0; lane < 8; ++lane)
        for (unsigned k = 0; k < 16; ++k) {
          const unsigned x = rows[lane / 2][k], y = cols[lane % 2][k];
          result->inputs[lane][k] = {
              x & 255,       y & 255, *resident_mode == Mode::bytes ? x >> 8 : x & 255,
              (y >> 8) & 15, x >> 8,  y >> 12};
        }
    }
    valid = b != nullptr;
    if (!valid)
      return result;
    previous = tag;
    if (a)
      resident_mode = mode;
    for (unsigned k = 0; k < 16; ++k) {
      if (a)
        for (unsigned r = 0; r < 4; ++r) {
          const unsigned x = (*a)[r][k];
          // 宽模式在两个半片复用同一 3 位高段，字节模式保存完整 U。
          rows[r][k] = mode == Mode::bytes ? x : (x & 255) | (((x >> 8) & 7) * 0x1100U);
        }
      for (unsigned c = 0; c < 2; ++c) {
        const unsigned y = (*b)[c][k];
        // 字节模式 H 两半的 B 输入均为 V 高四位。
        cols[c][k] = mode == Mode::bytes ? (y & 4095) | ((y >> 12) * 0x11000U)
                                         : (y & 2047) | ((y & 255) << 12);
      }
    }
    return result;
  }
  void reset() {
    valid = false;
    resident_mode.reset();
  }

 private:
  A                                            rows{};
  std::array<std::array<std::uint32_t, 16>, 2> cols{};  // 仅低 20 位有效
  std::optional<Mode>                          resident_mode;
  bool                                         valid{};
  std::uint64_t                                previous{};
};
}  // namespace tcmodel::dp_detail::multiplier_b
