#pragma once
#include <tcmodel/fmodel/tc_frontend/decoder/tc_decoder.hpp>

namespace tcmodel {
// sm_100a 单 CTA、M128 稠密 SS 的四副本布局。构造不授予指令执行能力。
class TcScaleLayout {
 public:
  enum class Operand { a, b };
  explicit TcScaleLayout(const TcInstruction&);
  unsigned columns(Operand) const;
  unsigned n() const { return n_; }
  unsigned groups() const { return groups_; }
  unsigned id(Operand x) const { return x == Operand::a ? aid : bid; }
  TcScaleType type() const { return type_; }
  // index 为完整矩阵中的 m 或 n，partition 指定所读副本。
  TmemAddress address(unsigned partition, Operand, unsigned index) const;
  std::uint8_t extract(Operand, unsigned group, std::uint32_t word) const;

 private:
  unsigned    n_, groups_, aid, bid;
  TcScaleType type_;
  std::size_t a, b;
};
}
