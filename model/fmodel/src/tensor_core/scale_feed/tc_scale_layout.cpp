#include <algorithm>
#include <stdexcept>
#include <tcmodel/fmodel/tensor_core/scale_feed/tc_scale_layout.hpp>

namespace tcmodel {
TcScaleLayout::TcScaleLayout(const TcInstruction& raw) {
  const auto  d = decode_tc_instruction(raw);
  const auto& i = d.idesc;
  if (d.status == TcDecodeStatus::illegal || !i.block_scaled() || d.m != 128 ||
      raw.form != TcMma::mma || raw.cta_group != 1 || raw.source != TcSource::ss || i.transpose_a ||
      i.transpose_b || raw.collector != TcCollector::discard || d.d.lane || d.d.column % 2 ||
      d.a.base % 256 || d.b.base % 256 || d.a != make_sw32(d.a.base) ||
      d.b != make_sw32(d.b.base) || d.a.base + 32 * d.m > fp16_smem_bytes ||
      d.b.base + 32 * d.n > fp16_smem_bytes || !d.scale_a || !d.scale_b)
    throw std::invalid_argument("超出单 CTA 尺度供数范围");
  n_      = static_cast<unsigned>(d.n);
  groups_ = d.scale_vectors;
  type_   = i.scale_type;
  aid     = i.scale_a_id;
  bid     = i.scale_b_id;
  a       = d.scale_a->column;
  b       = d.scale_b->column;
  if (a + columns(Operand::a) > TmemGeometry::columns ||
      b + columns(Operand::b) > TmemGeometry::columns || std::max(aid, bid) + groups_ > 4)
    throw std::invalid_argument("尺度矩阵或字节选择越界");
}
unsigned TcScaleLayout::columns(Operand x) const {
  return x == Operand::a ? 4 : (n_ + 31) / 32;
}
TmemAddress TcScaleLayout::address(unsigned p, Operand x, unsigned i) const {
  if (p >= 4 || i >= (x == Operand::a ? 128 : n_))
    throw std::out_of_range("尺度副本或坐标错误");
  return {32 * p + i % 32, (x == Operand::a ? a : b) + i / 32};
}
std::uint8_t TcScaleLayout::extract(Operand x, unsigned g, std::uint32_t word) const {
  if (g >= groups_)
    throw std::out_of_range("尺度块号越界");
  auto v = static_cast<std::uint8_t>(word >> (8 * (id(x) + g)));
  if (type_ == TcScaleType::ue4m3 && v >= 128)
    throw std::invalid_argument("UE4M3 高位非零");
  return v;
}
}
