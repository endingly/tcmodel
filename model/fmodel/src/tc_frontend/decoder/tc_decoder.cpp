#include <tcmodel/fmodel/tc_frontend/decoder/tc_decoder.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tcmodel {
namespace {
using enum TcKind;

// PTX 表 48，去除其他目标的新 K 形状。8 位转置 B 另按表 63 限定。
bool valid_shape(const TcInstructionDescriptor& i, bool ws, unsigned group) {
  if (ws) {
    return !i.block_scaled() && group == 1 && (i.m == 32 || i.m == 64 || i.m == 128) &&
           (i.n == 64 || i.n == 128 || (!i.sparse && i.n == 256));
  }
  if (i.m != 128 * group && (i.m != 64 * group || (i.block_scaled() && (group == 1 || i.sparse)))) {
    return false;
  }
  if (i.n % (8 * group) != 0)
    return false;
  if (i.kind == i8 && (group == 2 || i.n > 32) && i.n % (16 * group) != 0)
    return false;
  return !i.transpose_b || (i.kind != i8 && i.kind != f8f6f4 && i.kind != mxf8f6f4) ||
         i.n % (16 * group) == 0;
}

bool valid_collector(const TcInstruction& r, std::size_t m, bool ws, bool block) {
  if (r.collector < TcCollector::discard || r.collector > TcCollector::lastuse ||
      r.collector_index > (ws ? 3U : 0U))
    return false;
  if (!r.ashift)
    return true;
  return !ws && !block && r.source == TcSource::ts && m >= 128 &&
         r.collector != TcCollector::fill && r.collector != TcCollector::use;
}

// 表 68–69。scale_vec 与 blockN 在 sm_100a 上指向同一组规格。
bool decode_scale(TcDecodedInstruction& d) {
  const auto& r = d.raw;
  const auto& i = d.idesc;
  if (!i.block_scaled()) {
    return !r.scale_a && !r.scale_b && r.scale == TcScale::implicit;
  }
  if (!r.scale_a || !r.scale_b)
    return false;
  if (r.kind == mxf8f6f4) {
    d.scale_vectors = 1;
    return r.scale == TcScale::implicit || r.scale == TcScale::x1 || r.scale == TcScale::block32;
  }
  if (r.scale == TcScale::x4 || r.scale == TcScale::block16) {
    d.scale_vectors = 4;
    return r.kind == mxf4nvf4 && !i.scale_a_id && !i.scale_b_id;
  }
  d.scale_vectors = 2;
  return i.scale_type == TcScaleType::ue8m0 &&
         (r.scale == TcScale::x2 || r.scale == TcScale::block32 ||
          (r.scale == TcScale::implicit && r.kind == mxf4));
}

// §9.7.18.10.5 布局 F、C 允许选择高半区。B、E、G 横向折叠 N。
bool decode_tmem(TcDecodedInstruction& d, bool ws) {
  const auto& r = d.raw;
  d.d           = TmemAddress::decode(r.d);
  if (r.source == TcSource::ts) {
    if (r.a > std::numeric_limits<std::uint32_t>::max())
      return false;
    d.tmem_a = TmemAddress::decode(static_cast<std::uint32_t>(r.a));
    // sm_100a 各种 K 的 A 每行均占 256 位，稀疏形式按压缩后的行计算。
    if (d.tmem_a->lane != d.d.lane || d.tmem_a->column + 8 > TmemGeometry::columns)
      return false;
  }
  if (r.sp_meta) {
    d.sp_meta = TmemAddress::decode(*r.sp_meta);
    if (d.sp_meta->lane != d.d.lane)
      return false;
  }
  if (r.scale_a && r.scale_b) {
    d.scale_a = TmemAddress::decode(*r.scale_a);
    d.scale_b = TmemAddress::decode(*r.scale_b);
    if (d.scale_a->lane || d.scale_b->lane)
      return false;
  }
  const bool half  = !ws && (d.m == 64 || (r.cta_group == 2 && d.m == 128 && d.idesc.sparse));
  const auto width = half ? d.n : d.n * d.m / (128 * r.cta_group);
  return (d.d.lane == 0 || (half && d.d.lane == 16)) && d.d.column + width <= TmemGeometry::columns;
}

bool valid_transpose(TcKind kind, const TcSmemDescriptor& s) {
  return (kind == tf32) == (s.swizzle == 1);
}

bool packed(const TcSmemDescriptor& s) {
  return s.base % 256 == 0 && s == make_sw32(s.base);
}

// 本阶段的执行能力。合法但超出此范围的操作保留完整译码。
bool executable(const TcDecodedInstruction& d, bool early = false) {
  const auto& r = d.raw;
  const auto& i = d.idesc;
  const bool  arithmetic =
      early
           ? (i.kind == f16 || i.kind == tf32 || i.kind == f8f6f4 || i.kind == i8)
           : (i.kind == f16 && i.a_type == TcType::f16 && i.b_type == TcType::f16 &&
             i.d_type == TcType::f32 && !i.negate_a && !i.negate_b && !r.scale_input_d.value_or(0));
  return arithmetic && r.form == TcMma::mma && r.source == TcSource::ss && r.cta_group == 1 &&
         !i.transpose_a && !i.transpose_b && r.collector == TcCollector::discard &&
         std::ranges::all_of(r.disable_output_lane, [](auto bits) { return !bits; }) &&
         d.d.lane == 0 && d.d.column % 2 == 0 && packed(d.a) && packed(d.b);
}

TcDecodeError validate(TcDecodedInstruction& d) {
  const auto& r = d.raw;
  if (r.form < TcMma::mma || r.form > TcMma::ws_sp ||
      (r.source != TcSource::ss && r.source != TcSource::ts) ||
      (r.cta_group != 1 && r.cta_group != 2))
    return TcDecodeError::opcode;
  const bool ws = r.form == TcMma::ws || r.form == TcMma::ws_sp;
  const bool sp = r.form == TcMma::sp || r.form == TcMma::ws_sp;
  d.idesc       = TcInstructionDescriptor::decode(r.kind, r.idesc);
  const auto& i = d.idesc;
  d.m           = i.m;
  d.n           = i.n;
  d.k           = i.k();
  // 表 51 的 selector 为两位。图 287–290 只定义了 00/01，其他类型为 00。
  const unsigned max_selector = (r.kind == f16 || r.kind == tf32) ? 1U : 0U;
  if (i.sparse != sp || (!ws && i.max_shift) || i.selector > max_selector)
    return TcDecodeError::descriptor;
  if (!valid_shape(i, ws, r.cta_group))
    return TcDecodeError::shape;
  if (sp != r.sp_meta.has_value() ||
      (r.scale_input_d && (ws || (r.kind != f16 && r.kind != tf32) || *r.scale_input_d > 15))) {
    return TcDecodeError::operands;
  }
  if (!valid_collector(r, d.m, ws, i.block_scaled()))
    return TcDecodeError::collector;
  if (!decode_scale(d))
    return TcDecodeError::scale;
  const auto mask_count = (ws || i.block_scaled()) ? 0U : 4U * r.cta_group;
  if (r.disable_count != mask_count ||
      std::any_of(r.disable_output_lane.begin() + mask_count, r.disable_output_lane.end(),
                  [](auto x) { return x != 0; }))
    return TcDecodeError::mask;
  if (r.zero_mask) {
    if (!ws)
      return TcDecodeError::mask;
    d.zero_mask = TcZeroMaskDescriptor::decode(*r.zero_mask);
    if (d.m == 32 && d.zero_mask->shift > 16)
      return TcDecodeError::mask;
  }
  if (!decode_tmem(d, ws))
    return TcDecodeError::address;
  if (r.source == TcSource::ss)
    d.a = TcSmemDescriptor::decode(r.a);
  d.b = TcSmemDescriptor::decode(r.b);
  if ((i.transpose_a && (r.source == TcSource::ts || !valid_transpose(r.kind, d.a))) ||
      (i.transpose_b && !valid_transpose(r.kind, d.b)))
    return TcDecodeError::layout;
  if (r.kind == f16 && !sp && r.cta_group == 1 && !i.transpose_a && !i.transpose_b &&
      ((r.source == TcSource::ss && packed(d.a) && d.a.base + d.m * 32 > fp16_smem_bytes) ||
       (packed(d.b) && d.b.base + d.n * 32 > fp16_smem_bytes)))
    return TcDecodeError::address;
  return TcDecodeError::none;
}
}  // namespace

TcDecodedInstruction decode_tc_instruction(const TcInstruction& input) noexcept {
  TcDecodedInstruction d{};
  d.raw = input;
  try {
    d.error = validate(d);
    if (d.error == TcDecodeError::none) {
      d.status = executable(d) ? TcDecodeStatus::executable : TcDecodeStatus::unsupported;
    }
  } catch (const std::invalid_argument&) {
    d.error = TcDecodeError::descriptor;
  } catch (const std::out_of_range&) {
    d.error = TcDecodeError::address;
  }
  return d;
}

TcDecodedInstruction decode_tc_early12(const TcInstruction& input) noexcept {
  auto d = decode_tc_instruction(input);
  if (d.status == TcDecodeStatus::unsupported && executable(d, true)) {
    if (d.a.base + d.m * 32 > fp16_smem_bytes || d.b.base + d.n * 32 > fp16_smem_bytes) {
      d.error  = TcDecodeError::address;
      d.status = TcDecodeStatus::illegal;
    } else {
      d.status = TcDecodeStatus::executable;
    }
  }
  return d;
}

static TcDecodedInstruction decode_mx(const TcInstruction& raw, unsigned max_groups,
                                      bool allow_ue4 = false) noexcept {
  auto d = decode_tc_early12(raw);
  const bool one = raw.kind == TcKind::mxf8f6f4 && d.k == 32 && d.scale_vectors == 1;
  const bool two = max_groups >= 2 && (raw.kind == TcKind::mxf4 || raw.kind == TcKind::mxf4nvf4) &&
                   d.k == 64 && d.scale_vectors == 2;
  const bool four = max_groups == 4 && raw.kind == TcKind::mxf4nvf4 &&
                    d.k == 64 && d.scale_vectors == 4;
  if (d.status != TcDecodeStatus::unsupported || !(one || two || four) ||
      raw.cta_group != 1 || raw.form != TcMma::mma || raw.source != TcSource::ss ||
      d.m != 128 || (d.idesc.scale_type != TcScaleType::ue8m0 &&
                     !(allow_ue4 && four && d.idesc.scale_type == TcScaleType::ue4m3)) ||
      d.idesc.transpose_a || d.idesc.transpose_b || raw.collector != TcCollector::discard ||
      d.d.lane || d.d.column % 2 || !packed(d.a) || !packed(d.b))
    return d;
  if (d.a.base + 32 * d.m > fp16_smem_bytes || d.b.base + 32 * d.n > fp16_smem_bytes ||
      d.scale_a->column + 4 > TmemGeometry::columns ||
      d.scale_b->column + (d.n + 31) / 32 > TmemGeometry::columns) {
    d.status = TcDecodeStatus::illegal;
    d.error = TcDecodeError::address;
  } else {
    d.status = TcDecodeStatus::executable;
  }
  return d;
}

TcDecodedInstruction decode_tc_mx32(const TcInstruction& raw) noexcept {
  return decode_mx(raw, 1);
}
TcDecodedInstruction decode_tc_mx64(const TcInstruction& raw) noexcept {
  return decode_mx(raw, 2);
}
TcDecodedInstruction decode_tc_r78(const TcInstruction& raw) noexcept {
  return decode_mx(raw, 4);
}

TcDecodedInstruction decode_tc_ue4(const TcInstruction& raw) noexcept {
  return decode_mx(raw, 4, true);
}

TcInstruction make_fp16_ss(std::size_t m, std::size_t n, std::size_t a_base, std::size_t b_base,
                           TmemAddress d, bool enable_input_d) {
  TcInstruction raw{};
  raw.idesc          = TcInstructionDescriptor{.m = m, .n = n}.encode();
  raw.a              = make_sw32(a_base).encode();
  raw.b              = make_sw32(b_base).encode();
  raw.d              = d.encode();
  raw.enable_input_d = enable_input_d;
  if (decode_tc_instruction(raw).status != TcDecodeStatus::executable) {
    throw std::invalid_argument("not executable as packed K-major FP16 SS");
  }
  return raw;
}
}  // namespace tcmodel
