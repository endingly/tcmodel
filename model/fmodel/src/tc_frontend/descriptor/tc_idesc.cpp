#include <tcmodel/fmodel/tc_frontend/descriptor/tc_idesc.hpp>

#include <array>
#include <span>
#include <stdexcept>

namespace tcmodel {
namespace {
using enum TcKind;

void check(bool valid) {
  if (!valid) {
    throw std::invalid_argument("invalid sm_100a instruction descriptor");
  }
}

struct TypeEncoding {
  TcType   type;
  unsigned code;
};
// PTX 表 51–53 里 E2M1 在两类格式中的编码不同。
constexpr std::array<TypeEncoding, 2> half_types{{{TcType::f16, 0}, {TcType::bf16, 1}}};
constexpr std::array<TypeEncoding, 1> tensor_types{{{TcType::tf32, 2}}};
constexpr std::array<TypeEncoding, 2> byte_types{{{TcType::u8, 0}, {TcType::s8, 1}}};
constexpr std::array<TypeEncoding, 5> narrow_types{{{TcType::e4m3, 0},
                                                    {TcType::e5m2, 1},
                                                    {TcType::e2m3, 3},
                                                    {TcType::e3m2, 4},
                                                    {TcType::e2m1, 5}}};
constexpr std::array<TypeEncoding, 1> four_types{{{TcType::e2m1, 1}}};

std::span<const TypeEncoding> type_table(TcKind kind) {
  switch (kind) {
    case f16:
      return half_types;
    case tf32:
      return tensor_types;
    case f8f6f4:
    case mxf8f6f4:
      return narrow_types;
    case i8:
      return byte_types;
    case mxf4:
    case mxf4nvf4:
      return four_types;
  }
  throw std::invalid_argument("invalid MMA kind");
}

unsigned encode_type(TcKind kind, TcType value) {
  for (auto [type, code] : type_table(kind)) {
    if (type == value)
      return code;
  }
  throw std::invalid_argument("invalid multiplicand type");
}

TcType decode_type(TcKind kind, unsigned value) {
  for (auto [type, code] : type_table(kind)) {
    if (code == value)
      return type;
  }
  throw std::invalid_argument("invalid multiplicand code");
}

constexpr std::array shifts  = {0U, 8U, 16U, 32U};
constexpr std::array outputs = {TcType::f16, TcType::f32, TcType::s32};
}  // namespace

bool TcInstructionDescriptor::block_scaled() const noexcept {
  return kind == mxf8f6f4 || kind == mxf4 || kind == mxf4nvf4;
}

std::size_t TcInstructionDescriptor::k() const noexcept {
  const auto dense = kind == tf32                         ? 8U
                     : kind == f16                        ? 16U
                     : (kind == mxf4 || kind == mxf4nvf4) ? 64U
                                                          : 32U;
  return sparse ? 2U * dense : dense;
}

std::uint32_t TcInstructionDescriptor::encode() const {
  check(m && m <= 256 && !(m % (block_scaled() ? 128 : 16)));
  check(n && n <= 256 && !(n % 8));
  auto word = static_cast<std::uint32_t>(((m / 16) << 24) | ((n / 8) << 17)) |
              (encode_type(kind, a_type) << 7) | (encode_type(kind, b_type) << 10) | (sparse << 2) |
              (negate_a << 13) | (negate_b << 14) | (transpose_a << 15) | (transpose_b << 16);
  if (block_scaled()) {
    check(!selector && !saturate && !max_shift && d_type == TcType::f32);
    check(scale_type == TcScaleType::ue8m0 ||
          (kind == mxf4nvf4 && scale_type == TcScaleType::ue4m3));
    check(scale_a_id < 4 && scale_b_id < 4);
    if (kind != mxf8f6f4) {
      check(!transpose_a && !transpose_b && !((scale_a_id | scale_b_id) & 1));
    }
    return word | ((scale_type == TcScaleType::ue8m0) << 23) | (scale_a_id << 29) |
           (scale_b_id << 4);
  }

  check(!scale_a_id && !scale_b_id && scale_type == TcScaleType::none);
  check(!selector || (sparse && selector < 4));
  if (kind == i8) {
    check(!negate_a && !negate_b && d_type == TcType::s32);
  } else {
    check(!saturate && (d_type == TcType::f16 || d_type == TcType::f32));
    if (kind == f16) {
      check(d_type == TcType::f32 || (a_type == TcType::f16 && b_type == TcType::f16));
    }
    if (kind == tf32)
      check(d_type == TcType::f32);
  }
  const unsigned dtype = d_type == TcType::s32 ? 2U : d_type == TcType::f32 ? 1U : 0U;
  for (unsigned i = 0; i < shifts.size(); ++i) {
    if (max_shift == shifts[i])
      return word | selector | (saturate << 3) | (dtype << 4) | (i << 30);
  }
  throw std::invalid_argument("invalid collector shift");
}

TcInstructionDescriptor TcInstructionDescriptor::decode(TcKind kind, std::uint32_t word) {
  TcInstructionDescriptor d;
  d.kind        = kind;
  d.sparse      = word & 4;
  d.a_type      = decode_type(kind, (word >> 7) & 7);
  d.b_type      = decode_type(kind, (word >> 10) & 7);
  d.negate_a    = word & (1U << 13);
  d.negate_b    = word & (1U << 14);
  d.transpose_a = word & (1U << 15);
  d.transpose_b = word & (1U << 16);
  d.n           = ((word >> 17) & 63) * 8;
  if (d.block_scaled()) {
    d.m          = ((word >> 27) & 3) * 128;
    d.scale_a_id = (word >> 29) & 3;
    d.scale_b_id = (word >> 4) & 3;
    d.scale_type = (word >> 23) & 1 ? TcScaleType::ue8m0 : TcScaleType::ue4m3;
  } else {
    d.m              = ((word >> 24) & 31) * 16;
    d.selector       = word & 3;
    d.saturate       = word & 8;
    const auto dtype = (word >> 4) & 3;
    check(dtype < outputs.size());
    d.d_type    = outputs[dtype];
    d.max_shift = shifts[word >> 30];
  }
  // 重新编码同时拒绝保留位和后续架构专属的 K、布局和稀疏版本位。
  check(d.encode() == word);
  return d;
}
}  // namespace tcmodel
