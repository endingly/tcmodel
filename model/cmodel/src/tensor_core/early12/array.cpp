#include "array.hpp"
#include <bit>
#include <tcmodel/fmodel/tensor_core/dp16/tc_dot.hpp>
#include "../scale_feed/scale_feed.hpp"

namespace tcmodel::resident {
namespace {
using U = __uint128_t;
using enum TcType;
// 解码后的有限数整数尾数以 2^(E-d) 为单位，E 是钳至 1 的指数域。
int offset(TcType type) {
  switch (type) {
    case f16:
      return 25;
    case bf16:
      return 134;
    case tf32:
      return 137;
    case e4m3:
      return 10;
    case e5m2:
      return 17;
    case e2m3:
      return 4;
    case e3m2:
      return 5;
    case e2m1:
      return 2;
    case u8:
    case s8:
      return 0;
    default:
      throw std::logic_error("不支持的输入格式");
  }
}

DecodedFloat element(const Vector& v, TcType type, unsigned i, unsigned k) {
  if (k == 64)
    return decode_tc_float(type, (v[i / 4] >> (4 * (i % 4))) & 15u);
  if (k == 8)
    return decode_tc_float(type, v[2 * i] | (std::uint32_t{v[2 * i + 1]} << 16));
  if (k == 16)
    return decode_tc_float(type, v[i]);
  const unsigned bits = (v[i / 2] >> (8 * (i % 2))) & 255u;
  if (type == s8 || type == u8) {
    const bool neg = type == s8 && bits >= 128;
    return {bits, 8, neg, bits ? FloatClass::normal : FloatClass::zero, neg ? 256 - bits : bits, 0};
  }
  return decode_tc_float(type, bits);
}

// 返回两行部分积，不在 S1 先做全宽 CPA。这里只模拟分块和值，不模拟每一根选择线。
std::pair<unsigned, unsigned> multiply_rows(unsigned x, unsigned y, unsigned width) {
  unsigned sum = 0, carry = 0;
  for (unsigned i = 0; i < width; i += 4)
    for (unsigned j = 0; j < width; j += 4) {
      const auto pp   = (((x >> i) & 15) * ((y >> j) & 15)) << (i + j);
      const auto pair = sum ^ carry;
      carry           = ((sum & carry) | (pair & pp)) << 1;
      sum             = pair ^ pp;
    }
  return {sum, carry};
}

template <std::size_t count>
auto layer(const std::array<U, count>& in) {
  std::array<U, count - count / 3> out;
  unsigned                         i = 0, j = 0;
  for (; i + 2 < count; i += 3) {
    const U x = in[i], y = in[i + 1], z = in[i + 2];
    out[j++] = x ^ y ^ z;
    out[j++] = (((x & y) | ((x ^ y) & z)) << 1) & ((U{1} << 85) - 1);
  }
  for (; i < count; ++i)
    out[j++] = in[i];
  return out;
}

template <unsigned levels, std::size_t N>
auto compress(const std::array<U, N>& in) {
  if constexpr (levels == 1)
    return layer(in);
  else
    return compress<levels - 1>(layer(in));
}

unsigned highest(U x) {
  const auto high = static_cast<std::uint64_t>(x >> 64);
  return high ? 127u - std::countl_zero(high)
              : 63u - std::countl_zero(static_cast<std::uint64_t>(x));
}
U jam(U x, unsigned shift) {
  if (shift >= 87)
    return x != 0;
  return (x >> shift) | ((x & ((U{1} << shift) - 1)) != 0);
}
U rne(U x, unsigned shift) {
  const auto half = U{1} << (shift - 1);
  return (x + half - 1 + ((x >> shift) & 1)) >> shift;
}
}

Early12Array::Product Early12Array::multiply(const Elements& left, const Elements& right,
                                             TcArithmetic m) {
  Product   out{};
  const int bias = offset(m.a) + offset(m.b);
  for (unsigned j = 0; j < m.k; ++j) {
    const auto& x    = left[j];
    const auto& y    = right[j];
    const bool  sign = (x.sign != y.sign) != (m.negate_a != m.negate_b);
    const bool  zero = x.classification == FloatClass::zero || y.classification == FloatClass::zero;
    const bool  inf =
        x.classification == FloatClass::infinity || y.classification == FloatClass::infinity;
    const bool nan =
        x.classification == FloatClass::nan || y.classification == FloatClass::nan || (zero && inf);
    out.flags.nan |= nan;
    out.flags.pos |= inf && !sign;
    out.flags.neg |= inf && sign;
    out.flags.negative_zero &= sign && zero;
    const auto [u, v] = multiply_rows(x.significand, y.significand,
                                      m.k == 64    ? 2
                                      : m.k != 32  ? 11
                                      : m.d == s32 ? 8
                                                   : 4);
    out.terms[j]      = {u, v, (u | v) ? static_cast<unsigned>(x.exponent + y.exponent + bias) : 0,
                         sign};
  }
  return out;
}

Early12Array::Fine Early12Array::fine_shift(const Product& in, TcArithmetic m) {
  Fine out{};
  out.flags = in.flags;
#ifdef TCMODEL_TC_MX64
  if (m.k == 64) {
    const unsigned length = 64 / m.scale_groups;
    if (m.scale_type == TcScaleType::ue8m0)
      for (unsigned g = 0; g < m.scale_groups; ++g)
        out.block_sums[g] = ((in.scale_a >> (8 * g)) & 255) + ((in.scale_b >> (8 * g)) & 255);
    for (unsigned j = 0; j < 64; ++j) {
      const auto&    t   = in.terms[j];
      const unsigned mag = (t.u + t.v) << (t.e ? t.e - 2 : 0);
      // 按块长分槽。block16 用 0/16/32/48 列，block32 用 0/32 列。
      const unsigned word = t.negative ? 255 - mag : 256 + mag;
      out.aligned[j % length] |= U{word} << (j / length * length);
      out.neg_counts[j / 16] += t.negative;
    }
    return out;
  }
#endif
  out.scale_sum        = in.scale_a + in.scale_b;  // 仅单块路线使用。
  const bool     fixed = m.k == 32 || (m.a == f16 && m.b == f16);
  const unsigned start = m.k == 32 ? 48 : m.k == 8 ? 44 : (m.a == bf16 && m.b == bf16) ? 49 : 46;
  out.top              = fixed ? 3 : 0;
  for (unsigned j = 0; j < m.k; ++j) {
    const auto& t   = in.terms[j];
    out.bins[j]     = t.e >> 4;
    out.negative[j] = t.negative;
    out.aligned[j]  = U{t.u + t.v} << (start + (t.e & 15));
    if (!fixed)
      out.top = std::max(out.top, out.bins[j]);
  }
  out.base = static_cast<int>(16 * out.top) - static_cast<int>(start) - offset(m.a) - offset(m.b);
  return out;
}

Early12Array::Rows<16> Early12Array::align(const Fine& in, TcArithmetic mode) {
  const auto        k = mode.k;
  std::array<U, 36> rows{};
#ifdef TCMODEL_TC_MX64
  if (k == 64) {
    std::copy(in.aligned.begin(), in.aligned.end(), rows.begin());
    const unsigned groups_per_slot = 4 / mode.scale_groups;
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned start = (i / groups_per_slot) * 16 * groups_per_slot;
      rows[32 + i % groups_per_slot] |= U{4096 + in.neg_counts[i]} << start;
    }
    return {compress<2>(rows), 0, in.flags};
  }
#endif
  for (unsigned j = 0; j < k; ++j) {
    check(in.top >= in.bins[j], "指数档越界");
    const auto distance = 16 * (in.top - in.bins[j]);
    const U    word     = distance >= 85 ? 0 : in.aligned[j] >> distance;
    rows[j]             = in.negative[j] ? mask ^ word : word;
    rows[32 + j / 8] += in.negative[j];
  }
  // S3：有效修正范围为 [-254,254]。不能将 0 当作浮点零。
  return {compress<2>(rows), in.base, in.flags, static_cast<int>(in.scale_sum) - 254};
}

Early12Array::Tail Early12Array::unpack(const Rows<1>& in, const Control& ctl, Fp32Bits raw) {
  Tail       t;
  const auto m = ctl.mode;
  const auto x = m.k == 64 ? U{0} : in.words[0];
  t.flags      = in.flags;
  t.sign       = (x >> 84) != 0;
  t.root       = t.sign ? (-x & mask) : x;
  if (m.d == s32) {
    t.integer = static_cast<std::int64_t>(t.root) * (t.sign ? -1 : 1);
    t.c       = ctl.load ? raw : 0;
    return t;
  }
  if (t.root) {
    const auto bit = highest(t.root);
    t.exponent     = in.base + static_cast<int>(bit);
    t.root_shift   = 84 - bit;
  } else
    t.sign = in.flags.negative_zero;
  t.c_sign = true;  // 覆盖时用 -0 作为加法单位
  if (ctl.load) {
    const auto c = m.d == f16 ? decode_fp16(static_cast<Fp16Bits>(raw)) : decode_fp32(raw);
    t.c_sign     = c.sign;
    t.flags.nan |= c.classification == FloatClass::nan;
    t.flags.pos |= c.classification == FloatClass::infinity && !c.sign;
    t.flags.neg |= c.classification == FloatClass::infinity && c.sign;
    t.c  = c.significand;
    t.ec = std::max(1, static_cast<int>(m.d == f16 ? (raw >> 10) & 31 : (raw >> 23) & 255));
  }
  return t;
}

void Early12Array::accumulate(Tail& t, unsigned stage, TcArithmetic m) {
  if (m.d == s32) {
    if (stage == 8) {
      t.integer += std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(t.c));
      if (m.saturate)
        t.integer = std::clamp<std::int64_t>(t.integer, INT32_MIN, INT32_MAX);
    }
    return;
  }
  const int bias = m.d == f16 ? 15 : 127;
  switch (stage) {
    case 7:
      t.root <<= t.root_shift;
      if (m.a == f16 && m.b == f16 && m.d == f32 && !m.shift) {
        t.root = rne(t.root, 57) << 57;  // 原 1/8/27 根
        if (t.root >> 85) {
          ++t.exponent;
          t.root >>= 1;
        }
      }
      t.ec -= static_cast<int>(m.shift);
      break;
    case 8: {
      const int er = t.root ? t.exponent + bias : 1;
      t.exponent   = std::max({1, er, t.ec});
      t.root_shift = static_cast<unsigned>(t.exponent - er);
      t.c_shift    = static_cast<unsigned>(t.exponent - t.ec);
      break;
    }
    case 9:
      t.root = jam(t.root << 2, t.root_shift);
      t.c    = jam(t.c << (m.d == f16 ? 76 : 63), t.c_shift);
      break;
    case 10:
      if (t.sign == t.c_sign)
        t.root += t.c;
      else if (t.root > t.c)
        t.root -= t.c;
      else {
        t.root = t.c - t.root;
        t.sign = t.root && t.c_sign;
      }
      break;
    case 11:
      if (t.root) {
        const auto shift = std::min(87 - highest(t.root), static_cast<unsigned>(t.exponent));
        t.exponent -= static_cast<int>(shift);
        t.root <<= shift & ~31u;
        t.root_shift = shift & 31;
      }
      break;
  }
}

Fp32Bits Early12Array::finish(const Tail& t, TcArithmetic m) {
  if (m.d == s32)
    return static_cast<Fp32Bits>(t.integer);
  const unsigned f    = m.d == f16 ? 10 : 23;
  const unsigned sign = m.d == f16 ? 0x8000 : 0x80000000;
  const unsigned inf  = m.d == f16 ? 0x7c00 : 0x7f800000;
  if (t.flags.nan || (t.flags.neg && t.flags.pos))
    return inf | (1u << (f - 1));
  if (t.flags.neg || t.flags.pos)
    return inf | (t.flags.neg ? sign : 0);
  const U code =
      t.root ? (static_cast<U>(t.exponent) << f) + rne(t.root << t.root_shift, 87 - f) : 0;
  return (t.sign ? sign : 0) | static_cast<unsigned>(std::min<U>(code, inf));
}

void Early12Array::reserve(unsigned batch, TcArithmetic mode, bool load, const Vector* left,
                           const Vector* right) {
  // 直接驱动 SM 也必须在 S0 按 K 索引固定宽度的元素槽之前检查形状。
  check((mode.k == 8 || mode.k == 16 || mode.k == 32 ||
         (mode.k == 64 && max_k == 64 && mode.a == e2m1 && mode.b == e2m1 && mode.d == f32 &&
          (mode.kind == TcKind::mxf4 || mode.kind == TcKind::mxf4nvf4))) &&
            mode.shift <= 15,
        "非法的 early12 K 或 D 移位");
  bool groups_ok = mode.scale_groups == (mode.scaled() ? mode.k / 32 : 0);
#ifdef TCMODEL_TC_R78
  groups_ok |= mode.k == 64 && mode.kind == TcKind::mxf4nvf4 && mode.scale_groups == 4;
#endif
  bool type_ok = mode.scale_type == (mode.scaled() ? TcScaleType::ue8m0 : TcScaleType::none);
#ifdef TCMODEL_TC_UE4
  type_ok |= mode.scale_groups == 4 && mode.scale_type == TcScaleType::ue4m3;
#endif
  check(groups_ok && type_ok && (!mode.scaled() || !mode.shift), "尺度类型、组数或旧 D 移位错误");
  check(!booked, "预约锁存器被覆盖");
  booked = Control{batch, mode, load};
  head   = left != nullptr;
  if (head)
    std::copy_n(left, 4, raw_a.begin());
  std::copy_n(right, 2, raw_b.begin());
}

void Early12Array::accept_c(unsigned batch, unsigned lane, Fp32Bits value) {
  check(tokens[5] && tokens[5]->batch == batch && tokens[5]->load && lane < lanes &&
            !(received & (1u << lane)),
        "C 与 S5 不匹配");
  returned[lane] = value;
  received |= 1u << lane;
}

void Early12Array::advance(const TcIssueAction& action, const Line* check_c, Line* d,
                           const ScalePayload* factors, unsigned pipe) {
  check(bool(factors) == bool(tokens[0] && tokens[0]->mode.scaled()), "S1 尺度有效位不匹配");
  if (factors)
    check(factors->batch == tokens[0]->batch && factors->groups == tokens[0]->mode.scale_groups &&
              factors->type == tokens[0]->mode.scale_type && pipe < 8,
          "S1 尺度标签或格式不匹配");
  check(bool(d) == tokens[11].has_value(), "D 有效位错误");
  check(bool(check_c) == bool(tokens[6] && tokens[6]->load), "C 根会合错误");
  check(received == (tokens[5] && tokens[5]->load ? 255u : 0u), "C 未按 F+5 到齐");
  for (unsigned stage = latency; stage > 0; --stage) {
    const auto& token = tokens[stage - 1];
    const auto  id    = action.stages[stage - 1];
    check(bool(token) == bool(id) && (!id || token->batch == *id), "流水票据不同步");
    if (stage < latency)
      tokens[stage] = token;
    if (!token)
      continue;
    const auto m = token->mode;
    for (unsigned i = 0; i < lanes; ++i) {
#ifdef TCMODEL_TC_UE4
      if (m.scale_type == TcScaleType::ue4m3 && stage >= 2 && stage <= 5)
        rank[i].ue4.prepare(stage, s1[i]);
#endif
      switch (stage) {
        case 1:
          s1[i] = multiply(a[i / 2], b[i % 2], m);
          if (factors) {
            auto& v            = s1[i];
            v.scale_a          = factors->a[4 * pipe + i / 2];
            v.scale_b          = factors->b[i % 2];
            const unsigned nan = m.scale_type == TcScaleType::ue4m3 ? 127 : 255;
            for (unsigned g = 0; g < factors->groups; ++g)
              v.flags.nan |=
                  ((v.scale_a >> (8 * g)) & 255) == nan || ((v.scale_b >> (8 * g)) & 255) == nan;
          }
          break;
        case 2:
          s2[i] = fine_shift(s1[i], m);
          break;
        case 3:
          s3[i] = align(s2[i], m);
#ifdef TCMODEL_TC_R78
          if (m.scale_groups == 4 && m.scale_type == TcScaleType::ue8m0)
            rank[i].order(s2[i]);
#endif
#ifdef TCMODEL_TC_MX64
          if (m.scale_groups == 2) {
            const int x = static_cast<int>(s2[i].block_sums[0]) - 256;
            const int y = static_cast<int>(s2[i].block_sums[1]) - 256;
            order3[i]   = {std::max(x, y), std::min(x, y), static_cast<unsigned>(std::abs(x - y)),
                           x < y};
          }
#endif
          break;
        case 4: {
#ifdef TCMODEL_TC_R78
          if (m.scale_groups == 4 && m.scale_type == TcScaleType::ue8m0)
            rank[i].candidates();
#endif
#ifdef TCMODEL_TC_MX64
          if (m.scale_groups == 2)
            order4[i] = order3[i];
#endif
          const auto& r = s3[i];
          s4[i]         = {compress<6>(r.words), r.base + r.correction, r.flags};
          break;
        }
        case 5: {
#ifdef TCMODEL_TC_R78
          if (m.scale_groups == 4 && m.scale_type == TcScaleType::ue8m0)
            rank[i].prefix();
#endif
#ifdef TCMODEL_TC_MX64
          if (m.scale_groups == 2)
            order5[i] = order4[i];
#endif
          const auto& r = s4[i];
          s5[i]         = {{(r.words[0] + r.words[1]) & mask}, r.base, r.flags};
          break;
        }
        case 6:
          witness[i] = returned[i];
          tail[0][i] = unpack(s5[i], *token, returned[i]);
#ifdef TCMODEL_TC_R78
          if (m.scale_groups == 4 && m.scale_type == TcScaleType::ue8m0)
            rank[i].insert(s5[i], tail[0][i]);
#ifdef TCMODEL_TC_UE4
          if (m.scale_type == TcScaleType::ue4m3)
            rank[i].ue4.insert(s5[i], tail[0][i]);
#endif
#endif
#ifdef TCMODEL_TC_MX64
          if (m.scale_groups == 2)
            dual6[i] = prepare_pair(s5[i], order5[i], tail[0][i]);
#endif
          break;
        case 12:
          (*d)[i] = finish(tail[5][i], m);
          break;
        default:
          if (stage == 7 && check_c)
            check(witness[i] == (*check_c)[i], "C2 与提前解码值不同");
          auto& t = tail[stage - 6][i];
          t       = tail[stage - 7][i];
#ifdef TCMODEL_TC_R78
          if (m.scale_groups == 4) {
#ifdef TCMODEL_TC_UE4
            if (stage == 7 && m.scale_type == TcScaleType::ue4m3) {
              rank[i].ue4.align(rank[i].s7, t);
              break;
            }
#endif
            rank[i].advance(stage, t);
            break;
          }
#endif
#ifdef TCMODEL_TC_MX64
          if (stage == 7 && m.scale_groups == 2) {
            merge_pair(dual6[i], t);
            break;
          }
#endif
          accumulate(t, stage, m);
      }
    }
  }
  received = 0;
  check(bool(booked) == action.fire && (!booked || booked->batch == action.before.issued),
        "发射缺少预约");
  tokens[0] = booked;
  if (booked) {
    const auto m = booked->mode;
    for (unsigned j = 0; j < m.k; ++j) {
      if (head)
        for (unsigned i = 0; i < 4; ++i)
          a[i][j] = element(raw_a[i], m.a, j, m.k);
      for (unsigned i = 0; i < 2; ++i)
        b[i][j] = element(raw_b[i], m.b, j, m.k);
    }
    booked.reset();
  }
}
}
