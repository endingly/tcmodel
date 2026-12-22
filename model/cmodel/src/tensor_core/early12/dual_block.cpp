#include "array.hpp"

namespace tcmodel::resident {
// S5 是有偏无符号槽，只有最终 CPA 后才能按补码解释各自的低 14 位。
Early12Array::Dual Early12Array::prepare_pair(const Rows<1>& in, Order order, Tail& t) {
  const auto slots = in.words[0];
  check(!(slots & ~((U{0xffff} << 32) | 0xffff)), "双块进位越界");
  auto decode = [&](unsigned shift) {
    const auto v = static_cast<unsigned>((slots >> shift) & 65535);
    check(v >= 16384 - 4608 && v <= 16384 + 4608, "双块偏置或范围错误");
    const int bits = static_cast<int>(v & 16383);
    return bits >= 8192 ? bits - 16384 : bits;
  };
  const int      x = decode(order.swap ? 32 : 0), y = decode(order.swap ? 0 : 32);
  const unsigned low = static_cast<unsigned>(std::abs(y));
  const bool     far = order.gap > 63;
  // 参考列 76 对应 h+13。未规格化合并，保留低块原值以处理 C 抵消。
  t.exponent  = order.high + 13;
  const int q = order.high + 150 - t.ec;
  // S6 完成比较副本的 0..7 位细移，S7 只需完成整 8 位的粗移。
  const unsigned partial = static_cast<unsigned>(std::abs(x))
                           << (static_cast<unsigned>(q + 12) & 7);
  return {static_cast<U>(std::abs(x)) << 63,
          far ? U{low != 0} : U{low} << (63 - order.gap),
          low,
          partial,
          order.low,
          q,
          x < 0,
          y < 0,
          far};
}

void Early12Array::merge_pair(const Dual& v, Tail& t) {
  const int q = v.compare_shift;
  // C 的单位是 2^(ec-150)。完整比较，不得只比较截断后的 24 位。
  const bool cancel = v.far && v.high && v.saved && t.c && v.high_sign != t.c_sign && q >= -12 &&
                      q <= 23 && (U{v.compare_low} << ((q + 12) & ~7)) == (t.c << 12);
  U mag;
  if (!v.high || cancel) {
    mag        = U{v.saved} << 63;
    t.sign     = v.low_sign;
    t.exponent = v.low_base + 13;
    if (cancel) {
      t.c      = 0;
      t.ec     = 0;
      t.c_sign = true;
    }
  } else if (v.high_sign == v.low_sign) {
    mag    = v.high + v.low;
    t.sign = v.high_sign;
  } else if (v.high >= v.low) {
    mag    = v.high - v.low;
    t.sign = v.high_sign;
  } else {
    mag    = v.low - v.high;
    t.sign = v.low_sign;
  }
  check(!(mag >> 77), "双块合并溢出");
  t.root = mag << 8;
  if (!mag)
    t.sign = t.flags.negative_zero;
}
}
