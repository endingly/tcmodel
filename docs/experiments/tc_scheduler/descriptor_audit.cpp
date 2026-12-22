#include <bitset>
#include <cassert>
#include <iostream>
#include <tcmodel/fmodel/tc_frontend/decoder/tc_decoder.hpp>
using namespace tcmodel;
constexpr unsigned base[]  = {0x10, 0x910, 0x1190, 0x428, 0x800000, 0x800480, 0x480};
constexpr unsigned dense[] = {16, 8, 32, 32, 32, 64, 64};
constexpr uint64_t sw      = 0xc000401000010000ULL;
TcInstruction build(int k = 0, int f = 0, int s = 0, int g = 1, int m = 128, int n = 64) {
  TcInstruction r;
  r.kind      = TcKind(k);
  r.form      = TcMma(f);
  r.source    = TcSource(s);
  r.cta_group = g;
  r.idesc     = base[k] | (unsigned(m / 16) << 24) | (unsigned(n / 8) << 17) | ((f & 1) << 2);
  r.a         = s ? 0 : sw;
  r.b         = sw + 0x100;
  if (f & 1)
    r.sp_meta = 0;
  r.disable_count = k >= 4 || f >= 2 ? 0 : 4 * g;
  if (k >= 4)
    r.scale_a = r.scale_b = 0;
  if (k == 6)
    r.scale = TcScale::x4;
  return r;
}
long tests, good, run;
void check(TcInstruction r, bool legal, bool exec = false) {
  ++tests;
  auto d = decode_tc_instruction(r);
  assert(d.raw == r);
  assert((d.error == TcDecodeError::none) == (d.status != TcDecodeStatus::illegal));
  if (legal != (d.status != TcDecodeStatus::illegal) ||
      exec != (d.status == TcDecodeStatus::executable)) {
    std::cout << "error " << tests << " " << int(r.kind) << " f" << int(r.form) << " g"
              << r.cta_group << " " << std::hex << r.idesc << std::dec << " expected " << legal
              << " " << exec << " got " << int(d.status) << " err " << int(d.error) << std::endl;
    abort();
  }
  if (legal) {
    ++good;
    assert(d.idesc.encode() == r.idesc);
    assert(d.k == dense[int(r.kind)] * (1 + (int(r.form) & 1)));
  }
  if (exec)
    ++run;
}
void mark(const char* name) {
  std::cout << name << " tests " << tests << " legal " << good << " exec " << run << std::endl;
  tests = good = run = 0;
}
int main() {
  for (int k = 0; k < 7; k++)
    for (int f = 0; f < 4; f++)
      for (int s = 0; s < 2; s++)
        for (int g : {1, 2})
          for (int m = 0; m <= 272; m += 16)
            for (int n = 0; n <= 264; n += 8) {
              bool ok = (n > 0 && n <= 256 && n % (8 * g) == 0);
              if (f >= 2)
                ok &= k < 4 && g == 1 && (m == 32 || m == 64 || m == 128) &&
                      (n == 64 || n == 128 || (n == 256 && f == 2));
              else if (k >= 4)
                ok &= g == 1 ? m == 128 : (m == 256 || (!(f & 1) && m == 128));
              else
                ok &= (g == 1 ? (m == 64 || m == 128) : (m == 128 || m == 256)) &&
                      (k != 3 || (g == 1 ? (n <= 32 || n % 16 == 0) : n % 32 == 0));
              check(build(k, f, s, g, m, n), ok, ok && k == 0 && f == 0 && s == 0 && g == 1);
            }
  mark("shape");
  for (int k = 0; k < 7; k++)
    for (unsigned a = 0; a < 8; a++)
      for (unsigned b = 0; b < 8; b++)
        for (unsigned d = 0; d < 4; d++)
          for (unsigned sat = 0; sat < 2; sat++)
            for (unsigned neg = 0; neg < 4; neg++) {
              auto r = build(k);
              r.idesc =
                  (r.idesc & ~0x7fb8u) | (a << 7) | (b << 10) | (d << 4) | (sat << 3) | (neg << 13);
              unsigned allow[] = {3, 4, 59, 3, 59, 2, 2};
              bool     ok      = (allow[k] >> a & 1) && (allow[k] >> b & 1);
              if (k != 3 && sat)
                ok = false;
              if (k == 3 && neg)
                ok = false;
              ok &= (k == 0   ? d == 1 || (!d && !a && !b)
                     : k == 1 ? d == 1
                     : k == 2 ? d <= 1
                     : k == 3 ? d == 2
                     : k == 4 ? true
                     : k == 5 ? (d % 2 == 0)
                              : !d);
              check(r, ok, ok && !k && !a && !b && d == 1 && !neg);
            }
  mark("types");
  for (int k = 4; k < 7; k++)
    for (int sp : {0, 1})
      for (unsigned a = 0; a < 4; a++)
        for (unsigned b = 0; b < 4; b++)
          for (unsigned t = 0; t < 2; t++)
            for (int v = 0; v < 6; v++) {
              auto r   = build(k, sp);
              r.scale  = TcScale(v);
              r.idesc  = (r.idesc & ~0x800000u) | (a << 29) | (b << 4) | (t << 23);
              bool one = v == 0 || v == 1 || v == 5, two = v == 2 || v == 5,
                   four = v == 3 || v == 4;
              bool ok   = k == 4 ? t && one
                                 : !((a | b) & 1) && ((t && (two || (k == 5 && !v))) ||
                                                    (k == 6 && four && !a && !b));
              check(r, ok);
            }
  mark("scale");
  for (int k = 0; k < 7; k++)
    for (int f = 0; f < (k < 4 ? 4 : 2); f++) {
      for (int a = 0; a < 4; a++) {
        auto r = build(k, f);
        r.idesc |= a;
        check(r, !a || ((f & 1) && k < 2 && a == 1), !k && !f && !a);
      }
      for (int sh = 0; sh <= 16; sh++) {
        auto r          = build(k, f);
        r.scale_input_d = sh;
        check(r, k < 2 && f < 2 && sh < 16, !k && !f && !sh);
      }
      for (int s : {0, 1})
        for (int m : {64, 128})
          for (int coll = 0; coll < 4; coll++)
            for (int ix = 0; ix < 5; ix++)
              for (bool ash : {false, true}) {
                auto r            = build(k, f, s, 1, m);
                r.collector       = TcCollector(coll);
                r.collector_index = ix;
                r.ashift          = ash;
                bool ok           = (k < 4 || m == 128) && (f >= 2 ? ix < 4 : !ix) &&
                          (!ash || (s && k < 4 && f < 2 && m == 128 && (coll == 0 || coll == 3)));
                check(r, ok, ok && !k && !f && !s && !coll);
              }
      for (int cnt = 0; cnt <= 9; cnt++)
        for (int idx = 0; idx <= 8; idx++) {
          auto r          = build(k, f);
          int  expected   = r.disable_count;
          r.disable_count = cnt;
          if (idx < 8)
            r.disable_output_lane[idx] = 1;
          bool ok = cnt == expected && (idx == 8 || idx < cnt);
          check(r, ok, ok && !k && !f && idx == 8);
        }
      for (int g : {1, 2})
        for (int n : {8, 16, 32})
          for (int s : {0, 1})
            for (int tr = 0; tr < 4; tr++)
              for (int swz = 0; swz <= 7; swz++) {
                auto r = build(k, f, s, g, 128 * g, f >= 2 ? 64 : n);
                r.idesc |= tr << 15;
                if (!s)
                  r.a = (r.a & ~(7ull << 61)) | (uint64_t(swz) << 61);
                r.b     = (r.b & ~(7ull << 61)) | (uint64_t(swz) << 61);
                bool ok = swz != 3 && swz != 5 && swz != 7;
                if (f >= 2)
                  ok &= g == 1;
                else
                  ok &= n % ((k == 3 && g == 2 ? 16 : 8) * g) == 0;
                if (tr)
                  ok &= k <= 4 && (k == 1) == (swz == 1) && !(s && (tr & 1));
                if ((tr & 2) && k >= 2 && f < 2)
                  ok &= n % (16 * g) == 0;
                check(r, ok, ok && !k && !s && !f && g == 1 && !tr && swz == 6);
              }
    }
  mark("modifiers");
  for (int m : {32, 64, 128})
    for (int sh = 0; sh < 64; sh++)
      for (int b : {0, 36, 37, 38, 62, 63}) {
        auto r      = build(0, 2, 0, 1, m);
        r.zero_mask = (uint64_t(sh) << 56) | (1ull << b);
        check(r, !b && sh <= (m == 32 ? 16 : 32));
      }
  for (int k = 0; k < 7; k++)
    for (int b = 0; b <= 31; b++) {
      bool bad = k < 4 ? b == 6 || b == 23 || b == 29
                       : b == 0 || b == 1 || b == 3 || b == 6 || b == 24 || b == 25 || b == 26 ||
                             b == 31 || (k > 4 && b == 12);
      if (bad) {
        auto r = build(k);
        r.idesc |= 1u << b;
        check(r, false);
      }
    }
  for (int side = 0; side < 2; side++)
    for (int b : {14, 15, 30, 31, 46, 47, 48, 52, 53, 54, 55, 56, 57, 58, 59, 60}) {
      auto r = build();
      (side ? r.a : r.b) ^= 1ull << b;
      check(r, false);
    }
  mark("reserved_and_shift");
  for (int g : {1, 2})
    for (int f = 0; f < 4; f++)
      for (int m : {32, 64, 128, 256}) {
        bool ws = f >= 2;
        if (ws ? g == 2 || m == 256 : m != 64 * g && m != 128 * g)
          continue;
        bool h = !ws && (m == 64 || (m == 128 && g == 2 && f));
        int  w = h ? 64 : 64 * m / 128 / g;
        for (int lane : {0, 1, 16, 32, 128})
          for (int delta : {-1, 0, 1})
            for (int a : {504, 505})
              for (int same : {0, 1}) {
                auto r = build(0, f, 1, g, m);
                r.d    = (lane << 16) | (512 - w + delta);
                r.a    = (same ? lane : 1) << 16 | a;
                if (f & 1)
                  r.sp_meta = lane << 16;
                check(r, (lane == 0 || (lane == 16 && h)) && delta <= 0 && a == 504 && same);
              }
      }
  for (int m : {64, 128})
    for (int n = 8; n <= 256; n += 8)
      for (int aa : {-1, 0, 1})
        for (int bb : {-1, 0, 1})
          for (int c : {-1, 0, 1}) {
            auto r = build(0, 0, 0, 1, m, n);
            r.a    = sw + 16384 - 2 * m + 16 * aa;
            r.b    = sw + 16384 - 2 * n + 16 * bb;
            r.d    = 512 - n + c;
            check(r, aa <= 0 && bb <= 0 && c <= 0, aa <= 0 && bb <= 0 && !c);
          }
  mark("address");
  std::bitset<131072> used;
  for (unsigned r = 0; r < 8192; r++)
    for (unsigned k = 0; k < 16; k++) {
      auto a = fp16_sw32_address(TcSmemDescriptor::decode(sw), r, k);
      assert(a == r * 32 + 2 * ((k + (r % 8 >= 4 ? 8 : 0)) % 16) && !used[a / 2]);
      used[a / 2] = 1;
    }
  assert(used.all());
  std::cout << "SW32 " << used.count() << std::endl;
}
