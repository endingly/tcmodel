#include <cstdio>
#include "Vlane.h"
int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vlane lane;
  for (unsigned a = 0; a < 2048; ++a)
    for (unsigned b = 0; b < 2048; ++b) {
      lane.a = a;
      lane.b = b;
      lane.eval();
      if (lane.u + lane.v != a * b || (lane.u | lane.v) >> 21 || lane.sh != 0 || lane.neg != 0)
        return 1;
    }
  for (unsigned a = 0; a < 31; ++a)
    for (unsigned b = 0; b < 31; ++b)
      for (unsigned s = 0; s < 4; ++s) {
        lane.a = (a << 10) | ((s & 1) << 15) | 1023;
        lane.b = (b << 10) | ((s >> 1) << 15) | 1023;
        lane.eval();
        if (lane.sh != a - (a != 0) + b - (b != 0) || lane.neg != ((s & 1) ^ (s >> 1)) ||
            lane.u + lane.v != (a ? 2047 : 1023) * (b ? 2047 : 1023) || (lane.u | lane.v) >> 21)
          return 2;
      }
  puts("PASS 4194304 digit pairs, 3844 sign and shift pairs");
}
