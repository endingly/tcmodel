#!/usr/bin/env bash
# Arguments are the completed verify_dp16 work directory, Release build and SystemC prefix.
set -euo pipefail
work=${1:?specify verify_dp16 output}
build=${2:?specify CMake build}
systemc=${3:?specify SystemC install}
archive=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$archive/../../../.." && pwd)
obj="$work/x2_r13/obj_dir"
vroot=${VERILATOR_ROOT:-$(verilator --getenv VERILATOR_ROOT)}
c++ -std=gnu++20 -O2 -DNDEBUG -I"$obj" -I"$vroot/include" -I"$vroot/include/vltstd" \
    -I"$root/model/cmodel/src" -I"$build/include/cmodel/0" -I"$build/include/fmodel/0" \
    -isystem "$systemc/include" "$archive/cross_dp16.cpp" \
    "$obj/Vdp16__ALL.a" "$obj/verilated.o" "$obj/verilated_threads.o" \
    "$build/model/cmodel/libtcmodel_cmodel.a" "$build/libtcmodel_fmodel.a" \
    "$systemc/lib/libsystemc.a" -pthread -o "$work/cross_dp16"
"$work/cross_dp16" | tee "$work/cross_dp16.log"
