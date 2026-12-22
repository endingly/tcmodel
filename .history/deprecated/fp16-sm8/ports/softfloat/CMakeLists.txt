cmake_minimum_required(VERSION 3.24)
project(softfloat LANGUAGES C)
include(GNUInstallDirs)

set(primitives
  f16_to_f32 f32_add f32_mul
  s_normSubnormalF16Sig s_normSubnormalF32Sig
  s_addMagsF32 s_subMagsF32 s_roundPackToF32 s_normRoundPackToF32
  s_countLeadingZeros8 s_countLeadingZeros16 s_countLeadingZeros32 s_countLeadingZeros64
  s_shiftRightJam32 s_shiftRightJam64 s_shortShiftRightJam64 softfloat_state)
set(sources)
foreach(name IN LISTS primitives)
  list(APPEND sources "source/${name}.c")
endforeach()
foreach(name softfloat_raiseFlags s_f16UIToCommonNaN s_commonNaNToF32UI s_propagateNaNF32UI)
  list(APPEND sources "source/8086-SSE/${name}.c")
endforeach()
add_library(softfloat STATIC ${sources})
target_include_directories(softfloat PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/source/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE source/8086-SSE build/Linux-x86_64-GCC)
target_compile_definitions(softfloat PRIVATE SOFTFLOAT_FAST_INT64 INLINE_LEVEL=5)
target_compile_options(softfloat PRIVATE -O2)
install(TARGETS softfloat EXPORT softfloatTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES source/include/softfloat.h source/include/softfloat_types.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT softfloatTargets NAMESPACE SoftFloat:: DESTINATION share/softfloat)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/softfloat-config.cmake"
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/softfloatTargets.cmake\")\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/softfloat-config.cmake" DESTINATION share/softfloat)
