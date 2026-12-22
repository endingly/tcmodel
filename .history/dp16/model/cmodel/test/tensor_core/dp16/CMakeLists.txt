add_executable(multiplier_b multiplier_b.cpp)
target_include_directories(multiplier_b PRIVATE
  "${PROJECT_SOURCE_DIR}/src/tensor_core/dp16"
  "${PROJECT_SOURCE_DIR}/../../../../model/cmodel/src")
target_link_libraries(multiplier_b PRIVATE tcmodel::cmodel)
target_compile_options(multiplier_b PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME multiplier_b COMMAND multiplier_b
  "${PROJECT_SOURCE_DIR}/../../docs/experiments/multiplier_b/cost.csv")

add_executable(shift_probe shift_probe.cpp)
target_include_directories(shift_probe PRIVATE "${PROJECT_SOURCE_DIR}/src/tensor_core/dp16")
target_compile_features(shift_probe PRIVATE cxx_std_20)
target_compile_options(shift_probe PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME multiplier_shift COMMAND shift_probe)

add_executable(group_schedule group_schedule.cpp)
target_link_libraries(group_schedule PRIVATE tcmodel::cmodel)
target_compile_options(group_schedule PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME group_schedule COMMAND group_schedule)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME group_control_replay COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_b_control.py"
  "$<TARGET_FILE_DIR:group_schedule>" "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)

add_executable(resident_s0 resident_s0.cpp)
target_include_directories(resident_s0 PRIVATE "${PROJECT_SOURCE_DIR}/src/tensor_core/dp16")
target_compile_features(resident_s0 PRIVATE cxx_std_20)
target_compile_options(resident_s0 PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME resident_s0 COMMAND resident_s0)
add_test(NAME resident_s0_replay COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_s0_hold.py"
  "$<TARGET_FILE_DIR:group_schedule>" "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)

# 只在归档构建目录中为原 SM 入口插入只读监视器。主线编译单元不变。
set(sm_root "${PROJECT_SOURCE_DIR}/../../../../model/cmodel")
set(source "${sm_root}/src/sm/tc_sm_datapath.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
file(READ "${source}" datapath)
string(REPLACE "struct SmJob {" "struct SmJob {\n  S0Watch watch[4][8];" datapath "${datapath}")
string(REPLACE "part.pipes[l].tick(" "watch[p][l].observe(feed,p,l,a,av,bv);\n      part.pipes[l].tick("
  datapath "${datapath}")
if(NOT datapath MATCHES "observe\\(feed")
  message(FATAL_ERROR "SM fire hook changed")
endif()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/s0_monitor.cpp"
  CONTENT "#include \"s0_watch.hpp\"\n@datapath@" @ONLY)
add_executable(s0_stream "${CMAKE_CURRENT_BINARY_DIR}/s0_monitor.cpp"
  "${sm_root}/examples/tc_frontend/tc_stream_study.cpp")
target_include_directories(s0_stream PRIVATE "${PROJECT_SOURCE_DIR}/src/tensor_core/dp16"
  "${CMAKE_CURRENT_SOURCE_DIR}" "${sm_root}/src/sm")
target_link_libraries(s0_stream PRIVATE tcmodel::cmodel)
add_test(NAME s0_stream COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_SOURCE_DIR}/check_s0_stream.py" "$<TARGET_FILE:s0_stream>")

add_executable(raw_unpack raw_unpack.cpp)
target_link_libraries(raw_unpack PRIVATE tcmodel::fmodel)
target_include_directories(raw_unpack PRIVATE "${PROJECT_SOURCE_DIR}/src/tensor_core/dp16")
target_compile_options(raw_unpack PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME raw_unpack COMMAND raw_unpack)
add_test(NAME unpack_replay COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_unpack.py"
  "$<TARGET_FILE_DIR:raw_unpack>" "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)

add_executable(compact_metadata compact_metadata.cpp)
target_link_libraries(compact_metadata PRIVATE tcmodel::fmodel)
target_include_directories(compact_metadata PRIVATE "${PROJECT_SOURCE_DIR}/src/tensor_core/dp16")
target_compile_options(compact_metadata PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME compact_metadata COMMAND compact_metadata)
add_test(NAME unpack_area_replay COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_unpack_area.py"
  "$<TARGET_FILE_DIR:raw_unpack>" "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)

# Reuse the independent fmodel test vector port in this standalone experiment.
add_executable(s4_reference "${sm_root}/../fmodel/test/tensor_core/dp16/tc_dot_tests.cpp")
target_link_libraries(s4_reference PRIVATE tcmodel::fmodel)
add_test(NAME s2_s4 COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_s2_s4.py" "$<TARGET_FILE_DIR:s4_reference>")
add_test(NAME s2_s4_paths COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_s2_s4_timing.py" "$<TARGET_FILE_DIR:s4_reference>"
  "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)

add_test(NAME max_align COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_max_align.py" "$<TARGET_FILE_DIR:s4_reference>" --quick)
foreach(typ 1 3)
  add_test(NAME max_align_paths_${typ} COMMAND "${Python3_EXECUTABLE}" -B
    "${PROJECT_SOURCE_DIR}/../../scripts/study_max_timing.py" "$<TARGET_FILE_DIR:s4_reference>"
    "${CMAKE_CURRENT_BINARY_DIR}" --type ${typ} --width 85 --logic-only)
endforeach()
add_test(NAME wide_shared COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_wide_shared.py" "$<TARGET_FILE_DIR:s4_reference>"
  "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)

add_test(NAME unified_s2_s4 COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_unified.py" "$<TARGET_FILE_DIR:s4_reference>"
  "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)
add_test(NAME unified_s5 COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_unified_s5.py" "$<TARGET_FILE_DIR:s4_reference>"
  "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)

add_test(NAME unscaled_finalize COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_finalize.py" "$<TARGET_FILE_DIR:s4_reference>"
  "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)
add_test(NAME unscaled_accumulate COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_accumulate.py"
  "$<TARGET_FILE_DIR:raw_unpack>" "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)
add_test(NAME mx32_accumulate COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_mx32_timing.py"
  "$<TARGET_FILE_DIR:raw_unpack>" "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)
add_test(NAME mx64_merge COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_mx64_merge.py")
add_test(NAME mx64_accumulate COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_mx64_timing.py"
  "$<TARGET_FILE_DIR:raw_unpack>" "${CMAKE_CURRENT_BINARY_DIR}" --logic-only)

add_executable(mx4_rank mx4_rank.cpp)
target_include_directories(mx4_rank PRIVATE "${PROJECT_SOURCE_DIR}/src/tensor_core/dp16")
target_compile_features(mx4_rank PRIVATE cxx_std_20)
target_compile_options(mx4_rank PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME mx4_math COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_mx4_math.py" "$<TARGET_FILE_DIR:mx4_rank>")

# R78 remains an archived numerical/cell-graph candidate. No Liberty or OpenSTA in CTest.
add_test(NAME r78_backends COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_r78_hw.py" "$<TARGET_FILE_DIR:mx4_rank>"
  "${CMAKE_CURRENT_BINARY_DIR}" --logic-only --variants A12t B12p D13p)
add_test(NAME r78_recovery COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_r78_hw.py" "$<TARGET_FILE_DIR:mx4_rank>"
  "${CMAKE_CURRENT_BINARY_DIR}" --logic-only --variants D12n --stress)

add_executable(ue4_math ue4_math.cpp)
target_include_directories(ue4_math PRIVATE "${PROJECT_SOURCE_DIR}/src/tensor_core/dp16")
target_link_libraries(ue4_math PRIVATE tcmodel::fmodel)
target_compile_options(ue4_math PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME ue4_math COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_ue4_math.py" "$<TARGET_FILE:ue4_math>")

add_test(NAME ue4_hw COMMAND "${Python3_EXECUTABLE}" -B
  "${PROJECT_SOURCE_DIR}/../../scripts/study_ue4_hw.py" "$<TARGET_FILE_DIR:ue4_math>"
  "${CMAKE_CURRENT_BINARY_DIR}" --logic-only --stress)
