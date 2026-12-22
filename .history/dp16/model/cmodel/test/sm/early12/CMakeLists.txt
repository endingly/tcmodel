add_executable(tc_early12_sm sm.cpp)
target_link_libraries(tc_early12_sm PRIVATE tcmodel::cmodel)
target_compile_options(tc_early12_sm PRIVATE -Wall -Wextra -Wpedantic)
set(study "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../scripts")
add_test(NAME early12_schedule COMMAND "${Python3_EXECUTABLE}"
  "${study}/replay_early12.py" "$<TARGET_FILE:tc_stream_study>")
add_test(NAME early12_numeric COMMAND "${Python3_EXECUTABLE}"
  "${study}/study_early12.py" "$<TARGET_FILE:tc_early12_sm>")
