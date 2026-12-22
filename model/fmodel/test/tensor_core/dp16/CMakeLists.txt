add_executable(tc_dot_tests tc_dot_tests.cpp)
target_link_libraries(tc_dot_tests PRIVATE tcmodel::fmodel)
add_test(NAME tc_dot COMMAND tc_dot_tests)
add_test(NAME tc_dot_oracle COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/test_tc_dot.py" "$<TARGET_FILE:tc_dot_tests>")
