add_executable(tc_sm_raw_tests tc_sm_raw_tests.cpp)
target_link_libraries(tc_sm_raw_tests PRIVATE tcmodel::cmodel)
add_test(NAME tc_sm_raw COMMAND tc_sm_raw_tests)
