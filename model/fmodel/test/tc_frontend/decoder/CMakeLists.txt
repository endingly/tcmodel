add_executable(tc_decoder_tests tc_decoder_tests.cpp)
target_link_libraries(tc_decoder_tests PRIVATE tcmodel::fmodel)
add_test(NAME tc_decoder COMMAND tc_decoder_tests)
