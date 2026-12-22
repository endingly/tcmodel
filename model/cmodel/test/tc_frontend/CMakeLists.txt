add_executable(tc_frontend_tests tc_frontend_tests.cpp)
target_link_libraries(tc_frontend_tests PRIVATE tcmodel::cmodel)
add_test(NAME tc_frontend COMMAND tc_frontend_tests)
add_subdirectory(stream)
