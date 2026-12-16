add_library(tcmodel_cmodel
  src/fp16_pipeline.cpp src/dp16.cpp src/dp_dual_row.cpp src/dp16_round.cpp
  src/mma_types.cpp src/mma_config.cpp src/banked_memory.cpp src/tensor_memory.cpp)
add_library(tcmodel::cmodel ALIAS tcmodel_cmodel)
set_property(TARGET tcmodel_cmodel PROPERTY EXPORT_NAME cmodel)
register_headers(tcmodel_cmodel cmodel PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(tcmodel_cmodel PUBLIC cxx_std_20)
set_target_properties(tcmodel_cmodel PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(tcmodel_cmodel PUBLIC tcmodel::fmodel SystemC::systemc)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(tcmodel_cmodel PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()


add_executable(fp16_study examples/fp16_study.cpp)
target_link_libraries(fp16_study PRIVATE tcmodel::cmodel)
if(BUILD_TESTING)
  add_test(NAME fp16_single COMMAND fp16_study --test)
  add_test(NAME fp16_single_baseline COMMAND fp16_study --test --baseline)
  add_executable(dp16_lza_tests test/dp16_lza_tests.cpp)
  target_link_libraries(dp16_lza_tests PRIVATE tcmodel::cmodel)
  add_test(NAME dp16_lza COMMAND dp16_lza_tests)
endif()
