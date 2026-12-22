add_executable(tc_scale_shadow shadow.cpp)
target_link_libraries(tc_scale_shadow PRIVATE tcmodel::cmodel)
target_include_directories(tc_scale_shadow PRIVATE "${PROJECT_SOURCE_DIR}/model/cmodel/src")
target_compile_options(tc_scale_shadow PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME early12_scale_shadow COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../scripts/study_scale_shadow.py"
  "$<TARGET_FILE:tc_scale_shadow>" --quick)
