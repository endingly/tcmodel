cmake_minimum_required(VERSION 3.24)
option(BUILD_TESTING "构建功能模型测试" ON)
option(TCMODEL_BUILD_CMODEL "构建 SystemC 周期模型" ON)
option(TCMODEL_SOFTFLOAT_TESTS "启用由 vcpkg 管理的 SoftFloat 3e 对照测试" ON)
if(TCMODEL_BUILD_CMODEL)
  list(APPEND VCPKG_MANIFEST_FEATURES cmodel)
endif()
if(BUILD_TESTING AND TCMODEL_SOFTFLOAT_TESTS)
  list(APPEND VCPKG_MANIFEST_FEATURES softfloat-tests)
  list(REMOVE_DUPLICATES VCPKG_MANIFEST_FEATURES)
endif()
project(tcmodel VERSION 0.1.0 LANGUAGES C CXX)

list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)
include(register_headers)
include(install_project_targets)
include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
endif()

add_library(tcmodel_fmodel model/fmodel/src/fmodel.cpp model/fmodel/src/tmem.cpp model/fmodel/src/smem.cpp)
add_library(tcmodel::fmodel ALIAS tcmodel_fmodel)
set_property(TARGET tcmodel_fmodel PROPERTY EXPORT_NAME fmodel)
register_headers(tcmodel_fmodel fmodel PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/model/fmodel/include")
target_compile_features(tcmodel_fmodel PUBLIC cxx_std_20)
set_target_properties(tcmodel_fmodel PROPERTIES CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(tcmodel_fmodel PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

add_executable(tcmodel_demo model/fmodel/examples/demo.cpp)
target_link_libraries(tcmodel_demo PRIVATE tcmodel::fmodel)

set(tcmodel_components fmodel)
if(TCMODEL_BUILD_CMODEL)
  find_package(SystemCLanguage CONFIG REQUIRED)
  if(SystemC_CXX_STANDARD LESS 20)
    message(FATAL_ERROR "cmodel 需要以 C++20 构建的 SystemC，请使用本项目的 vcpkg overlay")
  endif()
  add_subdirectory(model/cmodel)
  list(APPEND tcmodel_components cmodel)
  install(TARGETS tcmodel_cmodel EXPORT tcmodelCmodelTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
  install(DIRECTORY model/cmodel/include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/tcmodel/cmodel"
    FILES_MATCHING PATTERN "*.hpp")
  export(EXPORT tcmodelCmodelTargets FILE "${CMAKE_CURRENT_BINARY_DIR}/tcmodelCmodelTargets.cmake"
    NAMESPACE tcmodel::)
  install(EXPORT tcmodelCmodelTargets FILE tcmodelCmodelTargets.cmake NAMESPACE tcmodel::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tcmodel")
endif()

install_project_targets(
  PROJECT tcmodel VERSION "${PROJECT_VERSION}" NAMESPACE tcmodel
  TARGETS tcmodel_fmodel COMPONENTS ${tcmodel_components}
  CONFIG_TEMPLATE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tcmodelConfig.cmake.in"
  INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/model/fmodel/include"
  INCLUDE_DESTINATIONS "${CMAKE_INSTALL_INCLUDEDIR}/tcmodel/fmodel")

if(BUILD_TESTING)
  add_executable(fmodel_smem_tests model/fmodel/test/smem_tests.cpp)
  target_link_libraries(fmodel_smem_tests PRIVATE tcmodel::fmodel)
  add_test(NAME fmodel_smem COMMAND fmodel_smem_tests)
  add_executable(fmodel_tmem_tests model/fmodel/test/tmem_tests.cpp)
  target_link_libraries(fmodel_tmem_tests PRIVATE tcmodel::fmodel)
  add_test(NAME fmodel_tmem COMMAND fmodel_tmem_tests)
  add_executable(fmodel_tests model/fmodel/test/fmodel_tests.cpp)
  target_link_libraries(fmodel_tests PRIVATE tcmodel::fmodel)
  add_test(NAME fmodel COMMAND fmodel_tests)

  add_executable(numeric_driver model/fmodel/test/numeric_driver.cpp)
  target_link_libraries(numeric_driver PRIVATE tcmodel::fmodel)
  add_test(NAME exact_fraction_oracle COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/fmodel/test/test_oracle.py" "$<TARGET_FILE:numeric_driver>")
  add_test(NAME fp16_raw_window_reference COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/deprecated/compare_fp16_windows.py" "${CMAKE_CURRENT_BINARY_DIR}"
    --check)
  add_test(NAME demo_cli COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/fmodel/test/test_cli.py" "$<TARGET_FILE:tcmodel_demo>")
  add_test(NAME cmake_package COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/fmodel/test/test_cmake_package.py"
    "${CMAKE_COMMAND}" "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_INSTALL_LIBDIR}")
  if(TCMODEL_BUILD_CMODEL)
    add_test(NAME cmodel_package COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/model/cmodel/test/test_package.py"
      "${CMAKE_COMMAND}" "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CXX_COMPILER}"
      "${CMAKE_INSTALL_LIBDIR}" "${CMAKE_PREFIX_PATH}")
    add_test(NAME cmodel_waveform COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/model/cmodel/test/test_waveform.py" "$<TARGET_FILE:cmodel_demo>")
    set_tests_properties(cmake_package cmodel_package PROPERTIES RESOURCE_LOCK tcmodel_install)
  endif()

  if(TCMODEL_SOFTFLOAT_TESTS)
    find_package(softfloat CONFIG REQUIRED)
    add_executable(softfloat_tests model/fmodel/test/softfloat_tests.cpp)
    target_link_libraries(softfloat_tests PRIVATE tcmodel::fmodel SoftFloat::softfloat)
    add_test(NAME softfloat_reference COMMAND softfloat_tests)
  endif()
endif()
