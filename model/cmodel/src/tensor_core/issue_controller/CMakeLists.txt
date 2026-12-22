target_sources(tcmodel_cmodel PRIVATE tc_issue_controller.cpp)
if(BUILD_TESTING)
  add_subdirectory(../../../test/tensor_core/issue_controller issue_controller_tests)
endif()
