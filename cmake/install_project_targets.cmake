include_guard(GLOBAL)

#[[
@brief 安装并导出可迁移的 CMake 包，供 find_package 消费。
@param PROJECT 包名。
@param VERSION 包版本，按相同次版本提供兼容性判断。
@param NAMESPACE 导出目标的命名空间，默认与包名相同。
@param TARGETS 需要安装并导出的目标列表。
@param COMPONENTS 支持的 find_package 组件列表。
@param INCLUDE_DIRS 需要安装的源码头文件目录列表。
@param INCLUDE_DESTINATIONS 与源码目录逐项对应的安装位置。
@param DEPENDENCIES 传给 find_dependency 的参数字符串列表。
@param CONFIG_TEMPLATE 可选的包配置模板；默认使用本模块旁的通用模板。
@note 由 ptx_frontend 的同名模块提取；保留构建目录导出，移除 PTX 专用数据路径。
]]
function(install_project_targets)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    cmake_parse_arguments(INSTALL_PROJECT "" "PROJECT;VERSION;NAMESPACE;CONFIG_TEMPLATE"
        "TARGETS;COMPONENTS;INCLUDE_DIRS;INCLUDE_DESTINATIONS;DEPENDENCIES" ${ARGN})
    if(INSTALL_PROJECT_UNPARSED_ARGUMENTS OR INSTALL_PROJECT_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "install_project_targets：存在未知参数或缺少参数值")
    endif()
    if(NOT INSTALL_PROJECT_PROJECT OR NOT INSTALL_PROJECT_VERSION OR NOT INSTALL_PROJECT_TARGETS)
        message(FATAL_ERROR "install_project_targets：需要 PROJECT、VERSION 和 TARGETS")
    endif()
    if(NOT INSTALL_PROJECT_NAMESPACE)
        set(INSTALL_PROJECT_NAMESPACE "${INSTALL_PROJECT_PROJECT}")
    endif()
    list(LENGTH INSTALL_PROJECT_INCLUDE_DIRS include_count)
    list(LENGTH INSTALL_PROJECT_INCLUDE_DESTINATIONS destination_count)
    if(NOT include_count EQUAL destination_count)
        message(FATAL_ERROR "install_project_targets：源码与安装头文件目录必须逐项对应")
    endif()

    set(cmake_destination "${CMAKE_INSTALL_LIBDIR}/cmake/${INSTALL_PROJECT_PROJECT}")
    set(export_name "${INSTALL_PROJECT_PROJECT}Targets")
    install(TARGETS ${INSTALL_PROJECT_TARGETS} EXPORT ${export_name}
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    if(include_count GREATER 0)
        math(EXPR last_include "${include_count} - 1")
        foreach(index RANGE 0 ${last_include})
            list(GET INSTALL_PROJECT_INCLUDE_DIRS ${index} include_dir)
            list(GET INSTALL_PROJECT_INCLUDE_DESTINATIONS ${index} destination)
            install(DIRECTORY "${include_dir}/" DESTINATION "${destination}"
                FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp" PATTERN "*.inl"
                PATTERN "*.ipp" PATTERN "*.def")
        endforeach()
    endif()

    set(PACKAGE_NAME "${INSTALL_PROJECT_PROJECT}")
    set(PACKAGE_VERSION "${INSTALL_PROJECT_VERSION}")
    set(PACKAGE_COMPONENTS "${INSTALL_PROJECT_COMPONENTS}")
    set(PACKAGE_DEPENDENCY_CALLS "")
    foreach(dependency IN LISTS INSTALL_PROJECT_DEPENDENCIES)
        string(APPEND PACKAGE_DEPENDENCY_CALLS "find_dependency(${dependency})\n")
    endforeach()
    if(INSTALL_PROJECT_CONFIG_TEMPLATE)
        set(template "${INSTALL_PROJECT_CONFIG_TEMPLATE}")
    else()
        set(template "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/projectConfig.cmake.in")
    endif()
    if(NOT EXISTS "${template}")
        message(FATAL_ERROR "install_project_targets：包配置模板不存在：${template}")
    endif()
    set(config_output "${CMAKE_CURRENT_BINARY_DIR}/${PACKAGE_NAME}Config.cmake")
    set(version_output "${CMAKE_CURRENT_BINARY_DIR}/${PACKAGE_NAME}ConfigVersion.cmake")
    configure_package_config_file("${template}" "${config_output}"
        INSTALL_DESTINATION "${cmake_destination}" NO_SET_AND_CHECK_MACRO)
    write_basic_package_version_file("${version_output}"
        VERSION "${PACKAGE_VERSION}" COMPATIBILITY SameMinorVersion)
    export(EXPORT ${export_name} FILE "${CMAKE_CURRENT_BINARY_DIR}/${PACKAGE_NAME}Targets.cmake"
        NAMESPACE "${INSTALL_PROJECT_NAMESPACE}::")
    install(EXPORT ${export_name} FILE "${PACKAGE_NAME}Targets.cmake"
        NAMESPACE "${INSTALL_PROJECT_NAMESPACE}::" DESTINATION "${cmake_destination}")
    install(FILES "${config_output}" "${version_output}" DESTINATION "${cmake_destination}")
endfunction()
