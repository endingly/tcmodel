include_guard(GLOBAL)

#[[
@brief 注册模块的头文件路径，在构建目录生成项目名／模块名的符号链接。
@param TARGET 已创建的 CMake 目标，也可作为第一个位置参数。
@param MODULE_NAME 模块名称，也可作为第二个位置参数。
@param PRIVATE 仅供目标内部使用的头文件目录列表。
@param PUBLIC 目标及消费者共用的头文件目录列表。
@param INTERFACE 仅供消费者使用的头文件目录列表。
@note 保留源码 include 下的相对目录结构；安装路径由 install_project_targets 配置。
]]
function(register_headers)
    include(GNUInstallDirs)
    cmake_parse_arguments(REGISTER_HEADERS "" "TARGET;MODULE_NAME"
        "PRIVATE;PUBLIC;INTERFACE" ${ARGN})

    set(positional_args ${REGISTER_HEADERS_UNPARSED_ARGUMENTS})
    if(NOT REGISTER_HEADERS_TARGET AND positional_args)
        list(POP_FRONT positional_args REGISTER_HEADERS_TARGET)
    endif()
    if(NOT REGISTER_HEADERS_MODULE_NAME AND positional_args)
        list(POP_FRONT positional_args REGISTER_HEADERS_MODULE_NAME)
    endif()
    if(NOT REGISTER_HEADERS_TARGET OR NOT REGISTER_HEADERS_MODULE_NAME OR positional_args
       OR REGISTER_HEADERS_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "register_headers：需要 TARGET、MODULE_NAME 和可见性／目录参数")
    endif()
    if(NOT TARGET "${REGISTER_HEADERS_TARGET}")
        message(FATAL_ERROR "register_headers：目标不存在：${REGISTER_HEADERS_TARGET}")
    endif()

    set(header_index 0)
    foreach(visibility IN ITEMS PRIVATE PUBLIC INTERFACE)
        foreach(include_dir IN LISTS REGISTER_HEADERS_${visibility})
            get_filename_component(include_dir "${include_dir}" ABSOLUTE
                BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
            if(NOT IS_DIRECTORY "${include_dir}")
                message(FATAL_ERROR "register_headers：头文件目录不存在：${include_dir}")
            endif()
            set(module_root "${PROJECT_BINARY_DIR}/include/${REGISTER_HEADERS_MODULE_NAME}/${header_index}")
            set(module_link "${module_root}/${PROJECT_NAME}/${REGISTER_HEADERS_MODULE_NAME}")
            file(MAKE_DIRECTORY "${module_root}/${PROJECT_NAME}")
            file(CREATE_LINK "${include_dir}" "${module_link}" SYMBOLIC RESULT link_result)
            if(NOT link_result STREQUAL "0")
                message(FATAL_ERROR "register_headers：无法创建头文件链接：${link_result}")
            endif()
            target_include_directories(${REGISTER_HEADERS_TARGET} ${visibility}
                "$<BUILD_INTERFACE:${module_root}>"
                "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
            math(EXPR header_index "${header_index} + 1")
        endforeach()
    endforeach()
endfunction()
