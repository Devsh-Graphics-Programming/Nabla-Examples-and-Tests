# Copyright (c) 2019-2026 DevSH Graphics Programming Sp. z O.O.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License
include_guard(GLOBAL)

if(NABLA_SOURCE_DIR)
    add_subdirectory("${NABLA_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/nabla")
else()
    find_package(Nabla CONFIG REQUIRED COMPONENTS Core NSC Cameras)
endif()

option(USE_RELEASE_NSC "Use Release NSC in every build configuration" ON)
if(USE_RELEASE_NSC)
    foreach(config IN ITEMS ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE} NOCONFIG)
        string(TOUPPER "${config}" config_upper)
        set_property(TARGET Nabla::nsc PROPERTY "MAP_IMPORTED_CONFIG_${config_upper}" Release)
    endforeach()
endif()
nabla_prepare_runtime(DESTINATION "${CMAKE_BINARY_DIR}/bin") # copy dlls once and set project-wide lookup

file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/nabla_pch.cpp" CONTENT "")
add_library(nabla_pch STATIC "${CMAKE_BINARY_DIR}/nabla_pch.cpp") # nabla headers are heavy, build the pch once per config
target_link_libraries(nabla_pch PRIVATE Nabla::Nabla)
target_precompile_headers(nabla_pch PRIVATE <nabla.h>)

macro(nabla_add_example _EXTRA_SOURCES _EXTRA_OPTIONS _EXTRA_INCLUDES _EXTRA_LIBS)
    get_filename_component(_NBL_PROJECT_DIRECTORY_ "${CMAKE_CURRENT_SOURCE_DIR}" ABSOLUTE)
    get_filename_component(EXECUTABLE_NAME ${_NBL_PROJECT_DIRECTORY_} NAME)
    string(TOLOWER ${EXECUTABLE_NAME} EXECUTABLE_NAME)

    project(${EXECUTABLE_NAME})
    set_directory_properties(PROPERTIES VS_STARTUP_PROJECT ${EXECUTABLE_NAME})

    set(NBL_EXECUTABLE_SOURCES
        main.cpp
        ${_EXTRA_SOURCES}
    )

    if(ANDROID)
        add_library(${EXECUTABLE_NAME} SHARED ${NBL_EXECUTABLE_SOURCES})
    else()
        add_executable(${EXECUTABLE_NAME} ${NBL_EXECUTABLE_SOURCES})
    endif()

    target_compile_definitions(${EXECUTABLE_NAME} PUBLIC _NBL_APP_NAME_="${EXECUTABLE_NAME}")
        
    target_include_directories(${EXECUTABLE_NAME}
        PUBLIC "${NBL_EXAMPLES_ROOT_PATH}/common"
        PRIVATE ${_EXTRA_INCLUDES}
    )
    target_link_libraries(${EXECUTABLE_NAME} PRIVATE Nabla::Nabla ${_EXTRA_LIBS})
    target_precompile_headers(${EXECUTABLE_NAME} REUSE_FROM nabla_pch)

    add_compile_options(${_EXTRA_OPTIONS})
    set_target_properties(${EXECUTABLE_NAME} PROPERTIES
        DEBUG_POSTFIX _d
        RELWITHDEBINFO_POSTFIX _rwdi
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${PROJECT_SOURCE_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${PROJECT_SOURCE_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${PROJECT_SOURCE_DIR}/bin"
        VS_DEBUGGER_WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/bin"
    )
endmacro()

function(NBL_GET_ALL_TARGETS NBL_OUTPUT_VAR)
    set(NBL_TARGETS)
    NBL_GET_ALL_TARGETS_RECURSIVE(NBL_TARGETS ${CMAKE_CURRENT_SOURCE_DIR})
    set(${NBL_OUTPUT_VAR} ${NBL_TARGETS} PARENT_SCOPE)
endfunction()

macro(NBL_GET_ALL_TARGETS_RECURSIVE NBL_TARGETS NBL_DIRECTORY)
    get_property(NBL_SUBDIRECTORIES DIRECTORY ${NBL_DIRECTORY} PROPERTY SUBDIRECTORIES)
    foreach(NBL_SUBDIRECTORY ${NBL_SUBDIRECTORIES})
        NBL_GET_ALL_TARGETS_RECURSIVE(${NBL_TARGETS} ${NBL_SUBDIRECTORY})
    endforeach()

    get_property(NBL_GATHERED_TARGETS DIRECTORY ${NBL_DIRECTORY} PROPERTY BUILDSYSTEM_TARGETS)
    list(APPEND ${NBL_TARGETS} ${NBL_GATHERED_TARGETS})
endmacro()

function(NBL_ADJUST_FOLDERS NS)
    NBL_GET_ALL_TARGETS(TARGETS)
    foreach(T IN LISTS TARGETS)
        get_target_property(NBL_FOLDER ${T} FOLDER)
                
        if(NBL_FOLDER)
            set_target_properties(${T} PROPERTIES FOLDER "${NS}/${NBL_FOLDER}")
        else()
            set_target_properties(${T} PROPERTIES FOLDER "${NS}")
        endif()
    endforeach()
endfunction()
