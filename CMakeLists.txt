# Copyright (C) 2018-2025 - DevSH Graphics Programming Sp. z O.O.
# This file is part of the "Nabla Engine".
# For conditions of distribution and use, see copyright notice in nabla.h
cmake_minimum_required(VERSION 4.2.0)

set(CONAN_INSTALL_BUILD_CONFIGURATIONS "Release" CACHE STRING "" FORCE)

set(CMAKE_MAP_IMPORTED_CONFIG_RELEASE Release)
set(CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release)
set(CMAKE_MAP_IMPORTED_CONFIG_DEBUG Release)

set(CMAKE_FIND_PACKAGE_TARGETS_GLOBAL ON)

option(NBL_COMPILER_DYNAMIC_RUNTIME "" ON)

set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
if(NBL_COMPILER_DYNAMIC_RUNTIME)
    string(APPEND CMAKE_MSVC_RUNTIME_LIBRARY DLL)
endif()
set(CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/conan_provider.cmake")

project(NablaExamples LANGUAGES CXX C)

if(NABLA_SOURCE_DIR)
    add_subdirectory("${NABLA_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/nabla")
else()
    find_package(Nabla CONFIG REQUIRED)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CONFIGURATION_TYPES "Debug;Release;RelWithDebInfo")

get_filename_component(NBL_EXAMPLES_ROOT_PATH "${CMAKE_CURRENT_SOURCE_DIR}" ABSOLUTE)
get_filename_component(NBL_EXAMPLES_ROOT_PATH_BINARY "${CMAKE_CURRENT_BINARY_DIR}" ABSOLUTE)

list(APPEND CMAKE_MODULE_PATH "${NBL_EXAMPLES_ROOT_PATH}/cmake")
include(common)

include(adjust/flags)
include(adjust/definitions)
include(builtin/nsc)

if(NBL_BUILD_ANDROID)
	nbl_android_create_media_storage_apk()
endif()

#! Common api library & precompiled headers for Nabla framework examples
add_subdirectory(common EXCLUDE_FROM_ALL)

#! use "EXCLUDE_FROM_ALL" to exclude an example from the NablaExamples project
#[[
	useful if we don't want the example to be tested by CI but still want
	the example's project to be generated

	https://cmake.org/cmake/help/latest/prop_tgt/EXCLUDE_FROM_ALL.html
]]

# showcase the use of `nbl::core`,`nbl::system` and `nbl::asset`
add_subdirectory(01_HelloCoreSystemAsset)
# showcase the use of `system::IApplicationFramework` and `nbl::video`
add_subdirectory(02_HelloCompute)
# showcase physical device selection, resource embedding and the use of identical headers in HLSL and C++
add_subdirectory(03_DeviceSelectionAndSharedSources)
# showcase the creation of windows and polling for input
add_subdirectory(04_HelloUI)
# showcase the semi-advanced use of Nabla's Streaming Buffers and BDA
add_subdirectory(05_StreamingAndBufferDeviceAddressApp)
# showcase the use of a graphics queue
add_subdirectory(06_HelloGraphicsQueue)
# showcase the set-up of multiple queues
add_subdirectory(07_StagingAndMultipleQueues)
# showcase the set-up of a swapchain and picking of a matching device
add_subdirectory(08_HelloSwapchain)
add_subdirectory(09_GeometryCreator)
# demonstrate the counting sort utility
add_subdirectory(10_CountingSort)
# showcase use of FFT for post-FX Bloom  effect
add_subdirectory(11_FFT)
#
add_subdirectory(12_MeshLoaders)
#
add_subdirectory(13_MaterialCompilerTest)
#
add_subdirectory(14_Mortons)
#
if (NBL_BUILD_MITSUBA_LOADER)
	add_subdirectory(15_MitsubaLoader)
endif()
add_subdirectory(16_ZipArchiveLoaderTest)


# Waiting for a refactor
#add_subdirectory(27_PLYSTLDemo)
#add_subdirectory(33_Draw3DLine)

# Unit Test Examples
add_subdirectory(20_AllocatorTest)
add_subdirectory(21_LRUCacheUnitTest)
add_subdirectory(22_CppCompat)
add_subdirectory(23_Arithmetic2UnitTest)
add_subdirectory(24_ColorSpaceTest)
add_subdirectory(25_FilterTest EXCLUDE_FROM_ALL)
add_subdirectory(26_Blur)
add_subdirectory(27_MPMCScheduler)	
add_subdirectory(28_FFTBloom)
add_subdirectory(29_Arithmetic2Bench)
# add_subdirectory(36_CUDAInterop)

add_subdirectory(31_HLSLPathTracer)
add_subdirectory(34_DebugDraw)

add_subdirectory(37_HLSLSamplingTests)
add_subdirectory(38_EXRSplit)
if (NBL_BUILD_MITSUBA_LOADER)
	# if (NBL_BUILD_OPTIX)
	#	add_subdirectory(39_DenoiserTonemapper)
	# endif()
	if(NBL_BUILD_IMGUI)
		add_subdirectory(40_PathTracer)
	endif()
endif()

#add_subdirectory(43_SumAndCDFFilters)
add_subdirectory(47_DerivMapTest EXCLUDE_FROM_ALL)
add_subdirectory(50.IESViewer)
add_subdirectory(54_Transformations EXCLUDE_FROM_ALL)
add_subdirectory(55_RGB18E7S3 EXCLUDE_FROM_ALL)
add_subdirectory(59_QuaternionTests)
add_subdirectory(61_UI)
add_subdirectory(62_SchusslerTest EXCLUDE_FROM_ALL)
add_subdirectory(64_EmulatedFloatTest)
add_subdirectory(0_ImportanceSamplingEnvMaps EXCLUDE_FROM_ALL) #TODO: integrate back into 42

add_subdirectory(66_HLSLBxDFTests)
add_subdirectory(67_RayQueryGeometry)
add_subdirectory(68_JpegLoading)

add_subdirectory(70_FLIPFluids)
add_subdirectory(71_RayTracingPipeline)
add_subdirectory(72_CooperativeBinarySearch)

if (NBL_BUILD_MITSUBA_LOADER)
	add_subdirectory(73_GeometryInspector)
endif()

add_subdirectory(74_QuantizedSequenceTests)
add_subdirectory(75_ImageUploadBenchmark)
if (NBL_COMPILE_WITH_CUDA)
	add_subdirectory(76_CudaInterop)
endif()

if(NBL_BUILD_IMGUI)
add_subdirectory(100_PhotonCaustics)
endif()

# add new examples *before* NBL_GET_ALL_TARGETS invocation, it gathers recursively all targets created so far in this subdirectory
NBL_GET_ALL_TARGETS(TARGETS)

# we want to loop only over the examples so we exclude examples' interface libraries created in common subdirectory
list(REMOVE_ITEM TARGETS ${NBL_EXAMPLES_API_TARGET} ${NBL_EXAMPLES_API_LIBRARIES})

# we link common example api library and force examples to reuse its PCH
foreach(T IN LISTS TARGETS)
	get_target_property(TYPE ${T} TYPE)
	if(NOT ${TYPE} MATCHES "INTERFACE|UTILITY")
		target_link_libraries(${T} PUBLIC ${NBL_EXAMPLES_API_TARGET})
		target_include_directories(${T} PUBLIC $<TARGET_PROPERTY:${NBL_EXAMPLES_API_TARGET},INCLUDE_DIRECTORIES>)
		set_target_properties(${T} PROPERTIES DISABLE_PRECOMPILE_HEADERS OFF)
		target_precompile_headers(${T} REUSE_FROM "${NBL_EXAMPLES_API_TARGET}")

		if(NBL_EMBED_BUILTIN_RESOURCES)
			LINK_BUILTIN_RESOURCES_TO_TARGET(${T} NblExtExamplesAPIBuiltinsSource)
			LINK_BUILTIN_RESOURCES_TO_TARGET(${T} NblExtExamplesAPIBuiltinsInclude)
			LINK_BUILTIN_RESOURCES_TO_TARGET(${T} NblExtExamplesAPIBuiltinsBuild)
		endif()
	endif()
endforeach()

NBL_ADJUST_FOLDERS(examples)
