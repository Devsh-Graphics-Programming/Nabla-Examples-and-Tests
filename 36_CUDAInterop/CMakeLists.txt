
include(common RESULT_VARIABLE RES)
if(NOT RES)
	message(FATAL_ERROR "common.cmake not found. Should be in {repo_root}/cmake directory")
endif()

set(CUDA_INTEROP_EXAMPLE_INCLUDE_DIRS
	${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

nabla_add_example(
	""
	""
	"${CUDA_INTEROP_EXAMPLE_INCLUDE_DIRS}"
	""
	"${NBL_EXECUTABLE_PROJECT_CREATION_PCH_TARGET}"
)