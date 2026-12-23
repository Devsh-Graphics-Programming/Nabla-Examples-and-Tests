include(common RESULT_VARIABLE RES)
if(NOT RES)
	message(FATAL_ERROR "common.cmake not found. Should be in {repo_root}/cmake directory")
endif()

# why do examples tend to mark those extension source files as theirown?! TODO: make them libraires
nabla_add_example("../../src/nbl/ext/DebugDraw/CDraw3DLine.cpp" "" "" "" "${NBL_EXECUTABLE_PROJECT_CREATION_PCH_TARGET}")