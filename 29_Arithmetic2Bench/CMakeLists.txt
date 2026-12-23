include(common)

nabla_add_example("" "" "" "")

NBL_CREATE_RESOURCE_ARCHIVE(
	NAMESPACE nbl::this_example::builtin
	TARGET ${EXECUTABLE_NAME}_builtins
	LINK_TO ${EXECUTABLE_NAME}
	BIND app_resources
	BUILTINS
		benchmarkSubgroup.comp.hlsl
		benchmarkWorkgroup.comp.hlsl
		common.hlsl
		shaderCommon.hlsl
)