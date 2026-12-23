include(common)

nabla_add_example("" "" "" "")

NBL_CREATE_RESOURCE_ARCHIVE(
	NAMESPACE nbl::this_example::builtin
	TARGET ${EXECUTABLE_NAME}_builtins
	LINK_TO ${EXECUTABLE_NAME}
	BIND app_resources
	BUILTINS
		common.hlsl
		shaderCommon.hlsl
		testSubgroup.comp.hlsl
		testWorkgroup.comp.hlsl
)