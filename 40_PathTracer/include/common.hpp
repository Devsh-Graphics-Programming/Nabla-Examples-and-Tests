#ifndef _NBL_THIS_EXAMPLE_COMMON_H_INCLUDED_
#define _NBL_THIS_EXAMPLE_COMMON_H_INCLUDED_

using namespace nbl;
using namespace nbl::core;
using namespace nbl::hlsl;
using namespace nbl::system;
using namespace nbl::asset;
using namespace nbl::ui;
using namespace nbl::video;

#include "nbl/ext/ImGui/ImGui.h"
#include "imgui/imgui_internal.h"

namespace nbl::scene
{

struct ReferenceObjectCpu
{
	core::smart_refctd_ptr<ICPUPolygonGeometry> data;
	Material material;
	hlsl::float32_t3x4 transform = hlsl::float32_t3x4(1.f);

};

}

#endif // __NBL_THIS_EXAMPLE_COMMON_H_INCLUDED__
