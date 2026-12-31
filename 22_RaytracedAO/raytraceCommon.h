#ifndef _RAYTRACE_COMMON_H_INCLUDED_
#define _RAYTRACE_COMMON_H_INCLUDED_


#include "common.h"


/**
Plan for lighting:

Path Guiding with Rejection Sampling
	Do path guiding with spatio-directional (directions are implicit from light IDs) acceleration structure, could be with complete disregard for light NEE.
	Obviously the budgets for directions are low, so we might need to only track important lights and group them. Should probably read the spatiotemporal reservoir sampling paper.

	Each light gets a computed OBB and we use spherical OBB sampling (not projected solid angle, but we could clip) to generate the samples.
	Then NEE does perfect spherical sampling of the bounding volume.
	
	The OBBs could be hierarchical, possibly.

	OPTIMIZATION: Could possibly shoot an AnyHit to the front of the convex hull volume, and then ClosestHit between the front and back.
	BRDF sampling just samples the BSDF analytically (or gives up and samples only the path-guiding AS), uses Closest Hit and proceeds classically.
	There's essentially 3 ways to generate samples: NEE with PGAS (discrete directions), NEE with PGAS (for all incoming lights), BSDF Analytical.
	PROS: Probably a much better sample generation strategy, might clean up a lot of noise.
	CONS: We don't know the point on the surface we are going to hit (could be any of multiple points for a concave light), so we cannot cast a fixed length ray.
	We need to cast a ray to the furthest back side of the Bounding Volume, and it cannot be an just an AnyHit ray, it needs to have a ClosestHit shader that will compare
	if the hit instanceID==lightGroupID. It can probably be optimized so that it uses a different shadow-only + light-compare SBT. So it may take a lot longer to compute a sample.
CONCLUSION:
	We'll either be generating samples:
		A) From PGAS CDF
			No special light structure, just PGAS + GAS.
		C) Spherical sampling of OBBs
			OBB List with a CDF for the whole list in PGAS, then analytical

	Do we have to do 3-way MIS?
**/


struct SLight
{
#ifdef __cplusplus
	SLight() : obb(1.f) {}
	SLight(const SLight& other) : obb(other.obb) {}
	SLight(const nbl::hlsl::shapes::AABB<3>& bbox, const nbl::hlsl::float32_t3x4& tform) : SLight()
	{
		const auto extent = bbox.getExtent();
		obb[0][0] = extent.x;
		obb[1][1] = extent.y;
		obb[2][2] = extent.z;
		nbl::hlsl::math::linalg::setTranslation(obb, bbox.minVx);

		obb = nbl::hlsl::math::linalg::promoted_mul(tform, obb);
	}

	inline SLight& operator=(SLight&& other) noexcept
	{
		std::swap(obb, other.obb);

		return *this;
	}

	// also known as an upper bound on lumens put into the scene
	inline float computeLuma(const nbl::hlsl::float32_t3& radiance) const
	{
		const nbl::hlsl::float32_t3 rec709LumaCoeffs(0.2126f, 0.7152f, 0.0722f);
		return nbl::hlsl::dot(radiance, rec709LumaCoeffs);
	}
	// also known as an upper bound on lumens put into the scene
	inline float computeFluxBound(const float luma) const
	{
		const auto unitHemisphereArea = 2.f * nbl::hlsl::numbers::pi<float>;

		const auto axes = nbl::hlsl::transpose(obb);
		const nbl::hlsl::float32_t3 unitBoxScale(nbl::hlsl::length(axes[0]), nbl::hlsl::length(axes[1]), nbl::hlsl::length(axes[2]));
		const float obbArea = 2.f * (unitBoxScale.x * unitBoxScale.y + unitBoxScale.x * unitBoxScale.z + unitBoxScale.y * unitBoxScale.z);

		return luma * unitHemisphereArea * obbArea;
	}
	nbl::hlsl::float32_t3x4 obb;
#else
	mat4x3 obb; // needs row_major qualifier
#endif
	/** TODO new and improved
	mat2x3 obb_base;
	uvec2 radianceRemainder;
	vec3 offset;
	float obb_height;
	**/
};

#include <nbl/builtin/glsl/re_weighted_monte_carlo/reweighting.glsl>
#endif