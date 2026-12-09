#ifndef _PATHTRACER_40_NEE_COMMON_INCLUDED_
#define _PATHTRACER_40_NEE_COMMON_INCLUDED_

#include "renderer/shaders/pt_config.hlsl"

#if NBL_NEE_SAMPLES_HERE
// each leaf mode compiles only its own direction sampler
#if NBL_NEE_LEAF_MODE == 0
#include "nbl/builtin/hlsl/shapes/obb_silhouette.hlsl"
#include "nbl/builtin/hlsl/sampling/spherical_pyramid.hlsl"
#else
#include "nbl/builtin/hlsl/shapes/spherical_triangle.hlsl"
#include "nbl/builtin/hlsl/sampling/spherical_triangle.hlsl"
#include "nbl/builtin/hlsl/sampling/projected_spherical_triangle.hlsl"
#endif
#endif
#ifdef __HLSL_VERSION
#include "nbl/builtin/hlsl/spirv_intrinsics/raytracing.hlsl"
#include "nbl/builtin/hlsl/bda/__ptr.hlsl"
#include "nbl/builtin/hlsl/glsl_compat/core.hlsl"
#endif

#include "../common.hlsl"
#include "renderer/shaders/bda_accessors.hlsl"
#include "../emitter_resolve.hlsl"

namespace nbl
{
namespace this_example
{

#ifdef __HLSL_VERSION
// counter indices live in nee_stats.hlsl; a no-op unless NBL_NEE_STATS, so callers need no guards and their stats-only arguments compile away
inline void neeStatsAdd(const uint32_t counterIdx, const uint32_t v)
{
#if NBL_NEE_STATS
   if (gScene.init.pDebugProbe == 0 || v == 0u)
      return;
   nbl::hlsl::bda::__ptr<uint32_t> p = nbl::hlsl::bda::__ptr<uint32_t>::create(gScene.init.pDebugProbe + NeeStatsByteOffset + uint64_t(counterIdx) * 4ull);
   nbl::hlsl::glsl::atomicAdd(p.deref().ptr.value, v);
#endif
}

// fp32 atomic add as a compare-and-swap on the bits, so no float-atomics device feature is needed
inline void neeStatsAtomicAddFloat(const uint64_t address, const float32_t v)
{
   nbl::hlsl::bda::__ptr<uint32_t> p = nbl::hlsl::bda::__ptr<uint32_t>::create(address);
   uint32_t seen = vk::RawBufferLoad<uint32_t>(address);
   uint32_t expected;
   do
   {
      expected = seen;
      seen     = nbl::hlsl::glsl::atomicCompSwap(p.deref().ptr.value, expected, asuint(asfloat(expected) + v));
   } while (seen != expected);
}

// once per NEE attempt, with its final contribution luma: 0 for every rejected, missed or occluded attempt
inline void neeVarianceAdd(const float32_t v, const float32_t3 hitPos)
{
#if NBL_NEE_STATS
   if (gScene.init.pDebugProbe == 0)
      return;
   if (!(v >= 0.f && v * v <= nbl::hlsl::numeric_limits<float32_t>::max))
   {
      neeStatsAdd(NeeStatsBadContrib, 1u);
      return;
   }
   nbl::hlsl::bda::__ptr<uint32_t> count = nbl::hlsl::bda::__ptr<uint32_t>::create(gScene.init.pDebugProbe + NeeVarianceByteOffset);
   nbl::hlsl::glsl::atomicAdd(count.deref().ptr.value, 1u);
   // a zero is in the count, adding it to the sums would change nothing
   if (v == 0.f)
      return;
   // all three coordinates, so a wall at constant x does not pile into one slot
   const uint32_t seed  = (asuint(hitPos.x) * 0x9E3779B1u) ^ (asuint(hitPos.y) * 0x85EBCA77u) ^ (asuint(hitPos.z) * 0xC2B2AE3Du);
   const uint32_t slot  = (seed * 0x9E3779B1u) >> (32u - NeeMomentSlotsLog2);
   const uint64_t sumAt = gScene.init.pDebugProbe + NeeMomentsByteOffset + uint64_t(slot) * 4ull;
   neeStatsAtomicAddFloat(sumAt, v);
   neeStatsAtomicAddFloat(sumAt + uint64_t(NeeMomentSlots) * 4ull, v * v);
#endif
}

inline float32_t3 loadEmitterRadiance(const uint32_t emitterID)
{
   return vk::RawBufferLoad<float32_t3>(gScene.init.pEmitters + uint64_t(emitterID) * uint64_t(EmitterRecordSize));
}
#endif

// the NEE building blocks NextEventEstimator composes
namespace nee
{
using bxdf_config_t           = nbl::hlsl::material_compiler3::backends::default_upt::BxDFConfig;
using isotropic_interaction_t = bxdf_config_t::isotropic_interaction_type;
using light_sample_t          = bxdf_config_t::sample_type;
using spectral_type           = bxdf_config_t::spectral_type;
using ray_dir_info_t          = light_sample_t::ray_dir_info_type;
using value_weight_type       = nbl::hlsl::sampling::value_and_weight<spectral_type, float>;
using brdf_t                  = nbl::hlsl::bxdf::reflection::SOrenNayar<bxdf_config_t>;
#if NBL_NEE_LEAF_MODE == 0 && NBL_NEE_SAMPLES_HERE
#if NBL_NEE_PROJECTED_SPHRECT
using pyramid_t = nbl::hlsl::sampling::SphericalPyramid<NBL_NEE_CALIPER != 0, nbl::hlsl::sampling::ProjectedSphericalRectangle<float32_t, false>, NBL_NEE_SILHOUETTE_TEST>;
#else
using pyramid_t = nbl::hlsl::sampling::SphericalPyramid<NBL_NEE_CALIPER != 0, nbl::hlsl::sampling::SphericalRectangle<float32_t, true, NBL_NEE_SPHRECT_AREA_FALLBACK != 0>, NBL_NEE_SILHOUETTE_TEST>;
#endif
#endif

// the Lambertian surface every path vertex shades with until there are materials
inline brdf_t createDiffuse()
{
   brdf_t::SCreationParams params;
   params.A = 0.f;
   return brdf_t::create(params);
}

inline float32_t luma(const spectral_type c) { return hlsl::dot(c, spectral_type(nbl::hlsl::material_compiler3::backends::default_upt::LumaConversionCoeffs)); }

// one online weighted-reservoir step over a positive weight: true when it replaces the pick; pick is rescaled to stay uniform, so the first candidate always wins
inline bool reservoirAccept(const float32_t w, NBL_REF_ARG(float32_t) sum, NBL_REF_ARG(float32_t) pick)
{
   sum += w;
   const float32_t pReplace = w / sum;
   const bool      accept   = pick < pReplace;
   if (accept)
      pick = pick / pReplace;
   else
      pick = (pick - pReplace) / (1.f - pReplace);
   return accept;
}

// Cranley-Patterson rotation: candidate idx of count from one primary-sample uniform
inline float32_t  rotate1(const float32_t base, const uint32_t idx, const uint32_t count) { return hlsl::fract(base + float32_t(idx) / float32_t(count)); }
inline float32_t2 rotate2(const float32_t2 base, const uint32_t idx) { return hlsl::fract(base + float32_t(idx) * float32_t2(0.7548776662466927f, 0.5698402909980532f)); }
} // namespace nee

} // namespace this_example
} // namespace nbl

#endif
