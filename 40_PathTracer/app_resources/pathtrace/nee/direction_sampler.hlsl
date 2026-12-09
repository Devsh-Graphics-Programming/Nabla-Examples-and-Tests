#ifndef _PATHTRACER_40_NEE_DIRECTION_SAMPLER_INCLUDED_
#define _PATHTRACER_40_NEE_DIRECTION_SAMPLER_INCLUDED_

#include "common.hlsl"
#include "emitter_geometry.hlsl"

namespace nbl
{
namespace this_example
{
namespace nee
{
#if NBL_NEE_SAMPLES_HERE
// one direction sampler per leaf mode with the same interface
#if NBL_NEE_LEAF_MODE == 0
// a spherical pyramid around the OBB's horizon-clipped silhouette
struct SEmitterDirectionSampler
{
   // false when the silhouette is empty
   static bool create(const uint32_t emitterID, const float32_t3 observer, const float32_t3 normal, NBL_REF_ARG(SEmitterDirectionSampler) self)
   {
      const SOBBEmitter obb = SOBBEmitter::create(emitterID, observer);
      self.emitterID        = emitterID;
      if (obb.createPyramid(normal, self.pyramid, true))
         return true;
      neeStatsAdd(hlsl::select(obb.observerInside(), NeeStatsSilhInside, NeeStatsSilhDegen), 1u);
      return false;
   }

   // the uniform hemisphere density of the inner sampler's own measure, in solid angle: 1/(2pi) per solid angle, 1/pi per projected solid angle
   static float32_t hemisphereRolloff(const float32_t cosTheta)
   {
#if NBL_NEE_PROJECTED_SPHRECT
      return float32_t(NBL_NEE_MIS_HEMISPHERE_ROLLOFF) * hlsl::max(cosTheta, 0.f) / numbers::pi<float32_t>;
#else
      return float32_t(NBL_NEE_MIS_HEMISPHERE_ROLLOFF) * 0.5f / numbers::pi<float32_t>;
#endif // NBL_NEE_PROJECTED_SPHRECT
   }

   // pdf <= 0 for a draw outside the silhouette or below the horizon; misWeight is the directional pdf backwardNEE recomputes for the same direction
   float32_t3 generate(const float32_t2 u, const float32_t3 observer, const float32_t3 normal, NBL_REF_ARG(float32_t) pdf, NBL_REF_ARG(float32_t) misWeight)
   {
      pyramid_t::cache_type cache;
      const float32_t3      dir = pyramid.generate(u, cache);
      pdf                       = pyramid.forwardPdf(u, cache);
      // forwardWeight is backwardWeight(dir) without the repeated inside test
      misWeight = hlsl::select(pdf > 0.f, hlsl::max(pyramid.forwardWeight(u, cache) - hemisphereRolloff(hlsl::dot(dir, normal)), 0.f), 0.f);
      neeStatsAdd(hlsl::select(hlsl::dot(dir, normal) <= 0.f, NeeStatsDirZeroTarget, NeeStatsDirDegen), hlsl::select(pdf > 0.f, 0u, 1u));
      return dir;
   }

   // the analytic directional pdf of arriving along L from the observer, 0 when the silhouette is empty
   static float32_t backwardWeight(const uint32_t emitterID, const float32_t3 observer, const float32_t3 normal, const float32_t3 L, const float32_t dist)
   {
      pyramid_t pyramid;
      if (!SOBBEmitter::create(emitterID, observer).createPyramid(normal, pyramid, false))
         return 0.f;
      return hlsl::max(pyramid.backwardWeight(L) - hemisphereRolloff(hlsl::dot(L, normal)), 0.f);
   }

   // where the shadow ray leaves the emitter's box, 0 when it misses; the box is reloaded so it is not live across the sampling
   float32_t boundDistance(const float32_t3 observer, const float32_t3 origin, const float32_t3 dir) NBL_CONST_MEMBER_FUNC
   {
      const shapes::OBBView<float32_t>::Intersection box = SOBBEmitter::create(emitterID, observer).view.rayIntersection(origin - observer, dir);
      return hlsl::select(box.hit, box.tMax, 0.f);
   }

   pyramid_t pyramid;
   uint32_t  emitterID;
};
#else
// the triangle sampler of NBL_NEE_LEAF_MODE
struct SEmitterDirectionSampler
{
   static bool create(const uint32_t emitterID, const float32_t3 observer, const float32_t3 normal, NBL_REF_ARG(SEmitterDirectionSampler) self)
   {
      self.triangleEmitter = STriangleEmitter::create(emitterID);
      return true;
   }

   float32_t3 generate(const float32_t2 u, const float32_t3 observer, const float32_t3 normal, NBL_REF_ARG(float32_t) pdf, NBL_REF_ARG(float32_t) misWeight) NBL_CONST_MEMBER_FUNC
   {
      float32_t3 dir = float32_t3(0, 1, 0);
      if (!triangleEmitter.generateDirection(observer, normal, u, dir, pdf, misWeight))
         pdf = 0.f;
      neeStatsAdd(NeeStatsDirDegen, hlsl::select(pdf > 0.f, 0u, 1u));
      return dir;
   }

   static float32_t backwardWeight(const uint32_t emitterID, const float32_t3 observer, const float32_t3 normal, const float32_t3 L, const float32_t dist)
   {
      return STriangleEmitter::create(emitterID).backwardWeight(observer, normal, L, dist);
   }

   // the triangle's plane
   float32_t boundDistance(const float32_t3 observer, const float32_t3 origin, const float32_t3 dir) NBL_CONST_MEMBER_FUNC { return triangleEmitter.planeDistance(origin, dir); }

   STriangleEmitter triangleEmitter;
};
#endif // NBL_NEE_LEAF_MODE

struct SDirectionPick
{
   float32_t3        dir;
   value_weight_type bsdf; // the diffuse eval toward dir
   float32_t         weight; // the direction RIS weight (validCount/K)/pdf_winner, 1/pdf at K = 1
   float32_t         misWeight; // the sampler's directional MIS weight for dir
   bool              valid;
};

inline value_weight_type evalDiffuse(NBL_CONST_REF_ARG(brdf_t) diffuse, NBL_CONST_REF_ARG(isotropic_interaction_t) interaction, const float32_t3 shadingNormal, const float32_t3 dir)
{
   ray_dir_info_t L;
   L.setDirection(dir);
   return diffuse.evalAndWeight(light_sample_t::create(L, shadingNormal), interaction);
}

// direction RIS over NBL_NEE_RIS_CANDIDATES draws, target per NBL_NEE_RIS_TARGET_IS_PDF; only the winner is carried and its bsdf is evaluated once after the loop
inline SDirectionPick pickDirection(NBL_REF_ARG(SEmitterDirectionSampler) sampler,
   const float32_t3 hitPos,
   const float32_t3 shadingNormal,
   NBL_CONST_REF_ARG(isotropic_interaction_t) interaction,
   NBL_CONST_REF_ARG(brdf_t) diffuse,
   const spectral_type radiance,
   const float32_t2    u,
   float32_t           pick)
{
   SDirectionPick dp;
   dp.dir              = float32_t3(0, 0, 0);
   dp.weight           = 0.f;
   dp.misWeight        = 0.f;
   float32_t sumW      = 0.f;
   float32_t winnerPdf = 0.f;
   for (uint16_t k = 0u; k < uint16_t(NBL_NEE_RIS_CANDIDATES); ++k)
   {
      float32_t        pdf, misWeight;
      const float32_t3 dir = sampler.generate(rotate2(u, uint32_t(k)), hitPos, shadingNormal, pdf, misWeight);
      if (pdf > 0.f)
      {
#if NBL_NEE_RIS_TARGET_IS_PDF
         const float32_t w = 1.f;
#else
         const float32_t w = hlsl::max(luma(radiance * evalDiffuse(diffuse, interaction, shadingNormal, dir).value()), 0.f) / pdf;
#endif // NBL_NEE_RIS_TARGET_IS_PDF
         if (w > 0.f)
         {
            if (reservoirAccept(w, sumW, pick))
            {
               dp.dir       = dir;
               dp.misWeight = misWeight;
               winnerPdf    = pdf;
            }
         }
      }
   }
   dp.valid               = sumW > 0.f;
   float32_t winnerTarget = winnerPdf;
   if (dp.valid)
   {
      dp.bsdf                    = evalDiffuse(diffuse, interaction, shadingNormal, dp.dir);
      const float32_t bsdfTarget = hlsl::max(luma(radiance * dp.bsdf.value()), 0.f);
      neeStatsAdd(NeeStatsZeroContrib, hlsl::select(bsdfTarget > 0.f, 0u, 1u));
      // a winner below the surface contributes nothing, so skip its shadow ray
      dp.valid = bsdfTarget > 0.f;
#if !NBL_NEE_RIS_TARGET_IS_PDF
      winnerTarget = bsdfTarget;
#endif // !NBL_NEE_RIS_TARGET_IS_PDF
   }
   dp.weight = (sumW / float32_t(NBL_NEE_RIS_CANDIDATES)) / winnerTarget;
   neeStatsAdd(NeeStatsDirDraws, uint32_t(NBL_NEE_RIS_CANDIDATES));
   neeStatsAdd(NeeStatsNoUsable, hlsl::select(dp.valid, 0u, 1u));
   return dp;
}
#endif // NBL_NEE_SAMPLES_HERE
} // namespace nee
} // namespace this_example
} // namespace nbl

#endif