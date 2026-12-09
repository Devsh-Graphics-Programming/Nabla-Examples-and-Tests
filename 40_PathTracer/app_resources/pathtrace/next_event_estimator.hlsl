#ifndef _PATHTRACER_40_NEXT_EVENT_ESTIMATOR_INCLUDED_
#define _PATHTRACER_40_NEXT_EVENT_ESTIMATOR_INCLUDED_

#include "nee/common.hlsl"
#include "nee/emitter_geometry.hlsl"
#include "nee/emitter_selection.hlsl"
#include "nee/direction_sampler.hlsl"

namespace nbl
{
namespace this_example
{

// NEE with emitter selection (alias table or light-tree descent) and per-leaf direction sampling, plus its BSDF-side MIS half: emission on hit and the env map
struct NextEventEstimator
{
   using bxdf_config_t           = nee::bxdf_config_t;
   using isotropic_interaction_t = nee::isotropic_interaction_t;
   using light_sample_t          = nee::light_sample_t;
   using spectral_type           = nee::spectral_type;
   using ray_dir_info_t          = nee::ray_dir_info_t;
   using value_weight_type       = nee::value_weight_type;
   using brdf_t                  = nee::brdf_t;

   NBL_CONSTEXPR_STATIC_INLINE float32_t MISWeightThreshold = nbl::hlsl::numeric_limits<float32_t>::min;

   // everything a shadow ray needs: sampleNEE builds it, traceShadowRequest traces it
   struct SShadowRequest
   {
      static SShadowRequest createInvalid()
      {
         SShadowRequest req;
         req.origin       = float32_t3(0, 0, 0);
         req.dir          = float32_t3(0, 0, 0);
         req.tMax         = 0.f;
         req.winnerKey    = NonEmitterCustomIndex;
         req.emitterID    = NonEmitterCustomIndex;
         req.contribution = spectral_type(0, 0, 0);
         req.valid        = false;
         return req;
      }

      float32_t3    origin;
      float32_t3    dir;
      float32_t     tMax;
      uint32_t      winnerKey;
      uint32_t      emitterID;
      spectral_type contribution; // visible-case contribution, albedo not applied
      bool          valid;
   };

   static NextEventEstimator create()
   {
      NextEventEstimator nee;
      nee.prevNeeEmitterID    = ~0u;
      nee.prevNeeSelectionPdf = 0.f;
      nee.prevShadingHitPos   = float32_t3(0, 0, 0);
      nee.prevShadingNormal   = float32_t3(0, 1, 0);
      return nee;
   }

#if NBL_NEE_SAMPLES_HERE
   // selection, direction and MIS for a shadow ray from hitPos + N * shadowOffset without tracing it; caches the selection pdf for the next bounce
   SShadowRequest sampleNEE(const float32_t3 hitPos,
      const float32_t                        shadowOffset,
      const float32_t3                       shadingNormal,
      NBL_CONST_REF_ARG(ray_dir_info_t) V,
      NBL_CONST_REF_ARG(brdf_t) diffuse,
      const spectral_type throughput,
      const float32_t3    randNEE,
      const float32_t3    randNEE2)
   {
      SShadowRequest res = SShadowRequest::createInvalid();
      neeStatsAdd(NeeStatsCalls, 1u);

      const nee::SEmitterSelection sel = nee::selectEmitter(hitPos, shadingNormal, randNEE.x, randNEE2.z);
      if (sel.emitterID == NonEmitterCustomIndex)
         return res;
      prevNeeEmitterID    = sel.emitterID;
      prevNeeSelectionPdf = sel.proposalPdf;

      nee::SEmitterDirectionSampler dirSampler;
      if (!nee::SEmitterDirectionSampler::create(sel.emitterID, hitPos, shadingNormal, dirSampler))
         return res;

      // radiance | hitKey in one 16 B tap and the interaction, both after the sampler build so they are not live through it
      const uint32_t4               emitterRec  = vk::RawBufferLoad<uint32_t4>(gScene.init.pEmitters + uint64_t(sel.emitterID) * uint64_t(EmitterRecordSize), 16u);
      const spectral_type           emission    = asfloat(emitterRec.xyz);
      const isotropic_interaction_t interaction = isotropic_interaction_t::create(V, shadingNormal, throughput);

      const nee::SDirectionPick pick = nee::pickDirection(dirSampler, hitPos, shadingNormal, interaction, diffuse, throughput * emission, randNEE2.xy, randNEE.y);
      if (!pick.valid)
         return res;

#if NBL_MIS_MODE == NBL_MIS_MODE_NEE_ONLY
      const float32_t misWeight = 1.f;
#else
      const float32_t pNee      = sel.proposalPdf * pick.misWeight;
      const float32_t misRatio  = pick.bsdf.weight() / pNee;
      const float32_t misWeight = hlsl::select(pNee > 0.f, 1.f / (1.f + misRatio * misRatio), 0.f);
#endif

      // bounded just past the emitter's extent, the hit's identity still decides visibility; computing it here keeps the box
      // live through the register peak (70 vs 62 registers) but saved 0.3 ms per frame over recomputing it in traceVisibility
      const float32_t kFar      = nbl::hlsl::numeric_limits<float32_t>::max;
      res.origin                = hitPos + shadingNormal * shadowOffset;
      res.dir                   = pick.dir;
      const float32_t boundDist = dirSampler.boundDistance(hitPos, res.origin, res.dir);
      res.tMax                  = hlsl::select(hlsl::select(boundDist > 0.f, boundDist < kFar, false), boundDist * (1.0f + hlsl::exp2(-10.f)), kFar);
      res.winnerKey             = emitterRec.w;
      res.emitterID             = sel.emitterID;
      res.contribution          = throughput * pick.bsdf.value() * emission * misWeight * pick.weight * sel.weight;
      res.valid                 = true;
      return res;
   }
#endif // NBL_NEE_SAMPLES_HERE

   // opaque closest-hit along the request; visible iff the first thing hit inside tMax is the picked emitter
   static bool traceShadowRequest(NBL_CONST_REF_ARG(SShadowRequest) req)
   {
      nbl::hlsl::spirv::RayQueryKHR q;
      nbl::hlsl::spirv::rayQueryInitializeKHR(q, gTLASes[0], spv::RayFlagsOpaqueKHRMask, 0xffu, req.origin, 0.f, req.dir, req.tMax);
      while (nbl::hlsl::spirv::rayQueryProceedKHR(q)) {}
      // counted here so every architecture's visibility ray shows up, not only forwardNEE's
      neeStatsAdd(NeeStatsTraced, 1u);
      const bool hitNothing = nbl::hlsl::spirv::rayQueryGetIntersectionTypeKHR(q, 1u) == 0u;
      neeStatsAdd(NeeStatsHitNothing, hlsl::select(hitNothing, 1u, 0u));
      if (hitNothing)
         return false; // hit nothing inside the bound: missed the emitter
      const uint32_t hitKey  = resolveHitKey(nbl::hlsl::spirv::rayQueryGetIntersectionInstanceCustomIndexKHR(q, 1u) + nbl::hlsl::spirv::rayQueryGetIntersectionGeometryIndexKHR(q, 1u),
         nbl::hlsl::spirv::rayQueryGetIntersectionPrimitiveIndexKHR(q, 1u));
      const bool     reached = hitKey == req.winnerKey;
      neeStatsAdd(NeeStatsConfirmed, hlsl::select(reached, 1u, 0u));
      // a zero BSDF or MIS weight makes the hit worthless even though the light was reached
      neeStatsAdd(NeeStatsHitNoContrib, hlsl::select(reached, hlsl::select(any(req.contribution > spectral_type(0, 0, 0)), 0u, 1u), 0u));
      return reached;
   }

#if NBL_NEE_SAMPLES_HERE
   // visibility of a request, shared by the megakernel and the wavefront NEE stage
   static bool traceVisibility(NBL_CONST_REF_ARG(SShadowRequest) req)
   {
// two-ray visibility is OBB-only, triangle leaf modes always take the single bounded ray
#if NBL_NEE_SINGLE_RAY || NBL_NEE_LEAF_MODE != 0
      return traceShadowRequest(req);
#else // NBL_NEE_SINGLE_RAY
      // ray 1: closest-hit on the emitter's own geometry, rejects directions it doesn't cover and finds the lit-point distance
      const nee::SEmitterRayQueryRecord emitterRay = nee::SEmitterRayQueryRecord::load(req.emitterID);
      float32_t                         shadowDist;
   #if NBL_NEE_ANALYTIC_BOX_HIT
      if (emitterRay.fillsBox != 0u)
      {
         // the light is its own box, so where the direction enters the box is the lit point and no ray query is needed
         shadowDist = nee::SOBBEmitter::create(req.emitterID, req.origin).frontHitDistance(req.dir);
         if (!(shadowDist > 0.f))
            return false;
      }
      else
   #endif // NBL_NEE_ANALYTIC_BOX_HIT
      {
         nbl::hlsl::spirv::RayQueryKHR q1;
         // tlasSlot is divergent across the subgroup, so the AS-array index needs NonUniform
         nbl::hlsl::spirv::rayQueryInitializeKHR(q1,
            gTLASes[NonUniformResourceIndex(emitterRay.tlasSlot)],
            spv::RayFlagsOpaqueKHRMask,
            0xffu,
            emitterRay.transformPoint(req.origin),
            0.f,
            emitterRay.transformDirection(req.dir),
            nbl::hlsl::numeric_limits<float32_t>::max);
         while (nbl::hlsl::spirv::rayQueryProceedKHR(q1)) {}
         if (nbl::hlsl::spirv::rayQueryGetIntersectionTypeKHR(q1, 1u) == 0u)
            return false;
         shadowDist = nbl::hlsl::spirv::rayQueryGetIntersectionTKHR(q1, 1u);
      }
      neeStatsAdd(NeeStatsLightHit, 1u);

      // ray 2: the scene, ending just short of the lit point so the light itself is never hit; any hit is an occluder, so the
      // first one ends the traversal and no hit identity is needed. The 2^-16 band absorbs ray-1/scene transform rounding.
      nbl::hlsl::spirv::RayQueryKHR q2;
      nbl::hlsl::spirv::rayQueryInitializeKHR(
         q2, gTLASes[0], spv::RayFlagsOpaqueKHRMask | spv::RayFlagsTerminateOnFirstHitKHRMask, 0xffu, req.origin, 0.f, req.dir, shadowDist * (1.0f - hlsl::exp2(-16.f)));
      while (nbl::hlsl::spirv::rayQueryProceedKHR(q2)) {}
      neeStatsAdd(NeeStatsTraced, 1u);
      const bool visible = nbl::hlsl::spirv::rayQueryGetIntersectionTypeKHR(q2, 1u) == 0u;
      neeStatsAdd(NeeStatsConfirmed, hlsl::select(visible, 1u, 0u));
      neeStatsAdd(NeeStatsHitNoContrib, hlsl::select(visible, hlsl::select(any(req.contribution > spectral_type(0, 0, 0)), 0u, 1u), 0u));
      return visible;
#endif // NBL_NEE_SINGLE_RAY
   }

   // sampleNEE plus its shadow ray: the contribution (throughput, BSDF, emission, MIS weight and 1/pdf folded in), 0 unless visible
   spectral_type forwardNEE(const float32_t3 hitPos,
      const float32_t                        shadowOffset,
      const float32_t3                       shadingNormal,
      NBL_CONST_REF_ARG(ray_dir_info_t) V,
      NBL_CONST_REF_ARG(brdf_t) diffuse,
      const spectral_type throughput,
      const float32_t3    randNEE,
      const float32_t3    randNEE2)
   {
      const SShadowRequest req     = sampleNEE(hitPos, shadowOffset, shadingNormal, V, diffuse, throughput, randNEE, randNEE2);
      const bool           visible = req.valid && traceVisibility(req);
      neeVarianceAdd(hlsl::select(visible, nee::luma(req.contribution), 0.f), hitPos);
      if (!visible)
         return spectral_type(0, 0, 0);
      return req.contribution;
   }
#endif // NBL_NEE_SAMPLES_HERE

   // emission on a BSDF-sampled hit, deweighted against NEE; otherTechniqueHeuristic is 1/bsdfWeight of the previous bounce
   spectral_type backwardNEE(const uint32_t emitterIdx, const float32_t3 currentHitPos, const float32_t otherTechniqueHeuristic, const spectral_type throughput)
   {
      if (!hlsl::select(emitterIdx < NonEmitterCustomIndex, gScene.init.pEmitters != 0, false))
         return spectral_type(0, 0, 0);

      float32_t3 emission = loadEmitterRadiance(emitterIdx);
// the wavefront raygen compiles the deweight out, its emission stage runs it
#if NBL_MIS_MODE == NBL_MIS_MODE_BOTH && NBL_NEE_SAMPLES_HERE
      if (otherTechniqueHeuristic > MISWeightThreshold)
      {
         // the previous bounce's NEE cached its pick's selection pdf, any other emitter pays the backward climb
         float32_t emitterSelectBackPdf = prevNeeSelectionPdf;
         if (emitterIdx != prevNeeEmitterID)
            emitterSelectBackPdf = nee::emitterSelectBackPdf(emitterIdx, prevShadingHitPos, prevShadingNormal);
         if (emitterSelectBackPdf > 0.f)
         {
            // power heuristic against the NEE pdf of the arrival direction from the previous shading point, none when NEE could not have produced it
            const float32_t3 d        = currentHitPos - prevShadingHitPos;
            const float32_t  dist     = hlsl::length(d);
            const float32_t  dirProto = nee::SEmitterDirectionSampler::backwardWeight(emitterIdx, prevShadingHitPos, prevShadingNormal, d / dist, dist);
            if (dirProto > 0.f)
            {
               // neePdf / bsdfPdf, an infinite ratio deweights to 0 without a NaN
               const float32_t weightRatio = emitterSelectBackPdf * dirProto * otherTechniqueHeuristic;
               const float32_t deweight    = 1.f / (1.f + weightRatio * weightRatio);
               assert(!hlsl::isinf(deweight));
               emission *= deweight;
            }
         }
      }
#endif
      return emission * throughput;
   }

   // env-map radiance, deweighted against the sun-cone NEE technique
   static SEnvSample shadeEnvmap(const float32_t3 L, const float otherTechniqueHeuristic)
   {
      SEnvSample _sample = sampleEnv(L); // TODO: L might need to have a spread factor
#if NBL_MIS_MODE == NBL_MIS_MODE_BOTH
      if (otherTechniqueHeuristic > MISWeightThreshold)
      {
         const float32_t neePdf      = hlsl::select(hlsl::dot(L, sunDir) > sunConeHalfAngleCos, 1.f, 0.f) / (2.f * numbers::pi<float32_t> * (1.f - sunConeHalfAngleCos));
         const float32_t weightRatio = neePdf * otherTechniqueHeuristic;
         _sample.color /= 1.f + weightRatio * weightRatio;
      }
#endif
      return _sample;
   }

   // the last NEE pick and its selection pdf, a free backward pdf when the next bounce hits the same emitter
   uint32_t  prevNeeEmitterID;
   float32_t prevNeeSelectionPdf;
   // the previous shading vertex, for the emission deweight
   float32_t3 prevShadingHitPos;
   float32_t3 prevShadingNormal;
};

} // namespace this_example
} // namespace nbl

#endif
