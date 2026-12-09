#include "common.hlsl"
#include "renderer/shaders/bda_accessors.hlsl"
#include "next_event_estimator.hlsl"
#include "emitter_resolve.hlsl"
#include "accumulation.hlsl"
#include "raygen_common.hlsl"

#if NBL_WAVEFRONT
#error "the wavefront raygen lives in wavefront_beauty.hlsl"
#endif

[[vk::push_constant]] SBeautyPushConstants pc;

[shader("raygeneration")]
void raygen()
{
   const uint16_t3 launchID = uint16_t3(spirv::LaunchIdKHR);
   const SBeautyPushConstants::S16BitData unpacked16BitPC = pc.get16BitData();

   // Take n samples per frame
   // TODO: establish min/max - adaptive sampling
   SPixelSamplingInfo samplingInfo = advanceSampleCount(launchID, unpacked16BitPC.maxSppPerDispatch, uint16_t(pc.sensorDynamics.keepAccumulating), pc.sensorDynamics.maxSPP);
   // took max samples
   const uint32_t endSample        = samplingInfo.newSampleCount;
   const uint32_t samplesThisFrame = endSample - samplingInfo.firstSample;
   gAccumulationCoord              = launchID;
   if (samplesThisFrame == 0)
      return;

   // TODO: possible SER point if doing variable spp
   //spirv::reorderThreadWithHintEXT<uint32_t>(hlsl::min<uint32_t>(samplesThisFrame,1),1);

   // weight for non RWMC contribution
   const float16_t newSamplesOverTotal = _static_cast<float16_t>(_static_cast<float32_t>(samplesThisFrame) * samplingInfo.rcpNewSampleCount);
   const float16_t rcpSamplesThisFrame = float16_t(1) / _static_cast<float16_t>(samplesThisFrame);

   float16_t              transparency = 0.f;
   SArbitraryOutputValues aovs;
   aovs.clear();

   // Held live across the path-tracing loop; summed per sample, written to gBeauty as an fp32 mean
   // after the loop (alongside the per-sample RWMC cascade splat).
   float32_t3 referenceFrameSum = float32_t3(0, 0, 0);
   NBL_HLSL_LOOP
   for (uint32_t sampleIndex = samplingInfo.firstSample; sampleIndex != endSample;)
   {
      // per-sample restart: the scramble state advances per fetch, carrying it over de-stratifies the Sobol dims
      decltype(samplingInfo.randgen) randgen = samplingInfo.randgen;
      // For RWMC to work, every sample must be splatted individually
      spectral_t color;

      using NEE                  = nbl::this_example::NextEventEstimator;
      using quotient_weight_type = nbl::hlsl::sampling::quotient_and_weight<NEE::spectral_type, float>;
      // a little bit of persistent state
      spirv::HitObjectEXT hitObject;
      {
         // fetch random variable from memory
         const float32_t3 randVec = randgen(0u, sampleIndex);
         // TODO: motion blur and lens DOF triplet

         // get our NDC coordinates and ray
         const float32_t2 pixelSizeNDC = promote<float32_t2>(2.f) / float32_t2(spirv::LaunchSizeKHR.xy);
         const float32_t2  NDC          = float32_t2(launchID.xy) * pixelSizeNDC - promote<float32_t2>(1.f);
         const SPrimaryRay primary      = genPrimaryRay(pc.sensorDynamics, pixelSizeNDC, NDC, float16_t2(randVec.xy), spirv::LaunchSizeKHR.z);
         const SRay        ray          = primary.ray;

         // TODO: possible SER point, sorting by ray direction
         //spirv::reorderThreadWithHintEXT<uint32_t>(,);

         [[vk::ext_storage_class(spv::StorageClassRayPayloadKHR)]] SAnyHitRetval payload;
         const float                                                             tMax = pc.sensorDynamics.tMax;
         payload.init(randVec.z, tMax);
         spirv::hitObjectTraceRayEXT(hitObject, gTLASes[0], spv::RayFlagsOpaqueKHRMask, 0xff, ESBTO_PATH, 0u, 0u, ray.origin, primary.tMin, ray.direction.getDirection(), tMax, payload);
         // TODO: do something with the payload's reported transparency
      }
      const bool       primaryMissed = spirv::hitObjectIsMissEXT(hitObject);
      const float32_t3 primaryRayDir = spirv::hitObjectGetWorldRayDirectionEXT(hitObject);

      if (primaryMissed)
      {
         const SEnvSample _sample = NEE::shadeEnvmap(primaryRayDir, 0.f);
         color                    = float16_t3(_sample.color);
         aovs                     = aovs + _sample.aov * rcpSamplesThisFrame;
         transparency += rcpSamplesThisFrame;
      }
      else // trace further rays
      {
         //
         MaxContributionEstimator contribEstimator           = MaxContributionEstimator::create(unpacked16BitPC.rrThroughputWeights);
         const uint16_t           lastPathDepth              = _static_cast<uint16_t>(pc.sensorDynamics.lastPathDepth);
         const uint16_t           lastNoRussianRouletteDepth = _static_cast<uint16_t>(pc.sensorDynamics.lastNoRussianRouletteDepth);
         //
         color                                                         = spectral_t(0, 0, 0);
         spectral_t                            throughput              = spectral_t(1, 1, 1);
         float32_t                             otherTechniqueHeuristic = 0.f;
         NEE                                   neeEstimator            = NEE::create();
         SAOVThroughputs                       aovThroughput;
         aovThroughput.clear(rcpSamplesThisFrame);
         NBL_HLSL_LOOP
         for (uint16_t depth = 1; true; depth++) // ideally peel this loop once
         {
            // TODO: get the material ID and UVs

            // TODO: preserve spread metrics
            NEE::ray_dir_info_t V;
            // minus because of transmission
            V.setDirection(-spirv::hitObjectGetWorldRayDirectionEXT(hitObject));

            SClosestHitRetval closestInfo = SClosestHitRetval::create(hitObject);
            const float32_t   GdotV       = hlsl::dot(V.getDirection(), closestInfo.geometricNormal);
            // TODO: only for twosided materials
            closestInfo.geometricNormal *= sign(GdotV);

            float32_t3 shadingNormal = closestInfo.geometricNormal;

            // TODO: possible SER point based on NEE status, and material flags

            // TODO: get AoVs from material and emission
            SAOVThroughputs nextThroughput;
            nextThroughput.clear(0.f);
            SArbitraryOutputValues aovContrib;
            aovContrib.albedo = float16_t3(1, 1, 1);
            aovContrib.normal = float16_t3(shadingNormal);
            // obtain full next
            nextThroughput = aovThroughput * nextThroughput;
            // already premultiplied by next throughput complement
            aovs          = aovs + aovContrib * (aovThroughput - nextThroughput);
            aovThroughput = nextThroughput;

            // Emission shading: resolve the hit's emitter ID from the per-geometry aux map
            // (instanceCustomIndex is a base, not the emitter ID); NonEmitterCustomIndex if non-emissive.
            {
               const uint32_t emitterIdx = resolveHitEmitterID(closestInfo.instancedGeometryID, closestInfo.primitiveID);
               color += neeEstimator.backwardNEE(emitterIdx, closestInfo.hitPos, otherTechniqueHeuristic, throughput);
            }

            // TODO: SER point: Russian roulette / termination > Material Flags/Lengths > Material ID

            // to keep path depths equal for NEE and BxDF sampling, we can't continue and do NEE
            if (depth == lastPathDepth)
               break;

            // TODO: embed a bit in the material stream whether:
            // 1. anisotropic interaction is needed
            // 2. whether luma contribution hint is needed
            NEE::isotropic_interaction_t interaction = NEE::isotropic_interaction_t::create(V, shadingNormal, throughput);

            const NEE::brdf_t diffuse = nee::createDiffuse();
            // the OrenNayar eval is cos/pi WITHOUT albedo; apply it to BOTH the NEE direct
            // contribution and the BSDF-continuation throughput
            const float32_t3 albedo = surfaceAlbedo();

            // get next random number, compensate for the triplets ray generation used
            const uint16_t sequenceProtoDim = bounceSequenceDim(depth);
            float32_t3     randBRDF         = randgen(sequenceProtoDim, sampleIndex);

            // TODO: start at 0 or numeric_limits::min?
            const float32_t tMin = 0.f;
            // should the offset be the same for NEE and Path Continuation?
            const float      offsetMagnitude = selfIntersectionOffset(closestInfo.hitPos, spirv::hitObjectGetWorldRayOriginEXT(hitObject));
            const float32_t3 newRayOrigin    = closestInfo.hitPos + closestInfo.geometricNormal * offsetMagnitude;

            // perform NEE
            const float32_t neeProb = 1.f;
#if NBL_MIS_MODE != NBL_MIS_MODE_BXDF_ONLY
            if (gScene.init.pEmitters != 0)
            {
               const float32_t3 randNEE  = randgen(sequenceProtoDim + uint16_t(1), sampleIndex);
               const float32_t3 randNEE2 = randgen(sequenceProtoDim + uint16_t(2), sampleIndex);

               // forwardNEE owns the shadow ray, an occluded sample contributes 0
               color += neeEstimator.forwardNEE(closestInfo.hitPos, offsetMagnitude, shadingNormal, V, diffuse, throughput, randNEE, randNEE2) * albedo;
            }
#endif // NBL_MIS_MODE != NBL_MIS_MODE_BXDF_ONLY

#if NBL_MIS_MODE == NBL_MIS_MODE_NEE_ONLY
            // Direct-only: stop before BSDF sampling so only camera-visible emission + NEE contribute.
            break;
#endif

            // TODO: perform shading
            NEE::light_sample_t bxdfSample;
            {
               //
               typename NEE::brdf_t::isocache_type cache;
               bxdfSample = diffuse.generate(interaction, randBRDF.xy, cache);
               // Do I need to check `_sample.isValid()` myself before calling `forwardWeight`?
               const quotient_weight_type qAw           = diffuse.quotientAndWeight(bxdfSample, interaction, cache);
               const float                forwardWeight = qAw.weight();
               if (forwardWeight < MinBxDFWeight)
                  break;

               throughput = throughput * qAw.quotient() * albedo;

               // TODO: include neeProb here
               otherTechniqueHeuristic = 1.f / forwardWeight;
            }
            // the next bounce's emission deweight needs the NEE pdf from this vertex
            neeEstimator.prevShadingHitPos = closestInfo.hitPos;
            neeEstimator.prevShadingNormal = shadingNormal;

            // to keep path depths equal for NEE and BxDF sampling, we
            if (contribEstimator.surviveRussianRoulette(throughput, depth <= lastNoRussianRouletteDepth, randBRDF.z))
            {
               // continue the path
               {
                  const float32_t3                                                        L = bxdfSample.getL().getDirection();
                  [[vk::ext_storage_class(spv::StorageClassRayPayloadKHR)]] SAnyHitRetval contPayload;
                  contPayload.init(randBRDF.z);
                  spirv::hitObjectTraceRayEXT(hitObject, gTLASes[0], spv::RayFlagsOpaqueKHRMask, 0xff, ESBTO_PATH, 0u, 0u, newRayOrigin, tMin, L, hlsl::numeric_limits<float32_t>::max, contPayload);
#if NBL_PT_SER_REORDER
                  spirv::reorderThreadWithHitObjectEXT<uint32_t>(hitObject, 0u, 0u);
#endif
                  const bool       bounceMissed = spirv::hitObjectIsMissEXT(hitObject);
                  const float32_t3 bounceRayDir = spirv::hitObjectGetWorldRayDirectionEXT(hitObject);
                  // TODO: do something with the payload's reported transparency
                  if (bounceMissed)
                  {
                     const SEnvSample _sample = NEE::shadeEnvmap(bounceRayDir, otherTechniqueHeuristic);
                     color += float16_t3(_sample.color * throughput);
                     aovs = aovs + _sample.aov * aovThroughput;
                     transparency += aovThroughput.transparency;
                     break;
                  }
               }
            }
            // a failed roulette ends the path, falling through would re-shade the same hit
            else
               break;
         }
      }
      // first sample clears the RWMC; can't use pc.keepAccumulating because of variable sampling
      referenceFrameSum += float32_t3(color);
      const bool doClear = (sampleIndex++) == 0;
      // don't precompute `rwmc::CascadeAccumulator<CCascades>::create(gSensor.splatting)` and keep it
      // as live state, it will spill anyway
      rwmc::CascadeAccumulator<CCascades> colorAcc = rwmc::CascadeAccumulator<CCascades>::create(gSensor.splatting, doClear);
      colorAcc.addSample(_static_cast<uint16_t>(sampleIndex), accum_t(color));
   }
   // firstSample == 0 is a fresh start
   const bool hasHistory = samplingInfo.firstSample != 0u;
   accumulateBeautyMean(launchID, referenceFrameSum, samplesThisFrame, samplingInfo.rcpNewSampleCount, hasHistory);
   accumulateAovs(launchID, aovs, transparency, newSamplesOverTotal, hasHistory);
}

// TODO: Anyhit transparency will come from the Material Compiler
