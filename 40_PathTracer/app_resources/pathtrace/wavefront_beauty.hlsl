// Wavefront extend + shade raygen: one thread per E_p entry traces and shades, the path moves on to E_{1-p} or D

#include "common.hlsl"
#include "next_event_estimator.hlsl"
#include "emitter_resolve.hlsl"
#include "raygen_common.hlsl"
#if NBL_WAVEFRONT_SER_HINT
#define NBL_WAVEFRONT_SCALAR_ALLOC 1
#endif // NBL_WAVEFRONT_SER_HINT
#include "renderer/shaders/pathtrace/wavefront_pool_layout.hlsl"

#if !NBL_WAVEFRONT
#error "the wavefront extend raygen needs NBL_WAVEFRONT"
#endif // !NBL_WAVEFRONT

[[vk::push_constant]] SBeautyPushConstants pc;

[shader("raygeneration")]
void raygen()
{
   using NEE = nbl::this_example::NextEventEstimator;
   // before the trace only what it needs (three context members, the ray, the depth word); anything used after it stays live across it and caps the raygen's occupancy
   const uint64_t ctxAddress = pc.pWavefrontContext;
   const uint32_t parity     = pc.wavefrontParity();
   const uint32_t i          = spirv::LaunchIdKHR.y * WavefrontExtendTraces::Width + spirv::LaunchIdKHR.x;
   hlsl::bda::__ptr<SWavefrontPoolContext> ctxPtr = hlsl::bda::__ptr<SWavefrontPoolContext>::create(ctxAddress);
   if (i >= WavefrontAppendBuffers::headerAt(ctxPtr.deref().appendHeaders.load(), WavefrontAppendBuffers::Stream0 + parity).deref().count.load())
      return;
   const uint32_t   poolSize = ctxPtr.deref().poolSize.load();
   WavefrontPathRef paths    = WavefrontPathRef::at(ctxPtr.deref().pathStreams.load() + uint64_t(parity) * poolSize * WavefrontPathRef::PathSize, poolSize, i);
   bool                                                                    primary;
   spirv::HitObjectEXT                                                     hitObject;
   [[vk::ext_storage_class(spv::StorageClassRayPayloadKHR)]] SAnyHitRetval payload;
   {
      const SWavefrontPathRay   ray   = paths.loadRayRecord();
      const SWavefrontPathState state = paths.loadStateRecord();
      primary                         = WavefrontPathRef::depthOf(state) == 1u;
      const float32_t tMin            = hlsl::select(primary, asfloat(paths.color().deref().prevNormalOrPrimaryTMin.load()), 0.f);
      const float32_t tMax            = hlsl::select(primary, pc.sensorDynamics.tMax, hlsl::numeric_limits<float32_t>::max);
#if NBL_WAVEFRONT_SER_HINT
      // SER only pays off under 8 key bits: 3+3 bits of octahedral direction, the compacted stream already keeps origins near pixel order
      spirv::reorderThreadWithHintEXT<uint32_t>(((ray.direction >> 13) & 0x7u) | ((ray.direction >> 26) & 0x38u), 6u);
#endif // NBL_WAVEFRONT_SER_HINT
      payload.init(hlsl::select(primary, asfloat(state.neePdfOrPrimaryXi), 0.f), tMax);
      spirv::hitObjectTraceRayEXT(hitObject, gTLASes[0], spv::RayFlagsOpaqueKHRMask, 0xff, ESBTO_PATH, 0u, 0u, ray.origin, tMin, unpackOct16(ray.direction), tMax, payload);
   }

   // the BLAS vertex fetch goes first so its latency overlaps the path loads below instead of queueing behind them
   const bool        isMiss = spirv::hitObjectIsMissEXT(hitObject);
   SClosestHitRetval closestInfo;
   if (!isMiss)
      closestInfo = SClosestHitRetval::create(hitObject);

   // after the trace: the context and the path's records, only the fields shading touches get decoded, the rest passes through packed
   const SWavefrontPoolContext ctx            = loadPoolContext(ctxAddress);
   WavefrontAppendBuffers      appends        = WavefrontAppendBuffers::create(ctx);
   SWavefrontPathRay           ray            = paths.loadRayRecord();
   SWavefrontPathColor         color          = paths.loadColorRecord();
   SWavefrontPathThroughput    throughput     = paths.loadThroughputRecord();
   SWavefrontPathState         state          = paths.loadStateRecord();
   const float32_t3            rayDir         = unpackOct16(ray.direction);
   float32_t3                  radiance       = color.color;
   float32_t3                  pathThroughput = unpackHalf3(throughput.throughputBsdfPdf);
   // the throughput record carries the BSDF pdf, inf at depth 1 where the heuristic is 0
   const float32_t             heuristic      = 1.f / f16tof32(throughput.throughputBsdfPdf.y >> 16);

   if (isMiss)
   {
      radiance += NEE::shadeEnvmap(rayDir, heuristic).color * pathThroughput;
      color.color = radiance;
      WavefrontPathRef::setPrimaryMiss(state, primary);
      if (primary)
         WavefrontPathRef::setAov(state, rayDir);
      wavefrontDonePath(ctx, appends.appendIndex(WavefrontAppendBuffers::DoneParity0 + parity)).storePacked(ray, color, throughput, state);
      return;
   }

   closestInfo.geometricNormal *= sign(hlsl::dot(-rayDir, closestInfo.geometricNormal));
   const float32_t3 hitPos        = closestInfo.hitPos;
   const float32_t3 shadingNormal = closestInfo.geometricNormal;
   const uint32_t   geometryKey   = closestInfo.instancedGeometryID;

   // emission: a non-trivial MIS deweight builds a silhouette + pyramid, so those rare hits go to their own kernel
   const uint32_t emitterIdx    = resolveHitEmitterID(geometryKey, closestInfo.primitiveID);
   bool           needsDeweight = false;
   if (hlsl::select(emitterIdx < nbl::this_example::NonEmitterCustomIndex, gScene.init.pEmitters != 0, false))
   {
      needsDeweight = heuristic > NEE::MISWeightThreshold;
      // no deweight below the threshold; backwardNEE would compile the whole deweight path in here
      if (!needsDeweight)
         radiance += loadEmitterRadiance(emitterIdx) * pathThroughput;
   }
   if (primary)
      WavefrontPathRef::setAov(state, shadingNormal);

   // to keep path depths equal for NEE and BxDF sampling, lastPathDepth only collects emission
   const uint32_t depth       = WavefrontPathRef::depthOf(state);
   const bool     atLastDepth = depth == uint32_t(pc.sensorDynamics.lastPathDepth);
   const bool     doesNee     = hlsl::select(atLastDepth, false, gScene.init.pEmitters != 0);
   // NEE and the deweight rebuild their inputs from E_p[i] (left intact until next iteration) and this hit
   if (hlsl::select(doesNee, true, needsDeweight))
      WavefrontHitRef::at(ctx, i).store(hitPos, shadingNormal);

   bool alive = !atLastDepth;
   if (alive)
   {
      randgen_t        randgen  = createRandgen(throughput.rng);
      const float32_t3 randBRDF = randgen(bounceSequenceDim(depth), WavefrontPathRef::sampleIndexOf(state));
      // the NEE pair's fetches, NEE-sample replays them from E_p[i]'s rng so later bounces read the same stream as inline
      if (doesNee)
      {
         randgen.rng();
         randgen.rng();
         randgen.rng();
         randgen.rng();
      }

      NEE::ray_dir_info_t V;
      V.setDirection(-rayDir);
      const NEE::isotropic_interaction_t interaction = NEE::isotropic_interaction_t::create(V, shadingNormal, NEE::spectral_type(pathThroughput));
      const NEE::brdf_t                                                         diffuse = nee::createDiffuse();
      typename NEE::brdf_t::isocache_type                                       cache;
      const NEE::light_sample_t                                                 bxdfSample = diffuse.generate(interaction, randBRDF.xy, cache);
      const nbl::hlsl::sampling::quotient_and_weight<NEE::spectral_type, float> qAw        = diffuse.quotientAndWeight(bxdfSample, interaction, cache);

      const float32_t offsetMagnitude = selfIntersectionOffset(hitPos, ray.origin);
      alive = qAw.weight() >= MinBxDFWeight;
      if (alive)
      {
         pathThroughput = pathThroughput * float32_t3(qAw.quotient()) * surfaceAlbedo();
         // a failed roulette ends the path (the inline loop falls through and re-shades instead)
         MaxContributionEstimator contribEstimator = MaxContributionEstimator::create(pc.get16BitData().rrThroughputWeights);
         float32_t                rrXi             = randBRDF.z;
         alive = contribEstimator.surviveRussianRoulette(pathThroughput, depth <= uint32_t(pc.sensorDynamics.lastNoRussianRouletteDepth), rrXi);
      }
      // next ray, previous normal, throughput and the BSDF pdf (1/heuristic), the advanced rng
      ray.origin                    = hitPos + shadingNormal * offsetMagnitude;
      ray.direction                 = packOct16(bxdfSample.getL().getDirection());
      color.prevNormalOrPrimaryTMin = packOct16(shadingNormal);
      const uint32_t2 tp            = packHalf3(pathThroughput);
      throughput.throughputBsdfPdf  = uint32_t2(tp.x, tp.y | (f32tof16(qAw.weight()) << 16));
      throughput.rng                = randgen.rng.stateHolder.state;
   }
   color.color = radiance;

   // the path's next home: compacted into E_{1-p} to keep going, or D to be finalized after this iteration's emission and NEE adds
   uint32_t target;
   if (alive)
   {
      state.pixelDepth += 1u << WavefrontPathRef::PixelBits;
      target            = appends.appendToStream(parity ^ 1u);
      wavefrontStreamPath(ctx, parity ^ 1u, target).storePacked(ray, color, throughput, state);
   }
   else
   {
      const uint32_t doneIndex = appends.appendIndex(WavefrontAppendBuffers::DoneParity0 + parity);
      wavefrontDonePath(ctx, doneIndex).storePacked(ray, color, throughput, state);
      target = doneIndex | WavefrontPathRef::TargetInDoneStream;
   }
   if (needsDeweight)
      appends.pushEmissionRef(i, target, geometryKey, closestInfo.primitiveID);
   if (doesNee)
      appends.pushNeeRef(i, target);
}
