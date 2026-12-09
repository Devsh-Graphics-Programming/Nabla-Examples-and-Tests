// Wavefront NEE-sample stage: picks the light sample for one hit and traces its shadow ray.

#include "wavefront_stage.hlsl"
#include "next_event_estimator.hlsl"

// one NeeRef per thread, any bounce; everything comes from the pre-bounce path E_p[src] and its hit H[src], the cache and a visible sample's contribution go to the target path
[shader("compute")]
[numthreads(WavefrontKernels::WorkgroupSize, 1, 1)]
void wavefrontNeeSampleMain(uint32_t3 dispatchId: SV_DispatchThreadID)
{
   const uint32_t parity = pc.wavefrontParity();
   uint32_t       src;
   uint32_t       target;
   SWavefrontPath path;
   SWavefrontHit  hit;
   // scoped so the context is not live across sampleNEE, it is reloaded for the target below
   {
      const SWavefrontPoolContext ctx     = loadPoolContext(pc.pWavefrontContext);
      WavefrontAppendBuffers      appends = WavefrontAppendBuffers::create(ctx);
      const uint32_t              i       = dispatchId.x;
      if (i >= appends.count(WavefrontAppendBuffers::Nee))
         return;
      const SWavefrontNeeRef ref = appends.loadNeeRef(i);
      src                        = ref.src;
      target                     = ref.target;
      path                       = wavefrontStreamPath(ctx, parity, src).load();
      hit                        = WavefrontHitRef::at(ctx, src).load();
   }

   // the bounce's stream: randBRDF's two advances come before the NEE pair, as shade drew them
   randgen_t randgen = createRandgen(path.rng);
   randgen.rng();
   randgen.rng();
   const uint16_t   sequenceProtoDim = bounceSequenceDim(path.depth);
   const float32_t3 randNEE          = randgen(sequenceProtoDim + uint16_t(1), path.sampleIndex);
   const float32_t3 randNEE2         = randgen(sequenceProtoDim + uint16_t(2), path.sampleIndex);

   const float32_t offsetMagnitude = selfIntersectionOffset(hit.hitPos, path.rayOrigin);

   using NEE = NextEventEstimator;
   const NEE::brdf_t diffuse = nee::createDiffuse();
   NEE::ray_dir_info_t V;
   V.setDirection(-path.rayDir);
   // sampleNEE only overwrites the selection cache when it finds a candidate, otherwise the target keeps the copy extend gave it
   NEE nee                       = NEE::create();
   nee.prevNeeEmitterID          = NonEmitterCustomIndex;
   // unit throughput keeps it out of the sampler build's registers, it is reapplied from E_p[src] after the trace
   const NEE::SShadowRequest req = nee.sampleNEE(hit.hitPos, offsetMagnitude, hit.shadingNormal, V, diffuse, NEE::spectral_type(1, 1, 1), randNEE, randNEE2);
   const SWavefrontPoolContext ctx        = loadPoolContext(pc.pWavefrontContext);
   WavefrontPathRef            targetPath = wavefrontTargetPath(ctx, parity, target);
   const bool                  storeCache = nee.prevNeeEmitterID != NonEmitterCustomIndex;
   // the cache write keeps the target's AOV byte, loaded before the shadow ray so traversal hides its latency
   uint32_t neeEmitterAovBits = 0u;
   if (storeCache)
      neeEmitterAovBits = targetPath.loadNeeEmitterAovBits();
   // the shadow ray right here: warps tracing it overlap warps still sampling, as inline gets for free, instead of a separate RT-bound pass
   const bool visible = req.valid && NEE::traceVisibility(req);
   // qualified because the local estimator is also named nee
   neeVarianceAdd(hlsl::select(visible, nbl::this_example::nee::luma(req.contribution), 0.f), hit.hitPos);
   if (visible)
   {
      const float32_t3 throughput = unpackHalf3(wavefrontStreamPath(ctx, parity, src).throughput().deref().throughputBsdfPdf.load());
      targetPath.addColor(float32_t3(req.contribution) * throughput * surfaceAlbedo());
   }
   if (storeCache)
      targetPath.storeNeeCache(nee.prevNeeEmitterID, nee.prevNeeSelectionPdf, neeEmitterAovBits);
}
