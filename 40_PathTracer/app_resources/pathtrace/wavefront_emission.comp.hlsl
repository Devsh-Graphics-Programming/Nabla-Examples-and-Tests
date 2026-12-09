// Wavefront Both emission deweight: light hits whose emission needs the NEE MIS weight, from the pre-bounce path E_p[src] and its hit H[src].

#include "wavefront_stage.hlsl"
#include "next_event_estimator.hlsl"
#include "emitter_resolve.hlsl"

[shader("compute")]
[numthreads(WavefrontKernels::WorkgroupSize, 1, 1)]
void wavefrontEmissionMain(uint32_t3 dispatchId: SV_DispatchThreadID)
{
   const SWavefrontStage       stage   = SWavefrontStage::load();
   const SWavefrontPoolContext ctx     = stage.ctx;
   WavefrontAppendBuffers      appends = stage.appends;
   const uint32_t              parity  = stage.parity;
   const uint32_t              i       = dispatchId.x;
   if (i >= appends.count(WavefrontAppendBuffers::Emission))
      return;
   const SWavefrontEmissionRef ref  = appends.loadEmissionRef(i);
   const SWavefrontPath        path = wavefrontStreamPath(ctx, parity, ref.src).load();
   const SWavefrontHit         hit  = WavefrontHitRef::at(ctx, ref.src).load();

   NextEventEstimator nee      = NextEventEstimator::create();
   nee.prevNeeEmitterID        = path.prevNeeEmitterID;
   nee.prevNeeSelectionPdf     = path.prevNeeSelectionPdf;
   // the previous shading point up to its ~1e-6 relative self-intersection offset
   nee.prevShadingHitPos       = path.rayOrigin;
   nee.prevShadingNormal       = path.prevShadingNormal;
   const uint32_t   emitterIdx = resolveHitEmitterID(ref.geometryKey, ref.primitiveID);
   const float32_t3 weighted   = float32_t3(nee.backwardNEE(emitterIdx, hit.hitPos, path.otherTechniqueHeuristic, NextEventEstimator::spectral_type(path.throughput)));
   wavefrontTargetPath(ctx, parity, ref.target).addColor(weighted);
}
