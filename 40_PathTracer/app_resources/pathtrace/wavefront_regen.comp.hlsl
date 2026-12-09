// Wavefront Both regeneration: paths that ended last iteration (D) go to their pixel's finished samples, then camera paths for claimed tickets are appended to E_p up to poolSize live.

#include "wavefront_stage.hlsl"

[shader("compute")]
[numthreads(WavefrontKernels::WorkgroupSize, 1, 1)]
void wavefrontRegenMain(uint32_t3 dispatchId: SV_DispatchThreadID)
{
   const SWavefrontStage       stage        = SWavefrontStage::load();
   const SWavefrontPoolContext ctx          = stage.ctx;
   WavefrontAppendBuffers      appends      = stage.appends;
   const uint32_t              parity       = stage.parity;
   const uint32_t              i            = dispatchId.x;
   // D as last iteration's extend left it
   const uint32_t              doneCount    = appends.count(WavefrontAppendBuffers::DoneParity0 + (parity ^ 1u));
   // free capacity of E_p, prep stored it before this dispatch since E_p's count grows as threads append
   const uint32_t              freeCapacity = appends.count(WavefrontAppendBuffers::RegenCapacity);

   // finish: the resolve splats finished samples in arrival order, the RWMC count never uses the path's sample index
   if (i < doneCount)
   {
      WavefrontPathRef          paths    = wavefrontDonePath(ctx, i);
      const SWavefrontPathState state    = paths.loadStateRecord();
      const uint32_t            pixel    = WavefrontPathRef::pixelOf(state);
      WavefrontPixelCounters    counters = WavefrontPixelCounters::create(ctx, pixel);
      const uint32_t            entry    = counters.takeFinishedEntry();
      if (entry < ctx.finishedPerPixel)
      {
         SWavefrontFinished finished;
         finished.color       = paths.loadColor();
         finished.primaryMiss = WavefrontPathRef::primaryMissOf(state);
         finished.aovBits     = WavefrontPathRef::aovBitsOf(state);
         WavefrontFinishedSamples::create(ctx, pixel).store(entry, finished);
      }
      counters.addInFlight(~0u);
   }
   if (i >= freeCapacity)
      return;

   // tickets walk the pixels round-robin from the frame's start, so every pixel gets at most maxSppPerDispatch new paths per frame; a refused ticket just leaves the capacity unused
   const uint32_t ticket     = appends.takeTicket();
   const uint32_t frameStart = appends.loadTickets().frameStart;
   if (ticket - frameStart >= ctx.ticketsPerFrame)
      return;
   const uint32_t         pixel    = ticket % ctx.pixelCount;
   WavefrontPixelCounters counters = WavefrontPixelCounters::create(ctx, pixel);
   const uint32_t         S        = uint32_t(pc.get16BitData().maxSppPerDispatch);
   if (counters.addInFlight(1u) >= WavefrontPixelCounters::InFlightPerSpp * S)
   {
      counters.addInFlight(~0u);
      return;
   }
   const uint32_t sampleIndex = counters.takeSampleIndex();
   if (sampleIndex >= uint32_t(pc.sensorDynamics.maxSPP))
   {
      counters.addInFlight(~0u);
      return;
   }

   // camera ray, exactly as the inline raygen draws it
   const uint32_t2 renderSize = uint32_t2(gSensor.renderSize);
   const uint32_t2 coord      = uint32_t2(pixel % renderSize.x, pixel / renderSize.x);
   randgen_t         randgen      = createPixelRandgen(uint16_t2(coord));
   const float32_t3  randVec      = randgen(0u, sampleIndex);
   const float32_t2  pixelSizeNDC = promote<float32_t2>(2.f) / float32_t2(renderSize);
   const SPrimaryRay primary      = genPrimaryRay(pc.sensorDynamics, pixelSizeNDC, float32_t2(coord) * pixelSizeNDC - promote<float32_t2>(1.f), float16_t2(randVec.xy), 1u);

   SWavefrontPath path;
   path.rayOrigin               = primary.ray.origin;
   path.primaryMiss             = false;
   path.rayDir                  = primary.ray.direction.getDirection();
   path.depth                   = 1u;
   path.throughput              = float32_t3(1, 1, 1);
   path.otherTechniqueHeuristic = 0.f;
   path.color                   = float32_t3(0, 0, 0);
   path.rng                     = randgen.rng.stateHolder.state;
   // NextEventEstimator::create()'s defaults; the depth-1 deweight never reads them, so their words carry the primary ray's tMin and any-hit xi
   path.prevShadingNormal       = float32_t3(0, 1, 0);
   path.primaryTMin             = primary.tMin;
   path.primaryXi               = randVec.z;
   path.prevNeeEmitterID        = ~0u;
   path.prevNeeSelectionPdf     = 0.f;
   path.aovVector               = float32_t3(0, 0, 1);
   path.pixel                   = pixel;
   path.sampleIndex             = sampleIndex;
   wavefrontStreamPath(ctx, parity, appends.appendToStream(parity)).store(path);
}
