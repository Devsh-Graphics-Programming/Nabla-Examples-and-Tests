// Wavefront Both resolve: splats the paths the pixel finished this frame (arrival order) into RWMC, gBeauty, the AOVs and the sample count.

#include "wavefront_stage.hlsl"
#include "accumulation.hlsl"

[shader("compute")]
[numthreads(WavefrontKernels::WorkgroupSize, 1, 1)] 
void wavefrontResolveMain(uint32_t3 groupId : SV_GroupID, uint32_t3 groupThreadId : SV_GroupThreadID)
{
   const uint32_t2 renderSize = uint32_t2(gSensor.renderSize);
   const uint32_t  tile       = WavefrontKernels::ResolveTileSize;
   const uint32_t  tilesX     = (renderSize.x + tile - 1u) / tile;
   const uint32_t2 coord      = uint32_t2((groupId.x % tilesX) * tile + groupThreadId.x % tile, (groupId.x / tilesX) * tile + groupThreadId.x / tile);
   if (any(coord >= renderSize))
      return;
   const uint16_t3 pixel = uint16_t3(uint16_t2(coord), uint16_t(0));
   gAccumulationCoord    = pixel;

   const SWavefrontPoolContext ctx             = loadPoolContext(pc.pWavefrontContext);
   const uint32_t              pixelIdx        = coord.y * renderSize.x + coord.x;
   WavefrontPixelCounters      counters        = WavefrontPixelCounters::create(ctx, pixelIdx);
   const uint32_t              finishedSamples = hlsl::min(counters.loadSamplesFinished(), ctx.finishedPerPixel);
   const bool                  keep            = bool(pc.sensorDynamics.keepAccumulating);
   const uint32_t              oldCount        = gSampleCount[pixel] * uint32_t(keep);
   if (finishedSamples == 0u)
   {
      // a clear frame whose paths all carry over still drops the old view, cascades and AOVs included since the display reads those
      if (!keep)
      {
         gSampleCount[pixel] = 0u;
         gBeauty[pixel]      = float32_t4(0, 0, 0, 1);
         rwmc::CascadeAccumulator<CCascades>::create(gSensor.splatting, true);
         Accumulator<ImageAccessor_gAlbedo> albedoAcc;
         albedoAcc.accumulate(pixel.xy, pixel.z, float16_t3(0, 0, 0), float16_t(1), false);
         Accumulator<ImageAccessor_gNormal> normalAcc;
         normalAcc.accumulate(pixel.xy, pixel.z, correctSNorm10WhenStoringToUnorm(float16_t3(0, 0, 0)), float16_t(1), false);
         if (gSensor.hideEnvironment)
         {
            Accumulator<ImageAccessor_gMask> maskAcc;
            vector<float16_t, 1>             opacity = float16_t(0);
            maskAcc.accumulate(pixel.xy, pixel.z, opacity, float16_t(1), false);
         }
      }
      return;
   }
   counters.clearFinished();
   const uint32_t newCount           = oldCount + finishedSamples;
   gSampleCount[pixel]               = newCount;
   const float32_t rcpNewSampleCount = 1.f / float32_t(newCount);
   const float16_t rcpFinished       = float16_t(1) / _static_cast<float16_t>(finishedSamples);

   WavefrontFinishedSamples samples           = WavefrontFinishedSamples::create(ctx, pixelIdx);
   float32_t3               referenceFrameSum = float32_t3(0, 0, 0);
   SArbitraryOutputValues   aovs;
   aovs.clear();
   float16_t transparency = 0.f;
   NBL_HLSL_LOOP
   for (uint32_t k = 0u; k < finishedSamples; k++)
   {
      const SWavefrontFinished entry     = samples.load(k);
      const float32_t3         aovVector = unpackOct8(entry.aovBits);
      if (entry.primaryMiss)
      {
         aovs = aovs + sampleEnv(aovVector).aov * rcpFinished;
         transparency += rcpFinished;
      }
      else
      {
         SArbitraryOutputValues aovContrib;
         aovContrib.albedo = float16_t3(1, 1, 1);
         aovContrib.normal = float16_t3(aovVector);
         aovs              = aovs + aovContrib * rcpFinished;
      }
      referenceFrameSum += entry.color;
      // the running count is arrival order, independent of the paths' RNG sample indices
      const uint32_t                      count    = oldCount + k + 1u;
      rwmc::CascadeAccumulator<CCascades> colorAcc = rwmc::CascadeAccumulator<CCascades>::create(gSensor.splatting, count == 1u);
      colorAcc.addSample(_static_cast<uint16_t>(count), accum_t(entry.color));
   }

   const bool hasHistory = oldCount != 0u;
   accumulateBeautyMean(pixel, referenceFrameSum, finishedSamples, rcpNewSampleCount, hasHistory);
   // AOVs exactly as the megakernel accumulates them
   accumulateAovs(pixel, aovs, transparency, _static_cast<float16_t>(float32_t(finishedSamples) * rcpNewSampleCount), hasHistory);
}
