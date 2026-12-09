// Wavefront Both frame setup: rebases the ticket cursor; a clear frame also empties every stream, dropping carried-over paths, and resets the pixel counters.

#include "wavefront_stage.hlsl"

[shader("compute")]
[numthreads(WavefrontKernels::WorkgroupSize, 1, 1)]
void wavefrontInitMain(uint32_t3 dispatchId : SV_DispatchThreadID)
{
   const SWavefrontStage       stage     = SWavefrontStage::load();
   const SWavefrontPoolContext ctx       = stage.ctx;
   WavefrontAppendBuffers      appends   = stage.appends;
   const uint32_t              i         = dispatchId.x;
   // nonzero on frames that drop all accumulation, carried-over paths included
   const bool                  fullReset = uint32_t(pc.wavefrontStage) != 0u;
   if (i == 0u)
   {
      // the cursor persists so frames that cannot reach every pixel resume where the last one stopped
      SWavefrontTickets tickets;
      tickets.next       = fullReset ? 0u : appends.loadTickets().next % ctx.pixelCount;
      tickets.frameStart = tickets.next;
      appends.tickets().deref().store(tickets);
      if (fullReset)
      {
         NBL_UNROLL
         for (uint32_t a = WavefrontAppendBuffers::Stream0; a <= WavefrontAppendBuffers::LastClearedOnReset; a++)
            appends.setCount(a, 0u);
      }
   }
   if (fullReset && i < ctx.pixelCount)
      WavefrontPixelCounters::create(ctx, i).clearAll();
}
