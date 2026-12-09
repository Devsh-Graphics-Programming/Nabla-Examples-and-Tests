// Wavefront Both stream bookkeeping once per iteration: empty what was consumed, write the regen groups; extend, emission and NEE launches grow as their producers append.

#include "wavefront_stage.hlsl"

// regen of the iteration with this parity finalizes D_{1-parity} and tops E_parity up to poolSize live paths
void prepRegen(NBL_REF_ARG(WavefrontAppendBuffers) appends, NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx, const uint32_t parity)
{
   // capped by the frame's remaining tickets, so iterations after the window ran out don't launch a refused draw per free slot
   const SWavefrontTickets tickets      = appends.loadTickets();
   const uint32_t          remaining    = ctx.ticketsPerFrame - hlsl::min(tickets.next - tickets.frameStart, ctx.ticketsPerFrame);
   const uint32_t          freeCapacity = hlsl::min(ctx.poolSize - appends.count(WavefrontAppendBuffers::Stream0 + parity), remaining);
   // regen reads its capacity here, E_parity's own count grows while it appends
   appends.setCount(WavefrontAppendBuffers::RegenCapacity, freeCapacity);
   appends.setDispatchGroups(WavefrontAppendBuffers::RegenCapacity, hlsl::max(appends.count(WavefrontAppendBuffers::DoneParity0 + (parity ^ 1u)), freeCapacity));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void wavefrontPrepMain()
{
   const SWavefrontStage       wavefront = SWavefrontStage::load();
   const SWavefrontPoolContext ctx       = wavefront.ctx;
   WavefrontAppendBuffers      appends   = wavefront.appends;
   WavefrontFrameStats         stats     = WavefrontFrameStats::create(ctx);
   const uint32_t              stage     = uint32_t(pc.wavefrontStage);
   const uint32_t              iteration = uint32_t(pc.wavefrontIteration);
   const uint32_t              parity    = wavefront.parity;
   switch (stage)
   {
      // NEE-sample traces its own shadow rays, so it ends the iteration
      case WavefrontPrepStage::AfterNee:
      {
         // E_parity, the emission and NEE refs were last read by this iteration's NEE-sample, D_{1-parity} by its regen; extend of the next iteration but one appends to them again
         appends.setCount(WavefrontAppendBuffers::Stream0 + parity, 0u);
         WavefrontExtendTraces::setRowsFor(ctx.extendTraces, parity, 0u);
         appends.setCount(WavefrontAppendBuffers::DoneParity0 + (parity ^ 1u), 0u);
         appends.setCount(WavefrontAppendBuffers::Emission, 0u);
         appends.setCount(WavefrontAppendBuffers::Nee, 0u);
         appends.setDispatchGroups(WavefrontAppendBuffers::Emission, 0u);
         appends.setDispatchGroups(WavefrontAppendBuffers::Nee, 0u);
         prepRegen(appends, ctx, parity ^ 1u);
         // the host sizes the next frame's iteration count from how fast regen drains the ticket window, only regen moves the cursor
         const SWavefrontTickets tickets = appends.loadTickets();
         const uint32_t          issued  = tickets.next - tickets.frameStart;
         SWavefrontFrameStats    s       = stats.load();
         s.ticketsIssued                 = hlsl::min(issued, ctx.ticketsPerFrame);
         if (issued >= ctx.ticketsPerFrame && s.exhaustedIteration == WavefrontFrameStats::NotExhausted)
            s.exhaustedIteration = iteration;
         stats.store(s);
         // one posted write per frame into the host-visible slot of this frame-in-flight
         if (iteration + 1u == ctx.iterations)
            stats.copyToHostSlot();
         break;
      }
      // iteration 0 tops up E0; the host rewrote the extend traces with zero height, the ref groups may be unset on the first frame
      case WavefrontPrepStage::FrameStart:
      {
         WavefrontExtendTraces::setRowsFor(ctx.extendTraces, 0u, appends.count(WavefrontAppendBuffers::Stream0));
         WavefrontExtendTraces::setRowsFor(ctx.extendTraces, 1u, appends.count(WavefrontAppendBuffers::Stream1));
         appends.setDispatchGroups(WavefrontAppendBuffers::Emission, appends.count(WavefrontAppendBuffers::Emission));
         appends.setDispatchGroups(WavefrontAppendBuffers::Nee, appends.count(WavefrontAppendBuffers::Nee));
         prepRegen(appends, ctx, 0u);
         SWavefrontFrameStats s;
         s.ticketsIssued      = 0u;
         s.exhaustedIteration = WavefrontFrameStats::NotExhausted;
         stats.store(s);
         break;
      }
      default:
         break;
   }
}
