#ifndef _PATHTRACER_40_WAVEFRONT_STAGE_INCLUDED_
#define _PATHTRACER_40_WAVEFRONT_STAGE_INCLUDED_

// what every wavefront compute stage starts from: the push constants, the pool context, its append buffers and the iteration's parity

#include "common.hlsl"
#include "renderer/shaders/pathtrace/wavefront_pool_layout.hlsl"

[[vk::push_constant]] nbl::this_example::SBeautyPushConstants pc;

using namespace nbl::this_example;

struct SWavefrontStage
{
   static SWavefrontStage load()
   {
      SWavefrontStage stage;
      stage.ctx     = loadPoolContext(pc.pWavefrontContext);
      stage.appends = WavefrontAppendBuffers::create(stage.ctx);
      stage.parity  = pc.wavefrontParity();
      return stage;
   }

   SWavefrontPoolContext  ctx;
   WavefrontAppendBuffers appends;
   uint32_t               parity;
};

#endif
