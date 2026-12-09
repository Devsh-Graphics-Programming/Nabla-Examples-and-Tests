#pragma shader_stage(compute)

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/sampling/spherical_pyramid.hlsl>
#include <nbl/builtin/hlsl/glsl_compat/core.hlsl>
#include <nbl/builtin/hlsl/random/xoroshiro.hlsl>
#include "../common/sampler_bench_pc.hlsl"

#ifndef BENCH_ITERS
#error "benchmark-only shader, compile it with -DBENCH_ITERS"
#endif

using namespace nbl::hlsl;

[[vk::push_constant]] SamplerBenchPushConstants benchPC;

// ex40's OBB sampler at its pt_config.hlsl defaults: no caliper, no silhouette test, a uniform spherical rectangle inner with the area fallback compiled in
using bench_sampler_t = sampling::SphericalPyramid<false, sampling::SphericalRectangle<float32_t, true, true>, false>;

// Number of generate() calls per create(). Default = BENCH_ITERS (persistent: 1 create total).
#if !defined(BENCH_SAMPLES_PER_CREATE)
#define BENCH_SAMPLES_PER_CREATE (BENCH_ITERS)
#endif

// One box seen from the observer at the origin, as ex40's SOBBEmitter::create stores it: columns are the edge vectors,
// minCorner the 000 corner relative to the observer. Three faces face the observer (a 6-vertex silhouette) and the box is
// wholly above the horizon, its solid angle ~0.08 above the 0.05 fallback threshold. Both hold for every perturbation
// (checked offline). Production builds a new box per emitter, so the columns and the horizon change every iteration, with
// the orthogonal columns scaled by 1 + perturbation and the horizon tilted by it, and no part of the setup can be hoisted.
struct SBenchBox
{
   static void create(const float32_t perturbation, NBL_REF_ARG(shapes::OBBView<float32_t>) view, NBL_REF_ARG(float32_t3) horizon)
   {
      const float32_t scale = 1.0f + perturbation;
      view.columns[0]       = float32_t3(0.958527f, 0.243324f, -0.148391f) * scale;
      view.columns[1]       = float32_t3(-0.138338f, 0.580858f, 0.058874f) * scale;
      view.columns[2]       = float32_t3(0.067013f, -0.023936f, 0.393619f) * scale;
      view.minCorner        = float32_t3(0.456399f, 0.199877f, 2.347949f) + float32_t3(perturbation, perturbation, perturbation);
      horizon               = normalize(float32_t3(perturbation, perturbation, 1.0f));
   }
};

[numthreads(WORKGROUP_SIZE, 1, 1)]
void main()
{
   const uint32_t  invID            = nbl::hlsl::glsl::gl_GlobalInvocationID().x;
   const float32_t perturbationBase = float32_t(invID) * 1.0e-7f;

   // toward the box centre, inside the pyramid, so the create-only sink reads the inner sampler
   const float32_t3 towardBox = normalize(float32_t3(0.9f, 0.6f, 2.5f));

   nbl::hlsl::Xoroshiro64Star rng     = nbl::hlsl::Xoroshiro64Star::construct(uint32_t2(invID, 0u));
   const float32_t            toFloat = asfloat(0x2f800004u);
   uint32_t                   acc     = 0u;
#ifdef BENCH_CREATE_ONLY
   for (uint32_t i = 0u; i < uint32_t(BENCH_ITERS); i++)
   {
      // Depend on i so the compiler can't hoist create() out of the loop.
      shapes::OBBView<float32_t> view;
      float32_t3                 horizon;
      SBenchBox::create(perturbationBase + float32_t(i) * 1.0e-9f, view, horizon);
      // ex40's SOBBEmitter::createPyramid: clip the silhouette to the horizon, skip an empty one, fit the pyramid and its inner rectangle
      const shapes::ClippedSilhouette silhouette = shapes::ClippedSilhouette::create(view, horizon);
      if (silhouette.count == 0u)
         continue;
      const bench_sampler_t sampler = bench_sampler_t::create(silhouette, view, horizon);
      // Read a cheap function of sampler state so create() can't be elided.
      acc ^= asuint(sampler.backwardPdf(towardBox));
   }
#else
   // Unified create:generate loop - one create per BENCH_SAMPLES_PER_CREATE generates.
   const uint32_t outerIters = uint32_t(BENCH_ITERS) / uint32_t(BENCH_SAMPLES_PER_CREATE);
   for (uint32_t j = 0u; j < outerIters; j++)
   {
      shapes::OBBView<float32_t> view;
      float32_t3                 horizon;
      SBenchBox::create(perturbationBase + float32_t(j) * 1.0e-9f, view, horizon);
      const shapes::ClippedSilhouette silhouette = shapes::ClippedSilhouette::create(view, horizon);
      if (silhouette.count == 0u)
         continue;
      bench_sampler_t sampler = bench_sampler_t::create(silhouette, view, horizon);
      for (uint32_t k = 0u; k < uint32_t(BENCH_SAMPLES_PER_CREATE); k++)
      {
         const float32_t2            u = float32_t2(rng(), rng()) * toFloat;
         bench_sampler_t::cache_type cache;
         const float32_t3            generated = sampler.generate(u, cache);
         acc ^= asuint(generated.x) ^ asuint(generated.y) ^ asuint(generated.z);
         acc ^= asuint(sampler.forwardPdf(u, cache));
      }
   }
#endif
   vk::RawBufferStore<uint32_t>(benchPC.outputAddress + invID * 4u, acc);
}
