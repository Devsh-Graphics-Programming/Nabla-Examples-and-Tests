#pragma shader_stage(compute)

#include "../common/spherical_rectangle.hlsl"
#include <nbl/builtin/hlsl/glsl_compat/core.hlsl>
#include <nbl/builtin/hlsl/random/xoroshiro.hlsl>

#ifdef BENCH_ITERS
#include "../common/sampler_bench_pc.hlsl"
[[vk::push_constant]] SamplerBenchPushConstants benchPC;
// ex40's config, also the OBB bench's inner sampler: the small-rect area fallback compiled in (the bench rect is too big to take it)
using bench_sampler_t = sampling::SphericalRectangle<float32_t, true, true>;
#else
[[vk::binding(0, 0)]] RWStructuredBuffer<SphericalRectangleInputValues> inputTestValues;
[[vk::binding(1, 0)]] RWStructuredBuffer<SphericalRectangleTestResults> outputTestValues;
#endif

// Number of generate() calls per create(). Default = BENCH_ITERS (persistent: 1 create total).
// Set to 1 for 1:1 (create+generate per iter), 16 for 1:16 multisampling, etc. Must divide BENCH_ITERS.
#if !defined(BENCH_SAMPLES_PER_CREATE) && defined(BENCH_ITERS)
#define BENCH_SAMPLES_PER_CREATE (BENCH_ITERS)
#endif

// A generic orthonormal edge pair scaled by 1 + perturbation. The earlier constant axis-aligned (1,0,0), (0,1,0) read 46%
// (1:1) to 71% (create-only) cheaper (RTX 5080 Laptop, 2026-11-30): the driver specializes on constant geometry an emitter
// never has (see spherical_triangle.comp.hlsl).
#define BENCH_RECT_RIGHT(p) (float32_t3(0.958527f, 0.243324f, -0.148391f) * (1.0f + p))
#define BENCH_RECT_UP(p) (float32_t3(-0.230563f, 0.968097f, 0.098123f) * (1.0f + p))

[numthreads(WORKGROUP_SIZE, 1, 1)]
void main()
{
   const uint32_t invID = nbl::hlsl::glsl::gl_GlobalInvocationID().x;
#ifdef BENCH_ITERS
   // Observer at origin so origin - observer = (p, p, -2) has no zero components:
   // keeps all 4 denorm_n_z components perturbation-dependent (no constant-folding).
   const float32_t perturbationBase = float32_t(invID) * 1.0e-7f;

#if (defined(BENCH_VARIANT_SA_EXTENTS) || defined(BENCH_VARIANT_R0_EXTENTS)) && !defined(BENCH_CREATE_ONLY)
   // variants 2/3 pre-build: produce a rect (for its basis, sa, extents) once per thread.
   shapes::CompressedSphericalRectangle<float32_t> compressedBase;
   compressedBase.origin = float32_t3(perturbationBase, perturbationBase, -2.0f);
   compressedBase.right = BENCH_RECT_RIGHT(perturbationBase);
   compressedBase.up = BENCH_RECT_UP(perturbationBase);
   const shapes::SphericalRectangle<float32_t> rectBase = shapes::SphericalRectangle<float32_t>::create(compressedBase);
   const typename shapes::SphericalRectangle<float32_t>::solid_angle_type saBase = rectBase.solidAngle(float32_t3(0.0f, 0.0f, 0.0f));
   const float32_t2 extentsBase = rectBase.extents;
   const matrix<float32_t, 3, 3> basisBase = rectBase.basis;
#endif

   nbl::hlsl::Xoroshiro64Star rng = nbl::hlsl::Xoroshiro64Star::construct(uint32_t2(invID, 0u));
   const float32_t toFloat = asfloat(0x2f800004u);
   uint32_t acc = 0u;
#ifdef BENCH_CREATE_ONLY
   for (uint32_t i = 0u; i < uint32_t(BENCH_ITERS); i++)
   {
      // Depend on i so the compiler can't hoist create() out of the loop.
      const float32_t perturbation = perturbationBase + float32_t(i) * 1.0e-9f;
      bench_sampler_t sampler;
  #if defined(BENCH_VARIANT_SA_EXTENTS)
      shapes::CompressedSphericalRectangle<float32_t> compressed;
      compressed.origin = float32_t3(perturbation, perturbation, -2.0f);
      compressed.right = BENCH_RECT_RIGHT(perturbation);
      compressed.up = BENCH_RECT_UP(perturbation);
      shapes::SphericalRectangle<float32_t> rect = shapes::SphericalRectangle<float32_t>::create(compressed);
      typename shapes::SphericalRectangle<float32_t>::solid_angle_type sa = rect.solidAngle(float32_t3(0.0f, 0.0f, 0.0f));
      sampler = bench_sampler_t::create(rect.basis, sa, rect.extents);
  #elif defined(BENCH_VARIANT_R0_EXTENTS)
      // Build a basis from the same rect geometry so create(basis, r0, extents) has the right frame.
      shapes::CompressedSphericalRectangle<float32_t> compressedR0;
      compressedR0.origin = float32_t3(perturbation, perturbation, -2.0f);
      compressedR0.right = BENCH_RECT_RIGHT(perturbation);
      compressedR0.up = BENCH_RECT_UP(perturbation);
      const shapes::SphericalRectangle<float32_t> rectR0 = shapes::SphericalRectangle<float32_t>::create(compressedR0);
      const float32_t3 r0 = float32_t3(perturbation, perturbation, -2.0f);
      const float32_t2 extents = float32_t2(1.0f, 1.0f);
      sampler = bench_sampler_t::create(rectR0.basis, r0, extents);
  #else
      shapes::CompressedSphericalRectangle<float32_t> compressed;
      compressed.origin = float32_t3(perturbation, perturbation, -2.0f);
      compressed.right = BENCH_RECT_RIGHT(perturbation);
      compressed.up = BENCH_RECT_UP(perturbation);
      shapes::SphericalRectangle<float32_t> rect = shapes::SphericalRectangle<float32_t>::create(compressed);
      sampler = bench_sampler_t::create(rect, float32_t3(0.0f, 0.0f, 0.0f));
  #endif
      // Read a cheap function of sampler state so create() can't be elided.
      acc ^= asuint(sampler.backwardPdf(float32_t3(0.0f, 0.0f, 1.0f)));
   }
#else
   // Unified create:generate loop - one create per BENCH_SAMPLES_PER_CREATE generates.
   const uint32_t outerIters = uint32_t(BENCH_ITERS) / uint32_t(BENCH_SAMPLES_PER_CREATE);
   for (uint32_t j = 0u; j < outerIters; j++)
   {
      const float32_t perturbation = perturbationBase + float32_t(j) * 1.0e-9f;
      bench_sampler_t sampler;
  #if defined(BENCH_VARIANT_SA_EXTENTS)
      // variant 2: create(basis, sa, extents). Poison one cosGamma so the k setup can't be hoisted.
      typename shapes::SphericalRectangle<float32_t>::solid_angle_type sa = saBase;
      sa.cosGamma[2] += perturbation;
      sampler = bench_sampler_t::create(basisBase, sa, extentsBase);
  #elif defined(BENCH_VARIANT_R0_EXTENTS)
      // variant 3: create(basis, r0, extents). r0 is not variant 1's rect origin in the rect's local frame, but create does the same work for any r0.
      const float32_t3 r0 = float32_t3(perturbation, perturbation, -2.0f);
      const float32_t2 extents = float32_t2(1.0f, 1.0f);
      sampler = bench_sampler_t::create(basisBase, r0, extents);
  #else
      // variant 1 (default): create(shape, observer).
      shapes::CompressedSphericalRectangle<float32_t> compressed;
      compressed.origin = float32_t3(perturbation, perturbation, -2.0f);
      compressed.right = BENCH_RECT_RIGHT(perturbation);
      compressed.up = BENCH_RECT_UP(perturbation);
      shapes::SphericalRectangle<float32_t> rect = shapes::SphericalRectangle<float32_t>::create(compressed);
      sampler = bench_sampler_t::create(rect, float32_t3(0.0f, 0.0f, 0.0f));
  #endif
      for (uint32_t k = 0u; k < uint32_t(BENCH_SAMPLES_PER_CREATE); k++)
      {
         float32_t2 u = float32_t2(rng(), rng()) * toFloat;
         bench_sampler_t::cache_type cache;
         float32_t3 generated = sampler.generate(u, cache);
         acc ^= asuint(generated.x) ^ asuint(generated.y) ^ asuint(generated.z);
         acc ^= asuint(sampler.forwardPdf(u, cache));
      }
   }
#endif
   vk::RawBufferStore<uint32_t>(benchPC.outputAddress + invID * 4u, acc);
#else
   SphericalRectangleTestExecutor executor;
   executor(inputTestValues[invID], outputTestValues[invID]);
#endif
}
