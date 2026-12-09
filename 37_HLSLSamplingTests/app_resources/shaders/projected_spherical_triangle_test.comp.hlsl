#pragma shader_stage(compute)

#include "../common/projected_spherical_triangle.hlsl"
#include <nbl/builtin/hlsl/glsl_compat/core.hlsl>
#include <nbl/builtin/hlsl/random/xoroshiro.hlsl>

#ifdef BENCH_ITERS
#include "../common/sampler_bench_pc.hlsl"
[[vk::push_constant]] SamplerBenchPushConstants benchPC;
#else
[[vk::binding(0, 0)]] RWStructuredBuffer<ProjectedSphericalTriangleInputValues> inputTestValues;
[[vk::binding(1, 0)]] RWStructuredBuffer<ProjectedSphericalTriangleTestResults> outputTestValues;
#endif

#if !defined(BENCH_SAMPLES_PER_CREATE) && defined(BENCH_ITERS)
#define BENCH_SAMPLES_PER_CREATE (BENCH_ITERS)
#endif

// The generic vertices of spherical_triangle.comp.hlsl, whose earlier cyclic, zero-component ones the driver specialized
// on, and a receiver normal without constant zeros; every vertex stays above the receiver's horizon for every perturbation.
#define BENCH_TRI_VERTS(p) { normalize(float32_t3(1.0f, p, 0.13f)), normalize(float32_t3(0.21f, 1.0f, p)), normalize(float32_t3(p, 0.07f, 1.0f)) }
#define BENCH_TRI_RECEIVER_NORMAL(p) normalize(float32_t3(0.2f + p, 0.3f + p, 1.0f))

[numthreads(WORKGROUP_SIZE, 1, 1)]
void main()
{
	const uint32_t invID = nbl::hlsl::glsl::gl_GlobalInvocationID().x;
#ifdef BENCH_ITERS
	const float32_t perturbationBase = float32_t(invID) * 1.0e-7f;

	nbl::hlsl::Xoroshiro64Star rng = nbl::hlsl::Xoroshiro64Star::construct(uint32_t2(invID, 0u));
	const float32_t toFloat = asfloat(0x2f800004u);
	uint32_t acc = 0u;
#ifdef BENCH_CREATE_ONLY
	for (uint32_t i = 0u; i < uint32_t(BENCH_ITERS); i++)
	{
		const float32_t perturbation = perturbationBase + float32_t(i) * 1.0e-9f;
		const float32_t3 verts[3] = BENCH_TRI_VERTS(perturbation);
		// ex40's create: only the overload taking the vertices and origin can switch to the area fallback
		shapes::SphericalTriangle<float32_t> shape = shapes::SphericalTriangle<float32_t>::create(verts, float32_t3(0.0f, 0.0f, 0.0f));
		sampling::ProjectedSphericalTriangle<float32_t> sampler = sampling::ProjectedSphericalTriangle<float32_t>::create(shape, verts, float32_t3(0.0f, 0.0f, 0.0f), BENCH_TRI_RECEIVER_NORMAL(perturbation), false);
		sampling::ProjectedSphericalTriangle<float32_t>::cache_type pdfCache;
		sampler.generate(float32_t2(0.5f, 0.5f), pdfCache);
		acc ^= asuint(sampler.forwardPdf(float32_t2(0.5f, 0.5f), pdfCache));
	}
#else
	const uint32_t outerIters = uint32_t(BENCH_ITERS) / uint32_t(BENCH_SAMPLES_PER_CREATE);
	for (uint32_t j = 0u; j < outerIters; j++)
	{
		const float32_t perturbation = perturbationBase + float32_t(j) * 1.0e-9f;
		const float32_t3 verts[3] = BENCH_TRI_VERTS(perturbation);
		shapes::SphericalTriangle<float32_t> shape = shapes::SphericalTriangle<float32_t>::create(verts, float32_t3(0.0f, 0.0f, 0.0f));
		sampling::ProjectedSphericalTriangle<float32_t> sampler = sampling::ProjectedSphericalTriangle<float32_t>::create(shape, verts, float32_t3(0.0f, 0.0f, 0.0f), BENCH_TRI_RECEIVER_NORMAL(perturbation), false);
		for (uint32_t k = 0u; k < uint32_t(BENCH_SAMPLES_PER_CREATE); k++)
		{
			float32_t2 u = float32_t2(rng(), rng()) * toFloat;
			sampling::ProjectedSphericalTriangle<float32_t>::cache_type cache;
			float32_t3 generated = sampler.generate(u, cache);
			acc ^= asuint(generated.x) ^ asuint(generated.y) ^ asuint(generated.z);
			acc ^= asuint(sampler.forwardPdf(u, cache));
		}
	}
#endif
	vk::RawBufferStore<uint32_t>(benchPC.outputAddress + invID * 4u, acc);
#else
	ProjectedSphericalTriangleTestExecutor executor;
	executor(inputTestValues[invID], outputTestValues[invID]);
#endif
}
