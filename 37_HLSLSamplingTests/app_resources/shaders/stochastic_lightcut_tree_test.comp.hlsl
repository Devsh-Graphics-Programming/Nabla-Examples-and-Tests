#pragma shader_stage(compute)

#define NBL_BENCH_DEPENDENT

#include <nbl/builtin/hlsl/glsl_compat/core.hlsl>

#ifdef BENCH_ITERS
#include "../common/discrete_sampler_bench.hlsl"
// the path tracer's weight mode (ex40 pt_config.hlsl), bounding-sphere solid angle * orientation
#ifndef NBL_LIGHTCUT_TREE_WEIGHT_MODE
#define NBL_LIGHTCUT_TREE_WEIGHT_MODE 4
#endif
// No real subtree alias table here, so disable the early-stop and measure the full
// weighted descent. With it enabled the NoSubtreeAliasAccessor stub would short-circuit
// the descent to a degenerate truncated path instead of the traversal we mean to time.
#ifndef NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
#define NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED 0
#endif
// the pdf-floor handoff is the same hybrid, off for the same reason
#ifndef NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
#define NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED 0
#endif
#include <nbl/builtin/hlsl/sampling/stochastic_lightcut_tree.hlsl>

[[vk::push_constant]] LightcutTreePushConstants pc;

// CWBVH-N packed wide-node, the library LightcutTreePackedWideNode layout (same one ex40 ships):
// 16 B header + ChildTaps uint32_t4 taps (always 16-byte aligned), then handed to the library unpack.
//
//   bytes  0-15 (uint32_t4 a): originXYZ (3 fp32) + (parentPowerF16 low 16 | sharedExp<<16 | mask<<24)
//   bytes 16-..  (uint32_t4 per 4 children, slots past Arity zero): childPacked
struct BdaLightcutTreeNodeAccessor
{
	uint64_t addr;

	template<typename V, typename I>
	void get(I i, NBL_REF_ARG(V) val) NBL_CONST_MEMBER_FUNC
	{
		const uint64_t  base = addr + uint64_t(i) * uint64_t(LightcutBenchNodeRecordSize);
		const uint32_t4 a    = vk::RawBufferLoad<uint32_t4>(base, 16u);

		nbl::hlsl::sampling::LightcutTreePackedWideNode<NBL_LIGHTCUT_TREE_ARITY> packed;
		packed.origin     = asfloat(a.xyz);
		packed.expMask    = a.w;
		NBL_UNROLL
		for (uint32_t q = 0u; q < LightcutBenchNodeChildTaps; ++q)
			packed.childPacked[q] = vk::RawBufferLoad<uint32_t4>(base + 16ull + uint64_t(q) * 16ull, 16u);
		val = nbl::hlsl::sampling::lightcutTreeUnpackWideNode<float32_t, NBL_LIGHTCUT_TREE_ARITY>(packed);
	}
};

// Leaf index is the emitter id and the descent never reads a leaf bbox, so no leaf memory exists.
struct IdentityLeafAccessor
{
	uint32_t numLeaves;

	template<typename V, typename I>
	void get(I i, NBL_REF_ARG(V) val) NBL_CONST_MEMBER_FUNC
	{
		val.bboxMin   = float32_t3(0.0f, 0.0f, 0.0f);
		val.bboxMax   = float32_t3(0.0f, 0.0f, 0.0f);
		val.emitterID = uint32_t(i) < numLeaves ? uint32_t(i) : ~0u;
	}
};

using BenchSubAcc = nbl::hlsl::sampling::NoSubtreeAliasAccessor<float32_t, uint32_t>;
using BenchLightcutTree = nbl::hlsl::sampling::StochasticLightcutTreeSampler<
	float32_t, uint32_t, BdaLightcutTreeNodeAccessor, IdentityLeafAccessor, BenchSubAcc, NBL_LIGHTCUT_TREE_WEIGHT_MODE, NBL_LIGHTCUT_TREE_ARITY>;

#else
#ifndef NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
#define NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED 0
#endif
#ifndef NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
#define NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED 0
#endif
#include "../common/stochastic_lightcut_tree.hlsl"

[[vk::binding(0, 0)]] RWStructuredBuffer<LightcutTreeInputValues> inputTestValues;
[[vk::binding(1, 0)]] RWStructuredBuffer<LightcutTreeTestResults> outputTestValues;
#endif

[numthreads(WORKGROUP_SIZE, 1, 1)]
void main()
{
	const uint32_t invID = nbl::hlsl::glsl::gl_GlobalInvocationID().x;

#ifdef BENCH_ITERS
	// per-lane shading point and normal, so lanes see different weights like real shading queries do
	uint32_t h = invID * 0x9E3779B9u;
	h ^= h >> 16u; h *= 0x85EBCA6Bu; h ^= h >> 13u; h *= 0xC2B2AE35u; h ^= h >> 16u;
	float32_t3 cell = float32_t3(uint32_t3(h, h >> 10u, h >> 20u) & 1023u) * (1.0f / 1024.0f);
	// uniform direction on the sphere from the cell's own bits
	const float32_t cosTheta = cell.x * 2.0f - 1.0f;
	const float32_t phi      = cell.y * 6.2831853f;
	const float32_t sinTheta = sqrt(max(1.0f - cosTheta * cosTheta, 0.0f));
	const float32_t3 normal  = float32_t3(sinTheta * cos(phi), cosTheta, sinTheta * sin(phi));

	BdaLightcutTreeNodeAccessor nodeAcc;  nodeAcc.addr      = pc.nodesAddress;
	IdentityLeafAccessor        leafAcc;  leafAcc.numLeaves = pc.numLeaves;
	BenchLightcutTree sampler = BenchLightcutTree::create(
		nodeAcc, leafAcc, BenchSubAcc::create(), pc.firstLeafIdx, cell * 2.0f - 1.0f, normal);

	float32_t xi = float32_t(nbl::hlsl::glsl::bitfieldReverse(invID)) / float32_t(~0u);
	NBL_CONSTEXPR float32_t goldenRatio = 0.6180339887498949f;
	uint32_t acc = 0u;

	NBL_HLSL_LOOP
	for (uint32_t i = 0u; i < uint32_t(BENCH_ITERS); i++)
	{
		xi = frac(xi + goldenRatio);
		// a new shading point every draw, inside the light cube, so no draw reuses the previous one's cached path
		cell = frac(cell + float32_t3(0.8191725134f, 0.6710436067f, 0.5497004779f));
		sampler.shadingPoint = cell * 2.0f - 1.0f;
		BenchLightcutTree::cache_type cache;
		uint32_t generated = sampler.generate(xi, cache);
		acc ^= generated ^ asuint(sampler.forwardPdf(xi, cache));
#ifdef NBL_BENCH_DEPENDENT
		// Next variate depends on this iteration's loaded values, so the backend
		// cannot keep loads from multiple iterations in flight: measures latency
		// per sample instead of throughput. Adding (acc & 3u) extra golden-ratio
		// steps keeps the query sequence equidistributed.
		xi = frac(xi + float32_t(acc & 3u) * goldenRatio);
#endif // NBL_BENCH_DEPENDENT
	}

	vk::RawBufferStore<uint32_t>(pc.outputAddress + uint64_t(sizeof(uint32_t)) * uint64_t(invID), acc);
#else
#if   defined(NBL_LIGHTCUT_TREE_SINGLE_LEAF)
	LightcutTreeSingleLeafExecutor                                     executor;
#elif defined(NBL_LIGHTCUT_TREE_BELOW_PLANE)
	LightcutTreeBelowPlaneExecutor<LightcutTestWeightMode>            executor;
#elif defined(NBL_LIGHTCUT_TREE_DISTANCE_FALLOFF)
	LightcutTreeDistanceFalloffExecutor<LightcutTestWeightMode>       executor;
#elif defined(NBL_LIGHTCUT_TREE_INFLATED_BBOX)
	LightcutTreeInflatedBboxExecutor<LightcutTestWeightMode>          executor;
#elif defined(NBL_LIGHTCUT_TREE_DEPTH2)
	LightcutTreeDepth2Executor<LightcutTestWeightMode>                executor;
#else
	LightcutTreeMultiLeafExecutor                                     executor;
#endif
	executor(inputTestValues[invID], outputTestValues[invID]);
#endif
}
