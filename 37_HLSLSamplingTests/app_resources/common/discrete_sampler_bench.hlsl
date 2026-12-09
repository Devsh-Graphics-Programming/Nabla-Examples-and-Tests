#ifndef _NBL_EXAMPLES_TESTS_37_SAMPLING_COMMON_DISCRETE_SAMPLER_BENCH_INCLUDED_
#define _NBL_EXAMPLES_TESTS_37_SAMPLING_COMMON_DISCRETE_SAMPLER_BENCH_INCLUDED_

#ifdef _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_NODE_INCLUDED_
#error "discrete_sampler_bench.hlsl sets NBL_LIGHTCUT_TREE_ARITY and must be included before the light-cut tree library"
#endif
// Branching factor for the light-cut tree tests: 2, 4 or 8. Flip and re-run. The bench rows pass their own via -D.
#ifndef NBL_LIGHTCUT_TREE_ARITY
#define NBL_LIGHTCUT_TREE_ARITY 8
#endif

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/sampling/lightcut_tree/packing.hlsl>

using namespace nbl::hlsl;

NBL_CONSTEXPR uint32_t WorkgroupSize = WORKGROUP_SIZE;

// timing windows per sweep row, the median is reported; --focus matches exact row names only, so it cannot cover the sweep
NBL_CONSTEXPR uint32_t DiscreteBenchWindowsPerRow = 3u;

// packed tree node: 16 B + one uint4 per 4 children (32 B at 2 and 4)
NBL_CONSTEXPR uint32_t LightcutBenchNodeChildTaps  = nbl::hlsl::sampling::LightcutTreePackedWideNode<NBL_LIGHTCUT_TREE_ARITY>::ChildTaps;
NBL_CONSTEXPR uint32_t LightcutBenchNodeRecordSize = 16u + 16u * LightcutBenchNodeChildTaps;

struct CumProbPushConstants
{
	uint64_t cumProbAddress;	// float cumProb[N-1]
	uint64_t outputAddress;		// uint32_t acc[threadCount]
	uint32_t tableSize;			// N
};

// Variants A and B both take the entry array plus a separate pdf[] array
// (A: 4 B words, B: 8 B {packedWord, ownPdf}; pdf[] has the same contents in
// both but is tapped independently by the sampler).
struct PackedAliasABPushConstants
{
	uint64_t entriesAddress;	// A: uint32_t words[N] (4 B); B: PackedAliasEntryB<float>[N] (8 B)
	uint64_t pdfAddress;		// float pdf[N]
	uint64_t outputAddress;		// uint32_t acc[threadCount]
	uint32_t tableSize;			// N
};

// Stochastic light-cut tree bench: packed wide nodes only, leaf index == emitter id, no leaf memory.
// Shading points and normals are generated per lane in the shader.
struct LightcutTreePushConstants
{
	uint64_t        nodesAddress;       // LightcutTreePackedWideNode<Arity>[numNodesStored]
	uint64_t        outputAddress;      // uint32_t acc[threadCount]
	uint32_t        firstLeafIdx;       // heap index of leaf 0; equals (numLeavesPadded - 1) / (Arity - 1)
	uint32_t        numLeaves;          // unpadded leaf count
};

#endif
