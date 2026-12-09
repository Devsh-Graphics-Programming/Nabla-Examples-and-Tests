// Copyright (C) 2025-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_THIS_EXAMPLE_C_LIGHT_TREE_H_INCLUDED_
#define _NBL_THIS_EXAMPLE_C_LIGHT_TREE_H_INCLUDED_


#include "nabla.h"
#include "nbl/builtin/hlsl/shapes/aabb.hlsl"
#include "renderer/shaders/light_tree.hlsl"

#include <span>


namespace nbl::this_example
{

// all triangle samplers (uniform / Arvo / projected) share the PerTriangle leaf set
enum class ELightLeafMode : uint8_t
{
   PerInstanceOBB,
   PerTriangle
};

struct SLightTreeLeaf
{
   nbl::hlsl::shapes::AABB<3, float> worldAABB;
   nbl::hlsl::float32_t3             radiance;
   float                             power; // luma(radiance) * surface area
   uint32_t                          emitterID;
   // PerTriangle only, uploaded to pEmitterTriVerts
   nbl::hlsl::float32_t3 v0;
   nbl::hlsl::float32_t3 v1;
   nbl::hlsl::float32_t3 v2;
};

struct SLightTreeNode
{
   nbl::hlsl::shapes::AABB<3, float> bbox;
   float                             power;
   uint32_t                          emitterID; // leaves only, ~0u otherwise
};

constexpr uint32_t LightTreeArity = NBL_LIGHTCUT_TREE_ARITY;
using SLightTreeWideNode          = nbl::hlsl::sampling::LightcutTreePackedWideNode<LightTreeArity>;
static_assert(sizeof(SLightTreeWideNode) == 16 + 16 * SLightTreeWideNode::ChildTaps, "Wide-node layout must be 16 B + one uint4 per 4 children");

struct SLightTree
{
   // CPU build tree, the GPU arrays below derive from it
   nbl::core::vector<SLightTreeNode> nodes;

   nbl::core::vector<SLightTreeWideNode> wideNodes; // empty for a single-leaf tree

   nbl::core::vector<uint32_t> aliasEntries;
   nbl::core::vector<float>    aliasPdf;
   uint32_t                    aliasTableSize = 0; // == emitter count
   // per internal node power-weighted alias table over its subtree's leaves, for the descent's early stop:
   // numLeavesPadded entries per internal depth, row d holding the depth-d nodes' tables side by side
   nbl::core::vector<SSubtreeAliasEntry> subtreeAliasEntries;

   nbl::core::vector<uint32_t> emitterRemap; // selection index -> emitterID (leaf-array position)
   nbl::core::vector<float>    quantQuality; // per emitter, quantized / precise leaf extent
   uint32_t                    numLeavesActual = 0;
   uint32_t                    numLeavesPadded = 0;
   uint32_t                    firstLeafIndex  = 0;
};

// renumbers leaves to Morton-sorted leaf-array order, the old->new map goes to emitterRemap
SLightTree buildLightTreeCPU(std::span<SLightTreeLeaf> leaves, ELightLeafMode mode = ELightLeafMode::PerInstanceOBB);

// out[emitterID] = backward NEE pdf at the probe, mirrors StochasticLightcutTreeSampler::backwardPdf
void computePerEmitterBackwardPdfCPU(const SLightTree& tree, const nbl::hlsl::float32_t3& probePoint, const nbl::hlsl::float32_t3& probeNormal, std::span<float> out);

// heap index of the leaf the descent lands on for a fixed u, ~0u if a level has no live child
uint32_t computeDeterministicDescentLeafCPU(const SLightTree& tree, const nbl::hlsl::float32_t3& probePoint, const nbl::hlsl::float32_t3& probeNormal, float u);

// out[heapNode] = cumulative descent probability at the probe, 0 when unreachable
void computeNodePdfsCPU(const SLightTree& tree, const nbl::hlsl::float32_t3& probePoint, const nbl::hlsl::float32_t3& probeNormal, std::span<float> out);

using blas_cache_t = nbl::core::unordered_map<const nbl::asset::ICPUGeometryCollection*, nbl::core::smart_refctd_ptr<nbl::asset::ICPUBottomLevelAccelerationStructure>>;

struct SEmitterSelectionDiagnostics
{
   uint32_t instancesTotal      = 0;
   uint32_t skippedNonStatic    = 0;
   uint32_t skippedNoCollection = 0;
   uint32_t skippedEmptyAABB    = 0;
   uint32_t eligible            = 0;
   uint32_t pickedByRng         = 0;
   uint32_t forcedPick          = 0;

   // picked-leaf extent stats, a large p95/median flags emitter BLASes with non-emissive geometry
   float leafBboxMaxExtentMin    = 0.f;
   float leafBboxMaxExtentMedian = 0.f;
   float leafBboxMaxExtentP95    = 0.f;
   float leafBboxMaxExtentMax    = 0.f;
   float leafSurfaceAreaMin      = 0.f;
   float leafSurfaceAreaMedian   = 0.f;
   float leafSurfaceAreaP95      = 0.f;
   float leafSurfaceAreaMax      = 0.f;
   float sceneOverallMaxExtent   = 0.f;
};

struct SEmitterInstanceRef
{
   nbl::hlsl::float32_t3x4                                          transform; // model -> world
   nbl::core::smart_refctd_ptr<nbl::asset::ICPUBottomLevelAccelerationStructure> blas;
   bool                                                             fillsOBB = false; // the emissive triangles tile the emitter's OBB
};

// appends replicas-1 translated copies of the static instances (all of them on a grid, or only emitters scattered around their originals); copies keep instanceCustomIndex so they inherit the scene radiance
nbl::core::smart_refctd_dynamic_array<nbl::asset::ICPUTopLevelAccelerationStructure::PolymorphicInstance> replicateSceneInstances(
   const nbl::core::smart_refctd_dynamic_array<nbl::asset::ICPUTopLevelAccelerationStructure::PolymorphicInstance>& instances,
   const blas_cache_t&                                                                                             blasCache,
   uint32_t                                                                                                        replicas,
   bool                                                                                                            emittersOnly,
   float                                                                                                           spread,
   uint32_t                                                                                                        rngSeed,
   std::span<const nbl::hlsl::float32_t3>                                                                          sceneEmitterRadiance);

// sets instanceCustomIndex to a per-geometry base and fills outInstancedGeometryToEmitter[instanceCustomIndex + GeometryIndex()]
nbl::core::vector<SLightTreeLeaf> selectRandInstancesAsEmitterLeaves(std::span<nbl::asset::ICPUTopLevelAccelerationStructure::PolymorphicInstance> instances,
   const blas_cache_t&                                                                                                              blasCache,
   float                                                                                                                            emitterDensity,
   uint32_t                                                                                                                         rngSeed,
   nbl::core::vector<uint32_t>&                                                                                                     outInstancedGeometryToEmitter,
   ELightLeafMode                                                                                                                   mode        = ELightLeafMode::PerInstanceOBB,
   SEmitterSelectionDiagnostics*                                                                                                    diagnostics = nullptr,
   nbl::core::vector<SEmitterInstanceRef>*                                                                                          outEmitterInstanceRefs = nullptr,
   nbl::core::vector<SEmitterOBB>*                                                                                                  outEmitterOBBs = nullptr,
   std::span<const nbl::hlsl::float32_t3>                                                                                          sceneEmitterRadiance = {},
   // non-null: keep only the selected emitter nearest this point, radiance unchanged (OBB leaves only)
   const nbl::hlsl::float32_t3*                                                                                                     isolateNearPoint = nullptr);

} // namespace nbl::this_example
#endif
