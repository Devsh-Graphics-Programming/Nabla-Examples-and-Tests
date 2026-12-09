#ifndef _NBL_THIS_EXAMPLE_LIGHT_TREE_HLSL_INCLUDED_
#define _NBL_THIS_EXAMPLE_LIGHT_TREE_HLSL_INCLUDED_

#include "renderer/shaders/pt_config.hlsl"

#include "nbl/builtin/hlsl/cpp_compat.hlsl"
#include "nbl/builtin/hlsl/sampling/alias_table.hlsl"
#include "renderer/shaders/bda_accessors.hlsl"
#include "nbl/builtin/hlsl/sampling/stochastic_lightcut_tree.hlsl"

namespace nbl
{
namespace this_example
{

NBL_CONSTEXPR_STATIC_INLINE uint32_t NonEmitterCustomIndex = 0xFFFFFFu;

// One record per emitter in leaf-array order; hitKey is what resolveHitKey() yields for a hit on it.
struct SEmitterGPU
{
   hlsl::float32_t3 radiance;
   uint32_t         hitKey;
   hlsl::float32_t3 bboxMin;
   hlsl::float32_t3 bboxMax;
   hlsl::float32_t2 _pad;
};
NBL_CONSTEXPR_STATIC_INLINE uint32_t EmitterRecordSize = sizeof(SEmitterGPU);

// Each row is (linear.xyz | translation.w) of the world->model inverse affine. Origin gets the .w,
// direction does NOT and stays un-renormalized, so ray 1's committed t is already the world-space
// distance that ray 2 uses as tMax.
struct SEmitterRayQuery
{
   hlsl::float32_t4 worldToModelRow0;
   hlsl::float32_t4 worldToModelRow1;
   hlsl::float32_t4 worldToModelRow2;
   uint32_t         tlasSlot;
   // 1 when the emissive triangles tile the emitter's OBB, so ray 1 is a slab test against that box
   uint32_t         fillsBox;
   uint32_t         _pad[2];
};
NBL_CONSTEXPR_STATIC_INLINE uint32_t EmitterRayQueryRecordSize = sizeof(SEmitterRayQuery);

// Row-major 3x4. Columns 0..2 are the oriented edge vectors, each row's .w is the 000 corner. A flat
// emitter has its zero-length axis permuted into column 0 and zeroed, so the silhouette classify takes
// the single-face path.
struct SEmitterOBB
{
   hlsl::float32_t4 row0;
   hlsl::float32_t4 row1;
   hlsl::float32_t4 row2;
};
NBL_CONSTEXPR_STATIC_INLINE uint32_t EmitterOBBRecordSize = sizeof(SEmitterOBB);
// PerTriangle: three world-space float3 verts per emitter
NBL_CONSTEXPR_STATIC_INLINE uint32_t EmitterTriVertsRecordSize = 36u;

// One bin of a subtree alias table. Both pdfs ride along, so a pick that stays or redirects is a single 16 B load.
struct SSubtreeAliasEntry
{
   uint32_t        packedWord; // AliasBitDecoder layout: redirect target in the low bits, stay probability in the high
   hlsl::float32_t ownPdf;
   hlsl::float32_t targetPdf;
   uint32_t        _pad;
};
NBL_CONSTEXPR_STATIC_INLINE uint32_t SubtreeAliasEntrySize = sizeof(SSubtreeAliasEntry);

#ifdef __HLSL_VERSION

// BDA accessor satisfying StochasticLightcutTreeSampler's NodeAccessor concept.
// Loads + decodes one packed wide-node (16 B + one uint4 per 4 children) into the library's LightcutTreeWideNode<float, Arity>.
NBL_CONSTEXPR_STATIC_INLINE uint32_t LightTreeNodeChildTaps  = nbl::hlsl::sampling::LightcutTreePackedWideNode<NBL_LIGHTCUT_TREE_ARITY>::ChildTaps;
NBL_CONSTEXPR_STATIC_INLINE uint32_t LightTreeNodeRecordSize = 16u + 16u * LightTreeNodeChildTaps;

// the power alias table, NBL_LIGHTCUT_TREE_ALIAS_LOG2N bounds the emitter count; also the per-subtree tables
using AliasSampler = nbl::hlsl::sampling::PackedAliasTableA<hlsl::float32_t, hlsl::float32_t, uint32_t, BDAReadAccessor<uint32_t>, BDAReadAccessor<hlsl::float32_t>, NBL_LIGHTCUT_TREE_ALIAS_LOG2N>;

struct BDALightTreeNodeAccessor
{
   using packed_node_t = nbl::hlsl::sampling::LightcutTreePackedWideNode<NBL_LIGHTCUT_TREE_ARITY>;

   uint64_t base;

   static BDALightTreeNodeAccessor create(uint64_t _base)
   {
      BDALightTreeNodeAccessor r;
      r.base = _base;
      return r;
   }

   // 1 + ChildTaps coalesced 16-byte-aligned uint4 taps
   packed_node_t loadPacked(const uint32_t wideIdx) NBL_CONST_MEMBER_FUNC
   {
      const uint64_t  addr = base + uint64_t(wideIdx) * uint64_t(LightTreeNodeRecordSize);
      const uint32_t4 a    = vk::RawBufferLoad<uint32_t4>(addr, 16u);
      packed_node_t   packed;
      packed.origin     = asfloat(a.xyz);
      packed.expMask    = a.w;
      NBL_UNROLL
      for (uint32_t q = 0u; q < LightTreeNodeChildTaps; ++q)
         packed.childPacked[q] = vk::RawBufferLoad<uint32_t4>(addr + 16ull + uint64_t(q) * 16ull, 16u);
      return packed;
   }

   // unpacked by the library decoder shared with the CPU builder
   template<typename V, typename I> void get(I wideIdx, NBL_REF_ARG(V) val) NBL_CONST_MEMBER_FUNC
   {
      val = nbl::hlsl::sampling::lightcutTreeUnpackWideNode<hlsl::float32_t, NBL_LIGHTCUT_TREE_ARITY>(loadPacked(uint32_t(wideIdx)));
   }
};

// LeafAccessor for StochasticLightcutTreeSampler over the emitter table: leaf-array index == emitter ID,
// bbox from the 48 B SEmitterGPU record. Padding leaves (>= numEmitters) decode to no emitter.
struct BDALightTreeLeafAccessor
{
   uint64_t base;
   uint32_t numEmitters;

   static BDALightTreeLeafAccessor create(uint64_t _base, uint32_t _numEmitters)
   {
      BDALightTreeLeafAccessor r;
      r.base        = _base;
      r.numEmitters = _numEmitters;
      return r;
   }

   template<typename V, typename I> void get(I leafArrayIdx, NBL_REF_ARG(V) val) NBL_CONST_MEMBER_FUNC
   {
      const bool     real = uint32_t(leafArrayIdx) < numEmitters;
      const uint64_t addr = base + uint64_t(hlsl::select(real, uint32_t(leafArrayIdx), 0u)) * uint64_t(EmitterRecordSize);
      // b1 = bboxMin.xyz | bboxMax.x, b2 = bboxMax.yz | pad | pad (48 B stride keeps both 16-aligned).
      const uint32_t4 b1 = vk::RawBufferLoad<uint32_t4>(addr + 16ull, 16u);
      const uint32_t4 b2 = vk::RawBufferLoad<uint32_t4>(addr + 32ull, 16u);
      val.bboxMin   = asfloat(b1.xyz);
      val.bboxMax   = hlsl::float32_t3(asfloat(b1.w), asfloat(b2.x), asfloat(b2.y));
      val.emitterID = hlsl::select(real, uint32_t(leafArrayIdx), NonEmitterCustomIndex);
   }
};

// The per-node tables form a (padded leaf count) x (internal depth) array: row d holds the tables of every node at depth d
// side by side, each over its own leaves. A node's table offset and leaf base are arithmetic on its heap index, so a pick
// is one dependent 16 B load. An all-padding subtree has zeroed entries, whose zero pdf the sampler treats as no pick.
struct BDASubtreeAliasAccessor
{
   NBL_CONSTEXPR_STATIC_INLINE uint32_t Arity     = NBL_LIGHTCUT_TREE_ARITY;
   NBL_CONSTEXPR_STATIC_INLINE uint32_t Log2Arity = (Arity == 8u) ? 3u : ((Arity == 4u) ? 2u : 1u);
   using decoder                                  = nbl::hlsl::sampling::impl::AliasBitDecoder<NBL_LIGHTCUT_TREE_ALIAS_LOG2N>;

   uint64_t base;
   uint32_t log2Leaves;

   static BDASubtreeAliasAccessor create(uint64_t _base, uint32_t _firstLeafIdx)
   {
      BDASubtreeAliasAccessor r;
      r.base = _base;
      // complete heap: padded leaves = internal nodes * (Arity - 1) + 1
      r.log2Leaves = hlsl::_static_cast<uint32_t>(hlsl::findMSB(_firstLeafIdx * (Arity - 1u) + 1u));
      return r;
   }

   struct SubRange
   {
      uint32_t tableSize;
      uint32_t leafBase; // leaf-array index of the node's leftmost leaf
      uint64_t addr; // the node's first entry
   };

   SubRange __subRange(const uint32_t subtreeRoot) NBL_CONST_MEMBER_FUNC
   {
      // the nodes above depth d number (Arity^d - 1) / (Arity - 1)
      const uint32_t depth        = hlsl::_static_cast<uint32_t>(hlsl::findMSB(subtreeRoot * (Arity - 1u) + 1u)) / Log2Arity;
      const uint32_t firstAtDepth = ((1u << (Log2Arity * depth)) - 1u) / (Arity - 1u);
      const uint32_t log2Size     = log2Leaves - Log2Arity * depth;
      SubRange       r;
      r.tableSize = 1u << log2Size;
      r.leafBase  = (subtreeRoot - firstAtDepth) << log2Size;
      r.addr      = base + ((uint64_t(depth) << log2Leaves) + uint64_t(r.leafBase)) * uint64_t(SubtreeAliasEntrySize);
      return r;
   }

   // Outputs the picked leaf's LEAF-ARRAY index (caller adds firstLeafIdx for heap index).
   void sample(const uint32_t subtreeRoot, const hlsl::float32_t u, NBL_REF_ARG(uint32_t) outLeafArrayIdx, NBL_REF_ARG(hlsl::float32_t) outPdf) NBL_CONST_MEMBER_FUNC
   {
      const SubRange r = __subRange(subtreeRoot);
      // one ulp under the size keeps u -> 1 inside the last bin, as PackedAliasTableA does
      const hlsl::float32_t sizeMinusUlp = asfloat(asuint(hlsl::float32_t(r.tableSize)) - 1u);
      const hlsl::float32_t scaled       = u * sizeMinusUlp;
      const uint32_t        bin          = hlsl::_static_cast<uint32_t>(scaled);
      const uint32_t4       e            = vk::RawBufferLoad<uint32_t4>(r.addr + uint64_t(bin) * uint64_t(SubtreeAliasEntrySize), 16u);
      const bool            stay         = scaled - hlsl::float32_t(bin) < decoder::template getStayProb<hlsl::float32_t>(e.x);
      outLeafArrayIdx                    = r.leafBase + hlsl::select(stay, bin, decoder::getTarget(e.x));
      outPdf                             = asfloat(hlsl::select(stay, e.y, e.z));
   }

   hlsl::float32_t backwardPdf(const uint32_t subtreeRoot, const uint32_t leafArrayIdx) NBL_CONST_MEMBER_FUNC
   {
      const SubRange r   = __subRange(subtreeRoot);
      const uint32_t bin = leafArrayIdx - r.leafBase;
      if (bin >= r.tableSize)
         return hlsl::float32_t(0);
      return asfloat(vk::RawBufferLoad<uint32_t>(r.addr + uint64_t(bin) * uint64_t(SubtreeAliasEntrySize) + 4ull));
   }
};

// Convenience aliases so callers don't repeat the full template path.
using LightTreeSampler = nbl::hlsl::sampling::StochasticLightcutTreeSampler<hlsl::float32_t, uint32_t, BDALightTreeNodeAccessor, BDALightTreeLeafAccessor, BDASubtreeAliasAccessor, NBL_LIGHTCUT_TREE_WEIGHT_MODE>;
using LightTreeLeaf    = nbl::hlsl::sampling::LightcutTreeLeaf<hlsl::float32_t>;

#endif

} // namespace this_example
} // namespace nbl
#endif
