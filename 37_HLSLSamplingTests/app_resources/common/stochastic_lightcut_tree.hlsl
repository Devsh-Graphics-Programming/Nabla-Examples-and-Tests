#ifndef _NBL_EXAMPLES_TESTS_37_SAMPLING_COMMON_STOCHASTIC_LIGHTCUT_TREE_INCLUDED_
#define _NBL_EXAMPLES_TESTS_37_SAMPLING_COMMON_STOCHASTIC_LIGHTCUT_TREE_INCLUDED_

#include "discrete_sampler_bench.hlsl" // sets NBL_LIGHTCUT_TREE_ARITY, must precede the library
#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/sampling/stochastic_lightcut_tree.hlsl>

using namespace nbl::hlsl;

NBL_CONSTEXPR uint32_t LightcutTestWeightMode = 4u;

// Every synthetic tree has min(4, Arity) real children per node; slots past them are zero-power padding up to the arity.
NBL_CONSTEXPR uint32_t LightcutTestArity        = NBL_LIGHTCUT_TREE_ARITY;
NBL_CONSTEXPR uint32_t LightcutTestRealChildren = LightcutTestArity < 4u ? LightcutTestArity : 4u;
NBL_CONSTEXPR uint32_t LightcutTestAllLeafMask  = (1u << LightcutTestArity) - 1u;

// One wide-node sits at heap idx 0; its leaf slots occupy heap idx 1..Arity.
// firstLeafIdx = 1 for the multi-leaf executor, 0 for the single-leaf one.
NBL_CONSTEXPR uint32_t LightcutTestNumLeaves          = LightcutTestArity;
NBL_CONSTEXPR uint32_t LightcutTestFirstLeafIdxMulti  = 1u;
NBL_CONSTEXPR uint32_t LightcutTestFirstLeafIdxSingle = 0u;

using LightcutTestWideNode = sampling::LightcutTreeWideNode<float32_t, NBL_LIGHTCUT_TREE_ARITY>;
using LightcutTestLeaf     = sampling::LightcutTreeLeaf<float32_t>;
using LightcutTestChild    = sampling::LightcutTreeChild<float32_t>;

// Single-wide-node accessor (we only ever need entry 0 for the synthetic tree).
// Field-wise copy avoids DXC's struct-of-array-of-struct copy quirks.
struct LightcutTestNodeAccessor
{
   using value_type = LightcutTestWideNode;

   template<typename V, typename I>
   void get(I i, NBL_REF_ARG(V) val) NBL_CONST_MEMBER_FUNC
   {
      val.origin        = float32_t3(0.0f, 0.0f, 0.0f);
      val.childLeafMask = data.childLeafMask;
      NBL_UNROLL
      for (uint32_t s = 0u; s < LightcutTestArity; ++s)
      {
         val.children[s].center     = data.children[s].center;
         val.children[s].halfExtent = data.children[s].halfExtent;
         val.children[s].power   = data.children[s].power;
      }
   }

   value_type data;
};

struct LightcutTestLeafAccessor
{
   using value_type = LightcutTestLeaf;

   template<typename V, typename I>
   void get(I i, NBL_REF_ARG(V) val) NBL_CONST_MEMBER_FUNC
   {
      NBL_UNROLL
      for (uint32_t l = 0u; l < LightcutTestNumLeaves; ++l)
         if (I(l) == i)
         {
            val.bboxMin   = data[l].bboxMin;
            val.bboxMax   = data[l].bboxMax;
            val.emitterID = data[l].emitterID;
         }
   }

   value_type data[LightcutTestNumLeaves];
};

// 2-level tree topology for the depth-2 executor: root (heap 0) + Arity children
// (heap 1..Arity, all internal), each with Arity leaves. Only the first
// LightcutTestRealChildren groups and leaves of each group are real.
NBL_CONSTEXPR uint32_t LightcutTestNumWideNodesDepth2 = 1u + LightcutTestArity;
NBL_CONSTEXPR uint32_t LightcutTestNumLeavesDepth2    = LightcutTestArity * LightcutTestArity;
NBL_CONSTEXPR uint32_t LightcutTestFirstLeafIdxDepth2 = 1u + LightcutTestArity;

// Multi-node accessor for the depth-2 executor: indexes into a fixed-size
// table of decoded wide-nodes.
struct LightcutTestNodeArrayAccessor
{
   using value_type = LightcutTestWideNode;

   template<typename V, typename I>
   void get(I i, NBL_REF_ARG(V) val) NBL_CONST_MEMBER_FUNC
   {
      NBL_UNROLL
      for (uint32_t n = 0u; n < LightcutTestNumWideNodesDepth2; ++n)
         if (I(n) == i)
         {
            val.origin        = float32_t3(0.0f, 0.0f, 0.0f);
            val.childLeafMask = data[n].childLeafMask;
            NBL_UNROLL
            for (uint32_t s = 0u; s < LightcutTestArity; ++s)
            {
               val.children[s].center     = data[n].children[s].center;
               val.children[s].halfExtent = data[n].children[s].halfExtent;
               val.children[s].power   = data[n].children[s].power;
            }
         }
   }

   value_type data[LightcutTestNumWideNodesDepth2];
};

struct LightcutTestLeafAccessorDepth2
{
   using value_type = LightcutTestLeaf;

   template<typename V, typename I>
   void get(I i, NBL_REF_ARG(V) val) NBL_CONST_MEMBER_FUNC
   {
      NBL_UNROLL
      for (uint32_t l = 0u; l < LightcutTestNumLeavesDepth2; ++l)
         if (I(l) == i)
         {
            val.bboxMin   = data[l].bboxMin;
            val.bboxMax   = data[l].bboxMax;
            val.emitterID = data[l].emitterID;
         }
   }

   value_type data[LightcutTestNumLeavesDepth2];
};

struct LightcutTreeInputValues
{
   float32_t u;
};

struct LightcutTreeTestResults
{
   uint32_t  generatedLeafHeap;
   uint32_t  generatedEmitterID;
   float32_t leafBboxMinX;
   float32_t leafBboxMinY;
   float32_t leafBboxMinZ;
   float32_t leafBboxMaxX;
   float32_t leafBboxMaxY;
   float32_t leafBboxMaxZ;
   float32_t forwardPdf;
   float32_t backwardPdf;
   float32_t forwardWeight;
   float32_t backwardWeight;
   float32_t jacobianProduct;
   // a second draw through the same evaluated root
   uint32_t  sharedRootLeafHeap;
   float32_t sharedRootPdf;
   // the input, so the tester can rerun the CPU at neighbouring u's
   float32_t u;
};

// One wide node whose slots are all leaves: the real children from the arrays, zero-power padding after them.
void lightcutTestFillSingleNode(const float32_t3 mins[4], const float32_t3 maxs[4], const float32_t powers[4], const uint32_t emIds[4], NBL_REF_ARG(LightcutTestLeafAccessor) leafAcc, NBL_REF_ARG(LightcutTestNodeAccessor) nodeAcc)
{
   nodeAcc.data.childLeafMask = LightcutTestAllLeafMask;
   NBL_UNROLL
   for (uint32_t s = 0u; s < LightcutTestArity; ++s)
   {
      const bool       real = s < LightcutTestRealChildren;
      const uint32_t   r    = real ? s : 0u;
      const float32_t3 zero = float32_t3(0.0f, 0.0f, 0.0f);
      leafAcc.data[s].bboxMin         = nbl::hlsl::select(real, mins[r], zero);
      leafAcc.data[s].bboxMax         = nbl::hlsl::select(real, maxs[r], zero);
      leafAcc.data[s].emitterID       = real ? emIds[r] : ~0u;
      nodeAcc.data.children[s].center     = 0.5f * (leafAcc.data[s].bboxMin + leafAcc.data[s].bboxMax);
      nodeAcc.data.children[s].halfExtent = 0.5f * (leafAcc.data[s].bboxMax - leafAcc.data[s].bboxMin);
      nodeAcc.data.children[s].power      = real ? powers[r] : 0.0f;
   }
}

// Shared tail of every executor: sample once, fill the result record from the cache. The sampler goes by
// reference, `const in` would copy its whole accessor tables through DXC's struct-array copy path.
template<typename Sampler>
void lightcutTestRun(NBL_REF_ARG(Sampler) sampler, NBL_CONST_REF_ARG(LightcutTreeInputValues) input, NBL_REF_ARG(LightcutTreeTestResults) output, const bool bboxMeaningful)
{
   const typename Sampler::level_type root = sampler.evaluateRoot();
   typename Sampler::cache_type       cache;
   output.generatedLeafHeap  = sampler.generate(input.u, root, cache);
   output.generatedEmitterID = cache.leaf.emitterID;
   output.leafBboxMinX       = bboxMeaningful ? cache.leaf.bboxMin.x : 0.0f;
   output.leafBboxMinY       = bboxMeaningful ? cache.leaf.bboxMin.y : 0.0f;
   output.leafBboxMinZ       = bboxMeaningful ? cache.leaf.bboxMin.z : 0.0f;
   output.leafBboxMaxX       = bboxMeaningful ? cache.leaf.bboxMax.x : 0.0f;
   output.leafBboxMaxY       = bboxMeaningful ? cache.leaf.bboxMax.y : 0.0f;
   output.leafBboxMaxZ       = bboxMeaningful ? cache.leaf.bboxMax.z : 0.0f;
   output.forwardPdf         = sampler.forwardPdf(input.u, cache);
   output.backwardPdf        = sampler.backwardPdf(output.generatedLeafHeap);
   output.forwardWeight      = sampler.forwardWeight(input.u, cache);
   output.backwardWeight     = sampler.backwardWeight(output.generatedLeafHeap);
   output.jacobianProduct    = (output.forwardPdf > 0.0f) ? ((1.0f / output.forwardPdf) * output.backwardPdf) : 0.0f;

   typename Sampler::cache_type sharedCache;
   output.sharedRootLeafHeap = sampler.generate(nbl::hlsl::fract(input.u + 0.5f), root, sharedCache);
   output.sharedRootPdf      = sharedCache.pdf;
   output.u                  = input.u;
}

using LightcutTestSubAcc = sampling::NoSubtreeAliasAccessor<float32_t, uint32_t>;

// Build a 4-leaf synthetic tree at +/-1 corners in the XZ plane. Powers vary
// so the weighted CDF isn't degenerate; the shading point is at the origin
// with normal +Y so every leaf passes the tangent-plane test.
template<bool SingleLeaf, uint32_t Mode>
struct LightcutTreeTestExecutorImpl
{
   void operator()(NBL_CONST_REF_ARG(LightcutTreeInputValues) input, NBL_REF_ARG(LightcutTreeTestResults) output)
   {
      // Picked so the four children sit in distinct octants above the shading plane, keeping the
      // weight function well-conditioned.
      const float32_t3 mins[4]   = { float32_t3(1.0f, 1.0f, 1.0f), float32_t3(-2.0f, 1.0f, 1.0f), float32_t3(1.0f, 2.0f, -2.0f), float32_t3(-2.0f, 3.0f, -2.0f) };
      const float32_t3 maxs[4]   = { float32_t3(2.0f, 1.5f, 2.0f), float32_t3(-1.0f, 1.5f, 2.0f), float32_t3(2.0f, 2.5f, -1.0f), float32_t3(-1.0f, 3.5f, -1.0f) };
      const float32_t  powers[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
      const uint32_t   emIds[4]  = { 100u, 101u, 102u, 103u };

      // For SingleLeaf=true the wide node is ignored (firstLeafIdx=0 makes the sampler return leaf 0 immediately).
      LightcutTestLeafAccessor leafAcc;
      LightcutTestNodeAccessor nodeAcc;
      lightcutTestFillSingleNode(mins, maxs, powers, emIds, leafAcc, nodeAcc);

      const uint32_t firstLeafIdx = SingleLeaf ? LightcutTestFirstLeafIdxSingle : LightcutTestFirstLeafIdxMulti;

      using Sampler   = sampling::StochasticLightcutTreeSampler<float32_t, uint32_t, LightcutTestNodeAccessor, LightcutTestLeafAccessor, LightcutTestSubAcc, Mode, NBL_LIGHTCUT_TREE_ARITY>;
      Sampler sampler = Sampler::create(nodeAcc, leafAcc, LightcutTestSubAcc::create(), firstLeafIdx, float32_t3(0.0f, 0.0f, 0.0f), float32_t3(0.0f, 1.0f, 0.0f));
      lightcutTestRun(sampler, input, output, true);
   }
};

using LightcutTreeMultiLeafExecutor  = LightcutTreeTestExecutorImpl<false, LightcutTestWeightMode>;
using LightcutTreeSingleLeafExecutor = LightcutTreeTestExecutorImpl<true, LightcutTestWeightMode>;

// --- AABB-driven scenarios ---------------------------------------------------
// The executors below share the multi-leaf wide-node layout (firstLeafIdx = 1)
// and differ only in the leaves' geometry / shading frame so each one
// exercises one branch of the weight function the default executor doesn't reach.

// All four leaves are placed entirely BELOW the shading tangent plane
// (normal +Y, shading point at origin). Every child should be killed by the
// `maxDotN <= 0` early-out in lightcutTreeChildWeight, the descent's wSum
// hits 0, and generate() returns the ~0u sentinel with pdf=0.
template<uint32_t Mode>
struct LightcutTreeBelowPlaneExecutor
{
   void operator()(NBL_CONST_REF_ARG(LightcutTreeInputValues) input, NBL_REF_ARG(LightcutTreeTestResults) output)
   {
      const float32_t3 mins[4]   = { float32_t3(1.0f, -2.5f, 1.0f), float32_t3(-2.0f, -2.0f, 1.0f), float32_t3(1.0f, -3.0f, -2.0f), float32_t3(-2.0f, -1.5f, -2.0f) };
      const float32_t3 maxs[4]   = { float32_t3(2.0f, -2.0f, 2.0f), float32_t3(-1.0f, -1.5f, 2.0f), float32_t3(2.0f, -2.5f, -1.0f), float32_t3(-1.0f, -1.0f, -1.0f) };
      const float32_t  powers[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
      const uint32_t   emIds[4]  = { 200u, 201u, 202u, 203u };

      LightcutTestLeafAccessor leafAcc;
      LightcutTestNodeAccessor nodeAcc;
      lightcutTestFillSingleNode(mins, maxs, powers, emIds, leafAcc, nodeAcc);

      using Sampler   = sampling::StochasticLightcutTreeSampler<float32_t, uint32_t, LightcutTestNodeAccessor, LightcutTestLeafAccessor, LightcutTestSubAcc, Mode, NBL_LIGHTCUT_TREE_ARITY>;
      Sampler sampler = Sampler::create(nodeAcc, leafAcc, LightcutTestSubAcc::create(), LightcutTestFirstLeafIdxMulti, float32_t3(0.0f, 0.0f, 0.0f), float32_t3(0.0f, 1.0f, 0.0f));
      // Leaf bbox isn't meaningful when generate() failed; zeros keep CPU and GPU comparable.
      lightcutTestRun(sampler, input, output, false);
   }
};

// Two live leaves (equal power, same orientation) at distances d and 2d from
// the shading point; the rest are zero-power padding. Inverse-square
// weighting should make the close leaf 4x more likely than the far one. We
// can't verify the ratio per-iteration (one pick per `u`) but the per-`u` pdfs
// must match the analytic CDF: pdf(close)=4/5, pdf(far)=1/5, and the boundary
// in `u` falls at 0.8. The tester adds those analytic checks on top of the
// generic consistency suite.
template<uint32_t Mode>
struct LightcutTreeDistanceFalloffExecutor
{
   void operator()(NBL_CONST_REF_ARG(LightcutTreeInputValues) input, NBL_REF_ARG(LightcutTreeTestResults) output)
   {
      // Slot 0: close, point-like leaf at (0, 1, 0) -> dist = 1
      // Slot 1: far,   point-like leaf at (0, 2, 0) -> dist = 2
      // Slots 2/3: zero-power padding well away.
      const float32_t  eps       = 1e-3f;
      const float32_t3 mins[4]   = { float32_t3(-eps, 1.0f - eps, -eps), float32_t3(-eps, 2.0f - eps, -eps), float32_t3(100.f, 100.f, 100.f), float32_t3(100.f, 100.f, 100.f) };
      const float32_t3 maxs[4]   = { float32_t3(eps, 1.0f + eps, eps), float32_t3(eps, 2.0f + eps, eps), float32_t3(100.f, 100.f, 100.f), float32_t3(100.f, 100.f, 100.f) };
      const float32_t  powers[4] = { 1.0f, 1.0f, 0.0f, 0.0f };
      const uint32_t   emIds[4]  = { 300u, 301u, 302u, 303u };

      LightcutTestLeafAccessor leafAcc;
      LightcutTestNodeAccessor nodeAcc;
      lightcutTestFillSingleNode(mins, maxs, powers, emIds, leafAcc, nodeAcc);

      using Sampler   = sampling::StochasticLightcutTreeSampler<float32_t, uint32_t, LightcutTestNodeAccessor, LightcutTestLeafAccessor, LightcutTestSubAcc, Mode, NBL_LIGHTCUT_TREE_ARITY>;
      Sampler sampler = Sampler::create(nodeAcc, leafAcc, LightcutTestSubAcc::create(), LightcutTestFirstLeafIdxMulti, float32_t3(0.0f, 0.0f, 0.0f), float32_t3(0.0f, 1.0f, 0.0f));
      lightcutTestRun(sampler, input, output, true);
   }
};

// Pathology test mirroring the user's real scene: one leaf with a TIGHT bbox
// and one with a huge inflated bbox spanning the shading point. Equal power.
// With the nearest-point distance + halfDiagSq floor (mode 0), the huge box's
// distSq floors to its own (large) half-diagonal^2 instead of collapsing to a
// tiny number, so it no longer steals weight from the tight near emitter, the
// inverse of the old centroid-distance behaviour. The tester only checks
// consistency (fwd==bwd, jacobian==1), not which leaf wins, so it passes either
// way; this scenario guards that the floor keeps the inflated box well-conditioned.
template<uint32_t Mode>
struct LightcutTreeInflatedBboxExecutor
{
   void operator()(NBL_CONST_REF_ARG(LightcutTreeInputValues) input, NBL_REF_ARG(LightcutTreeTestResults) output)
   {
      // Slot 0: tight emitter at (0, 5, 0), half-extent 0.01
      // Slot 1: inflated bbox spanning [-50,50]^3 (origin inside!)
      // Slots 2/3: zero-power padding
      const float32_t3 mins[4]   = { float32_t3(-0.01f, 4.99f, -0.01f), float32_t3(-50.0f, -50.0f, -50.0f), float32_t3(100.f, 100.f, 100.f), float32_t3(100.f, 100.f, 100.f) };
      const float32_t3 maxs[4]   = { float32_t3(0.01f, 5.01f, 0.01f), float32_t3(50.0f, 50.0f, 50.0f), float32_t3(100.f, 100.f, 100.f), float32_t3(100.f, 100.f, 100.f) };
      const float32_t  powers[4] = { 1.0f, 1.0f, 0.0f, 0.0f };
      const uint32_t   emIds[4]  = { 400u, 401u, 402u, 403u };

      LightcutTestLeafAccessor leafAcc;
      LightcutTestNodeAccessor nodeAcc;
      lightcutTestFillSingleNode(mins, maxs, powers, emIds, leafAcc, nodeAcc);

      using Sampler   = sampling::StochasticLightcutTreeSampler<float32_t, uint32_t, LightcutTestNodeAccessor, LightcutTestLeafAccessor, LightcutTestSubAcc, Mode, NBL_LIGHTCUT_TREE_ARITY>;
      Sampler sampler = Sampler::create(nodeAcc, leafAcc, LightcutTestSubAcc::create(), LightcutTestFirstLeafIdxMulti, float32_t3(0.0f, 0.0f, 0.0f), float32_t3(0.0f, 1.0f, 0.0f));
      lightcutTestRun(sampler, input, output, true);
   }
};

// 2-level synthetic tree (depth 2). Forces the descent loop to take TWO
// `nodeAcc.get()` taps + multiply two conditional probabilities, exercising
// the per-level pdf product + heap-walk math that single-level scenarios skip.
// Leaves cluster into 4 groups of 4 at distinct +Y octant centroids; per-group
// extents are small so the parent wide-nodes' bboxes (used for descent at root)
// are well-conditioned. Power is uniform across leaves so the test is sensitive
// to the distance/orientation terms rather than power dominating. Groups and
// leaf slots past the first LightcutTestRealChildren are zero-power padding.
template<uint32_t Mode>
struct LightcutTreeDepth2Executor
{
   void operator()(NBL_CONST_REF_ARG(LightcutTreeInputValues) input, NBL_REF_ARG(LightcutTreeTestResults) output)
   {
      // Group centroids (one per real root child), all in front of normal +Y.
      const float32_t3 groupCentroids[4] = { float32_t3(2.0f, 1.5f, 2.0f), float32_t3(-2.0f, 1.5f, 2.0f), float32_t3(2.0f, 2.5f, -2.0f), float32_t3(-2.0f, 3.5f, -2.0f) };
      // Per-leaf offset inside its group's local cluster (4 corners of a tiny cube).
      const float32_t3 leafOffsets[4] = { float32_t3(0.10f, 0.0f, 0.10f), float32_t3(-0.10f, 0.0f, 0.10f), float32_t3(0.10f, 0.0f, -0.10f), float32_t3(-0.10f, 0.0f, -0.10f) };
      const float32_t3 halfExt        = float32_t3(0.02f, 0.02f, 0.02f);
      const float32_t3 zero           = float32_t3(0.0f, 0.0f, 0.0f);

      // Fill leaves: leaf l = g * Arity + s, real iff both g and s are below LightcutTestRealChildren.
      LightcutTestLeafAccessorDepth2 leafAcc;
      NBL_UNROLL
      for (uint32_t g = 0u; g < LightcutTestArity; ++g)
      {
         NBL_UNROLL
         for (uint32_t s = 0u; s < LightcutTestArity; ++s)
         {
            const uint32_t   l    = g * LightcutTestArity + s;
            const bool       real = g < LightcutTestRealChildren && s < LightcutTestRealChildren;
            const float32_t3 c    = groupCentroids[real ? g : 0u] + leafOffsets[real ? s : 0u];
            leafAcc.data[l].bboxMin   = nbl::hlsl::select(real, c - halfExt, zero);
            leafAcc.data[l].bboxMax   = nbl::hlsl::select(real, c + halfExt, zero);
            leafAcc.data[l].emitterID = real ? 500u + l : ~0u;
         }
      }

      // Wide nodes: [0] root, children = groups, all internal (childLeafMask = 0);
      // [1..Arity] leaf parents, all slots leaves.
      LightcutTestNodeArrayAccessor nodeAcc;
      nodeAcc.data[0].childLeafMask = 0u;
      NBL_UNROLL
      for (uint32_t g = 0u; g < LightcutTestArity; ++g)
      {
         const bool real = g < LightcutTestRealChildren;
         float32_t3 mn = leafAcc.data[g * LightcutTestArity].bboxMin;
         float32_t3 mx = leafAcc.data[g * LightcutTestArity].bboxMax;
         NBL_UNROLL
         for (uint32_t s = 1u; s < LightcutTestRealChildren; ++s)
         {
            mn = min(mn, leafAcc.data[g * LightcutTestArity + s].bboxMin);
            mx = max(mx, leafAcc.data[g * LightcutTestArity + s].bboxMax);
         }
         nodeAcc.data[0].children[g].center     = nbl::hlsl::select(real, 0.5f * (mn + mx), zero);
         nodeAcc.data[0].children[g].halfExtent = nbl::hlsl::select(real, 0.5f * (mx - mn), zero);
         nodeAcc.data[0].children[g].power      = real ? float32_t(LightcutTestRealChildren) : 0.0f;
      }

      NBL_UNROLL
      for (uint32_t W = 1u; W <= LightcutTestArity; ++W)
      {
         nodeAcc.data[W].childLeafMask = LightcutTestAllLeafMask;
         const uint32_t g = W - 1u;
         NBL_UNROLL
         for (uint32_t s = 0u; s < LightcutTestArity; ++s)
         {
            const bool real = g < LightcutTestRealChildren && s < LightcutTestRealChildren;
            nodeAcc.data[W].children[s].center     = 0.5f * (leafAcc.data[g * LightcutTestArity + s].bboxMin + leafAcc.data[g * LightcutTestArity + s].bboxMax);
            nodeAcc.data[W].children[s].halfExtent = 0.5f * (leafAcc.data[g * LightcutTestArity + s].bboxMax - leafAcc.data[g * LightcutTestArity + s].bboxMin);
            nodeAcc.data[W].children[s].power      = real ? 1.0f : 0.0f;
         }
      }

      using Sampler   = sampling::StochasticLightcutTreeSampler<float32_t, uint32_t, LightcutTestNodeArrayAccessor, LightcutTestLeafAccessorDepth2, LightcutTestSubAcc, Mode, NBL_LIGHTCUT_TREE_ARITY>;
      Sampler sampler = Sampler::create(nodeAcc, leafAcc, LightcutTestSubAcc::create(), LightcutTestFirstLeafIdxDepth2, float32_t3(0.0f, 0.0f, 0.0f), float32_t3(0.0f, 1.0f, 0.0f));
      lightcutTestRun(sampler, input, output, true);
   }
};

#endif
