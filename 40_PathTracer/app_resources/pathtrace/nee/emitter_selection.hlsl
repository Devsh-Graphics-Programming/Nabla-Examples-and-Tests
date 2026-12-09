#ifndef _PATHTRACER_40_NEE_EMITTER_SELECTION_INCLUDED_
#define _PATHTRACER_40_NEE_EMITTER_SELECTION_INCLUDED_

#include "common.hlsl"

namespace nbl
{
namespace this_example
{
namespace nee
{
#if NBL_NEE_SAMPLES_HERE
inline BDALightTreeLeafAccessor leafAccessor() { return BDALightTreeLeafAccessor::create(gScene.init.pEmitters, gScene.init.numEmitters); }

inline LightTreeLeaf getLeaf(const uint32_t emitterIdx)
{
   LightTreeLeaf leaf;
   leafAccessor().template get<LightTreeLeaf, uint32_t>(emitterIdx, leaf);
   return leaf;
}

inline LightTreeSampler lightTree(const float32_t3 observer, const float32_t3 normal)
{
   return LightTreeSampler::create(BDALightTreeNodeAccessor::create(gScene.init.pLightTreeNodes),
      leafAccessor(),
      BDASubtreeAliasAccessor::create(gScene.init.pSubtreeAlias, gScene.init.lightTreeFirstLeafIndex),
      gScene.init.lightTreeFirstLeafIndex,
      observer,
      normal);
}

inline AliasSampler aliasTable()
{
   return AliasSampler::create(BDAReadAccessor<uint32_t>::create(gScene.init.pAliasEntries), BDAReadAccessor<float32_t>::create(gScene.init.pAliasPdf), gScene.init.aliasTableSize);
}

// Geometry-only selection RIS target, power lives in the proposal and cancels: the descent's child weight with unit power (NBL_NEE_GEOMTARGET_DISTANCE).
inline float32_t geomTarget(const float32_t3 bboxMin, const float32_t3 bboxMax, const float32_t3 x, const float32_t3 n)
{
   nbl::hlsl::sampling::LightcutTreeChild<float32_t> box;
   box.center     = 0.5f * (bboxMin + bboxMax);
   box.halfExtent = 0.5f * (bboxMax - bboxMin);
   box.power      = 1.f;
   return nbl::hlsl::sampling::LightcutTreeChildWeight<float32_t, NBL_NEE_GEOMTARGET_WEIGHT_MODE>::compute(box, x, n);
}

struct SLightCandidate
{
   uint32_t   emitterID;
   float32_t3 bboxMin;
   float32_t3 bboxMax;
   float32_t  pProposal; // normalized leaf-selection pdf of the proposal
   float32_t  geomTarget; // resample weight, geometry only
};

// the selection proposal at one shading point: the alias table, or the tree with its root evaluated once for every candidate
struct SProposal
{
   static SProposal create(const float32_t3 hitPos, const float32_t3 shadingNormal)
   {
      SProposal proposal;
      proposal.hitPos        = hitPos;
      proposal.shadingNormal = shadingNormal;
#if !NBL_NEE_USE_ALIAS
      proposal.tree = lightTree(hitPos, shadingNormal);
      proposal.root = proposal.tree.evaluateRoot();
#endif
      return proposal;
   }

#if NBL_NEE_USE_ALIAS
   // one leaf from the proposal, tagged with its resample target
   SLightCandidate draw(const float32_t u)
   {
      SLightCandidate          c;
      AliasSampler             alias = aliasTable();
      AliasSampler::cache_type aliasCache;
      c.emitterID              = alias.generate(u, aliasCache);
      c.pProposal              = alias.forwardPdf(u, aliasCache);
      const LightTreeLeaf leaf = getLeaf(c.emitterID);
      c.bboxMin                = leaf.bboxMin;
      c.bboxMax                = leaf.bboxMax;
      return tagged(c);
   }
#else
   SLightCandidate fromTree(NBL_CONST_REF_ARG(LightTreeSampler::cache_type) treeCache)
   {
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      const uint32_t stop = treeCache.stopDepth;
      neeStatsAdd(NeeStatsTreeDraws, 1u);
      neeStatsAdd(NeeStatsTreeStopRoot, hlsl::select(stop == 0u, 1u, 0u));
      neeStatsAdd(NeeStatsTreeStopLevel1, hlsl::select(stop == 1u, 1u, 0u));
      neeStatsAdd(NeeStatsTreeStopDeeper, hlsl::select(stop - 2u < ~0u - 2u, 1u, 0u));
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      SLightCandidate c;
      c.emitterID = treeCache.leaf.emitterID;
      c.pProposal = treeCache.pdf;
      c.bboxMin   = treeCache.leaf.bboxMin;
      c.bboxMax   = treeCache.leaf.bboxMax;
      return tagged(c);
   }
#endif // NBL_NEE_USE_ALIAS

   SLightCandidate tagged(SLightCandidate c)
   {
      const bool valid = hlsl::select(c.pProposal > 0.f, c.emitterID < NonEmitterCustomIndex, false);
#if NBL_NEE_LIGHT_CANDIDATES > 1
      c.geomTarget = hlsl::select(valid, geomTarget(c.bboxMin, c.bboxMax, hitPos, shadingNormal), 0.f);
#else
      // a lone candidate always wins and its target cancels in the weight, only validity matters
      c.geomTarget = hlsl::select(valid, 1.f, 0.f);
#endif
      return c;
   }

   float32_t3 hitPos;
   float32_t3 shadingNormal;
#if !NBL_NEE_USE_ALIAS
   LightTreeSampler             tree;
   LightTreeSampler::level_type root;
#endif
};

struct SEmitterSelection
{
   uint32_t  emitterID; // NonEmitterCustomIndex when no candidate had a positive target
   float32_t proposalPdf;
   float32_t weight; // the selection RIS weight (1/M) sum(t_i/p_i) / t_winner
};

inline void considerCandidate(NBL_CONST_REF_ARG(SLightCandidate) cand, NBL_REF_ARG(SEmitterSelection) sel, NBL_REF_ARG(float32_t) sumTarget, NBL_REF_ARG(float32_t) winnerTarget, NBL_REF_ARG(float32_t) pick)
{
   if (cand.geomTarget > 0.f)
   {
      if (reservoirAccept(cand.geomTarget, sumTarget, pick))
      {
         sel.emitterID   = cand.emitterID;
         sel.proposalPdf = cand.pProposal;
         winnerTarget    = cand.geomTarget;
      }
   }
}

// selection RIS over NBL_NEE_LIGHT_CANDIDATES draws, correlated (one uniform rotated per index) but each marginally uniform, so the proposal pdf stays exact
inline SEmitterSelection selectEmitter(const float32_t3 hitPos, const float32_t3 shadingNormal, const float32_t u, float32_t pick)
{
   SEmitterSelection sel;
   sel.emitterID          = NonEmitterCustomIndex;
   sel.proposalPdf        = 0.f;
   sel.weight             = 0.f;
   float32_t sumTarget    = 0.f;
   float32_t winnerTarget = 0.f;
   SProposal proposal     = SProposal::create(hitPos, shadingNormal);
#if NBL_NEE_USE_ALIAS
   for (uint16_t m = 0u; m < uint16_t(NBL_NEE_LIGHT_CANDIDATES); ++m)
      considerCandidate(proposal.draw(rotate1(u, uint32_t(m), uint32_t(NBL_NEE_LIGHT_CANDIDATES))), sel, sumTarget, winnerTarget, pick);
#else
   NBL_HLSL_LOOP
   for (uint32_t group = 0u; group < uint32_t(NBL_NEE_LIGHT_CANDIDATES / NBL_NEE_TREE_BATCH); ++group)
   {
      float32_t us[NBL_NEE_TREE_BATCH];
      NBL_UNROLL
      for (uint32_t j = 0u; j < uint32_t(NBL_NEE_TREE_BATCH); ++j)
         us[j] = rotate1(u, group * uint32_t(NBL_NEE_TREE_BATCH) + j, uint32_t(NBL_NEE_LIGHT_CANDIDATES));
      const nbl::hlsl::sampling::LightcutTreeBatch<uint32_t, LightTreeSampler::cache_type, NBL_NEE_TREE_BATCH> draws = proposal.tree.template generateBatch<NBL_NEE_TREE_BATCH>(us, proposal.root);
      NBL_UNROLL
      for (uint32_t j = 0u; j < uint32_t(NBL_NEE_TREE_BATCH); ++j)
         considerCandidate(proposal.fromTree(draws.cache[j]), sel, sumTarget, winnerTarget, pick);
   }
#endif // NBL_NEE_USE_ALIAS
   // resample weight w_i means target = w_i * p_i: power * geom for the alias, the tree pdf times its leaf geometry for the tree
   sel.weight = (sumTarget / float32_t(NBL_NEE_LIGHT_CANDIDATES)) / (winnerTarget * sel.proposalPdf);
   neeStatsAdd(NeeStatsSelectionFail, hlsl::select(sel.emitterID == NonEmitterCustomIndex, 1u, 0u));
   return sel;
}

// the proposal pdf of selecting this emitter from a shading point, what the forward side caches
inline float32_t emitterSelectBackPdf(const uint32_t emitterIdx, const float32_t3 observer, const float32_t3 normal)
{
#if NBL_NEE_USE_ALIAS
   return aliasTable().backwardPdf(emitterIdx);
#else
   LightTreeSampler tree = lightTree(observer, normal);
   return tree.backwardPdf(gScene.init.lightTreeFirstLeafIndex + emitterIdx);
#endif
}
#endif // NBL_NEE_SAMPLES_HERE
} // namespace nee
} // namespace this_example
} // namespace nbl

#endif