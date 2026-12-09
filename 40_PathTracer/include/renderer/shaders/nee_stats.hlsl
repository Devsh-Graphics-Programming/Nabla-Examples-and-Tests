#ifndef _PATHTRACER_40_NEE_STATS_INCLUDED_
#define _PATHTRACER_40_NEE_STATS_INCLUDED_

#include "nbl/builtin/hlsl/cpp_compat.hlsl"

namespace nbl
{
namespace this_example
{

// SDebugProbe::neeStats counter indices, counted only with NBL_NEE_STATS
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsCalls         = 0u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsSelectionFail = 1u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsSilhDegen     = 2u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsDirDraws      = 3u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsDirDegen      = 4u;
// OBB path only, a draw below the shading horizon
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsDirZeroTarget = 5u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsTraced        = 6u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsConfirmed     = 7u;
// both paths, per call: the winner's BSDF is zero, so it is dropped untraced (part of NeeStatsNoUsable)
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsZeroContrib   = 8u;
// per CALL, not per draw: catches pdf == inf flushing every target/pdf to zero
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsNoUsable      = 9u;
// the empty-silhouette case split out of NeeStatsSilhDegen: the shading point is inside the OBB, the rest is horizon clipping
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsSilhInside    = 10u;
// light-tree candidate draws, and the level at which the early stop handed them to the subtree alias (tree + STOP_MAX_RATIO only)
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsTreeDraws     = 11u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsTreeStopRoot  = 12u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsTreeStopLevel1 = 13u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsTreeStopDeeper = 14u;
// OBB path only, per attempt: the picked box crosses the horizon, so the clip cut it without removing it
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsSilhCut       = 15u;
// two-ray NEE only: ray 1 hit the picked light's own geometry
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsLightHit      = 16u;
// the scene visibility ray hit nothing inside its bound
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsHitNothing    = 17u;
// reached the picked light, but with a zero contribution
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsHitNoContrib  = 18u;
// a contribution that is inf, NaN, negative or overflows when squared, left out of the moments
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsBadContrib    = 19u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeStatsCount         = 20u;
// SDebugProbe::neeStats
NBL_CONSTEXPR_STATIC_INLINE uint64_t NeeStatsByteOffset    = 32ull;

// variance block, apart from the counters above: SDebugProbe::neeVarianceCount, then neeSum and neeSumSq
NBL_CONSTEXPR_STATIC_INLINE uint64_t NeeVarianceByteOffset = NeeStatsByteOffset + uint64_t(NeeStatsCount) * 4ull;
// each attempt's value lands in one of many slots so no fp32 sum grows long enough to drop adds; the host adds the slots in double
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeMomentSlotsLog2    = 10u;
NBL_CONSTEXPR_STATIC_INLINE uint32_t NeeMomentSlots        = 1u << NeeMomentSlotsLog2;
NBL_CONSTEXPR_STATIC_INLINE uint64_t NeeMomentsByteOffset  = NeeVarianceByteOffset + 4ull;

}
}
#endif
