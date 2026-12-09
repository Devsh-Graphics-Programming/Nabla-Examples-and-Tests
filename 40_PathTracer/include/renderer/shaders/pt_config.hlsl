#ifndef _PATHTRACER_40_PT_CONFIG_INCLUDED_
#define _PATHTRACER_40_PT_CONFIG_INCLUDED_

// Single home for every example-40 path-tracer compile-time knob.

// ---- variant selectors (CMake passes -D per pipeline variant; these are only the fallbacks) ----
// 0 = OBB clipped spherical pyramid, 1 = triangle uniform-area, 2 = triangle Arvo, 3 = triangle projected.
#ifndef NBL_NEE_LEAF_MODE
#define NBL_NEE_LEAF_MODE 0
#endif

// the wavefront architecture: extend+shade raygen, NEE sampled and traced in later compute stages
#ifndef NBL_WAVEFRONT
#define NBL_WAVEFRONT 0
#endif
// the wavefront raygen hands NEE to a later stage, so it compiles the sampler out
#define NBL_NEE_SAMPLES_HERE (!NBL_WAVEFRONT)
// Wavefront Both: pool = scale * maxResidentInvocations (0 = frame-sized), iterations per frame (0 = adaptive, else fixed, rounded to even)
#ifndef NBL_WAVEFRONT_POOL_SCALE
#define NBL_WAVEFRONT_POOL_SCALE 0
#endif
#ifndef NBL_WAVEFRONT_ITERATIONS
#define NBL_WAVEFRONT_ITERATIONS 0
#endif
// Wavefront Both extend: SER reorder by a 6 bit ray-direction key before tracing, for traversal coherence
#ifndef NBL_WAVEFRONT_SER_HINT
#define NBL_WAVEFRONT_SER_HINT 0
#endif

// SER reorder after continuation traces: costs 20-35% (live-state save/restore), no hint (emitter hit, mesh, silhouette size) recovered it, so off.
#ifndef NBL_PT_SER_REORDER
#define NBL_PT_SER_REORDER 0
#endif

// hit position: 0 = ray origin + t * dir, 1 = position fetch with edge-form barycentrics, 2 = position fetch with weighted vertices
#ifndef NBL_PT_POSITION_RECON_METHOD
#define NBL_PT_POSITION_RECON_METHOD 0
#endif

// sky + sun radiance on ray misses; 0 leaves only the scene's emitters lighting it (AOVs unchanged)
#ifndef NBL_PT_SKY_LIGHT
#define NBL_PT_SKY_LIGHT 0
#endif // NBL_PT_SKY_LIGHT

// Which meshes emit: 0 = the scene file's area emitters, 1 = random meshes at the GUI density. Radiance is random either way (no materials yet).
#ifndef NBL_RANDOM_EMITTER_SELECTION
#define NBL_RANDOM_EMITTER_SELECTION 0
#endif

// --benchmark rows: 0 = every setup for NBL_BENCH_BUDGET_MS, 1 = tree NEE-only and Both at fixed spp for a FLIP-vs-time sweep,
// 2 = the sweep's reference: OBB at MaxSPP under several other scramble seeds, so it shares no samples with the sweep,
// 3 = BxDF-only at MaxSPP under 32 more seeds, into the same reference dir
#ifndef NBL_BENCH_SPP_SWEEP
#define NBL_BENCH_SPP_SWEEP 0
#endif // NBL_BENCH_SPP_SWEEP
// --benchmark OBB reference seeds for NBL_BENCH_SPP_SWEEP 2, each at MaxSPP; fewer keep a 4K reference affordable
#ifndef NBL_BENCH_REFERENCE_SEEDS
#define NBL_BENCH_REFERENCE_SEEDS 1
#endif // NBL_BENCH_REFERENCE_SEEDS
// --benchmark time per row for NBL_BENCH_SPP_SWEEP 0, in ms
#ifndef NBL_BENCH_BUDGET_MS
#define NBL_BENCH_BUDGET_MS 1000
#endif // NBL_BENCH_BUDGET_MS
// --benchmark max path depth; 0 = the GUI value, else the scene's (the office asks for 35)
#ifndef NBL_BENCH_MAX_PATH_DEPTH
#define NBL_BENCH_MAX_PATH_DEPTH 35
#endif // NBL_BENCH_MAX_PATH_DEPTH

// Many-light benchmark: copies of the loaded scene's instances (1 = off). Mode 0 = the whole scene on a grid
// beside the original, 1 = only emitter instances, scattered within NBL_SCENE_REPLICA_SPREAD emitter extents of the original.
#ifndef NBL_SCENE_REPLICAS
#define NBL_SCENE_REPLICAS 1
#endif
#ifndef NBL_SCENE_REPLICA_MODE
#define NBL_SCENE_REPLICA_MODE 0
#endif
#ifndef NBL_SCENE_REPLICA_SPREAD
#define NBL_SCENE_REPLICA_SPREAD 50.f
#endif

// Emitter-selection proposal: 1 = power alias table (O(1)), 0 = stochastic light-cut tree descent.
#ifndef NBL_NEE_USE_ALIAS
#define NBL_NEE_USE_ALIAS 0
#endif

#define NBL_MIS_MODE_NEE_ONLY 0
#define NBL_MIS_MODE_BXDF_ONLY 1
#define NBL_MIS_MODE_BOTH 2
#ifndef NBL_MIS_MODE
#define NBL_MIS_MODE NBL_MIS_MODE_BOTH
#endif
#if NBL_WAVEFRONT && NBL_MIS_MODE != NBL_MIS_MODE_BOTH
#error "the wavefront path is Both-only (NBL_MIS_MODE 2)"
#endif

// ---- NEE estimator knobs ----
// Visibility. 1 = one closest-hit ray to where the ray leaves the emitter's extent (OBB slab exit / triangle plane), visible
// iff its hit is the picked emitter (exact). 0 = OBB only: closest hit on the emitter's own TLAS for rejection + lit distance,
// then a first-hit ray ending 2^-16 short of it, visible iff it hits nothing (an occluder in that last sliver is missed).
#ifndef NBL_NEE_SINGLE_RAY
#define NBL_NEE_SINGLE_RAY 1
#endif
// two-ray only: 1 = for emitters whose triangles tile their OBB (quads, box meshes) ray 1 is a slab test against the box, 0 = always a ray query
#ifndef NBL_NEE_ANALYTIC_BOX_HIT
#define NBL_NEE_ANALYTIC_BOX_HIT 1
#endif // NBL_NEE_ANALYTIC_BOX_HIT

// direction RIS candidates per leaf type and, for triangles, per selector: each setup gets the count that suits it
#ifndef NBL_NEE_RIS_CANDIDATES_OBB
#define NBL_NEE_RIS_CANDIDATES_OBB 1
#endif
#ifndef NBL_NEE_RIS_CANDIDATES_TRI_TREE
#define NBL_NEE_RIS_CANDIDATES_TRI_TREE 1
#endif
#ifndef NBL_NEE_RIS_CANDIDATES_TRI_ALIAS
#define NBL_NEE_RIS_CANDIDATES_TRI_ALIAS 1
#endif
#ifndef NBL_NEE_RIS_CANDIDATES
#if NBL_NEE_LEAF_MODE == 0
#define NBL_NEE_RIS_CANDIDATES NBL_NEE_RIS_CANDIDATES_OBB
#elif NBL_NEE_USE_ALIAS
#define NBL_NEE_RIS_CANDIDATES NBL_NEE_RIS_CANDIDATES_TRI_ALIAS
#else
#define NBL_NEE_RIS_CANDIDATES NBL_NEE_RIS_CANDIDATES_TRI_TREE
#endif // NBL_NEE_LEAF_MODE
#endif // NBL_NEE_RIS_CANDIDATES
// selection RIS candidates per method: each tree candidate is a full descent, an alias one is a table lookup; 1 skips the geometry target
// equal per leaf type so OBB vs triangle tree comparisons are fair
#ifndef NBL_NEE_LIGHT_CANDIDATES_TREE_OBB
#define NBL_NEE_LIGHT_CANDIDATES_TREE_OBB 2
#endif
#ifndef NBL_NEE_LIGHT_CANDIDATES_TREE_TRI
#define NBL_NEE_LIGHT_CANDIDATES_TREE_TRI 2
#endif
#ifndef NBL_NEE_LIGHT_CANDIDATES_TREE
#if NBL_NEE_LEAF_MODE == 0
#define NBL_NEE_LIGHT_CANDIDATES_TREE NBL_NEE_LIGHT_CANDIDATES_TREE_OBB
#else
#define NBL_NEE_LIGHT_CANDIDATES_TREE NBL_NEE_LIGHT_CANDIDATES_TREE_TRI
#endif // NBL_NEE_LEAF_MODE
#endif // NBL_NEE_LIGHT_CANDIDATES_TREE
#ifndef NBL_NEE_LIGHT_CANDIDATES_ALIAS
#define NBL_NEE_LIGHT_CANDIDATES_ALIAS 2
#endif
#ifndef NBL_NEE_LIGHT_CANDIDATES
#if NBL_NEE_USE_ALIAS
#define NBL_NEE_LIGHT_CANDIDATES NBL_NEE_LIGHT_CANDIDATES_ALIAS
#else
#define NBL_NEE_LIGHT_CANDIDATES NBL_NEE_LIGHT_CANDIDATES_TREE
#endif
#endif
// tree candidates descended together per group: wider overlaps more node loads, but duplicates the descent code (icache)
#ifndef NBL_NEE_TREE_BATCH
#if NBL_NEE_LIGHT_CANDIDATES % 2 == 0
#define NBL_NEE_TREE_BATCH 2
#else
#define NBL_NEE_TREE_BATCH NBL_NEE_LIGHT_CANDIDATES
#endif // NBL_NEE_LIGHT_CANDIDATES % 2 == 0
#endif // NBL_NEE_TREE_BATCH
#if NBL_NEE_LIGHT_CANDIDATES % NBL_NEE_TREE_BATCH != 0
#error "NBL_NEE_TREE_BATCH must divide NBL_NEE_LIGHT_CANDIDATES"
#endif // NBL_NEE_LIGHT_CANDIDATES % NBL_NEE_TREE_BATCH != 0

#ifndef NBL_NEE_SILHOUETTE_TEST
#define NBL_NEE_SILHOUETTE_TEST 0
#endif

// OBB MIS proxy pdf minus the uniform hemisphere density, 1/(2pi), or cos/pi for the projected variant: NEE's weight fades out as the box fills the hemisphere instead of stopping at its faces
#ifndef NBL_NEE_MIS_HEMISPHERE_ROLLOFF
#define NBL_NEE_MIS_HEMISPHERE_ROLLOFF 1
#endif // NBL_NEE_MIS_HEMISPHERE_ROLLOFF

// Geometry term in the RIS resample target: 2 = orient * bounded projected solid angle, 1 = orient/dist^2,
// 0 = orient only.
#ifndef NBL_NEE_GEOMTARGET_DISTANCE
#define NBL_NEE_GEOMTARGET_DISTANCE 2
#endif
// the light-cut tree weight mode that evaluates that target with unit power
#if NBL_NEE_GEOMTARGET_DISTANCE == 2
#define NBL_NEE_GEOMTARGET_WEIGHT_MODE 4u
#elif NBL_NEE_GEOMTARGET_DISTANCE == 1
#define NBL_NEE_GEOMTARGET_WEIGHT_MODE 0u
#else
#define NBL_NEE_GEOMTARGET_WEIGHT_MODE 3u
#endif

// OBB leaves: projected spherical rectangle vs plain; silhouette fit 1 = spherical rotating-caliper rectangle, else longest-edge
#ifndef NBL_NEE_PROJECTED_SPHRECT
#define NBL_NEE_PROJECTED_SPHRECT 0
#endif
// direction RIS target = pdf when the proposal already tracks the Lambertian cosine (projected samplers), else luma(throughput * bsdf * emission)
#ifndef NBL_NEE_RIS_TARGET_IS_PDF
#if (NBL_NEE_LEAF_MODE == 0 && NBL_NEE_PROJECTED_SPHRECT) || NBL_NEE_LEAF_MODE == 3
#define NBL_NEE_RIS_TARGET_IS_PDF 1
#else
#define NBL_NEE_RIS_TARGET_IS_PDF 0
#endif // projected proposal
#endif // NBL_NEE_RIS_TARGET_IS_PDF
#ifndef NBL_NEE_CALIPER
#define NBL_NEE_CALIPER 0
#endif // NBL_NEE_CALIPER
// OBB pyramid's plain spherical rectangle: 1 = area-sample the small rects that break Urena in fp32, 0 = Urena everywhere (cheaper setup and draw)
#ifndef NBL_NEE_SPHRECT_AREA_FALLBACK
#define NBL_NEE_SPHRECT_AREA_FALLBACK 1
#endif // NBL_NEE_SPHRECT_AREA_FALLBACK
// triangle leaves (Arvo, projected): 1 = area-sample the small triangles that break Arvo in fp32, 0 = Arvo everywhere
#ifndef NBL_NEE_SPHTRI_AREA_FALLBACK
#define NBL_NEE_SPHTRI_AREA_FALLBACK 1
#endif // NBL_NEE_SPHTRI_AREA_FALLBACK

// ---- light-cut tree descent. Overrides the builtin stochastic_lightcut_tree.hlsl defaults, which works
// only because this file is included before it. ----
// Branching factor of the CWBVH-N tree, 2, 4 or 8: node = 16 B + one uint4 per 4 children (32 B at 2 and 4), depth = log_Arity(emitters).
#ifndef NBL_LIGHTCUT_TREE_ARITY
#define NBL_LIGHTCUT_TREE_ARITY 4
#endif
// Weight mode: 0 power*orient/dist^2, 1 power, 2 uniform, 3 power*orient, 4 power*sphereSolidAngle*orient.
#ifndef NBL_LIGHTCUT_TREE_WEIGHT_MODE
#define NBL_LIGHTCUT_TREE_WEIGHT_MODE 4
#endif
#ifndef NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
#define NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED 0
#endif
#ifndef NBL_LIGHTCUT_TREE_PDF_FLOOR
#define NBL_LIGHTCUT_TREE_PDF_FLOOR 1e-3
#endif
#ifndef NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
#define NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED 0
#endif
#ifndef NBL_LIGHTCUT_TREE_STOP_MAX_RATIO
#define NBL_LIGHTCUT_TREE_STOP_MAX_RATIO 0.5
#endif
// the subtree alias pick is one dependent load (offset arithmetic, both pdfs in the entry), so a stop saves (levels below - 1) round trips
#ifndef NBL_LIGHTCUT_TREE_STOP_MIN_LEVELS_BELOW
#define NBL_LIGHTCUT_TREE_STOP_MIN_LEVELS_BELOW 2
#endif // NBL_LIGHTCUT_TREE_STOP_MIN_LEVELS_BELOW
// stop only where every live child is small in angle, radius^2 < FAR_RATIO_SQ * distance^2 (0.1 ~ 18 degrees radius),
// so the clusters around the shading point, whose bounds saturate to power only, keep descending
#ifndef NBL_LIGHTCUT_TREE_STOP_FAR_GATE
#define NBL_LIGHTCUT_TREE_STOP_FAR_GATE 1
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATE
#ifndef NBL_LIGHTCUT_TREE_STOP_FAR_RATIO_SQ
#define NBL_LIGHTCUT_TREE_STOP_FAR_RATIO_SQ 0.1
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_RATIO_SQ

// ---- alias-index bit widths. C++ builder and HLSL sampler must agree, more than 2^Log2N leaves
// overflows the packed index and corrupts selection. ----
#ifndef NBL_LIGHTCUT_TREE_ALIAS_LOG2N_OBB
#define NBL_LIGHTCUT_TREE_ALIAS_LOG2N_OBB 16u
#endif
#ifndef NBL_LIGHTCUT_TREE_ALIAS_LOG2N_TRI
#define NBL_LIGHTCUT_TREE_ALIAS_LOG2N_TRI 22u
#endif
#ifndef NBL_LIGHTCUT_TREE_ALIAS_LOG2N
#if NBL_NEE_LEAF_MODE != 0
#define NBL_LIGHTCUT_TREE_ALIAS_LOG2N NBL_LIGHTCUT_TREE_ALIAS_LOG2N_TRI
#else
#define NBL_LIGHTCUT_TREE_ALIAS_LOG2N NBL_LIGHTCUT_TREE_ALIAS_LOG2N_OBB
#endif
#endif

// ---- diagnostics (skew timings; keep 0 for benchmark runs) ----
#ifndef NBL_NEE_STATS
#define NBL_NEE_STATS 0
#endif

#endif // _PATHTRACER_40_PT_CONFIG_INCLUDED_
