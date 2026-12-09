#ifndef _PATHTRACER_40_WAVEFRONT_POOL_LAYOUT_INCLUDED_
#define _PATHTRACER_40_WAVEFRONT_POOL_LAYOUT_INCLUDED_

#include "nbl/builtin/hlsl/cpp_compat.hlsl"
#include "nbl/builtin/hlsl/bda/struct_declare.hlsl"
#include "nbl/builtin/hlsl/indirect_commands.hlsl"
#ifdef __HLSL_VERSION
#include "renderer/shaders/pt_config.hlsl"
#include "renderer/shaders/packing.hlsl"
#include "nbl/builtin/hlsl/glsl_compat/core.hlsl"
#else // __HLSL_VERSION
#include <cstddef>
#endif // __HLSL_VERSION

// Wavefront Both pool records, declared once for C++ and HLSL; shaders reach their members through bda::__ptr<S>::deref()

namespace nbl
{
namespace this_example
{
struct SWavefrontPathRay;
struct SWavefrontPathColor;
struct SWavefrontPathThroughput;
struct SWavefrontPathState;
struct SWavefrontHitRecord;
struct SWavefrontAppendHeader;
struct SWavefrontTickets;
struct SWavefrontFrameStats;
struct SWavefrontEmissionRef;
struct SWavefrontNeeRef;
struct SWavefrontPixelCounters;
struct SWavefrontFinishedSample;
struct SWavefrontExtendTraceArgs;
struct SWavefrontPoolContext;
}
}

// a path is four 16 B records stored record-major: record r of path i at stream + (r * poolSize + i) * 16, so a warp's record loads coalesce
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontPathRay), 16,
	((origin, ::nbl::hlsl::float32_t3))
	((direction, uint32_t))
);
// the previous shading normal is oct16; at depth 1 the word holds the primary ray's tMin instead
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontPathColor), 16,
	((color, ::nbl::hlsl::float32_t3))
	((prevNormalOrPrimaryTMin, uint32_t))
);
// half r | half g, half b | half BSDF pdf (inf at depth 1); rng is the xoroshiro64 state
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontPathThroughput), 16,
	((throughputBsdfPdf, ::nbl::hlsl::uint32_t2))
	((rng, ::nbl::hlsl::uint32_t2))
);
// NEE selection cache (emitter ID | AOV low byte, pdf or the depth-1 any-hit xi), sample index | primary miss | AOV high byte, pixel | depth
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontPathState), 16,
	((neeEmitterAovLow, uint32_t))
	((neePdfOrPrimaryXi, uint32_t))
	((sampleIndexMissAovHigh, uint32_t))
	((pixelDepth, uint32_t))
);
// the shading normal is oct16
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontHitRecord), 16,
	((position, ::nbl::hlsl::float32_t3))
	((shadingNormal, uint32_t))
);
// count is the append cursor, groups the indirect dispatch it feeds
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontAppendHeader), 16,
	((count, uint32_t))
	((groupsX, uint32_t))
	((groupsY, uint32_t))
	((groupsZ, uint32_t))
);
// the regen ticket cursor and where this frame's window starts
NBL_HLSL_DEFINE_STRUCT((::nbl::this_example::SWavefrontTickets),
	((next, uint32_t))
	((frameStart, uint32_t))
);
// tickets issued this frame (clamped to the window) and the iteration whose regen exhausted the window
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontFrameStats), 16,
	((ticketsIssued, uint32_t))
	((exhaustedIteration, uint32_t))
);
// src indexes E_p and H, target the path's new home in E_1-p or D
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontEmissionRef), 16,
	((src, uint32_t))
	((target, uint32_t))
	((geometryKey, uint32_t))
	((primitiveID, uint32_t))
);
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontNeeRef), 8,
	((src, uint32_t))
	((target, uint32_t))
);
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontPixelCounters), 16,
	((samplesIssued, uint32_t))
	((pathsInFlight, uint32_t))
	((samplesFinished, uint32_t))
	((_pad, uint32_t))
);
// the 16 bit AOV vector | primary miss << 16
NBL_HLSL_DEFINE_ALIGNAS_STRUCT((::nbl::this_example::SWavefrontFinishedSample), 16,
	((color, ::nbl::hlsl::float32_t3))
	((aovAndPrimaryMiss, uint32_t))
);
// hlsl::TraceRaysIndirectCommand_t with addressable members, read by vkCmdTraceRaysIndirect2KHR
NBL_HLSL_DEFINE_STRUCT((::nbl::this_example::SWavefrontExtendTraceArgs),
	((raygenShaderRecordAddress, uint64_t))
	((raygenShaderRecordSize, uint64_t))
	((missShaderBindingTableAddress, uint64_t))
	((missShaderBindingTableSize, uint64_t))
	((missShaderBindingTableStride, uint64_t))
	((hitShaderBindingTableAddress, uint64_t))
	((hitShaderBindingTableSize, uint64_t))
	((hitShaderBindingTableStride, uint64_t))
	((callableShaderBindingTableAddress, uint64_t))
	((callableShaderBindingTableSize, uint64_t))
	((callableShaderBindingTableStride, uint64_t))
	((width, uint32_t))
	((height, uint32_t))
	((depth, uint32_t))
);
// host-written once per frame, the GPU only reads it
NBL_HLSL_DEFINE_STRUCT((::nbl::this_example::SWavefrontPoolContext),
	((pathStreams, uint64_t))
	((hitRecords, uint64_t))
	((doneStream, uint64_t))
	((appendHeaders, uint64_t))
	((tickets, uint64_t))
	((frameStats, uint64_t))
	((emissionRefs, uint64_t))
	((neeRefs, uint64_t))
	((pixelCounters, uint64_t))
	((finishedSamples, uint64_t))
	((extendTraces, uint64_t))
	((hostStatsSlot, uint64_t))
	((poolSize, uint32_t))
	((pixelCount, uint32_t))
	((finishedPerPixel, uint32_t))
	((ticketsPerFrame, uint32_t))
	((iterations, uint32_t))
);

namespace nbl
{
namespace this_example
{

#ifndef __HLSL_VERSION
static_assert(sizeof(SWavefrontPathRay) == 16 && sizeof(SWavefrontPathColor) == 16 && sizeof(SWavefrontPathThroughput) == 16 && sizeof(SWavefrontPathState) == 16);
static_assert(sizeof(SWavefrontHitRecord) == 16 && sizeof(SWavefrontAppendHeader) == 16 && sizeof(SWavefrontFrameStats) == 16);
static_assert(sizeof(SWavefrontEmissionRef) == 16 && sizeof(SWavefrontNeeRef) == 8 && sizeof(SWavefrontPixelCounters) == 16 && sizeof(SWavefrontFinishedSample) == 16);
static_assert(sizeof(SWavefrontExtendTraceArgs) == sizeof(hlsl::TraceRaysIndirectCommand_t));
static_assert(offsetof(SWavefrontExtendTraceArgs, width) == offsetof(hlsl::TraceRaysIndirectCommand_t, width));
static_assert(sizeof(SWavefrontPoolContext) == hlsl::size_of_v<SWavefrontPoolContext>);
static_assert(sizeof(SWavefrontExtendTraceArgs) == hlsl::size_of_v<SWavefrontExtendTraceArgs>);
#endif // !__HLSL_VERSION

// workgroup size of every compute stage, the resolve's square pixel tile, and the timed stages per iteration: regen, extend (with shade), emission, NEE-sample (with its shadow ray)
struct WavefrontKernels
{
	NBL_CONSTEXPR_STATIC_INLINE uint32_t WorkgroupSize      = 64u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t ResolveTileSize    = 8u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t StagesPerIteration = 4u;
};

// wavefront_prep stage ids (push constant wavefrontStage)
struct WavefrontPrepStage
{
	NBL_CONSTEXPR_STATIC_INLINE uint32_t AfterNee   = 0u;
	// before the first regen of a frame
	NBL_CONSTEXPR_STATIC_INLINE uint32_t FrameStart = 1u;
};

#ifdef __HLSL_VERSION
// base + index records of T, strided by the struct's own size
template<typename T>
hlsl::bda::__ptr<T> wavefrontRecordAt(const uint64_t base, const uint32_t index)
{
	return hlsl::bda::__ptr<T>::create(base + uint64_t(index) * hlsl::size_of_v<T>);
}

template<typename Ref>
uint32_t wavefrontAtomicAdd(Ref counter, const uint32_t value)
{
	return hlsl::glsl::atomicAdd(counter.__get_spv_ptr(), value);
}

// unique index per active lane from one atomic per wave, for counters every lane hits
template<typename Ref>
uint32_t wavefrontWaveAggregatedIncrement(Ref counter)
{
#if NBL_WAVEFRONT_SCALAR_ALLOC
	// wave ops in divergent code after an SER reorder fault on NVIDIA (Shader Instruction Error), one atomic per lane instead
	return wavefrontAtomicAdd(counter, 1u);
#else // NBL_WAVEFRONT_SCALAR_ALLOC
	// both counts over the whole active wave, outside the first-lane branch where only one lane is active
	const uint32_t count  = WaveActiveCountBits(true);
	const uint32_t prefix = WavePrefixCountBits(true);
	uint32_t       base   = 0u;
	if (WaveIsFirstLane())
		base = wavefrontAtomicAdd(counter, count);
	return WaveReadLaneFirst(base) + prefix;
#endif // NBL_WAVEFRONT_SCALAR_ALLOC
}

inline SWavefrontPoolContext loadPoolContext(const uint64_t address)
{
	return hlsl::bda::__ptr<SWavefrontPoolContext>::create(address).deref().load();
}

// a path decoded from its four records
struct SWavefrontPath
{
	float32_t3 rayOrigin;
	float32_t3 rayDir;
	uint32_t   depth;
	bool       primaryMiss;
	float32_t3 throughput;
	// 1/BSDF pdf of the bounce that produced rayDir, 0 for the primary ray
	float32_t  otherTechniqueHeuristic;
	float32_t3 color;
	uint32_t2  rng;
	// the previous shading point itself is rayOrigin less its self-intersection offset
	float32_t3 prevShadingNormal;
	uint32_t   prevNeeEmitterID;
	float32_t  prevNeeSelectionPdf;
	// depth 1 only, before the first shade: the primary ray's tMin and any-hit xi share the previous normal's and the cache pdf's words
	float32_t  primaryTMin;
	float32_t  primaryXi;
	// depth-1 normal, primary ray dir on a primary miss
	float32_t3 aovVector;
	uint32_t   pixel;
	uint32_t   sampleIndex;
};
#endif // __HLSL_VERSION

// one path of a stream (E0, E1 or D)
struct WavefrontPathRef
{
	NBL_CONSTEXPR_STATIC_INLINE uint32_t RecordSize       = hlsl::size_of_v<SWavefrontPathRay>;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t PathSize         = hlsl::size_of_v<SWavefrontPathRay> + hlsl::size_of_v<SWavefrontPathColor> + hlsl::size_of_v<SWavefrontPathThroughput> + hlsl::size_of_v<SWavefrontPathState>;
	// state.pixelDepth
	NBL_CONSTEXPR_STATIC_INLINE uint32_t PixelBits        = 23u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t PixelMask        = (1u << PixelBits) - 1u;
	// state.sampleIndexMissAovHigh: 4M samples per pixel, then the primary-miss bit and the AOV vector's high byte
	NBL_CONSTEXPR_STATIC_INLINE uint32_t SampleIndexBits  = 22u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t SampleIndexMask  = (1u << SampleIndexBits) - 1u;
	// the path ended as a primary miss, so its AOV vector is the ray direction and it counts as transparent
	NBL_CONSTEXPR_STATIC_INLINE uint32_t PrimaryMissBit   = 1u << SampleIndexBits;
	// the 16 bit AOV vector sits in the top byte of state.neeEmitterAovLow and state.sampleIndexMissAovHigh
	NBL_CONSTEXPR_STATIC_INLINE uint32_t AovShift         = 24u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t AovKeepMask      = (1u << AovShift) - 1u;
	// 24 bit emitter IDs (they stay below NonEmitterCustomIndex), all-ones stands for the ~0u "no cache" sentinel
	NBL_CONSTEXPR_STATIC_INLINE uint32_t CacheIDMask      = 0xFFFFFFu;
	// a ref target with this bit indexes D
	NBL_CONSTEXPR_STATIC_INLINE uint32_t TargetInDoneStream = 0x80000000u;

#ifdef __HLSL_VERSION
	// stream: the stream's base, poolSize: its entry count and so the record stride
	static WavefrontPathRef at(const uint64_t stream, const uint32_t poolSize, const uint32_t index)
	{
		WavefrontPathRef paths;
		paths.address      = stream + uint64_t(index) * RecordSize;
		paths.recordStride = poolSize * RecordSize;
		return paths;
	}

	hlsl::bda::__ptr<SWavefrontPathRay>        ray() { return hlsl::bda::__ptr<SWavefrontPathRay>::create(address); }
	hlsl::bda::__ptr<SWavefrontPathColor>      color() { return hlsl::bda::__ptr<SWavefrontPathColor>::create(address + recordStride); }
	hlsl::bda::__ptr<SWavefrontPathThroughput> throughput() { return hlsl::bda::__ptr<SWavefrontPathThroughput>::create(address + uint64_t(recordStride) * 2u); }
	hlsl::bda::__ptr<SWavefrontPathState>      state() { return hlsl::bda::__ptr<SWavefrontPathState>::create(address + uint64_t(recordStride) * 3u); }

	SWavefrontPathRay        loadRayRecord() { return ray().deref().load(); }
	SWavefrontPathColor      loadColorRecord() { return color().deref().load(); }
	SWavefrontPathThroughput loadThroughputRecord() { return throughput().deref().load(); }
	SWavefrontPathState      loadStateRecord() { return state().deref().load(); }

	// the packed records as they are, for passes that only touch a few fields and must keep their live registers down
	void storePacked(NBL_CONST_REF_ARG(SWavefrontPathRay) r, NBL_CONST_REF_ARG(SWavefrontPathColor) c, NBL_CONST_REF_ARG(SWavefrontPathThroughput) t, NBL_CONST_REF_ARG(SWavefrontPathState) s)
	{
		ray().deref().store(r);
		color().deref().store(c);
		throughput().deref().store(t);
		state().deref().store(s);
	}

	void store(NBL_CONST_REF_ARG(SWavefrontPath) path)
	{
		const bool      primary = path.depth == 1u;
		const uint32_t2 tp      = packHalf3(path.throughput);
		const uint32_t  aov     = packOct8(path.aovVector);
		// the heuristic travels as the BSDF pdf, whose half-float range covers every live path; inf encodes the primary ray's 0
		const float32_t bsdfPdf = 1.f / path.otherTechniqueHeuristic;
		SWavefrontPathRay r;
		r.origin    = path.rayOrigin;
		r.direction = packOct16(path.rayDir);
		SWavefrontPathColor c;
		c.color                   = path.color;
		c.prevNormalOrPrimaryTMin = hlsl::select(primary, asuint(path.primaryTMin), packOct16(path.prevShadingNormal));
		SWavefrontPathThroughput t;
		t.throughputBsdfPdf = uint32_t2(tp.x, tp.y | (f32tof16(bsdfPdf) << 16));
		t.rng               = path.rng;
		SWavefrontPathState s;
		s.neeEmitterAovLow       = (path.prevNeeEmitterID & CacheIDMask) | ((aov & 0xFFu) << AovShift);
		s.neePdfOrPrimaryXi      = hlsl::select(primary, asuint(path.primaryXi), asuint(path.prevNeeSelectionPdf));
		s.sampleIndexMissAovHigh = path.sampleIndex | hlsl::select(path.primaryMiss, PrimaryMissBit, 0u) | ((aov >> 8) << AovShift);
		s.pixelDepth             = path.pixel | (path.depth << PixelBits);
		storePacked(r, c, t, s);
	}

	SWavefrontPath load()
	{
		const SWavefrontPathRay        r = loadRayRecord();
		const SWavefrontPathColor      c = loadColorRecord();
		const SWavefrontPathThroughput t = loadThroughputRecord();
		const SWavefrontPathState      s = loadStateRecord();
		SWavefrontPath                 path;
		path.rayOrigin               = r.origin;
		path.rayDir                  = unpackOct16(r.direction);
		path.color                   = c.color;
		path.prevShadingNormal       = unpackOct16(c.prevNormalOrPrimaryTMin);
		path.primaryTMin             = asfloat(c.prevNormalOrPrimaryTMin);
		path.throughput              = unpackHalf3(t.throughputBsdfPdf);
		path.otherTechniqueHeuristic = 1.f / f16tof32(t.throughputBsdfPdf.y >> 16);
		path.rng                     = t.rng;
		const uint32_t cacheID       = s.neeEmitterAovLow & CacheIDMask;
		path.prevNeeEmitterID        = hlsl::select(cacheID == CacheIDMask, ~0u, cacheID);
		path.prevNeeSelectionPdf     = asfloat(s.neePdfOrPrimaryXi);
		path.primaryXi               = asfloat(s.neePdfOrPrimaryXi);
		path.sampleIndex             = sampleIndexOf(s);
		path.primaryMiss             = primaryMissOf(s);
		path.aovVector               = unpackOct8(aovBitsOf(s));
		path.pixel                   = pixelOf(s);
		path.depth                   = depthOf(s);
		return path;
	}

	float32_t3 loadColor() { return color().deref().color.load(); }
	void       addColor(const float32_t3 contribution)
	{
		hlsl::bda::__ptr<SWavefrontPathColor> record = color();
		record.deref().color.store(record.deref().color.load() + contribution);
	}
	// state field decodes, for passes that load the record once
	static uint32_t pixelOf(NBL_CONST_REF_ARG(SWavefrontPathState) s) { return s.pixelDepth & PixelMask; }
	static uint32_t depthOf(NBL_CONST_REF_ARG(SWavefrontPathState) s) { return s.pixelDepth >> PixelBits; }
	static uint32_t sampleIndexOf(NBL_CONST_REF_ARG(SWavefrontPathState) s) { return s.sampleIndexMissAovHigh & SampleIndexMask; }
	static bool     primaryMissOf(NBL_CONST_REF_ARG(SWavefrontPathState) s) { return (s.sampleIndexMissAovHigh & PrimaryMissBit) != 0u; }
	// the packOct8 AOV vector
	static uint32_t aovBitsOf(NBL_CONST_REF_ARG(SWavefrontPathState) s) { return (s.neeEmitterAovLow >> AovShift) | ((s.sampleIndexMissAovHigh >> AovShift) << 8); }
	static void     setAov(NBL_REF_ARG(SWavefrontPathState) s, const float32_t3 v)
	{
		const uint32_t aov = packOct8(v);
		s.neeEmitterAovLow       = (s.neeEmitterAovLow & AovKeepMask) | ((aov & 0xFFu) << AovShift);
		s.sampleIndexMissAovHigh = (s.sampleIndexMissAovHigh & AovKeepMask) | ((aov >> 8) << AovShift);
	}
	static void     setPrimaryMiss(NBL_REF_ARG(SWavefrontPathState) s, const bool primaryMiss)
	{
		s.sampleIndexMissAovHigh = (s.sampleIndexMissAovHigh & ~PrimaryMissBit) | hlsl::select(primaryMiss, PrimaryMissBit, 0u);
	}
	// NEE-sample's selection cache for the next bounce's deweight; the ID shares its word with half the AOV vector, which the write must keep
	uint32_t   loadNeeEmitterAovBits() { return state().deref().neeEmitterAovLow.load() & ~AovKeepMask; }
	void       storeNeeCache(const uint32_t emitterID, const float32_t pdf, const uint32_t aovBits)
	{
		hlsl::bda::__ptr<SWavefrontPathState> record = state();
		record.deref().neeEmitterAovLow.store((emitterID & CacheIDMask) | aovBits);
		record.deref().neePdfOrPrimaryXi.store(asuint(pdf));
	}

	uint64_t address; // the ray record of this path
	uint32_t recordStride; // poolSize * 16, 32 bits so it costs one register where a path stays live across a trace
#endif // __HLSL_VERSION
};

#ifdef __HLSL_VERSION
// E_parity[index]
inline WavefrontPathRef wavefrontStreamPath(NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx, const uint32_t parity, const uint32_t index)
{
	return WavefrontPathRef::at(ctx.pathStreams + uint64_t(parity) * ctx.poolSize * WavefrontPathRef::PathSize, ctx.poolSize, index);
}
// D[index]
inline WavefrontPathRef wavefrontDonePath(NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx, const uint32_t index)
{
	return WavefrontPathRef::at(ctx.doneStream, ctx.poolSize, index);
}
// targets are written by shade of iteration parity p into E_{1-p} or D
inline WavefrontPathRef wavefrontTargetPath(NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx, const uint32_t parity, const uint32_t target)
{
	const uint64_t stream = hlsl::select((target & WavefrontPathRef::TargetInDoneStream) != 0u, ctx.doneStream, ctx.pathStreams + uint64_t(parity ^ 1u) * ctx.poolSize * WavefrontPathRef::PathSize);
	return WavefrontPathRef::at(stream, ctx.poolSize, target & ~WavefrontPathRef::TargetInDoneStream);
}

struct SWavefrontHit
{
	float32_t3 hitPos;
	float32_t3 shadingNormal;
};

// hit stream, indexed like the E_p entry extend traced; position and normal only, the rare emission deweight carries the geometry key and primitive in its ref
struct WavefrontHitRef
{
	static WavefrontHitRef at(NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx, const uint32_t index)
	{
		WavefrontHitRef hits;
		hits.ptr = wavefrontRecordAt<SWavefrontHitRecord>(ctx.hitRecords, index);
		return hits;
	}

	void store(const float32_t3 hitPos, const float32_t3 shadingNormal)
	{
		SWavefrontHitRecord record;
		record.position      = hitPos;
		record.shadingNormal = packOct16(shadingNormal);
		ptr.deref().store(record);
	}

	SWavefrontHit load()
	{
		const SWavefrontHitRecord record = ptr.deref().load();
		SWavefrontHit             h;
		h.hitPos        = record.position;
		h.shadingNormal = unpackOct16(record.shadingNormal);
		return h;
	}

	hlsl::bda::__ptr<SWavefrontHitRecord> ptr;
};
#endif // __HLSL_VERSION

// the two extend trace commands, one per path stream: the host writes the SBT, the frame-start prep the dimensions, the appenders raise the height
struct WavefrontExtendTraces
{
	// launch width; the height covers the live paths of the stream
	NBL_CONSTEXPR_STATIC_INLINE uint32_t Width = 1024u;

#ifdef __HLSL_VERSION
	static hlsl::bda::__ptr<SWavefrontExtendTraceArgs> args(const uint64_t traces, const uint32_t parity) { return wavefrontRecordAt<SWavefrontExtendTraceArgs>(traces, parity); }
	// launch rows over `items` paths of E_parity
	static void setRowsFor(const uint64_t traces, const uint32_t parity, const uint32_t items)
	{
		hlsl::bda::__ptr<SWavefrontExtendTraceArgs> trace = args(traces, parity);
		trace.deref().width.store(Width);
		trace.deref().height.store((items + Width - 1u) / Width);
		trace.deref().depth.store(1u);
	}
	static void addLaunchRow(const uint64_t traces, const uint32_t parity) { wavefrontAtomicAdd(args(traces, parity).deref().height, 1u); }
#endif // __HLSL_VERSION
};

// append buffers: an atomic count and packed entries; each is consumed whole by one launch and emptied after
struct WavefrontAppendBuffers
{
	// header ids: the live path streams E0/E1, the done stream D's count by iteration parity sharing one storage, the emission and NEE refs, then {free capacity, regen groups}
	NBL_CONSTEXPR_STATIC_INLINE uint32_t Stream0            = 0u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t Stream1            = 1u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t DoneParity0        = 2u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t DoneParity1        = 3u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t Emission           = 4u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t Nee                = 5u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t RegenCapacity      = 6u;
	NBL_CONSTEXPR_STATIC_INLINE uint32_t HeaderCount        = 7u;
	// a clear frame empties Stream0 through Nee
	NBL_CONSTEXPR_STATIC_INLINE uint32_t LastClearedOnReset = Nee;

#ifdef __HLSL_VERSION
	static WavefrontAppendBuffers create(NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx)
	{
		WavefrontAppendBuffers appends;
		appends.headers         = ctx.appendHeaders;
		appends.ticketsAddress  = ctx.tickets;
		appends.emissionRefs    = ctx.emissionRefs;
		appends.neeRefs         = ctx.neeRefs;
		appends.extendTraces    = ctx.extendTraces;
		return appends;
	}

	static hlsl::bda::__ptr<SWavefrontAppendHeader> headerAt(const uint64_t headers, const uint32_t id) { return wavefrontRecordAt<SWavefrontAppendHeader>(headers, id); }
	hlsl::bda::__ptr<SWavefrontAppendHeader> header(const uint32_t id) { return headerAt(headers, id); }

	uint32_t count(const uint32_t id) { return header(id).deref().count.load(); }
	void     setCount(const uint32_t id, const uint32_t value) { header(id).deref().count.store(value); }
	// next entry of an append buffer, one atomic per wave
	uint32_t appendIndex(const uint32_t id) { return wavefrontWaveAggregatedIncrement(header(id).deref().count); }
	// the entry opening a workgroup adds it to the buffer's dispatch
	uint32_t appendIndexGrowingDispatch(const uint32_t id)
	{
		const uint32_t index = appendIndex(id);
		if ((index % WavefrontKernels::WorkgroupSize) == 0u)
			wavefrontAtomicAdd(header(id).deref().groupsX, 1u);
		return index;
	}
	// E_parity entry, the one opening a launch row adds it to the stream's extend trace height
	uint32_t appendToStream(const uint32_t parity)
	{
		const uint32_t index = appendIndex(Stream0 + parity);
		if ((index % WavefrontExtendTraces::Width) == 0u)
			WavefrontExtendTraces::addLaunchRow(extendTraces, parity);
		return index;
	}
	// 64-wide workgroups over `items`
	void setDispatchGroups(const uint32_t id, const uint32_t items)
	{
		hlsl::bda::__ptr<SWavefrontAppendHeader> h = header(id);
		h.deref().groupsX.store((items + WavefrontKernels::WorkgroupSize - 1u) / WavefrontKernels::WorkgroupSize);
		h.deref().groupsY.store(1u);
		h.deref().groupsZ.store(1u);
	}

	hlsl::bda::__ptr<SWavefrontTickets> tickets() { return hlsl::bda::__ptr<SWavefrontTickets>::create(ticketsAddress); }
	SWavefrontTickets loadTickets() { return tickets().deref().load(); }
	// the next ticket, one atomic per wave
	uint32_t takeTicket() { return wavefrontWaveAggregatedIncrement(tickets().deref().next); }

	SWavefrontNeeRef loadNeeRef(const uint32_t i) { return wavefrontRecordAt<SWavefrontNeeRef>(neeRefs, i).deref().load(); }
	void             pushNeeRef(const uint32_t src, const uint32_t target)
	{
		SWavefrontNeeRef ref;
		ref.src    = src;
		ref.target = target;
		wavefrontRecordAt<SWavefrontNeeRef>(neeRefs, appendIndexGrowingDispatch(Nee)).deref().store(ref);
	}
	SWavefrontEmissionRef loadEmissionRef(const uint32_t i) { return wavefrontRecordAt<SWavefrontEmissionRef>(emissionRefs, i).deref().load(); }
	void                  pushEmissionRef(const uint32_t src, const uint32_t target, const uint32_t geometryKey, const uint32_t primitiveID)
	{
		SWavefrontEmissionRef ref;
		ref.src         = src;
		ref.target      = target;
		ref.geometryKey = geometryKey;
		ref.primitiveID = primitiveID;
		wavefrontRecordAt<SWavefrontEmissionRef>(emissionRefs, appendIndexGrowingDispatch(Emission)).deref().store(ref);
	}

	uint64_t headers;
	uint64_t ticketsAddress;
	uint64_t emissionRefs;
	uint64_t neeRefs;
	uint64_t extendTraces;
#endif // __HLSL_VERSION
};

// this frame's stats, copied to the frame-in-flight's host-visible slot after the last iteration
struct WavefrontFrameStats
{
	NBL_CONSTEXPR_STATIC_INLINE uint32_t NotExhausted = 0xFFFFFFFFu;

#ifdef __HLSL_VERSION
	static WavefrontFrameStats create(NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx)
	{
		WavefrontFrameStats stats;
		stats.ptr      = hlsl::bda::__ptr<SWavefrontFrameStats>::create(ctx.frameStats);
		stats.hostSlot = hlsl::bda::__ptr<SWavefrontFrameStats>::create(ctx.hostStatsSlot);
		return stats;
	}

	SWavefrontFrameStats load() { return ptr.deref().load(); }
	void                 store(NBL_CONST_REF_ARG(SWavefrontFrameStats) value) { ptr.deref().store(value); }
	void                 copyToHostSlot() { hostSlot.deref().store(load()); }

	hlsl::bda::__ptr<SWavefrontFrameStats> ptr;
	hlsl::bda::__ptr<SWavefrontFrameStats> hostSlot;
#endif // __HLSL_VERSION
};

struct WavefrontPixelCounters
{
	// a pixel holds at most InFlightPerSpp * maxSppPerDispatch live paths
	NBL_CONSTEXPR_STATIC_INLINE uint32_t InFlightPerSpp = 2u;

#ifdef __HLSL_VERSION
	static WavefrontPixelCounters create(NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx, const uint32_t pixel)
	{
		WavefrontPixelCounters counters;
		counters.ptr = wavefrontRecordAt<SWavefrontPixelCounters>(ctx.pixelCounters, pixel);
		return counters;
	}

	// the RNG sequence index: issue order, unique per pixel
	uint32_t takeSampleIndex() { return wavefrontAtomicAdd(ptr.deref().samplesIssued, 1u); }
	uint32_t addInFlight(const uint32_t delta) { return wavefrontAtomicAdd(ptr.deref().pathsInFlight, delta); }
	uint32_t takeFinishedEntry() { return wavefrontAtomicAdd(ptr.deref().samplesFinished, 1u); }
	uint32_t loadSamplesFinished() { return ptr.deref().samplesFinished.load(); }
	void     clearAll()
	{
		SWavefrontPixelCounters zero;
		zero.samplesIssued   = 0u;
		zero.pathsInFlight   = 0u;
		zero.samplesFinished = 0u;
		zero._pad            = 0u;
		ptr.deref().store(zero);
	}
	void     clearFinished() { ptr.deref().samplesFinished.store(0u); }

	hlsl::bda::__ptr<SWavefrontPixelCounters> ptr;
#endif // __HLSL_VERSION
};

#ifdef __HLSL_VERSION
struct SWavefrontFinished
{
	float32_t3 color;
	bool       primaryMiss;
	// packOct8, the path's state AOV bits as they were
	uint32_t   aovBits;
};
#endif // __HLSL_VERSION

// a pixel's samples finished this frame, in arrival order: regen appends, the resolve reads them all and empties it
struct WavefrontFinishedSamples
{
	// at most InFlightPerSpp * spp carried in plus spp new tickets finish in one frame
	NBL_CONSTEXPR_STATIC_INLINE uint32_t CapacityPerSpp = 3u;

#ifdef __HLSL_VERSION
	static WavefrontFinishedSamples create(NBL_CONST_REF_ARG(SWavefrontPoolContext) ctx, const uint32_t pixel)
	{
		WavefrontFinishedSamples samples;
		samples.base = ctx.finishedSamples + uint64_t(pixel) * ctx.finishedPerPixel * hlsl::size_of_v<SWavefrontFinishedSample>;
		return samples;
	}

	void store(const uint32_t entry, NBL_CONST_REF_ARG(SWavefrontFinished) finished)
	{
		SWavefrontFinishedSample sample;
		sample.color             = finished.color;
		sample.aovAndPrimaryMiss = (finished.aovBits & 0xFFFFu) | hlsl::select(finished.primaryMiss, 0x10000u, 0u);
		wavefrontRecordAt<SWavefrontFinishedSample>(base, entry).deref().store(sample);
	}

	SWavefrontFinished load(const uint32_t entry)
	{
		const SWavefrontFinishedSample sample = wavefrontRecordAt<SWavefrontFinishedSample>(base, entry).deref().load();
		SWavefrontFinished             finished;
		finished.color       = sample.color;
		finished.primaryMiss = (sample.aovAndPrimaryMiss & 0x10000u) != 0u;
		finished.aovBits     = sample.aovAndPrimaryMiss & 0xFFFFu;
		return finished;
	}

	uint64_t base;
#endif // __HLSL_VERSION
};

}
}
#endif // _PATHTRACER_40_WAVEFRONT_POOL_LAYOUT_INCLUDED_
