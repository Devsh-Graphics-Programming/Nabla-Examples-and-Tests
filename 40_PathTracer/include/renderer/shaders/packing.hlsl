#ifndef _PATHTRACER_40_PACKING_INCLUDED_
#define _PATHTRACER_40_PACKING_INCLUDED_

#include "nbl/builtin/hlsl/cpp_compat.hlsl"

#ifdef __HLSL_VERSION
namespace nbl
{
namespace this_example
{

// octahedral unit vectors (Cigolle et al. 2014), 16 bit per axis for ray, shading and geometric directions, 8 for the AOV vector
inline float32_t2 __octEncode(const float32_t3 n)
{
	const float32_t2 p    = n.xy / (hlsl::abs(n.x) + hlsl::abs(n.y) + hlsl::abs(n.z));
	const float32_t2 sgn  = float32_t2(hlsl::select(p.x >= 0.f, 1.f, -1.f), hlsl::select(p.y >= 0.f, 1.f, -1.f));
	const float32_t2 wrap = (hlsl::promote<float32_t2>(1.f) - hlsl::abs(p.yx)) * sgn;
	return float32_t2(hlsl::select(n.z >= 0.f, p.x, wrap.x), hlsl::select(n.z >= 0.f, p.y, wrap.y));
}
inline float32_t3 __octDecode(const float32_t2 p)
{
	float32_t3      n = float32_t3(p, 1.f - hlsl::abs(p.x) - hlsl::abs(p.y));
	const float32_t t = hlsl::max(-n.z, 0.f);
	n.x += hlsl::select(n.x >= 0.f, -t, t);
	n.y += hlsl::select(n.y >= 0.f, -t, t);
	return hlsl::normalize(n);
}
inline uint32_t packOct16(const float32_t3 n)
{
	const int32_t2 q = int32_t2(hlsl::floor(hlsl::clamp(__octEncode(n), hlsl::promote<float32_t2>(-1.f), hlsl::promote<float32_t2>(1.f)) * 32767.f + hlsl::promote<float32_t2>(0.5f)));
	const uint32_t2 u = asuint(q);
	return (u.x & 0xFFFFu) | (u.y << 16);
}
inline float32_t3 unpackOct16(const uint32_t packed)
{
	const int32_t2 q = asint(uint32_t2(packed << 16, packed)) >> 16;
	return __octDecode(hlsl::max(float32_t2(q) / 32767.f, hlsl::promote<float32_t2>(-1.f)));
}
inline uint32_t packOct8(const float32_t3 n)
{
	const int32_t2 q = int32_t2(hlsl::floor(hlsl::clamp(__octEncode(n), hlsl::promote<float32_t2>(-1.f), hlsl::promote<float32_t2>(1.f)) * 127.f + hlsl::promote<float32_t2>(0.5f)));
	const uint32_t2 u = asuint(q);
	return (u.x & 0xFFu) | ((u.y & 0xFFu) << 8);
}
inline float32_t3 unpackOct8(const uint32_t packed)
{
	const int32_t2 q = asint(uint32_t2(packed << 24, packed << 16)) >> 24;
	return __octDecode(hlsl::max(float32_t2(q) / 127.f, hlsl::promote<float32_t2>(-1.f)));
}

// half3 in 48 bits: x | y << 16 and z in the low half of the second word
inline uint32_t2 packHalf3(const float32_t3 v) { return uint32_t2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z)); }
inline float32_t3 unpackHalf3(const uint32_t2 p) { return float32_t3(f16tof32(p.x), f16tof32(p.x >> 16), f16tof32(p.y)); }

}
}
#endif
#endif
