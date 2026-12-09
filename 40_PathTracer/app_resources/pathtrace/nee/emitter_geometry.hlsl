#ifndef _PATHTRACER_40_NEE_EMITTER_GEOMETRY_INCLUDED_
#define _PATHTRACER_40_NEE_EMITTER_GEOMETRY_INCLUDED_

#include "common.hlsl"

namespace nbl
{
namespace this_example
{
namespace nee
{
#if NBL_NEE_SAMPLES_HERE
#if NBL_NEE_LEAF_MODE == 0
// an OBB emitter in the world frame relative to a shading point; the shading plane only enters as the clip normal
struct SOBBEmitter
{
   // the record is 3 rows of the box-to-world affine: xyz columns are the edge vectors, w the min corner
   static SOBBEmitter create(const uint32_t emitterID, const float32_t3 observer)
   {
      const uint64_t   addr = gScene.init.pEmitterOBB + uint64_t(emitterID) * uint64_t(EmitterOBBRecordSize);
      const float32_t4 r0   = vk::RawBufferLoad<float32_t4>(addr + 0ull, 16u);
      const float32_t4 r1   = vk::RawBufferLoad<float32_t4>(addr + 16ull, 16u);
      const float32_t4 r2   = vk::RawBufferLoad<float32_t4>(addr + 32ull, 16u);
      SOBBEmitter      self;
      self.view.minCorner  = float32_t3(r0.w, r1.w, r2.w) - observer;
      self.view.columns[0] = float32_t3(r0.x, r1.x, r2.x);
      self.view.columns[1] = float32_t3(r0.y, r1.y, r2.y);
      self.view.columns[2] = float32_t3(r0.z, r1.z, r2.z);
      return self;
   }

   // false when the horizon-clipped silhouette is empty (observer inside the box, or the box below the horizon)
   bool createPyramid(const float32_t3 horizon, NBL_REF_ARG(pyramid_t) pyramid, const bool countStats) NBL_CONST_MEMBER_FUNC
   {
      const shapes::ClippedSilhouette silhouette = shapes::ClippedSilhouette::create(view, horizon);
      if (silhouette.count == 0u)
         return false;
      neeStatsAdd(NeeStatsSilhCut, hlsl::select(countStats, hlsl::select(silhouette.positiveCount < silhouette.getVertexCount(), 1u, 0u), 0u));
      pyramid = pyramid_t::create(silhouette, view, horizon);
      return true;
   }

   // the observer projects within every edge's extent
   bool observerInside() NBL_CONST_MEMBER_FUNC
   {
      const float32_t3 proj   = -float32_t3(hlsl::dot(view.columns[0], view.minCorner), hlsl::dot(view.columns[1], view.minCorner), hlsl::dot(view.columns[2], view.minCorner));
      const float32_t3 extent = float32_t3(hlsl::dot(view.columns[0], view.columns[0]), hlsl::dot(view.columns[1], view.columns[1]), hlsl::dot(view.columns[2], view.columns[2]));
      return hlsl::select(hlsl::all(proj >= float32_t3(0, 0, 0)), hlsl::all(proj <= extent), false);
   }

   // for an emitter that fills its box: where a ray from the observer along dir enters the box, 0 when it misses;
   // a flat box (thin axis zeroed in column 0) is its face's plane, bounded by the other two edges
   float32_t frontHitDistance(const float32_t3 dir) NBL_CONST_MEMBER_FUNC
   {
      if (hlsl::dot(view.columns[0], view.columns[0]) == 0.f)
      {
         const float32_t3 n   = hlsl::cross(view.columns[1], view.columns[2]);
         const float32_t  t   = hlsl::dot(view.minCorner, n) / hlsl::dot(dir, n);
         const float32_t3 p   = dir * t - view.minCorner;
         const float32_t2 uv  = float32_t2(hlsl::dot(p, view.columns[1]) / hlsl::dot(view.columns[1], view.columns[1]), hlsl::dot(p, view.columns[2]) / hlsl::dot(view.columns[2], view.columns[2]));
         const bool       hit = hlsl::select(t > 0.f, hlsl::select(hlsl::all(uv >= float32_t2(0, 0)), hlsl::all(uv <= float32_t2(1, 1)), false), false);
         return hlsl::select(hit, t, 0.f);
      }
      const shapes::OBBView<float32_t>::Intersection box = view.rayIntersection(float32_t3(0, 0, 0), dir);
      return hlsl::select(box.hit, box.tMin, 0.f);
   }

   shapes::OBBView<float32_t> view;
};

// an emitter's world-to-model affine and the gTLASes slot of its own geometry, for the two-ray visibility
struct SEmitterRayQueryRecord
{
   static SEmitterRayQueryRecord load(const uint32_t emitterID)
   {
      const uint64_t         addr = gScene.init.pEmitterRayQuery + uint64_t(emitterID) * uint64_t(EmitterRayQueryRecordSize);
      SEmitterRayQueryRecord rec;
      rec.r0       = vk::RawBufferLoad<float32_t4>(addr + 0ull, 16u);
      rec.r1       = vk::RawBufferLoad<float32_t4>(addr + 16ull, 16u);
      rec.r2       = vk::RawBufferLoad<float32_t4>(addr + 32ull, 16u);
      rec.tlasSlot = vk::RawBufferLoad<uint32_t>(addr + 48ull, 4u);
      rec.fillsBox = vk::RawBufferLoad<uint32_t>(addr + 52ull, 4u);
      return rec;
   }

   float32_t3 transformPoint(const float32_t3 p) NBL_CONST_MEMBER_FUNC { return float32_t3(hlsl::dot(r0.xyz, p) + r0.w, hlsl::dot(r1.xyz, p) + r1.w, hlsl::dot(r2.xyz, p) + r2.w); }

   // no translation and not renormalized, so a model-space hit t is already the world-space distance
   float32_t3 transformDirection(const float32_t3 d) NBL_CONST_MEMBER_FUNC { return float32_t3(hlsl::dot(r0.xyz, d), hlsl::dot(r1.xyz, d), hlsl::dot(r2.xyz, d)); }

   float32_t4 r0;
   float32_t4 r1;
   float32_t4 r2;
   uint32_t   tlasSlot;
   uint32_t   fillsBox;
};
#else
// a triangle emitter (prior art baseline), world-space verts in their own buffer so the OBB record stays 48 B; LEAF_MODE 1 uniform area, 2 Arvo, 3 projected solid angle
struct STriangleEmitter
{
   using sphtri_sampler_t           = sampling::SphericalTriangle<float32_t, sampling::STA_ARVO, NBL_NEE_SPHTRI_AREA_FALLBACK != 0>;
   using projected_sphtri_sampler_t = sampling::ProjectedSphericalTriangle<float32_t, true, NBL_NEE_SPHTRI_AREA_FALLBACK != 0>;

   static STriangleEmitter create(const uint32_t emitterID)
   {
      const uint64_t   addr = gScene.init.pEmitterTriVerts + uint64_t(emitterID) * uint64_t(EmitterTriVertsRecordSize);
      STriangleEmitter self;
      self.v0 = vk::RawBufferLoad<float32_t3>(addr + 0ull, 4u);
      self.v1 = vk::RawBufferLoad<float32_t3>(addr + 12ull, 4u);
      self.v2 = vk::RawBufferLoad<float32_t3>(addr + 24ull, 4u);
      return self;
   }

   // dirPdf is the realized density, dirWeight the MIS weight; dirWeight must match backwardWeight or MIS stops summing to 1 (they differ only for the projected warp)
   bool generateDirection(
      const float32_t3 origin, const float32_t3 normal, const float32_t2 xi, NBL_REF_ARG(float32_t3) L, NBL_REF_ARG(float32_t) dirPdf, NBL_REF_ARG(float32_t) dirWeight) NBL_CONST_MEMBER_FUNC
   {
#if NBL_NEE_LEAF_MODE == 1
      const float32_t3 edge0      = v1 - v0;
      const float32_t3 edge1      = v2 - v0;
      const float32_t  sqrtU      = hlsl::sqrt(xi.x);
      const float32_t3 pnt        = v0 + edge0 * (1.f - sqrtU) + edge1 * sqrtU * xi.y;
      L                           = pnt - origin;
      const float32_t distanceSq  = hlsl::dot(L, L);
      const float32_t rcpDistance = hlsl::rsqrt(distanceSq);
      L *= rcpDistance;
      dirPdf    = distanceSq / hlsl::abs(hlsl::dot(hlsl::cross(edge0, edge1) * 0.5f, L));
      dirWeight = dirPdf;
#else
      const float32_t3 vertices[3] = { v0, v1, v2 };
      const shapes::SphericalTriangle<float32_t> st = shapes::SphericalTriangle<float32_t>::create(vertices, origin);
#if NBL_NEE_LEAF_MODE == 2
      sphtri_sampler_t             sst = sphtri_sampler_t::create(st, vertices, origin);
      sphtri_sampler_t::cache_type cache;
      L         = sst.generate(xi, cache);
      dirPdf    = sst.forwardPdf(xi, cache);
      dirWeight = dirPdf;
#else
      projected_sphtri_sampler_t             pst = projected_sphtri_sampler_t::create(st, vertices, origin, normal, false);
      projected_sphtri_sampler_t::cache_type pstCache;
      L         = pst.generate(xi, pstCache);
      dirPdf    = pst.forwardPdf(xi, pstCache);
      dirWeight = pst.forwardWeight(xi, pstCache);
#endif
#endif
      return hlsl::select(dirPdf > numeric_limits<float32_t>::min, hlsl::select(hlsl::isinf(dirPdf), false, !hlsl::any(hlsl::isnan(L))), false);
   }

   // the MIS weight generateDirection gives for direction L hitting the triangle at distance dist
   float32_t backwardWeight(const float32_t3 origin, const float32_t3 normal, const float32_t3 L, const float32_t dist) NBL_CONST_MEMBER_FUNC
   {
#if NBL_NEE_LEAF_MODE == 1
      const float32_t3 normalTimesArea = hlsl::cross(v1 - v0, v2 - v0) * 0.5f;
      const float32_t  denom           = hlsl::abs(hlsl::dot(normalTimesArea, L));
      return hlsl::select(denom > numeric_limits<float32_t>::min, dist * dist / denom, 0.f);
#else
      const float32_t3 vertices[3] = { v0, v1, v2 };
      const shapes::SphericalTriangle<float32_t> st = shapes::SphericalTriangle<float32_t>::create(vertices, origin);
#if NBL_NEE_LEAF_MODE == 2
      sphtri_sampler_t triSampler = sphtri_sampler_t::create(st, vertices, origin);
#else
      projected_sphtri_sampler_t triSampler = projected_sphtri_sampler_t::create(st, vertices, origin, normal, false);
#endif
      return triSampler.backwardWeight(L);
#endif
   }

   // distance along dir from origin to the triangle's plane, the shadow ray's bound
   float32_t planeDistance(const float32_t3 origin, const float32_t3 dir) NBL_CONST_MEMBER_FUNC
   {
      const float32_t3 n = hlsl::cross(v1 - v0, v2 - v0);
      return hlsl::dot(v0 - origin, n) / hlsl::dot(dir, n);
   }

   float32_t3 v0;
   float32_t3 v1;
   float32_t3 v2;
};
#endif // NBL_NEE_LEAF_MODE
#endif // NBL_NEE_SAMPLES_HERE
} // namespace nee
} // namespace this_example
} // namespace nbl

#endif
