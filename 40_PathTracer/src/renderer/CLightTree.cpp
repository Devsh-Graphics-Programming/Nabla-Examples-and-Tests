// Copyright (C) 2025-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#include "renderer/CLightTree.h"

#include "nbl/builtin/hlsl/morton.hlsl"
#include "nbl/builtin/hlsl/sampling/alias_table_builder.h"
#include "nbl/asset/utils/COBBGenerator.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>


namespace nbl::this_example
{
namespace
{
using aabb_t   = nbl::hlsl::shapes::AABB<3, float>;
using point_t  = aabb_t::point_t;
using morton_t = nbl::hlsl::morton::code<false, 10, 3>;

constexpr uint32_t kArity = LightTreeArity;

bool isAABBValid(const aabb_t& a)
{ return a.minVx.x <= a.maxVx.x && a.minVx.y <= a.maxVx.y && a.minVx.z <= a.maxVx.z; }

nbl::hlsl::float32_t3x4 composeAffine(const nbl::hlsl::float32_t3x4& A, const nbl::hlsl::float32_t3x4& B)
{
   nbl::hlsl::float32_t3x4 R;
   for (int r = 0; r < 3; ++r)
   {
      for (int c = 0; c < 3; ++c)
         R[r][c] = A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c];
      R[r][3] = A[r][0] * B[0][3] + A[r][1] * B[1][3] + A[r][2] * B[2][3] + A[r][3];
   }
   return R;
}

point_t transformPoint(const nbl::hlsl::float32_t3x4& M, const point_t& p)
{ return point_t(M[0][0] * p.x + M[0][1] * p.y + M[0][2] * p.z + M[0][3], M[1][0] * p.x + M[1][1] * p.y + M[1][2] * p.z + M[1][3], M[2][0] * p.x + M[2][1] * p.y + M[2][2] * p.z + M[2][3]); }

aabb_t storedModelAABB(const nbl::asset::ICPUPolygonGeometry* poly)
{
   aabb_t out = aabb_t::create();
   poly->visitAABB(
      [&out](const auto& aabb)
      {
         aabb_t cand;
         cand.minVx = point_t(float(aabb.minVx.x), float(aabb.minVx.y), float(aabb.minVx.z));
         cand.maxVx = point_t(float(aabb.maxVx.x), float(aabb.maxVx.y), float(aabb.maxVx.z));
         if (isAABBValid(cand))
         {
            out.addPoint(cand.minVx);
            out.addPoint(cand.maxVx);
         }
      });
   return out;
}

aabb_t walkedModelAABB(const nbl::asset::ICPUPolygonGeometry* poly)
{
   aabb_t      out     = aabb_t::create();
   const auto& posView = poly->getPositionView();
   if (!posView)
      return out;
   const auto count = posView.getElementCount();
   for (uint64_t i = 0; i < count; ++i)
   {
      nbl::hlsl::float32_t4 pt = { 0, 0, 0, 1 };
      if (posView.template decodeElement<nbl::hlsl::float32_t4, uint64_t>(i, pt))
         out.addPoint(point_t(pt.x, pt.y, pt.z));
   }
   return out;
}

void unionTransformedAABBInto(const aabb_t& src, const nbl::hlsl::float32_t3x4& M, aabb_t& out)
{
   if (!isAABBValid(src))
      return;
   for (int c = 0; c < 8; ++c)
   {
      const point_t p = point_t((c & 1) ? src.maxVx.x : src.minVx.x, (c & 2) ? src.maxVx.y : src.minVx.y, (c & 4) ? src.maxVx.z : src.minVx.z);
      out.addPoint(transformPoint(M, p));
   }
}

aabb_t worldSpaceAABB(const nbl::asset::ICPUGeometryCollection* coll, const nbl::hlsl::float32_t3x4& M)
{
   aabb_t out = aabb_t::create();
   if (!coll)
      return out;
   for (const auto& ref : coll->getGeometries())
   {
      const auto* geo = ref.geometry.get();
      if (!geo || geo->getPrimitiveType() != nbl::asset::IGeometryBase::EPrimitiveType::Polygon)
         continue;
      const auto* poly = static_cast<const nbl::asset::ICPUPolygonGeometry*>(geo);
      // world = M * ref.transform * pos (mesh positions are in the geometry-ref's local frame).
      const nbl::hlsl::float32_t3x4 effective = ref.hasTransform() ? composeAffine(M, ref.transform) : M;
      aabb_t                        model     = storedModelAABB(poly);
      if (!isAABBValid(model))
         model = walkedModelAABB(poly);
      unionTransformedAABBInto(model, effective, out);
   }
   return out;
}

// A flat emitter's zero-length axis is permuted into column 0 and collapsed, so the 27-config classify
// resolves it to the single col1xcol2 face; a solid box is forced right-handed for that same classify.
SEmitterOBB encodeEmitterOBB(const nbl::hlsl::shapes::OBB<>& obb)
{
   const auto& T = obb.transform; // 3x4: columns 0..2 = scaled axes, column 3 = 000 corner
   nbl::hlsl::float32_t3 col[3];
   for (int k = 0; k < 3; ++k)
      col[k] = nbl::hlsl::float32_t3(T[0][k], T[1][k], T[2][k]);
   const nbl::hlsl::float32_t3 origin(T[0][3], T[1][3], T[2][3]);

   const auto  lenSq = [](const nbl::hlsl::float32_t3& v) { return v.x * v.x + v.y * v.y + v.z * v.z; };
   const float l[3]  = { lenSq(col[0]), lenSq(col[1]), lenSq(col[2]) };
   const float eps   = std::max({ l[0], l[1], l[2] }) * 1e-8f; // squared, relative to the largest extent
   const int   flat  = (l[0] <= eps) ? 0 : ((l[1] <= eps) ? 1 : ((l[2] <= eps) ? 2 : -1));

   // Flat axis -> column 0 via cyclic rotation (an even permutation, preserves handedness).
   const int             f  = (flat >= 0) ? flat : 0;
   nbl::hlsl::float32_t3 c0 = col[f], c1 = col[(f + 1) % 3], c2 = col[(f + 2) % 3];
   nbl::hlsl::float32_t3 org = origin;

   if (flat < 0)
   {
      // Solid box: the 27-config classify assumes a right-handed basis; flip one axis (shifting the 000
      // corner so the box is unchanged) if COBBGenerator returned a left-handed one.
      if (nbl::hlsl::dot(nbl::hlsl::cross(c0, c1), c2) < 0.f)
      {
         org = org + c2;
         c2  = -c2;
      }
   }
   else
      c0 = nbl::hlsl::float32_t3(0.f, 0.f, 0.f); // collapse the thin axis: all 8 corners fold onto the quad

   SEmitterOBB rec;
   rec.row0 = nbl::hlsl::float32_t4(c0.x, c1.x, c2.x, org.x);
   rec.row1 = nbl::hlsl::float32_t4(c0.y, c1.y, c2.y, org.y);
   rec.row2 = nbl::hlsl::float32_t4(c0.z, c1.z, c2.z, org.z);
   return rec;
}

// Calls cb(geomIdx, primIdx, v0, v1, v2) per emissive triangle in WORLD space. Composes M with the
// geometry-ref transform by the same rule as worldSpaceAABB, triangle lists only.
template<typename Cb>
void forEachWorldTriangle(const nbl::asset::ICPUGeometryCollection* coll, const nbl::hlsl::float32_t3x4& M, Cb&& cb)
{
   using namespace nbl::asset;
   if (!coll)
      return;
   uint32_t geomIdx = 0u;
   for (const auto& ref : coll->getGeometries())
   {
      const auto* geo = ref.geometry.get();
      if (!geo || geo->getPrimitiveType() != IGeometryBase::EPrimitiveType::Polygon)
      {
         ++geomIdx;
         continue;
      }
      const auto* poly = static_cast<const ICPUPolygonGeometry*>(geo);
      const auto* indexing = poly->getIndexingCallback();
      const auto& posView  = poly->getPositionView();
      // Single-triangle leaves only make sense for triangle lists (also what BLAS export requires).
      if (!indexing || indexing->knownTopology() != EPT_TRIANGLE_LIST || !posView)
      {
         ++geomIdx;
         continue;
      }

      const nbl::hlsl::float32_t3x4 effective = ref.hasTransform() ? composeAffine(M, ref.transform) : M;
      const auto&                   indexView = poly->getIndexView();
      const uint64_t                primCount = poly->getPrimitiveCount();

      auto fetchWorld = [&](uint64_t vertexRef) -> point_t
      {
         nbl::hlsl::float32_t4 p = { 0, 0, 0, 1 };
         posView.template decodeElement<nbl::hlsl::float32_t4, uint64_t>(vertexRef, p);
         return transformPoint(effective, point_t(p.x, p.y, p.z));
      };

      for (uint64_t prim = 0; prim < primCount; ++prim)
      {
         uint64_t vref[3];
         if (indexView)
         {
            for (uint32_t k = 0; k < 3u; ++k)
            {
               nbl::hlsl::vector<uint32_t, 1> idx(0u);
               indexView.template decodeElement<nbl::hlsl::vector<uint32_t, 1>, uint64_t>(prim * 3ull + k, idx);
               vref[k] = idx.x;
            }
         }
         else
         {
            for (uint32_t k = 0; k < 3u; ++k)
               vref[k] = prim * 3ull + k;
         }
         cb(geomIdx, uint32_t(prim), fetchWorld(vref[0]), fetchWorld(vref[1]), fetchWorld(vref[2]));
      }
      ++geomIdx;
   }
}

// COBBGenerator PCA fit plus the area-weighted emitting normal taken from triangle winding.
SEmitterOBB worldSpaceOBB(const nbl::asset::ICPUGeometryCollection* coll, const nbl::hlsl::float32_t3x4& M)
{
   nbl::core::vector<nbl::hlsl::float32_t3> verts;
   if (coll)
      for (const auto& ref : coll->getGeometries())
      {
         const auto* geo = ref.geometry.get();
         if (!geo || geo->getPrimitiveType() != nbl::asset::IGeometryBase::EPrimitiveType::Polygon)
            continue;
         const auto* poly    = static_cast<const nbl::asset::ICPUPolygonGeometry*>(geo);
         const auto& posView = poly->getPositionView();
         if (!posView)
            continue;
         const nbl::hlsl::float32_t3x4 effective = ref.hasTransform() ? composeAffine(M, ref.transform) : M;
         const auto                    count     = posView.getElementCount();
         for (uint64_t i = 0; i < count; ++i)
         {
            nbl::hlsl::float32_t4 pt = { 0, 0, 0, 1 };
            if (posView.template decodeElement<nbl::hlsl::float32_t4, uint64_t>(i, pt))
               verts.push_back(transformPoint(effective, point_t(pt.x, pt.y, pt.z)));
         }
      }

   if (verts.empty())
      return encodeEmitterOBB(nbl::hlsl::shapes::OBB<>::createAxisAligned({}, {}));
   return encodeEmitterOBB(nbl::asset::COBBGenerator::compute(verts.size(), [&](size_t i) { return verts[i]; }, 1e-7f));
}

// True when the emissive triangles tile the encoded box's surface (a quad, or a box mesh), so a ray's entry into the box
// is its hit on the light and NEE can skip the ray query against the light's own geometry.
bool emitterFillsOBB(const nbl::asset::ICPUGeometryCollection* coll, const nbl::hlsl::float32_t3x4& M, const SEmitterOBB& obb)
{
   using float3 = nbl::hlsl::float32_t3;
   const float3 org(obb.row0.w, obb.row1.w, obb.row2.w);
   const float3 col[3] = { float3(obb.row0.x, obb.row1.x, obb.row2.x), float3(obb.row0.y, obb.row1.y, obb.row2.y), float3(obb.row0.z, obb.row1.z, obb.row2.z) };
   const float  lenSq[3] = { nbl::hlsl::dot(col[0], col[0]), nbl::hlsl::dot(col[1], col[1]), nbl::hlsl::dot(col[2], col[2]) };
   const bool   flat     = lenSq[0] == 0.f; // encodeEmitterOBB zeroes a flat box's thin axis
   if (lenSq[1] == 0.f || lenSq[2] == 0.f)
      return false;

   const auto  area    = [](const float3& a, const float3& b) { return nbl::hlsl::length(nbl::hlsl::cross(a, b)); };
   const float boxArea = flat ? area(col[1], col[2]) : 2.f * (area(col[0], col[1]) + area(col[1], col[2]) + area(col[2], col[0]));
   const float3 planeN = nbl::hlsl::normalize(nbl::hlsl::cross(col[1], col[2]));
   const float  tol    = 1e-3f; // in box coordinates, 0..1 along each edge
   const float  planeTol = tol * std::sqrt(std::max(lenSq[1], lenSq[2]));

   float meshArea = 0.f;
   bool  onFaces  = true;
   forEachWorldTriangle(coll, M,
      [&](uint32_t, uint32_t, const point_t& a, const point_t& b, const point_t& c)
      {
         meshArea += 0.5f * area(b - a, c - a);
         const float3 v[3] = { a, b, c };
         if (flat)
         {
            for (const auto& p : v)
               onFaces = onFaces && std::abs(nbl::hlsl::dot(p - org, planeN)) <= planeTol;
            return;
         }
         // the triangle lies on a face when one box coordinate is 0 for all three vertices, or 1 for all three
         bool sharedFace = false;
         for (int k = 0; k < 3; ++k)
            for (const float side : { 0.f, 1.f })
            {
               bool all = true;
               for (const auto& p : v)
                  all = all && std::abs(nbl::hlsl::dot(p - org, col[k]) / lenSq[k] - side) <= tol;
               sharedFace = sharedFace || all;
            }
         onFaces = onFaces && sharedFace;
      });
   // on the faces and as much area as the surface: the faces are covered, barring overlaps that exactly cancel holes
   return onFaces && meshArea > 0.f && std::abs(meshArea - boxArea) <= 1e-2f * boxArea;
}

// Union of the kArity children starting at `first` (padding children have an empty bbox and zero power).
SLightTreeNode mergeChildren(const SLightTreeNode* first)
{
   SLightTreeNode n = first[0];
   for (uint32_t s = 1u; s < kArity; ++s)
   {
      n.bbox.minVx = nbl::hlsl::min<point_t>(n.bbox.minVx, first[s].bbox.minVx);
      n.bbox.maxVx = nbl::hlsl::max<point_t>(n.bbox.maxVx, first[s].bbox.maxVx);
      n.power += first[s].power;
   }
   n.emitterID = ~0u;
   return n;
}

uint32_t nextPowerOfArity(uint32_t n)
{
   if (n <= 1)
      return 1;
   const uint32_t log2Arity = std::countr_zero(kArity);
   uint32_t       p         = std::bit_ceil(n);
   while ((std::countr_zero(p) % log2Arity) != 0u)
      p <<= 1u;
   return p;
}

// Alias-index width is a compile-time template on packA<> but the leaf mode is a runtime toggle, so both
// widths are instantiated and dispatched. Keeps the OBB path's stayProb precision byte-identical.
uint32_t aliasLog2NForMode(ELightLeafMode mode) { return (mode == ELightLeafMode::PerTriangle) ? NBL_LIGHTCUT_TREE_ALIAS_LOG2N_TRI : NBL_LIGHTCUT_TREE_ALIAS_LOG2N_OBB; }

void packAliasByMode(ELightLeafMode mode, std::span<const float> prob, std::span<const uint32_t> alias, uint32_t* out, std::span<float> pdf)
{
   if (mode == ELightLeafMode::PerTriangle)
      nbl::hlsl::sampling::AliasTableBuilder<float>::packA<NBL_LIGHTCUT_TREE_ALIAS_LOG2N_TRI>(prob, alias, out, pdf);
   else
      nbl::hlsl::sampling::AliasTableBuilder<float>::packA<NBL_LIGHTCUT_TREE_ALIAS_LOG2N_OBB>(prob, alias, out, pdf);
}

} // namespace


SLightTree buildLightTreeCPU(std::span<SLightTreeLeaf> leaves, ELightLeafMode mode)
{
   SLightTree tree;
   if (leaves.empty())
      return tree;

   const uint32_t numActual = uint32_t(leaves.size());
   // Overflowing the alias-index width corrupts indices silently, and PerTriangle scenes can exceed 2^22.
   const uint32_t aliasCapacity = 1u << aliasLog2NForMode(mode);
   assert(numActual <= aliasCapacity && "light tree emitter count exceeds alias-index width; raise NBL_LIGHTCUT_TREE_ALIAS_LOG2N_TRI");
   (void)aliasCapacity;
   // kArity-ary heap: pad to a power of the arity, total = (Arity*N - 1)/(Arity - 1), firstLeafIdx = (N - 1)/(Arity - 1).
   const uint32_t numPadded    = nextPowerOfArity(numActual);
   const uint32_t totalNodes   = (kArity * numPadded - 1) / (kArity - 1);
   const uint32_t firstLeafIdx = totalNodes - numPadded;

   tree.nodes.resize(totalNodes);
   tree.numLeavesActual = numActual;
   tree.numLeavesPadded = numPadded;
   tree.firstLeafIndex  = firstLeafIdx;

   // Morton Z-order in runs of 4: under occlusion, tight clusters collapse the K=16 RIS pool into one
   // cluster and drop shadow-ray survival, so Morton's looser clusters (keeping candidate diversity) win.
   aabb_t centroidBound = aabb_t::create();
   for (const auto& l : leaves)
      centroidBound.addPoint((l.worldAABB.minVx + l.worldAABB.maxVx) * 0.5f);

   // Avoid division by zero when all centroids coincide on some axis.
   const point_t extentSafe = nbl::hlsl::max<point_t>(centroidBound.getExtent(), nbl::hlsl::promote<point_t>(1e-12f));

   struct SCodedIndex
   {
      uint32_t code;
      uint32_t index;
   };
   nbl::core::vector<SCodedIndex> sorted;
   sorted.reserve(numActual);
   for (uint32_t i = 0; i < numActual; ++i)
   {
      const point_t              c         = (leaves[i].worldAABB.minVx + leaves[i].worldAABB.maxVx) * 0.5f;
      const point_t              norm      = (c - centroidBound.minVx) / extentSafe * 1024.f;
      const nbl::hlsl::uint16_t3 quantized = { uint16_t(std::clamp(norm.x, 0.f, 1023.f)), uint16_t(std::clamp(norm.y, 0.f, 1023.f)), uint16_t(std::clamp(norm.z, 0.f, 1023.f)) };
      sorted.push_back({ morton_t::create(quantized).value, i });
   }
   std::ranges::sort(sorted, [](const SCodedIndex& a, const SCodedIndex& b) { return a.code < b.code; });

   // Leaf-array position becomes the emitter ID; real leaves sit at [0, numActual), padding after.
   tree.emitterRemap.resize(numActual);
   const aabb_t emptyAABB = aabb_t::create();
   for (uint32_t i = 0; i < numPadded; ++i)
   {
      SLightTreeNode& n = tree.nodes[firstLeafIdx + i];
      if (i < numActual)
      {
         auto& leaf = leaves[sorted[i].index];
         assert(leaf.emitterID == sorted[i].index);
         leaf.emitterID                     = i;
         tree.emitterRemap[sorted[i].index] = i;
         n.bbox                             = leaf.worldAABB;
         n.power                            = leaf.power;
         n.emitterID                        = i;
      }
      else
      {
         n.bbox      = emptyAABB;
         n.power     = 0.f;
         n.emitterID = ~0u;
      }
   }

   for (int32_t i = int32_t(firstLeafIdx) - 1; i >= 0; --i)
      tree.nodes[i] = mergeChildren(&tree.nodes[kArity * uint32_t(i) + 1]);

   // ----- Emit GPU buffers (CWBVH-N wide-nodes; leaves live in the emitter records) ---------------
   tree.wideNodes.resize(firstLeafIdx);
   tree.quantQuality.assign(numActual, 1.f);
   for (uint32_t W = 0; W < firstLeafIdx; ++W)
   {
      const auto&    parent = tree.nodes[W];
      const uint32_t c0     = kArity * W + 1;
      const point_t  origin = parent.bbox.minVx;
      const point_t  ext    = parent.bbox.getExtent();

      // Byte layout + quantization + power packing are owned by the library (sampling/stochastic_lightcut_tree).
      namespace pk         = nbl::hlsl::sampling;
      const nbl::hlsl::uint32_t3  expS  = pk::lightcutTreePickBiasedExp(nbl::hlsl::float32_t3(ext.x, ext.y, ext.z));
      const nbl::hlsl::float32_t3 scale = pk::lightcutTreeBiasedExpToScale(expS);

      float maxSiblingPower = 0.f;
      for (uint32_t s = 0; s < kArity; ++s)
         maxSiblingPower = std::max(maxSiblingPower, tree.nodes[c0 + s].power);
      const float maxSiblingPowerSafe = maxSiblingPower > 0.f ? maxSiblingPower : 1.f; // avoid div by 0 in normalization
      uint32_t    childLeafMask       = 0u;
      // padded to whole uint4 taps, the slots past kArity stay zero
      uint32_t    childPacked[4u * SLightTreeWideNode::ChildTaps] = {};
      for (uint32_t s = 0; s < kArity; ++s)
      {
         const uint32_t childHeap = c0 + s;
         const auto&    ch        = tree.nodes[childHeap];
         if (childHeap >= firstLeafIdx)
            childLeafMask |= (1u << s);
         childPacked[s] = pk::lightcutTreePackChild(ch.bbox.minVx - origin, ch.bbox.maxVx - origin, scale, ch.power, maxSiblingPowerSafe);
      }

      SLightTreeWideNode& wn = tree.wideNodes[W];
      wn.origin              = origin;
      wn.expMask             = pk::lightcutTreePackExpMask(expS, childLeafMask);
      for (uint32_t q = 0; q < SLightTreeWideNode::ChildTaps; ++q)
         wn.childPacked[q] = nbl::hlsl::uint32_t4(childPacked[4u * q], childPacked[4u * q + 1u], childPacked[4u * q + 2u], childPacked[4u * q + 3u]);

      // Decode the node we just packed (same bytes the GPU reads) instead of re-deriving the quantized
      // nibbles by hand. Only leaf children with a real emitter get a quality value.
      const pk::LightcutTreeWideNode<float, kArity> decoded = pk::lightcutTreeUnpackWideNode<float, kArity>(wn);
      for (uint32_t s = 0; s < kArity; ++s)
      {
         const uint32_t childHeap = c0 + s;
         const auto&    ch        = tree.nodes[childHeap];
         if (childHeap >= firstLeafIdx && ch.emitterID != ~0u && ch.emitterID < numActual)
         {
            const auto&   dch               = decoded.children[s];
            const point_t pExt              = ch.bbox.getExtent();
            const float   eps               = 1e-6f;
            const float   rx                = 2.f * dch.halfExtent.x / std::max(pExt.x, eps);
            const float   ry                = 2.f * dch.halfExtent.y / std::max(pExt.y, eps);
            const float   rz                = 2.f * dch.halfExtent.z / std::max(pExt.z, eps);
            tree.quantQuality[ch.emitterID] = std::max({ rx, ry, rz });
         }
      }
   }

   // AliasTableBuilder wants std::vector (std::allocator), not nbl::core::vector (aligned_allocator).
   {
      std::vector<float> weights(numActual);
      for (const auto& leaf : leaves)
         weights[leaf.emitterID] = leaf.power;
      std::vector<float>    prob;
      std::vector<uint32_t> alias;
      std::vector<float>    pdfs;
      const uint32_t        tableSize = nbl::hlsl::sampling::AliasTableBuilder<float>::build(std::span<const float>(weights.data(), weights.size()), prob, alias, pdfs);
      tree.aliasTableSize             = tableSize;
      tree.aliasEntries.resize(tableSize);
      // NBL_LIGHTCUT_TREE_ALIAS_LOG2N (pt_config.hlsl) caps emitters at 2^Log2N, must match the GPU AliasSampler
      packAliasByMode(mode, std::span<const float>(prob.data(), prob.size()), std::span<const uint32_t>(alias.data(), alias.size()), tree.aliasEntries.data(), std::span<float>(pdfs.data(), pdfs.size()));
      tree.aliasPdf.resize(tableSize);
      for (uint32_t i = 0; i < tableSize; ++i)
         tree.aliasPdf[i] = pdfs[i];
   }

   // Per-internal-node alias tables for the descent's early-stop path, laid out as BDASubtreeAliasAccessor expects: one row
   // of numPadded entries per internal depth, the depth-d nodes' tables side by side in heap order. Padding leaves have
   // power 0 and never get picked; an all-padding subtree keeps zeroed entries, whose zero pdf the runtime treats as no pick.
   // Only the early stop reads them, and at millions of triangle leaves they run to hundreds of MB.
   if (NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED && firstLeafIdx > 0u)
   {
      uint32_t internalDepths = 0u;
      for (uint32_t n = 1u; n < numPadded; n *= kArity)
         ++internalDepths;
      tree.subtreeAliasEntries.assign(size_t(internalDepths) * numPadded, SSubtreeAliasEntry {});

      uint32_t nodesAtDepth = 1u;
      for (uint32_t depth = 0u; depth < internalDepths; ++depth, nodesAtDepth *= kArity)
      {
         const uint32_t tableSize = numPadded / nodesAtDepth;
         for (uint32_t i = 0u; i < nodesAtDepth; ++i)
         {
            const uint32_t leafBase = i * tableSize;
            // power = luma * surfaceArea, the same metric as the global table
            std::vector<float> weights(tableSize);
            float              wSum = 0.f;
            for (uint32_t k = 0u; k < tableSize; ++k)
            {
               const auto& leafNode = tree.nodes[firstLeafIdx + leafBase + k];
               weights[k]           = (leafNode.emitterID == ~0u) ? 0.f : leafNode.power;
               wSum += weights[k];
            }
            if (wSum <= 0.f)
               continue;

            std::vector<float>    prob;
            std::vector<uint32_t> alias;
            std::vector<float>    pdfs;
            const uint32_t        built = nbl::hlsl::sampling::AliasTableBuilder<float>::build(std::span<const float>(weights.data(), weights.size()), prob, alias, pdfs);
            assert(built == tableSize);
            std::vector<uint32_t> words(built);
            packAliasByMode(mode, std::span<const float>(prob.data(), prob.size()), std::span<const uint32_t>(alias.data(), alias.size()), words.data(), std::span<float>(pdfs.data(), pdfs.size()));

            SSubtreeAliasEntry* const row = tree.subtreeAliasEntries.data() + size_t(depth) * numPadded + leafBase;
            for (uint32_t k = 0u; k < built; ++k)
            {
               assert(alias[k] < built);
               row[k] = { words[k], pdfs[k], pdfs[alias[k]], 0u };
            }
         }
      }
   }

   return tree;
}


nbl::core::smart_refctd_dynamic_array<nbl::asset::ICPUTopLevelAccelerationStructure::PolymorphicInstance> replicateSceneInstances(
   const nbl::core::smart_refctd_dynamic_array<nbl::asset::ICPUTopLevelAccelerationStructure::PolymorphicInstance>& instances,
   const blas_cache_t&                                                                                             blasCache,
   uint32_t                                                                                                        replicas,
   bool                                                                                                            emittersOnly,
   float                                                                                                           spread,
   uint32_t                                                                                                        rngSeed,
   std::span<const nbl::hlsl::float32_t3>                                                                          sceneEmitterRadiance)
{
   using namespace nbl::asset;
   using instance_t = ICPUTopLevelAccelerationStructure::PolymorphicInstance;
   if (replicas <= 1u || !instances)
      return instances;

   nbl::core::unordered_map<const ICPUBottomLevelAccelerationStructure*, const ICPUGeometryCollection*> blasToCollection;
   blasToCollection.reserve(blasCache.size());
   for (const auto& [coll, blas] : blasCache)
      blasToCollection.emplace(blas.get(), coll);
   const auto worldAABBOf = [&](const ICPUTopLevelAccelerationStructure::StaticInstance& inst) -> aabb_t
   {
      const auto it = blasToCollection.find(inst.base.blas.get());
      return it != blasToCollection.end() ? worldSpaceAABB(it->second, inst.transform) : aabb_t::create();
   };
   const auto isEmitter = [&](const ICPUTopLevelAccelerationStructure::StaticInstance& inst)
   {
      const uint32_t i = inst.base.instanceCustomIndex;
      return i < sceneEmitterRadiance.size() && (sceneEmitterRadiance[i].x + sceneEmitterRadiance[i].y + sceneEmitterRadiance[i].z) > 0.f;
   };

   nbl::core::vector<instance_t> out(instances->begin(), instances->end());
   if (emittersOnly)
   {
      std::mt19937                          rng(rngSeed);
      std::uniform_real_distribution<float> uni(-1.f, 1.f);
      for (const auto& poly : *instances)
      {
         if (poly.getType() != ITopLevelAccelerationStructure::INSTANCE_TYPE::STATIC)
            continue;
         const auto& inst = std::get<ICPUTopLevelAccelerationStructure::StaticInstance>(poly.instance);
         if (!isEmitter(inst))
            continue;
         const aabb_t box = worldAABBOf(inst);
         if (!isAABBValid(box))
            continue;
         const auto  ext    = box.getExtent();
         const float radius = spread * std::max({ ext.x, ext.y, ext.z });
         for (uint32_t k = 1u; k < replicas; ++k)
         {
            instance_t copy = poly;
            auto&      t    = std::get<ICPUTopLevelAccelerationStructure::StaticInstance>(copy.instance).transform;
            for (int r = 0; r < 3; ++r)
               t[r][3] += radius * uni(rng);
            out.push_back(std::move(copy));
         }
      }
   }
   else
   {
      aabb_t scene = aabb_t::create();
      for (const auto& poly : *instances)
         if (poly.getType() == ITopLevelAccelerationStructure::INSTANCE_TYPE::STATIC)
         {
            const aabb_t box = worldAABBOf(std::get<ICPUTopLevelAccelerationStructure::StaticInstance>(poly.instance));
            if (isAABBValid(box))
            {
               scene.addPoint(box.minVx);
               scene.addPoint(box.maxVx);
            }
         }
      if (!isAABBValid(scene))
         return instances;
      // a 10% gap keeps neighbouring copies from touching
      const auto     ext  = scene.getExtent();
      const uint32_t cols = uint32_t(std::ceil(std::sqrt(float(replicas))));
      for (uint32_t k = 1u; k < replicas; ++k)
      {
         const float dx = 1.1f * ext.x * float(k % cols);
         const float dz = 1.1f * ext.z * float(k / cols);
         for (const auto& poly : *instances)
         {
            if (poly.getType() != ITopLevelAccelerationStructure::INSTANCE_TYPE::STATIC)
               continue;
            instance_t copy = poly;
            auto&      t    = std::get<ICPUTopLevelAccelerationStructure::StaticInstance>(copy.instance).transform;
            t[0][3] += dx;
            t[2][3] += dz;
            out.push_back(std::move(copy));
         }
      }
   }

   auto retval = nbl::core::make_refctd_dynamic_array<nbl::core::smart_refctd_dynamic_array<instance_t>>(out.size());
   std::move(out.begin(), out.end(), retval->begin());
   return retval;
}

nbl::core::vector<SLightTreeLeaf> selectRandInstancesAsEmitterLeaves(std::span<nbl::asset::ICPUTopLevelAccelerationStructure::PolymorphicInstance> instances,
   const blas_cache_t&                                                                                                                             blasCache,
   float                                                                                                                                           emitterDensity,
   uint32_t                                                                                                                                        rngSeed,
   nbl::core::vector<uint32_t>&                                                                                                                    outInstancedGeometryToEmitter,
   ELightLeafMode                                                                                                                                  mode,
   SEmitterSelectionDiagnostics*                                                                                                                   diagnostics,
   nbl::core::vector<SEmitterInstanceRef>*                                                                                                         outEmitterInstanceRefs,
   nbl::core::vector<SEmitterOBB>*                                                                                                                 outEmitterOBBs,
   std::span<const nbl::hlsl::float32_t3>                                                                                                          sceneEmitterRadiance,
   const nbl::hlsl::float32_t3*                                                                                                                    isolateNearPoint)
{
   using namespace nbl::asset;
   const bool perTriangle = (mode == ELightLeafMode::PerTriangle);
   // Scene-file area emitters, indexed by the ICPUScene instance index still in instanceCustomIndex on entry.
   constexpr bool fromScene = !NBL_RANDOM_EMITTER_SELECTION;

   nbl::core::unordered_map<const ICPUBottomLevelAccelerationStructure*, const ICPUGeometryCollection*> blasToCollection;
   blasToCollection.reserve(blasCache.size());
   for (const auto& [coll, blas] : blasCache)
      blasToCollection.emplace(blas.get(), coll);

   SEmitterSelectionDiagnostics diag;
   diag.instancesTotal = uint32_t(instances.size());

   nbl::core::vector<uint32_t> instanceToEmitterID(instances.size(), NonEmitterCustomIndex);

   struct SEligible
   {
      uint32_t                                  instanceIdx;
      aabb_t                                    worldAABB;
      const nbl::asset::ICPUGeometryCollection* coll;      // for PerTriangle leaf explosion
      nbl::hlsl::float32_t3x4                   transform; // instance world transform
      nbl::asset::ICPUBottomLevelAccelerationStructure* blas; // emitter geometry, for the per-geometry ray-1 TLAS
      nbl::hlsl::float32_t3                     sceneRadiance;
   };
   nbl::core::vector<SEligible> eligible;
   eligible.reserve(instances.size());
   for (uint32_t i = 0; i < instances.size(); ++i)
   {
      auto& polyInst = instances[i];
      if (polyInst.getType() != ITopLevelAccelerationStructure::INSTANCE_TYPE::STATIC)
      {
         ++diag.skippedNonStatic;
         continue;
      }
      auto& staticInst = std::get<ICPUTopLevelAccelerationStructure::StaticInstance>(polyInst.instance);

      if (i == 0 && !fromScene)
         continue;

      const auto it = blasToCollection.find(staticInst.base.blas.get());
      if (it == blasToCollection.end())
      {
         ++diag.skippedNoCollection;
         continue;
      }
      const aabb_t world = worldSpaceAABB(it->second, staticInst.transform);
      if (world.minVx.x > world.maxVx.x)
      {
         ++diag.skippedEmptyAABB;
         continue;
      }
      nbl::hlsl::float32_t3 sceneRadiance = nbl::hlsl::float32_t3(0.f, 0.f, 0.f);
      if (fromScene && staticInst.base.instanceCustomIndex < sceneEmitterRadiance.size())
         sceneRadiance = sceneEmitterRadiance[staticInst.base.instanceCustomIndex];
      eligible.push_back({ i, world, it->second, staticInst.transform, staticInst.base.blas.get(), sceneRadiance });
   }
   diag.eligible = uint32_t(eligible.size());

   std::mt19937                          rng(rngSeed);
   std::uniform_real_distribution<float> uni(0.f, 1.f);

   uint32_t hueIndex       = 0u;
   auto     randomRadiance = [&]() -> nbl::hlsl::float32_t3
   {
      // 2 stops above the random-mesh range: the scene's lamps are a far smaller emitting area.
      const float lo       = fromScene ? 3.0f : -5.0f;
      const float hi       = fromScene ? 7.0f : 4.0f;
      const float rngHue   = uni(rng);
      // golden-ratio steps spread consecutive emitters' hues evenly around the wheel
      const float goldHue  = std::fmod(float(hueIndex++) * 0.6180339887f, 1.f);
      const float hue      = fromScene ? goldHue : rngHue;
      const float value = std::exp2(lo + (hi - lo) * uni(rng));
      const float h6    = hue * 6.f;
      const float x     = value * (1.f - std::abs(std::fmod(h6, 2.f) - 1.f));
      if (h6 < 1.f)
         return { value, x, 0.f };
      if (h6 < 2.f)
         return { x, value, 0.f };
      if (h6 < 3.f)
         return { 0.f, value, x };
      if (h6 < 4.f)
         return { 0.f, x, value };
      if (h6 < 5.f)
         return { x, 0.f, value };
      return { value, 0.f, x };
   };

   // A/B knob: true rescales radiance so luma*area is ~constant across emitters (strips the power
   // signal, forcing the descent onto orientation/distance only); false keeps natural luma*area power,
   // the regime where a power+geometry tree should beat the power-only alias table.
   constexpr bool equalizeEmitterPower = false;

   float meanArea = 0.f;
   for (const auto& e : eligible)
   {
      const auto ext = e.worldAABB.getExtent();
      meanArea += 2.f * (ext.x * ext.y + ext.y * ext.z + ext.z * ext.x);
   }
   if (!eligible.empty())
      meanArea /= float(eligible.size());

   nbl::core::vector<SLightTreeLeaf> leaves;
   leaves.reserve(eligible.size());

   const auto luma = [](const nbl::hlsl::float32_t3& r) { return 0.2126f * r.x + 0.7152f * r.y + 0.0722f * r.z; };

   // PerTriangle: base emitter ID of each (instanceIdx, geometryIdx)'s first emissive triangle. The
   // final map loop reads this so a hit resolves emitter = base + PrimitiveIndex(). Key = inst<<32 | geom.
   nbl::core::unordered_map<uint64_t, uint32_t> baseByInstGeom;
   const auto                                   instGeomKey = [](uint32_t inst, uint32_t geom) { return (uint64_t(inst) << 32) | uint64_t(geom); };

   auto emitInstance = [&](const SEligible& e)
   {
      if (!perTriangle)
      {
         const uint32_t emitterID = uint32_t(leaves.size());
         assert(emitterID < NonEmitterCustomIndex);
         const auto  extent        = e.worldAABB.getExtent();
         const float surfaceArea   = 2.f * (extent.x * extent.y + extent.y * extent.z + extent.z * extent.x);
         const float radianceScale = (equalizeEmitterPower && surfaceArea > 0.f) ? (meanArea / surfaceArea) : 1.f;
         const auto  radiance      = randomRadiance() * radianceScale;
         instanceToEmitterID[e.instanceIdx] = emitterID;
         SLightTreeLeaf leaf                = {};
         leaf.worldAABB                     = e.worldAABB;
         leaf.radiance                      = radiance;
         leaf.power                         = luma(radiance) * surfaceArea;
         leaf.emitterID                     = emitterID;
         leaves.push_back(leaf);
         const SEmitterOBB obb = worldSpaceOBB(e.coll, e.transform);
         if (outEmitterInstanceRefs)
         {
            assert(outEmitterInstanceRefs->size() == emitterID);
            outEmitterInstanceRefs->push_back({ e.transform, nbl::core::smart_refctd_ptr<nbl::asset::ICPUBottomLevelAccelerationStructure>(e.blas), emitterFillsOBB(e.coll, e.transform, obb) });
         }
         if (outEmitterOBBs)
         {
            assert(outEmitterOBBs->size() == emitterID);
            outEmitterOBBs->push_back(obb);
         }
         return;
      }

      // One leaf per emissive triangle; radiance is shared across the whole instance.
      const auto radiance = randomRadiance();
      const float lum     = luma(radiance);
      forEachWorldTriangle(e.coll, e.transform,
         [&](uint32_t geomIdx, uint32_t primIdx, const point_t& v0, const point_t& v1, const point_t& v2)
         {
            const uint32_t emitterID = uint32_t(leaves.size());
            assert(emitterID < NonEmitterCustomIndex);
            if (primIdx == 0u)
               baseByInstGeom[instGeomKey(e.instanceIdx, geomIdx)] = emitterID;

            aabb_t tri = aabb_t::create();
            tri.addPoint(v0);
            tri.addPoint(v1);
            tri.addPoint(v2);
            const point_t e0       = v1 - v0;
            const point_t e1       = v2 - v0;
            const float   triArea  = 0.5f * std::sqrt(nbl::hlsl::dot<point_t>(nbl::hlsl::cross<point_t>(e0, e1), nbl::hlsl::cross<point_t>(e0, e1)));
            leaves.push_back({ tri, radiance, lum * triArea, emitterID, v0, v1, v2 });
         });
   };
   for (const auto& e : eligible)
   {
#if NBL_RANDOM_EMITTER_SELECTION
      if (uni(rng) >= emitterDensity)
         continue;
#else // NBL_RANDOM_EMITTER_SELECTION
      if (!(luma(e.sceneRadiance) > 0.f))
         continue;
#endif // NBL_RANDOM_EMITTER_SELECTION
      ++diag.pickedByRng;
      emitInstance(e);
   }

   // Guarantee at least one emitter so small scenes don't render to a dead tree.
   if (!fromScene && leaves.empty() && !eligible.empty() && emitterDensity > 0.f)
   {
      std::uniform_int_distribution<size_t> pickOne(0, eligible.size() - 1);
      emitInstance(eligible[pickOne(rng)]);
      ++diag.forcedPick;
   }

   // filtered after the full pick so the kept emitter's random radiance matches the unisolated scene
   if (isolateNearPoint && !perTriangle && !leaves.empty())
   {
      const auto p      = *isolateNearPoint;
      const auto distSq = [&p](const aabb_t& box)
      {
         const float dx = std::max({ box.minVx.x - p.x, 0.f, p.x - box.maxVx.x });
         const float dy = std::max({ box.minVx.y - p.y, 0.f, p.y - box.maxVx.y });
         const float dz = std::max({ box.minVx.z - p.z, 0.f, p.z - box.maxVx.z });
         return dx * dx + dy * dy + dz * dz;
      };
      uint32_t keep = 0u;
      for (uint32_t l = 1u; l < uint32_t(leaves.size()); ++l)
         if (distSq(leaves[l].worldAABB) < distSq(leaves[keep].worldAABB))
            keep = l;
      SLightTreeLeaf kept = leaves[keep];
      kept.emitterID      = 0u;
      leaves.assign(1u, kept);
      for (auto& id : instanceToEmitterID)
         id = (id == keep) ? 0u : NonEmitterCustomIndex;
      if (outEmitterInstanceRefs)
      {
         auto ref = std::move((*outEmitterInstanceRefs)[keep]);
         outEmitterInstanceRefs->clear();
         outEmitterInstanceRefs->push_back(std::move(ref));
      }
      if (outEmitterOBBs)
      {
         const SEmitterOBB obb = (*outEmitterOBBs)[keep];
         outEmitterOBBs->assign(1u, obb);
      }
   }

   // Inflated AABBs (collection includes non-emitting geometry) show up as a large p95/median spread.
   if (!leaves.empty())
   {
      std::vector<float> maxExt;
      maxExt.reserve(leaves.size());
      std::vector<float> surfA;
      surfA.reserve(leaves.size());
      float sceneMaxExt = 0.f;
      for (const auto& l : leaves)
      {
         const auto  e = l.worldAABB.getExtent();
         const float m = std::max(e.x, std::max(e.y, e.z));
         const float s = 2.f * (e.x * e.y + e.y * e.z + e.z * e.x);
         maxExt.push_back(m);
         surfA.push_back(s);
         sceneMaxExt = std::max(sceneMaxExt, m);
      }
      std::sort(maxExt.begin(), maxExt.end());
      std::sort(surfA.begin(), surfA.end());
      auto pick = [&](const std::vector<float>& v, float q)
      {
         const size_t i = std::min(v.size() - 1, size_t(q * float(v.size())));
         return v[i];
      };
      diag.leafBboxMaxExtentMin    = maxExt.front();
      diag.leafBboxMaxExtentMedian = pick(maxExt, 0.5f);
      diag.leafBboxMaxExtentP95    = pick(maxExt, 0.95f);
      diag.leafBboxMaxExtentMax    = maxExt.back();
      diag.leafSurfaceAreaMin      = surfA.front();
      diag.leafSurfaceAreaMedian   = pick(surfA, 0.5f);
      diag.leafSurfaceAreaP95      = pick(surfA, 0.95f);
      diag.leafSurfaceAreaMax      = surfA.back();
      diag.sceneOverallMaxExtent   = sceneMaxExt;
   }

   outInstancedGeometryToEmitter.clear();
   for (uint32_t i = 0; i < uint32_t(instances.size()); ++i)
   {
      auto&          base      = instances[i].getBase();
      const auto     it        = blasToCollection.find(base.blas.get());
      const uint32_t geomCount = (it != blasToCollection.end()) ? uint32_t(it->second->getGeometries().size()) : 1u;
      base.instanceCustomIndex = uint32_t(outInstancedGeometryToEmitter.size());
      for (uint32_t g = 0; g < geomCount; ++g)
      {
         if (perTriangle)
         {
            // Per-geometry base: a hit resolves its emitter as this base + PrimitiveIndex(). Geometries
            // with no emissive triangles (or in non-emitter instances) were never recorded -> NonEmitter.
            const auto found = baseByInstGeom.find(instGeomKey(i, g));
            outInstancedGeometryToEmitter.push_back(found != baseByInstGeom.end() ? found->second : NonEmitterCustomIndex);
         }
         else
         {
            // OBB: every geometry of an emissive instance maps to that instance's single emitter ID.
            outInstancedGeometryToEmitter.push_back(instanceToEmitterID[i]);
         }
      }
   }

   if (diagnostics)
      *diagnostics = diag;
   return leaves;
}

// Deliberately a separate C++ copy of HLSL sampling::lightcutTreeChildWeight (mode 0), NOT a #include
// of the dual-compile header, so this stays a plain C++ translation unit with no DXC-isms.
static float lightcutTreeChildWeightCPU(const SLightTreeNode& c, const nbl::hlsl::float32_t3& x, const nbl::hlsl::float32_t3& n)
{
   if (!(c.power > 0.f))
      return 0.f;

   const point_t ext        = c.bbox.maxVx - c.bbox.minVx;
   const float   halfDiagSq = 0.25f * nbl::hlsl::dot<point_t>(ext, ext);

   // Importance distance to the NEAREST point of the bbox (conservative upper bound on 1/d^2), floored
   // at the cluster's half-diagonal^2 so x inside/near the box stays finite. Mirrors HLSL
   // lightcutTreeChildWeight (mode 0); keep in sync.
   const point_t center         = 0.5f * (c.bbox.minVx + c.bbox.maxVx);
   const point_t dToCentroid    = center - x;
   const float   centroidDistSq = nbl::hlsl::dot<point_t>(dToCentroid, dToCentroid);
   const point_t dNear          = nbl::hlsl::max<point_t>(nbl::hlsl::max<point_t>(c.bbox.minVx - x, x - c.bbox.maxVx), nbl::hlsl::promote<point_t>(0.f));
   const float   minDistSq      = nbl::hlsl::dot<point_t>(dNear, dNear);
   const float   distSq         = std::max(minDistSq, halfDiagSq);

   // Receiver-side cosine UPPER BOUND over the whole bbox: widen the
   // centroid-direction cosine by the bbox angular radius alpha
   // (sin(alpha) = halfDiag/distToCentroid) and take cos(max(phi - alpha, 0)).
   // orientFactor == 0 doubles as the below-horizon cull.
   const float distToCentroidSq = std::max(centroidDistSq, halfDiagSq);
   const float rcpDist          = 1.f / std::sqrt(distToCentroidSq);
   const float cosPhi           = nbl::hlsl::dot<point_t>(n, dToCentroid) * rcpDist;
   const float sinAlpha         = std::min(std::sqrt(halfDiagSq) * rcpDist, 1.f);
   const float cosAlpha         = std::sqrt(std::max(1.f - sinAlpha * sinAlpha, 0.f));
   const float sinPhi           = std::sqrt(std::max(1.f - cosPhi * cosPhi, 0.f));
   const float orientFactor     = (cosPhi >= cosAlpha) ? 1.f : std::max(cosPhi * cosAlpha + sinPhi * sinAlpha, 0.f);
   if (!(orientFactor > 0.f))
      return 0.f;

   return c.power * orientFactor / distSq;
}

void computePerEmitterBackwardPdfCPU(const SLightTree& tree, const nbl::hlsl::float32_t3& probePoint, const nbl::hlsl::float32_t3& probeNormal, std::span<float> out)
{
   const uint32_t numEmitters = tree.numLeavesActual;
   assert(out.size() >= numEmitters);

   for (uint32_t e = 0u; e < numEmitters; ++e)
   {
      const uint32_t leafHeap = tree.firstLeafIndex + e;

      // Single-leaf tree: there are no internal nodes, leaf is the root.
      if (leafHeap == 0u)
      {
         out[e] = 1.f;
         continue;
      }
      if (tree.firstLeafIndex == 0u || tree.nodes.empty())
      {
         out[e] = 0.f;
         continue;
      }

      float    pdf  = 1.f;
      uint32_t heap = leafHeap;
      for (uint32_t step = 0u; step < 32u && heap != 0u; ++step)
      {
         const uint32_t parent   = (heap - 1u) / kArity;
         const uint32_t selfSlot = (heap - 1u) - kArity * parent;

         float w[kArity] = {};
         float wSum      = 0.f;
         for (uint32_t s = 0u; s < kArity; ++s)
         {
            const uint32_t childHeap = kArity * parent + 1u + s;
            w[s]                     = lightcutTreeChildWeightCPU(tree.nodes[childHeap], probePoint, probeNormal);
            wSum += w[s];
         }
         if (!(wSum > 0.f))
         {
            pdf = 0.f;
            break;
         }
         pdf *= w[selfSlot] / wSum;
         heap = parent;
      }
      out[e] = pdf;
   }
}

uint32_t computeDeterministicDescentLeafCPU(const SLightTree& tree, const nbl::hlsl::float32_t3& probePoint, const nbl::hlsl::float32_t3& probeNormal, float u)
{
   // Single-leaf tree: the only leaf is the root.
   if (tree.firstLeafIndex == 0u || tree.nodes.empty())
      return 0u;

   uint32_t W  = 0u;
   float    xi = u;
   for (uint32_t step = 0u; step < 32u; ++step)
   {
      float w[kArity] = {};
      float wSum      = 0.f;
      for (uint32_t s = 0u; s < kArity; ++s)
      {
         const uint32_t childHeap = kArity * W + 1u + s;
         w[s]                     = lightcutTreeChildWeightCPU(tree.nodes[childHeap], probePoint, probeNormal);
         wSum += w[s];
      }
      if (!(wSum > 0.f))
         return ~0u;

      // Matches the shader's CDF pick: slot = number of prefix sums <= t, clamped to the last child with w > 0.
      float c[kArity];
      c[0] = w[0];
      for (uint32_t s = 1u; s < kArity; ++s)
         c[s] = c[s - 1u] + w[s];
      const float t       = xi * wSum;
      uint32_t    slot    = 0u;
      uint32_t    lastPos = 0u;
      for (uint32_t s = 0u; s < kArity - 1u; ++s)
         slot += (t >= c[s]) ? 1u : 0u;
      for (uint32_t s = 0u; s < kArity; ++s)
         if (w[s] > 0.f)
            lastPos = s;
      slot = std::min(slot, lastPos);
      const float cPrev = (slot > 0u) ? c[slot - 1u] : 0.f;
      xi = (w[slot] > 0.f) ? std::clamp((t - cPrev) / w[slot], 0.f, 1.f) : 0.f;

      const uint32_t childHeap = kArity * W + 1u + slot;
      if (childHeap >= tree.firstLeafIndex) // leaves occupy [firstLeafIndex, ...)
         return childHeap;
      W = childHeap;
   }
   return ~0u;
}

void computeNodePdfsCPU(const SLightTree& tree, const nbl::hlsl::float32_t3& probePoint, const nbl::hlsl::float32_t3& probeNormal, std::span<float> out)
{
   const uint32_t total = uint32_t(tree.nodes.size());
   assert(out.size() >= total);
   for (uint32_t i = 0u; i < total; ++i)
      out[i] = 0.f;
   if (total == 0u)
      return;

   // Root always carries the full descent mass. Internal nodes occupy heap
   // [0,firstLeafIndex); a parent's index is always < its children's, so a single
   // ascending pass fills children before they are themselves visited as parents.
   out[0] = 1.f;
   for (uint32_t W = 0u; W < tree.firstLeafIndex; ++W)
   {
      const float parentPdf = out[W];
      if (!(parentPdf > 0.f))
         continue; // unreachable subtree: leave descendants at 0

      float w[kArity] = {};
      float wSum      = 0.f;
      for (uint32_t s = 0u; s < kArity; ++s)
      {
         w[s] = lightcutTreeChildWeightCPU(tree.nodes[kArity * W + 1u + s], probePoint, probeNormal);
         wSum += w[s];
      }
      if (!(wSum > 0.f))
         continue;

      for (uint32_t s = 0u; s < kArity; ++s)
         out[kArity * W + 1u + s] = parentPdf * w[s] / wSum;
   }
}

} // namespace nbl::this_example
