#ifndef _PATHTRACER_40_EMITTER_RESOLVE_INCLUDED_
#define _PATHTRACER_40_EMITTER_RESOLVE_INCLUDED_

#include "common.hlsl"

// Shared by the raygens (hit emission) and the NEE shadow ray queries, so both resolve a hit to the same emitter ID.

// per instancedGeometryID (instanceCustomIndex + GeometryIndex()): the emitter ID (OBB) or the geometry's base triangle index (PerTriangle)
uint32_t loadGeometryEmitterEntry(const uint32_t instancedGeometryID)
{
   if (gScene.init.pInstancedGeometryToEmitter == 0)
      return nbl::this_example::NonEmitterCustomIndex;
   return vk::RawBufferLoad<uint32_t>(gScene.init.pInstancedGeometryToEmitter + uint64_t(instancedGeometryID) * 4ull);
}

// the value SEmitterGPU::hitKey stores: the emitter ID (OBB) or base + PrimitiveIndex() in selection order (PerTriangle)
uint32_t resolveHitKey(const uint32_t instancedGeometryID, const uint32_t primitiveID)
{
   const uint32_t base = loadGeometryEmitterEntry(instancedGeometryID);
#if NBL_NEE_LEAF_MODE != 0
   return nbl::hlsl::select(base < nbl::this_example::NonEmitterCustomIndex, base + primitiveID, base);
#else
   return base;
#endif
}

// per-hit emitter ID, PerTriangle goes through pTriToEmitter since the leaves were Morton-reordered
uint32_t resolveHitEmitterID(const uint32_t instancedGeometryID, const uint32_t primitiveID)
{
   const uint32_t key = resolveHitKey(instancedGeometryID, primitiveID);
#if NBL_NEE_LEAF_MODE != 0
   if (nbl::hlsl::select(key >= nbl::this_example::NonEmitterCustomIndex, true, gScene.init.pTriToEmitter == 0))
      return nbl::this_example::NonEmitterCustomIndex;
   return vk::RawBufferLoad<uint32_t>(gScene.init.pTriToEmitter + uint64_t(key) * 4ull);
#else
   return key;
#endif
}

#endif
