#ifndef _NBL_EXAMPLES_TESTS_37_SAMPLING_C_LIGHTCUT_TREE_PACKED_ROUNDTRIP_TESTER_INCLUDED_
#define _NBL_EXAMPLES_TESTS_37_SAMPLING_C_LIGHTCUT_TREE_PACKED_ROUNDTRIP_TESTER_INCLUDED_

#include <nbl/builtin/hlsl/sampling/stochastic_lightcut_tree.hlsl>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

class CLightcutTreePackedRoundTripTester
{
   public:
   CLightcutTreePackedRoundTripTester(system::ILogger* logger) : m_logger(logger) {}

   // Every packing the library supports, whatever arity the example's tests and bench are set to.
   bool run()
   {
      const bool pass2 = runArity<2u>();
      const bool pass4 = runArity<4u>();
      const bool pass8 = runArity<8u>();
      return pass2 && pass4 && pass8;
   }

   private:
   using float3 = nbl::hlsl::float32_t3;

   template<uint32_t Arity>
   bool runArity()
   {
      bool pass = true;
      m_logger->log("LightcutTree packed round-trip tests (arity %u):", system::ILogger::ELL_INFO, Arity);

      // Deterministic edge cases: cube, thin anisotropic slabs (shared-exponent stress), large
      // coordinates (fp32-origin reason), tiny extent.
      pass &= testNode<Arity>("Cube",       float3(0, 0, 0),              float3(1, 1, 1),          nullptr);
      pass &= testNode<Arity>("ThinSlabX",  float3(-5, 2, 9),             float3(0.01f, 4, 4),      nullptr);
      pass &= testNode<Arity>("ThinSlabY",  float3(100, 100, 0),         float3(8, 0.02f, 8),      nullptr);
      pass &= testNode<Arity>("BigCoords",  float3(70000, -90000, 50000), float3(1000, 1000, 1000), nullptr);
      pass &= testNode<Arity>("TinyExtent", float3(0, 0, 0),              float3(1e-3f, 1e-3f, 1e-3f), nullptr);

      // Random nodes with anisotropic extents + random children strictly inside the parent.
      // Silent per-node (only failures log); one summary line for the whole batch.
      std::mt19937                          rng(0x1347u);
      std::uniform_real_distribution<float> origDist(-1000.f, 1000.f);
      std::uniform_real_distribution<float> extDist(0.01f, 200.f);
      bool                                  randPass = true;
      for (uint32_t i = 0; i < 256u; ++i)
      {
         const float3 origin(origDist(rng), origDist(rng), origDist(rng));
         const float3 ext(extDist(rng), extDist(rng), extDist(rng));
         randPass &= testNode<Arity>("Random", origin, ext, &rng, /*quiet=*/true);
      }
      if (randPass)
         m_logger->log("  [Random x256] PASSED", system::ILogger::ELL_PERFORMANCE);
      pass &= randPass;

      return pass;
   }

   // One axis of a child box inside [origin, origin+ext]: returns [lo,hi] absolute coords.
   static void axisBox(float origin, float ext, bool rand, std::mt19937* rng, uint32_t s, bool last, float& lo, float& hi)
   {
      if (rand)
      {
         std::uniform_real_distribution<float> u01(0.f, 1.f);
         const float a = u01(*rng), b = u01(*rng);
         lo = origin + std::min(a, b) * ext;
         hi = origin + std::max(a, b) * ext;
      }
      else
      {
         const float f0 = (s & 1u) ? 0.5f : 0.0f;
         const float f1 = last ? 1.0f : ((s & 1u) ? 1.0f : 0.5f);
         lo = origin + f0 * ext;
         hi = origin + f1 * ext;
      }
   }

   template<uint32_t Arity>
   bool testNode(const char* name, const float3 origin, const float3 ext, std::mt19937* rng, bool quiet = false) const
   {
      float3   childMin[Arity];
      float3   childMax[Arity];
      float    childPower[Arity];
      uint32_t leafMask = 0u;
      for (uint32_t s = 0; s < Arity; ++s)
      {
         float lox, hix, loy, hiy, loz, hiz;
         const bool last = s + 1u == Arity;
         axisBox(origin.x, ext.x, rng != nullptr, rng, s, last, lox, hix);
         axisBox(origin.y, ext.y, rng != nullptr, rng, s, last, loy, hiy);
         axisBox(origin.z, ext.z, rng != nullptr, rng, s, last, loz, hiz);
         childMin[s]   = float3(lox, loy, loz);
         childMax[s]   = float3(hix, hiy, hiz);
         childPower[s] = (s == std::min(2u, Arity - 1u)) ? 0.0f : (0.1f + float(s)); // one zero-power padding child
         if (childPower[s] > 0.f)
            leafMask |= (1u << s);
      }

      // ----- pack (mirrors what the CPU builders do, via the library helpers) -----
      const float                     maxExt = std::max({ext.x, ext.y, ext.z});
      const nbl::hlsl::uint32_t3      expS   = nbl::hlsl::sampling::lightcutTreePickBiasedExp(ext);
      const float3                    scale  = nbl::hlsl::sampling::lightcutTreeBiasedExpToScale(expS);
      float maxSiblingPower = 0.f;
      for (uint32_t s = 0; s < Arity; ++s)
         maxSiblingPower = std::max(maxSiblingPower, childPower[s]);
      const float maxSiblingPowerSafe = maxSiblingPower > 0.f ? maxSiblingPower : 1.f;

      using packed_t = nbl::hlsl::sampling::LightcutTreePackedWideNode<Arity>;
      packed_t packed = {};
      packed.origin   = origin;
      packed.expMask  = nbl::hlsl::sampling::lightcutTreePackExpMask(expS, leafMask);
      uint32_t cp[4u * packed_t::ChildTaps] = {};
      for (uint32_t s = 0; s < Arity; ++s)
         cp[s] = nbl::hlsl::sampling::lightcutTreePackChild(childMin[s] - origin, childMax[s] - origin, scale, childPower[s], maxSiblingPowerSafe);
      for (uint32_t q = 0; q < packed_t::ChildTaps; ++q)
         packed.childPacked[q] = nbl::hlsl::uint32_t4(cp[4u * q], cp[4u * q + 1u], cp[4u * q + 2u], cp[4u * q + 3u]);

      // ----- unpack -----
      const nbl::hlsl::sampling::LightcutTreeWideNode<float, Arity> dec = nbl::hlsl::sampling::lightcutTreeUnpackWideNode<float, Arity>(packed);

      bool pass = true;
      if (dec.childLeafMask != (leafMask & 0xFFu))
      {
         m_logger->log("PackRoundTrip[%s] childLeafMask: expected %u got %u", system::ILogger::ELL_ERROR, name, leafMask & 0xFFu, dec.childLeafMask);
         pass = false;
      }

      const float originMag = std::max({std::abs(origin.x), std::abs(origin.y), std::abs(origin.z)});
      const float eps       = std::max(1e-3f, 1e-4f * (maxExt + originMag));
      for (uint32_t s = 0; s < Arity; ++s)
      {
         const float3 decMin = dec.origin + dec.children[s].center - dec.children[s].halfExtent;
         const float3 decMax = dec.origin + dec.children[s].center + dec.children[s].halfExtent;
         pass &= containsAxis(name, s, 'x', decMin.x, decMax.x, childMin[s].x, childMax[s].x, eps);
         pass &= containsAxis(name, s, 'y', decMin.y, decMax.y, childMin[s].y, childMax[s].y, eps);
         pass &= containsAxis(name, s, 'z', decMin.z, decMax.z, childMin[s].z, childMax[s].z, eps);
         // outward rounding adds under one step per side, on that axis's own grid
         pass &= tightAxis(name, s, 'x', 2.f * dec.children[s].halfExtent.x, childMax[s].x - childMin[s].x, 2.f * scale.x + eps);
         pass &= tightAxis(name, s, 'y', 2.f * dec.children[s].halfExtent.y, childMax[s].y - childMin[s].y, 2.f * scale.y + eps);
         pass &= tightAxis(name, s, 'z', 2.f * dec.children[s].halfExtent.z, childMax[s].z - childMin[s].z, 2.f * scale.z + eps);

         // Reachability: a positive-power child must decode to positive power (floor-to-1 rule);
         // zero-power padding must stay zero.
         const bool truePos = childPower[s] > 0.f;
         const bool decPos  = dec.children[s].power > 0.f;
         if (truePos != decPos)
         {
            m_logger->log("PackRoundTrip[%s] child %u: power reachability mismatch (true %f -> decoded %f)", system::ILogger::ELL_ERROR, name, s, childPower[s], dec.children[s].power);
            pass = false;
         }
      }

      // powers are stored relative to the strongest sibling, so it decodes to exactly 1
      float maxDecodedPower = 0.f;
      for (uint32_t s = 0; s < Arity; ++s)
         maxDecodedPower = std::max(maxDecodedPower, dec.children[s].power);
      if (maxSiblingPower > 0.f && maxDecodedPower != 1.f)
      {
         m_logger->log("PackRoundTrip[%s] strongest sibling decodes to %f, expected 1", system::ILogger::ELL_ERROR, name, maxDecodedPower);
         pass = false;
      }

      if (pass && !quiet)
         m_logger->log("  [%s] PASSED", system::ILogger::ELL_PERFORMANCE, name);
      return pass;
   }

   bool tightAxis(const char* name, uint32_t s, char axis, float decExtent, float trueExtent, float slack) const
   {
      if (decExtent > trueExtent + slack)
      {
         m_logger->log("PackRoundTrip[%s] child %u axis %c: decoded extent %f exceeds true %f by more than %f", system::ILogger::ELL_ERROR, name, s, axis, decExtent, trueExtent, slack);
         return false;
      }
      return true;
   }

   bool containsAxis(const char* name, uint32_t s, char axis, float decMin, float decMax, float trueMin, float trueMax, float eps) const
   {
      bool pass = true;
      if (decMin > trueMin + eps)
      {
         m_logger->log("PackRoundTrip[%s] child %u axis %c: decoded min %f does not contain true min %f", system::ILogger::ELL_ERROR, name, s, axis, decMin, trueMin);
         pass = false;
      }
      if (decMax < trueMax - eps)
      {
         m_logger->log("PackRoundTrip[%s] child %u axis %c: decoded max %f does not contain true max %f", system::ILogger::ELL_ERROR, name, s, axis, decMax, trueMax);
         pass = false;
      }
      return pass;
   }

   system::ILogger* m_logger;
};

#endif
