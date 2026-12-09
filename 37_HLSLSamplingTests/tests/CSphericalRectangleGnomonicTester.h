#ifndef _NBL_EXAMPLES_TESTS_37_SAMPLING_C_SPHERICAL_RECTANGLE_GNOMONIC_TESTER_INCLUDED_
#define _NBL_EXAMPLES_TESTS_37_SAMPLING_C_SPHERICAL_RECTANGLE_GNOMONIC_TESTER_INCLUDED_

#include <nbl/builtin/hlsl/sampling/spherical_rectangle.hlsl>
#include <nbl/builtin/hlsl/math/linalg/basic.hlsl>
#include <cmath>
#include <algorithm>

// SphericalRectangle on the rectangles SphericalPyramid feeds it: z=1 gnomonic plane, extents up to tan(89 deg), lopsided, thin, tiny.
// Unbiasedness check that holds for the Urena path and the small-rect area fallback alike: mean(1[in region]/pdf) must equal the
// region's exact solid angle, for the whole rect and for sub-rects (a warp that misplaces samples fails the sub-rects).
class CSphericalRectangleGnomonicTester
{
   public:
   CSphericalRectangleGnomonicTester(system::ILogger* logger) : m_logger(logger) {}

   bool run()
   {
      struct SCase
      {
         const char* name;
         double      x0, x1, y0, y1;
      };
      const SCase cases[] = {
         {"Centered",          -1.0,    1.0,   -1.0,   1.0},
         {"ThinTowardHorizon", -0.2,   20.0,  -0.05,   0.05},
         {"Grazing89deg",       0.5,   57.0,   -0.3,   0.3},
         {"FarOffCenter",       5.0,    6.0,    5.0,   6.0},
         {"LopsidedBoth",     -30.0,    2.0,   -0.5,  40.0},
         {"Wide",             -50.0,   50.0,  -50.0,  50.0},
         {"Small",             0.10,  0.105,   0.0,   0.005},
         {"JustAboveSwitch",  -0.125,  0.125, -0.125,  0.125},
         {"JustBelowSwitch",  -0.1,    0.1,   -0.1,    0.1},
         {"TinyCentered",     -1e-3,   1e-3,  -1e-3,   1e-3},
      };
      bool pass = true;
      m_logger->log("SphericalRectangle gnomonic-rect tests:", system::ILogger::ELL_INFO);
      for (const auto& c : cases)
         pass &= testCase(c.name, c.x0, c.x1, c.y0, c.y1);
      return pass;
   }

   private:
   // Solid angle of [0,x]x[0,y] on the z=1 plane, signed so four corners combine into any rectangle.
   static double cornerTerm(const double x, const double y) { return std::atan(x * y / std::sqrt(1.0 + x * x + y * y)); }
   static double exactSolidAngle(const double x0, const double x1, const double y0, const double y1)
   {
      return cornerTerm(x1, y1) - cornerTerm(x0, y1) - cornerTerm(x1, y0) + cornerTerm(x0, y0);
   }

   bool testCase(const char* name, const double x0, const double x1, const double y0, const double y1) const
   {
      using namespace nbl::hlsl;
      using sampler_t = sampling::SphericalRectangle<float32_t>;
      const float32_t3x3 basis   = math::linalg::diagonal<float32_t3x3>(1.0f);
      sampler_t          sampler = sampler_t::create(basis, float32_t3(float(x0), float(y0), 1.0f), float32_t2(float(x1 - x0), float(y1 - y0)));

      const double saExact = exactSolidAngle(x0, x1, y0, y1);

      // split points at the angular midpoint, so both halves stay well resolved on long rects
      const double xm = std::tan(0.5 * (std::atan(x0) + std::atan(x1)));
      const double ym = std::tan(0.5 * (std::atan(y0) + std::atan(y1)));
      const double saLeftRef   = exactSolidAngle(x0, xm, y0, y1);
      const double saBottomRef = exactSolidAngle(x0, x1, y0, ym);
      const double saCornerRef = exactSolidAngle(x0, xm, y0, ym);

      constexpr uint32_t N = 512u;
      double   sumAll = 0.0, sumLeft = 0.0, sumBottom = 0.0, sumCorner = 0.0;
      uint64_t outside = 0, invalid = 0;
      const double tolX = 1e-4 * std::max(1.0, x1 - x0), tolY = 1e-4 * std::max(1.0, y1 - y0);
      for (uint32_t j = 0u; j < N; ++j)
         for (uint32_t i = 0u; i < N; ++i)
         {
            const float32_t2              u((float(i) + 0.5f) / float(N), (float(j) + 0.5f) / float(N));
            typename sampler_t::cache_type cache;
            const float32_t3              d   = sampler.generate(u, cache);
            const double                  pdf = double(sampler.forwardPdf(u, cache));
            if (!(d.z > 0.0f) || std::isnan(d.x) || std::isnan(d.y) || !(pdf > 0.0) || std::isinf(pdf))
            {
               ++invalid;
               continue;
            }
            const double gx = double(d.x) / double(d.z), gy = double(d.y) / double(d.z);
            if (gx < x0 - tolX || gx > x1 + tolX || gy < y0 - tolY || gy > y1 + tolY)
               ++outside;
            const double w = 1.0 / pdf;
            const bool   l = gx < xm, b = gy < ym;
            sumAll += w;
            sumLeft += l ? w : 0.0;
            sumBottom += b ? w : 0.0;
            sumCorner += (l && b) ? w : 0.0;
         }
      const double total     = double(N) * double(N);
      const double errAll    = std::abs(sumAll / total - saExact) / saExact;
      const double errLeft   = std::abs(sumLeft / total - saLeftRef) / saExact;
      const double errBottom = std::abs(sumBottom / total - saBottomRef) / saExact;
      const double errCorner = std::abs(sumCorner / total - saCornerRef) / saExact;
      const double maxErr    = std::max({errAll, errLeft, errBottom, errCorner});
      constexpr double kTol  = 2e-3;

      const bool ok = maxErr < kTol && outside == 0u && invalid == 0u;
      m_logger->log("  [%s] %s  solidAngle exact=%.6g  areaFallback=%d | rel err of E[1/pdf]: all=%.2e left=%.2e bottom=%.2e corner=%.2e | outside=%llu invalid=%llu",
         ok ? system::ILogger::ELL_PERFORMANCE : system::ILogger::ELL_ERROR, name, ok ? "PASSED" : "FAILED",
         saExact, int(sampler.areaFallback), errAll, errLeft, errBottom, errCorner, (unsigned long long)outside, (unsigned long long)invalid);
      return ok;
   }

   system::ILogger* m_logger;
};

#endif
