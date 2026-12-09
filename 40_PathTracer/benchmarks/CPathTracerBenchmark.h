// Copyright (C) 2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_EXAMPLES_TESTS_40_PATHTRACER_BENCHMARK_INCLUDED_
#define _NBL_EXAMPLES_TESTS_40_PATHTRACER_BENCHMARK_INCLUDED_

#include "nbl/examples/Benchmark/IBenchmark.h"

#include "renderer/CRenderer.h"
#include "renderer/CScene.h"
#include "renderer/CSession.h"
#include "renderer/shaders/pathtrace/wavefront_pool_layout.hlsl"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <vector>


// Timing model per row:
//   1. Run getWarmupDispatches() untimed frames (first-frame compile, caches).
//   2. Pilot a fixed N to get ns/frame, then converge N up or down so the
//      window covers ~getTargetBudgetMs().
//   3. If samplesForCurrentRow() > 1 (focus mode), take K windows at that N
//      and return the median.
class CPathTracerBenchmark : public IBenchmark
{
public:
   struct SetupData
   {
      nbl::core::vector<nbl::core::string> name;
      WorkloadShape                        shape;
      uint64_t                             targetBudgetMs   = 50000;
      uint32_t                             warmupDispatches = 5;

      // When non-zero, run exactly this many accumulating timed frames instead of
      // converging to targetBudgetMs. Gives every row the SAME spp (= frames *
      // samplesPerDispatch), so FLIP isolates per-sample variance (selection quality)
      // rather than throughput, a faster selector no longer banks extra samples.
      uint32_t                             fixedTimedFrames = 0;

      nbl::this_example::CRenderer* renderer = nullptr;
      nbl::this_example::CSession*  session  = nullptr;

      // Optional per-row override of the renderer's NEE-technique toggle.
      // -1 = leave the renderer's current value untouched.
      //  0 = light-tree descent.    1 = alias-table emitter pick.
      int useAliasNEE = -1;

      // Optional per-row override of the Beauty MIS-mode pipeline variant (separate SPIR-V each).
      // -1 = leave untouched; otherwise a CSession::MisMode value (0=NEEOnly, 1=BxDFOnly, 2=Both).
      int misMode = -1;

      int leafSampler = -1;

      // Optional per-row CRenderer::PathArchitecture override: -1 = leave untouched.
      int architecture = -1;

      // Fires once per row, AFTER the K-sample median is collected and BEFORE
      // cooldown (so the image still reflects the timed configuration). Used
      // by main.cpp to dump a beauty EXR alongside the bench JSON for offline
      // image comparisons (FLIP).
      std::function<void()> onAfterTimedFrames = nullptr;
   };

   CPathTracerBenchmark(Aggregator& aggregator, const SetupData& data)
      : IBenchmark(aggregator, data.name, data.warmupDispatches, data.shape, data.targetBudgetMs)
      , m_renderer(data.renderer)
      , m_session(data.session)
      , m_fixedTimedFrames(data.fixedTimedFrames)
      , m_useAliasNEE(data.useAliasNEE)
      , m_misMode(data.misMode)
      , m_leafSampler(data.leafSampler)
      , m_architecture(data.architecture)
      , m_onAfterTimedFrames(data.onAfterTimedFrames)
      , m_device(aggregator.getLogicalDevice().get())
      , m_physicalDevice(aggregator.getPhysicalDevice())
      , m_logger(aggregator.getLogger())
   {
      nbl::video::IQueryPool::SCreationParams qparams = {};
      qparams.queryType                               = nbl::video::IQueryPool::TYPE::TIMESTAMP;
      qparams.queryCount                              = 2u + StageQueryCapacity;
      qparams.pipelineStatisticsFlags                 = nbl::video::IQueryPool::PIPELINE_STATISTICS_FLAGS::NONE;
      m_queryPool                                     = m_device->createQueryPool(qparams);
      if (!m_queryPool)
         m_logger->log("CPathTracerBenchmark: failed to create timestamp query pool", nbl::system::ILogger::ELL_ERROR);

      m_timestampPeriodNs = double(m_physicalDevice->getLimits().timestampPeriodInNanoSeconds);

      // Pull executable stats off the RT pipeline that handles this session's
      // render mode. Requires the device's pipelineExecutableInfo feature to
      // have been enabled at pipeline-create time.
      if (m_session)
      {
         const auto mode = m_session->getConstructionParams().mode;
         // Report stats for THIS row's (MIS-mode, alias/tree) variant pipeline (separate SPIR-V), so the
         // per-variant register/occupancy difference is visible, the reason these are distinct pipelines.
         const auto statMisMode  = m_misMode >= 0 ? static_cast<nbl::this_example::CSession::MisMode>(m_misMode) : nbl::this_example::CSession::MisMode::Both;
         const bool statUseAlias = m_useAliasNEE >= 0 ? (m_useAliasNEE != 0) : m_renderer->getUseAliasNEE();
         const auto statSampler  = m_leafSampler >= 0 ? static_cast<nbl::this_example::CSession::LightSampler>(m_leafSampler) : m_renderer->getLeafSampler();
         using arch_e            = nbl::this_example::CRenderer::PathArchitecture;
         const arch_e statArch   = m_architecture >= 0 ? static_cast<arch_e>(m_architecture) : m_renderer->getPathArchitecture();
         const bool   statWavefront = statArch == arch_e::Wavefront && statMisMode == nbl::this_example::CSession::MisMode::Both;
         if (auto* const scene = m_session->getConstructionParams().scene.get())
            if (auto* const pipeline = scene->getPipeline(mode, statMisMode, statUseAlias, statSampler, statWavefront))
            {
               const auto infos = pipeline->getExecutableInfo();
               benchLogFmt(m_logger.get(), nbl::system::ILogger::ELL_INFO, "CPathTracerBenchmark: pipeline getExecutableInfo() -> {} entries", infos.size());
               extractPipelineStats(pipeline, m_stats);
            }
      }

      if (!m_stats.raw.empty())
         benchLogFmt(m_logger.get(), nbl::system::ILogger::ELL_PERFORMANCE, "{} pipeline executable report:\n{}", joinName(m_name), m_stats.raw);
   }

   uint32_t getSubgroupSize() const { return m_stats.subgroupSize; }
   const PipelineStats& getStats() const { return m_stats; }

protected:
   void doRun() override
   {
      if (!m_renderer || !m_session || !m_queryPool)
      {
         m_logger->log("CPathTracerBenchmark::doRun: missing renderer/session/queryPool", nbl::system::ILogger::ELL_ERROR);
         return;
      }

      // Apply per-row renderer toggles before any frames run (including warmup). The leaf sampler only
      // selects the pipeline variant here; its scene/buffers were already rebuilt by the caller.
      if (m_useAliasNEE >= 0)
         m_renderer->setUseAliasNEE(m_useAliasNEE != 0);
      if (m_misMode >= 0)
         m_renderer->setMisMode(static_cast<nbl::this_example::CSession::MisMode>(m_misMode));
      if (m_leafSampler >= 0)
         m_renderer->setLeafSampler(static_cast<nbl::this_example::CSession::LightSampler>(m_leafSampler));
      if (m_architecture >= 0)
         m_renderer->setPathArchitecture(static_cast<nbl::this_example::CRenderer::PathArchitecture>(m_architecture));

      // 1) Warmup, accumulating after the first so adaptive state (wavefront iteration count) settles before timing
      for (uint32_t i = 0; i < getWarmupDispatches(); ++i)
         renderOnce(false, i == 0u);
      m_stageNs     = {};
      m_stageFrames = 0u;

      // 2) Either run a fixed frame count (equal-spp comparison) or render for a wall-time budget.
      uint32_t lastN;
      double   elapsed_ns;
      const auto wallStart = std::chrono::steady_clock::now();
      // Past MaxSPP/spp frames accumulation saturates and every further frame is a no-op phantom, so both paths cap there.
      const uint32_t spp   = std::max<uint32_t>(1u, m_renderer->getMaxSppPerDispatch());
      const uint32_t kMaxN = std::max<uint32_t>(1u, (nbl::this_example::MaxSPP + spp - 1u) / spp);
      if (m_fixedTimedFrames > 0u)
      {
         lastN      = std::min(m_fixedTimedFrames, kMaxN);
         elapsed_ns = runN(lastN);
      }
      else
      {
         const double   targetNs = double(getTargetBudgetMs()) * 1'000'000.0;
         lastN      = 0u;
         elapsed_ns = 0.0;
         while (elapsed_ns < targetNs && lastN < kMaxN)
         {
            elapsed_ns += renderOnce(true, lastN == 0u); // first frame clears, the rest accumulate
            ++lastN;
         }
      }

      // A low summed-interval / wall ratio means the timestamp bracket under-measures frames, which
      // inflates the dispatch count and deflates ps/sample. Wall includes CPU record and fence waits,
      // so expect ~0.85-1.0, not exactly 1.
      {
         const double wall_ns = double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wallStart).count());
         m_logger->log("%s: timed window %u frames, gpu sum %.1f ms (%.3f ms/frame), wall %.1f ms, gpu/wall %.3f",
            nbl::system::ILogger::ELL_INFO, m_name, lastN, elapsed_ns * 1e-6, lastN ? elapsed_ns * 1e-6 / double(lastN) : 0.0, wall_ns * 1e-6, wall_ns > 0.0 ? elapsed_ns / wall_ns : 0.0);
      }

      // 3) K-sample median (focus mode only, regular runs return samples=1)
      const uint32_t samples = samplesForCurrentRow();
      double         result_ns = elapsed_ns;
      if (samples > 1u)
      {
         std::vector<double> ns;
         ns.reserve(samples);
         ns.push_back(elapsed_ns);
         for (uint32_t i = 1u; i < samples; ++i)
            ns.push_back(runN(lastN));
         std::sort(ns.begin(), ns.end());
         result_ns = ns[ns.size() / 2];
      }

      // Beauty image still reflects the timed configuration here, the cooldown
      // pass below would issue another fresh-frame render and clobber it. Hook
      // fires synchronously; main.cpp uses it to dump a per-row EXR.
      if (m_onAfterTimedFrames)
         m_onAfterTimedFrames();

      // 4) Cooldown (matches helper's symmetric warmup/cooldown shape)
      for (uint32_t i = 0; i < getWarmupDispatches(); ++i)
         renderOnce(false, true);

      const uint64_t samplesPerDispatch = getShape().samplesPerDispatch;
      TimingResult   t {};
      t.elapsed_ns                     = result_ns;
      t.totalSamples                   = uint64_t(lastN) * samplesPerDispatch;
      t.ps_per_sample                  = t.totalSamples ? result_ns * 1e3 / double(t.totalSamples) : 0.0;
      t.gsamples_per_s                 = result_ns > 0.0 ? double(t.totalSamples) / result_ns : 0.0;
      t.ms_total                       = result_ns * 1e-6;

      if (m_stageFrames)
      {
         const double stageScale = 1e-6 / double(m_stageFrames);
         m_logger->log("%s: wavefront stages ms/frame: regen %.3f, extend+shade %.3f, emission %.3f, nee-sample+shadow %.3f, resolve %.3f", nbl::system::ILogger::ELL_PERFORMANCE, joinName(m_name).c_str(),
            m_stageNs[0] * stageScale, m_stageNs[1] * stageScale, m_stageNs[2] * stageScale, m_stageNs[3] * stageScale, m_stageNs[4] * stageScale);
      }

      record(m_name, t, m_stats);
   }

private:
   double runN(uint32_t N)
   {
      double total_ns = 0.0;
      for (uint32_t i = 0u; i < N; ++i)
         total_ns += renderOnce(true, i == 0u); // first frame of the window clears, the rest accumulate onto it
      return total_ns;
   }

   double renderOnce(bool timed, bool clearAccumulation = false)
   {
      using namespace nbl;

      nbl::this_example::CRenderer::STimingScope scope = {};
      if (timed)
      {
         scope.queryPool      = m_queryPool.get();
         scope.startQueryIdx  = 0;
         scope.endQueryIdx    = 1;
         scope.forceFreshFrame = clearAccumulation;
         scope.forceAccumulate = !clearAccumulation;
         scope.maxSPPOverride  = nbl::this_example::MaxSPP;
         scope.stageQueryIdx      = 2u;
         scope.stageQueryCapacity = StageQueryCapacity;
      }
      else
      {
         scope.forceFreshFrame = clearAccumulation;
         scope.forceAccumulate = !clearAccumulation;
         scope.maxSPPOverride  = nbl::this_example::MaxSPP;
      }

      auto submit = m_renderer->render(m_session, scope);
      if (!submit)
      {
         m_logger->log("CPathTracerBenchmark: render() returned empty SSubmit", system::ILogger::ELL_ERROR);
         return 0.0;
      }
      const auto sem = submit({});
      if (!sem.semaphore)
      {
         m_logger->log("CPathTracerBenchmark: SSubmit::operator() failed", system::ILogger::ELL_ERROR);
         return 0.0;
      }

      const video::ISemaphore::SWaitInfo waits[] = {{.semaphore = sem.semaphore, .value = sem.value}};
      if (m_device->blockForSemaphores(waits) != video::ISemaphore::WAIT_RESULT::SUCCESS)
         return 0.0;

      if (!timed)
         return 0.0;

      // stage timestamps exist only when the wavefront path actually ran (the renderer falls back to inline otherwise)
      using namespace nbl::this_example;
      const bool wavefront = m_renderer->getPathArchitecture() == CRenderer::PathArchitecture::Wavefront && m_renderer->getMisMode() == CSession::MisMode::Both &&
         m_session->getConstructionParams().mode == CSession::RenderMode::Beauty && m_session->getConstructionParams().type != CSession::sensor_type_e::Env;
      // regen, extend+shade, emission, nee-sample+shadow per iteration and the resolve once
      const uint32_t iterations = m_renderer->getWavefrontIterations();
      const uint32_t stamps     = wavefront ? std::min(iterations * WavefrontKernels::StagesPerIteration + 1u, StageQueryCapacity) : 0u;
      uint64_t       ts[2u + StageQueryCapacity] = {};
      const auto flags = core::bitflag(video::IQueryPool::RESULTS_FLAGS::_64_BIT) | core::bitflag(video::IQueryPool::RESULTS_FLAGS::WAIT_BIT);
      if (!m_device->getQueryPoolResults(m_queryPool.get(), 0, 2u + stamps, ts, sizeof(uint64_t), flags))
         return 0.0;

      uint64_t prev = ts[0];
      for (uint32_t i = 0u; i < stamps; ++i)
      {
         const uint8_t bucket = i == iterations * WavefrontKernels::StagesPerIteration ? 4u : uint8_t(i % WavefrontKernels::StagesPerIteration);
         m_stageNs[bucket] += double(ts[2u + i] - prev) * m_timestampPeriodNs;
         prev = ts[2u + i];
      }
      if (stamps)
         m_stageFrames++;

      return double(ts[1] - ts[0]) * m_timestampPeriodNs;
   }

   // stage timestamps, room for every iteration's stages plus the resolve
   static constexpr uint32_t StageQueryCapacity = nbl::this_example::WavefrontKernels::StagesPerIteration * nbl::this_example::CRenderer::MaxWavefrontIterations + 1u;
   // regen, extend+shade, emission, nee-sample+shadow, resolve
   std::array<double, 5> m_stageNs     = {};
   uint32_t              m_stageFrames = 0u;

   nbl::this_example::CRenderer*                       m_renderer        = nullptr;
   nbl::this_example::CSession*                        m_session         = nullptr;
   uint32_t                                            m_fixedTimedFrames = 0;
   int                                                 m_useAliasNEE     = -1;
   int                                                 m_misMode         = -1;
   int                                                 m_leafSampler     = -1;
   int                                                 m_architecture    = -1;
   std::function<void()>                               m_onAfterTimedFrames;
   nbl::video::ILogicalDevice*                         m_device          = nullptr;
   nbl::video::IPhysicalDevice*                        m_physicalDevice  = nullptr;
   nbl::core::smart_refctd_ptr<nbl::system::ILogger>   m_logger;
   nbl::core::smart_refctd_ptr<nbl::video::IQueryPool> m_queryPool;
   double                                              m_timestampPeriodNs = 1.0;
   PipelineStats                                       m_stats {};
};

#endif
