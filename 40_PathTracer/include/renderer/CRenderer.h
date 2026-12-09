// Copyright (C) 2025-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_THIS_EXAMPLE_C_RENDERER_H_INCLUDED_
#define _NBL_THIS_EXAMPLE_C_RENDERER_H_INCLUDED_


#include "nbl/examples/common/CCachedOwenScrambledSequence.hpp"

#include "renderer/CScene.h"
#include "renderer/CSession.h"

#include "renderer/shaders/pathtrace/push_constants.hlsl"
#include "renderer/shaders/pathtrace/wavefront_pool_layout.hlsl"
#include "nbl/this_example/builtin/build/spirv/keys.hpp"


namespace nbl::this_example
{

class CRenderer : public core::IReferenceCounted, public core::InterfaceUnmovable
{
      friend struct SSubmitInfo;
    public:
      //
      constexpr static video::SPhysicalDeviceFeatures RequiredDeviceFeatures()
      {
         video::SPhysicalDeviceFeatures retval = {};
         retval.rayTracingPipeline = true;
         retval.accelerationStructure = true;
         // the wavefront NEE-sample stage traces its shadow rays with ray queries
         retval.rayQuery = true;
         return retval;
      }
      //
      constexpr static video::SPhysicalDeviceFeatures PreferredDeviceFeatures()
      {
         auto retval = RequiredDeviceFeatures();
         retval.accelerationStructureHostCommands = true;
         return retval;
      }
#if 0 // see TODO in main.cpp
      constexpr static video::SPhysicalDeviceLimits RequiredDeviceLimits()
      {
         video::SPhysicalDeviceLimits retval = {};
         retval.shaderStorageImageReadWithoutFormat = true;
         return retval;
      }
#endif
      //
      template<core::StringLiteral ShaderKey>
      static inline core::smart_refctd_ptr<asset::IShader> loadPrecompiledShader(
         asset::IAssetManager* assMan, video::ILogicalDevice* device, system::logger_opt_ptr logger={}
      )
      {
         return loadPrecompiledShader_impl(assMan,builtin::build::get_spirv_key<ShaderKey>(device),logger);
      }

      struct SCachedCreationParams
      {
         inline operator bool() const
         {
            if (!graphicsQueue || !computeQueue || !uploadQueue)
               return false;
            if (!utilities)
               return false;
            if (graphicsQueue->getOriginDevice()!=utilities->getLogicalDevice())
               return false;
            if (computeQueue->getOriginDevice()!=utilities->getLogicalDevice())
               return false;
            if (uploadQueue->getOriginDevice()!=utilities->getLogicalDevice())
               return false;
            return true;
         }

         video::CThreadSafeQueueAdapter* graphicsQueue = nullptr;
         video::CThreadSafeQueueAdapter* computeQueue = nullptr;
         video::CThreadSafeQueueAdapter* uploadQueue = nullptr;
         //
         core::smart_refctd_ptr<video::IUtilities> utilities = nullptr;
         // can be null
         system::logger_opt_smart_ptr logger = nullptr;
      };
      struct SCreationParams : SCachedCreationParams
      {
         asset::IAssetManager* assMan;
         std::string sequenceCachePath;
      };
      static core::smart_refctd_ptr<CRenderer> create(SCreationParams&& _params);

      //
      inline const SCachedCreationParams& getCreationParams() const { return m_creation; }
   
      //
      inline system::logger_opt_ptr getLogger() const {return m_creation.logger.get().get();}

      //
      inline video::ILogicalDevice* getDevice() const {return m_creation.utilities->getLogicalDevice();}
      
      struct SCachedConstructionParams
      {
         constexpr static inline uint8_t FramesInFlight = 3;

         // TODO: Some Constant to Tell us how many dimensions each path vertex consumes
         inline auto getSequenceMaxPathDepth() const {return sequenceHeader.maxDimensions/3;}


         core::smart_refctd_ptr<video::ISemaphore> semaphore;

         // per pipeline UBO for other pipelines
         core::smart_refctd_ptr<video::IGPUDescriptorSetLayout> uboDSLayout;
         // descriptor set for a scene shall contain sampled textures and compiled materials
         core::smart_refctd_ptr<video::IGPUDescriptorSetLayout> sceneDSLayout;
         // descriptor set for sensors
         core::smart_refctd_ptr<video::IGPUDescriptorSetLayout> sensorDSLayout;

         // temporary
         std::array<core::smart_refctd_ptr<asset::IShader>,uint8_t(CSession::RenderMode::Count)> shaders;
         std::array<core::smart_refctd_ptr<asset::IShader>,uint8_t(CSession::BeautyVariant::Count)> beautyVariantShaders;
         std::array<core::smart_refctd_ptr<video::IGPUPipelineLayout>,uint8_t(CSession::RenderMode::Count)> renderingLayouts;
         // wavefront (Both only) compute layout and pipelines: NEE-sample and emission per samplerSlot = (useAlias ? Count : 0) + sampler, resolve and the pool bookkeeping
         constexpr static inline uint8_t SamplerSlotCount = uint8_t(CSession::LightSampler::Count)*2/*tree+alias*/;
         core::smart_refctd_ptr<video::IGPUPipelineLayout> wavefrontLayout;
         std::array<core::smart_refctd_ptr<video::IGPUComputePipeline>,SamplerSlotCount> wavefrontNeeSamplePipelines;
         core::smart_refctd_ptr<video::IGPUComputePipeline> wavefrontResolvePipeline;
         std::array<core::smart_refctd_ptr<video::IGPUComputePipeline>,SamplerSlotCount> wavefrontEmissionPipelines;
         core::smart_refctd_ptr<video::IGPUComputePipeline> wavefrontInitPipeline;
         core::smart_refctd_ptr<video::IGPUComputePipeline> wavefrontPrepPipeline;
         core::smart_refctd_ptr<video::IGPUComputePipeline> wavefrontRegenPipeline;
         // TODO
//			std::array<core::smart_refctd_ptr<video::IGPURayTracingPipeline>,uint8_t(CSession::RenderMode::Count)> genericPipelines;

         //
         core::smart_refctd_ptr<video::IGPUCommandBuffer> commandBuffers[FramesInFlight];

         //
         core::smart_refctd_ptr<video::IGPUBuffer> sobolSequence;
         //! Brief guideline to good path depth limits
         // Want to see stuff with indirect lighting on the other side of a pane of glass
         // 5 = glass frontface->glass backface->diffuse surface->diffuse surface->light
         // Want to see through a glass box, vase, or office 
         // 7 = glass frontface->glass backface->glass frontface->glass backface->diffuse surface->diffuse surface->light
         // pick higher numbers for better GI and less bias
         // TODO: Upload only a subsection of the sample sequence to the GPU, so we can use more samples without trashing VRAM
         examples::CCachedOwenScrambledSequence::SCacheHeader sequenceHeader = {};
      };
      //
      inline const SCachedConstructionParams& getConstructionParams() const {return m_construction;}
      
      //
      core::smart_refctd_ptr<CScene> createScene(CScene::SCreationParams&& _params);

      inline void setEmitterDensity(float d) { m_emitterDensity = std::clamp(d,0.f,1.f); }
      inline float getEmitterDensity() const { return m_emitterDensity; }
      // takes effect on the next createScene, like setEmitterDensity
      inline void setIsolateEmitterAtProbe(bool v) { m_isolateEmitterAtProbe = v; }

      inline void setMaxSppPerDispatch(uint16_t spp) { m_maxSppPerDispatch = spp; }
      inline uint16_t getMaxSppPerDispatch() const { return m_maxSppPerDispatch; }

      // takes effect on the next session init, which fills the per-pixel scramble keys
      inline void setScrambleSeed(uint32_t seed) { m_scrambleSeed = seed; }
      inline uint32_t getScrambleSeed() const { return m_scrambleSeed; }

      inline void setUseAliasNEE(bool v) { m_useAliasNEE = v; }
      inline bool getUseAliasNEE() const { return m_useAliasNEE; }

      // Picks both the shader variant and the CPU leaf granularity, so switching to or from OBB needs a
      // scene/light-tree rebuild, like setEmitterDensity.
      inline void setLeafSampler(CSession::LightSampler s)
      {
         m_sampler  = s;
         m_leafMode = (s == CSession::LightSampler::OBB) ? ELightLeafMode::PerInstanceOBB : ELightLeafMode::PerTriangle;
      }
      inline CSession::LightSampler getLeafSampler() const { return m_sampler; }

      inline void setMisMode(CSession::MisMode v) { m_misMode = v; }
      inline CSession::MisMode getMisMode() const { return m_misMode; }

      // how the path tracer is split into passes: one raygen megakernel, or a wavefront of queued stages
      enum class PathArchitecture : uint8_t
      {
         Megakernel,
         Wavefront,
         Count
      };
      inline void setPathArchitecture(PathArchitecture a) { m_architecture = a; }
      inline PathArchitecture getPathArchitecture() const { return m_architecture; }
      // wavefront Both iterations the last frame recorded, the benchmark buckets its stage stamps by it
      inline uint32_t getWavefrontIterations() const { return m_wavefrontIterations; }
      static constexpr uint32_t MaxWavefrontIterations = 1024u;

      // NEE sampler stats over the last window, indexed by NeeStats* (nee_stats.hlsl)
      inline const std::array<uint32_t, NeeStatsCount>& getNeeStats() const { return m_statsSnapshot; }
      // count, sum and sum of squares of the per-attempt NEE contribution luma over the same window, zeros in the count
      struct SNeeMoments
      {
         uint32_t count  = 0u;
         double   sum    = 0.0;
         double   sumSq  = 0.0;
         // changes once per snapshot, so a consumer accumulating windows adds each one once
         uint64_t window = 0u;
      };
      inline const SNeeMoments& getNeeMoments() const { return m_momentSnapshot; }

      void setProbe(const hlsl::float32_t3& point, const hlsl::float32_t3& normal);
      inline hlsl::float32_t3 getProbePoint()  const { return m_probePoint; }
      inline hlsl::float32_t3 getProbeNormal() const { return m_probeNormal; }
      inline float getProbePdfSum() const { return m_probePdfSum; }

      //
      struct SSubmit final : core::Uncopyable
      {
         public:
            inline SSubmit() {}
            inline SSubmit(CRenderer* _renderer, video::IGPUCommandBuffer* _cb) : renderer(_renderer), cb(_cb) {assert(operator bool());}

            inline operator bool() const {return cb;}
            inline operator video::IGPUCommandBuffer*() const {return cb;}

            // returns semaphore signalled by submit
            video::IQueue::SSubmitInfo::SSemaphoreInfo operator()(std::span<const video::IQueue::SSubmitInfo::SSemaphoreInfo> extraWaits);

            asset::PIPELINE_STAGE_FLAGS stageMask = asset::PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT;
         private:
            CRenderer* renderer = nullptr;
            video::IGPUCommandBuffer* cb = nullptr;
      };
      // Optional GPU-side timing: when `timing.queryPool` is non-null
      struct STimingScope
      {
         video::IQueryPool* queryPool = nullptr;
         uint32_t startQueryIdx = 0;
         uint32_t endQueryIdx = 0;
         // When true, the renderer overrides `keepAccumulating=0`
         bool forceFreshFrame = false;
         // When true, the renderer forces `keepAccumulating=1`, so a timed bench
         // window accumulates regardless of the session's stored dynamics (which
         // the CLI bench path never advances via update()/a stationary camera).
         // Mutually exclusive with forceFreshFrame.
         bool forceAccumulate = false;
         // When non-zero, overrides the session's per-pixel sample cap for
         // this frame so long-running benches keep accumulating instead of
         // no-op'ing once the scene's modest `samplesNeeded` is reached.
         uint32_t maxSPPOverride = 0;
         // Wavefront only: a timestamp after each stage (extend, NEE sample, shadow) from this index, up to the capacity.
         uint32_t stageQueryIdx      = 0;
         uint32_t stageQueryCapacity = 0;
      };
      SSubmit render(CSession* session, const STimingScope& timing = {});

    protected:
      struct SConstructorParams : SCachedCreationParams, SCachedConstructionParams
      {
#if 0		
         // Resources used for envmap sampling
         nbl::ext::EnvmapImportanceSampling::EnvmapImportanceSampling m_envMapImportanceSampling;
#endif
      };
      inline CRenderer(SConstructorParams&& _params) : m_creation(std::move(_params)), m_construction(std::move(_params)),
         m_frameIx(m_construction.semaphore->getCounterValue()) {}
      virtual inline ~CRenderer() {}

      static core::smart_refctd_ptr<asset::IShader> loadPrecompiledShader_impl(asset::IAssetManager* assMan, const core::string& key, system::logger_opt_ptr logger);

      SCachedCreationParams m_creation;
      SCachedConstructionParams m_construction;
      uint64_t m_frameIx;
      float m_emitterDensity = 0.1f;
      bool  m_isolateEmitterAtProbe = false;
      uint16_t m_maxSppPerDispatch = 3;
      uint32_t m_scrambleSeed = 0xbadc0ffeu;
      bool m_useAliasNEE = false;
      ELightLeafMode m_leafMode = ELightLeafMode::PerInstanceOBB;
      CSession::LightSampler m_sampler = CSession::LightSampler::OBB;
      CSession::MisMode m_misMode = CSession::MisMode::Both;
      PathArchitecture m_architecture = PathArchitecture::Wavefront;
      // last frame's effective wavefront state and requested architecture, for the one-shot log in render()
      bool             m_wavefrontActiveLast        = false;
      PathArchitecture m_architectureRequestedLast  = PathArchitecture::Wavefront;
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontHits;
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontPaths;
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontDone;
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontAppendBuffers;
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontPixelCounters;
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontFinishedSamples;
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontContext;
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontExtendTraces;
      // pool state only survives frames while these match and the pool path ran last frame
      uint64_t m_wavefrontPoolKey = 0;
      uint32_t m_wavefrontIterations = 0;
      // per frame-in-flight stats the last prep writes, read back once that frame's semaphore value is reached
      core::smart_refctd_ptr<video::IGPUBuffer> m_wavefrontStats;
      video::IDeviceMemoryAllocation*           m_wavefrontStatsMemory = nullptr;
      const SWavefrontFrameStats*               m_wavefrontStatsMapped = nullptr;
      struct SWavefrontStatsSlot
      {
         uint64_t frameIx    = 0;
         size_t   poolKey    = 0;
         uint32_t iterations = 0;
         bool     pending    = false;
         // a clear frame runs the worst case, its stats would reset the controller
         bool     clearFrame = false;
      };
      std::array<SWavefrontStatsSlot, SCachedConstructionParams::FramesInFlight> m_wavefrontStatsSlots = {};
      struct SWavefrontMeasured
      {
         size_t   poolKey            = 0;
         uint32_t iterations         = 0;
         uint32_t issued             = 0;
         uint32_t exhaustedIteration = ~0u;
         bool     valid              = false;
      } m_wavefrontMeasured;

      // Debug probe state. The scene owns the device buffer; we hold CPU state and
      // a typed pointer to the host-coherent mapping that the scene set up at createScene().
      hlsl::float32_t3 m_probePoint  = {0.f, 0.f, 0.f};
      hlsl::float32_t3 m_probeNormal = {0.f, 1.f, 0.f};
      SDebugProbe*     m_debugProbeMapped = nullptr;
      uint32_t         m_statsFrameCounter = 0u;
      std::array<uint32_t, NeeStatsCount> m_statsSnapshot = {};
      SNeeMoments      m_momentSnapshot    = {};
      uint64_t         m_statsWindowIndex  = 0u;

      float*                                    m_probeDebugPdfsMapped = nullptr;
      uint32_t                                  m_probeDebugPdfsCount  = 0;
      // Per-heap-node cumulative descent pdf (host-coherent), indexed by heap index;
      // the debug viz tints cluster boxes by it. Refilled on every setProbe().
      float*                                    m_nodePdfsMapped       = nullptr;
      uint32_t                                  m_nodePdfsCount        = 0;
      const SLightTree*                         m_lightTreeForProbe    = nullptr; // borrowed; owned by CScene
      float                                     m_probePdfSum          = 0.f;

      // Recompute the probe-derived telemetry (pdf sum + deterministic u=0.5
      // descent leaf) from the freshly filled per-emitter pdf array and write it
      // into the host-coherent probe buffer for the debug shader. Cheap; called
      // whenever the probe moves and once at scene setup.
      void updateProbeDerived();
};

}
#endif
