// Copyright (C) 2025-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#include "renderer/CRenderer.h"
#include "renderer/CLightTree.h"
#include "renderer/SAASequence.h"
#include "renderer/shaders/pathtrace/wavefront_pool_layout.hlsl"

#include "nbl/ext/FullScreenTriangle/FullScreenTriangle.h"

#include <array>
#include <thread>
#include <future>
#include <filesystem>


namespace nbl::this_example
{
using namespace nbl::core;
using namespace nbl::asset;
using namespace nbl::system;
using namespace nbl::video;


smart_refctd_ptr<IShader> CRenderer::loadPrecompiledShader_impl(IAssetManager* assMan, const core::string& key, logger_opt_ptr logger)
{
   IAssetLoader::SAssetLoadParams lp = {};
   lp.logger                         = logger;
   lp.workingDirectory               = "app_resources"; // virtual root
   auto       assetBundle            = assMan->getAsset(key, lp);
   const auto assets                 = assetBundle.getContents();
   if (!assets.empty())
      if (auto shader = IAsset::castDown<IShader>(*assets.begin()); shader)
      {
         // a null/empty content buffer passes pipeline validation and crashes inside the driver
         if (!shader->getContent() || !shader->getContent()->getSize())
         {
            logger.log("Precompiled shader %s loaded with EMPTY SPIR-V content!", ILogger::ELL_ERROR, key.c_str());
            return nullptr;
         }
         return shader;
      }

   logger.log("Failed to load precompiled shader %s", ILogger::ELL_ERROR, key.c_str());
   return nullptr;
}

//
smart_refctd_ptr<CRenderer> CRenderer::create(SCreationParams&& _params)
{
   if (!_params)
      return nullptr;

   // get started with the sequence ASAP
   auto* const assMan         = _params.assMan;
   auto        sequenceFuture = std::async(
      std::launch::async,
      [assMan](std::string&& cachePath) -> auto
      {
         // TODO: resize the Sample Sequence after every scene load, smaller sequence has better caching properties
         return nbl::examples::CCachedOwenScrambledSequence::create({ .cachePath = std::move(cachePath),
            .assMan                                                              = assMan,
            .header                                                              = {
               .maxSamplesLog2 = SequenceSamplesLog2, .maxDimensions = (RandDimTriplesPerDepth * ((0x1u << SSceneUniforms::SInit::MaxPathDepthLog2) - 1) + PrimaryRayRandTripletsUsed) * 3 } });
      },
      _params.sequenceCachePath);

   SConstructorParams params = { std::move(_params) };

   //
   if (!params.logger.get())
      params.logger = smart_refctd_ptr<ILogger>(params.utilities->getLogger());
   logger_opt_ptr logger = params.logger.get().get();

   //
   auto checkNullObject = [&params, logger](auto& obj, const std::string_view debugName) -> bool
   {
      if (!obj)
      {
         logger.log("Failed to Create %s Object!", ILogger::ELL_ERROR, debugName.data());
         return true;
      }
      obj->setObjectDebugName(debugName.data());
      return false;
   };

   //
   ILogicalDevice* device = params.utilities->getLogicalDevice();

   //
   params.semaphore = device->createSemaphore(0);
   if (checkNullObject(params.semaphore, "CRenderer Semaphore"))
      return nullptr;

   // basic samplers
   const auto samplerDefaultRepeat = device->createSampler({});

   using render_mode_e = CSession::RenderMode;
   // create the layouts
   {
      constexpr auto RTStages        = hlsl::ShaderStage::ESS_ALL_RAY_TRACING; // | hlsl::ShaderStage::ESS_COMPUTE;
      constexpr auto RenderingStages = RTStages | hlsl::ShaderStage::ESS_COMPUTE;
      // descriptor
      {
         using binding_create_flags_t                           = IDescriptorSetLayoutBase::SBindingBase::E_CREATE_FLAGS;
         constexpr IGPUDescriptorSetLayout::SBinding UBOBinding = {
            .binding = SensorDSBindings::UBO, .type = IDescriptor::E_TYPE::ET_UNIFORM_BUFFER, .createFlags = binding_create_flags_t::ECF_NONE, .stageFlags = RenderingStages, .count = 1
         };
         // the generic single-UBO
         {
            params.uboDSLayout = device->createDescriptorSetLayout({ &UBOBinding, 1 });
            if (checkNullObject(params.uboDSLayout, "Generic Single UBO Layout"))
               return nullptr;
         }
         constexpr auto DescriptorIndexingFlags =
            binding_create_flags_t::ECF_UPDATE_AFTER_BIND_BIT | binding_create_flags_t::ECF_UPDATE_UNUSED_WHILE_PENDING_BIT | binding_create_flags_t::ECF_PARTIALLY_BOUND_BIT;
         //
         auto singleStorageImage = [](const uint32_t binding) -> IGPUDescriptorSetLayout::SBinding
         {
            return { .binding = binding, .type = IDescriptor::E_TYPE::ET_STORAGE_IMAGE, .createFlags = binding_create_flags_t::ECF_PARTIALLY_BOUND_BIT, .stageFlags = RenderingStages, .count = 1 };
         };
         // TODO: provide these two samplers from Envmap Importance sampling extension
         const auto samplerNearestRepeat = device->createSampler({ {
                                                                      .MinFilter         = ISampler::E_TEXTURE_FILTER::ETF_NEAREST,
                                                                      .MaxFilter         = ISampler::E_TEXTURE_FILTER::ETF_NEAREST,
                                                                      .MipmapMode        = ISampler::E_SAMPLER_MIPMAP_MODE::ESMM_NEAREST,
                                                                      .AnisotropicFilter = 0,
                                                                   },
            0.f,
            0.f,
            0.f });
         // bindless everything
         {
            // TODO: provide these two samplers from Envmap Importance sampling extension
            const auto                                                     samplerEnvmapPDF     = samplerNearestRepeat;
            const auto                                                     samplerEnvmapWarpmap = device->createSampler({ {
                                                                                                                             .MinFilter         = ISampler::E_TEXTURE_FILTER::ETF_LINEAR,
                                                                                                                             .MaxFilter         = ISampler::E_TEXTURE_FILTER::ETF_LINEAR,
                                                                                                                             .MipmapMode        = ISampler::E_SAMPLER_MIPMAP_MODE::ESMM_NEAREST,
                                                                                                                             .AnisotropicFilter = 0,
                                                                                                                          },
               0.f,
               0.f,
               0.f });
            std::initializer_list<const IGPUDescriptorSetLayout::SBinding> bindings             = { UBOBinding,
               { .binding            = SceneDSBindings::Envmap,
                  .type              = IDescriptor::E_TYPE::ET_SAMPLED_IMAGE,
                  .createFlags       = binding_create_flags_t::ECF_NONE,
                  .stageFlags        = RTStages,
                  .count             = 1,
                  .immutableSamplers = &samplerDefaultRepeat },
               // RenderingStages: the wavefront NEE-sample stage traces shadow rays with ray queries.
               { .binding      = SceneDSBindings::TLASes,
                  .type        = IDescriptor::E_TYPE::ET_ACCELERATION_STRUCTURE,
                  .createFlags = DescriptorIndexingFlags,
                  .stageFlags  = RenderingStages,
                  .count       = SceneDSBindingCounts::TLASes },
               { .binding      = SceneDSBindings::Samplers,
                  .type        = IDescriptor::E_TYPE::ET_SAMPLER,
                  .createFlags = DescriptorIndexingFlags,
                  .stageFlags  = RTStages,
                  .count       = SceneDSBindingCounts::Samplers },
               { .binding      = SceneDSBindings::SampledImages,
                  .type        = IDescriptor::E_TYPE::ET_SAMPLED_IMAGE,
                  .createFlags = DescriptorIndexingFlags,
                  .stageFlags  = RTStages,
                  .count       = SceneDSBindingCounts::SampledImages },
               { .binding            = SceneDSBindings::EnvmapPDF,
                  .type              = IDescriptor::E_TYPE::ET_SAMPLED_IMAGE,
                  .createFlags       = DescriptorIndexingFlags,
                  .stageFlags        = RTStages,
                  .count             = 1,
                  .immutableSamplers = &samplerEnvmapPDF },
               { .binding            = SceneDSBindings::EnvmapWarpMap,
                  .type              = IDescriptor::E_TYPE::ET_SAMPLED_IMAGE,
                  .createFlags       = DescriptorIndexingFlags,
                  .stageFlags        = RTStages,
                  .count             = 1,
                  .immutableSamplers = &samplerEnvmapWarpmap } };
            params.sceneDSLayout                                                                = device->createDescriptorSetLayout(bindings);
            if (checkNullObject(params.sceneDSLayout, "Scene Descriptor Layout"))
               return nullptr;
         }
         // the sensor layout
         {
            constexpr auto                                                 ResolveAndPresentStages = hlsl::ShaderStage::ESS_COMPUTE | hlsl::ShaderStage::ESS_FRAGMENT;
            const auto                                                     defaultSampler          = device->createSampler({ { .AnisotropicFilter = 0 }, 0.f, 0.f, 0.f });
            std::initializer_list<const IGPUDescriptorSetLayout::SBinding> bindings                = { UBOBinding,
               singleStorageImage(SensorDSBindings::ScrambleKey),
               singleStorageImage(SensorDSBindings::SampleCount),
               singleStorageImage(SensorDSBindings::Beauty),
               singleStorageImage(SensorDSBindings::RWMCCascades),
               singleStorageImage(SensorDSBindings::Albedo),
               singleStorageImage(SensorDSBindings::Normal),
               singleStorageImage(SensorDSBindings::Motion),
               singleStorageImage(SensorDSBindings::Mask),
               { .binding            = SensorDSBindings::Samplers,
                  .type              = IDescriptor::E_TYPE::ET_SAMPLER,
                  .createFlags       = binding_create_flags_t::ECF_NONE,
                  .stageFlags        = ResolveAndPresentStages,
                  .count             = SensorDSBindingCounts::Samplers,
                  .immutableSamplers = &defaultSampler },
               { .binding      = SensorDSBindings::AsSampledImages,
                  .type        = IDescriptor::E_TYPE::ET_SAMPLED_IMAGE,
                  .createFlags = binding_create_flags_t::ECF_PARTIALLY_BOUND_BIT,
                  .stageFlags  = ResolveAndPresentStages,
                  .count       = SensorDSBindingCounts::AsSampledImages } };
            params.sensorDSLayout                                                                  = device->createDescriptorSetLayout(bindings);
            if (checkNullObject(params.sensorDSLayout, "Sensor Descriptor Layout"))
               return nullptr;
         }
      }

      // but many push constant ranges
      SPushConstantRange pcRanges[uint8_t(render_mode_e::Count)];
      auto               setPCRange = [&pcRanges]<typename T>(const render_mode_e mode) -> void
      {
         pcRanges[uint8_t(mode)] = { .stageFlags = RTStages, .offset = 0, .size = sizeof(T) };
      };
      setPCRange.operator()<SPrevisPushConstants>(render_mode_e::Previs);
      setPCRange.operator()<SBeautyPushConstants>(render_mode_e::Beauty);
      setPCRange.operator()<SDebugPushConstants>(render_mode_e::Debug);
      for (uint8_t t = 0; t < uint8_t(render_mode_e::Count); t++)
      {
         params.renderingLayouts[t] = device->createPipelineLayout({ pcRanges + t, 1 }, params.sceneDSLayout, params.sensorDSLayout);
         string debugName           = to_string(static_cast<render_mode_e>(t)) + "Rendering Pipeline Layout";
         if (checkNullObject(params.renderingLayouts[t], debugName))
            return nullptr;
      }
      // the wavefront compute stages share the Beauty push constants + descriptor set layouts.
      {
         const SPushConstantRange computePCRange = { .stageFlags = hlsl::ShaderStage::ESS_COMPUTE, .offset = 0, .size = sizeof(SBeautyPushConstants) };
         params.wavefrontLayout                  = device->createPipelineLayout({ &computePCRange, 1 }, params.sceneDSLayout, params.sensorDSLayout);
         if (checkNullObject(params.wavefrontLayout, "Wavefront Pipeline Layout"))
            return nullptr;
      }
   }

   // Wavefront Both compute stages (shading is fused into the extend raygen, shadow rays into NEE-sample): NEE-sample and emission per samplerSlot, resolve and the pool bookkeeping.
   {
      using sampler_e               = CSession::LightSampler;
      constexpr uint8_t SlotCount   = SCachedConstructionParams::SamplerSlotCount;
      constexpr uint8_t SampleOff   = 0;
      constexpr uint8_t ResolveOff  = SlotCount;
      constexpr uint8_t EmissionOff = ResolveOff + 1;
      constexpr uint8_t InitOff     = EmissionOff + SlotCount;
      constexpr uint8_t PrepOff     = InitOff + 1;
      constexpr uint8_t RegenOff    = PrepOff + 1;
      constexpr uint8_t TotalCount  = RegenOff + 1;
      constexpr uint8_t aliasOff    = uint8_t(sampler_e::Count);
      core::smart_refctd_ptr<asset::IShader> shaders[TotalCount] = {};
      shaders[SampleOff + uint8_t(sampler_e::OBB)]                     = loadPrecompiledShader<"wavefront_nee_sample_obb_tree_both">(_params.assMan, device, logger);
      shaders[SampleOff + uint8_t(sampler_e::TriUniform)]              = loadPrecompiledShader<"wavefront_nee_sample_tri_uniform_both">(_params.assMan, device, logger);
      shaders[SampleOff + uint8_t(sampler_e::TriArvo)]                 = loadPrecompiledShader<"wavefront_nee_sample_tri_arvo_both">(_params.assMan, device, logger);
      shaders[SampleOff + uint8_t(sampler_e::TriProjected)]            = loadPrecompiledShader<"wavefront_nee_sample_tri_projected_both">(_params.assMan, device, logger);
      shaders[SampleOff + aliasOff + uint8_t(sampler_e::OBB)]          = loadPrecompiledShader<"wavefront_nee_sample_obb_alias_both">(_params.assMan, device, logger);
      shaders[SampleOff + aliasOff + uint8_t(sampler_e::TriUniform)]   = loadPrecompiledShader<"wavefront_nee_sample_tri_uniform_alias_both">(_params.assMan, device, logger);
      shaders[SampleOff + aliasOff + uint8_t(sampler_e::TriArvo)]      = loadPrecompiledShader<"wavefront_nee_sample_tri_arvo_alias_both">(_params.assMan, device, logger);
      shaders[SampleOff + aliasOff + uint8_t(sampler_e::TriProjected)] = loadPrecompiledShader<"wavefront_nee_sample_tri_projected_alias_both">(_params.assMan, device, logger);
      shaders[ResolveOff]                                              = loadPrecompiledShader<"wavefront_resolve">(_params.assMan, device, logger);
      shaders[EmissionOff + uint8_t(sampler_e::OBB)]                     = loadPrecompiledShader<"wavefront_emission_obb_tree">(_params.assMan, device, logger);
      shaders[EmissionOff + uint8_t(sampler_e::TriUniform)]              = loadPrecompiledShader<"wavefront_emission_tri_uniform">(_params.assMan, device, logger);
      shaders[EmissionOff + uint8_t(sampler_e::TriArvo)]                 = loadPrecompiledShader<"wavefront_emission_tri_arvo">(_params.assMan, device, logger);
      shaders[EmissionOff + uint8_t(sampler_e::TriProjected)]            = loadPrecompiledShader<"wavefront_emission_tri_projected">(_params.assMan, device, logger);
      shaders[EmissionOff + aliasOff + uint8_t(sampler_e::OBB)]          = loadPrecompiledShader<"wavefront_emission_obb_alias">(_params.assMan, device, logger);
      shaders[EmissionOff + aliasOff + uint8_t(sampler_e::TriUniform)]   = loadPrecompiledShader<"wavefront_emission_tri_uniform_alias">(_params.assMan, device, logger);
      shaders[EmissionOff + aliasOff + uint8_t(sampler_e::TriArvo)]      = loadPrecompiledShader<"wavefront_emission_tri_arvo_alias">(_params.assMan, device, logger);
      shaders[EmissionOff + aliasOff + uint8_t(sampler_e::TriProjected)] = loadPrecompiledShader<"wavefront_emission_tri_projected_alias">(_params.assMan, device, logger);
      shaders[InitOff]                                                   = loadPrecompiledShader<"wavefront_init">(_params.assMan, device, logger);
      shaders[PrepOff]                                                   = loadPrecompiledShader<"wavefront_prep">(_params.assMan, device, logger);
      shaders[RegenOff]                                                  = loadPrecompiledShader<"wavefront_regen">(_params.assMan, device, logger);
      IGPUComputePipeline::SCreationParams computeParams[TotalCount] = {};
      for (uint8_t i = 0; i < TotalCount; i++)
      {
         if (!shaders[i])
         {
            logger.log("Failed to Load Wavefront Both Shader %d!", ILogger::ELL_ERROR, int(i));
            return nullptr;
         }
         computeParams[i].layout        = params.wavefrontLayout.get();
         computeParams[i].shader.shader = shaders[i].get();
         if (i < ResolveOff)
            computeParams[i].shader.entryPoint = "wavefrontNeeSampleMain";
         else if (i < EmissionOff)
            computeParams[i].shader.entryPoint = "wavefrontResolveMain";
         else if (i < InitOff)
            computeParams[i].shader.entryPoint = "wavefrontEmissionMain";
         else if (i < PrepOff)
            computeParams[i].shader.entryPoint = "wavefrontInitMain";
         else if (i < RegenOff)
            computeParams[i].shader.entryPoint = "wavefrontPrepMain";
         else
            computeParams[i].shader.entryPoint = "wavefrontRegenMain";
      }

      // one per call: VVL 1.4.357 checks a batch's atomics against the first pipeline's module only and crashes
      core::smart_refctd_ptr<IGPUComputePipeline> pipelines[TotalCount];
      for (uint8_t i = 0; i < TotalCount; i++)
      {
         if (!device->createComputePipelines(nullptr, { computeParams + i, 1 }, pipelines + i))
         {
            logger.log("Failed to create Wavefront Both Compute Pipeline %d!", ILogger::ELL_ERROR, int(i));
            return nullptr;
         }
      }
      for (uint8_t i = 0; i < SlotCount; i++)
      {
         params.wavefrontNeeSamplePipelines[i] = std::move(pipelines[SampleOff + i]);
         params.wavefrontEmissionPipelines[i]   = std::move(pipelines[EmissionOff + i]);
      }
      params.wavefrontResolvePipeline = std::move(pipelines[ResolveOff]);
      params.wavefrontInitPipeline    = std::move(pipelines[InitOff]);
      params.wavefrontPrepPipeline    = std::move(pipelines[PrepOff]);
      params.wavefrontRegenPipeline   = std::move(pipelines[RegenOff]);
   }

   // TODO: create the generic pipelines
   params.shaders[uint8_t(render_mode_e::Previs)] = loadPrecompiledShader<"pathtrace_previs">(_params.assMan, device, logger);
   params.shaders[uint8_t(render_mode_e::Beauty)] = loadPrecompiledShader<"pathtrace_beauty">(_params.assMan, device, logger);
   params.shaders[uint8_t(render_mode_e::Debug)]  = loadPrecompiledShader<"pathtrace_debug">(_params.assMan, device, logger);
   for (auto i = 0; i < params.shaders.size(); i++)
      if (!params.shaders[i])
      {
         logger.log("Failed to Load %s Shader!", ILogger::ELL_ERROR, system::to_string(static_cast<render_mode_e>(i)));
         return nullptr;
      }
   // the non-default Beauty variants as separate pipelines, indexed by CSession::BeautyVariant
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::NEEOnly_Alias)] = loadPrecompiledShader<"pathtrace_beauty_nee_only">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::BxDFOnly)]      = loadPrecompiledShader<"pathtrace_beauty_bxdf_only">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::Both_Tree)]     = loadPrecompiledShader<"pathtrace_beauty_tree">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::NEEOnly_Tree)]  = loadPrecompiledShader<"pathtrace_beauty_nee_only_tree">(_params.assMan, device, logger);
   // Single-triangle baseline variants (3 samplers x {Both, NEEOnly}); all select by tree descent.
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriUniform_Both)]      = loadPrecompiledShader<"pathtrace_beauty_tri_uniform">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriUniform_NEEOnly)]   = loadPrecompiledShader<"pathtrace_beauty_tri_uniform_nee_only">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriArvo_Both)]         = loadPrecompiledShader<"pathtrace_beauty_tri_arvo">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriArvo_NEEOnly)]      = loadPrecompiledShader<"pathtrace_beauty_tri_arvo_nee_only">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriProjected_Both)]    = loadPrecompiledShader<"pathtrace_beauty_tri_projected">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriProjected_NEEOnly)] = loadPrecompiledShader<"pathtrace_beauty_tri_projected_nee_only">(_params.assMan, device, logger);
   // Triangle + alias-table selection variants (the tree ones above are USE_ALIAS=0).
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriUniform_Alias_Both)]      = loadPrecompiledShader<"pathtrace_beauty_tri_uniform_alias">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriUniform_Alias_NEEOnly)]   = loadPrecompiledShader<"pathtrace_beauty_tri_uniform_alias_nee_only">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriArvo_Alias_Both)]         = loadPrecompiledShader<"pathtrace_beauty_tri_arvo_alias">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriArvo_Alias_NEEOnly)]      = loadPrecompiledShader<"pathtrace_beauty_tri_arvo_alias_nee_only">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriProjected_Alias_Both)]    = loadPrecompiledShader<"pathtrace_beauty_tri_projected_alias">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriProjected_Alias_NEEOnly)] = loadPrecompiledShader<"pathtrace_beauty_tri_projected_alias_nee_only">(_params.assMan, device, logger);
   // One per leaf granularity; the sampler lives in the wavefront NEE-sample pipeline instead.
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::Both_Wavefront)]       = loadPrecompiledShader<"wavefront_beauty_obb">(_params.assMan, device, logger);
   params.beautyVariantShaders[uint8_t(CSession::BeautyVariant::TriBoth_Wavefront)]    = loadPrecompiledShader<"wavefront_beauty_tri">(_params.assMan, device, logger);
   for (auto i = 0; i < params.beautyVariantShaders.size(); i++)
      if (!params.beautyVariantShaders[i])
      {
         logger.log("Failed to Load Beauty MIS-mode variant Shader %d!", ILogger::ELL_ERROR, int(i));
         return nullptr;
      }

   // command buffers
   for (uint8_t i = 0; i < SConstructorParams::FramesInFlight; i++)
   {
      auto pool = device->createCommandPool(params.graphicsQueue->getFamilyIndex(), IGPUCommandPool::CREATE_FLAGS::RESET_COMMAND_BUFFER_BIT);
      if (pool)
         pool->createCommandBuffers(IGPUCommandPool::BUFFER_LEVEL::PRIMARY, 1, params.commandBuffers + i, smart_refctd_ptr(params.logger.get()));
      if (checkNullObject(params.commandBuffers[i], "Graphics Command Buffer " + to_string(i)))
         return nullptr;
   }

   // upload quantized LDS sequence buffer
   {
      auto sequence            = sequenceFuture.get();
      params.sequenceHeader    = sequence->getHeader();
      auto* const seqBufferCPU = sequence->getBuffer();
      params.utilities
         ->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = params.graphicsQueue }, IGPUBuffer::SCreationParams { seqBufferCPU->getCreationParams() }, seqBufferCPU->getPointer())
         .move_into(params.sobolSequence);
      params.sobolSequence->setObjectDebugName("Low Discrepancy Sequence");
   }

   return core::smart_refctd_ptr<CRenderer>(new CRenderer(std::move(params)), core::dont_grab);
}

void CRenderer::setProbe(const hlsl::float32_t3& point, const hlsl::float32_t3& normal)
{
   m_probePoint  = point;
   m_probeNormal = normal;
   if (m_debugProbeMapped)
   {
      m_debugProbeMapped->shadingPoint = point;
      m_debugProbeMapped->normal       = normal;
   }
   // per-emitter backward pdfs at the probe, recomputed on the CPU
   if (m_probeDebugPdfsMapped && m_lightTreeForProbe && m_probeDebugPdfsCount > 0)
   {
      computePerEmitterBackwardPdfCPU(*m_lightTreeForProbe, point, normal, std::span<float>(m_probeDebugPdfsMapped, m_probeDebugPdfsCount));
      if (m_nodePdfsMapped && m_nodePdfsCount > 0)
         computeNodePdfsCPU(*m_lightTreeForProbe, point, normal, std::span<float>(m_nodePdfsMapped, m_nodePdfsCount));
      updateProbeDerived();
   }
}

void CRenderer::updateProbeDerived()
{
   m_probePdfSum = 0.f;
   if (m_probeDebugPdfsMapped && m_probeDebugPdfsCount > 0)
      for (uint32_t e = 0u; e < m_probeDebugPdfsCount; ++e)
         m_probePdfSum += m_probeDebugPdfsMapped[e];

   if (!m_debugProbeMapped)
      return;
   m_debugProbeMapped->pdfSum          = m_probePdfSum;
   m_debugProbeMapped->descentLeafHeap = m_lightTreeForProbe ? computeDeterministicDescentLeafCPU(*m_lightTreeForProbe, m_probePoint, m_probeNormal, 0.5f) : ~0u;
}

core::smart_refctd_ptr<CScene> CRenderer::createScene(CScene::SCreationParams&& _params)
{
   if (!_params)
      return nullptr;

   // drop the previous scene's probe state, refilled below only if this scene has emitters
   m_debugProbeMapped     = nullptr;
   m_probeDebugPdfsMapped = nullptr;
   m_probeDebugPdfsCount  = 0;
   m_nodePdfsMapped       = nullptr;
   m_nodePdfsCount        = 0;
   m_lightTreeForProbe    = nullptr;

   auto* const device    = getDevice();
   auto        converter = core::smart_refctd_ptr<CAssetConverter>(_params.converter);

   CScene::SConstructorParams params = { std::move(_params) };
   //	params.sceneBound = ;
   params.sensors  = std::move(_params.load.sensors);
   params.renderer = smart_refctd_ptr<CRenderer>(this);
   {
      auto pool = device->createDescriptorPoolForDSLayouts(IDescriptorPool::E_CREATE_FLAGS::ECF_UPDATE_AFTER_BIND_BIT, { &m_construction.sceneDSLayout.get(), 1 });
      auto ds   = pool->createDescriptorSet(smart_refctd_ptr(m_construction.sceneDSLayout));
      if (!ds)
      {
         m_creation.logger.log("Failed to create a scene - failed descriptor set allocation!", ILogger::ELL_ERROR);
         return nullptr;
      }
      params.sceneDS = make_smart_refctd_ptr<SubAllocatedDescriptorSet>(std::move(ds));
   }

   auto* const cpuScene = _params.load.scene.get();

   constexpr auto RenderModeCount = uint8_t(CSession::RenderMode::Count);
   // Beauty variant pipelines take extra SBT slots after the render modes, sharing the one converter pass below
   constexpr uint8_t BeautyVariantCount = uint8_t(CSession::BeautyVariant::Count);
   constexpr uint8_t SBTCount           = RenderModeCount + BeautyVariantCount;
   // create the pipelines
   {
      IGPURayTracingPipeline::SCreationParams creationParams[RenderModeCount] = {};
      using creation_flags_e                                                  = IGPURayTracingPipeline::SCreationParams::FLAGS;
      IGPURayTracingPipeline::SShaderSpecInfo missShaders[RenderModeCount]    = {};
      IGPURayTracingPipeline::SHitGroup       hitShaders[RenderModeCount]     = {};
      {
         for (uint8_t m = 0; m < RenderModeCount; m++)
         {
            const bool        isBeauty = m == uint8_t(CSession::RenderMode::Beauty);
            const auto* const shader   = m_construction.shaders[m].get();
            missShaders[m]             = { .shader = shader, .entryPoint = "miss" };
            hitShaders[m].closestHit   = { .shader = shader, .entryPoint = "closestHit" };
            // right now we don't do any procedular geometry
            core::bitflag<creation_flags_e> flags = creation_flags_e::NO_NULL_INTERSECTION_SHADERS;
            //flags |= creation_flags_e::SKIP_AABBS; this probably doesn't make anything faster since the `rayTraversalPrimitiveCulling` feature would need to be enabled
            // we always have a miss shader, or because of SER we never call it
            flags |= creation_flags_e::NO_NULL_MISS_SHADERS;
            if (isBeauty) // beauty doesn't call the closest hit shaders
               flags |= creation_flags_e::NO_NULL_CLOSEST_HIT_SHADERS;
            // we use `NO_NULL_ANY_HIT_SHADERS` to control opacity on a per-instance and per-geo level though, OPAQUE flags are only conservative culling

            // the bench report's pipeline stats need executable stats + IR capture
            const bool captureStats = device->getEnabledFeatures().pipelineExecutableInfo;
            if (captureStats)
            {
               flags |= creation_flags_e::CAPTURE_STATISTICS;
               flags |= creation_flags_e::CAPTURE_INTERNAL_REPRESENTATIONS;
            }
            if (m == 0)
               m_creation.logger.log("RT pipeline create: pipelineExecutableInfo=%s, CAPTURE flags=%s", ILogger::ELL_INFO, captureStats ? "ENABLED" : "DISABLED", captureStats ? "applied" : "skipped");

            const size_t beautyMisses = 0ull;
            const size_t beautyHits   = 0ull;
            creationParams[m]         = {
                       .layout       = m_construction.renderingLayouts[m].get(),
                       .shaderGroups = { .raygen = { .shader = shader, .entryPoint = "raygen" },
                          .misses                = { missShaders + m, isBeauty ? beautyMisses : 1ull },
                          .hits                  = { hitShaders + m, isBeauty ? beautyHits : 1ull },},
                          // raygen owns the loop and closest-hit/miss never trace, so one level suffices
                          .cached = { .flags = flags, .maxRecursionDepth = 1 } };
         }
      }
      if (!device->createRayTracingPipelines(nullptr, creationParams, params.pipelines))
      {
         m_creation.logger.log("Failed to create Path Tracing Pipelines", ILogger::ELL_ERROR);
         return nullptr;
      }

      // Beauty variants clone the Beauty creation params and only swap the shader in every group
      {
         constexpr uint8_t                       beautySlot                        = uint8_t(CSession::RenderMode::Beauty);
         IGPURayTracingPipeline::SCreationParams variantParams[BeautyVariantCount] = {};
         IGPURayTracingPipeline::SShaderSpecInfo variantMiss[BeautyVariantCount]   = {};
         IGPURayTracingPipeline::SHitGroup       variantHit[BeautyVariantCount]    = {};
         for (uint8_t k = 0; k < BeautyVariantCount; k++)
         {
            const auto* const shader             = m_construction.beautyVariantShaders[k].get();
            variantMiss[k]                       = { .shader = shader, .entryPoint = "miss" };
            variantHit[k].closestHit             = { .shader = shader, .entryPoint = "closestHit" };
            variantParams[k]                     = creationParams[beautySlot];
            variantParams[k].shaderGroups.raygen = { .shader = shader, .entryPoint = "raygen" };
            variantParams[k].shaderGroups.misses = { variantMiss + k, creationParams[beautySlot].shaderGroups.misses.size() };
            variantParams[k].shaderGroups.hits   = { variantHit + k, creationParams[beautySlot].shaderGroups.hits.size() };
         }
         if (!device->createRayTracingPipelines(nullptr, variantParams, params.beautyVariantPipelines))
         {
            m_creation.logger.log("Failed to create Beauty MIS-mode variant Pipelines", ILogger::ELL_ERROR);
            return nullptr;
         }
      }
   }

   // TODO: make this configurable
   constexpr bool movableInstances = false;

   smart_refctd_ptr<IGPUBuffer>                                    ubo;
   core::vector<asset_cached_t<ICPUTopLevelAccelerationStructure>> TLASes;
   // outlives the TLAS build, the emitter table upload reads its per-leaf radiance
   core::vector<SLightTreeLeaf> emitterLeaves;
   // instancedGeometryID -> emitterID aux map; filled by selectRandInstancesAsEmitterLeaves, uploaded as a buffer below.
   core::vector<uint32_t> instancedGeoToEmitter;
   // Both empty in PerTriangle mode.
   core::vector<SEmitterInstanceRef> emitterInstanceRefs;
   core::vector<SEmitterOBB>         emitterOBBRecords;
   core::vector<SEmitterRayQuery>    emitterRayQueryRecords;
   {
      // construct the TLASes
      core::vector<smart_refctd_ptr<ICPUTopLevelAccelerationStructure>> tmpTLASes;
      // main TLAS
      {
         using tlas_build_f           = ICPUTopLevelAccelerationStructure::BUILD_FLAGS;
         constexpr auto baseTLASFlags = tlas_build_f::PREFER_FAST_TRACE_BIT | tlas_build_f::ALLOW_COMPACTION_BIT;

         auto& main = tmpTLASes.emplace_back();
         main       = make_smart_refctd_ptr<ICPUTopLevelAccelerationStructure>();
         {
            auto& cpuInstances = cpuScene->getInstances();
            // need to convert weird topologies to lists
            for (auto i = 0u; i < cpuInstances.size(); i++)
               if (const auto* const targets = cpuInstances.getMorphTargets()[i].get(); targets)
                  for (auto& target : targets->getTargets())
                  {
                     auto* const collection = target.geoCollection.get();
                     for (auto& ref : *collection->getGeometries())
                     {
                        const auto* geo = ref.geometry.get();
                        if (geo->getPrimitiveType() != IGeometryBase::EPrimitiveType::Polygon)
                           continue;
                        ref.geometry = CPolygonGeometryManipulator::createTriangleListIndexing(static_cast<const ICPUPolygonGeometry*>(geo));
                     }
                  }
            ICPUScene::CDefaultTLASExporter exporter(cpuInstances);
            auto                            exported = exporter();
            if (!exported)
            {
               m_creation.logger.log("Failed to convert TLAS instances!", ILogger::ELL_ERROR);
               return nullptr;
            }
            if (!exported.allInstancesValid)
               m_creation.logger.log("Some instances in the scene are invisible!", ILogger::ELL_ERROR);
            {
               const size_t loadedInstances = exported.instances->size();
               exported.instances = replicateSceneInstances(exported.instances,
                  exporter.m_blasCache,
                  NBL_SCENE_REPLICAS,
                  NBL_SCENE_REPLICA_MODE == 1,
                  NBL_SCENE_REPLICA_SPREAD,
                  0x5ce7e000u,
                  { _params.load.instanceEmitterRadiance.data(), _params.load.instanceEmitterRadiance.size() });
               if (exported.instances->size() != loadedInstances)
                  m_creation.logger.log("Scene replicas: %u (mode %u), %zu -> %zu TLAS instances", ILogger::ELL_INFO, uint32_t(NBL_SCENE_REPLICAS), uint32_t(NBL_SCENE_REPLICA_MODE), loadedInstances, exported.instances->size());
            }
            for (auto& pair : exporter.m_blasCache)
            {
               using blas_build_f = ICPUBottomLevelAccelerationStructure::BUILD_FLAGS;
               auto flags         = pair.second->getBuildFlags();
               flags |= blas_build_f::ALLOW_DATA_ACCESS;
               pair.second->setBuildFlags(flags);
            }
            for (auto& instance : *exported.instances)
            {
               // TODO: for now, we need material compiler and knowing how we'll orgarnise our SBT
               instance.getBase().instanceShaderBindingTableRecordOffset = 0;
            }
            {
               // Fixed seed -> deterministic emitter membership per (scene, density) across runs.
               constexpr uint32_t           EmitterRngSeed = 0xb4017ee5u;
               SEmitterSelectionDiagnostics diag;
               emitterLeaves    = selectRandInstancesAsEmitterLeaves({ exported.instances->data(), exported.instances->size() },
                  exporter.m_blasCache,
                  m_emitterDensity,
                  EmitterRngSeed,
                  instancedGeoToEmitter,
                  m_leafMode,
                  &diag,
                  &emitterInstanceRefs,
                  &emitterOBBRecords,
                  { _params.load.instanceEmitterRadiance.data(), _params.load.instanceEmitterRadiance.size() },
                  m_isolateEmitterAtProbe ? &m_probePoint : nullptr);
               params.lightTree = buildLightTreeCPU(emitterLeaves, m_leafMode);
               // follow the build's leaf-array renumbering, PerTriangle remaps through pTriToEmitter instead
               if (m_leafMode != ELightLeafMode::PerTriangle)
               {
                  const auto& remap = params.lightTree.emitterRemap;
                  for (auto& v : instancedGeoToEmitter)
                     if (v != NonEmitterCustomIndex)
                        v = remap[v];
                  core::vector<SEmitterInstanceRef> refs(emitterInstanceRefs.size());
                  core::vector<SEmitterOBB>         obbs(emitterOBBRecords.size());
                  for (uint32_t old = 0u; old < remap.size(); ++old)
                  {
                     refs[remap[old]] = std::move(emitterInstanceRefs[old]);
                     obbs[remap[old]] = emitterOBBRecords[old];
                  }
                  emitterInstanceRefs = std::move(refs);
                  emitterOBBRecords   = std::move(obbs);
               }
               m_creation.logger.log("Light tree: %u emitters of %u instances; %zu nodes (padded to %u leaves)"
                                     " [eligible=%u, skipped: nonStatic=%u noColl=%u emptyAABB=%u; pickedRng=%u forced=%u]",
                  ILogger::ELL_INFO,
                  uint32_t(emitterLeaves.size()),
                  diag.instancesTotal,
                  params.lightTree.nodes.size(),
                  params.lightTree.numLeavesPadded,
                  diag.eligible,
                  diag.skippedNonStatic,
                  diag.skippedNoCollection,
                  diag.skippedEmptyAABB,
                  diag.pickedByRng,
                  diag.forcedPick);
               // a large p95/median or leaves near the scene extent mean emitter AABBs include non-emissive geometry
               m_creation.logger.log("Light tree leaf bbox stats: maxExtent[min=%g med=%g p95=%g max=%g; sceneMax=%g]  surfaceArea[min=%g med=%g p95=%g max=%g]",
                  ILogger::ELL_INFO,
                  diag.leafBboxMaxExtentMin,
                  diag.leafBboxMaxExtentMedian,
                  diag.leafBboxMaxExtentP95,
                  diag.leafBboxMaxExtentMax,
                  diag.sceneOverallMaxExtent,
                  diag.leafSurfaceAreaMin,
                  diag.leafSurfaceAreaMedian,
                  diag.leafSurfaceAreaP95,
                  diag.leafSurfaceAreaMax);
            }
            main->setInstances(std::move(exported.instances));
         }
         // de-instancing and welding BLASes
         {
            // TODO: de-instancing step, need AS memory budget and a heuristic of which instances to eliminate (out of the ones we don't want to be movable)
            // probably need OOBs of Geometry Collections, best heuristic would be "total surface of all intersections with other instances" divided by build memory.
            // In the meantime can do own OBB/AABB surface area divded by build size.
            // NOTE: can only "weld" BLASes which have the same build flags
         }
         {
            auto flags = baseTLASFlags;
            if (movableInstances)
               flags |= tlas_build_f::ALLOW_UPDATE_BIT;
            main->setBuildFlags(flags);
         }

         // One identity-transform TLAS per unique emitter BLAS, at gTLASes slots 1+ (slot 0 is the scene).
         if (m_leafMode != ELightLeafMode::PerTriangle && !emitterInstanceRefs.empty())
         {
            core::unordered_map<const ICPUBottomLevelAccelerationStructure*, uint32_t> blasToSlot;
            emitterRayQueryRecords.resize(emitterInstanceRefs.size());
            // world->model = inverse(model->world affine): linear^-1, then -linear^-1 * translation.
            const auto fillWorldToModel = [](const nbl::hlsl::float32_t3x4& M, SEmitterRayQuery& rec)
            {
               const float a = M[0][0], b = M[0][1], c = M[0][2], d = M[1][0], e = M[1][1], f = M[1][2], g = M[2][0], h = M[2][1], i = M[2][2];
               const float det    = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
               const float invDet = det != 0.f ? 1.f / det : 0.f;
               const float i00 = (e * i - f * h) * invDet, i01 = (c * h - b * i) * invDet, i02 = (b * f - c * e) * invDet;
               const float i10 = (f * g - d * i) * invDet, i11 = (a * i - c * g) * invDet, i12 = (c * d - a * f) * invDet;
               const float i20 = (d * h - e * g) * invDet, i21 = (b * g - a * h) * invDet, i22 = (a * e - b * d) * invDet;
               const float tx = M[0][3], ty = M[1][3], tz = M[2][3];
               rec.worldToModelRow0 = nbl::hlsl::float32_t4(i00, i01, i02, -(i00 * tx + i01 * ty + i02 * tz));
               rec.worldToModelRow1 = nbl::hlsl::float32_t4(i10, i11, i12, -(i10 * tx + i11 * ty + i12 * tz));
               rec.worldToModelRow2 = nbl::hlsl::float32_t4(i20, i21, i22, -(i20 * tx + i21 * ty + i22 * tz));
            };
            uint32_t fillsBoxCount = 0u;
            for (uint32_t emitterID = 0u; emitterID < emitterInstanceRefs.size(); ++emitterID)
            {
               const auto& ref  = emitterInstanceRefs[emitterID];
               const auto  prev = blasToSlot.find(ref.blas.get());
               uint32_t    slot;
               if (prev != blasToSlot.end())
                  slot = prev->second;
               else
               {
                  slot = uint32_t(tmpTLASes.size());
                  blasToSlot.emplace(ref.blas.get(), slot);
                  auto                                              insts = make_refctd_dynamic_array<smart_refctd_dynamic_array<ICPUTopLevelAccelerationStructure::PolymorphicInstance>>(1u);
                  ICPUTopLevelAccelerationStructure::StaticInstance inst;
                  inst.base.blas                                   = ref.blas;
                  inst.base.flags                                  = static_cast<uint32_t>(IGPUTopLevelAccelerationStructure::INSTANCE_FLAGS::TRIANGLE_FACING_CULL_DISABLE_BIT);
                  inst.base.instanceCustomIndex                    = 0u;
                  inst.base.instanceShaderBindingTableRecordOffset = 0u;
                  inst.base.mask                                   = 0xFFu;
                  inst.transform                                   = nbl::hlsl::float32_t3x4(1.f); // identity: geometry stays in model space
                  (*insts)[0].instance                             = inst;
                  auto& geoTLAS                                    = tmpTLASes.emplace_back();
                  geoTLAS                                          = make_smart_refctd_ptr<ICPUTopLevelAccelerationStructure>();
                  geoTLAS->setInstances(std::move(insts));
                  geoTLAS->setBuildFlags(baseTLASFlags);
               }
               fillWorldToModel(ref.transform, emitterRayQueryRecords[emitterID]);
               emitterRayQueryRecords[emitterID].tlasSlot = slot;
               emitterRayQueryRecords[emitterID].fillsBox = ref.fillsOBB ? 1u : 0u;
               emitterRayQueryRecords[emitterID]._pad[0] = emitterRayQueryRecords[emitterID]._pad[1] = 0u;
               fillsBoxCount += ref.fillsOBB ? 1u : 0u;
            }
            m_creation.logger.log("OBB two-ray NEE: %u emitters over %zu per-geometry TLASes (slots 1..%zu), %u of them fill their box (no ray 1)",
               ILogger::ELL_INFO, uint32_t(emitterInstanceRefs.size()), blasToSlot.size(), blasToSlot.size(), fillsBoxCount);
         }
      }

      struct Buffers final
      {
         using render_mode_e = CSession::RenderMode;
         // [ubo, sbts[real modes + beauty variants]], the variant SBTs ride the same converter pass.
         inline operator std::span<const ICPUBuffer* const>() const { return { &ubo.get(), 1 + SBTCount }; }

         smart_refctd_ptr<ICPUBuffer> ubo;
         smart_refctd_ptr<ICPUBuffer> sbts[SBTCount];
      } tmpBuffers;
      //
      using buffer_usage_e             = IGPUBuffer::E_USAGE_FLAGS;
      constexpr auto BasicBufferUsages = buffer_usage_e::EUF_SHADER_DEVICE_ADDRESS_BIT;
      // Upload the light tree before filling the UBO, since the UBO carries the buffer's BDA.
      if (!params.lightTree.wideNodes.empty())
      {
         static_assert(sizeof(SLightTreeWideNode) == 16 + 16 * SLightTreeWideNode::ChildTaps);
         IGPUBuffer::SCreationParams nodeBufferCreationParams = {};
         nodeBufferCreationParams.size                        = sizeof(SLightTreeWideNode) * params.lightTree.wideNodes.size();
         nodeBufferCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(nodeBufferCreationParams), params.lightTree.wideNodes.data())
            .move_into(params.lightTreeNodes);
         if (params.lightTreeNodes)
            params.lightTreeNodes->setObjectDebugName("Light Tree Wide Nodes");
      }
      // the emitter table, indexed by emitterID
      if (!emitterLeaves.empty())
      {
         static_assert(sizeof(SEmitterGPU) == 48);
         core::vector<SEmitterGPU> gpuEmitters(emitterLeaves.size());
         for (uint32_t sel = 0u; sel < emitterLeaves.size(); ++sel)
         {
            const auto& leaf = emitterLeaves[sel];
            assert(leaf.emitterID < gpuEmitters.size());
            SEmitterGPU& e = gpuEmitters[leaf.emitterID];
            e.radiance     = leaf.radiance;
            // resolveHitKey() of a hit on it: the emitter ID (OBB) or the selection-order triangle index (PerTriangle)
            e.hitKey  = (m_leafMode == ELightLeafMode::PerTriangle) ? sel : leaf.emitterID;
            e.bboxMin = leaf.worldAABB.minVx;
            e.bboxMax = leaf.worldAABB.maxVx;
            e._pad    = nbl::hlsl::float32_t2(0.f, 0.f);
         }
         IGPUBuffer::SCreationParams emitterBufferCreationParams = {};
         emitterBufferCreationParams.size                        = sizeof(SEmitterGPU) * gpuEmitters.size();
         emitterBufferCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(emitterBufferCreationParams), gpuEmitters.data())
            .move_into(params.emitters);
         if (params.emitters)
            params.emitters->setObjectDebugName("Emitter Table");
      }
      // OBB two-ray NEE: per-emitter ray-query records (world->model inverse + per-geometry TLAS slot).
      if (!emitterRayQueryRecords.empty())
      {
         static_assert(sizeof(SEmitterRayQuery) == 64);
         IGPUBuffer::SCreationParams rayQueryBufferCreationParams = {};
         rayQueryBufferCreationParams.size                        = sizeof(SEmitterRayQuery) * emitterRayQueryRecords.size();
         rayQueryBufferCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(rayQueryBufferCreationParams), emitterRayQueryRecords.data())
            .move_into(params.emitterRayQuery);
         if (params.emitterRayQuery)
            params.emitterRayQuery->setObjectDebugName("Emitter Ray-Query Records");
      }
      // OBB-silhouette NEE: per-emitter tight world OBB for the silhouette build.
      if (!emitterOBBRecords.empty())
      {
         static_assert(sizeof(SEmitterOBB) == 48);
         IGPUBuffer::SCreationParams obbBufferCreationParams = {};
         obbBufferCreationParams.size                        = sizeof(SEmitterOBB) * emitterOBBRecords.size();
         obbBufferCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(obbBufferCreationParams), emitterOBBRecords.data())
            .move_into(params.emitterOBB);
         if (params.emitterOBB)
            params.emitterOBB->setObjectDebugName("Emitter OBB Records");
      }
      // Kept out of SEmitterGPU so the OBB record stays 48 B (fair A/B).
      if (m_leafMode == ELightLeafMode::PerTriangle && !emitterLeaves.empty())
      {
         core::vector<nbl::hlsl::float32_t3> triVerts(emitterLeaves.size() * 3u);
         for (const auto& leaf : emitterLeaves)
         {
            assert(leaf.emitterID < emitterLeaves.size());
            triVerts[leaf.emitterID * 3u + 0u] = leaf.v0;
            triVerts[leaf.emitterID * 3u + 1u] = leaf.v1;
            triVerts[leaf.emitterID * 3u + 2u] = leaf.v2;
         }
         IGPUBuffer::SCreationParams triVertsParams = {};
         triVertsParams.size                        = sizeof(nbl::hlsl::float32_t3) * triVerts.size();
         triVertsParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(triVertsParams), triVerts.data())
            .move_into(params.emitterTriVerts);
         if (params.emitterTriVerts)
            params.emitterTriVerts->setObjectDebugName("Emitter Triangle Verts");
      }
      // PerTriangle: hits resolve to a selection-order triangle index; this maps it to the emitter ID.
      if (m_leafMode == ELightLeafMode::PerTriangle && !params.lightTree.emitterRemap.empty())
      {
         IGPUBuffer::SCreationParams remapCreationParams = {};
         remapCreationParams.size                        = sizeof(uint32_t) * params.lightTree.emitterRemap.size();
         remapCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities
            ->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(remapCreationParams), params.lightTree.emitterRemap.data())
            .move_into(params.triToEmitter);
         if (params.triToEmitter)
            params.triToEmitter->setObjectDebugName("Triangle to Emitter");
      }
      // Upload the instancedGeometryID -> emitterID aux map (hit-side emitter resolution).
      if (!instancedGeoToEmitter.empty())
      {
         IGPUBuffer::SCreationParams auxCreationParams = {};
         auxCreationParams.size                        = sizeof(uint32_t) * instancedGeoToEmitter.size();
         auxCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(auxCreationParams), instancedGeoToEmitter.data())
            .move_into(params.instancedGeometryToEmitter);
         if (params.instancedGeometryToEmitter)
            params.instancedGeometryToEmitter->setObjectDebugName("InstancedGeometry to Emitter");
      }
      // Upload alias-table buffers (power-only global emitter sampler).
      if (params.lightTree.aliasTableSize > 0)
      {
         IGPUBuffer::SCreationParams aliasEntriesParams = {};
         aliasEntriesParams.size                        = sizeof(uint32_t) * params.lightTree.aliasEntries.size();
         aliasEntriesParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(aliasEntriesParams), params.lightTree.aliasEntries.data())
            .move_into(params.aliasEntries);
         if (params.aliasEntries)
            params.aliasEntries->setObjectDebugName("Alias Entries");

         IGPUBuffer::SCreationParams aliasPdfParams = {};
         aliasPdfParams.size                        = sizeof(float) * params.lightTree.aliasPdf.size();
         aliasPdfParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(aliasPdfParams), params.lightTree.aliasPdf.data())
            .move_into(params.aliasPdf);
         if (params.aliasPdf)
            params.aliasPdf->setObjectDebugName("Alias PDF");
      }
      // per-internal-node alias tables, one SSubtreeAliasEntry per (internal depth, padded leaf)
      if (!params.lightTree.subtreeAliasEntries.empty())
      {
         IGPUBuffer::SCreationParams subtreeParams = {};
         subtreeParams.size                        = sizeof(SSubtreeAliasEntry) * params.lightTree.subtreeAliasEntries.size();
         subtreeParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(subtreeParams), params.lightTree.subtreeAliasEntries.data()).move_into(params.subtreeAlias);
         if (params.subtreeAlias)
            params.subtreeAlias->setObjectDebugName("Subtree Alias");
      }
      // Per-emitter quantization quality (float per emitter; debug viz only).
      if (!params.lightTree.quantQuality.empty())
      {
         IGPUBuffer::SCreationParams quantQualityParams = {};
         quantQualityParams.size                        = sizeof(float) * params.lightTree.quantQuality.size();
         quantQualityParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT | buffer_usage_e::EUF_TRANSFER_DST_BIT;
         m_creation.utilities->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo { .queue = m_creation.graphicsQueue }, std::move(quantQualityParams), params.lightTree.quantQuality.data())
            .move_into(params.quantQuality);
         if (params.quantQuality)
            params.quantQuality->setObjectDebugName("Quantization Quality");
      }
      // host-coherent SDebugProbe, setProbe() writes reach the GPU next frame without a barrier
      {
         IGPUBuffer::SCreationParams probeCreationParams = {};
         probeCreationParams.size                        = sizeof(SDebugProbe);
         probeCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT;
         auto probeBuf                                   = device->createBuffer(std::move(probeCreationParams));
         if (probeBuf)
         {
            auto reqs = probeBuf->getMemoryReqs();
            reqs.memoryTypeBits &= device->getPhysicalDevice()->getDirectVRAMAccessMemoryTypeBits();
            auto alloc = device->allocate(reqs, { probeBuf.get(), IDeviceMemoryAllocation::EMAF_DEVICE_ADDRESS_BIT });
            if (alloc.memory)
            {
               alloc.memory->map({ .offset = 0, .length = reqs.size });
               m_debugProbeMapped                  = static_cast<SDebugProbe*>(alloc.memory->getMappedPointer());
               m_debugProbeMapped->shadingPoint    = m_probePoint;
               m_debugProbeMapped->pdfSum          = 0.f;
               m_debugProbeMapped->normal          = m_probeNormal;
               m_debugProbeMapped->descentLeafHeap = ~0u;
               std::fill(std::begin(m_debugProbeMapped->neeStats), std::end(m_debugProbeMapped->neeStats), 0u);
               m_debugProbeMapped->neeVarianceCount = 0u;
               std::fill(std::begin(m_debugProbeMapped->neeSum), std::end(m_debugProbeMapped->neeSum), 0.f);
               std::fill(std::begin(m_debugProbeMapped->neeSumSq), std::end(m_debugProbeMapped->neeSumSq), 0.f);
               params.debugProbe = std::move(probeBuf);
               if (params.debugProbe)
                  params.debugProbe->setObjectDebugName("Debug Probe");
            }
         }
      }
      // host-coherent per-emitter backward pdfs at the probe, recomputed by setProbe()
      const uint32_t numEmittersActual = params.lightTree.numLeavesActual;
      if (numEmittersActual > 0)
      {
         IGPUBuffer::SCreationParams pdfsCreationParams = {};
         pdfsCreationParams.size                        = sizeof(float) * numEmittersActual;
         pdfsCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT;
         auto pdfsBuf                                   = device->createBuffer(std::move(pdfsCreationParams));
         if (pdfsBuf)
         {
            auto reqs = pdfsBuf->getMemoryReqs();
            reqs.memoryTypeBits &= device->getPhysicalDevice()->getDirectVRAMAccessMemoryTypeBits();
            auto alloc = device->allocate(reqs, { pdfsBuf.get(), IDeviceMemoryAllocation::EMAF_DEVICE_ADDRESS_BIT });
            if (alloc.memory)
            {
               alloc.memory->map({ .offset = 0, .length = reqs.size });
               m_probeDebugPdfsMapped = static_cast<float*>(alloc.memory->getMappedPointer());
               m_probeDebugPdfsCount  = numEmittersActual;
               m_lightTreeForProbe    = &params.lightTree;
               // filled now so the first frame is already correct
               computePerEmitterBackwardPdfCPU(params.lightTree, m_probePoint, m_probeNormal, std::span<float>(m_probeDebugPdfsMapped, m_probeDebugPdfsCount));
               updateProbeDerived();
               params.probeDebugPdfs = std::move(pdfsBuf);
               if (params.probeDebugPdfs)
                  params.probeDebugPdfs->setObjectDebugName("Per-Emitter Probe PDFs");
            }
         }
      }
      // host-coherent per-heap-node cumulative descent pdf at the probe, the debug viz tints clusters by it
      const uint32_t numTreeNodes = uint32_t(params.lightTree.nodes.size());
      if (numTreeNodes > 0)
      {
         IGPUBuffer::SCreationParams nodePdfsCreationParams = {};
         nodePdfsCreationParams.size                        = sizeof(float) * numTreeNodes;
         nodePdfsCreationParams.usage                       = BasicBufferUsages | buffer_usage_e::EUF_STORAGE_BUFFER_BIT;
         auto nodePdfsBuf                                   = device->createBuffer(std::move(nodePdfsCreationParams));
         if (nodePdfsBuf)
         {
            auto reqs = nodePdfsBuf->getMemoryReqs();
            reqs.memoryTypeBits &= device->getPhysicalDevice()->getDirectVRAMAccessMemoryTypeBits();
            auto alloc = device->allocate(reqs, { nodePdfsBuf.get(), IDeviceMemoryAllocation::EMAF_DEVICE_ADDRESS_BIT });
            if (alloc.memory)
            {
               alloc.memory->map({ .offset = 0, .length = reqs.size });
               m_nodePdfsMapped = static_cast<float*>(alloc.memory->getMappedPointer());
               m_nodePdfsCount  = numTreeNodes;
               computeNodePdfsCPU(params.lightTree, m_probePoint, m_probeNormal, std::span<float>(m_nodePdfsMapped, m_nodePdfsCount));
               params.nodePdfs = std::move(nodePdfsBuf);
               if (params.nodePdfs)
                  params.nodePdfs->setObjectDebugName("Per-Node Probe PDFs");
            }
         }
      }
      {
         tmpBuffers.ubo                    = ICPUBuffer::create({ { .size = sizeof(SSceneUniforms), .usage = BasicBufferUsages | buffer_usage_e::EUF_UNIFORM_BUFFER_BIT }, nullptr });
         auto& uniforms                    = *reinterpret_cast<SSceneUniforms*>(tmpBuffers.ubo->getPointer());
         uniforms.init                     = {};
         uniforms.init.pSampleSequence     = m_construction.sobolSequence->getDeviceAddress();
         uniforms.init.sequenceSamplesLog2 = m_construction.sequenceHeader.maxSamplesLog2;
         // TODO: Some Constant to Tell us how many dimensions each path vertex consumes
         uniforms.init.lastSequencePathDepth       = m_construction.getSequenceMaxPathDepth();
         uniforms.init.pLightTreeNodes             = params.lightTreeNodes ? params.lightTreeNodes->getDeviceAddress() : 0;
         uniforms.init.pEmitters                   = params.emitters ? params.emitters->getDeviceAddress() : 0;
         uniforms.init.pEmitterTriVerts            = params.emitterTriVerts ? params.emitterTriVerts->getDeviceAddress() : 0;
         uniforms.init.pEmitterRayQuery            = params.emitterRayQuery ? params.emitterRayQuery->getDeviceAddress() : 0;
         uniforms.init.pEmitterOBB                 = params.emitterOBB ? params.emitterOBB->getDeviceAddress() : 0;
         uniforms.init.pTriToEmitter               = params.triToEmitter ? params.triToEmitter->getDeviceAddress() : 0;
         uniforms.init.pInstancedGeometryToEmitter = params.instancedGeometryToEmitter ? params.instancedGeometryToEmitter->getDeviceAddress() : 0;
         uniforms.init.pAliasEntries               = params.aliasEntries ? params.aliasEntries->getDeviceAddress() : 0;
         uniforms.init.pAliasPdf                   = params.aliasPdf ? params.aliasPdf->getDeviceAddress() : 0;
         uniforms.init.aliasTableSize              = params.lightTree.aliasTableSize;
         uniforms.init.pSubtreeAlias               = params.subtreeAlias ? params.subtreeAlias->getDeviceAddress() : 0;
         uniforms.init.pDebugProbe                 = params.debugProbe ? params.debugProbe->getDeviceAddress() : 0;
         uniforms.init.pProbeDebugPdfs             = params.probeDebugPdfs ? params.probeDebugPdfs->getDeviceAddress() : 0;
         uniforms.init.pNodePdfs                   = params.nodePdfs ? params.nodePdfs->getDeviceAddress() : 0;
         uniforms.init.pQuantQuality               = params.quantQuality ? params.quantQuality->getDeviceAddress() : 0;
         uniforms.init.lightTreeFirstLeafIndex     = params.lightTree.firstLeafIndex;
         uniforms.init.numEmitters                 = params.lightTree.numLeavesActual;
         tmpBuffers.ubo->setContentHash(tmpBuffers.ubo->computeContentHash());
      }
      // SBT
      const auto& limits = device->getPhysicalDevice()->getLimits();
      assert(limits.shaderGroupBaseAlignment >= limits.shaderGroupHandleAlignment);
      constexpr auto HandleSize        = SPhysicalDeviceLimits::ShaderGroupHandleSize;
      const auto     handleSizeAligned = nbl::core::alignUp(HandleSize, limits.shaderGroupHandleAlignment);
      for (uint8_t i = 0; i < SBTCount; i++)
      {
         // render modes first, then the Beauty variants, all in one converter pass
         auto* const pipeline        = (i < RenderModeCount) ? params.pipelines[i].get() : params.beautyVariantPipelines[i - RenderModeCount].get();
         const auto  hitHandles      = pipeline->getHitHandles();
         const auto  missHandles     = pipeline->getMissHandles();
         const auto  callableHandles = pipeline->getCallableHandles();
         //
         {
            class CVectorBacked final : public core::refctd_memory_resource
            {
            public:
               inline CVectorBacked(const size_t reservation) { storage.reserve(reservation * HandleSize); }

               inline void* allocate(size_t bytes, size_t alignment) override
               {
                  assert(bytes == storage.size());
                  return storage.data();
               }
               inline void deallocate(void* p, size_t bytes, size_t alignment) override { storage = {}; }

               core::vector<uint8_t> storage;
            };
            auto memRsc = core::make_smart_refctd_ptr<CVectorBacked>(hitHandles.size() + missHandles.size() + callableHandles.size() + 1);
            {
               core::LinearAddressAllocatorST<uint32_t> allocator(nullptr, 0, 0, limits.shaderGroupBaseAlignment, 0x7fff0000u);
               // Without SER, the arrays for Miss and Closest Hit cannot be null, unless you can guarantee a Ray will never hit geometry or miss
               auto copyShaderHandles = [&](const std::span<const IGPURayTracingPipeline::SShaderGroupHandle> handles, const size_t minCount = 1) -> SBufferRange<const IGPUBuffer>
               {
                  SBufferRange<const IGPUBuffer> range = { .size = hlsl::max(handles.size(), minCount) * handleSizeAligned };
                  range.offset                         = allocator.alloc_addr(range.size, limits.shaderGroupBaseAlignment);
                  memRsc->storage.resize(core::alignUp(allocator.get_allocated_size(), limits.shaderGroupBaseAlignment));
                  uint8_t* out = memRsc->storage.data() + range.offset;
                  for (const auto& handle : handles)
                  {
                     memcpy(out, &handle, HandleSize);
                     out += handleSizeAligned;
                  }
                  for (auto i = minCount; i < handles.size(); i++)
                  {
                     memset(out, 0, HandleSize);
                     out += handleSizeAligned;
                  }
                  return range;
               };
               auto& sbt      = (i < RenderModeCount) ? params.sbts[i] : params.beautyVariantSbts[i - RenderModeCount];
               sbt.raygen     = copyShaderHandles({ &pipeline->getRaygen(), 1 });
               sbt.miss.range = copyShaderHandles(pipeline->getMissHandles());
               // TODO: the material compiler with an RT pipeline backend should give 3 or 4 hitgroups depending on opacity and other funny things
               // problem is that due to how TLAS instances and their Geometries call into hitgroups, we need to spam duplicates around the SBT
               // also de-dup stuff that has the same hash (array of hitgroups) so two instances can happily point at the same material
               sbt.hit.range = copyShaderHandles(pipeline->getHitHandles());
               // TODO: material compiler will give us callables and we need to turn those into materials
               sbt.callable.range = copyShaderHandles(pipeline->getCallableHandles(), 0);
               // TODO: futhermore different rays (NEE vs BxDF) should use different SBTs using big offsets so it becomes a really funny mess
               sbt.miss.stride = sbt.hit.stride = sbt.callable.stride = handleSizeAligned;
            }
            auto& sbtBuff = tmpBuffers.sbts[i];
            sbtBuff       = ICPUBuffer::create({ { .size = memRsc->storage.size(), .usage = BasicBufferUsages | buffer_usage_e::EUF_SHADER_BINDING_TABLE_BIT },
                                                  /*.data = */ memRsc->storage.data(),
                                                  /*.memoryResource = */ memRsc },
               core::adopt_memory);
            sbtBuff->setContentHash(sbtBuff->computeContentHash());
         }
      }

      // new cache if none provided
      if (!converter)
         converter = CAssetConverter::create({ .device = device, .optimizer = {} });

      // customized setup
      struct MyInputs : CAssetConverter::SInputs
      {
         // For the GPU Buffers to be directly writeable and so that we don't need a Transfer Queue submit at all
         inline uint32_t constrainMemoryTypeBits(const size_t groupCopyID, const IAsset* canonicalAsset, const blake3_hash_t& contentHash, const IDeviceMemoryBacked* memoryBacked) const override
         {
            assert(memoryBacked);
            return memoryBacked->getObjectType() != IDeviceMemoryBacked::EOT_BUFFER ? (~0u) : rebarMemoryTypes;
         }

         uint32_t rebarMemoryTypes;
      } inputs                = {};
      inputs.logger           = m_creation.logger.get().get();
      inputs.rebarMemoryTypes = device->getPhysicalDevice()->getDirectVRAMAccessMemoryTypeBits();
      // the allocator needs to be overriden to hand out memory ranges which have already been mapped so that the ReBAR fast-path can kick in
      // (multiple buffers can be bound to same memory, but memory can only be mapped once at one place, so Asset Converter can't do it)
      struct MyAllocator final : public IDeviceMemoryAllocator
      {
         ILogicalDevice* getDeviceForAllocations() const override { return device; }

         SAllocation allocate(const SAllocateInfo& info) override
         {
            auto retval = device->allocate(info);
            // map what is mappable by default so ReBAR checks succeed
            if (retval.isValid() && retval.memory->isMappable())
               retval.memory->map({ .offset = 0, .length = info.allocationSize });
            return retval;
         }

         ILogicalDevice* device;
      } myalloc;
      myalloc.device   = device;
      inputs.allocator = &myalloc;

      // assign inputs
      {
         std::get<CAssetConverter::SInputs::asset_span_t<ICPUBuffer>>(inputs.assets)                        = tmpBuffers;
         std::get<CAssetConverter::SInputs::asset_span_t<ICPUTopLevelAccelerationStructure>>(inputs.assets) = { &tmpTLASes.front().get(), tmpTLASes.size() };
      }
      CAssetConverter::SReserveResult reservation = converter->reserve(inputs);
      {
         bool success = true;
         auto check   = [&]<typename asset_type_t>(const CAssetConverter::SInputs::asset_span_t<asset_type_t> references) -> void
         {
            auto objects     = reservation.getGPUObjects<asset_type_t>();
            auto referenceIt = references.begin();
            for (auto& object : objects)
            {
               auto* reference = *(referenceIt++);
               if (!reference)
                  continue;

               success = bool(object.value);
               if (!success)
               {
                  inputs.logger.log("Failed to convert a CPU object to GPU of type %s!", ILogger::ELL_ERROR, system::to_string(reference->getAssetType()));
                  return;
               }
            }
         };
         check.template operator()<ICPUBuffer>(tmpBuffers);
         check.template operator()<ICPUTopLevelAccelerationStructure>({ &tmpTLASes.front().get(), tmpTLASes.size() });
         if (!success)
            return nullptr;
      }

      // convert
      {
         smart_refctd_ptr<CAssetConverter::SConvertParams::scratch_for_device_AS_build_t> scratchAlloc;
         {
            constexpr auto scratchUsages = IGPUBuffer::EUF_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT | IGPUBuffer::EUF_SHADER_DEVICE_ADDRESS_BIT | IGPUBuffer::EUF_STORAGE_BUFFER_BIT;

            constexpr uint16_t MaxAlignment      = 256;
            constexpr uint64_t MinAllocationSize = 1024;
            const auto         scratchSize       = core::alignUp(hlsl::max(reservation.getMaxASBuildScratchSize(false), MinAllocationSize), MaxAlignment);

            auto scratchBuffer = device->createBuffer({ { .size = scratchSize, .usage = scratchUsages } });

            auto reqs = scratchBuffer->getMemoryReqs();
            reqs.memoryTypeBits &= device->getPhysicalDevice()->getDirectVRAMAccessMemoryTypeBits();

            auto allocation = device->allocate(reqs, { scratchBuffer.get(), IDeviceMemoryAllocation::EMAF_DEVICE_ADDRESS_BIT });
            allocation.memory->map({ .offset = 0, .length = reqs.size });

            scratchAlloc = make_smart_refctd_ptr<CAssetConverter::SConvertParams::scratch_for_device_AS_build_t>(
               SBufferRange<video::IGPUBuffer> { 0ull, scratchSize, std::move(scratchBuffer) }, core::allocator<uint8_t>(), MaxAlignment, MinAllocationSize);
         }

         constexpr auto CompBufferCount = 2;

         std::array<smart_refctd_ptr<IGPUCommandBuffer>, CompBufferCount>     compBufs     = {};
         std::array<IQueue::SSubmitInfo::SCommandBufferInfo, CompBufferCount> compBufInfos = {};
         {
            constexpr auto RequiredFlags = IGPUCommandPool::CREATE_FLAGS::RESET_COMMAND_BUFFER_BIT | IGPUCommandPool::CREATE_FLAGS::TRANSIENT_BIT;
            auto           pool          = device->createCommandPool(m_creation.computeQueue->getFamilyIndex(), RequiredFlags);
            if (!pool || !pool->createCommandBuffers(IGPUCommandPool::BUFFER_LEVEL::PRIMARY, compBufs))
            {
               inputs.logger.log("Failed to create Command Buffers for the Compute Queue!", ILogger::ELL_ERROR);
               return nullptr;
            }
            compBufs.front()->begin(IGPUCommandBuffer::USAGE::ONE_TIME_SUBMIT_BIT);
            for (auto i = 0; i < CompBufferCount; i++)
               compBufInfos[i].cmdbuf = compBufs[i].get();
         }
         auto compSema = device->createSemaphore(0u);

         // TODO: `SIntendedSubmitInfo transfer` as well, because of images
         SIntendedSubmitInfo compute   = {};
         compute.queue                 = m_creation.computeQueue;
         compute.scratchCommandBuffers = compBufInfos;
         compute.scratchSemaphore      = { .semaphore = compSema.get(),
            .value                               = 0u,
            .stageMask = PIPELINE_STAGE_FLAGS::ACCELERATION_STRUCTURE_BUILD_BIT | PIPELINE_STAGE_FLAGS::ACCELERATION_STRUCTURE_COPY_BIT | PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT };
         struct MyParams final : CAssetConverter::SConvertParams
         {
            inline uint32_t getFinalOwnerQueueFamily(const IGPUBuffer* buffer, const core::blake3_hash_t& createdFrom) override { return finalUser; }
            inline uint32_t getFinalOwnerQueueFamily(const IGPUAccelerationStructure* image, const core::blake3_hash_t& createdFrom) override { return finalUser; }

            uint8_t finalUser;
         } cvtParam                       = {};
         cvtParam.utilities               = m_creation.utilities.get();
         cvtParam.compute                 = &compute;
         cvtParam.scratchForDeviceASBuild = scratchAlloc.get();
         cvtParam.finalUser               = m_creation.graphicsQueue->getFamilyIndex();

         auto future = reservation.convert(cvtParam);
         // release the memory
         {
            for (auto& tmpTLAS : tmpTLASes)
            {
               IAsset* const asAsset = tmpTLAS.get();
               IPreHashed::discardDependantsContents({ &asAsset, 1 });
            }
            tmpTLASes.clear();
            tmpBuffers = {};
         }
         if (future.copy() != IQueue::RESULT::SUCCESS)
         {
            inputs.logger.log("Failed to await `CAssetConverter::SReserveResult::convert(...)` submission semaphore!", ILogger::ELL_ERROR);
            return nullptr;
         }


         const auto buffers = reservation.getGPUObjects<ICPUBuffer>();
         ubo                = buffers[0].value;
         for (uint8_t i = 0; i < SBTCount; i++)
         {
            const auto& buffer       = buffers[i + 1].value;
            auto        setSBTBuffer = [&buffer](SStridedRange<const IGPUBuffer>& stRange) -> void
            {
               stRange.range.buffer = stRange.range.size ? buffer : nullptr;
            };
            // Same slot mapping as the build loop: real modes first, then the Beauty MIS variants.
            auto& sbt         = (i < RenderModeCount) ? params.sbts[i] : params.beautyVariantSbts[i - RenderModeCount];
            sbt.raygen.buffer = buffer;
            setSBTBuffer(sbt.miss);
            setSBTBuffer(sbt.hit);
            setSBTBuffer(sbt.callable);
         }

         const bool success = reservation.moveGPUObjects<ICPUTopLevelAccelerationStructure>(TLASes);
         assert(success);
         params.TLAS = TLASes[0].value;
      }
   }

   // write into DS
   {
      vector<IGPUDescriptorSet::SDescriptorInfo>     infos;
      vector<IGPUDescriptorSet::SWriteDescriptorSet> writes;
      auto* const                                    ds       = params.sceneDS->getDescriptorSet();
      auto                                           addWrite = [&](const uint32_t binding) -> void
      {
         writes.emplace_back() = { .dstSet = ds, .binding = binding, .arrayElement = 0, .count = 1, .info = reinterpret_cast<const IGPUDescriptorSet::SDescriptorInfo*>(infos.size()) };
      };
      addWrite(SceneDSBindings::UBO);
      infos.push_back(SBufferRange<IGPUBuffer> { .offset = 0, .size = sizeof(SSceneUniforms), .buffer = std::move(ubo) });
      // TODO: Envmap
      {
         addWrite(SceneDSBindings::TLASes);
         // scene TLAS at slot 0, then the per-geometry emitter TLASes (OBB two-ray NEE) at slots 1+.
         writes.back().count = uint32_t(TLASes.size());
         infos.reserve(infos.size() + TLASes.size());
         for (auto& tlas : TLASes)
            infos.emplace_back().desc = tlas.value;
      }
      // TODO: Samplers
      // TODO: Sampled Images
      // TODO: Envmap PDF
      // TODO: Envmap Warp Map
      for (auto& write : writes)
         write.info = infos.data() + reinterpret_cast<const uint64_t&>(write.info);
      device->updateDescriptorSets(writes, {});
   }

#if 0
	float m_maxAreaLightLuma;
	// Resources used for envmap sampling
	nbl::core::smart_refctd_ptr<nbl::video::IGPUImageView> m_finalEnvmap;
#endif

   //
   if (!params)
   {
      m_creation.logger.log("Failed to create a scene!", ILogger::ELL_ERROR);
      return nullptr;
   }
   auto scene = core::smart_refctd_ptr<CScene>(new CScene(std::move(params)), core::dont_grab);
   // params moved into the scene, so repoint the probe's tree at the scene-owned copy
   if (scene && (m_probeDebugPdfsMapped || m_nodePdfsMapped))
      m_lightTreeForProbe = &scene->getLightTree();
   return scene;
}


auto CRenderer::render(CSession* session, const STimingScope& timing) -> SSubmit
{
   if (!session || !session->isInitialized())
      return {};
   const auto& sessionParams = session->getConstructionParams();
   auto* const device        = getDevice();

   if (m_frameIx >= SCachedConstructionParams::FramesInFlight)
   {
      const ISemaphore::SWaitInfo cbDonePending[] = { { .semaphore = m_construction.semaphore.get(), .value = m_frameIx + 1 - SCachedConstructionParams::FramesInFlight } };
      if (device->blockForSemaphores(cbDonePending) != ISemaphore::WAIT_RESULT::SUCCESS)
         return {};
   }
   const auto resourceIx = m_frameIx % SCachedConstructionParams::FramesInFlight;

   auto* const cb = m_construction.commandBuffers[resourceIx].get();
   cb->getPool()->reset();
   if (!cb->begin(IGPUCommandBuffer::USAGE::ONE_TIME_SUBMIT_BIT))
      return {};

   if (timing.queryPool)
   {
      // queries must be reset before each write, one slot each so start and end need not be adjacent
      cb->resetQueryPool(timing.queryPool, timing.startQueryIdx, 1);
      cb->resetQueryPool(timing.queryPool, timing.endQueryIdx, 1);
      cb->writeTimestamp(PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT, timing.queryPool, timing.startQueryIdx);
   }

   const auto* const scene            = session->getConstructionParams().scene.get();
   const auto        mode             = sessionParams.mode;
   const auto&       sessionResources = session->getActiveResources();
   const auto        renderSize       = sessionParams.uniforms.renderSize;
   const uint32_t sessionLastPathDepth = uint32_t(sessionResources.currentSensorState.lastPathDepth);
   // wavefront: Both Beauty on single-layer sensors; NEE-only always runs the megakernel
   const bool wavefrontActive = m_architecture == PathArchitecture::Wavefront && mode == CSession::RenderMode::Beauty && m_misMode == CSession::MisMode::Both &&
      sessionParams.type != CSession::sensor_type_e::Env;
   // one-shot log so the fallback is diagnosable instead of silent
   if (m_architecture != PathArchitecture::Megakernel && (wavefrontActive != m_wavefrontActiveLast || m_architectureRequestedLast != m_architecture))
      getLogger().log("Wavefront %s (architecture=%u renderMode=%u misMode=%u envSensor=%u pathDepth=%u)",
         wavefrontActive ? ILogger::ELL_INFO : ILogger::ELL_WARNING,
         wavefrontActive ? "ACTIVE" : "INACTIVE, falling back to the megakernel",
         uint32_t(m_architecture),
         uint32_t(mode),
         uint32_t(m_misMode),
         uint32_t(sessionParams.type == CSession::sensor_type_e::Env),
         sessionLastPathDepth);
   m_wavefrontActiveLast             = wavefrontActive;
   m_architectureRequestedLast   = m_architecture;
   const uint32_t pixelCount = uint32_t(renderSize.x) * uint32_t(renderSize.y);
   // Both pool in whole extend rows: scale x resident invocations, or with scale 0 every ticket of the frame (fixed iterations: enough for them to retire every ticket)
   const uint64_t wavefrontTickets    = uint64_t(pixelCount) * m_maxSppPerDispatch;
   const uint32_t wavefrontFixedIters = core::max((uint32_t(NBL_WAVEFRONT_ITERATIONS) + 1u) & ~1u, 2u);
   const uint64_t wavefrontFramePool  = NBL_WAVEFRONT_ITERATIONS != 0 ? (wavefrontTickets * core::max(sessionLastPathDepth, 1u) + wavefrontFixedIters - 1u) / wavefrontFixedIters : wavefrontTickets;
   const uint32_t wavefrontPoolSize   = core::roundUp<uint32_t>(NBL_WAVEFRONT_POOL_SCALE != 0 ?
      m_creation.utilities->getLogicalDevice()->getPhysicalDevice()->getLimits().maxResidentInvocations * NBL_WAVEFRONT_POOL_SCALE : uint32_t(wavefrontFramePool), WavefrontExtendTraces::Width);
   SWavefrontPoolContext wavefrontContext = {};
   if (wavefrontActive)
   {
      auto ensureBuffer =[&](core::smart_refctd_ptr<IGPUBuffer>& buf, const uint64_t size, const char* name, const core::bitflag<IGPUBuffer::E_USAGE_FLAGS> extraUsage = IGPUBuffer::EUF_NONE) -> bool
      {
         if (buf && buf->getSize() >= size)
            return true;
         auto* const device = m_creation.utilities->getLogicalDevice();
         // in-flight frames still hold the old buffer's raw BDA address; drain before swapping
         if (buf)
            device->waitIdle();
         buf         = nullptr;
         auto newBuf = device->createBuffer({ { .size = size, .usage = extraUsage | IGPUBuffer::EUF_STORAGE_BUFFER_BIT | IGPUBuffer::EUF_SHADER_DEVICE_ADDRESS_BIT } });
         if (newBuf)
         {
            newBuf->setObjectDebugName(name);
            auto reqs = newBuf->getMemoryReqs();
            reqs.memoryTypeBits &= device->getPhysicalDevice()->getDeviceLocalMemoryTypeBits();
            if (device->allocate(reqs, { newBuf.get(), IDeviceMemoryAllocation::EMAF_DEVICE_ADDRESS_BIT }).isValid())
               buf = std::move(newBuf);
         }
         if (!buf)
         {
            getLogger().log("Failed to create the %s buffer (%llu bytes)!", ILogger::ELL_ERROR, name, size);
            return false;
         }
         getLogger().log("%s buffer: %llu MB", ILogger::ELL_INFO, name, size >> 20);
         return true;
      };
      // poolSize entries per stream
      const uint64_t slotCount        = uint64_t(wavefrontPoolSize);
      const uint64_t finishedPerPixel = uint64_t(WavefrontFinishedSamples::CapacityPerSpp) * m_maxSppPerDispatch;
      // the append buffer allocation: headers, tickets, frame stats, then the emission and NEE refs
      const uint64_t ticketsOffset      = WavefrontAppendBuffers::HeaderCount * sizeof(SWavefrontAppendHeader);
      const uint64_t frameStatsOffset   = core::roundUp<uint64_t>(ticketsOffset + sizeof(SWavefrontTickets), alignof(SWavefrontFrameStats));
      const uint64_t emissionRefsOffset = core::roundUp<uint64_t>(frameStatsOffset + sizeof(SWavefrontFrameStats), alignof(SWavefrontEmissionRef));
      const uint64_t neeRefsOffset      = emissionRefsOffset + slotCount * sizeof(SWavefrontEmissionRef);
      if (!ensureBuffer(m_wavefrontHits, slotCount * sizeof(SWavefrontHitRecord), "Wavefront Hit Records"))
         return {};
      // E0 and E1
      if (!ensureBuffer(m_wavefrontPaths, 2ull * slotCount * WavefrontPathRef::PathSize, "Wavefront Path Streams"))
         return {};
      if (!ensureBuffer(m_wavefrontDone, slotCount * WavefrontPathRef::PathSize, "Wavefront Done Paths"))
         return {};
      if (!ensureBuffer(m_wavefrontAppendBuffers, neeRefsOffset + slotCount * sizeof(SWavefrontNeeRef), "Wavefront Append Buffers", IGPUBuffer::EUF_INDIRECT_BUFFER_BIT))
         return {};
      if (!ensureBuffer(m_wavefrontPixelCounters, uint64_t(pixelCount) * sizeof(SWavefrontPixelCounters), "Wavefront Pixel Counters"))
         return {};
      if (!ensureBuffer(m_wavefrontFinishedSamples, uint64_t(pixelCount) * finishedPerPixel * sizeof(SWavefrontFinishedSample), "Wavefront Finished Samples"))
         return {};
      if (!ensureBuffer(m_wavefrontContext, sizeof(SWavefrontPoolContext), "Wavefront Pool Context", core::bitflag(IGPUBuffer::EUF_TRANSFER_DST_BIT) | IGPUBuffer::EUF_INLINE_UPDATE_VIA_CMDBUF))
         return {};
      if (!ensureBuffer(m_wavefrontExtendTraces, 2ull * sizeof(SWavefrontExtendTraceArgs), "Wavefront Extend Traces", core::bitflag(IGPUBuffer::EUF_TRANSFER_DST_BIT) | IGPUBuffer::EUF_INLINE_UPDATE_VIA_CMDBUF | IGPUBuffer::EUF_INDIRECT_BUFFER_BIT))
         return {};
      // host-readable, the prep kernel writes it through BDA, so no copy pass
      if (!m_wavefrontStats)
      {
         auto* const device   = m_creation.utilities->getLogicalDevice();
         auto        statsBuf = device->createBuffer({ { .size = SCachedConstructionParams::FramesInFlight * sizeof(SWavefrontFrameStats), .usage = core::bitflag(IGPUBuffer::EUF_STORAGE_BUFFER_BIT) | IGPUBuffer::EUF_SHADER_DEVICE_ADDRESS_BIT } });
         if (statsBuf)
         {
            auto reqs = statsBuf->getMemoryReqs();
            reqs.memoryTypeBits &= device->getPhysicalDevice()->getDownStreamingMemoryTypeBits();
            auto alloc = device->allocate(reqs, { statsBuf.get(), IDeviceMemoryAllocation::EMAF_DEVICE_ADDRESS_BIT });
            if (alloc.isValid() && alloc.memory->map({ .offset = 0, .length = reqs.size }))
            {
               statsBuf->setObjectDebugName("Wavefront Frame Stats");
               m_wavefrontStatsMemory = alloc.memory.get();
               m_wavefrontStatsMapped = static_cast<const SWavefrontFrameStats*>(alloc.memory->getMappedPointer());
               m_wavefrontStats       = std::move(statsBuf);
            }
         }
         if (!m_wavefrontStats)
         {
            getLogger().log("Failed to create the Wavefront Frame Stats readback buffer!", ILogger::ELL_ERROR);
            return {};
         }
      }
      const uint64_t appendBuffers      = m_wavefrontAppendBuffers->getDeviceAddress();
      wavefrontContext.pathStreams      = m_wavefrontPaths->getDeviceAddress();
      wavefrontContext.hitRecords       = m_wavefrontHits->getDeviceAddress();
      wavefrontContext.doneStream       = m_wavefrontDone->getDeviceAddress();
      wavefrontContext.appendHeaders    = appendBuffers;
      wavefrontContext.tickets          = appendBuffers + ticketsOffset;
      wavefrontContext.frameStats       = appendBuffers + frameStatsOffset;
      wavefrontContext.emissionRefs     = appendBuffers + emissionRefsOffset;
      wavefrontContext.neeRefs          = appendBuffers + neeRefsOffset;
      wavefrontContext.pixelCounters    = m_wavefrontPixelCounters->getDeviceAddress();
      wavefrontContext.finishedSamples  = m_wavefrontFinishedSamples->getDeviceAddress();
      wavefrontContext.extendTraces     = m_wavefrontExtendTraces->getDeviceAddress();
      wavefrontContext.poolSize         = wavefrontPoolSize;
      wavefrontContext.pixelCount       = pixelCount;
      wavefrontContext.finishedPerPixel = uint32_t(finishedPerPixel);
      wavefrontContext.ticketsPerFrame  = pixelCount * m_maxSppPerDispatch;
   }
   // carried-over paths are only valid for the same pool layout, buffers and a pool run last frame
   size_t wavefrontPoolKey = 0;
   if (wavefrontActive)
   {
      core::hash_combine(wavefrontPoolKey, wavefrontContext.pathStreams);
      core::hash_combine(wavefrontPoolKey, wavefrontContext.finishedSamples);
      core::hash_combine(wavefrontPoolKey, (uint64_t(wavefrontPoolSize) << 32) | pixelCount);
      core::hash_combine(wavefrontPoolKey, (uint64_t(m_maxSppPerDispatch) << 32) | (uint64_t(m_useAliasNEE) << 8) | uint64_t(m_sampler));
   }
   const bool wavefrontPoolReset = wavefrontPoolKey != m_wavefrontPoolKey;
   m_wavefrontPoolKey            = wavefrontPoolKey;
   // m_misMode + m_useAliasNEE only affect Beauty.
   const auto* const pipeline = scene->getPipeline(mode, m_misMode, m_useAliasNEE, m_sampler, wavefrontActive);

   bool success;
   // push constants, outside the switch because the wavefront compute stages re-push them
   SBeautyPushConstants beautyPC = {};
   // the frame's effective dynamics, the single source for the shaders and the session's progress
   SSensorDynamics dynForRender = sessionResources.currentSensorState;
   // bench mode forces a fresh frame so the work does not depend on accumulated samples
   if (timing.forceFreshFrame)
      dynForRender.keepAccumulating = 0;
   else if (timing.forceAccumulate)
      dynForRender.keepAccumulating = 1;
   if (timing.maxSPPOverride != 0u)
      dynForRender.maxSPP = timing.maxSPPOverride;
   {
      success = true;
      switch (mode)
      {
         case CSession::RenderMode::Debug:
            {
               SDebugPushConstants pc = { dynForRender };
               success                = cb->pushConstants(pipeline->getLayout(), hlsl::ShaderStage::ESS_ALL_RAY_TRACING, 0, sizeof(pc), &pc);
               break;
            }
         case CSession::RenderMode::Beauty:
            {
               SBeautyPushConstants& pc = beautyPC;
               pc.sensorDynamics        = dynForRender;
               // TODOs
               pc.__16BitData.rrThroughputWeights = hlsl::float16_t3(hlsl::float16_t(0.2126f), hlsl::float16_t(0.7152f), hlsl::float16_t(0.0722f));
               pc.__16BitData.maxSppPerDispatch   = m_maxSppPerDispatch;
               // wavefront Both: every kernel finds its buffers through the pool context
               pc.pWavefrontContext = wavefrontActive ? m_wavefrontContext->getDeviceAddress() : 0ull;
               // the wavefront pushes per stage in its own branch
               if (!wavefrontActive)
                  success = cb->pushConstants(pipeline->getLayout(), hlsl::ShaderStage::ESS_ALL_RAY_TRACING, 0, sizeof(pc), &pc);
               break;
            }
         default:
            getLogger().log("Unimplemented RenderMode::%s !", ILogger::ELL_ERROR, system::to_string(mode).c_str());
            return {};
      }
   }

   const auto& sessionImmutables = sessionResources.immutables;
   {
      success                          = success && cb->bindRayTracingPipeline(pipeline);
      const IGPUDescriptorSet* sets[2] = { sessionParams.scene->getDescriptorSet(), sessionImmutables.ds.get() };
      success                          = success && cb->bindDescriptorSets(EPBP_RAY_TRACING, pipeline->getLayout(), 0, 2, sets);
   }

   // barrier against previous usages of accumulation targets (so that RMW cycles sync up properly)
   {
      // COMPUTE on both sides: the wavefront resolve read-modify-writes the accumulation images
      constexpr auto raytracingStages = PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT | PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT;
      using image_barrier_t           = IGPUCommandBuffer::SPipelineBarrierDependencyInfo::image_barrier_t;
      core::vector<image_barrier_t> barr;
      {
         constexpr image_barrier_t base = {
            .barrier = {
               .dep = {
                  // Any of the images can be read by Debug/Presenter, ideally we should be aware of that and inject it here via a Command Graph
                  // but to keep code decoupled we'll have those subsystems use one more pipeline barrier after their own dispatch
                  .srcStageMask  = raytracingStages,
                  .srcAccessMask = ACCESS_FLAGS::SHADER_WRITE_BITS,
                  .dstStageMask  = raytracingStages,
                  .dstAccessMask = ACCESS_FLAGS::SHADER_READ_BITS | ACCESS_FLAGS::SHADER_WRITE_BITS } },
            .subresourceRange = {}
         };
         barr.reserve(SensorDSBindingCounts::AsSampledImages);

         auto enqueueBarrier = [&barr, base](const CSession::SImageWithViews& img) -> void
         {
            auto& out            = barr.emplace_back(base);
            out.image            = img.image.get();
            out.subresourceRange = { .aspectMask = IGPUImage::E_ASPECT_FLAGS::EAF_COLOR_BIT, .levelCount = 1, .layerCount = out.image->getCreationParameters().arrayLayers };
         };
         enqueueBarrier(sessionImmutables.sampleCount);
         enqueueBarrier(sessionImmutables.rwmcCascades);
         // Beauty is a per-frame read-modify-write accumulation target in reference mode.
         enqueueBarrier(sessionImmutables.beauty);
         enqueueBarrier(sessionImmutables.albedo);
         enqueueBarrier(sessionImmutables.normal);
         enqueueBarrier(sessionImmutables.motion);
         enqueueBarrier(sessionImmutables.mask);
      }
      success = cb->pipelineBarrier(asset::EDF_NONE, { .imgBarriers = barr });
   }

   // the wavefront traces per iteration inside its own branch below.
   if (!wavefrontActive)
      success = success && cb->traceRays(scene->getSBT(mode, m_misMode, m_useAliasNEE, m_sampler, wavefrontActive), renderSize.x, renderSize.y, sessionParams.type != CSession::sensor_type_e::Env ? 1 : 6);

   const uint8_t samplerSlot = (m_useAliasNEE ? uint8_t(CSession::LightSampler::Count) : uint8_t(0)) + uint8_t(m_sampler);

   if (wavefrontActive)
   {
      auto* const              computeLayout = m_construction.wavefrontLayout.get();
      const IGPUDescriptorSet* sets[2]       = { sessionParams.scene->getDescriptorSet(), sessionImmutables.ds.get() };
      success                                = success && cb->bindComputePipeline(m_construction.wavefrontInitPipeline.get());
      success                                = success && cb->bindDescriptorSets(EPBP_COMPUTE, computeLayout, 0, 2, sets);

      // 4 stages per iteration + resolve
      const auto&    sbt        = scene->getSBT(mode, m_misMode, m_useAliasNEE, m_sampler, wavefrontActive);
      constexpr uint32_t ResolveTile = WavefrontKernels::ResolveTileSize;
      static_assert(ResolveTile * ResolveTile == WavefrontKernels::WorkgroupSize);
      const uint32_t tileGroups = ((uint32_t(renderSize.x) + ResolveTile - 1u) / ResolveTile) * ((uint32_t(renderSize.y) + ResolveTile - 1u) / ResolveTile);
      uint32_t   stageQuery = timing.stageQueryIdx;
      const auto stamp      = [&](const PIPELINE_STAGE_FLAGS stage) -> void
      {
         if (timing.queryPool && stageQuery < timing.stageQueryIdx + timing.stageQueryCapacity)
         {
            cb->resetQueryPool(timing.queryPool, stageQuery, 1);
            cb->writeTimestamp(stage, timing.queryPool, stageQuery);
         }
         stageQuery++;
      };
      {
         auto* const emissionPipeline   = m_construction.wavefrontEmissionPipelines[samplerSlot].get();
         auto* const neeSamplePipeline = m_construction.wavefrontNeeSamplePipelines[samplerSlot].get();
         auto* const prepPipeline       = m_construction.wavefrontPrepPipeline.get();
         // every stage reads the previous stage's append buffers as storage and their launch sizes as indirect args
         constexpr asset::SMemoryBarrier stageToStage[1] = { { .srcStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT | PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT,
            .srcAccessMask                                                  = ACCESS_FLAGS::SHADER_WRITE_BITS,
            .dstStageMask                                                   = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT | PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT | PIPELINE_STAGE_FLAGS::DISPATCH_INDIRECT_COMMAND_BIT,
            .dstAccessMask                                                  = ACCESS_FLAGS::SHADER_READ_BITS | ACCESS_FLAGS::SHADER_WRITE_BITS | ACCESS_FLAGS::INDIRECT_COMMAND_READ_BIT } };
         // the context and extend trace updates must wait for last frame's readers, and this frame's readers for the updates
         constexpr asset::SMemoryBarrier readsToUpdate[1] = { { .srcStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT | PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT | PIPELINE_STAGE_FLAGS::DISPATCH_INDIRECT_COMMAND_BIT,
            .srcAccessMask                                                   = ACCESS_FLAGS::SHADER_READ_BITS | ACCESS_FLAGS::SHADER_WRITE_BITS | ACCESS_FLAGS::INDIRECT_COMMAND_READ_BIT,
            .dstStageMask                                                    = PIPELINE_STAGE_FLAGS::ALL_TRANSFER_BITS,
            .dstAccessMask                                                   = ACCESS_FLAGS::TRANSFER_WRITE_BIT } };
         // the prep, regen and extend shaders also write the dimensions of the updated extend launches
         constexpr asset::SMemoryBarrier updateToReads[1] = { { .srcStageMask = PIPELINE_STAGE_FLAGS::ALL_TRANSFER_BITS,
            .srcAccessMask                                                   = ACCESS_FLAGS::TRANSFER_WRITE_BIT,
            .dstStageMask                                                    = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT | PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT | PIPELINE_STAGE_FLAGS::DISPATCH_INDIRECT_COMMAND_BIT,
            .dstAccessMask                                                   = ACCESS_FLAGS::SHADER_READ_BITS | ACCESS_FLAGS::SHADER_WRITE_BITS | ACCESS_FLAGS::INDIRECT_COMMAND_READ_BIT } };
         const auto headerArgs = [&](const uint32_t header) -> asset::SBufferBinding<const IGPUBuffer> { return { .offset = uint64_t(header) * sizeof(SWavefrontAppendHeader) + offsetof(SWavefrontAppendHeader, groupsX), .buffer = m_wavefrontAppendBuffers }; };
         const auto computePC = [&]() -> bool { return cb->pushConstants(computeLayout, hlsl::ShaderStage::ESS_COMPUTE, 0, sizeof(beautyPC), &beautyPC); };
         const auto prep      = [&](const uint32_t stage) -> void
         {
            beautyPC.wavefrontStage = uint16_t(stage);
            success              = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = stageToStage });
            success              = success && cb->bindComputePipeline(prepPipeline);
            success              = success && computePC();
            success              = success && cb->dispatch(1, 1, 1);
            success              = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = stageToStage });
         };
         const auto indirectStage = [&](IGPUComputePipeline* const stagePipeline, const uint32_t header) -> void
         {
            success = success && cb->bindComputePipeline(stagePipeline);
            success = success && computePC();
            success = success && cb->dispatchIndirect(headerArgs(header));
            stamp(PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT);
         };

         // newest completed frame's stats; a frame f signals f+1, so it is done once the counter passes its index
         {
            const uint64_t completed = m_construction.semaphore->getCounterValue();
            SWavefrontStatsSlot* newest = nullptr;
            for (auto& slot : m_wavefrontStatsSlots)
               if (slot.pending && slot.frameIx < completed && (!newest || slot.frameIx > newest->frameIx))
                  newest = &slot;
            if (newest)
            {
               const uint32_t slotIx = uint32_t(newest - m_wavefrontStatsSlots.data());
               if (m_wavefrontStatsMemory->haveToMakeVisible())
               {
                  const ILogicalDevice::MappedMemoryRange range(m_wavefrontStatsMemory, slotIx * sizeof(SWavefrontFrameStats), sizeof(SWavefrontFrameStats), ILogicalDevice::MappedMemoryRange::align_non_coherent_tag);
                  getDevice()->invalidateMappedMemoryRanges(1, &range);
               }
               const SWavefrontFrameStats& stats = m_wavefrontStatsMapped[slotIx];
               if (!newest->clearFrame)
                  m_wavefrontMeasured = { .poolKey = newest->poolKey, .iterations = newest->iterations, .issued = stats.ticketsIssued, .exhaustedIteration = stats.exhaustedIteration, .valid = true };
               for (auto& slot : m_wavefrontStatsSlots)
                  if (slot.frameIx <= newest->frameIx)
                     slot.pending = false;
            }
         }

         // adaptive: a frame only runs until regen has handed out its tickets, unfinished paths carry over; worst case (fill + drain) bootstraps
         const uint32_t pathDepth     = core::max(sessionLastPathDepth, 1u);
         const uint32_t tickets       = wavefrontContext.ticketsPerFrame;
         const uint32_t poolRounds    = (tickets + wavefrontPoolSize - 1u) / wavefrontPoolSize;
         // a frame-sized pool takes every ticket in iteration 0, so its paths end by iteration pathDepth-1 and reach their pixel's finished samples one regen later
         const uint32_t worstCase     = poolRounds <= 1u ? pathDepth + 1u : (poolRounds + 1u) * pathDepth;
         const bool     clearFrame    = wavefrontPoolReset || dynForRender.keepAccumulating == 0;
         const bool     haveMeasured  = m_wavefrontMeasured.valid && m_wavefrontMeasured.poolKey == wavefrontPoolKey;
         const bool     adaptive      = NBL_WAVEFRONT_ITERATIONS == 0 && !clearFrame && haveMeasured;
         uint32_t       wantedIters   = worstCase;
         if (NBL_WAVEFRONT_ITERATIONS != 0)
            wantedIters = uint32_t(NBL_WAVEFRONT_ITERATIONS);
         else if (adaptive && m_wavefrontMeasured.exhaustedIteration != WavefrontFrameStats::NotExhausted)
            // shrink gradually: an early exhaustion can still leave the pool too full to take the next frame's tickets; the 7/8 step rounds down to even, rounding it up made 8 a fixed point
            wantedIters = core::max(((m_wavefrontMeasured.iterations * 7u) / 8u) & ~1u, (m_wavefrontMeasured.exhaustedIteration + 3u) & ~1u);
         else if (adaptive)
            wantedIters = uint32_t((uint64_t(m_wavefrontMeasured.iterations) * tickets + core::max(m_wavefrontMeasured.issued, 1u) - 1u) / core::max(m_wavefrontMeasured.issued, 1u));
         // even, the path streams ping-pong by iteration parity and every frame starts on E0
         uint32_t iterations = core::min(core::max((wantedIters + 1u) & ~1u, 2u), MaxWavefrontIterations);
         // growth hysteresis, shrinking is already gradual
         if (adaptive && iterations > m_wavefrontIterations && iterations - m_wavefrontIterations <= 2u)
            iterations = m_wavefrontIterations;
         //if (iterations != m_wavefrontIterations || wavefrontPoolReset)
         //   getLogger().log("Wavefront pool: %u slots, %u pixels x %u spp = %u tickets, pathDepth %u, %u iterations (wanted %u, worst case %u, measured issued %u exhausted at %d over %u)", ILogger::ELL_INFO,
         //      wavefrontPoolSize, pixelCount, uint32_t(m_maxSppPerDispatch), tickets, pathDepth, iterations, wantedIters, worstCase,
         //      m_wavefrontMeasured.issued, int32_t(m_wavefrontMeasured.exhaustedIteration), m_wavefrontMeasured.iterations);
         m_wavefrontIterations       = iterations;
         wavefrontContext.iterations = iterations;
         wavefrontContext.hostStatsSlot = m_wavefrontStats->getDeviceAddress() + resourceIx * sizeof(SWavefrontFrameStats);
         SWavefrontExtendTraceArgs extendTraces[2] = {};
         {
            const auto address = [](const auto& range) -> uint64_t { return range.buffer ? range.buffer->getDeviceAddress() + range.offset : 0ull; };
            for (auto& trace : extendTraces)
            {
               trace.raygenShaderRecordAddress         = address(sbt.raygen);
               trace.raygenShaderRecordSize            = sbt.raygen.size;
               trace.missShaderBindingTableAddress     = address(sbt.miss.range);
               trace.missShaderBindingTableSize        = sbt.miss.range.size;
               trace.missShaderBindingTableStride      = sbt.miss.stride;
               trace.hitShaderBindingTableAddress      = address(sbt.hit.range);
               trace.hitShaderBindingTableSize         = sbt.hit.range.size;
               trace.hitShaderBindingTableStride       = sbt.hit.stride;
               trace.callableShaderBindingTableAddress = address(sbt.callable.range);
               trace.callableShaderBindingTableSize    = sbt.callable.range.size;
               trace.callableShaderBindingTableStride  = sbt.callable.stride;
               // the frame-start prep writes the dimensions from the carried-over path counts
               trace.width  = WavefrontExtendTraces::Width;
               trace.height = 0u;
               trace.depth  = 1u;
            }
         }
         m_wavefrontStatsSlots[resourceIx] = { .frameIx = m_frameIx, .poolKey = wavefrontPoolKey, .iterations = iterations, .pending = true, .clearFrame = clearFrame };

         success = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = readsToUpdate });
         success = success && cb->updateBuffer({ .offset = 0, .size = sizeof(wavefrontContext), .buffer = m_wavefrontContext }, &wavefrontContext);
         success = success && cb->updateBuffer({ .offset = 0, .size = sizeof(extendTraces), .buffer = m_wavefrontExtendTraces }, extendTraces);
         success = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = updateToReads });

         // a clear frame or a changed pool drops every carried-over path
         beautyPC.wavefrontStage     = uint16_t(wavefrontPoolReset || dynForRender.keepAccumulating == 0 ? 1u : 0u);
         beautyPC.wavefrontIteration = 0;
         success              = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = stageToStage });
         success              = success && cb->bindComputePipeline(m_construction.wavefrontInitPipeline.get());
         success              = success && computePC();
         success              = success && cb->dispatch((core::max(wavefrontPoolSize, pixelCount) + WavefrontKernels::WorkgroupSize - 1u) / WavefrontKernels::WorkgroupSize, 1, 1);
         prep(WavefrontPrepStage::FrameStart);

         for (uint32_t iteration = 0u; iteration < m_wavefrontIterations && success; iteration++)
         {
            beautyPC.wavefrontIteration = uint16_t(iteration);
            indirectStage(m_construction.wavefrontRegenPipeline.get(), WavefrontAppendBuffers::RegenCapacity);
            success = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = stageToStage });

            // launched over the rows the live paths fill, threads past the Extend count in the last row return
            success = success && cb->pushConstants(pipeline->getLayout(), hlsl::ShaderStage::ESS_ALL_RAY_TRACING, 0, sizeof(beautyPC), &beautyPC);
            success = success && cb->traceRaysIndirect({ .offset = (iteration & 1u) * sizeof(SWavefrontExtendTraceArgs), .buffer = m_wavefrontExtendTraces });
            stamp(PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT);
            success = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = stageToStage });

            indirectStage(emissionPipeline, WavefrontAppendBuffers::Emission);
            // emission and NEE-sample both add into the target paths' color
            success = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = stageToStage });
            // NEE-sample traces its own shadow rays
            indirectStage(neeSamplePipeline, WavefrontAppendBuffers::Nee);
            prep(WavefrontPrepStage::AfterNee);
         }
         // the last iteration's finished paths reach their pixel's finished samples in next frame's first regen
         success = success && cb->bindComputePipeline(m_construction.wavefrontResolvePipeline.get());
         success = success && computePC();
         success = success && cb->dispatch(tileGroups, 1, 1);
         stamp(PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT);
         // the last prep's stats write, read on the host once this frame's semaphore value is reached
         constexpr asset::SMemoryBarrier statsToHost[1] = { { .srcStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT,
            .srcAccessMask                                                = ACCESS_FLAGS::SHADER_WRITE_BITS,
            .dstStageMask                                                 = PIPELINE_STAGE_FLAGS::HOST_BIT,
            .dstAccessMask                                                = ACCESS_FLAGS::HOST_READ_BIT } };
         success = success && cb->pipelineBarrier(asset::EDF_NONE, { .memBarriers = statsToHost });
      }
   }

   if (timing.queryPool)
      cb->writeTimestamp(wavefrontActive ? PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT : PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT, timing.queryPool, timing.endQueryIdx);

   if (++m_statsFrameCounter >= 16u)
   {
      m_statsFrameCounter = 0u;
      if (auto* const probeBuf = scene->getDebugProbeBuffer())
      {
         const auto binding = probeBuf->getBoundMemory();
         if (binding.memory && binding.memory->getMappedPointer())
         {
            auto* const probe = reinterpret_cast<SDebugProbe*>(reinterpret_cast<uint8_t*>(binding.memory->getMappedPointer()) + binding.offset);
            std::copy(probe->neeStats, probe->neeStats + NeeStatsCount, m_statsSnapshot.begin());
            std::fill(probe->neeStats, probe->neeStats + NeeStatsCount, 0u);
            m_momentSnapshot       = {};
            m_momentSnapshot.count = probe->neeVarianceCount;
            probe->neeVarianceCount = 0u;
            for (uint32_t i = 0u; i < NeeMomentSlots; ++i)
            {
               m_momentSnapshot.sum += double(probe->neeSum[i]);
               m_momentSnapshot.sumSq += double(probe->neeSumSq[i]);
            }
            std::fill(std::begin(probe->neeSum), std::end(probe->neeSum), 0.f);
            std::fill(std::begin(probe->neeSumSq), std::end(probe->neeSumSq), 0.f);
            m_momentSnapshot.window = ++m_statsWindowIndex;
         }
      }
   }

   if (success)
   {
      session->onFrameRendered(m_maxSppPerDispatch, bool(dynForRender.keepAccumulating));
      auto submit = SSubmit(this, cb);
      if (wavefrontActive)
         submit.stageMask = (core::bitflag(PIPELINE_STAGE_FLAGS::RAY_TRACING_SHADER_BIT) | PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT).value;
      return submit;
   }
   else
      return {};
}

IQueue::SSubmitInfo::SSemaphoreInfo CRenderer::SSubmit::operator()(std::span<const video::IQueue::SSubmitInfo::SSemaphoreInfo> extraWaits)
{
   if (!cb || !cb->end())
      return {};

   const IQueue::SSubmitInfo::SSemaphoreInfo     rendered[]       = { { .semaphore = renderer->m_construction.semaphore.get(), .value = ++renderer->m_frameIx, .stageMask = stageMask } };
   const IQueue::SSubmitInfo::SCommandBufferInfo commandBuffers[] = { { .cmdbuf = cb } };
   const IQueue::SSubmitInfo                     infos[]          = { { .waitSemaphores = extraWaits, .commandBuffers = commandBuffers, .signalSemaphores = rendered } };
   if (renderer->getCreationParams().graphicsQueue->submit(infos) != IQueue::RESULT::SUCCESS)
   {
      renderer->m_frameIx--;
      return {};
   }
   return rendered[0];
}

} // namespace nbl::this_example