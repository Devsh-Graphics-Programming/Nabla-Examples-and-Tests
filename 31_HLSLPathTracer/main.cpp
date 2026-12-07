// Copyright (C) 2018-2020 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#include "argparse/argparse.hpp"
#include "nbl/examples/examples.hpp"
#include "nbl/examples/common/CCachedOwenScrambledSequence.hpp"
#include "nbl/this_example/path_tracer_pipeline_state.hpp"
#include "nbl/this_example/path_tracer_ui.hpp"
#include "nbl/this_example/render_variant_info.hpp"
#include "nbl/this_example/transform.hpp"
#include "nbl/this_example/render_variant_strings.hpp"
#include "nbl/ext/FullScreenTriangle/FullScreenTriangle.h"
#include "nbl/ext/ScreenShot/ScreenShot.h"
#include "nbl/video/sampling/CEnvmapWarpGenerator.h"

#include "nbl/builtin/hlsl/math/thin_lens_projection.hlsl"

#include "nbl/this_example/common.hpp"
#include "nbl/this_example/builtin/build/spirv/keys.hpp"
#include "nbl/builtin/hlsl/colorspace/encodeCIEXYZ.hlsl"
#include "nbl/builtin/hlsl/sampling/quantized_sequence.hlsl"
#include "nbl/asset/utils/ISPIRVEntryPointTrimmer.h"
#include "nbl/system/ModuleLookupUtils.h"
#include "app_resources/hlsl/render_common.hlsl"
#include "app_resources/hlsl/render_rwmc_common.hlsl"
#include "app_resources/hlsl/resolve_common.hlsl"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <optional>
#include <thread>

#include "nlohmann/json.hpp"


using namespace nbl;
using namespace core;
using namespace hlsl;
using namespace system;
using namespace asset;
using namespace ui;
using namespace video;
using namespace nbl::examples;
using namespace nbl::this_example;
namespace cached_pipeline_state = nbl::examples::common;

// TODO: Add a QueryPool for timestamping once its ready
// TODO: Do buffer creation using assConv
class HLSLComputePathtracer final : public SimpleWindowedApplication, public BuiltinResourcesApplication
{
    using device_base_t = SimpleWindowedApplication;
    using asset_base_t = BuiltinResourcesApplication;
    using clock_t = std::chrono::steady_clock;

    constexpr static inline uint32_t2 WindowDimensions = { 1280, 720 };
    constexpr static inline uint32_t MaxFramesInFlight = 5;
    static constexpr std::string_view BuildConfigName = PATH_TRACER_BUILD_CONFIG_NAME;
    static constexpr uint32_t CiFramesBeforeCapture = 3u;
    static constexpr std::string_view RuntimeConfigFilename = "path_tracer.runtime.json";
    static inline std::string DefaultImagePathsFile = "envmap/envmap_2.exr";
    // static inline std::string DefaultImagePathsFile = "Ditt-Reference-Scenes/test_scenes/hard-scene/24_sunsky_0_2.exr";

  public:
    inline HLSLComputePathtracer(const path& _localInputCWD, const path& _localOutputCWD, const path& _sharedInputCWD, const path& _sharedOutputCWD)
      : IApplicationFramework(_localInputCWD, _localOutputCWD, _sharedInputCWD, _sharedOutputCWD) {}

    inline bool isComputeOnly() const override { return false; }

    inline core::bitflag<system::ILogger::E_LOG_LEVEL> getLogLevelMask() override
    {
      return core::bitflag(system::ILogger::ELL_INFO) | system::ILogger::ELL_WARNING | system::ILogger::ELL_PERFORMANCE | system::ILogger::ELL_ERROR;
    }

    inline video::SPhysicalDeviceFeatures getPreferredDeviceFeatures() const override
    {
      auto retval = device_base_t::getPreferredDeviceFeatures();
      retval.pipelineExecutableInfo = true;
      return retval;
    }

    inline core::vector<video::SPhysicalDeviceFilter::SurfaceCompatibility> getSurfaces() const override
    {
      if (!m_surface)
      {
        {
          auto windowCallback = core::make_smart_refctd_ptr<CEventCallback>(smart_refctd_ptr(m_inputSystem), smart_refctd_ptr(m_logger));
          IWindow::SCreationParams params = {};
          params.callback = core::make_smart_refctd_ptr<nbl::video::ISimpleManagedSurface::ICallback>();
          params.width = WindowDimensions.x;
          params.height = WindowDimensions.y;
          params.x = 32;
          params.y = 32;
          params.flags = ui::IWindow::ECF_HIDDEN | IWindow::ECF_BORDERLESS | IWindow::ECF_RESIZABLE;
          params.windowCaption = "ComputeShaderPathtracer";
          params.callback = windowCallback;
          const_cast<std::remove_const_t<decltype(m_window)>&>(m_window) = m_winMgr->createWindow(std::move(params));
        }

        auto surface = CSurfaceVulkanWin32::create(smart_refctd_ptr(m_api), smart_refctd_ptr_static_cast<IWindowWin32>(m_window));
        const_cast<std::remove_const_t<decltype(m_surface)>&>(m_surface) = nbl::video::CSimpleResizeSurface<nbl::video::CDefaultSwapchainFramebuffers>::create(std::move(surface));
      }

      if (m_surface)
        return { {m_surface->getSurface()/*,EQF_NONE*/} };

      return {};
    }

    inline bool onAppInitialized(smart_refctd_ptr<ISystem>&& system) override
    {
      m_startupBeganAt = clock_t::now();

      // Init systems
      {
        m_inputSystem = make_smart_refctd_ptr<InputSystem>(logger_opt_smart_ptr(smart_refctd_ptr(m_logger)));

        // Remember to call the base class initialization!
        if (!device_base_t::onAppInitialized(smart_refctd_ptr(system)))
          return false;
        if (!asset_base_t::onAppInitialized(std::move(system)))
          return false;

        m_semaphore = m_device->createSemaphore(m_realFrameIx);

        if (!m_semaphore)
          return logFail("Failed to create semaphore!");
      }
      
      auto sequenceFuture = std::async(std::launch::async,[this]()->auto
        {
          return CCachedOwenScrambledSequence::create({
            .cachePath = (sharedOutputCWD/CCachedOwenScrambledSequence::SCreationParams::DefaultFilename).string(),
            .assMan = m_assetMgr.get(),
            .header = {.maxSamplesLog2 = MaxSamplesLog2,.maxDimensions = 0x6u<<MaxDepthLog2}
          });
        }
      );

      if (!parseCommandLine())
        return false;
      applyEarlyCommandLineOverrides();
      // Create renderpass and init surface
      nbl::video::IGPURenderpass* renderpass;
      {
        ISwapchain::SCreationParams swapchainParams = { .surface = smart_refctd_ptr<ISurface>(m_surface->getSurface()) };
        if (!swapchainParams.deduceFormat(m_physicalDevice))
          return logFail("Could not choose a Surface Format for the Swapchain!");

        const static IGPURenderpass::SCreationParams::SSubpassDependency dependencies[] =
        {
          {
            .srcSubpass = IGPURenderpass::SCreationParams::SSubpassDependency::External,
            .dstSubpass = 0,
            .memoryBarrier =
            {
              .srcStageMask = asset::PIPELINE_STAGE_FLAGS::COPY_BIT,
              .srcAccessMask = asset::ACCESS_FLAGS::TRANSFER_WRITE_BIT,
              .dstStageMask = asset::PIPELINE_STAGE_FLAGS::COLOR_ATTACHMENT_OUTPUT_BIT,
              .dstAccessMask = asset::ACCESS_FLAGS::COLOR_ATTACHMENT_WRITE_BIT
            }
          },
          {
            .srcSubpass = 0,
            .dstSubpass = IGPURenderpass::SCreationParams::SSubpassDependency::External,
            .memoryBarrier =
            {
              .srcStageMask = asset::PIPELINE_STAGE_FLAGS::COLOR_ATTACHMENT_OUTPUT_BIT,
              .srcAccessMask = asset::ACCESS_FLAGS::COLOR_ATTACHMENT_WRITE_BIT
            }
          },
          IGPURenderpass::SCreationParams::DependenciesEnd
        };

        auto scResources = std::make_unique<CDefaultSwapchainFramebuffers>(m_device.get(), swapchainParams.surfaceFormat.format, dependencies);
        renderpass = scResources->getRenderpass();

        if (!renderpass)
          return logFail("Failed to create Renderpass!");

        auto gQueue = getGraphicsQueue();
        if (!m_surface || !m_surface->init(gQueue, std::move(scResources), swapchainParams.sharedParams))
          return logFail("Could not create Window & Surface or initialize the Surface!");
      }
      // Create command pool and buffers
      {
        auto gQueue = getGraphicsQueue();
        m_cmdPool = m_device->createCommandPool(gQueue->getFamilyIndex(), IGPUCommandPool::CREATE_FLAGS::RESET_COMMAND_BUFFER_BIT);
        if (!m_cmdPool)
          return logFail("Couldn't create Command Pool!");

        if (!m_cmdPool->createCommandBuffers(IGPUCommandPool::BUFFER_LEVEL::PRIMARY, { m_cmdBufs.data(), MaxFramesInFlight }))
          return logFail("Couldn't create Command Buffer!");
      }
      {
        m_scratchSemaphore = m_device->createSemaphore(0);
        if (!m_scratchSemaphore)
          return logFail("Could not create Scratch Semaphore");
        m_scratchSemaphore->setObjectDebugName("Scratch Semaphore");
        m_intendedSubmit.queue = getGraphicsQueue();
        m_intendedSubmit.waitSemaphores = {};
        m_intendedSubmit.scratchCommandBuffers = {};
        m_intendedSubmit.scratchSemaphore = {
          .semaphore = m_scratchSemaphore.get(),
          .value = 0,
          .stageMask = PIPELINE_STAGE_FLAGS::ALL_TRANSFER_BITS
        };
      }
      initializePipelineCache();
      ISampler::SParams samplerParams = {
        .AnisotropicFilter = 0
      };
      auto defaultSampler = m_device->createSampler(samplerParams);

      // Create descriptors and pipeline for the pathtracer
      {
        auto convertDSLayoutCPU2GPU = [&](smart_refctd_ptr<ICPUDescriptorSetLayout> cpuLayout) {
          auto converter = CAssetConverter::create({ .device = m_device.get() });
          CAssetConverter::SInputs inputs = {};
          inputs.readCache = converter.get();
          inputs.logger = m_logger.get();
          CAssetConverter::SConvertParams params = {};
          params.utilities = m_utils.get();

          std::get<CAssetConverter::SInputs::asset_span_t<ICPUDescriptorSetLayout>>(inputs.assets) = { &cpuLayout.get(),1 };
          // don't need to assert that we don't need to provide patches since layouts are not patchable
          //assert(true);
          auto reservation = converter->reserve(inputs);
          // the `.value` is just a funny way to make the `smart_refctd_ptr` copyable
          auto gpuLayout = reservation.getGPUObjects<ICPUDescriptorSetLayout>().front().value;
          if (!gpuLayout) {
            m_logger->log("Failed to convert %s into an IGPUDescriptorSetLayout handle", ILogger::ELL_ERROR);
            std::exit(-1);
          }

          return gpuLayout;
          };
        auto convertDSCPU2GPU = [&](smart_refctd_ptr<ICPUDescriptorSet> cpuDS) {
          auto converter = CAssetConverter::create({ .device = m_device.get() });
          CAssetConverter::SInputs inputs = {};
          inputs.readCache = converter.get();
          inputs.logger = m_logger.get();
          CAssetConverter::SConvertParams params = {};
          params.utilities = m_utils.get();

          std::get<CAssetConverter::SInputs::asset_span_t<ICPUDescriptorSet>>(inputs.assets) = { &cpuDS.get(), 1 };
          // don't need to assert that we don't need to provide patches since layouts are not patchable
          //assert(true);
          auto reservation = converter->reserve(inputs);
          // the `.value` is just a funny way to make the `smart_refctd_ptr` copyable
          auto gpuDS = reservation.getGPUObjects<ICPUDescriptorSet>().front().value;
          if (!gpuDS) {
            m_logger->log("Failed to convert %s into an IGPUDescriptorSet handle", ILogger::ELL_ERROR);
            std::exit(-1);
          }

          return gpuDS;
          };

        std::array<ICPUDescriptorSetLayout::SBinding, 6> descriptorSetBindings = {};
        std::array<IGPUDescriptorSetLayout::SBinding, 1> presentDescriptorSetBindings;

        descriptorSetBindings[0] = {
          .binding = 0u,
          .type = nbl::asset::IDescriptor::E_TYPE::ET_COMBINED_IMAGE_SAMPLER,
          .createFlags = ICPUDescriptorSetLayout::SBinding::E_CREATE_FLAGS::ECF_NONE,
          .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
          .count = 1u,
          .immutableSamplers = nullptr
        };
        descriptorSetBindings[1] = {
          .binding = 1u,
          .type = nbl::asset::IDescriptor::E_TYPE::ET_COMBINED_IMAGE_SAMPLER,
          .createFlags = ICPUDescriptorSetLayout::SBinding::E_CREATE_FLAGS::ECF_NONE,
          .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
          .count = 1u,
          .immutableSamplers = nullptr
        };
        descriptorSetBindings[2] = {
          .binding = 2u,
          .type = nbl::asset::IDescriptor::E_TYPE::ET_COMBINED_IMAGE_SAMPLER,
          .createFlags = ICPUDescriptorSetLayout::SBinding::E_CREATE_FLAGS::ECF_NONE,
          .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
          .count = 1u,
          .immutableSamplers = nullptr
        };
        descriptorSetBindings[3] = {
          .binding = 3u,
          .type = nbl::asset::IDescriptor::E_TYPE::ET_COMBINED_IMAGE_SAMPLER,
          .createFlags = ICPUDescriptorSetLayout::SBinding::E_CREATE_FLAGS::ECF_NONE,
          .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
          .count = 1u,
          .immutableSamplers = nullptr
        };
        descriptorSetBindings[4] = {
          .binding = 4u,
          .type = nbl::asset::IDescriptor::E_TYPE::ET_STORAGE_IMAGE,
          .createFlags = ICPUDescriptorSetLayout::SBinding::E_CREATE_FLAGS::ECF_NONE,
          .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
          .count = 1u,
          .immutableSamplers = nullptr
        };
        descriptorSetBindings[5] = {
          .binding = 5u,
          .type = nbl::asset::IDescriptor::E_TYPE::ET_STORAGE_IMAGE,
          .createFlags = ICPUDescriptorSetLayout::SBinding::E_CREATE_FLAGS::ECF_NONE,
          .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
          .count = 1u,
          .immutableSamplers = nullptr
        };

        presentDescriptorSetBindings[0] = {
          .binding = 0u,
          .type = nbl::asset::IDescriptor::E_TYPE::ET_COMBINED_IMAGE_SAMPLER,
          .createFlags = ICPUDescriptorSetLayout::SBinding::E_CREATE_FLAGS::ECF_NONE,
          .stageFlags = IShader::E_SHADER_STAGE::ESS_FRAGMENT,
          .count = 1u,
          .immutableSamplers = &defaultSampler
        };

        auto cpuDescriptorSetLayout = make_smart_refctd_ptr<ICPUDescriptorSetLayout>(descriptorSetBindings);

        auto gpuDescriptorSetLayout = convertDSLayoutCPU2GPU(cpuDescriptorSetLayout);
        auto gpuPresentDescriptorSetLayout = m_device->createDescriptorSetLayout(presentDescriptorSetBindings);

        auto cpuDescriptorSet = make_smart_refctd_ptr<ICPUDescriptorSet>(std::move(cpuDescriptorSetLayout));

        m_descriptorSet = convertDSCPU2GPU(cpuDescriptorSet);

        smart_refctd_ptr<IDescriptorPool> presentDSPool;
        {
          const video::IGPUDescriptorSetLayout* const layouts[] = { gpuPresentDescriptorSetLayout.get() };
          const uint32_t setCounts[] = { 1u };
          presentDSPool = m_device->createDescriptorPoolForDSLayouts(IDescriptorPool::E_CREATE_FLAGS::ECF_NONE, layouts, setCounts);
        }
        m_presentDescriptorSet = presentDSPool->createDescriptorSet(gpuPresentDescriptorSetLayout);

        const uint32_t deviceMinSubgroupSize = m_device->getPhysicalDevice()->getLimits().minSubgroupSize;
        m_requiredSubgroupSize = static_cast<IPipelineBase::SUBGROUP_SIZE>(hlsl::log2(float(deviceMinSubgroupSize)));

        {
          const nbl::asset::SPushConstantRange pcRange = {
            .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
            .offset = 0,
            .size = sizeof(RenderPushConstants)
          };
          m_renderPipelineLayout = m_device->createPipelineLayout(
            { &pcRange, 1 },
            core::smart_refctd_ptr(gpuDescriptorSetLayout),
            nullptr,
            nullptr,
            nullptr
          );
          if (!m_renderPipelineLayout)
            return logFail("Failed to create Pathtracing pipeline layout");
        }

        {
          const nbl::asset::SPushConstantRange pcRange = {
            .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
            .offset = 0,
            .size = sizeof(RenderRWMCPushConstants)
          };
          m_rwmcRenderPipelineLayout = m_device->createPipelineLayout(
            { &pcRange, 1 },
            core::smart_refctd_ptr(gpuDescriptorSetLayout),
            nullptr,
            nullptr,
            nullptr
          );
          if (!m_rwmcRenderPipelineLayout)
            return logFail("Failed to create RWMC Pathtracing pipeline layout");
        }

        {
          const nbl::asset::SPushConstantRange pcRange = {
            .stageFlags = IShader::E_SHADER_STAGE::ESS_COMPUTE,
            .offset = 0u,
            .size = sizeof(ResolvePushConstants)
          };
          m_resolvePipelineState.layout = m_device->createPipelineLayout(
            { &pcRange, 1 },
            core::smart_refctd_ptr(gpuDescriptorSetLayout)
          );
          if (!m_resolvePipelineState.layout)
            return logFail("Failed to create resolve pipeline layout");
        }

        const auto ensureRenderShaderLoaded = [this](const E_LIGHT_GEOMETRY geometry, const bool rwmc) -> bool
        {
          auto& shaderSlot = m_renderPipelines.getShaders(rwmc)[geometry];
          if (shaderSlot)
            return true;
          shaderSlot = loadRenderShader(geometry, rwmc);
          return static_cast<bool>(shaderSlot);
        };
        const auto ensureResolveShaderLoaded = [this]() -> bool
        {
          if (m_resolvePipelineState.shader)
            return true;
          m_resolvePipelineState.shader = loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.compute.resolve")>();
          return static_cast<bool>(m_resolvePipelineState.shader);
        };

        const auto startupGeometry = static_cast<E_LIGHT_GEOMETRY>(guiControlled.PTPipeline);
        if (!ensureRenderShaderLoaded(startupGeometry, guiControlled.useRWMC))
          return logFail("Failed to load current precompiled compute shader variant");
        if (guiControlled.useRWMC && !ensureResolveShaderLoaded())
          return logFail("Failed to load precompiled resolve compute shader");

        ensureRenderPipeline(
          startupGeometry,
          guiControlled.useRWMC,
          static_cast<E_POLYGON_METHOD>(guiControlled.polygonMethod)
        );
        if (guiControlled.useRWMC)
          ensureResolvePipeline();

        for (auto geometry = 0u; geometry < ELG_COUNT; ++geometry)
        {
          for (const auto rwmc : { false, true })
          {
            if (!ensureRenderShaderLoaded(static_cast<E_LIGHT_GEOMETRY>(geometry), rwmc))
              return logFail("Failed to load precompiled compute shader variant");
          }
        }
        if (!ensureResolveShaderLoaded())
          return logFail("Failed to load precompiled resolve compute shader");

        // Create graphics pipeline
        {
          auto scRes = static_cast<CDefaultSwapchainFramebuffers*>(m_surface->getSwapchainResources());
          ext::FullScreenTriangle::ProtoPipeline fsTriProtoPPln(m_assetMgr.get(), m_device.get(), m_logger.get());
          if (!fsTriProtoPPln)
            return logFail("Failed to create Full Screen Triangle protopipeline or load its vertex shader!");

          auto fragmentShader = loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.misc")>();
          if (!fragmentShader)
            return logFail("Failed to Load and Compile Fragment Shader: lumaMeterShader!");

          const IGPUPipelineBase::SShaderSpecInfo fragSpec = {
            .shader = fragmentShader.get(),
              .entryPoint = "main"
          };

          auto presentLayout = m_device->createPipelineLayout(
            {},
            core::smart_refctd_ptr(gpuPresentDescriptorSetLayout),
            nullptr,
            nullptr,
            nullptr
          );
          m_presentPipeline = fsTriProtoPPln.createPipeline(fragSpec, presentLayout.get(), scRes->getRenderpass(), 0u, {}, hlsl::SurfaceTransform::FLAG_BITS::IDENTITY_BIT, m_pipelineCache.object.get());
          if (!m_presentPipeline)
            return logFail("Could not create Graphics Pipeline!");
          m_pipelineCache.dirty = true;

        }
      }

      // load CPUImages and convert to GPUImages
      smart_refctd_ptr<IGPUImage> envMap, scrambleMap;
      {
        auto convertImgCPU2GPU = [&](std::span<ICPUImage*> cpuImgs) {
          auto queue = getGraphicsQueue();
          auto cmdbuf = m_cmdBufs[0].get();
          cmdbuf->reset(IGPUCommandBuffer::RESET_FLAGS::NONE);
          std::array<IQueue::SSubmitInfo::SCommandBufferInfo, 1> commandBufferInfo = { cmdbuf };
          core::smart_refctd_ptr<ISemaphore> imgFillSemaphore = m_device->createSemaphore(0);
          imgFillSemaphore->setObjectDebugName("Image Fill Semaphore");

          auto converter = CAssetConverter::create({ .device = m_device.get() });
          // We don't want to generate mip-maps for these images, to ensure that we must override the default callbacks.
          struct SInputs final : CAssetConverter::SInputs
          {
            // we also need to override this to have concurrent sharing
            inline std::span<const uint32_t> getSharedOwnershipQueueFamilies(const size_t groupCopyID, const asset::ICPUImage* buffer, const CAssetConverter::patch_t<asset::ICPUImage>& patch) const override
            {
              if (familyIndices.size() > 1)
                return familyIndices;
              return {};
            }

            inline uint8_t getMipLevelCount(const size_t groupCopyID, const ICPUImage* image, const CAssetConverter::patch_t<asset::ICPUImage>& patch) const override
            {
              return image->getCreationParameters().mipLevels;
            }
            inline uint16_t needToRecomputeMips(const size_t groupCopyID, const ICPUImage* image, const CAssetConverter::patch_t<asset::ICPUImage>& patch) const override
            {
              return 0b0u;
            }

            std::vector<uint32_t> familyIndices;
          } inputs = {};
          inputs.readCache = converter.get();
          inputs.logger = m_logger.get();
          {
            const core::set<uint32_t> uniqueFamilyIndices = { queue->getFamilyIndex(), queue->getFamilyIndex() };
            inputs.familyIndices = { uniqueFamilyIndices.begin(),uniqueFamilyIndices.end() };
          }
          // scratch command buffers for asset converter transfer commands
          SIntendedSubmitInfo transfer = {
            .queue = queue,
            .waitSemaphores = {},
            .prevCommandBuffers = {},
            .scratchCommandBuffers = commandBufferInfo,
            .scratchSemaphore = {
              .semaphore = imgFillSemaphore.get(),
              .value = 0,
              // because of layout transitions
              .stageMask = PIPELINE_STAGE_FLAGS::ALL_COMMANDS_BITS
            }
          };
          // as per the `SIntendedSubmitInfo` one commandbuffer must be begun
          cmdbuf->begin(IGPUCommandBuffer::USAGE::ONE_TIME_SUBMIT_BIT);
          // Normally we'd have to inherit and override the `getFinalOwnerQueueFamily` callback to ensure that the
          // compute queue becomes the owner of the buffers and images post-transfer, but in this example we use concurrent sharing
          CAssetConverter::SConvertParams params = {};
          params.transfer = &transfer;
          params.utilities = m_utils.get();

          std::get<CAssetConverter::SInputs::asset_span_t<ICPUImage>>(inputs.assets) = cpuImgs;
          // assert that we don't need to provide patches
          assert(cpuImgs[0]->getImageUsageFlags().hasFlags(ICPUImage::E_USAGE_FLAGS::EUF_SAMPLED_BIT));
          auto reservation = converter->reserve(inputs);
          // the `.value` is just a funny way to make the `smart_refctd_ptr` copyable
          auto gpuImgs = reservation.getGPUObjects<ICPUImage>();
          for (auto& gpuImg : gpuImgs) {
            if (!gpuImg) {
              m_logger->log("Failed to convert %s into an IGPUImage handle", ILogger::ELL_ERROR, DefaultImagePathsFile);
              std::exit(-1);
            }
          }

          // and launch the conversions
          // m_api->startCapture();
          auto result = reservation.convert(params);
          // m_api->endCapture();
          if (!result.blocking() && result.copy() != IQueue::RESULT::SUCCESS) {
            m_logger->log("Failed to record or submit conversions", ILogger::ELL_ERROR);
            std::exit(-1);
          }

          envMap = gpuImgs[0].value;
          scrambleMap = gpuImgs[1].value;
        };

        smart_refctd_ptr<ICPUImage> envMapCPU, scrambleMapCPU;
        {
          IAssetLoader::SAssetLoadParams lp;
          lp.workingDirectory = this->sharedInputCWD;
          SAssetBundle bundle = m_assetMgr->getAsset(DefaultImagePathsFile, lp);
          if (bundle.getContents().empty()) {
            m_logger->log("Couldn't load an asset.", ILogger::ELL_ERROR);
            std::exit(-1);
          }

          envMapCPU = IAsset::castDown<ICPUImage>(bundle.getContents()[0]);
          if (!envMapCPU) {
            m_logger->log("Couldn't load an asset.", ILogger::ELL_ERROR);
            std::exit(-1);
          }
        };
        {
          asset::ICPUImage::SCreationParams info;
          info.format = asset::E_FORMAT::EF_R32G32_UINT;
          info.type = asset::ICPUImage::ET_2D;
          auto extent = envMapCPU->getCreationParameters().extent;
          info.extent.width = extent.width;
          info.extent.height = extent.height;
          info.extent.depth = 1u;
          info.mipLevels = 1u;
          info.arrayLayers = 1u;
          info.samples = asset::ICPUImage::E_SAMPLE_COUNT_FLAGS::ESCF_1_BIT;
          info.flags = static_cast<asset::IImage::E_CREATE_FLAGS>(0u);
          info.usage = asset::IImage::EUF_TRANSFER_SRC_BIT | asset::IImage::EUF_SAMPLED_BIT;

          scrambleMapCPU = ICPUImage::create(std::move(info));
          const uint32_t texelFormatByteSize = getTexelOrBlockBytesize(scrambleMapCPU->getCreationParameters().format);
          const uint32_t texelBufferSize = scrambleMapCPU->getImageDataSizeInBytes();
          auto texelBuffer = ICPUBuffer::create({ texelBufferSize });

          core::RandomSampler rng(0xbadc0ffeu);
          auto out = reinterpret_cast<uint32_t*>(texelBuffer->getPointer());
          for (auto index = 0u; index < texelBufferSize / 4; index++) {
            out[index] = rng.nextSample();
          }

          auto regions = core::make_refctd_dynamic_array<core::smart_refctd_dynamic_array<ICPUImage::SBufferCopy>>(1u);
          ICPUImage::SBufferCopy& region = regions->front();
          region.imageSubresource.aspectMask = IImage::E_ASPECT_FLAGS::EAF_COLOR_BIT;
          region.imageSubresource.mipLevel = 0u;
          region.imageSubresource.baseArrayLayer = 0u;
          region.imageSubresource.layerCount = 1u;
          region.bufferOffset = 0u;
          region.bufferRowLength = IImageAssetHandlerBase::calcPitchInBlocks(extent.width, texelFormatByteSize);
          region.bufferImageHeight = 0u;
          region.imageOffset = { 0u, 0u, 0u };
          region.imageExtent = scrambleMapCPU->getCreationParameters().extent;

          scrambleMapCPU->setBufferAndRegions(std::move(texelBuffer), regions);

          // programmatically user-created IPreHashed need to have their hash computed (loaders do it while loading)
          scrambleMapCPU->setContentHash(scrambleMapCPU->computeContentHash());
        }

        std::array<ICPUImage*, 2> cpuImgs = { envMapCPU.get(), scrambleMapCPU.get() };
        convertImgCPU2GPU(cpuImgs);
      }

      // create views for textures
      {
        auto createHDRIImage = [this](const asset::E_FORMAT colorFormat, const uint32_t width, const uint32_t height, const bool useCascadeCreationParameters = false) -> smart_refctd_ptr<IGPUImage> {
          IGPUImage::SCreationParams imgInfo;
          imgInfo.format = colorFormat;
          imgInfo.type = IGPUImage::ET_2D;
          imgInfo.extent.width = width;
          imgInfo.extent.height = height;
          imgInfo.extent.depth = 1u;
          imgInfo.mipLevels = 1u;
          imgInfo.samples = IGPUImage::ESCF_1_BIT;
          imgInfo.flags = static_cast<asset::IImage::E_CREATE_FLAGS>(0u);

          if (!useCascadeCreationParameters)
          {
            imgInfo.arrayLayers = 1u;
            imgInfo.usage = asset::IImage::EUF_STORAGE_BIT | asset::IImage::EUF_TRANSFER_DST_BIT | asset::IImage::EUF_TRANSFER_SRC_BIT | asset::IImage::EUF_SAMPLED_BIT;
          }
          else
          {
            imgInfo.arrayLayers = CascadeCount;
            imgInfo.usage = asset::IImage::EUF_STORAGE_BIT;
          }

          auto image = m_device->createImage(std::move(imgInfo));
          auto imageMemReqs = image->getMemoryReqs();
          imageMemReqs.memoryTypeBits &= m_device->getPhysicalDevice()->getDeviceLocalMemoryTypeBits();
          m_device->allocate(imageMemReqs, { image.get() });

          return image;
        };
        auto createHDRIImageView = [this](smart_refctd_ptr<IGPUImage> img, const uint32_t imageArraySize = 1u, const IGPUImageView::E_TYPE imageViewType = IGPUImageView::ET_2D) -> smart_refctd_ptr<IGPUImageView>
        {
          auto format = img->getCreationParameters().format;
          IGPUImageView::SCreationParams imgViewInfo;
          imgViewInfo.image = std::move(img);
          imgViewInfo.format = format;
          imgViewInfo.flags = static_cast<IGPUImageView::E_CREATE_FLAGS>(0u);
          imgViewInfo.subresourceRange.aspectMask = IImage::E_ASPECT_FLAGS::EAF_COLOR_BIT;
          imgViewInfo.subresourceRange.baseArrayLayer = 0u;
          imgViewInfo.subresourceRange.baseMipLevel = 0u;
          imgViewInfo.subresourceRange.levelCount = 1u;
          imgViewInfo.viewType = imageViewType;

          imgViewInfo.subresourceRange.layerCount = imageArraySize;

          return m_device->createImageView(std::move(imgViewInfo));
        };

        auto params = envMap->getCreationParameters();
        auto extent = params.extent;

        envMap->setObjectDebugName("Env Map");
        m_envMapView = createHDRIImageView(envMap, 1, IGPUImageView::ET_2D_ARRAY);
        m_envMapView->setObjectDebugName("Env Map View"); 

        scrambleMap->setObjectDebugName("Scramble Map");
        m_scrambleView = createHDRIImageView(scrambleMap);
        m_scrambleView->setObjectDebugName("Scramble Map View");

        auto outImg = createHDRIImage(asset::E_FORMAT::EF_R16G16B16A16_SFLOAT, WindowDimensions.x, WindowDimensions.y);
        outImg->setObjectDebugName("Output Image");
        m_outImgView = createHDRIImageView(outImg, 1, IGPUImageView::ET_2D_ARRAY);
        m_outImgView->setObjectDebugName("Output Image View");

        auto cascade = createHDRIImage(asset::E_FORMAT::EF_R16G16B16A16_SFLOAT, WindowDimensions.x, WindowDimensions.y, true);
        cascade->setObjectDebugName("Cascade");
        m_cascadeView = createHDRIImageView(cascade, CascadeCount, IGPUImageView::ET_2D_ARRAY);
        m_cascadeView->setObjectDebugName("Cascade View");
      }

      // Create EnvmapWarpGenerator
      {
        m_device->waitIdle();
        CEnvmapWarpGenerator::SCreationParameters params;
        params.utilities = m_utils;
        params.assetManager = m_assetMgr;
        m_envmapWarpGenerator = video::CEnvmapWarpGenerator::create(std::move(params));
        m_session = m_envmapWarpGenerator->createSession(core::smart_refctd_ptr(m_envMapView));
        auto cmdbuf = m_cmdBufs[0].get();
        cmdbuf->reset(IGPUCommandBuffer::RESET_FLAGS::NONE);
        cmdbuf->begin(IGPUCommandBuffer::USAGE::ONE_TIME_SUBMIT_BIT);
        auto prevBarriers = std::array{
          m_session->getEnvMapPrevBarrier(
            PIPELINE_STAGE_FLAGS::ALL_COMMANDS_BITS,
            ACCESS_FLAGS::MEMORY_READ_BITS,
            IGPUImage::LAYOUT::READ_ONLY_OPTIMAL
          )
        };
        cmdbuf->pipelineBarrier(EDF_NONE, { .imgBarriers = prevBarriers });
        m_session->computeWarpMap(cmdbuf);
        auto outputBarriers = m_session->getOutputMapNextBarrier(
          PIPELINE_STAGE_FLAGS::ALL_COMMANDS_BITS,
          ACCESS_FLAGS::MEMORY_READ_BITS,
          IGPUImage::LAYOUT::READ_ONLY_OPTIMAL
        );
        auto nextBarriers = std::array{
          m_session->getEnvMapNextBarrier(
            PIPELINE_STAGE_FLAGS::ALL_COMMANDS_BITS,
            ACCESS_FLAGS::MEMORY_READ_BITS,
            IGPUImage::LAYOUT::READ_ONLY_OPTIMAL
          ),
          outputBarriers[0],
          outputBarriers[1],
        };
        cmdbuf->pipelineBarrier(EDF_NONE, { .imgBarriers = nextBarriers });
        cmdbuf->end();
        const auto semaphore = m_device->createSemaphore(0);
        const IQueue::SSubmitInfo::SSemaphoreInfo warpmapComputed[] =
        {
          {
            .semaphore = semaphore.get(),
            .value = 1,
            .stageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT
          }
        };
        const IQueue::SSubmitInfo::SCommandBufferInfo commandBuffers[] =
        {
          { .cmdbuf = cmdbuf }
        };
        const IQueue::SSubmitInfo submitInfo[] = {
          {
            .commandBuffers = commandBuffers,
            .signalSemaphores = warpmapComputed
          } 
        };
        auto queue = getGraphicsQueue();

        // m_api->startCapture();
        queue->submit(submitInfo);
        // m_api->endCapture();

        const ISemaphore::SWaitInfo waitInfo[] = {
          ISemaphore::SWaitInfo{
            .semaphore = semaphore.get(),
            .value = 1
          }
        };
        m_device->blockForSemaphores(waitInfo);
        m_lumaMapView = m_session->getLumaMapView();
        m_warpMapView = m_session->getWarpMapView();
      }

      // Update Descriptors
      {
        ISampler::SParams samplerParams0 = {
          ISampler::E_TEXTURE_CLAMP::ETC_CLAMP_TO_EDGE,
          ISampler::E_TEXTURE_CLAMP::ETC_CLAMP_TO_EDGE,
          ISampler::E_TEXTURE_CLAMP::ETC_CLAMP_TO_EDGE,
          ISampler::ETBC_FLOAT_OPAQUE_BLACK,
          ISampler::ETF_LINEAR,
          ISampler::ETF_LINEAR,
          ISampler::ESMM_LINEAR,
          0u,
          false,
          ECO_ALWAYS
        };
        auto sampler0 = m_device->createSampler(samplerParams0);
        ISampler::SParams samplerParams1 = {
          ISampler::E_TEXTURE_CLAMP::ETC_CLAMP_TO_EDGE,
          ISampler::E_TEXTURE_CLAMP::ETC_CLAMP_TO_EDGE,
          ISampler::E_TEXTURE_CLAMP::ETC_CLAMP_TO_EDGE,
          ISampler::ETBC_INT_OPAQUE_BLACK,
          ISampler::ETF_NEAREST,
          ISampler::ETF_NEAREST,
          ISampler::ESMM_NEAREST,
          0u,
          false,
          ECO_ALWAYS
        };
        auto sampler1 = m_device->createSampler(samplerParams1);

        // TODO(kevinyu): Think what the sampler should be for lumaMap and warpMap
        auto lumaSampler = sampler1;
        auto warpSampler = sampler0;

        std::array<IGPUDescriptorSet::SDescriptorInfo, 7> writeDSInfos = {};
        writeDSInfos[0].desc = m_envMapView;
        // ISampler::SParams samplerParams = { ISampler::ETC_CLAMP_TO_EDGE, ISampler::ETC_CLAMP_TO_EDGE, ISampler::ETC_CLAMP_TO_EDGE, ISampler::ETBC_FLOAT_OPAQUE_BLACK, ISampler::ETF_LINEAR, ISampler::ETF_LINEAR, ISampler::ESMM_LINEAR, 0u, false, ECO_ALWAYS };
        writeDSInfos[0].info.combinedImageSampler.sampler = sampler0;
        writeDSInfos[0].info.combinedImageSampler.imageLayout = asset::IImage::LAYOUT::READ_ONLY_OPTIMAL;

        writeDSInfos[1].desc = m_scrambleView;
        // ISampler::SParams samplerParams = { ISampler::ETC_CLAMP_TO_EDGE, ISampler::ETC_CLAMP_TO_EDGE, ISampler::ETC_CLAMP_TO_EDGE, ISampler::ETBC_INT_OPAQUE_BLACK, ISampler::ETF_NEAREST, ISampler::ETF_NEAREST, ISampler::ESMM_NEAREST, 0u, false, ECO_ALWAYS };
        writeDSInfos[1].info.combinedImageSampler.sampler = sampler1;
        writeDSInfos[1].info.combinedImageSampler.imageLayout = asset::IImage::LAYOUT::READ_ONLY_OPTIMAL;

        writeDSInfos[2].desc = m_lumaMapView;
        writeDSInfos[2].info.combinedImageSampler.sampler = lumaSampler;
        writeDSInfos[2].info.combinedImageSampler.imageLayout = IImage::LAYOUT::READ_ONLY_OPTIMAL;

        writeDSInfos[3].desc = m_warpMapView;
        writeDSInfos[3].info.combinedImageSampler.sampler = warpSampler;
        writeDSInfos[3].info.combinedImageSampler.imageLayout = IImage::LAYOUT::READ_ONLY_OPTIMAL;

        writeDSInfos[4].desc = m_outImgView;
        writeDSInfos[4].info.image.imageLayout = IImage::LAYOUT::GENERAL;

        writeDSInfos[5].desc = m_cascadeView;
        writeDSInfos[5].info.image.imageLayout = IImage::LAYOUT::GENERAL;

        writeDSInfos[6].desc = m_outImgView;
        writeDSInfos[6].info.image.imageLayout = IImage::LAYOUT::READ_ONLY_OPTIMAL;

        std::array<IGPUDescriptorSet::SWriteDescriptorSet, 7> writeDescriptorSets = {};
        // TODO: Don't use magic number 6
        for (uint32_t i = 0; i < 6; i++)
        {
          writeDescriptorSets[i] = {
            .dstSet = m_descriptorSet.get(),
            .binding = i,
            .arrayElement = 0u,
            .count = 1u,
            .info = &writeDSInfos[i]
          };
        }
        writeDescriptorSets[6] = {
            .dstSet = m_presentDescriptorSet.get(),
            .binding = 0,
            .arrayElement = 0u,
            .count = 1u,
            .info = &writeDSInfos[6]
        };

        m_device->updateDescriptorSets(writeDescriptorSets, {});
      }

      // Create ui descriptors
      {
        using binding_flags_t = IGPUDescriptorSetLayout::SBinding::E_CREATE_FLAGS;
        {
          IGPUSampler::SParams params;
          params.AnisotropicFilter = 1u;
          params.TextureWrapU = ISampler::E_TEXTURE_CLAMP::ETC_REPEAT;
          params.TextureWrapV = ISampler::E_TEXTURE_CLAMP::ETC_REPEAT;
          params.TextureWrapW = ISampler::E_TEXTURE_CLAMP::ETC_REPEAT;

          m_ui.samplers.gui = m_device->createSampler(params);
          m_ui.samplers.gui->setObjectDebugName("Nabla IMGUI UI Sampler");
        }

        std::array<core::smart_refctd_ptr<IGPUSampler>, 69u> immutableSamplers;
        for (auto& it : immutableSamplers)
          it = smart_refctd_ptr(m_ui.samplers.scene);

        immutableSamplers[nbl::ext::imgui::UI::FontAtlasTexId] = smart_refctd_ptr(m_ui.samplers.gui);

        nbl::ext::imgui::UI::SCreationParameters params;

        params.resources.texturesInfo = { .setIx = 0u, .bindingIx = 0u };
        params.resources.samplersInfo = { .setIx = 0u, .bindingIx = 1u };
        params.assetManager = m_assetMgr;
        params.pipelineCache = m_pipelineCache.object;
        params.pipelineLayout = nbl::ext::imgui::UI::createDefaultPipelineLayout(m_utils->getLogicalDevice(), params.resources.texturesInfo, params.resources.samplersInfo, MaxUITextureCount);
        params.renderpass = smart_refctd_ptr<IGPURenderpass>(renderpass);
        params.streamingBuffer = nullptr;
        params.subpassIx = 0u;
        params.transfer = getTransferUpQueue();
        params.utilities = m_utils;
        params.spirv = nbl::ext::imgui::UI::SCreationParameters::PrecompiledShaders{
          .vertex = loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.misc")>(),
          .fragment = loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.misc")>()
        };
        if (!params.spirv->vertex || !params.spirv->fragment)
          return logFail("Failed to load precompiled ImGui shaders");
        {
          m_ui.manager = ext::imgui::UI::create(std::move(params));
          if (m_ui.manager)
            m_pipelineCache.dirty = true;

          // note that we use default layout provided by our extension, but you are free to create your own by filling nbl::ext::imgui::UI::S_CREATION_PARAMETERS::resources
          const auto* descriptorSetLayout = m_ui.manager->getPipeline()->getLayout()->getDescriptorSetLayout(0u);
          const auto& params = m_ui.manager->getCreationParameters();

          IDescriptorPool::SCreateInfo descriptorPoolInfo = {};
          descriptorPoolInfo.maxDescriptorCount[static_cast<uint32_t>(asset::IDescriptor::E_TYPE::ET_SAMPLER)] = (uint32_t)nbl::ext::imgui::UI::DefaultSamplerIx::COUNT;
          descriptorPoolInfo.maxDescriptorCount[static_cast<uint32_t>(asset::IDescriptor::E_TYPE::ET_SAMPLED_IMAGE)] = MaxUITextureCount;
          descriptorPoolInfo.maxSets = 1u;
          descriptorPoolInfo.flags = IDescriptorPool::E_CREATE_FLAGS::ECF_UPDATE_AFTER_BIND_BIT;

          m_guiDescriptorSetPool = m_device->createDescriptorPool(std::move(descriptorPoolInfo));
          assert(m_guiDescriptorSetPool);

          m_guiDescriptorSetPool->createDescriptorSets(1u, &descriptorSetLayout, &m_ui.descriptorSet);
          assert(m_ui.descriptorSet);
        }
      }

      m_ui.manager->registerListener(
        [this]() -> void {
          ImGuiIO& io = ImGui::GetIO();
          ImGuizmo::SetOrthographic(false);
          ImGuizmo::BeginFrame();
          ImGuizmo::SetRect(ImGui::GetWindowPos().x, ImGui::GetWindowPos().y, ImGui::GetWindowWidth(), ImGui::GetWindowHeight());

          const auto aspectRatio = io.DisplaySize.x / io.DisplaySize.y;
          m_cameraProjection = hlsl::math::thin_lens::rhPerspectiveFovMatrix<float>(hlsl::radians(guiControlled.fov), aspectRatio, guiControlled.zNear, guiControlled.zFar);

          const ImGuiViewport* viewport = ImGui::GetMainViewport();
          const ImVec2 viewportPos = viewport->Pos;
          const ImVec2 viewportSize = viewport->Size;
          const ImGuiStyle& style = ImGui::GetStyle();
          const float panelMargin = 10.f;
          const auto currentGeometry = static_cast<E_LIGHT_GEOMETRY>(guiControlled.PTPipeline);
          const auto requestedMethod = static_cast<E_POLYGON_METHOD>(guiControlled.polygonMethod);
          const auto currentVariant = getRenderVariantInfo(currentGeometry, requestedMethod);
          const size_t readyRenderPipelines = getReadyRenderPipelineCount();
          const size_t totalRenderPipelines = getKnownRenderPipelineCount();
          const size_t readyTotalPipelines = readyRenderPipelines + (m_resolvePipelineState.pipeline ? 1ull : 0ull);
          const size_t totalKnownPipelines = totalRenderPipelines + 1ull;
          const size_t runningPipelineBuilds = getRunningPipelineBuildCount();
          const size_t queuedPipelineBuilds = m_pipelineCache.warmup.queue.size();
          const bool warmupInProgress = m_startupLog.hasPathtraceOutput && !m_pipelineCache.warmup.loggedComplete;
          const char* const effectiveEntryPoint = currentVariant.entryPoint;
          const auto& shaderNames = this_example::getLightGeometryNamePointers();
          const auto& polygonMethodNames = this_example::getPolygonMethodNamePointers();
          const auto& envMethodNames = this_example::getEnvMethodNamePointers();
          const std::string pipelineStatusText = !m_startupLog.hasPathtraceOutput ?
            "Building pipeline..." :
            (warmupInProgress ?
              ("Warmup " + std::to_string(readyTotalPipelines) + "/" + std::to_string(totalKnownPipelines)) :
              "All pipelines ready");
          const std::string cacheStateText = m_pipelineCache.loadedFromDisk ? "loaded from disk" : "cold start";
          const std::string trimCacheText = std::to_string(m_pipelineCache.trimmedShaders.loadedFromDiskCount + m_pipelineCache.trimmedShaders.generatedCount) + " ready";
          const std::string parallelismText = std::to_string(m_pipelineCache.warmup.budget);
          const std::string renderStateText = this_example::pt_ui::makeReadyText(readyTotalPipelines, totalKnownPipelines);
          const std::string warmupStateText = this_example::pt_ui::makeRunQueueText(runningPipelineBuilds, queuedPipelineBuilds);
          const std::string cursorText = "cursor " + std::to_string(static_cast<int>(io.MousePos.x)) + " " + std::to_string(static_cast<int>(io.MousePos.y));
          const this_example::pt_ui::SFloatSliderRow cameraFloatRows[] = {
            { "move", &guiControlled.moveSpeed, 0.1f, 10.f, "%.2f" },
            { "rotate", &guiControlled.rotateSpeed, 0.1f, 10.f, "%.2f" },
            { "fov", &guiControlled.fov, 20.f, 150.f, "%.0f" },
            { "zNear", &guiControlled.zNear, 0.1f, 100.f, "%.2f" },
            { "zFar", &guiControlled.zFar, 110.f, 10000.f, "%.0f" },
          };
          const this_example::pt_ui::SComboRow renderComboRows[] = {
            { "shader", &guiControlled.PTPipeline, shaderNames.data(), static_cast<int>(shaderNames.size()) },
            { "method", &guiControlled.polygonMethod, polygonMethodNames.data(), static_cast<int>(polygonMethodNames.size()) },
            { "env method", &guiControlled.envMethod, envMethodNames.data(), static_cast<int>(envMethodNames.size()) },
          };
          const this_example::pt_ui::SIntSliderRow renderIntRows[] = {
            { "spp", &guiControlled.spp, 1, (0x1u<<MaxSamplesLog2)-1 },
            { "depth", &guiControlled.depth, 1, (0x1u<<MaxDepthLog2)-1 },
          };
          const this_example::pt_ui::SCheckboxRow rwmcCheckboxRows[] = {
            { "enable", &guiControlled.useRWMC },
          };
          const this_example::pt_ui::SFloatSliderRow rwmcFloatRows[] = {
            { "start", &guiControlled.rwmcParams.start, 0.1f, 2.0f, "%.3f" },
            { "base", &guiControlled.rwmcParams.base, 1.001f, 3.0f, "%.3f" },
            { "min rel.", &guiControlled.rwmcParams.minReliableLuma, 0.005f, 2.0f, "%.3f" },
            { "kappa", &guiControlled.rwmcParams.kappa, 0.1f, 8.0f, "%.3f" },
          };
          const this_example::pt_ui::STextRow diagnosticsRows[] = {
            { "geometry", system::to_string(currentGeometry) },
            { "req. method", system::to_string(requestedMethod) },
            { "eff. method", system::to_string(currentVariant.effectiveMethod) },
            { "entrypoint", effectiveEntryPoint },
            { "config", std::string(BuildConfigName) },
            { "cache", cacheStateText },
            { "trim cache", trimCacheText },
            { "parallel", parallelismText },
            { "render", renderStateText },
            { "run/queue", warmupStateText },
          };
          const char* const standaloneTexts[] = {
            "PATH_TRACER",
            "Home camera  End light",
            pipelineStatusText.c_str(),
            cursorText.c_str(),
          };
          const char* const sliderPreviewTexts[] = {
            "10000.000",
            "1024.000",
            effectiveEntryPoint,
            BuildConfigName.data(),
            cacheStateText.c_str(),
            renderStateText.c_str(),
            warmupStateText.c_str(),
          };
          const float maxStandaloneTextWidth = this_example::pt_ui::calcMaxTextWidth(standaloneTexts, [](const char* text) { return text; });
          const float maxLabelTextWidth = std::max({
            this_example::pt_ui::calcMaxTextWidth(cameraFloatRows, [](const auto& row) { return row.label; }),
            this_example::pt_ui::calcMaxTextWidth(renderComboRows, [](const auto& row) { return row.label; }),
            this_example::pt_ui::calcMaxTextWidth(renderIntRows, [](const auto& row) { return row.label; }),
            this_example::pt_ui::calcMaxTextWidth(rwmcCheckboxRows, [](const auto& row) { return row.label; }),
            this_example::pt_ui::calcMaxTextWidth(rwmcFloatRows, [](const auto& row) { return row.label; }),
            this_example::pt_ui::calcMaxTextWidth(diagnosticsRows, [](const auto& row) { return row.label; })
          });
          const float comboPreviewWidth = std::max(
            this_example::pt_ui::calcMaxTextWidth(shaderNames, [](const char* text) { return text; }),
            this_example::pt_ui::calcMaxTextWidth(polygonMethodNames, [](const char* text) { return text; })
          );
          const float sliderPreviewWidth = this_example::pt_ui::calcMaxTextWidth(sliderPreviewTexts, [](const char* text) { return text; });
          const float tableLabelColumnWidth = std::ceil(maxLabelTextWidth + style.FramePadding.x * 2.f + style.CellPadding.x * 2.f);
          const float tableValueColumnMinWidth =
            std::ceil(std::max(comboPreviewWidth, sliderPreviewWidth) + style.FramePadding.x * 2.f + style.ItemInnerSpacing.x + ImGui::GetFrameHeight() + 18.f);
          const float sectionTableWidth = tableLabelColumnWidth + tableValueColumnMinWidth + style.CellPadding.x * 4.f + style.ItemSpacing.x;
          const float contentWidth = std::max(maxStandaloneTextWidth, sectionTableWidth);
          const float panelWidth = std::min(
            std::ceil(contentWidth + style.WindowPadding.x * 2.f),
            std::max(0.f, viewportSize.x - panelMargin * 2.f)
          );
          const float panelMaxHeight = ImMax(300.0f, viewportSize.y * 0.84f);
          ImGui::SetNextWindowPos(ImVec2(viewportPos.x + panelMargin, viewportPos.y + panelMargin), ImGuiCond_Always);
          ImGui::SetNextWindowSizeConstraints(ImVec2(panelWidth, 0.0f), ImVec2(panelWidth, panelMaxHeight));
          ImGui::SetNextWindowBgAlpha(0.72f);
          ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(5.f, 5.f));
          ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.f);
          ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.f);
          ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, 4.f);
          ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(5.f, 2.f));
          ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.08f, 0.10f, 0.13f, 0.88f));
          ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.32f, 0.39f, 0.47f, 0.65f));
          ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.18f, 0.28f, 0.36f, 0.92f));
          ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(0.24f, 0.36f, 0.46f, 0.96f));
          ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(0.28f, 0.42f, 0.54f, 1.0f));

          const ImGuiWindowFlags panelFlags =
            ImGuiWindowFlags_NoDecoration |
            ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoSavedSettings |
            ImGuiWindowFlags_NoNav |
            ImGuiWindowFlags_AlwaysAutoResize |
            ImGuiWindowFlags_NoResize;

          if (ImGui::Begin("Path Tracer Controls", nullptr, panelFlags))
          {
            ImGui::TextUnformatted("PATH_TRACER");
            ImGui::Separator();
            ImGui::TextDisabled("Home camera  End light");
            if (!m_startupLog.hasPathtraceOutput)
              ImGui::TextColored(ImVec4(0.83f, 0.86f, 0.90f, 1.0f), "Building pipeline...");
            else if (warmupInProgress)
              ImGui::TextColored(ImVec4(0.83f, 0.86f, 0.90f, 1.0f), "Warmup %zu/%zu", readyTotalPipelines, totalKnownPipelines);
            else
              ImGui::TextDisabled("All pipelines ready");
            ImGui::Dummy(ImVec2(0.f, 2.f));

            ImGui::Checkbox("Use krivanek compensation", &guiControlled.useKrivanekCompensation);
            ImGui::Checkbox("Use NEE", &guiControlled.useNEE);
            ImGui::Checkbox("Use Envmap", &guiControlled.useEnvmap);
            if (ImGui::CollapsingHeader("Controls", ImGuiTreeNodeFlags_DefaultOpen))
            {
              if (ImGui::CollapsingHeader("Camera"))
              {
                if (this_example::pt_ui::beginSectionTable("##camera_controls_table"))
                {
                  this_example::pt_ui::setupSectionTable(tableLabelColumnWidth);
                  for (const auto& row : cameraFloatRows)
                    this_example::pt_ui::sliderFloatRow(row);
                  ImGui::EndTable();
                }
              }

              if (ImGui::CollapsingHeader("Render", ImGuiTreeNodeFlags_DefaultOpen))
              {
                if (this_example::pt_ui::beginSectionTable("##render_controls_table"))
                {
                  this_example::pt_ui::setupSectionTable(tableLabelColumnWidth);
                  for (const auto& row : renderComboRows)
                    this_example::pt_ui::comboRow(row);
                  for (const auto& row : renderIntRows)
                    this_example::pt_ui::sliderIntRow(row);
                  ImGui::EndTable();
                }
              }

              if (ImGui::CollapsingHeader("RWMC", ImGuiTreeNodeFlags_DefaultOpen))
              {
                if (this_example::pt_ui::beginSectionTable("##rwmc_controls_table"))
                {
                  this_example::pt_ui::setupSectionTable(tableLabelColumnWidth);
                  for (const auto& row : rwmcCheckboxRows)
                    this_example::pt_ui::checkboxRow(row);
                  for (const auto& row : rwmcFloatRows)
                    this_example::pt_ui::sliderFloatRow(row);
                  ImGui::TableNextRow();
                  ImGui::TableSetColumnIndex(0);
                  ImGui::TextUnformatted("defaults");
                  ImGui::TableSetColumnIndex(1);
                  ImGui::SetNextItemWidth(-FLT_MIN);
                  ImGui::PushID("rwmc_defaults");
                  if (ImGui::Button("Reset RWMC"))
                    resetRWMCParamsToDefaults();
                  ImGui::PopID();
                  ImGui::EndTable();
                }
              }

              if (ImGui::CollapsingHeader("Diagnostics"))
              {
                if (this_example::pt_ui::beginSectionTable("##diagnostics_controls_table"))
                {
                  this_example::pt_ui::setupSectionTable(tableLabelColumnWidth);
                  for (const auto& row : diagnosticsRows)
                    this_example::pt_ui::textRow(row);
                  ImGui::EndTable();
                }
              }

              ImGui::Dummy(ImVec2(0.f, 2.f));
              ImGui::Separator();
              ImGui::TextDisabled("%s", cursorText.c_str());

            }
          }
          ImGui::End();

          if (!m_startupLog.hasPathtraceOutput || warmupInProgress)
          {
            ImGui::SetNextWindowPos(ImVec2(viewportPos.x + viewportSize.x - panelMargin, viewportPos.y + panelMargin), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
            ImGui::SetNextWindowBgAlpha(0.62f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.f, 10.f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.f);
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.07f, 0.09f, 0.12f, 0.90f));
            const ImGuiWindowFlags overlayFlags =
              ImGuiWindowFlags_NoDecoration |
              ImGuiWindowFlags_NoSavedSettings |
              ImGuiWindowFlags_NoMove |
              ImGuiWindowFlags_NoNav |
              ImGuiWindowFlags_AlwaysAutoResize |
              ImGuiWindowFlags_NoInputs;
            if (ImGui::Begin("##path_tracer_status_overlay", nullptr, overlayFlags))
            {
              ImGui::TextUnformatted(pipelineStatusText.c_str());
              ImGui::Text("Run %zu  Queue %zu", runningPipelineBuilds, queuedPipelineBuilds);
              ImGui::Text("Cache: %s", m_pipelineCache.loadedFromDisk ? "disk" : "cold");
            }
            ImGui::End();
            ImGui::PopStyleColor(1);
            ImGui::PopStyleVar(2);
          }
          ImGui::PopStyleColor(5);
          ImGui::PopStyleVar(5);
        }
      );

      m_ui.manager->registerListener(
        [this]() -> void {
          static struct
          {
            hlsl::float32_t4x4 view, projection;
          } imguizmoM16InOut;

          ImGuizmo::SetID(0u);

          imguizmoM16InOut.view = hlsl::transpose(math::linalg::promoted_mul(float32_t4x4(1.f), hlsl::float32_t3x4(m_camera->getGimbal().getViewMatrix())));
          imguizmoM16InOut.projection = hlsl::transpose(m_cameraProjection);
          imguizmoM16InOut.projection[1][1] *= -1.f; // https://johannesugb.github.io/gpu-programming/why-do-opengl-proj-matrices-fail-in-vulkan/	

          m_transformParams.editTransformDecomposition = true;
          m_transformParams.sceneTexDescIx = 1u;

          if (ImGui::IsKeyPressed(ImGuiKey_End))
          {
            m_lightModelMatrix = hlsl::float32_t4x4(
              0.3f, 0.0f, 0.0f, 0.0f,
              0.0f, 0.3f, 0.0f, 0.0f,
              0.0f, 0.0f, 0.3f, 0.0f,
              -1.0f, 1.5f, 0.0f, 1.0f
            );
          }

          if (E_LIGHT_GEOMETRY::ELG_SPHERE == guiControlled.PTPipeline)
          {
            m_transformParams.allowedOp = ImGuizmo::OPERATION::TRANSLATE | ImGuizmo::OPERATION::SCALEU;
            m_transformParams.isSphere = true;
          }
          else
          {
            m_transformParams.allowedOp = ImGuizmo::OPERATION::TRANSLATE | ImGuizmo::OPERATION::ROTATE | ImGuizmo::OPERATION::SCALE;
            m_transformParams.isSphere = false;
          }
          EditTransform(&imguizmoM16InOut.view[0][0], &imguizmoM16InOut.projection[0][0], &m_lightModelMatrix[0][0], m_transformParams);

          if (E_LIGHT_GEOMETRY::ELG_SPHERE == guiControlled.PTPipeline)
          {
            // keep uniform scale for sphere
            float32_t uniformScale = (m_lightModelMatrix[0][0] + m_lightModelMatrix[1][1] + m_lightModelMatrix[2][2]) / 3.0f;
            m_lightModelMatrix[0][0] = uniformScale;
            m_lightModelMatrix[1][1] = uniformScale; // Doesn't affect sphere but will affect rectangle/triangle if switching shapes
            m_lightModelMatrix[2][2] = uniformScale;
          }

        }
      );

      // Set Camera
      {
        const auto cameraPosition = hlsl::float64_t3(0.0, 5.0, -10.0);
        const auto proj = hlsl::math::thin_lens::rhPerspectiveFovMatrix<float>(hlsl::radians(guiControlled.fov), WindowDimensions.x / WindowDimensions.y, guiControlled.zNear, guiControlled.zFar);
        m_cameraProjection = proj;
        m_camera = core::make_smart_refctd_ptr<ext::cameras::CFPSCamera>(cameraPosition, hlsl::math::quaternion<hlsl::float64_t>::identity(), ext::cameras::SWorldFrame::yUpRightHanded());
        if (!m_camera->setLookAt(cameraPosition, hlsl::float64_t3(0.0, 0.0, 0.0), hlsl::float64_t3(0.0, 1.0, 0.0)))
          return logFail("Could not initialize camera orientation!");
        // WASD moves, the mouse looks while the left button is held
        {
          using namespace ext::cameras;
          auto& binding = m_cameraController.binding;
          binding = CCameraMouseKeyboardPresets::makeDefaultBinding(ICamera::CameraKind::FPS);
          binding.scaleSensitivity(ECameraControlAxis::Translate, guiControlled.moveSpeed);
          binding.scaleSensitivity(ECameraControlAxis::Rotate, guiControlled.rotateSpeed);
          binding.setMouseMovementGate(ECameraControlAxis::Rotate, ui::EMB_LEFT_BUTTON);
        }
      }
      m_showUI = true;
      if (m_commandLine.ciMode)
        m_showUI = false;

      m_winMgr->setWindowSize(m_window.get(), WindowDimensions.x, WindowDimensions.y);
      m_surface->recreateSwapchain();
      m_winMgr->show(m_window.get());
      m_oracle.reportBeginFrameRecord();
      // set initial rwmc settings
      resetRWMCParamsToDefaults();
      applyLateCommandLineOverrides();

      // do this as late as possible
      {
        auto sequence = sequenceFuture.get();
        m_sequenceSamplesLog2 = sequence->getHeader().maxSamplesLog2;
        auto* const seqBufferCPU = sequence->getBuffer();
        m_utils->createFilledDeviceLocalBufferOnDedMem(SIntendedSubmitInfo{.queue=getGraphicsQueue()},IGPUBuffer::SCreationParams{seqBufferCPU->getCreationParams()},seqBufferCPU->getPointer()).move_into(m_sequenceBuffer);
        m_sequenceBuffer->setObjectDebugName("Low Discrepancy Sequence");
      }

      return true;
    }

    bool updateGUIDescriptorSet()
    {
      // texture atlas, note we don't create info & write pair for the font sampler because UI extension's is immutable and baked into DS layout
      static std::array<IGPUDescriptorSet::SDescriptorInfo, MaxUITextureCount> descriptorInfo;
      static IGPUDescriptorSet::SWriteDescriptorSet writes[MaxUITextureCount];

      descriptorInfo[nbl::ext::imgui::UI::FontAtlasTexId].info.image.imageLayout = IImage::LAYOUT::READ_ONLY_OPTIMAL;
      descriptorInfo[nbl::ext::imgui::UI::FontAtlasTexId].desc = smart_refctd_ptr<IGPUImageView>(m_ui.manager->getFontAtlasView());

      for (uint32_t i = 0; i < descriptorInfo.size(); ++i)
      {
        writes[i].dstSet = m_ui.descriptorSet.get();
        writes[i].binding = 0u;
        writes[i].arrayElement = i;
        writes[i].count = 1u;
      }
      writes[nbl::ext::imgui::UI::FontAtlasTexId].info = descriptorInfo.data() + nbl::ext::imgui::UI::FontAtlasTexId;

      return m_device->updateDescriptorSets(writes, {});
    }

    inline void workLoopBody() override
    {
      pollPendingPipelines();
      pumpPipelineWarmup();
      if (!m_startupLog.loggedFirstFrameLoop)
      {
        logStartupEvent("first_frame_loop");
        m_startupLog.loggedFirstFrameLoop = true;
      }

      // framesInFlight: ensuring safe execution of command buffers and acquires, `framesInFlight` only affect semaphore waits, don't use this to index your resources because it can change with swapchain recreation.
      const uint32_t framesInFlight = core::min(MaxFramesInFlight, m_surface->getMaxAcquiresInFlight());
      // We block for semaphores for 2 reasons here:
        // A) Resource: Can't use resource like a command buffer BEFORE previous use is finished! [MaxFramesInFlight]
        // B) Acquire: Can't have more acquires in flight than a certain threshold returned by swapchain or your surface helper class. [MaxAcquiresInFlight]
      if (m_realFrameIx >= framesInFlight)
      {
        const ISemaphore::SWaitInfo cbDonePending[] = 
        {
          {
            .semaphore = m_semaphore.get(),
            .value = m_realFrameIx + 1 - framesInFlight
          }
        };
        if (m_device->blockForSemaphores(cbDonePending) != ISemaphore::WAIT_RESULT::SUCCESS)
          return;
      }
      const auto resourceIx = m_realFrameIx % MaxFramesInFlight;

      // CPU events
      update();

      auto queue = getGraphicsQueue();
      auto cmdbuf = m_cmdBufs[resourceIx].get();

      if (!keepRunning())
        return;

      cmdbuf->reset(IGPUCommandBuffer::RESET_FLAGS::NONE);

      // safe to proceed
      // upload buffer data
      cmdbuf->begin(IGPUCommandBuffer::USAGE::ONE_TIME_SUBMIT_BIT);
      cmdbuf->beginDebugMarker("ComputeShaderPathtracer IMGUI Frame");

      RenderRWMCPushConstants rwmcPushConstants;
      ResolvePushConstants resolvePushConstants;
      RenderPushConstants pc;
      auto updatePathtracerPushConstants = [&]() -> void {
        // disregard surface/swapchain transformation for now
        const float32_t4x4 viewProjectionMatrix = hlsl::math::linalg::promoted_mul(m_cameraProjection, hlsl::float32_t3x4(m_camera->getGimbal().getViewMatrix()));
        const float32_t3x4 modelMatrix = hlsl::math::linalg::identity<hlsl::float32_t3x4>();

        const float32_t4x4 modelViewProjectionMatrix = nbl::hlsl::math::linalg::promoted_mul(viewProjectionMatrix, modelMatrix);
        const float32_t4x4 invMVP = hlsl::inverse(modelViewProjectionMatrix);

        pc.pSampleSequence = m_sequenceBuffer->getDeviceAddress();
        pc.invMVP = invMVP;
        pc.setLightMatrix(hlsl::float32_t4x3(m_lightModelMatrix));
        pc.sampleCount = guiControlled.spp;
        guiControlled.rwmcParams.sampleCount = guiControlled.spp;
        pc.depth = guiControlled.depth;
        pc.sequenceSampleCountLog2 = m_sequenceSamplesLog2;
        pc.envMethod = static_cast<E_ENV_METHOD>(guiControlled.envMethod);
        pc.useKrivanekCompensation = guiControlled.useKrivanekCompensation;
        pc.useNEE = guiControlled.useNEE;
        pc.useEnvmap = guiControlled.useEnvmap;
        const auto warpExtent = m_envMapView->getCreationParameters().image->getCreationParameters().extent;
        if (guiControlled.useRWMC)
        {
          rwmcPushConstants.renderPushConstants = pc;
          rwmcPushConstants.splattingParameters = rwmc::SPackedSplattingParameters::create(guiControlled.rwmcParams.base, guiControlled.rwmcParams.start, CascadeCount);
        }
      };
      updatePathtracerPushConstants();
      bool producedRenderableOutput = false;
      bool dispatchedRwmcPathTrace = false;

      // TRANSITION m_outImgView to GENERAL (because of descriptorSets0 -> ComputeShader Writes into the image)
      {
        const IGPUCommandBuffer::SImageMemoryBarrier<IGPUCommandBuffer::SOwnershipTransferBarrier> imgBarriers[] = {
          {
            .barrier = {
              .dep = {
                .srcStageMask = PIPELINE_STAGE_FLAGS::ALL_TRANSFER_BITS,
                .srcAccessMask = ACCESS_FLAGS::TRANSFER_WRITE_BIT,
                .dstStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT,
                .dstAccessMask = ACCESS_FLAGS::SHADER_WRITE_BITS
              }
            },
            .image = m_outImgView->getCreationParameters().image.get(),
            .subresourceRange = {
              .aspectMask = IImage::EAF_COLOR_BIT,
              .baseMipLevel = 0u,
              .levelCount = 1u,
              .baseArrayLayer = 0u,
              .layerCount = 1u
            },
            .oldLayout = IImage::LAYOUT::UNDEFINED,
            .newLayout = IImage::LAYOUT::GENERAL
          }
        };
        cmdbuf->pipelineBarrier(E_DEPENDENCY_FLAGS::EDF_NONE, { .imgBarriers = imgBarriers });
      }

      // transit m_cascadeView layout to GENERAL, block until previous shader is done with reading from the cascade
      if(guiControlled.useRWMC)
      {
        const IGPUCommandBuffer::SImageMemoryBarrier<IGPUCommandBuffer::SOwnershipTransferBarrier> cascadeBarrier[] = {
            {
              .barrier = {
                .dep = {
                  .srcStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT,
                  .srcAccessMask = ACCESS_FLAGS::NONE,
                  .dstStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT,
                  .dstAccessMask = ACCESS_FLAGS::NONE
                }
              },
              .image = m_cascadeView->getCreationParameters().image.get(),
              .subresourceRange = {
                .aspectMask = IImage::EAF_COLOR_BIT,
                .baseMipLevel = 0u,
                .levelCount = 1u,
                .baseArrayLayer = 0u,
                .layerCount = CascadeCount
              },
              .oldLayout = IImage::LAYOUT::UNDEFINED,
              .newLayout = IImage::LAYOUT::GENERAL
            }
        };
        cmdbuf->pipelineBarrier(E_DEPENDENCY_FLAGS::EDF_NONE, { .imgBarriers = cascadeBarrier });
      }

      {
        // TODO: shouldn't it be computed only at initialization stage and on window resize?
        const uint32_t dispatchSize =
          m_physicalDevice->getLimits().computeOptimalPersistentWorkgroupDispatchSize(WindowDimensions.x * WindowDimensions.y, RenderWorkgroupSize);

        IGPUComputePipeline* pipeline = pickPTPipeline();
        if (pipeline)
        {
          cmdbuf->bindComputePipeline(pipeline);
          cmdbuf->bindDescriptorSets(EPBP_COMPUTE, pipeline->getLayout(), 0u, 1u, &m_descriptorSet.get());

          const uint32_t pushConstantsSize = guiControlled.useRWMC ? sizeof(RenderRWMCPushConstants) : sizeof(RenderPushConstants);
          const void* pushConstantsPtr = guiControlled.useRWMC ? reinterpret_cast<const void*>(&rwmcPushConstants) : reinterpret_cast<const void*>(&pc);
          cmdbuf->pushConstants(pipeline->getLayout(), IShader::E_SHADER_STAGE::ESS_COMPUTE, 0, pushConstantsSize, pushConstantsPtr);

          cmdbuf->dispatch(dispatchSize, 1u, 1u);
          dispatchedRwmcPathTrace = guiControlled.useRWMC;
          producedRenderableOutput = !guiControlled.useRWMC;
        }
      }

      // m_cascadeView synchronization - wait for previous compute shader to write into the cascade
      // TODO: create this and every other barrier once outside of the loop?
      if(guiControlled.useRWMC && dispatchedRwmcPathTrace)
      {
        const IGPUCommandBuffer::SImageMemoryBarrier<IGPUCommandBuffer::SOwnershipTransferBarrier> cascadeBarrier[] = {
            {
              .barrier = {
                .dep = {
                  .srcStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT,
                  .srcAccessMask = ACCESS_FLAGS::SHADER_WRITE_BITS,
                  .dstStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT,
                  .dstAccessMask = ACCESS_FLAGS::SHADER_READ_BITS
                }
              },
              .image = m_cascadeView->getCreationParameters().image.get(),
              .subresourceRange = {
                .aspectMask = IImage::EAF_COLOR_BIT,
                .baseMipLevel = 0u,
                .levelCount = 1u,
                .baseArrayLayer = 0u,
                .layerCount = CascadeCount
              }
            }
        };
        cmdbuf->pipelineBarrier(E_DEPENDENCY_FLAGS::EDF_NONE, { .imgBarriers = cascadeBarrier });

        // resolve
        const uint32_t2 dispatchSize = uint32_t2(	// Round up division
          (m_window->getWidth() + ResolveWorkgroupSizeX - 1) / ResolveWorkgroupSizeX,
          (m_window->getHeight() + ResolveWorkgroupSizeY - 1) / ResolveWorkgroupSizeY
        );

        IGPUComputePipeline* pipeline = ensureResolvePipeline();
        if (pipeline)
        {
          resolvePushConstants.resolveParameters = rwmc::SResolveParameters::create(guiControlled.rwmcParams);

          cmdbuf->bindComputePipeline(pipeline);
          cmdbuf->bindDescriptorSets(EPBP_COMPUTE, pipeline->getLayout(), 0u, 1u, &m_descriptorSet.get());
          cmdbuf->pushConstants(pipeline->getLayout(), IShader::E_SHADER_STAGE::ESS_COMPUTE, 0u, sizeof(ResolvePushConstants), &resolvePushConstants);

          cmdbuf->dispatch(dispatchSize.x, dispatchSize.y, 1u);
          producedRenderableOutput = true;
        }
      }

      if (producedRenderableOutput)
      {
        m_startupLog.hasPathtraceOutput = true;
        if (!m_startupLog.loggedFirstRenderDispatch)
        {
          logStartupEvent("first_render_dispatch");
          m_startupLog.loggedFirstRenderDispatch = true;
        }
      }
      maybeQueueCiScreenshotRequest();

      // TRANSITION m_outImgView to READ (because of descriptorSets0 -> ComputeShader Writes into the image)
      {
        const IGPUCommandBuffer::SImageMemoryBarrier<IGPUCommandBuffer::SOwnershipTransferBarrier> imgBarriers[] = {
          {
            .barrier = {
              .dep = {
                .srcStageMask = PIPELINE_STAGE_FLAGS::COMPUTE_SHADER_BIT,
                .srcAccessMask = ACCESS_FLAGS::SHADER_WRITE_BITS,
                .dstStageMask = PIPELINE_STAGE_FLAGS::FRAGMENT_SHADER_BIT,
                .dstAccessMask = ACCESS_FLAGS::SHADER_READ_BITS
              }
            },
            .image = m_outImgView->getCreationParameters().image.get(),
            .subresourceRange = {
              .aspectMask = IImage::EAF_COLOR_BIT,
              .baseMipLevel = 0u,
              .levelCount = 1u,
              .baseArrayLayer = 0u,
              .layerCount = 1u
            },
            .oldLayout = IImage::LAYOUT::GENERAL,
            .newLayout = IImage::LAYOUT::READ_ONLY_OPTIMAL
          }
        };
        cmdbuf->pipelineBarrier(E_DEPENDENCY_FLAGS::EDF_NONE, { .imgBarriers = imgBarriers });
      }

      // TODO: tone mapping and stuff

      asset::SViewport viewport;
      {
        viewport.x = 0u;
        viewport.y = 0u;
        viewport.width = WindowDimensions.x;
        viewport.height = WindowDimensions.y;
      }
      cmdbuf->setViewport(0u, 1u, &viewport);


      VkRect2D defaultScisors[] = { {.offset = {(int32_t)viewport.x, (int32_t)viewport.y}, .extent = {(uint32_t)viewport.width, (uint32_t)viewport.height}} };
      cmdbuf->setScissor(defaultScisors);

      const VkRect2D currentRenderArea =
      {
        .offset = {0,0},
        .extent = {m_window->getWidth(),m_window->getHeight()}
      };
      auto scRes = static_cast<CDefaultSwapchainFramebuffers*>(m_surface->getSwapchainResources());

      // Upload m_outImg to swapchain + UI
      {
        const IGPUCommandBuffer::SRenderpassBeginInfo info =
        {
          .framebuffer = scRes->getFramebuffer(m_currentImageAcquire.imageIndex),
          .colorClearValues = &clearColor,
          .depthStencilClearValues = nullptr,
          .renderArea = currentRenderArea
        };
        nbl::video::ISemaphore::SWaitInfo waitInfo = { .semaphore = m_semaphore.get(), .value = m_realFrameIx + 1u };

        cmdbuf->beginRenderPass(info, IGPUCommandBuffer::SUBPASS_CONTENTS::INLINE);

        if (m_startupLog.hasPathtraceOutput)
        {
          cmdbuf->bindGraphicsPipeline(m_presentPipeline.get());
          cmdbuf->bindDescriptorSets(EPBP_GRAPHICS, m_presentPipeline->getLayout(), 0, 1u, &m_presentDescriptorSet.get());
          ext::FullScreenTriangle::recordDrawCall(cmdbuf);
        }

        if (m_showUI)
        {
          const auto uiParams = m_ui.manager->getCreationParameters();
          auto* uiPipeline = m_ui.manager->getPipeline();
          cmdbuf->bindGraphicsPipeline(uiPipeline);
          cmdbuf->bindDescriptorSets(EPBP_GRAPHICS, uiPipeline->getLayout(), uiParams.resources.texturesInfo.setIx, 1u, &m_ui.descriptorSet.get());
          m_ui.manager->render(cmdbuf, waitInfo);
        }

        cmdbuf->endRenderPass();
      }

      cmdbuf->end();
      {
        const IQueue::SSubmitInfo::SSemaphoreInfo rendered[] =
        {
          {
            .semaphore = m_semaphore.get(),
            .value = ++m_realFrameIx,
            .stageMask = PIPELINE_STAGE_FLAGS::COLOR_ATTACHMENT_OUTPUT_BIT
          }
        };
        {
          {
            const IQueue::SSubmitInfo::SCommandBufferInfo commandBuffers[] =
            {
              {.cmdbuf = cmdbuf }
            };

            const IQueue::SSubmitInfo::SSemaphoreInfo acquired[] =
            {
              {
                .semaphore = m_currentImageAcquire.semaphore,
                .value = m_currentImageAcquire.acquireCount,
                .stageMask = PIPELINE_STAGE_FLAGS::NONE
              }
            };
            const IQueue::SSubmitInfo infos[] =
            {
              {
                .waitSemaphores = acquired,
                .commandBuffers = commandBuffers,
                .signalSemaphores = rendered
              }
            };

            updateGUIDescriptorSet();

            bool submitSucceeded = false;
            // m_api->startCapture();
            if (queue->submit(infos) != IQueue::RESULT::SUCCESS)
              m_realFrameIx--;
            else
              submitSucceeded = true;
            // m_api->endCapture();

            if (submitSucceeded && rendered[0].semaphore)
              maybeSaveSceneScreenshot(queue, rendered[0]);
          }
        }

        if (producedRenderableOutput && !m_startupLog.loggedFirstRenderSubmit)
        {
          logStartupEvent("first_render_submit");
          m_startupLog.loggedFirstRenderSubmit = true;
        }
        if (!m_commandLine.ciMode && m_startupLog.hasPathtraceOutput && !m_pipelineCache.warmup.started)
        {
          kickoffPipelineWarmup();
        }
        maybeCheckpointPipelineCache();

        m_window->setCaption("[Nabla Engine] HLSL Compute Path Tracer");
        m_surface->present(m_currentImageAcquire.imageIndex, rendered);
      }
    }

    inline bool keepRunning() override
    {
      if (m_exitRequested)
        return false;
      if (m_surface->irrecoverable())
        return false;

      return true;
    }

    inline bool onAppTerminated() override
    {
      waitForPendingPipelines();
      savePipelineCache();
      return device_base_t::onAppTerminated();
    }

    inline void update()
    {
      // the UI owns the speeds, so the binding is rebuilt from the default and scaled every frame
      {
        using namespace ext::cameras;
        auto& binding = m_cameraController.binding;
        binding = CCameraMouseKeyboardPresets::makeDefaultBinding(ICamera::CameraKind::FPS);
        binding.scaleSensitivity(ECameraControlAxis::Translate, guiControlled.moveSpeed);
        binding.scaleSensitivity(ECameraControlAxis::Rotate, guiControlled.rotateSpeed);
        binding.setMouseMovementGate(ECameraControlAxis::Rotate, ui::EMB_LEFT_BUTTON);
      }

      m_inputSystem->getDefaultMouse(&mouse);
      m_inputSystem->getDefaultKeyboard(&keyboard);

      auto updatePresentationTimestamp = [&]()
      {
        m_currentImageAcquire = m_surface->acquireNextImage();

        m_oracle.reportEndFrameRecord();
        const auto timestamp = m_oracle.getNextPresentationTimeStamp();
        m_oracle.reportBeginFrameRecord();

        return timestamp;
      };

      const auto nextPresentationTimestamp = updatePresentationTimestamp();

      struct
      {
        std::vector<SMouseEvent> mouse{};
        std::vector<SKeyboardEvent> keyboard{};
        std::vector<SMouseEvent> cameraMouse{};
        std::vector<SKeyboardEvent> cameraKeyboard{};
      } capturedEvents;

      {
        if (!m_commandLine.ciMode)
        {
          const auto& io = ImGui::GetIO();
          mouse.consumeEvents([&](const IMouseEventChannel::range_t& events) -> void
          {
            if (!io.WantCaptureMouse)
              capturedEvents.cameraMouse.insert(capturedEvents.cameraMouse.end(), events.begin(), events.end());

            for (const auto& e : events) // here capture
            {
              capturedEvents.mouse.emplace_back(e);

              if (e.type == nbl::ui::SMouseEvent::EET_SCROLL)
                gcIndex = std::clamp<uint16_t>(int16_t(gcIndex) + int16_t(core::sign(e.scrollEvent.verticalScroll)), int64_t(0), int64_t(ELG_COUNT - (uint8_t)1u));
            }
          }, m_logger.get());
        
          keyboard.consumeEvents([&](const IKeyboardEventChannel::range_t& events) -> void
          {
            if (!io.WantCaptureKeyboard)
              capturedEvents.cameraKeyboard.insert(capturedEvents.cameraKeyboard.end(), events.begin(), events.end());

            for (const auto& e : events) // here capture
            {
              if (e.keyCode == ui::EKC_F12)
                if (e.action == ui::SKeyboardEvent::ECA_RELEASED)
                  requestSceneScreenshot(getNextSceneScreenshotPath(), false);

              if (e.keyCode == ui::EKC_H)
                if (e.action == ui::SKeyboardEvent::ECA_RELEASED)
                  m_showUI = !m_showUI;

              capturedEvents.keyboard.emplace_back(e);
            }
          }, m_logger.get());
        }
        else
        {
          mouse.consumeEvents([&](const IMouseEventChannel::range_t&) -> void {}, m_logger.get());
          keyboard.consumeEvents([&](const IKeyboardEventChannel::range_t&) -> void {}, m_logger.get());
        }
      }
      const auto controls = m_cameraController.collect(
        nextPresentationTimestamp,
        capturedEvents.cameraKeyboard,
        capturedEvents.cameraMouse);
      m_camera->manipulate(controls);

      const core::SRange<const nbl::ui::SMouseEvent> mouseEvents(capturedEvents.mouse.data(), capturedEvents.mouse.data() + capturedEvents.mouse.size());
      const core::SRange<const nbl::ui::SKeyboardEvent> keyboardEvents(capturedEvents.keyboard.data(), capturedEvents.keyboard.data() + capturedEvents.keyboard.size());
      const auto cursorPosition = m_window->getCursorControl()->getPosition();
      const auto mousePosition = float32_t2(cursorPosition.x, cursorPosition.y) - float32_t2(m_window->getX(), m_window->getY());

      const ext::imgui::UI::SUpdateParameters params =
      {
        .mousePosition = mousePosition,
        .displaySize = { m_window->getWidth(), m_window->getHeight() },
        .mouseEvents = mouseEvents,
        .keyboardEvents = keyboardEvents
      };

      if (m_showUI)
          m_ui.manager->update(params);
    }
  
  private:
    template<core::StringLiteral ShaderKey>
    smart_refctd_ptr<IShader> loadPrecompiledShader()
    {
      IAssetLoader::SAssetLoadParams lp = {};
      lp.logger = m_logger.get();
      lp.workingDirectory = "app_resources";

      const auto key = nbl::this_example::builtin::build::get_spirv_key<ShaderKey>(m_device.get());
      auto assetBundle = m_assetMgr->getAsset(key, lp);
      const auto assets = assetBundle.getContents();
      if (assets.empty())
      {
        m_logger->log("Could not load precompiled shader: %s", ILogger::ELL_ERROR, key.c_str());
        return nullptr;
      }

      auto shader = IAsset::castDown<IShader>(assets[0]);
      if (!shader)
      {
        m_logger->log("Failed to cast %s asset to IShader!", ILogger::ELL_ERROR, key.c_str());
        return nullptr;
      }

      shader->setFilePathHint(std::string(std::string_view(ShaderKey.value)));
      return shader;
    }

    void logStartupEvent(const char* const eventName)
    {
      const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(clock_t::now() - m_startupBeganAt).count();
      m_logger->log("PATH_TRACER_STARTUP %s_ms=%lld", ILogger::ELL_INFO, eventName, static_cast<long long>(elapsedMs));
    }

    static std::string normalizeCliToken(std::string value)
    {
      std::string normalized;
      normalized.reserve(value.size());
      for (const auto ch : value)
      {
        if (ch == '-' || ch == '_' || std::isspace(static_cast<unsigned char>(ch)))
          continue;
        normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      }
      return normalized;
    }

    static std::optional<E_LIGHT_GEOMETRY> parseGeometryOverride(const std::string& value)
    {
      const auto normalized = normalizeCliToken(value);
      if (normalized == "sphere" || normalized == "elgsphere")
        return ELG_SPHERE;
      if (normalized == "triangle" || normalized == "elgtriangle")
        return ELG_TRIANGLE;
      if (normalized == "rectangle" || normalized == "quad" || normalized == "elgrectangle")
        return ELG_RECTANGLE;
      return std::nullopt;
    }

    static std::optional<E_POLYGON_METHOD> parseMethodOverride(const std::string& value)
    {
      const auto normalized = normalizeCliToken(value);
      if (normalized == "area" || normalized == "epmarea")
        return EPM_AREA;
      if (normalized == "solidangle" || normalized == "epmsolidangle")
        return EPM_SOLID_ANGLE;
      if (normalized == "projectedsolidangle" || normalized == "projected" || normalized == "epmprojectedsolidangle")
        return EPM_PROJECTED_SOLID_ANGLE;
      return std::nullopt;
    }

    void applyEarlyCommandLineOverrides()
    {
      if (m_commandLine.geometryOverride.has_value())
        guiControlled.PTPipeline = static_cast<int>(m_commandLine.geometryOverride.value());
      if (m_commandLine.methodOverride.has_value())
        guiControlled.polygonMethod = static_cast<int>(m_commandLine.methodOverride.value());
      if (m_commandLine.sppOverride.has_value())
        guiControlled.spp = m_commandLine.sppOverride.value();
      if (m_commandLine.depthOverride.has_value())
        guiControlled.depth = m_commandLine.depthOverride.value();
      if (m_commandLine.rwmcOverride.has_value())
        guiControlled.useRWMC = m_commandLine.rwmcOverride.value();
    }

    void applyLateCommandLineOverrides()
    {
      if (m_commandLine.rwmcStartOverride.has_value())
        guiControlled.rwmcParams.start = m_commandLine.rwmcStartOverride.value();
      if (m_commandLine.rwmcBaseOverride.has_value())
        guiControlled.rwmcParams.base = m_commandLine.rwmcBaseOverride.value();
      if (m_commandLine.rwmcMinReliableLumaOverride.has_value())
        guiControlled.rwmcParams.minReliableLuma = m_commandLine.rwmcMinReliableLumaOverride.value();
      if (m_commandLine.rwmcKappaOverride.has_value())
        guiControlled.rwmcParams.kappa = m_commandLine.rwmcKappaOverride.value();
      guiControlled.rwmcParams.sampleCount = guiControlled.spp;
    }

    void resetRWMCParamsToDefaults()
    {
      guiControlled.rwmcParams.base = 2.5f;
      // scale up by 2 to take into account that sampling makes PDF be small and quotient to grow
      guiControlled.rwmcParams.start = hlsl::dot<float32_t3>(hlsl::transpose(colorspace::scRGBtoXYZ)[1], LightEminence)/pow(guiControlled.rwmcParams.base,CascadeCount)*2.f;
      guiControlled.rwmcParams.minReliableLuma = 0.25f;
      guiControlled.rwmcParams.kappa = 3.0f;
      guiControlled.rwmcParams.sampleCount = guiControlled.spp;
    }

    bool parseCommandLine()
    {
      argparse::ArgumentParser parser("31_hlslpathtracer");
      parser.add_argument("--ci")
        .help("Run in CI mode: save a scene screenshot and exit.")
        .default_value(false)
        .implicit_value(true);
      parser.add_argument("--ci-screenshot")
        .nargs(1)
        .help("Override the CI scene screenshot output path");
      parser.add_argument("--pipeline-cache-dir")
        .nargs(1)
        .help("Override the PATH_TRACER pipeline cache root directory");
      parser.add_argument("--clear-pipeline-cache")
        .help("Clear the PATH_TRACER cache root before startup")
        .flag();
      parser.add_argument("--shader")
        .nargs(1)
        .help("Select startup geometry: sphere, triangle, rectangle");
      parser.add_argument("--method")
        .nargs(1)
        .help("Select startup method: area, solid-angle, projected-solid-angle");
      parser.add_argument("--spp")
        .scan<'i', int>()
        .help("Override startup samples per pixel");
      parser.add_argument("--depth")
        .scan<'i', int>()
        .help("Override startup path depth");
      parser.add_argument("--rwmc")
        .help("Enable RWMC at startup")
        .default_value(false)
        .implicit_value(true);
      parser.add_argument("--rwmc-start")
        .scan<'g', float>()
        .help("Override RWMC start threshold");
      parser.add_argument("--rwmc-base")
        .scan<'g', float>()
        .help("Override RWMC base");
      parser.add_argument("--rwmc-min-reliable")
        .scan<'g', float>()
        .help("Override RWMC minimum reliable luma");
      parser.add_argument("--rwmc-kappa")
        .scan<'g', float>()
        .help("Override RWMC kappa");

      try
      {
        parser.parse_args({ argv.data(), argv.data() + argv.size() });
      }
      catch (const std::exception& e)
      {
        m_logger->log("Failed to parse arguments: %s", ILogger::ELL_ERROR, e.what());
        return false;
      }

      m_commandLine.ciMode = parser.get<bool>("--ci");
      m_commandLine.ciScreenshotPath = localOutputCWD / "31_hlslpathtracer_ci.png";
      if (parser.present("--ci-screenshot"))
        m_commandLine.ciScreenshotPath = path(parser.get<std::string>("--ci-screenshot"));
      m_commandLine.pipelineCacheDirOverride.reset();
      if (parser.present("--pipeline-cache-dir"))
        m_commandLine.pipelineCacheDirOverride = path(parser.get<std::string>("--pipeline-cache-dir"));
      m_commandLine.clearPipelineCache = parser.get<bool>("--clear-pipeline-cache");
      m_commandLine.geometryOverride.reset();
      if (parser.present("--shader"))
      {
        const auto geometryValue = parser.get<std::string>("--shader");
        m_commandLine.geometryOverride = parseGeometryOverride(geometryValue);
        if (!m_commandLine.geometryOverride.has_value())
        {
          m_logger->log("Unknown --shader value: %s", ILogger::ELL_ERROR, geometryValue.c_str());
          return false;
        }
      }
      m_commandLine.methodOverride.reset();
      if (parser.present("--method"))
      {
        const auto methodValue = parser.get<std::string>("--method");
        m_commandLine.methodOverride = parseMethodOverride(methodValue);
        if (!m_commandLine.methodOverride.has_value())
        {
          m_logger->log("Unknown --method value: %s", ILogger::ELL_ERROR, methodValue.c_str());
          return false;
        }
      }
      m_commandLine.sppOverride.reset();
      if (parser.present("--spp"))
      {
        const auto spp = parser.get<int>("--spp");
        if (spp < 1 || spp > static_cast<int>((0x1u << MaxSamplesLog2) - 1u))
        {
          m_logger->log("Invalid --spp value: %d", ILogger::ELL_ERROR, spp);
          return false;
        }
        m_commandLine.sppOverride = spp;
      }
      m_commandLine.depthOverride.reset();
      if (parser.present("--depth"))
      {
        const auto depth = parser.get<int>("--depth");
        if (depth < 1 || depth > static_cast<int>((0x1u << MaxDepthLog2) - 1u))
        {
          m_logger->log("Invalid --depth value: %d", ILogger::ELL_ERROR, depth);
          return false;
        }
        m_commandLine.depthOverride = depth;
      }
      m_commandLine.rwmcOverride.reset();
      if (parser.is_used("--rwmc"))
        m_commandLine.rwmcOverride = parser.get<bool>("--rwmc");
      m_commandLine.rwmcStartOverride.reset();
      if (parser.present("--rwmc-start"))
        m_commandLine.rwmcStartOverride = parser.get<float>("--rwmc-start");
      m_commandLine.rwmcBaseOverride.reset();
      if (parser.present("--rwmc-base"))
        m_commandLine.rwmcBaseOverride = parser.get<float>("--rwmc-base");
      m_commandLine.rwmcMinReliableLumaOverride.reset();
      if (parser.present("--rwmc-min-reliable"))
        m_commandLine.rwmcMinReliableLumaOverride = parser.get<float>("--rwmc-min-reliable");
      m_commandLine.rwmcKappaOverride.reset();
      if (parser.present("--rwmc-kappa"))
        m_commandLine.rwmcKappaOverride = parser.get<float>("--rwmc-kappa");
      return true;
    }

    void requestExit()
    {
      m_exitRequested = true;
    }

    void requestSceneScreenshot(path outputPath, const bool exitAfterCapture)
    {
      m_sceneScreenshotRequested = true;
      m_sceneScreenshotExitAfterCapture = exitAfterCapture;
      m_pendingSceneScreenshotPath = std::move(outputPath);
    }

    path getNextSceneScreenshotPath()
    {
      return localOutputCWD / ("31_hlslpathtracer_scene_" + std::to_string(m_sceneScreenshotCounter++) + ".png");
    }

    void maybeQueueCiScreenshotRequest()
    {
      if (!m_commandLine.ciMode || m_ciScreenshotCaptured || m_sceneScreenshotRequested || !m_startupLog.hasPathtraceOutput)
        return;

      ++m_ciRenderableFrameCounter;
      if (m_ciRenderableFrameCounter < CiFramesBeforeCapture)
        return;

      requestSceneScreenshot(m_commandLine.ciScreenshotPath, true);
    }

    void maybeSaveSceneScreenshot(IQueue* const queue, const IQueue::SSubmitInfo::SSemaphoreInfo& rendered)
    {
      if (!m_sceneScreenshotRequested || !m_pendingSceneScreenshotPath.has_value() || !rendered.semaphore)
        return;

      const ISemaphore::SWaitInfo waitInfo[] =
      {
        {
          .semaphore = rendered.semaphore,
          .value = rendered.value
        }
      };
      if (m_device->blockForSemaphores(waitInfo) != ISemaphore::WAIT_RESULT::SUCCESS)
      {
        m_logger->log("Scene screenshot failed: could not wait for rendered frame.", ILogger::ELL_ERROR);
        m_sceneScreenshotRequested = false;
        m_pendingSceneScreenshotPath.reset();
        if (m_sceneScreenshotExitAfterCapture)
          requestExit();
        return;
      }

      const auto screenshotPath = std::move(*m_pendingSceneScreenshotPath);
      m_pendingSceneScreenshotPath.reset();
      m_sceneScreenshotRequested = false;

      const bool ok = ext::ScreenShot::createScreenShot(
        m_device.get(),
        queue,
        nullptr,
        m_outImgView.get(),
        m_assetMgr.get(),
        screenshotPath,
        asset::IImage::LAYOUT::READ_ONLY_OPTIMAL,
        asset::ACCESS_FLAGS::SHADER_READ_BITS);

      if (ok)
        m_logger->log("Scene screenshot saved to \"%s\".", ILogger::ELL_INFO, screenshotPath.string().c_str());
      else
        m_logger->log("Scene screenshot failed to save.", ILogger::ELL_ERROR);

      if (m_sceneScreenshotExitAfterCapture)
      {
        m_ciScreenshotCaptured = true;
        requestExit();
      }
      m_sceneScreenshotExitAfterCapture = false;
    }

    static std::string hashToHex(const core::blake3_hash_t& hash)
    {
      static constexpr char digits[] = "0123456789abcdef";
      static constexpr size_t HexCharsPerByte = 2ull;
      static constexpr uint32_t HighNibbleBitOffset = 4u;
      static constexpr uint8_t NibbleMask = 0xfu;
      const auto hashByteCount = sizeof(hash.data);
      std::string retval;
      retval.resize(hashByteCount * HexCharsPerByte);
      for (size_t i = 0ull; i < hashByteCount; ++i)
      {
        const auto hexOffset = i * HexCharsPerByte;
        retval[hexOffset] = digits[(hash.data[i] >> HighNibbleBitOffset) & NibbleMask];
        retval[hexOffset + 1ull] = digits[hash.data[i] & NibbleMask];
      }
      return retval;
    }

    path getDefaultPipelineCacheDir() const
    {
      if (const auto* localAppData = std::getenv("LOCALAPPDATA"); localAppData && localAppData[0] != '\0')
        return path(localAppData) / "nabla/examples/31_HLSLPathTracer/pipeline/cache";
      return localOutputCWD / "pipeline/cache";
    }

    path getRuntimeConfigPath() const
    {
      return system::executableDirectory() / RuntimeConfigFilename;
    }

    std::optional<path> tryGetPipelineCacheDirFromRuntimeConfig() const
    {
      const auto configPath = getRuntimeConfigPath();
      if (!m_system->exists(configPath, IFile::ECF_READ))
        return std::nullopt;

      std::ifstream input(configPath);
      if (!input.is_open())
        return std::nullopt;

      nlohmann::json json;
      try
      {
        input >> json;
      }
      catch (const std::exception& e)
      {
        m_logger->log("Failed to parse PATH_TRACER runtime config %s: %s", ILogger::ELL_WARNING, configPath.string().c_str(), e.what());
        return std::nullopt;
      }

      const auto cacheRootIt = json.find("cache_root");
      if (cacheRootIt == json.end() || !cacheRootIt->is_string())
        return std::nullopt;

      const auto cacheRoot = cacheRootIt->get<std::string>();
      if (cacheRoot.empty())
        return std::nullopt;

      const path relativeRoot(cacheRoot);
      if (relativeRoot.is_absolute())
      {
        m_logger->log("Ignoring absolute cache_root in %s", ILogger::ELL_WARNING, configPath.string().c_str());
        return std::nullopt;
      }

      return (configPath.parent_path() / relativeRoot).lexically_normal();
    }

    path getPipelineCacheRootDir() const
    {
      if (m_commandLine.pipelineCacheDirOverride.has_value())
        return m_commandLine.pipelineCacheDirOverride.value();
      if (const auto runtimeConfigDir = tryGetPipelineCacheDirFromRuntimeConfig(); runtimeConfigDir.has_value())
        return runtimeConfigDir.value();
      return getDefaultPipelineCacheDir();
    }

    path getPipelineCacheBlobPath() const
    {
      const auto key = m_device->getPipelineCacheKey();
      return getPipelineCacheRootDir() / "blob" / BuildConfigName / (std::string(key.deviceAndDriverUUID) + ".bin");
    }

    path getSpirvCacheDir() const
    {
      return getPipelineCacheRootDir() / "spirv" / BuildConfigName;
    }

    path getTrimmedShaderCachePath(const IShader* shader, const char* const entryPoint) const
    {
      core::blake3_hasher hasher;
      hasher << std::string_view(shader ? shader->getFilepathHint() : std::string_view{});
      hasher << std::string_view(entryPoint);
      if (shader)
      {
        if (const auto* const content = shader->getContent())
        {
          auto contentHash = content->getContentHash();
          if (contentHash == ICPUBuffer::INVALID_HASH)
            contentHash = content->computeContentHash();
          hasher << contentHash;
        }
      }
      return getSpirvCacheDir() / (hashToHex(static_cast<core::blake3_hash_t>(hasher)) + ".spv");
    }

    path getValidatedSpirvMarkerPath(const ICPUBuffer* spirvBuffer) const
    {
      auto contentHash = spirvBuffer->getContentHash();
      if (contentHash == ICPUBuffer::INVALID_HASH)
        contentHash = spirvBuffer->computeContentHash();
      return getSpirvCacheDir() / (hashToHex(contentHash) + ".hash");
    }

    size_t getBackgroundPipelineBuildBudget() const
    {
      static constexpr uint32_t ReservedForegroundThreadCount = 1u;
      const auto concurrency = std::thread::hardware_concurrency();
      if (concurrency > ReservedForegroundThreadCount)
        return static_cast<size_t>(concurrency - ReservedForegroundThreadCount);
      return ReservedForegroundThreadCount;
    }

    bool ensureCacheDirectoryExists(const path& dir, const char* const description)
    {
      if (dir.empty() || m_system->isDirectory(dir))
        return true;

      if (m_system->createDirectory(dir) || m_system->isDirectory(dir))
        return true;

      m_logger->log("Failed to create %s %s", ILogger::ELL_WARNING, description, dir.string().c_str());
      return false;
    }

    bool finalizeCacheFile(const path& tempPath, const path& finalPath, const char* const description)
    {
      m_system->deleteFile(finalPath);
      const auto ec = m_system->moveFileOrDirectory(tempPath, finalPath);
      if (!ec)
        return true;

      m_system->deleteFile(tempPath);
      m_logger->log("Failed to finalize %s %s", ILogger::ELL_WARNING, description, finalPath.string().c_str());
      return false;
    }

    void initializePipelineCache()
    {
      m_pipelineCache.blobPath = getPipelineCacheBlobPath();
      m_pipelineCache.trimmedShaders.rootDir = getSpirvCacheDir();
      m_pipelineCache.trimmedShaders.validationDir = getSpirvCacheDir();
      if (!m_pipelineCache.trimmedShaders.trimmer)
        m_pipelineCache.trimmedShaders.trimmer = core::make_smart_refctd_ptr<asset::ISPIRVEntryPointTrimmer>();
      const auto pipelineCacheRootDir = getPipelineCacheRootDir();
      std::error_code ec;
      m_pipelineCache.loadedBytes = 0ull;
      m_pipelineCache.loadedFromDisk = false;
      m_pipelineCache.clearedOnStartup = m_commandLine.clearPipelineCache;
      m_pipelineCache.newlyReadyPipelinesSinceLastSave = 0ull;
      m_pipelineCache.checkpointedAfterFirstSubmit = false;
      m_pipelineCache.lastSaveAt = clock_t::now();
      if (m_commandLine.clearPipelineCache)
      {
        if (m_system->isDirectory(pipelineCacheRootDir) && !m_system->deleteDirectory(pipelineCacheRootDir))
          m_logger->log("Failed to clear pipeline cache directory %s", ILogger::ELL_WARNING, pipelineCacheRootDir.string().c_str());
        else
          m_logger->log("PATH_TRACER_PIPELINE_CACHE clear root=%s", ILogger::ELL_INFO, pipelineCacheRootDir.string().c_str());
      }
      ensureCacheDirectoryExists(m_pipelineCache.blobPath.parent_path(), "pipeline cache directory");
      ensureCacheDirectoryExists(m_pipelineCache.trimmedShaders.rootDir, "trimmed shader cache directory");
      ensureCacheDirectoryExists(m_pipelineCache.trimmedShaders.validationDir, "validated shader cache directory");

      std::vector<uint8_t> initialData;
      {
        std::ifstream input(m_pipelineCache.blobPath, std::ios::binary | std::ios::ate);
        if (input.is_open())
        {
          const auto size = input.tellg();
          if (size > 0)
          {
            initialData.resize(static_cast<size_t>(size));
            input.seekg(0, std::ios::beg);
            input.read(reinterpret_cast<char*>(initialData.data()), static_cast<std::streamsize>(initialData.size()));
            if (!input)
              initialData.clear();
          }
        }
      }

      std::span<const uint8_t> initialDataSpan = {};
      if (!initialData.empty())
      {
        initialDataSpan = { initialData.data(), initialData.size() };
        m_pipelineCache.loadedBytes = initialData.size();
        m_pipelineCache.loadedFromDisk = true;
      }

      m_pipelineCache.object = m_device->createPipelineCache(initialDataSpan);
      if (!m_pipelineCache.object && !initialData.empty())
      {
        m_logger->log("Pipeline cache blob at %s was rejected. Falling back to empty cache.", ILogger::ELL_WARNING, m_pipelineCache.blobPath.string().c_str());
        m_pipelineCache.object = m_device->createPipelineCache(std::span<const uint8_t>{});
      }
      if (!m_pipelineCache.object)
      {
        m_logger->log("Failed to create PATH_TRACER pipeline cache.", ILogger::ELL_WARNING);
        return;
      }

      m_pipelineCache.object->setObjectDebugName("PATH_TRACER Pipeline Cache");
      m_logger->log("PATH_TRACER pipeline cache path: %s", ILogger::ELL_INFO, m_pipelineCache.blobPath.string().c_str());
      m_logger->log("PATH_TRACER trimmed shader cache path: %s", ILogger::ELL_INFO, m_pipelineCache.trimmedShaders.rootDir.string().c_str());
      m_logger->log("PATH_TRACER validated shader cache path: %s", ILogger::ELL_INFO, m_pipelineCache.trimmedShaders.validationDir.string().c_str());
      m_logger->log(
        "PATH_TRACER_PIPELINE_CACHE init clear=%u loaded_from_disk=%u loaded_bytes=%zu path=%s",
        ILogger::ELL_INFO,
        m_pipelineCache.clearedOnStartup ? 1u : 0u,
        m_pipelineCache.loadedFromDisk ? 1u : 0u,
        m_pipelineCache.loadedBytes,
        m_pipelineCache.blobPath.string().c_str()
      );
      if (!initialData.empty())
        m_logger->log("Loaded PATH_TRACER pipeline cache blob: %s", ILogger::ELL_INFO, m_pipelineCache.blobPath.string().c_str());
    }

    smart_refctd_ptr<IShader> tryLoadTrimmedShaderFromDisk(const IShader* sourceShader, const char* const entryPoint)
    {
      const auto cachePath = getTrimmedShaderCachePath(sourceShader, entryPoint);
      std::ifstream input(cachePath, std::ios::binary | std::ios::ate);
      if (!input.is_open())
        return nullptr;

      const auto size = input.tellg();
      if (size <= 0)
        return nullptr;

      std::vector<uint8_t> bytes(static_cast<size_t>(size));
      input.seekg(0, std::ios::beg);
      input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      if (!input)
        return nullptr;

      auto buffer = ICPUBuffer::create({ { bytes.size() }, bytes.data() });
      if (!buffer)
        return nullptr;
      buffer->setContentHash(buffer->computeContentHash());
      {
        std::lock_guard lock(m_pipelineCache.trimmedShaders.mutex);
        m_pipelineCache.trimmedShaders.loadedBytes += bytes.size();
        ++m_pipelineCache.trimmedShaders.loadedFromDiskCount;
      }
      m_logger->log(
        "PATH_TRACER_SHADER_CACHE load entrypoint=%s bytes=%zu path=%s",
        ILogger::ELL_INFO,
        entryPoint,
        bytes.size(),
        cachePath.string().c_str()
      );
      return core::make_smart_refctd_ptr<IShader>(std::move(buffer), IShader::E_CONTENT_TYPE::ECT_SPIRV, std::string(sourceShader->getFilepathHint()));
    }

    bool hasValidatedSpirvMarker(const ICPUBuffer* spirvBuffer) const
    {
      return m_system->exists(getValidatedSpirvMarkerPath(spirvBuffer), IFile::ECF_READ);
    }

    void saveValidatedSpirvMarker(const ICPUBuffer* spirvBuffer)
    {
      const auto markerPath = getValidatedSpirvMarkerPath(spirvBuffer);
      if (!ensureCacheDirectoryExists(markerPath.parent_path(), "validated shader cache directory"))
        return;

      auto tempPath = markerPath;
      tempPath += ".tmp";
      {
        std::ofstream output(tempPath, std::ios::binary | std::ios::trunc);
        if (!output.is_open())
        {
          m_logger->log("Failed to open validated shader marker temp file %s", ILogger::ELL_WARNING, tempPath.string().c_str());
          return;
        }
        output << "ok\n";
        output.flush();
        if (!output)
        {
          output.close();
          m_system->deleteFile(tempPath);
          m_logger->log("Failed to write validated shader marker %s", ILogger::ELL_WARNING, tempPath.string().c_str());
          return;
        }
      }

      finalizeCacheFile(tempPath, markerPath, "validated shader marker");
    }

    bool ensurePreparedShaderValidated(const smart_refctd_ptr<IShader>& preparedShader)
    {
      if (!preparedShader)
        return false;

      auto* const content = preparedShader->getContent();
      if (!content)
        return false;

      if (hasValidatedSpirvMarker(content))
      {
        {
          std::lock_guard lock(m_pipelineCache.trimmedShaders.mutex);
          m_pipelineCache.trimmedShaders.trimmer->markValidated(content);
        }
        return true;
      }

      {
        std::lock_guard lock(m_pipelineCache.trimmedShaders.mutex);
        if (!m_pipelineCache.trimmedShaders.trimmer->ensureValidated(content, m_logger.get()))
          return false;
      }

      saveValidatedSpirvMarker(content);
      return true;
    }

    void saveTrimmedShaderToDisk(const IShader* shader, const char* const entryPoint, const path& cachePath)
    {
      const auto* content = shader->getContent();
      if (!content || !content->getPointer() || cachePath.empty())
        return;

      if (!ensureCacheDirectoryExists(cachePath.parent_path(), "trimmed shader cache directory"))
        return;

      auto tempPath = cachePath;
      tempPath += ".tmp";
      {
        std::ofstream output(tempPath, std::ios::binary | std::ios::trunc);
        if (!output.is_open())
        {
          m_logger->log("Failed to open trimmed shader cache temp file %s", ILogger::ELL_WARNING, tempPath.string().c_str());
          return;
        }
        output.write(reinterpret_cast<const char*>(content->getPointer()), static_cast<std::streamsize>(content->getSize()));
        output.flush();
        if (!output)
        {
          output.close();
          m_system->deleteFile(tempPath);
          m_logger->log("Failed to write trimmed shader cache blob to %s", ILogger::ELL_WARNING, tempPath.string().c_str());
          return;
        }
      }

      if (!finalizeCacheFile(tempPath, cachePath, "trimmed shader cache blob"))
        return;

      {
        std::lock_guard lock(m_pipelineCache.trimmedShaders.mutex);
        m_pipelineCache.trimmedShaders.savedBytes += content->getSize();
        ++m_pipelineCache.trimmedShaders.savedToDiskCount;
      }
      m_logger->log(
        "PATH_TRACER_SHADER_CACHE save entrypoint=%s bytes=%zu path=%s",
        ILogger::ELL_INFO,
        entryPoint,
        content->getSize(),
        cachePath.string().c_str()
      );
    }

    smart_refctd_ptr<IShader> getPreparedShaderForEntryPoint(const smart_refctd_ptr<IShader>& shaderModule, const char* const entryPoint)
    {
      if (!shaderModule || shaderModule->getContentType() != IShader::E_CONTENT_TYPE::ECT_SPIRV)
        return shaderModule;

      const auto cachePath = getTrimmedShaderCachePath(shaderModule.get(), entryPoint);
      const auto cacheKey = cachePath.string();
      {
        std::lock_guard lock(m_pipelineCache.trimmedShaders.mutex);
        const auto found = m_pipelineCache.trimmedShaders.runtimeShaders.find(cacheKey);
        if (found != m_pipelineCache.trimmedShaders.runtimeShaders.end())
          return found->second;
      }

      const auto startedAt = clock_t::now();
      auto preparedShader = tryLoadTrimmedShaderFromDisk(shaderModule.get(), entryPoint);
      bool cameFromDisk = static_cast<bool>(preparedShader);
      bool wasTrimmed = false;
      if (!preparedShader)
      {
        const core::set entryPoints = { asset::ISPIRVEntryPointTrimmer::EntryPoint{ .name = entryPoint, .stage = hlsl::ShaderStage::ESS_COMPUTE } };
        const auto result = [&]()
        {
          std::lock_guard lock(m_pipelineCache.trimmedShaders.mutex);
          return m_pipelineCache.trimmedShaders.trimmer->trim(shaderModule->getContent(), entryPoints, nullptr);
        }();
        if (!result)
        {
          m_logger->log("Failed to prepare trimmed PATH_TRACER shader for %s. Falling back to the original module.", ILogger::ELL_WARNING, entryPoint);
          return shaderModule;
        }
        if (result.spirv)
        {
          result.spirv->setContentHash(result.spirv->computeContentHash());
          preparedShader = core::make_smart_refctd_ptr<IShader>(core::smart_refctd_ptr(result.spirv), IShader::E_CONTENT_TYPE::ECT_SPIRV, std::string(shaderModule->getFilepathHint()));
        }
        else
          preparedShader = shaderModule;

        saveTrimmedShaderToDisk(preparedShader.get(), entryPoint, cachePath);
        {
          std::lock_guard lock(m_pipelineCache.trimmedShaders.mutex);
          ++m_pipelineCache.trimmedShaders.generatedCount;
        }
        wasTrimmed = (preparedShader != shaderModule);
      }

      if (!ensurePreparedShaderValidated(preparedShader))
      {
        m_logger->log("Prepared PATH_TRACER shader for %s is not valid SPIR-V", ILogger::ELL_ERROR, entryPoint);
        return nullptr;
      }

      {
        std::lock_guard lock(m_pipelineCache.trimmedShaders.mutex);
        const auto [it, inserted] = m_pipelineCache.trimmedShaders.runtimeShaders.emplace(cacheKey, preparedShader);
        if (!inserted)
          preparedShader = it->second;
      }

      const auto wallMs = std::chrono::duration_cast<std::chrono::milliseconds>(clock_t::now() - startedAt).count();
      m_logger->log(
        "PATH_TRACER_SHADER_CACHE ready entrypoint=%s wall_ms=%lld from_disk=%u trimmed=%u",
        ILogger::ELL_INFO,
        entryPoint,
        static_cast<long long>(wallMs),
        cameFromDisk ? 1u : 0u,
        wasTrimmed ? 1u : 0u
      );
      return preparedShader;
    }

    void savePipelineCache()
    {
      if (!m_pipelineCache.object || !m_pipelineCache.dirty || m_pipelineCache.blobPath.empty())
        return;

      const auto saveStartedAt = clock_t::now();
      auto cpuCache = m_pipelineCache.object->convertToCPUCache();
      if (!cpuCache)
        return;

      const auto& entries = cpuCache->getEntries();
      const auto found = entries.find(m_device->getPipelineCacheKey());
      if (found == entries.end() || !found->second.bin || found->second.bin->empty())
        return;

      if (!ensureCacheDirectoryExists(m_pipelineCache.blobPath.parent_path(), "pipeline cache directory"))
        return;

      auto tempPath = m_pipelineCache.blobPath;
      tempPath += ".tmp";
      {
        std::ofstream output(tempPath, std::ios::binary | std::ios::trunc);
        if (!output.is_open())
        {
          m_logger->log("Failed to open pipeline cache temp file %s", ILogger::ELL_WARNING, tempPath.string().c_str());
          return;
        }
        output.write(reinterpret_cast<const char*>(found->second.bin->data()), static_cast<std::streamsize>(found->second.bin->size()));
        output.flush();
        if (!output)
        {
          output.close();
          m_system->deleteFile(tempPath);
          m_logger->log("Failed to write pipeline cache blob to %s", ILogger::ELL_WARNING, tempPath.string().c_str());
          return;
        }
      }

      if (!finalizeCacheFile(tempPath, m_pipelineCache.blobPath, "pipeline cache blob"))
        return;

      m_pipelineCache.dirty = false;
      m_pipelineCache.savedBytes = found->second.bin->size();
      m_pipelineCache.newlyReadyPipelinesSinceLastSave = 0ull;
      m_pipelineCache.lastSaveAt = clock_t::now();
      const auto saveElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(clock_t::now() - saveStartedAt).count();
      m_logger->log(
        "PATH_TRACER_PIPELINE_CACHE save bytes=%zu wall_ms=%lld path=%s",
        ILogger::ELL_INFO,
        m_pipelineCache.savedBytes,
        static_cast<long long>(saveElapsedMs),
        m_pipelineCache.blobPath.string().c_str()
      );
      m_logger->log("Saved PATH_TRACER pipeline cache blob: %s", ILogger::ELL_INFO, m_pipelineCache.blobPath.string().c_str());
    }

    void maybeCheckpointPipelineCache()
    {
      if (!m_pipelineCache.object || !m_pipelineCache.dirty)
        return;

      if (m_startupLog.loggedFirstRenderSubmit && !m_pipelineCache.checkpointedAfterFirstSubmit)
      {
        savePipelineCache();
        m_pipelineCache.checkpointedAfterFirstSubmit = true;
        return;
      }

      if (!m_pipelineCache.warmup.started || m_pipelineCache.warmup.loggedComplete)
        return;

      static constexpr size_t WarmupCheckpointThreshold = 4ull;
      if (m_pipelineCache.newlyReadyPipelinesSinceLastSave < WarmupCheckpointThreshold)
        return;

      const auto elapsedSinceLastSave = std::chrono::duration_cast<std::chrono::milliseconds>(clock_t::now() - m_pipelineCache.lastSaveAt).count();
      if (elapsedSinceLastSave < 1000ll)
        return;

      savePipelineCache();
    }

    smart_refctd_ptr<IShader> loadRenderShader(const E_LIGHT_GEOMETRY geometry, const bool rwmc)
    {
      switch (geometry)
      {
        case ELG_SPHERE:
          if (rwmc)
            return loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.compute.sphere.rwmc")>();
          return loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.compute.sphere")>();
        case ELG_TRIANGLE:
          if (rwmc)
            return loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.compute.triangle.rwmc")>();
          return loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.compute.triangle")>();
        case ELG_RECTANGLE:
          if (rwmc)
            return loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.compute.rectangle.rwmc")>();
          return loadPrecompiledShader<NBL_CORE_UNIQUE_STRING_LITERAL_TYPE("pt.compute.rectangle")>();
        default:
          return nullptr;
      }
    }

    struct SCommandLineOptions
    {
      bool ciMode = false;
      path ciScreenshotPath;
      std::optional<path> pipelineCacheDirOverride;
      bool clearPipelineCache = false;
      std::optional<E_LIGHT_GEOMETRY> geometryOverride;
      std::optional<E_POLYGON_METHOD> methodOverride;
      std::optional<int> sppOverride;
      std::optional<int> depthOverride;
      std::optional<bool> rwmcOverride;
      std::optional<float> rwmcStartOverride;
      std::optional<float> rwmcBaseOverride;
      std::optional<float> rwmcMinReliableLumaOverride;
      std::optional<float> rwmcKappaOverride;
    };

    size_t getRunningPipelineBuildCount() const
    {
      return cached_pipeline_state::getRunningPipelineBuildCount(m_renderPipelines, m_resolvePipelineState);
    }

    size_t getKnownRenderPipelineCount() const
    {
      size_t count = 0ull;
      bool seen[ELG_COUNT][2][EPM_COUNT] = {};
      for (auto geometry = 0u; geometry < ELG_COUNT; ++geometry)
      {
        for (auto rwmc = 0u; rwmc < 2; ++rwmc)
        {
          for (auto method = 0u; method < EPM_COUNT; ++method)
          {
            const auto pipelineMethod = static_cast<size_t>(getRenderVariantInfo(
              static_cast<E_LIGHT_GEOMETRY>(geometry),
              static_cast<E_POLYGON_METHOD>(method)
            ).pipelineMethod);
            if (seen[geometry][rwmc][pipelineMethod])
              continue;
            seen[geometry][rwmc][pipelineMethod] = true;
            ++count;
          }
        }
      }
      return count;
    }

    size_t getReadyRenderPipelineCount() const
    {
      return cached_pipeline_state::getReadyRenderPipelineCount(m_renderPipelines);
    }

    void enqueueWarmupJob(const SWarmupJob& job)
    {
      for (const auto& existing : m_pipelineCache.warmup.queue)
      {
        if (existing.type != job.type)
          continue;
        if (existing.type == SWarmupJob::E_TYPE::Resolve)
          return;
        if (
          existing.geometry == job.geometry &&
          existing.rwmc == job.rwmc &&
          getRenderVariantInfo(existing.geometry, existing.method).pipelineMethod ==
          getRenderVariantInfo(job.geometry, job.method).pipelineMethod
        )
          return;
      }
      m_pipelineCache.warmup.queue.push_back(job);
    }

    bool launchWarmupJobIfNeeded(const SWarmupJob& job)
    {
      if (job.type == SWarmupJob::E_TYPE::Resolve)
      {
        if (m_resolvePipelineState.pipeline || m_resolvePipelineState.pendingPipeline.valid())
          return false;
        ensureResolvePipeline();
        return m_resolvePipelineState.pendingPipeline.valid();
      }

      auto& pipelines = m_renderPipelines.getPipelines(job.rwmc);
      auto& pendingPipelines = m_renderPipelines.getPendingPipelines(job.rwmc);
      const auto methodIx = static_cast<size_t>(getRenderVariantInfo(job.geometry, job.method).pipelineMethod);
      if (pipelines[job.geometry][methodIx] || pendingPipelines[job.geometry][methodIx].valid())
        return false;

      ensureRenderPipeline(job.geometry, job.rwmc, job.method);
      return pendingPipelines[job.geometry][methodIx].valid();
    }

    void pumpPipelineWarmup()
    {
      if (!m_pipelineCache.warmup.started)
        return;

      while (!m_pipelineCache.warmup.queue.empty() && getRunningPipelineBuildCount() < m_pipelineCache.warmup.budget)
      {
        const auto job = m_pipelineCache.warmup.queue.front();
        m_pipelineCache.warmup.queue.pop_front();
        if (launchWarmupJobIfNeeded(job))
          ++m_pipelineCache.warmup.launchedJobs;
        else
          ++m_pipelineCache.warmup.skippedJobs;
      }

      if (!m_pipelineCache.warmup.loggedComplete && m_pipelineCache.warmup.queue.empty() && getRunningPipelineBuildCount() == 0ull)
      {
        m_pipelineCache.warmup.loggedComplete = true;
        const auto warmupElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(clock_t::now() - m_pipelineCache.warmup.beganAt).count();
        const auto readyRenderPipelines = getReadyRenderPipelineCount();
        const auto totalRenderPipelines = getKnownRenderPipelineCount();
        m_logger->log(
          "PATH_TRACER_PIPELINE_CACHE warmup_complete wall_ms=%lld queued_jobs=%zu launched_jobs=%zu skipped_jobs=%zu max_parallel=%zu ready_render=%zu total_render=%zu resolve_ready=%u",
          ILogger::ELL_INFO,
          static_cast<long long>(warmupElapsedMs),
          m_pipelineCache.warmup.queuedJobs,
          m_pipelineCache.warmup.launchedJobs,
          m_pipelineCache.warmup.skippedJobs,
          m_pipelineCache.warmup.budget,
          readyRenderPipelines,
          totalRenderPipelines,
          m_resolvePipelineState.pipeline ? 1u : 0u
        );
        logStartupEvent("pipeline_warmup_complete");
        savePipelineCache();
      }
    }

    pipeline_future_t requestComputePipelineBuild(smart_refctd_ptr<IShader> shaderModule, IGPUPipelineLayout* const pipelineLayout, const char* const entryPoint)
    {
      if (!shaderModule)
        return {};

      return std::async(
        std::launch::async,
        [
          this,
          device = m_device,
          pipelineCache = m_pipelineCache.object,
          shader = std::move(shaderModule),
          layout = smart_refctd_ptr<IGPUPipelineLayout>(pipelineLayout),
          requiredSubgroupSize = m_requiredSubgroupSize,
          logger = m_logger.get(),
          entryPointName = std::string(entryPoint),
          cacheLoadedFromDisk = m_pipelineCache.loadedFromDisk
        ]() -> smart_refctd_ptr<IGPUComputePipeline>
        {
          const auto startedAt = clock_t::now();
          auto preparedShader = getPreparedShaderForEntryPoint(shader, entryPointName.c_str());
          if (!preparedShader)
            return nullptr;
          smart_refctd_ptr<IGPUComputePipeline> pipeline;
          IGPUComputePipeline::SCreationParams params = {};
          params.layout = layout.get();
          params.shader.shader = preparedShader.get();
          params.shader.entryPoint = entryPointName.c_str();
          params.shader.entries = nullptr;
          params.cached.requireFullSubgroups = true;
          params.shader.requiredSubgroupSize = requiredSubgroupSize;
          if (!device->createComputePipelines(pipelineCache.get(), { &params, 1 }, &pipeline))
          {
            if (logger)
              logger->log("Failed to create precompiled path tracing pipeline for %s", ILogger::ELL_ERROR, entryPointName.c_str());
            return nullptr;
          }
          if (logger)
          {
            const auto wallMs = std::chrono::duration_cast<std::chrono::milliseconds>(clock_t::now() - startedAt).count();
            logger->log(
              "PATH_TRACER_PIPELINE_BUILD entrypoint=%s wall_ms=%lld cache_loaded_from_disk=%u",
              ILogger::ELL_INFO,
              entryPointName.c_str(),
              static_cast<long long>(wallMs),
              cacheLoadedFromDisk ? 1u : 0u
            );
          }
          return pipeline;
        }
      );
    }

    void pollPendingPipeline(pipeline_future_t& future, smart_refctd_ptr<IGPUComputePipeline>& pipeline)
    {
      if (cached_pipeline_state::pollPendingPipeline(future, pipeline))
      {
        m_pipelineCache.dirty = true;
        ++m_pipelineCache.newlyReadyPipelinesSinceLastSave;
      }
    }

    void pollPendingPipelines()
    {
      cached_pipeline_state::pollPendingPipelines(
        m_renderPipelines,
        m_resolvePipelineState,
        m_pipelineCache.dirty,
        m_pipelineCache.newlyReadyPipelinesSinceLastSave
      );
    }

    void waitForPendingPipelines()
    {
      cached_pipeline_state::waitForPendingPipelines(
        m_renderPipelines,
        m_resolvePipelineState,
        m_pipelineCache.dirty,
        m_pipelineCache.newlyReadyPipelinesSinceLastSave
      );
    }

    IGPUComputePipeline* ensureRenderPipeline(const E_LIGHT_GEOMETRY geometry, const bool rwmc, const E_POLYGON_METHOD polygonMethod)
    {
      auto& pipelines = m_renderPipelines.getPipelines(rwmc);
      auto& pendingPipelines = m_renderPipelines.getPendingPipelines(rwmc);
      const auto variantInfo = getRenderVariantInfo(geometry, polygonMethod);
      const auto methodIx = static_cast<size_t>(variantInfo.pipelineMethod);
      auto& pipeline = pipelines[geometry][methodIx];
      auto& future = pendingPipelines[geometry][methodIx];

      pollPendingPipeline(future, pipeline);
      if (pipeline)
        return pipeline.get();

      if (!future.valid())
      {
        const auto& shaders = m_renderPipelines.getShaders(rwmc);
        auto* const layout = rwmc ? m_rwmcRenderPipelineLayout.get() : m_renderPipelineLayout.get();
        future = requestComputePipelineBuild(shaders[geometry], layout, variantInfo.entryPoint);
      }

      return nullptr;
    }

    IGPUComputePipeline* ensureResolvePipeline()
    {
      pollPendingPipeline(m_resolvePipelineState.pendingPipeline, m_resolvePipelineState.pipeline);
      if (m_resolvePipelineState.pipeline)
        return m_resolvePipelineState.pipeline.get();

      if (!m_resolvePipelineState.pendingPipeline.valid())
        m_resolvePipelineState.pendingPipeline = requestComputePipelineBuild(m_resolvePipelineState.shader, m_resolvePipelineState.layout.get(), "resolve");

      return nullptr;
    }

    void kickoffPipelineWarmup()
    {
      m_pipelineCache.warmup.started = true;
      m_pipelineCache.warmup.queue.clear();
      m_pipelineCache.warmup.loggedComplete = false;
      m_pipelineCache.warmup.beganAt = clock_t::now();
      m_pipelineCache.warmup.budget = getBackgroundPipelineBuildBudget();
      m_pipelineCache.warmup.queuedJobs = 0ull;
      m_pipelineCache.warmup.launchedJobs = 0ull;
      m_pipelineCache.warmup.skippedJobs = 0ull;
      const auto currentGeometry = static_cast<E_LIGHT_GEOMETRY>(guiControlled.PTPipeline);
      const auto currentMethod = static_cast<E_POLYGON_METHOD>(guiControlled.polygonMethod);
      const auto enqueueRenderVariants = [this, currentGeometry](const E_LIGHT_GEOMETRY geometry, const E_POLYGON_METHOD preferredMethod) -> void
      {
        const auto enqueueForMethods = [this, geometry](const std::initializer_list<E_POLYGON_METHOD> methods, const bool preferRWMC) -> void
        {
          const bool rwmcOrder[2] = { preferRWMC, !preferRWMC };
          for (const auto method : methods)
          {
            for (const auto rwmc : rwmcOrder)
            {
              enqueueWarmupJob({
                .type = SWarmupJob::E_TYPE::Render,
                .geometry = geometry,
                .rwmc = rwmc,
                .method = method
              });
            }
          }
        };

        const bool preferRWMC = geometry == currentGeometry ? guiControlled.useRWMC : false;
        switch (geometry)
        {
        case ELG_SPHERE:
          enqueueForMethods({ EPM_SOLID_ANGLE }, preferRWMC);
          break;
        case ELG_TRIANGLE:
        {
          switch (preferredMethod)
          {
          case EPM_AREA:
            enqueueForMethods({ EPM_AREA, EPM_SOLID_ANGLE, EPM_PROJECTED_SOLID_ANGLE }, preferRWMC);
            break;
          case EPM_SOLID_ANGLE:
            enqueueForMethods({ EPM_SOLID_ANGLE, EPM_AREA, EPM_PROJECTED_SOLID_ANGLE }, preferRWMC);
            break;
          case EPM_PROJECTED_SOLID_ANGLE:
          default:
            enqueueForMethods({ EPM_PROJECTED_SOLID_ANGLE, EPM_AREA, EPM_SOLID_ANGLE }, preferRWMC);
            break;
          }
          break;
        }
        case ELG_RECTANGLE:
          switch (preferredMethod)
          {
          case EPM_AREA:
            enqueueForMethods({ EPM_AREA, EPM_SOLID_ANGLE, EPM_PROJECTED_SOLID_ANGLE }, preferRWMC);
            break;
          case EPM_SOLID_ANGLE:
            enqueueForMethods({ EPM_SOLID_ANGLE, EPM_AREA, EPM_PROJECTED_SOLID_ANGLE }, preferRWMC);
            break;
          case EPM_PROJECTED_SOLID_ANGLE:
          default:
            enqueueForMethods({ EPM_PROJECTED_SOLID_ANGLE, EPM_SOLID_ANGLE, EPM_AREA }, preferRWMC);
            break;
          }
          break;
        default:
          break;
        }
      };

      enqueueRenderVariants(currentGeometry, currentMethod);
      for (auto geometry = 0u; geometry < ELG_COUNT; ++geometry)
      {
        const auto geometryEnum = static_cast<E_LIGHT_GEOMETRY>(geometry);
        if (geometryEnum == currentGeometry)
          continue;
        enqueueRenderVariants(geometryEnum, currentMethod);
      }
      enqueueWarmupJob({ .type = SWarmupJob::E_TYPE::Resolve });
      m_pipelineCache.warmup.queuedJobs = m_pipelineCache.warmup.queue.size();
      const auto logicalConcurrency = std::thread::hardware_concurrency();
      m_logger->log(
        "PATH_TRACER_PIPELINE_CACHE warmup_start queued_jobs=%zu max_parallel=%zu logical_threads=%u current_geometry=%u current_method=%u",
        ILogger::ELL_INFO,
        m_pipelineCache.warmup.queuedJobs,
        m_pipelineCache.warmup.budget,
        logicalConcurrency,
        static_cast<uint32_t>(currentGeometry),
        static_cast<uint32_t>(currentMethod)
      );
      pumpPipelineWarmup();
    }

    IGPUComputePipeline* pickPTPipeline()
    {
      return ensureRenderPipeline(
        static_cast<E_LIGHT_GEOMETRY>(guiControlled.PTPipeline),
        guiControlled.useRWMC,
        static_cast<E_POLYGON_METHOD>(guiControlled.polygonMethod)
      );
    }

  private:
    smart_refctd_ptr<IWindow> m_window;
    smart_refctd_ptr<CSimpleResizeSurface<CDefaultSwapchainFramebuffers>> m_surface;

    // gpu resources
    smart_refctd_ptr<IGPUCommandPool> m_cmdPool;
    SRenderPipelineStorage m_renderPipelines;
    smart_refctd_ptr<IGPUPipelineLayout> m_renderPipelineLayout;
    smart_refctd_ptr<IGPUPipelineLayout> m_rwmcRenderPipelineLayout;
    SResolvePipelineState m_resolvePipelineState;
    smart_refctd_ptr<IGPUGraphicsPipeline> m_presentPipeline;
    IPipelineBase::SUBGROUP_SIZE m_requiredSubgroupSize = IPipelineBase::SUBGROUP_SIZE::UNKNOWN;
    uint64_t m_realFrameIx = 0;
    std::array<smart_refctd_ptr<IGPUCommandBuffer>, MaxFramesInFlight> m_cmdBufs;
    ISimpleManagedSurface::SAcquireResult m_currentImageAcquire = {};
    smart_refctd_ptr<IGPUDescriptorSet> m_descriptorSet, m_presentDescriptorSet;

    core::smart_refctd_ptr<IDescriptorPool> m_guiDescriptorSetPool;

    // system resources
    core::smart_refctd_ptr<InputSystem> m_inputSystem;
        InputSystem::ChannelReader<IMouseEventChannel> mouse;
    InputSystem::ChannelReader<IKeyboardEventChannel> keyboard;

    // pathtracer resources
    smart_refctd_ptr<IGPUImageView> m_envMapView, m_scrambleView;
    smart_refctd_ptr<IGPUBuffer> m_sequenceBuffer;
    smart_refctd_ptr<IGPUImageView> m_outImgView;
    smart_refctd_ptr<IGPUImageView> m_cascadeView;
    smart_refctd_ptr<IGPUImageView> m_lumaMapView;
    smart_refctd_ptr<IGPUImageView> m_warpMapView;
    uint8_t m_sequenceSamplesLog2;

    // sync
    smart_refctd_ptr<ISemaphore> m_semaphore;

    // image upload resources
    smart_refctd_ptr<ISemaphore> m_scratchSemaphore;
    SIntendedSubmitInfo m_intendedSubmit;

    struct C_UI
    {
      nbl::core::smart_refctd_ptr<nbl::ext::imgui::UI> manager;

      struct
      {
        core::smart_refctd_ptr<video::IGPUSampler> gui, scene;
      } samplers;

      core::smart_refctd_ptr<IGPUDescriptorSet> descriptorSet;
    } m_ui;

    core::smart_refctd_ptr<ext::cameras::CFPSCamera> m_camera;
    ext::cameras::CCameraMouseKeyboardController m_cameraController;
    hlsl::float32_t4x4 m_cameraProjection = hlsl::float32_t4x4(1.0f);
    bool m_showUI;
    bool m_exitRequested = false;
    bool m_sceneScreenshotRequested = false;
    bool m_sceneScreenshotExitAfterCapture = false;
    bool m_ciScreenshotCaptured = false;
    uint32_t m_ciRenderableFrameCounter = 0u;
    uint64_t m_sceneScreenshotCounter = 0ull;
    std::optional<path> m_pendingSceneScreenshotPath;
    core::smart_refctd_ptr<CEnvmapWarpGenerator::SSession> m_session;

    video::CDumbPresentationOracle m_oracle;

    uint16_t gcIndex = {};

    struct GUIControllables
    {
      float fov = 60.f, zNear = 0.1f, zFar = 10000.f, moveSpeed = 1.f, rotateSpeed = 1.f;
      float viewWidth = 10.f;
      float camYAngle = 165.f / 180.f * 3.14159f;
      float camXAngle = 32.f / 180.f * 3.14159f;
      int PTPipeline = E_LIGHT_GEOMETRY::ELG_SPHERE;
      int polygonMethod = EPM_PROJECTED_SOLID_ANGLE;
      int envMethod = EEM_HIERARCHICAL_WARP;
      int spp = 32;
      int depth = 3;
      rwmc::SResolveParameters::SCreateParams rwmcParams;
      bool useRWMC = false;
      bool useKrivanekCompensation = false;
      bool useEnvmap = false;
      bool useNEE = false;
    };
    GUIControllables guiControlled;

    hlsl::float32_t4x4 m_lightModelMatrix = {
      0.3f, 0.0f, 0.0f, 0.0f,
      0.0f, 0.3f, 0.0f, 0.0f,
      0.0f, 0.0f, 0.3f, 0.0f,
      -1.0f, 1.5f, 0.0f, 1.0f,
    };
    TransformRequestParams m_transformParams;

    clock_t::time_point m_startupBeganAt = clock_t::now();
    SCommandLineOptions m_commandLine;
    SStartupLogState m_startupLog;
    SPipelineCacheState m_pipelineCache;
    IGPUCommandBuffer::SClearColorValue clearColor = { .float32 = {0.f,0.f,0.f,1.f} };
    core::smart_refctd_ptr<video::CEnvmapWarpGenerator> m_envmapWarpGenerator;
};

NBL_MAIN_FUNC(HLSLComputePathtracer)
