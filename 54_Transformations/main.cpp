// Copyright (C) 2018-2020 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#define _NBL_STATIC_LIB_
#include <nabla.h>
#include "nbl/builtin/hlsl/format/shared_exp.hlsl"
#include "nbl/builtin/hlsl/shapes/aabb.hlsl"
#include "nbl/builtin/hlsl/math/linalg/fast_affine.hlsl"
#include "nbl/builtin/hlsl/math/linalg/transform.hlsl"
#include "nbl/builtin/hlsl/math/thin_lens_projection.hlsl"

#include "../common/CommonAPI.h"

using namespace nbl;
using namespace core;

const char* vertexSource = R"===(
#version 430 core

#include "nbl/builtin/glsl/transform_tree/render_descriptor_set.glsl"

layout(location = 0) in vec3 vPos;
layout(location = 3) in vec3 vNormal;
layout(location = 4) in vec4 vCol;

layout( push_constant, row_major ) uniform Block {
	mat4 viewProj;
} PushConstants;

layout(location = 0) out vec3 Color;
layout(location = 1) out vec3 Normal;

#include "nbl/builtin/glsl/utils/transform.glsl"
#include "nbl/builtin/glsl/utils/normal_encode.glsl"
#include "nbl/builtin/glsl/utils/normal_decode.glsl"
void main()
{
	const vec3 lcpos = vPos*vCol.a; // color's alpha has encoded scale
	const vec3 worldPos = nbl_glsl_pseudoMul3x4with3x1(nodeGlobalTransforms.data[gl_InstanceIndex],lcpos);

	gl_Position = nbl_glsl_pseudoMul4x4with3x1(PushConstants.viewProj,worldPos);
	Color = vCol.xyz;

	Normal = normalize(nbl_glsl_CompressedNormalMatrix_t_decode(nodeNormalMatrix.data[gl_InstanceIndex])*vNormal);
}
)===";

const char* fragmentSource = R"===(
#version 430 core
layout(location = 0) in vec3 Color;
layout(location = 1) in vec3 Normal;
layout(location = 0) out vec4 pixelColor;
void main()
{
	vec3 normal = normalize(Normal);
	float ambient = 0.2;
	float diffuse = 0.8;
	float cos_theta_term = max(dot(normal,vec3(3.0,5.0,-4.0)),0.0);
	float fresnel = 0.0; //not going to implement yet, not important
	float specular = 0.0;///pow(max(dot(halfVector,normal),0.0),shininess);
	const float sunPower = 3.14156*0.3;
	pixelColor = vec4(Color, 1)*sunPower*(ambient+mix(diffuse,specular,fresnel)*cos_theta_term/3.14159);
}
)===";

struct InstanceData {
	alignas(16) hlsl::float32_t3 color = hlsl::float32_t3(0.f);
	alignas(16) hlsl::float32_t3x4 modelMatrix = hlsl::float32_t3x4(1.f);
};

// I was tempted to name this PlanetData but Sun and Moon are not planets xD
struct SolarSystemObject {
	scene::ITransformTree::node_t node;
	scene::ITransformTree::node_t parentIndex;
	float yRotationSpeed = 0.0f;
	float zRotationSpeed = 0.0f;
	float scale = 1.0f;
	hlsl::float32_t3 initialRelativePosition = hlsl::float32_t3(0.f);
	hlsl::float32_t3x4 matForChildren = hlsl::float32_t3x4(1.f);

	hlsl::float32_t3x4 getTform() const
	{
		hlsl::float32_t3x4 t(scale);
		hlsl::math::linalg::setTranslation(t, initialRelativePosition);
		return t;
	}
};

struct GPUObject {
	core::smart_refctd_ptr<video::IGPUMeshBuffer> gpuMesh;
	core::smart_refctd_ptr<video::IGPUGraphicsPipeline> graphicsPipeline;
};

static core::smart_refctd_ptr<asset::ICPUMeshBuffer> createMeshBufferFromGeomCreatorReturnType(
	asset::IGeometryCreator::return_type& _data,
	asset::IAssetManager* _manager,
	asset::ICPUSpecializedShader** _shadersBegin, asset::ICPUSpecializedShader** _shadersEnd)
{
	//creating pipeline just to forward vtx and primitive params
	auto pipeline = core::make_smart_refctd_ptr<asset::ICPURenderpassIndependentPipeline>(
		nullptr, _shadersBegin, _shadersEnd,
		_data.inputParams,
		asset::SBlendParams(),
		_data.assemblyParams,
		asset::SRasterizationParams()
		);

	auto mb = core::make_smart_refctd_ptr<asset::ICPUMeshBuffer>(
		nullptr, nullptr,
		_data.bindings, std::move(_data.indexBuffer)
		);

	mb->setIndexCount(_data.indexCount);
	mb->setIndexType(_data.indexType);
	mb->setBoundingBox(_data.bbox);
	mb->setPipeline(std::move(pipeline));
	constexpr auto NORMAL_ATTRIBUTE = 3;
	mb->setNormalAttributeIx(NORMAL_ATTRIBUTE);

	return mb;

}

class TransformationApp : public ApplicationBase
{
		_NBL_STATIC_INLINE_CONSTEXPR uint32_t WIN_W = 1280;
		_NBL_STATIC_INLINE_CONSTEXPR uint32_t WIN_H = 720;
		_NBL_STATIC_INLINE_CONSTEXPR uint32_t FRAMES_IN_FLIGHT = 5u;

		_NBL_STATIC_INLINE_CONSTEXPR uint32_t ObjectCount = 11u;

		_NBL_STATIC_INLINE_CONSTEXPR uint32_t FRAME_COUNT = 500000u;
		_NBL_STATIC_INLINE_CONSTEXPR uint64_t MAX_TIMEOUT = 99999999999999ull;

		_NBL_STATIC_INLINE_CONSTEXPR float SimulationSpeedScale = 0.03f; //! Instance Data

	public:
		void setWindow(core::smart_refctd_ptr<nbl::ui::IWindow>&& wnd) override
		{
			window = std::move(wnd);
		}
		void setSystem(core::smart_refctd_ptr<nbl::system::ISystem>&& s) override
		{
			system = std::move(s);
		}
		nbl::ui::IWindow* getWindow() override
		{
			return window.get();
		}
		video::IAPIConnection* getAPIConnection() override
		{
			return gl.get();
		}
		video::ILogicalDevice* getLogicalDevice()  override
		{
			return device.get();
		}
		video::IGPURenderpass* getRenderpass() override
		{
			return renderpass.get();
		}
		void setSurface(core::smart_refctd_ptr<video::ISurface>&& s) override
		{
			surface = std::move(s);
		}
		void setFBOs(std::vector<core::smart_refctd_ptr<video::IGPUFramebuffer>>& f) override
		{
			for (int i = 0; i < f.size(); i++)
			{
				fbo->begin()[i] = core::smart_refctd_ptr(f[i]);
			}
		}
		void setSwapchain(core::smart_refctd_ptr<video::ISwapchain>&& s) override
		{
			swapchain = std::move(s);
		}
		uint32_t getSwapchainImageCount() override
		{
			return swapchain->getImageCount();
		}
		virtual nbl::asset::E_FORMAT getDepthFormat() override
		{
			return nbl::asset::EF_D32_SFLOAT;
		}
		APP_CONSTRUCTOR(TransformationApp)
		void onAppInitialized_impl() override
		{
			const auto swapchainImageUsage = static_cast<asset::IImage::E_USAGE_FLAGS>(asset::IImage::EUF_COLOR_ATTACHMENT_BIT);
			std::array<asset::E_FORMAT, 1> acceptableSurfaceFormats = { asset::EF_B8G8R8A8_SRGB };

			CommonAPI::InitParams initParams;
			initParams.window = core::smart_refctd_ptr(window);
			initParams.apiType = video::EAT_VULKAN;
			initParams.appName = { "Solar System Transformations" };
			initParams.framesInFlight = FRAMES_IN_FLIGHT;
			initParams.windowWidth = WIN_W;
			initParams.windowHeight = WIN_H;
			initParams.swapchainImageCount = 3u;
			initParams.swapchainImageUsage = swapchainImageUsage;
			initParams.depthFormat = nbl::asset::EF_D32_SFLOAT;
			initParams.acceptableSurfaceFormats = acceptableSurfaceFormats.data();
			initParams.acceptableSurfaceFormatCount = acceptableSurfaceFormats.size();
			auto initOutput = CommonAPI::InitWithDefaultExt(std::move(initParams));

			window = std::move(initParams.window);
			windowCb = std::move(initParams.windowCb);
			surface = std::move(initOutput.surface);
			utils = std::move(initOutput.utilities);
			device = std::move(initOutput.logicalDevice);
			physicalDevice = initOutput.physicalDevice;
			queues = std::move(initOutput.queues);
			renderpass = std::move(initOutput.renderToSwapchainRenderpass);
			commandPools = std::move(initOutput.commandPools);
			system = std::move(initOutput.system);
			assetManager = std::move(initOutput.assetManager);
			cpu2gpuParams = std::move(initOutput.cpu2gpuParams);
			logger = std::move(initOutput.logger);
			inputSystem = std::move(initOutput.inputSystem);
			m_swapchainCreationParams = std::move(initOutput.swapchainCreationParams);
			
			auto* transferUpQueue = queues[decltype(initOutput)::EQT_TRANSFER_UP];

			CommonAPI::createSwapchain(std::move(device), m_swapchainCreationParams, WIN_W, WIN_H, swapchain);
			assert(swapchain);
			fbo = CommonAPI::createFBOWithSwapchainImages(
				swapchain->getImageCount(), WIN_W, WIN_H,
				device, swapchain, renderpass,
				nbl::asset::EF_D32_SFLOAT
			);

			transferUpCommandPools = commandPools[CommonAPI::InitOutput::EQT_TRANSFER_UP];

			//create one command buffer for every pool
			for (size_t i = 0; i < FRAMES_IN_FLIGHT; i++)
			{
				device->createCommandBuffers(transferUpCommandPools[i].get(), nbl::video::IGPUCommandBuffer::EL_PRIMARY, 1u, &cmdbuf[i]);
			}
			
			//warning! frames in flight is lower than needed
			_NBL_DEBUG_BREAK_IF(FRAMES_IN_FLIGHT < swapchain->getImageCount())
				

			nbl::video::IGPUObjectFromAssetConverter CPU2GPU;

			using transform_tree_t = scene::ITransformTreeWithNormalMatrices;
			const size_t parentPropSz = sizeof(transform_tree_t::parent_t);
			const size_t relTformPropSz = sizeof(transform_tree_t::relative_transform_t);
			const size_t modifStampPropSz = sizeof(transform_tree_t::modified_stamp_t);
			const size_t globalTformPropSz = sizeof(transform_tree_t::global_transform_t);
			const size_t recompStampPropSz = sizeof(transform_tree_t::recomputed_stamp_t);
			const size_t normalMatrixPropSz = sizeof(transform_tree_t::normal_matrix_t);

			constexpr uint32_t GlobalTformPropNum = 3u;

			const size_t minSSBOAlignment = physicalDevice->getLimits().minSSBOAlignment;
			const size_t offset_parent = 0u;
			const size_t offset_relTform = core::alignUp(offset_parent + parentPropSz * ObjectCount, minSSBOAlignment);
			const size_t offset_modifStamp = core::alignUp(offset_relTform + relTformPropSz * ObjectCount, minSSBOAlignment);
			const size_t offset_globalTform = core::alignUp(offset_modifStamp + modifStampPropSz * ObjectCount, minSSBOAlignment);
			const size_t offset_recompStamp = core::alignUp(offset_globalTform + globalTformPropSz * ObjectCount, minSSBOAlignment);
			const size_t offset_normalMatrix = core::alignUp(offset_recompStamp + recompStampPropSz * ObjectCount, minSSBOAlignment);

			const size_t ssboSz = offset_normalMatrix + normalMatrixPropSz * ObjectCount;

			video::IGPUBuffer::SCreationParams ssboCreationParams;
			ssboCreationParams.usage = asset::IBuffer::EUF_STORAGE_BUFFER_BIT;
			ssboCreationParams.queueFamilyIndexCount = 0u;
			ssboCreationParams.queueFamilyIndices = nullptr;
			ssboCreationParams.size = ssboSz;

			auto ssbo_buf = device->createBuffer(std::move(ssboCreationParams));
			device->allocate(ssbo_buf->getMemoryReqs(), { ssbo_buf.get() });

			asset::SBufferRange<video::IGPUBuffer> propBufs[transform_tree_t::property_pool_t::PropertyCount];
			for (uint32_t i=0u; i<transform_tree_t::property_pool_t::PropertyCount; ++i)
				propBufs[i].buffer = ssbo_buf;
			propBufs[0].offset = offset_parent;
			propBufs[0].size = parentPropSz * ObjectCount;
			propBufs[1].offset = offset_relTform;
			propBufs[1].size = relTformPropSz * ObjectCount;
			propBufs[2].offset = offset_modifStamp;
			propBufs[2].size = modifStampPropSz * ObjectCount;
			propBufs[3].offset = offset_globalTform;
			propBufs[3].size = globalTformPropSz * ObjectCount;
			propBufs[4].offset = offset_recompStamp;
			propBufs[4].size = recompStampPropSz * ObjectCount;
			propBufs[5].offset = offset_normalMatrix;
			propBufs[5].size = normalMatrixPropSz * ObjectCount;

			tt = transform_tree_t::create(device.get(),propBufs,ObjectCount,true); // A contiguous Pool for a TT is unusually used because we index into with with `gl_InstanceIndex`.
			ttm = scene::ITransformTreeManager::create(utils.get(), transferUpQueue);

			if (!ttm.get())
				return;

			debugDrawPipeline = ttm->createDebugPipeline<transform_tree_t>(renderpass);
			ttRenderDS = tt->getRenderDescriptorSet();

			auto ppHandler = core::make_smart_refctd_ptr<video::CPropertyPoolHandler>(core::smart_refctd_ptr(device));

			constexpr uint32_t NumSolarSystemObjects = ObjectCount;
			constexpr uint32_t NumInstances = NumSolarSystemObjects;

			// GPU data pool 
			//auto propertyPool = video::CPropertyPool<core::allocator,InstanceData,SolarSystemObject>::create(device.get(),blocks,NumSolarSystemObjects);

			// SolarSystemObject and InstanceData have 1-to-1 relationship
			core::vector<InstanceData> instancesData;
			instancesData.resize(NumInstances);
			solarSystemObjectsData.resize(NumInstances);

			// allocate node handles from the transform tree
			core::vector<scene::ITransformTree::node_t> tmp_nodes(NumInstances, scene::ITransformTree::invalid_node);
			{
				bool success = tt->allocateNodes({ tmp_nodes.data(),tmp_nodes.data() + tmp_nodes.size() });
				if (!success)
					exit(-1);
				auto objectIt = solarSystemObjectsData.begin();
				for (auto nodeID : tmp_nodes)
					(objectIt++)->node = nodeID;
			}

			// Sun
			uint32_t constexpr sunIndex = 0u;
			instancesData[sunIndex].color = hlsl::float32_t3(0.8f, 1.0f, 0.1f);
			solarSystemObjectsData[sunIndex].parentIndex = scene::ITransformTree::invalid_node;
			solarSystemObjectsData[sunIndex].yRotationSpeed = 0.0f;
			solarSystemObjectsData[sunIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[sunIndex].scale = 5.0f;
			solarSystemObjectsData[sunIndex].initialRelativePosition = hlsl::float32_t3(0.0f, 0.0f, 0.0f);
			const auto sun_node = solarSystemObjectsData[sunIndex].node;

			// Mercury
			uint32_t constexpr mercuryIndex = 1u;
			instancesData[mercuryIndex].color = hlsl::float32_t3(0.7f, 0.3f, 0.1f);
			solarSystemObjectsData[mercuryIndex].parentIndex = sun_node;
			solarSystemObjectsData[mercuryIndex].yRotationSpeed = 0.5f;
			solarSystemObjectsData[mercuryIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[mercuryIndex].scale = 0.5f;
			solarSystemObjectsData[mercuryIndex].initialRelativePosition = hlsl::float32_t3(4.0f, 0.0f, 0.0f);

			// Venus
			uint32_t constexpr venusIndex = 2u;
			instancesData[venusIndex].color = hlsl::float32_t3(0.8f, 0.6f, 0.1f);
			solarSystemObjectsData[venusIndex].parentIndex = sun_node;
			solarSystemObjectsData[venusIndex].yRotationSpeed = 0.8f;
			solarSystemObjectsData[venusIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[venusIndex].scale = 1.0f;
			solarSystemObjectsData[venusIndex].initialRelativePosition = hlsl::float32_t3(8.0f, 0.0f, 0.0f);

			// Earth
			uint32_t constexpr earthIndex = 3u;
			instancesData[earthIndex].color = hlsl::float32_t3(0.1f, 0.4f, 0.8f);
			solarSystemObjectsData[earthIndex].parentIndex = sun_node;
			solarSystemObjectsData[earthIndex].yRotationSpeed = 1.0f;
			solarSystemObjectsData[earthIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[earthIndex].scale = 2.0f;
			solarSystemObjectsData[earthIndex].initialRelativePosition = hlsl::float32_t3(12.0f, 0.0f, 0.0f);

			// Moon
			uint32_t constexpr moonIndex = 10u;
			instancesData[moonIndex].color = hlsl::float32_t3(0.3f, 0.2f, 0.25f);
			solarSystemObjectsData[moonIndex].parentIndex = solarSystemObjectsData[earthIndex].node;
			solarSystemObjectsData[moonIndex].yRotationSpeed = 2.2f;
			solarSystemObjectsData[moonIndex].zRotationSpeed = 0.f;
			solarSystemObjectsData[moonIndex].scale = 0.4f;
			solarSystemObjectsData[moonIndex].initialRelativePosition = hlsl::float32_t3(2.5f, 0.0f, 0.0f);

			// Mars
			uint32_t constexpr marsIndex = 4u;
			instancesData[marsIndex].color = hlsl::float32_t3(0.9f, 0.3f, 0.1f);
			solarSystemObjectsData[marsIndex].parentIndex = sun_node;
			solarSystemObjectsData[marsIndex].yRotationSpeed = 2.0f;
			solarSystemObjectsData[marsIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[marsIndex].scale = 1.5f;
			solarSystemObjectsData[marsIndex].initialRelativePosition = hlsl::float32_t3(16.0f, 0.0f, 0.0f);

			// Jupiter
			uint32_t constexpr jupiterIndex = 5u;
			instancesData[jupiterIndex].color = hlsl::float32_t3(0.6f, 0.4f, 0.4f);
			solarSystemObjectsData[jupiterIndex].parentIndex = sun_node;
			solarSystemObjectsData[jupiterIndex].yRotationSpeed = 11.0f;
			solarSystemObjectsData[jupiterIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[jupiterIndex].scale = 4.0f;
			solarSystemObjectsData[jupiterIndex].initialRelativePosition = hlsl::float32_t3(20.0f, 0.0f, 0.0f);

			// Saturn
			uint32_t constexpr saturnIndex = 6u;
			instancesData[saturnIndex].color = hlsl::float32_t3(0.7f, 0.7f, 0.5f);
			solarSystemObjectsData[saturnIndex].parentIndex = sun_node;
			solarSystemObjectsData[saturnIndex].yRotationSpeed = 30.0f;
			solarSystemObjectsData[saturnIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[saturnIndex].scale = 3.0f;
			solarSystemObjectsData[saturnIndex].initialRelativePosition = hlsl::float32_t3(24.0f, 0.0f, 0.0f);

			// Uranus
			uint32_t constexpr uranusIndex = 7u;
			instancesData[uranusIndex].color = hlsl::float32_t3(0.4f, 0.4f, 0.6f);
			solarSystemObjectsData[uranusIndex].parentIndex = sun_node;
			solarSystemObjectsData[uranusIndex].yRotationSpeed = 40.0f;
			solarSystemObjectsData[uranusIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[uranusIndex].scale = 3.5f;
			solarSystemObjectsData[uranusIndex].initialRelativePosition = hlsl::float32_t3(28.0f, 0.0f, 0.0f);

			// Neptune
			uint32_t constexpr neptuneIndex = 8u;
			instancesData[neptuneIndex].color = hlsl::float32_t3(0.5f, 0.2f, 0.9f);
			solarSystemObjectsData[neptuneIndex].parentIndex = sun_node;
			solarSystemObjectsData[neptuneIndex].yRotationSpeed = 50.0f;
			solarSystemObjectsData[neptuneIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[neptuneIndex].scale = 4.0f;
			solarSystemObjectsData[neptuneIndex].initialRelativePosition = hlsl::float32_t3(32.0f, 0.0f, 0.0f);

			// Pluto 
			uint32_t constexpr plutoIndex = 9u;
			instancesData[plutoIndex].color = hlsl::float32_t3(0.7f, 0.5f, 0.5f);
			solarSystemObjectsData[plutoIndex].parentIndex = sun_node;
			solarSystemObjectsData[plutoIndex].yRotationSpeed = 1.0f;
			solarSystemObjectsData[plutoIndex].zRotationSpeed = 0.0f;
			solarSystemObjectsData[plutoIndex].scale = 0.5f;
			solarSystemObjectsData[plutoIndex].initialRelativePosition = hlsl::float32_t3(36.0f, 0.0f, 0.0f);

			// upload data
			{
				auto* q = device->getQueue(transferUpCommandPools[0]->getQueueFamilyIndex(), 0u);

				nbl::core::smart_refctd_ptr<nbl::video::IGPUCommandBuffer> cmdbuf_nodes;
				device->createCommandBuffers(transferUpCommandPools[0].get(), nbl::video::IGPUCommandBuffer::EL_PRIMARY, 1u, &cmdbuf_nodes);

				auto fence_nodes = device->createFence(static_cast<nbl::video::IGPUFence::E_CREATE_FLAGS>(0));

				core::vector<scene::ITransformTree::parent_t> tmp_parents(NumInstances);
				core::vector<scene::ITransformTree::relative_transform_t> tmp_transforms(NumInstances);
				for (auto i = 0u; i < NumInstances; i++)
				{
					tmp_parents[i] = solarSystemObjectsData[i].parentIndex;
					tmp_transforms[i] = solarSystemObjectsData[i].getTform();
				}
				video::IGPUBuffer::SCreationParams nodebufParams;
				nodebufParams.size = sizeof(scene::ITransformTree::node_t) * NumInstances;
				nodebufParams.usage = core::bitflag(asset::IBuffer::EUF_STORAGE_BUFFER_BIT) | asset::IBuffer::EUF_TRANSFER_DST_BIT;
				auto tmp_node_buf = utils->createFilledDeviceLocalBufferOnDedMem(q, std::move(nodebufParams), tmp_nodes.data());
				tmp_node_buf->setObjectDebugName("Temporary Nodes");

				video::IGPUBuffer::SCreationParams parentbufParams;
				parentbufParams.size = sizeof(scene::ITransformTree::parent_t) * NumInstances;
				parentbufParams.usage = core::bitflag(asset::IBuffer::EUF_STORAGE_BUFFER_BIT) | asset::IBuffer::EUF_TRANSFER_DST_BIT;
				auto tmp_parent_buf = utils->createFilledDeviceLocalBufferOnDedMem(q, std::move(parentbufParams), tmp_parents.data());
				tmp_parent_buf->setObjectDebugName("Temporary Parents");

				video::IGPUBuffer::SCreationParams transformbufParams;
				transformbufParams.size = sizeof(scene::ITransformTree::relative_transform_t) * NumInstances;
				transformbufParams.usage = core::bitflag(asset::IBuffer::EUF_STORAGE_BUFFER_BIT) | asset::IBuffer::EUF_TRANSFER_DST_BIT;
				auto tmp_transform_buf = utils->createFilledDeviceLocalBufferOnDedMem(q, std::move(transformbufParams), tmp_transforms.data());
				tmp_transform_buf->setObjectDebugName("Temporary Transforms");

				//
				video::IGPUBuffer::SCreationParams scratchParams = {};
				scratchParams.usage = core::bitflag(video::IGPUBuffer::EUF_TRANSFER_DST_BIT) | video::IGPUBuffer::EUF_STORAGE_BUFFER_BIT;
				scratchParams.size = utils->getDefaultPropertyPoolHandler()->getMaxScratchSize();
				asset::SBufferBinding<video::IGPUBuffer> scratch = { 0ull,device->createBuffer(std::move(scratchParams)) };
				device->allocate(scratch.buffer->getMemoryReqs(), { scratch.buffer.get() });
				scratch.buffer->setObjectDebugName("Scratch Buffer");
				{
					video::CPropertyPoolHandler::TransferRequest transfers[scene::ITransformTreeManager::TransferCount];

					{
						scene::ITransformTreeManager::TransferRequest req;
						req.tree = tt.get();
						req.parents = { 0ull,tmp_parent_buf };
						req.relativeTransforms = { 0ull,tmp_transform_buf };
						req.nodes = { 0ull,tmp_node_buf->getSize(),tmp_node_buf };
						ttm->setupTransfers(req, transfers);
					}

					cmdbuf_nodes->begin(video::IGPUCommandBuffer::EU_NONE);
					utils->getDefaultPropertyPoolHandler()->transferProperties(
						cmdbuf_nodes.get(), fence_nodes.get(), scratch, { 0ull,tmp_node_buf },
						transfers, transfers + scene::ITransformTreeManager::TransferCount, initOutput.logger.get()
					);
					cmdbuf_nodes->end();
				}

				// submit
				{
					video::IGPUQueue::SSubmitInfo submit;
					submit.commandBufferCount = 1u;
					submit.commandBuffers = &cmdbuf_nodes.get();
					q->submit(1u, &submit, fence_nodes.get());
				}

				// wait
				const bool success = device->blockForFences(1u, &fence_nodes.get());
				if (!success)
					exit(-3);
			}

			// Geom Create
			auto geometryCreator = assetManager->getGeometryCreator();
			auto sphereGeom = geometryCreator->createSphereMesh(0.5f);

			// Camera Stuff
			const hlsl::float32_t3 cameraPosition(0.f, 20.f, -50.f);
			const auto proj = hlsl::math::thin_lens::rhPerspectiveFovMatrix(hlsl::radians(60.f), float(WIN_W) / WIN_H, 0.01f, 100.f);
			const auto view = hlsl::math::linalg::rhLookAt(cameraPosition, hlsl::float32_t3(0.f), hlsl::float32_t3(0.f, 1.f, 0.f));
			viewProj = hlsl::math::linalg::promoted_mul(proj, view);

			// Creating CPU Shaders 

			auto createCPUSpecializedShaderFromSource = [=](std::string&& source, asset::IShader::E_SHADER_STAGE stage) -> core::smart_refctd_ptr<asset::ICPUSpecializedShader>
			{
				const std::string path = localInputCWD.string(); // TODO: make GLSL Compiler take `const system::path&` instead of cstrings
				auto unspec = assetManager->getCompilerSet()->getShaderCompiler(nbl::asset::IShader::E_CONTENT_TYPE::ECT_GLSL)->resolveIncludeDirectives(std::move(source),stage,path.c_str(),1u,initOutput.logger.get());
				if (!unspec)
					return nullptr;

				asset::ISpecializedShader::SInfo info(nullptr, nullptr, "main");
				return core::make_smart_refctd_ptr<asset::ICPUSpecializedShader>(std::move(unspec), std::move(info));
			};

			auto vs = createCPUSpecializedShaderFromSource(vertexSource, asset::IShader::ESS_VERTEX);
			auto fs = createCPUSpecializedShaderFromSource(fragmentSource, asset::IShader::ESS_FRAGMENT);
			asset::ICPUSpecializedShader* shaders[2]{ vs.get(), fs.get() };

			auto cpuMeshPlanets = createMeshBufferFromGeomCreatorReturnType(sphereGeom, assetManager.get(), shaders, shaders + 2);

			constexpr size_t ColorBufSz = sizeof(hlsl::float32_t4) * ObjectCount;
			video::IGPUBuffer::SCreationParams colorBufCreationParams;
			colorBufCreationParams.usage = core::bitflag(asset::IBuffer::EUF_STORAGE_BUFFER_BIT) | asset::IBuffer::EUF_TRANSFER_DST_BIT | asset::IBuffer::EUF_VERTEX_BUFFER_BIT;
			colorBufCreationParams.queueFamilyIndexCount = 0u;
			colorBufCreationParams.queueFamilyIndices = nullptr;
			colorBufCreationParams.size = ColorBufSz;

			auto gpuColorBuf = device->createBuffer(std::move(colorBufCreationParams));
			device->allocate(gpuColorBuf->getMemoryReqs(), { gpuColorBuf.get() });
			hlsl::float32_t4 colors[ObjectCount]{
				hlsl::float32_t4(0.f, 0.f, 1.f, 0.f),
				hlsl::float32_t4(0.f, 1.f, 0.f, 0.f),
				hlsl::float32_t4(0.f, 1.f, 1.f, 0.f),
				hlsl::float32_t4(1.f, 0.f, 0.f, 0.f),
				hlsl::float32_t4(1.f, 0.f, 1.f, 0.f),
				hlsl::float32_t4(1.f, 1.f, 0.f, 0.f),
				hlsl::float32_t4(1.f, 1.f, 1.f, 0.f),
				hlsl::float32_t4(0.5f, 1.f, 0.5f, 0.f),
				hlsl::float32_t4(0.f, 1.f, 0.f, 0.f),
				hlsl::float32_t4(0.5f, 0.7f, 0.2f, 0.f),
				hlsl::float32_t4(0.6f, 0.8f, 0.1f, 0.f)
			};
			for (uint32_t i = 0u; i < ObjectCount; ++i)
				colors[i].w = solarSystemObjectsData[i].scale;
			utils->updateBufferRangeViaStagingBufferAutoSubmit({ 0ull, ColorBufSz, gpuColorBuf }, colors, device->getQueue(0, 0));

			// Create GPU Objects (IGPUMeshBuffer + GraphicsPipeline)
			auto createGPUObject = [&](
				asset::ICPUMeshBuffer* cpuMesh,
				uint64_t numInstances, uint64_t colorBufferOffset, core::smart_refctd_ptr<video::IGPUBuffer> colorBuffer,
				asset::E_FACE_CULL_MODE faceCullingMode = asset::EFCM_BACK_BIT) -> GPUObject {
					GPUObject ret = {};

					constexpr auto ColorBindingNum = 15u;
					constexpr auto ColorAttribNum = 4u;

					auto pipeline = cpuMesh->getPipeline();
					{
						// we're working with RH coordinate system(view proj) and in that case the cubeGeom frontFace is NOT CCW.
						auto& rasterParams = pipeline->getRasterizationParams();
						rasterParams.frontFaceIsCCW = 0;
						rasterParams.faceCullingMode = faceCullingMode;


						auto& vtxinputParams = pipeline->getVertexInputParams();
						vtxinputParams.bindings[ColorBindingNum].inputRate = asset::EVIR_PER_INSTANCE;
						vtxinputParams.bindings[ColorBindingNum].stride = sizeof(hlsl::float32_t4);
						vtxinputParams.attributes[ColorAttribNum].binding = ColorBindingNum;
						vtxinputParams.attributes[ColorAttribNum].format = asset::EF_R32G32B32A32_SFLOAT;
						vtxinputParams.attributes[ColorAttribNum].relativeOffset = 0u;

						vtxinputParams.enabledAttribFlags |= 0x1u << ColorAttribNum;
						vtxinputParams.enabledBindingFlags |= 0x1u << ColorBindingNum;
					}

					asset::SPushConstantRange range[1] = { asset::IShader::ESS_VERTEX,0u,sizeof(hlsl::float32_t4x4) };
					auto gfxLayout = core::make_smart_refctd_ptr<asset::ICPUPipelineLayout>(range,range+1u,scene::ITransformTreeWithNormalMatrices::createRenderDescriptorSetLayout());
					pipeline->setLayout(core::smart_refctd_ptr(gfxLayout));

					cpu2gpuParams.beginCommandBuffers();
					core::smart_refctd_ptr<video::IGPURenderpassIndependentPipeline> rpIndependentPipeline = CPU2GPU.getGPUObjectsFromAssets(&pipeline, &pipeline + 1, cpu2gpuParams)->front();
					cpu2gpuParams.waitForCreationToComplete(false);

					asset::SBufferBinding<video::IGPUBuffer> colorBufBinding;
					colorBufBinding.offset = colorBufferOffset;
					colorBufBinding.buffer = colorBuffer;

					cpu2gpuParams.beginCommandBuffers();
					ret.gpuMesh = CPU2GPU.getGPUObjectsFromAssets(&cpuMesh, &cpuMesh + 1, cpu2gpuParams)->front();
					cpu2gpuParams.waitForCreationToComplete(false);
					ret.gpuMesh->setVertexBufferBinding(std::move(colorBufBinding), ColorBindingNum);
					ret.gpuMesh->setInstanceCount(numInstances);


					video::IGPUGraphicsPipeline::SCreationParams gp_params;
					gp_params.rasterizationSamples = asset::IImage::ESCF_1_BIT;
					gp_params.renderpass = core::smart_refctd_ptr<video::IGPURenderpass>(renderpass);
					gp_params.renderpassIndependent = rpIndependentPipeline; // TODO: fix use gpuMesh->getPipeline instead
					gp_params.subpassIx = 0u;

					ret.graphicsPipeline = device->createGraphicsPipeline(nullptr, std::move(gp_params));

					return ret;
			};

			gpuObjects.push_back(createGPUObject(cpuMeshPlanets.get(), NumSolarSystemObjects, 0ull, gpuColorBuf));

			lastTime = std::chrono::high_resolution_clock::now();

			for (uint32_t i = 0u; i < FRAMES_IN_FLIGHT; i++)
			{
				imageAcquire[i] = device->createSemaphore();
				renderFinished[i] = device->createSemaphore();
			}

			constexpr size_t ModsRangesBufSz = 2u * sizeof(uint32_t) + sizeof(scene::nbl_glsl_transform_tree_modification_request_range_t) * ObjectCount;

			video::IGPUBuffer::SCreationParams modRangesBufParams = {};
			modRangesBufParams.usage = core::bitflag(asset::IBuffer::EUF_STORAGE_BUFFER_BIT) | asset::IBuffer::EUF_TRANSFER_DST_BIT;
			modRangesBufParams.size = ModsRangesBufSz;
			modRangesBuf = device->createBuffer(std::move(modRangesBufParams));
			
			video::IGPUBuffer::SCreationParams relTformModsBufParams = {};
			relTformModsBufParams.usage = core::bitflag(asset::IBuffer::EUF_STORAGE_BUFFER_BIT) | asset::IBuffer::EUF_TRANSFER_DST_BIT;
			relTformModsBufParams.size = sizeof(scene::nbl_glsl_transform_tree_relative_transform_modification_t) * ObjectCount;
			relTformModsBuf = device->createBuffer(std::move(relTformModsBufParams));
			
			video::IGPUBuffer::SCreationParams nodeIdsBufParams = {};
			// TODO: To TTM developers and designers, some buffers need extra usages EUF_VERTEX_BUFFER_BIT, you might consider adding functions to get those.
			nodeIdsBufParams.usage = core::bitflag(asset::IBuffer::EUF_STORAGE_BUFFER_BIT) | asset::IBuffer::EUF_TRANSFER_DST_BIT | asset::IBuffer::EUF_VERTEX_BUFFER_BIT;
			nodeIdsBufParams.size = std::max(sizeof(uint32_t) + sizeof(scene::ITransformTree::node_t) * ObjectCount, 128ull);
			nodeIdsBuf = device->createBuffer(std::move(nodeIdsBufParams));

			device->allocate(modRangesBuf->getMemoryReqs(), { modRangesBuf.get() });
			device->allocate(relTformModsBuf->getMemoryReqs(), { relTformModsBuf.get() });
			device->allocate(nodeIdsBuf->getMemoryReqs(), { nodeIdsBuf.get() });
			{
				//update `nodeIdsBuf`
				uint32_t countAndIds[1u + ObjectCount];
				countAndIds[0] = ObjectCount;
				for (uint32_t i = 0u; i < ObjectCount; ++i)
					countAndIds[1u + i] = solarSystemObjectsData[i].node;

				asset::SBufferRange<video::IGPUBuffer> bufrng;
				bufrng.buffer = nodeIdsBuf;
				bufrng.offset = 0;
				bufrng.size = nodeIdsBuf->getSize();
				utils->updateBufferRangeViaStagingBufferAutoSubmit(bufrng, countAndIds, device->getQueue(0, 0));
			}

			ttmDescriptorSets = ttm->createAllDescriptorSets(device.get());
			ttm->updateUpdateLocalTransformsDescriptorSet(device.get(),ttmDescriptorSets.updateLocal.get(),{0ull,modRangesBuf},{0ull,relTformModsBuf});
			ttm->updateRecomputeGlobalTransformsDescriptorSet(device.get(),ttmDescriptorSets.recomputeGlobal.get(),{0ull,nodeIdsBuf});
			core::vector<hlsl::uint64_t2> aabbs;
			const auto& meshBox = cpuMeshPlanets->getBoundingBox();
			const auto aabb = hlsl::shapes::AABB<3>{hlsl::float32_t3(meshBox.MinEdge.X, meshBox.MinEdge.Y, meshBox.MinEdge.Z), hlsl::float32_t3(meshBox.MaxEdge.X, meshBox.MaxEdge.Y, meshBox.MaxEdge.Z)};
			for (const auto& obj : solarSystemObjectsData)
			{
				aabbs.emplace_back(hlsl::_static_cast<hlsl::format::shared_exp<int64_t, 3, 7>>(aabb.minVx * obj.scale).storage,
					hlsl::_static_cast<hlsl::format::shared_exp<int64_t, 3, 7>>(aabb.maxVx * obj.scale).storage);
			}
			video::IGPUBuffer::SCreationParams params;
			params.usage = core::bitflag(asset::IBuffer::EUF_STORAGE_BUFFER_BIT) | asset::IBuffer::EUF_TRANSFER_DST_BIT;
			params.size = sizeof(aabbs.front()) * aabbs.size();
			ttm->updateDebugDrawDescriptorSet(device.get(),ttmDescriptorSets.debugDraw.get(),{0ull,utils->createFilledDeviceLocalBufferOnDedMem(device->getQueue(0,0),std::move(params),aabbs.data())});
		}

		void onAppTerminated_impl() override
		{
			
		}

		void workLoopBody() override
		{
			resourceIx++;
			if (resourceIx >= FRAMES_IN_FLIGHT)
				resourceIx = 0;

			auto& cb = cmdbuf[resourceIx];
			auto& transferCommandPool = transferUpCommandPools[resourceIx]; // these shuold be different for each resourceIx because each cmdBuf was allocated from a different command pool
			// assert graphicsCommandPool is the same as cb->getPool
			auto& fence = frameComplete[resourceIx];
			if (fence)
				device->blockForFences(1u, &fence.get());
			else
				fence = device->createFence(static_cast<video::IGPUFence::E_CREATE_FLAGS>(0));

			auto now = std::chrono::high_resolution_clock::now();
			dt = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastTime).count();
			lastTime = now;

			timestamp++;
			
			nbl::video::IGPUQueue::SSubmitInfo submit;
			submit.commandBufferCount = 1u;
			submit.commandBuffers = &cb.get();
			submit.signalSemaphoreCount = 1u;
			submit.pSignalSemaphores = &renderFinished[resourceIx].get();
			asset::E_PIPELINE_STAGE_FLAGS dstWait = nbl::asset::EPSF_COLOR_ATTACHMENT_OUTPUT_BIT;
			submit.waitSemaphoreCount = 1u;
			submit.pWaitSemaphores = &imageAcquire[resourceIx].get();
			submit.pWaitDstStageMask = &dstWait;

			// safe to proceed
			cb->begin(video::IGPUCommandBuffer::EU_ONE_TIME_SUBMIT_BIT);  // TODO: Reset Frame's CommandPool


			// queue update to `modRangesBuf`
			{
				struct SSBO
				{
					uint32_t rangeCount;
					// OpenGL drivers (even Nvidia) have some bugs and can sporadically completely
					// forget about memory or execution barriers between `glCopyBufferSubData` and compute dispatches
					// as well as modify memory to bogus values even though you're always copying the same data to the same location
					uint32_t maxRangeLength;
					scene::ITransformTreeManager::ModificationRequestRange ranges[ObjectCount];
				};
				static_assert(offsetof(SSBO, ranges) == sizeof(uint32_t) * 2ull);
				SSBO requestRanges;
				requestRanges.rangeCount = ObjectCount;
				requestRanges.maxRangeLength = 1u;
				for (uint32_t i = 0u; i < ObjectCount; ++i)
				{
					auto& obj = solarSystemObjectsData[i];
					requestRanges.ranges[i].nodeID = obj.node;
					requestRanges.ranges[i].requestsBegin = i;
					requestRanges.ranges[i].requestsEnd = i + 1u;
					requestRanges.ranges[i].newTimestamp = timestamp;
				}

				asset::SBufferRange<video::IGPUBuffer> bufrng;
				bufrng.buffer = modRangesBuf;
				bufrng.offset = 0;
				bufrng.size = modRangesBuf->getSize();
				submit = utils->updateBufferRangeViaStagingBuffer( bufrng, &requestRanges, queues[decltype(initOutput)::EQT_GRAPHICS], fence.get(), submit);
			}

			// update `relTformModsBuf`
			{
				static float current_rotation = 0.0f;
				current_rotation += dt * 0.005f * SimulationSpeedScale;

				std::array<scene::ITransformTreeManager::RelativeTransformModificationRequest, ObjectCount> reqs;
				for (uint32_t i = 0u; i < reqs.size(); ++i)
				{
					const auto& object = solarSystemObjectsData[i];
					const float rot = current_rotation + 300.f;
					const auto yaw = hlsl::math::quaternion<float>::createFromAxisAngle(hlsl::float32_t3(0, 1, 0), rot * object.yRotationSpeed);
					const auto roll = hlsl::math::quaternion<float>::createFromAxisAngle(hlsl::float32_t3(0, 0, 1), rot * object.zRotationSpeed);
					const auto rotation = hlsl::mul(hlsl::_static_cast<hlsl::float32_t3x3>(roll), hlsl::_static_cast<hlsl::float32_t3x3>(yaw));
					// The vertex shader applies the scale stored in the color's fourth component.
					auto tform = hlsl::math::linalg::promote_affine<3, 4>(rotation);
					hlsl::math::linalg::setTranslation(tform, hlsl::mul(rotation, object.initialRelativePosition));

					reqs[i] = scene::ITransformTreeManager::RelativeTransformModificationRequest(scene::ITransformTreeManager::RelativeTransformModificationRequest::ET_OVERWRITE, tform);
				}

				asset::SBufferRange<video::IGPUBuffer> bufrng;
				bufrng.buffer = relTformModsBuf;
				bufrng.offset = 0;
				bufrng.size = relTformModsBuf->getSize();

				submit = utils->updateBufferRangeViaStagingBuffer( bufrng, reqs.data(), queues[decltype(initOutput)::EQT_GRAPHICS], fence.get(), submit);
			}

			// Update instances transforms 
			{
				// buffers to barrier w.r.t. updates
				video::IGPUCommandBuffer::SBufferMemoryBarrier barriers[scene::ITransformTreeManager::SBarrierSuggestion::MaxBufferCount];
				auto setBufferBarrier = [&barriers, cb](const uint32_t ix, const asset::SBufferRange<video::IGPUBuffer>& range, const asset::SMemoryBarrier& barrier)
				{
					barriers[ix].barrier = barrier;
					barriers[ix].dstQueueFamilyIndex = barriers[ix].srcQueueFamilyIndex = cb->getQueueFamilyIndex();
					barriers[ix].buffer = range.buffer;
					barriers[ix].offset = range.offset;
					barriers[ix].size = range.size;
				};

				const core::bitflag<asset::E_PIPELINE_STAGE_FLAGS> renderingStages = asset::EPSF_VERTEX_SHADER_BIT;
				const core::bitflag<asset::E_ACCESS_FLAGS> renderingAccesses = asset::EAF_SHADER_READ_BIT;
				 
				scene::ITransformTreeManager::BaseParams baseParams;
				baseParams.cmdbuf = cb.get();
				baseParams.tree = tt.get();
				baseParams.logger = initOutput.logger.get();
				scene::ITransformTreeManager::DispatchParams dispatchParams;
				dispatchParams.indirect.buffer = nullptr;
				dispatchParams.direct.nodeCount = ObjectCount;

				// compilers are too dumb to figure out const correctness (there's also a TODO in `core::smart_refctd_ptr`)
				const scene::ITransformTree* ptt = tt.get();
				const video::IPropertyPool* node_pp = ptt->getNodePropertyPool();
				//
				{
					auto sugg = scene::ITransformTreeManager::barrierHelper(scene::ITransformTreeManager::SBarrierSuggestion::EF_PRE_RELATIVE_TFORM_UPDATE);
					sugg.srcStageMask |= asset::EPSF_TRANSFER_BIT; // barrier after buffer upload, before TTM updates (so TTM update CS gets properly written data)
					sugg.requestRanges.srcAccessMask |= asset::EAF_TRANSFER_WRITE_BIT;
					sugg.modificationRequests.srcAccessMask |= asset::EAF_TRANSFER_WRITE_BIT;
					uint32_t barrierCount = 0u;
					setBufferBarrier(barrierCount++, { 0ull,modRangesBuf->getSize(),modRangesBuf }, sugg.requestRanges);
					setBufferBarrier(barrierCount++, { 0ull,relTformModsBuf->getSize(),relTformModsBuf }, sugg.modificationRequests);
					cb->pipelineBarrier(sugg.srcStageMask, sugg.dstStageMask, asset::EDF_NONE, 0u, nullptr, barrierCount, barriers, 0u, nullptr);
				}
				ttm->updateLocalTransforms(baseParams,dispatchParams,ttmDescriptorSets.updateLocal.get());
				// barrier between TTM update and TTM recompute
				{
					auto sugg = scene::ITransformTreeManager::barrierHelper(scene::ITransformTreeManager::SBarrierSuggestion::EF_INBETWEEN_RLEATIVE_UPDATE_AND_GLOBAL_RECOMPUTE);
					sugg.srcStageMask |= renderingStages; // also Rendering and TTM recompute
					sugg.globalTransforms.srcAccessMask |= asset::EAF_SHADER_READ_BIT;
					sugg.dstStageMask |= asset::EPSF_TRANSFER_BIT; // as well as TTM update and Transfer
					sugg.requestRanges.dstAccessMask |= asset::EAF_TRANSFER_WRITE_BIT;
					sugg.modificationRequests.dstAccessMask |= asset::EAF_TRANSFER_WRITE_BIT;
					uint32_t barrierCount = 0u;
					setBufferBarrier(barrierCount++, { 0ull,modRangesBuf->getSize(),modRangesBuf }, sugg.requestRanges);
					setBufferBarrier(barrierCount++, { 0ull,relTformModsBuf->getSize(),relTformModsBuf }, sugg.modificationRequests);
					setBufferBarrier(barrierCount++, node_pp->getPropertyMemoryBlock(scene::ITransformTree::relative_transform_prop_ix), sugg.relativeTransforms);
					setBufferBarrier(barrierCount++, node_pp->getPropertyMemoryBlock(scene::ITransformTree::modified_stamp_prop_ix), sugg.modifiedTimestamps);
					cb->pipelineBarrier(sugg.srcStageMask, sugg.dstStageMask, asset::EDF_NONE, 0u, nullptr, barrierCount, barriers, 0u, nullptr);
				}
				ttm->recomputeGlobalTransforms(baseParams,dispatchParams,ttmDescriptorSets.recomputeGlobal.get());
				// barrier between TTM recompute and TTM recompute+update 
				{
					auto sugg = scene::ITransformTreeManager::barrierHelper(scene::ITransformTreeManager::SBarrierSuggestion::EF_POST_GLOBAL_TFORM_RECOMPUTE);
					sugg.dstStageMask |= renderingStages; // also also TTM recompute and rendering shader (to read the global transforms)
					uint32_t barrierCount = 0u;
					setBufferBarrier(barrierCount++, node_pp->getPropertyMemoryBlock(scene::ITransformTree::relative_transform_prop_ix), sugg.relativeTransforms);
					setBufferBarrier(barrierCount++, node_pp->getPropertyMemoryBlock(scene::ITransformTree::modified_stamp_prop_ix), sugg.modifiedTimestamps);
					setBufferBarrier(barrierCount++, node_pp->getPropertyMemoryBlock(scene::ITransformTree::global_transform_prop_ix), sugg.globalTransforms);
					setBufferBarrier(barrierCount++, node_pp->getPropertyMemoryBlock(scene::ITransformTree::recomputed_stamp_prop_ix), sugg.recomputedTimestamps);
					setBufferBarrier(barrierCount++, node_pp->getPropertyMemoryBlock(scene::ITransformTreeWithNormalMatrices::normal_matrix_prop_ix), sugg.normalMatrices);
					cb->pipelineBarrier(sugg.srcStageMask, sugg.dstStageMask, asset::EDF_NONE, 0u, nullptr, barrierCount, barriers, 0u, nullptr);
				}
			}

			{
				asset::SViewport vp;
				vp.minDepth = 0.f;
				vp.maxDepth = 1.f;
				vp.x = 0u;
				vp.y = 0u;
				vp.width = WIN_W;
				vp.height = WIN_H;
				cb->setViewport(0u, 1u, &vp);
			}
			{
				VkRect2D scissor = {};
				scissor.offset = { 0, 0 };
				scissor.extent = { WIN_W, WIN_H };
				cb->setScissor(0u, 1u, &scissor);
			}

			// begin renderpass
			{
				video::IGPUCommandBuffer::SRenderpassBeginInfo info;
				asset::SClearValue clearValues[2] = {};
				VkRect2D area;
				clearValues[0].color.float32[0] = 0.1f;
				clearValues[0].color.float32[1] = 0.1f;
				clearValues[0].color.float32[2] = 0.1f;
				clearValues[0].color.float32[3] = 1.f;

				clearValues[1].depthStencil.depth = 0.0f;
				clearValues[1].depthStencil.stencil = 0.0f;

				info.renderpass = renderpass;
				info.framebuffer = fbo->begin()[0];
				info.clearValueCount = 2u;
				info.clearValues = clearValues;
				info.renderArea.offset = { 0, 0 };
				info.renderArea.extent = { WIN_W, WIN_H };
				cb->beginRenderPass(&info, asset::ESC_INLINE);
			}
			// draw
			{
				assert(gpuObjects.size() == 1ull);
				// Draw Stuff 
				for (uint32_t i = 0; i < gpuObjects.size(); ++i)
				{
					auto& gpuObject = gpuObjects[i];

					cb->bindGraphicsPipeline(gpuObject.graphicsPipeline.get());
					cb->pushConstants(gpuObject.graphicsPipeline->getRenderpassIndependentPipeline()->getLayout(), asset::IShader::ESS_VERTEX, 0u, sizeof(hlsl::float32_t4x4), &viewProj[0][0]);
					cb->bindDescriptorSets(asset::EPBP_GRAPHICS, gpuObject.graphicsPipeline->getRenderpassIndependentPipeline()->getLayout(), 0u, 1u, &ttRenderDS);
					cb->drawMeshBuffer(gpuObject.gpuMesh.get());
				}
				{
					asset::SBufferBinding<video::IGPUBuffer> nodeAndAABBList = {sizeof(uint32_t),nodeIdsBuf};
					scene::ITransformTreeManager::DebugPushConstants pushConstants;
					pushConstants.viewProjectionMatrix = viewProj;
					pushConstants.lineColor = hlsl::float32_t4(1.f,0.f,0.f,1.f);
					pushConstants.aabbColor = hlsl::float32_t4(0.f,1.f,0.f,1.f);
					ttm->debugDraw(cb.get(),debugDrawPipeline.get(),tt.get(),ttmDescriptorSets.debugDraw.get(),nodeAndAABBList,nodeAndAABBList,pushConstants,ObjectCount);
				}
			}
			// TODO: debug draw
			cb->endRenderPass();
			cb->end();

			// acquires and presents 
			uint32_t imgnum = 0u;
			swapchain->acquireNextImage(MAX_TIMEOUT, imageAcquire[resourceIx].get(), nullptr, &imgnum);
			
			queues[CommonAPI::InitOutput::EQT_GRAPHICS]->submit(1u,&submit,fence.get());

			CommonAPI::Present(device.get(), swapchain.get(), queues[CommonAPI::InitOutput::EQT_GRAPHICS], renderFinished[resourceIx].get(), imgnum);
		}

		bool keepRunning() override
		{
			return windowCb->isWindowOpen();
		}

	private:
		CommonAPI::InitOutput initOutput;
		nbl::core::smart_refctd_ptr<nbl::ui::IWindow> window;
		nbl::core::smart_refctd_ptr<nbl::video::IAPIConnection> gl;
		nbl::core::smart_refctd_ptr<nbl::video::ISurface> surface;
		nbl::video::IPhysicalDevice* physicalDevice;
		nbl::core::smart_refctd_ptr<nbl::video::ILogicalDevice> device;
		std::array<nbl::video::IGPUQueue*, CommonAPI::InitOutput::MaxQueuesCount> queues;
		nbl::core::smart_refctd_ptr<nbl::video::ISwapchain> swapchain;
		nbl::video::ISwapchain::SCreationParams m_swapchainCreationParams;
		nbl::core::smart_refctd_ptr<nbl::video::IGPURenderpass> renderpass;
		nbl::core::smart_refctd_dynamic_array<nbl::core::smart_refctd_ptr<nbl::video::IGPUFramebuffer>> fbo;
		std::array<std::array<nbl::core::smart_refctd_ptr<nbl::video::IGPUCommandPool>, CommonAPI::InitOutput::MaxFramesInFlight>, CommonAPI::InitOutput::MaxQueuesCount> commandPools;
		nbl::core::smart_refctd_ptr<nbl::asset::IAssetManager> assetManager;
		nbl::core::smart_refctd_ptr<nbl::system::ILogger> logger;
		nbl::core::smart_refctd_ptr<CommonAPI::InputSystem> inputSystem;
		nbl::core::smart_refctd_ptr<nbl::system::ISystem> system;
		nbl::core::smart_refctd_ptr<CommonAPI::CommonAPIEventCallback> windowCb;
		nbl::video::IGPUObjectFromAssetConverter::SParams cpu2gpuParams;
		nbl::core::smart_refctd_ptr<nbl::video::IUtilities> utils;

		nbl::core::smart_refctd_ptr<nbl::scene::ITransformTreeManager> ttm;
		nbl::core::smart_refctd_ptr<nbl::scene::ITransformTree> tt;

		core::smart_refctd_ptr<video::IGPUBuffer> modRangesBuf;
		core::smart_refctd_ptr<video::IGPUBuffer> relTformModsBuf;
		core::smart_refctd_ptr<video::IGPUBuffer> nodeIdsBuf;
		const video::IGPUDescriptorSet* ttRenderDS;
		scene::ITransformTreeManager::DescriptorSets ttmDescriptorSets;
		core::smart_refctd_ptr<video::IGPUGraphicsPipeline> debugDrawPipeline;

		std::array<nbl::core::smart_refctd_ptr<nbl::video::IGPUCommandPool>, CommonAPI::InitOutput::MaxFramesInFlight> transferUpCommandPools;
		core::smart_refctd_ptr<nbl::video::IGPUCommandBuffer> cmdbuf[FRAMES_IN_FLIGHT];
		core::smart_refctd_ptr<video::IGPUFence> frameComplete[FRAMES_IN_FLIGHT] = { nullptr };
		core::smart_refctd_ptr<video::IGPUSemaphore> imageAcquire[FRAMES_IN_FLIGHT] = { nullptr };
		core::smart_refctd_ptr<video::IGPUSemaphore> renderFinished[FRAMES_IN_FLIGHT] = { nullptr };

		core::vector<GPUObject> gpuObjects;
		core::vector<SolarSystemObject> solarSystemObjectsData;

		uint32_t timestamp = 1u;
		uint32_t resourceIx = 0;
		double dt = 0; //! render loop
		std::chrono::steady_clock::time_point lastTime;

		hlsl::float32_t4x4 viewProj = hlsl::float32_t4x4(1.f);
};

NBL_COMMON_API_MAIN(TransformationApp)
