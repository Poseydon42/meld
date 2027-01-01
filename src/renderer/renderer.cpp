#include "renderer.h"

#include <algorithm>
#include <cassert>
#include <format>

#include "interop/metrics.slang"
#include "interop/ray.slang"
#include "interop/scene.slang"
#include "interop/wave_data.slang"

constexpr auto g_renderTargeImageFormat = vk::Format::eR32G32B32A32Sfloat;
constexpr auto g_completedImageFormat = vk::Format::eB8G8R8A8Unorm;
constexpr auto g_completedImageCount = 3;

static std::pair<vma::UniqueBuffer, vma::UniqueAllocation> createBuffer(VulkanContext& context, vk::DeviceSize size, vk::BufferUsageFlags usage, vma::MemoryUsage memoryUsage) {
    auto result = context.getAllocator().createBufferUnique(
        vk::BufferCreateInfo({ }, size, usage),
        vma::AllocationCreateInfo({ }, memoryUsage));
    return std::move(result);
}

static vk::UniqueSemaphore createTimelineSemaphore(VulkanContext& context) {
    vk::StructureChain<vk::SemaphoreCreateInfo, vk::SemaphoreTypeCreateInfo> createInfo = {
        vk::SemaphoreCreateInfo(),
        vk::SemaphoreTypeCreateInfo(vk::SemaphoreType::eTimeline, 0)
    };
    return context.getDevice().createSemaphoreUnique(createInfo.get());
}

Renderer::Renderer(const Config& config, VulkanContext& context)
    : m_config(config)
    , m_context(context)
    , m_rayGenJob(context, "shaders/raygen.spv")
    , m_rayCastJob(context, "shaders/raycast.spv")
    , m_blitJob(context, "shaders/blit.spv")
    , m_blitSampler(context.getDevice().createSamplerUnique(vk::SamplerCreateInfo({ }, vk::Filter::eLinear, vk::Filter::eLinear)))
    , m_renderingSemaphore(createTimelineSemaphore(context))
    , m_renderingCommandBuffer(context.allocateCommandBuffer(VulkanContext::CommandBufferQueue::Compute))
    , m_presentationSemaphore(createTimelineSemaphore(context))
    , m_sceneBuffer(createBuffer(m_context, sizeof(gpu::Scene), vk::BufferUsageFlagBits::eUniformBuffer, vma::MemoryUsage::eCpuToGpu))
    , m_metricsBuffer(createBuffer(context, sizeof(gpu::Metrics), vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress, vma::MemoryUsage::eGpuToCpu))
    , m_maxRaysInWave(m_config.imageWidth * m_config.imageHeight)
    , m_rayQueueBuffer(createBuffer(context, m_maxRaysInWave * sizeof(gpu::Ray), vk::BufferUsageFlagBits::eStorageBuffer, vma::MemoryUsage::eGpuOnly))
    , m_rayCountInWaveBuffer(createBuffer(context, m_config.maxRayBounces * sizeof(uint32_t), vk::BufferUsageFlagBits::eStorageBuffer, vma::MemoryUsage::eGpuOnly))
    , m_primitivesBuffer(context, 0, vk::BufferUsageFlagBits::eStorageBuffer)
    , m_materialsBuffer(context, 0, vk::BufferUsageFlagBits::eStorageBuffer) {

    m_renderTarget = context.getAllocator().createImageUnique(
        vk::ImageCreateInfo({ }, vk::ImageType::e2D, g_renderTargeImageFormat,
            { config.imageWidth, config.imageHeight, 1 }, 1, 1, vk::SampleCountFlagBits::e1,
            vk::ImageTiling::eOptimal, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
    m_renderTargetView = context.getDevice().createImageViewUnique(vk::ImageViewCreateInfo(
        { }, *m_renderTarget.first, vk::ImageViewType::e2D, g_renderTargeImageFormat,
        { }, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));

    context.setObjectName(*m_renderTarget.first, "RenderTargetImage");
    context.setObjectName(*m_renderTargetView, "RenderTargetImageView");
    context.setObjectName(m_renderingCommandBuffer, "RenderingCommandBuffer");
    context.setObjectName(*m_renderingSemaphore, "RenderingSemaphore");
    context.setObjectName(*m_presentationSemaphore, "PresentationSemaphore");

    std::vector imageUserQueues = { m_context.getQueueFamilyIndex(VulkanContext::CommandBufferQueue::Compute) };
    if (imageUserQueues[0] != m_context.getQueueFamilyIndex(VulkanContext::CommandBufferQueue::Graphics))
        imageUserQueues.push_back(m_context.getQueueFamilyIndex(VulkanContext::CommandBufferQueue::Graphics));
    for (uint32_t index = 0; index < g_completedImageCount; index++) {
        auto image = context.getAllocator().createImageUnique(
            vk::ImageCreateInfo(
                { }, vk::ImageType::e2D, g_completedImageFormat,
                vk::Extent3D(m_config.imageWidth, m_config.imageHeight, 1), 1, 1,
                vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferSrc,
                vk::SharingMode::eConcurrent, imageUserQueues),
            vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
        auto imageView = context.getDevice().createImageViewUnique(
            vk::ImageViewCreateInfo(
                { }, *image.first, vk::ImageViewType::e2D, g_completedImageFormat, { },
                vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));

        auto imageName = std::format("CompletedImage{}", index);
        context.setObjectName(*image.first, imageName);
        auto imageViewName = std::format("CompletedImageView{}", index);
        context.setObjectName(*imageView, imageViewName);

        m_completedImages.push_back({ });
        m_completedImages.back().image = std::move(image);
        m_completedImages.back().imageView = std::move(imageView);
    }
}

Renderer::~Renderer() {
    m_context.getDevice().waitIdle();
}

void Renderer::prepareForRendering(const Scene& scene) {
    assert(!m_renderingStarted && "Rendering is already in progress");
    m_renderingStarted = true;

    prepareSceneBuffers(scene);
    clearRenderTarget();

    m_rayGenJob.updateResources({
        { "g_Scene", *m_sceneBuffer.first },
        { "g_Rays", *m_rayQueueBuffer.first },
        { "g_RayCountInWave", *m_rayCountInWaveBuffer.first },
    });

    m_rayCastJob.updateResources({
        { "g_Output", *m_renderTargetView },
        { "g_Scene", *m_sceneBuffer.first },
        { "g_Primitives", m_primitivesBuffer.get() },
        { "g_Materials", m_materialsBuffer.get() },
        { "g_Rays", *m_rayQueueBuffer.first },
        { "g_RayCountInWave", *m_rayCountInWaveBuffer.first },
    });

    m_blitJob.updateResources({ { "g_Input", *m_renderTargetView },
        { "g_Sampler", *m_blitSampler } });
}

void Renderer::topUpRenderQueue() {
    std::lock_guard guard(m_globalMutex);

    assert(m_renderingStarted && "Rendering hasn't been started yet");

    auto device = m_context.getDevice();
    auto lastCompletedRenderingDispatch = device.getSemaphoreCounterValue(*m_renderingSemaphore);

    // NOTE: basically we only ever want to have a single rendering job "in flight"
    if (lastCompletedRenderingDispatch != m_lastSubmittedRenderingSemaphoreValue)
        return;

    updateCompletedImagesStatus();

    auto completedImageDst = acquireImageForRendering();
    if (!completedImageDst.has_value())
        return;

    auto sampleIdx = ++m_lastSubmittedRenderingSemaphoreValue;
    recordCommandBuffer(sampleIdx, completedImageDst.value());

    auto commandBufferInfo = vk::CommandBufferSubmitInfo(m_renderingCommandBuffer);
    auto signalSemaphoreInfo = vk::SemaphoreSubmitInfo(
        *m_renderingSemaphore, sampleIdx, vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eBlit);

    auto submitInfo = vk::SubmitInfo2({ }, { }, commandBufferInfo, signalSemaphoreInfo);
    auto queue = m_context.getQueue(VulkanContext::CommandBufferQueue::Compute);
    queue.submit2(submitInfo);

    m_completedImages[*completedImageDst].state = CompletedImageSlot::State::ReleasedForRendering;
    m_completedImages[*completedImageDst].renderingSemaphoreCompleteValue = sampleIdx;
}

std::optional<Renderer::RenderedImage> Renderer::acquireImageForPresentation() {
    std::lock_guard guard(m_globalMutex);

    if (!m_renderingStarted)
        return { };

    updateCompletedImagesStatus();

    auto image = std::find_if(m_completedImages.begin(), m_completedImages.end(),
        [](const auto& image) { return image.state == Renderer::CompletedImageSlot::State::ReadyForPresentation; });

    if (image == m_completedImages.end())
        return { };

    auto signalSemaphoreValue = ++m_lastSubmittedPresentationSemaphoreValue;
    image->state = CompletedImageSlot::State::ReleasedForPresentation;
    image->presentationSemaphoreCompleteValue = signalSemaphoreValue;

    return RenderedImage {
        .width = m_config.imageWidth,
        .height = m_config.imageHeight,
        .format = g_completedImageFormat,
        .layout = vk::ImageLayout::eGeneral,
        .image = *image->image.first,

        .signalSemaphore = *m_presentationSemaphore,
        .signalSemaphoreValue = signalSemaphoreValue,
    };
}

void Renderer::prepareSceneBuffers(const Scene& scene) {
    std::vector<gpu::Primitive> primitives;
    std::vector<gpu::Material> materials;
    std::unordered_map<const gpu::Material*, uint32_t> materialToIndex;

    materials.push_back(scene.getBackgroundMaterial());
    uint32_t nextMaterialIndex = 1;
    for (const auto& object : scene.getObjects()) {
        const auto* material = object.getMaterial().get();
        if (materialToIndex.find(material) == materialToIndex.end()) {
            materials.push_back(*material);
            materialToIndex[material] = nextMaterialIndex++;
        }

        auto materialIndex = materialToIndex[material];
        auto gpuPrimitive = object.buildGPUPrimitive(materialIndex);
        primitives.push_back(gpuPrimitive);
    }

    auto device = m_context.getDevice();
    auto allocator = m_context.getAllocator();

    auto* sceneBuffer = static_cast<gpu::Scene*>(allocator.mapMemory(*m_sceneBuffer.second));
    *sceneBuffer = gpu::Scene {
        .camera = scene.getCamera(),
        .backgroundMaterialIndex = 0,
        .samplesPerPixel = m_config.samplesPerPixel,
        .maxRayDepth = m_config.maxRayBounces,
        .numPrimitives = static_cast<uint32_t>(primitives.size()),
        .metrics = reinterpret_cast<gpu::Metrics*>(device.getBufferAddress(vk::BufferDeviceAddressInfo(*m_metricsBuffer.first))),
    };
    allocator.unmapMemory(*m_sceneBuffer.second);

    m_primitivesBuffer.uploadData(primitives.data(), primitives.size() * sizeof(gpu::Primitive));
    m_materialsBuffer.uploadData(materials.data(), materials.size() * sizeof(gpu::Material));
}

void Renderer::updateCompletedImagesStatus() {
    auto renderingSemaphoreValue = m_context.getDevice().getSemaphoreCounterValue(*m_renderingSemaphore);
    auto presentationSemaphoreValue = m_context.getDevice().getSemaphoreCounterValue(*m_presentationSemaphore);

    for (auto& image : m_completedImages) {
        switch (image.state) {
        case CompletedImageSlot::State::AvailableForRendering:
            // NOTE: nothing to do here, transitions from this state happen when the image is acquired for rendering.
            break;
        case CompletedImageSlot::State::ReleasedForRendering:
            // NOTE: if rendering has been completed on this image, make it available for presentation, and
            //       mark other images available for presentation as being available for rendering, since
            //       they're no longer the most up-to-date.
            if (renderingSemaphoreValue >= image.renderingSemaphoreCompleteValue) {
                image.state = CompletedImageSlot::State::ReadyForPresentation;
                for (auto& otherImage : m_completedImages) {
                    if (&otherImage != &image && otherImage.state == CompletedImageSlot::State::ReadyForPresentation)
                        otherImage.state = CompletedImageSlot::State::AvailableForRendering;
                }
            }
            break;
        case CompletedImageSlot::State::ReadyForPresentation:
            // NOTE: nothing to do here, transitions from this state happen when the image is acquired for presentation.
            break;
        case CompletedImageSlot::State::ReleasedForPresentation:
            if (presentationSemaphoreValue >= image.presentationSemaphoreCompleteValue) {
                // If there is another, newer, image available for presentation, make this one available for rendering.
                // Otherwise, reuse this one for presentation (happens if rendering is slower than presentation).
                bool newerImageAvailable = std::any_of(m_completedImages.begin(), m_completedImages.end(),
                    [&image, renderingSemaphoreValue](const CompletedImageSlot& other) {
                        return other.state == CompletedImageSlot::State::ReleasedForRendering &&
                            other.renderingSemaphoreCompleteValue <= renderingSemaphoreValue &&
                            other.renderingSemaphoreCompleteValue > image.renderingSemaphoreCompleteValue;
                    });
                if (newerImageAvailable)
                    image.state = CompletedImageSlot::State::AvailableForRendering;
                else
                    image.state = CompletedImageSlot::State::ReadyForPresentation;
            }
            break;
        default:
            assert(false && "Unknown state");
        }
    }
}

std::optional<uint32_t> Renderer::acquireImageForRendering() {
    std::optional<uint32_t> result = { };
    for (uint32_t idx = 0; idx < static_cast<uint32_t>(m_completedImages.size()); idx++) {
        const auto& image = m_completedImages[idx];
        if (image.state == CompletedImageSlot::State::AvailableForRendering) {
            result = idx;
            break;
        }
    }
    return result;
}

void Renderer::recordCommandBuffer(uint32_t sampleIdx, uint32_t completedImageIdx) {
    constexpr auto simpleColorImageSubresourceRange = vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);

    const auto& completedImageSlot = m_completedImages[completedImageIdx];

    m_renderingCommandBuffer.begin(vk::CommandBufferBeginInfo());

    auto renderTargetBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageWrite | vk::AccessFlagBits2::eShaderStorageWrite,
        vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
        *m_renderTarget.first, simpleColorImageSubresourceRange);
    auto completeImageBarrier = vk::ImageMemoryBarrier2(
        // NOTE: this is done to decouple UI and renderer as much as possible, so we don't make any assumptions about how the UI code will use the image we give it.
        vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
        vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
        *completedImageSlot.image.first, simpleColorImageSubresourceRange);
    std::array barriersBeforeRendering = { renderTargetBarrier, completeImageBarrier };
    m_renderingCommandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, barriersBeforeRendering));

    // Do the following:
    //   Generate primary rays (raygen job)
    //   For i in 0..config.maxRayBounces:
    //     Process wave #i (raycast job)
    //   Blit render target into the complete image (blit job)
    m_rayGenJob.dispatch(m_renderingCommandBuffer, { }, m_config.imageWidth, m_config.imageHeight, 1, 0, 0, sampleIdx);
    for (uint32_t rayIdx = 0; rayIdx < m_config.maxRayBounces; rayIdx++) {
        auto rayQueueBufferBarrier = vk::BufferMemoryBarrier2(
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
            vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, *m_rayQueueBuffer.first, 0, vk::WholeSize);
        auto rayCountInWaveBufferBarrier = vk::BufferMemoryBarrier2(
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
            vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, *m_rayCountInWaveBuffer.first, 0, vk::WholeSize);
        std::array bufferBarriers = { rayQueueBufferBarrier, rayCountInWaveBufferBarrier };
        m_renderingCommandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, bufferBarriers));

        gpu::WaveData waveData = {
            .sampleIndex = sampleIdx
        };
        std::span<uint8_t> waveDataBytes = std::span(reinterpret_cast<uint8_t*>(&waveData), sizeof(waveData));

        // NOTE: if you use Vulkan Validation Layers with synchronization and shader access heuristics enabled, it will complain about this dispatch writing
        // to the render target after the previous dispatch did the same, and it would say you need a write-write barrier here on the render target image.
        // This is in fact a false positive since the way our raycast shader is setup, a single pixel will only ever be read from or written to by a single
        // of the m_config.maxRayBounces dispatches of raycast job.
        m_rayCastJob.dispatch(m_renderingCommandBuffer, waveDataBytes, m_maxRaysInWave, 1, 1, 0, rayIdx, 0);
    }

    auto postRenderingBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageWrite,
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageRead,
        vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
        *m_renderTarget.first, simpleColorImageSubresourceRange);
    m_renderingCommandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, postRenderingBarrier));

    m_blitJob.update("g_Output", *completedImageSlot.imageView);
    m_blitJob.dispatch(m_renderingCommandBuffer, { }, m_config.imageWidth, m_config.imageHeight, 1);

    m_renderingCommandBuffer.end();
}

void Renderer::clearRenderTarget() {
    m_renderingCommandBuffer.begin(vk::CommandBufferBeginInfo());

    auto preClearBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eNone, vk::AccessFlagBits2::eNone,
        vk::PipelineStageFlagBits2::eClear, vk::AccessFlagBits2::eTransferWrite,
        vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
        *m_renderTarget.first, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    m_renderingCommandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, preClearBarrier));

    m_renderingCommandBuffer.clearColorImage(
        *m_renderTarget.first, vk::ImageLayout::eTransferDstOptimal,
        vk::ClearColorValue(0.0f, 0.0f, 0.0f, 1.0f),
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));

    auto postClearBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eClear, vk::AccessFlagBits2::eTransferWrite,
        vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
        *m_renderTarget.first, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    m_renderingCommandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, postClearBarrier));

    m_renderingCommandBuffer.end();
    auto fence = m_context.getDevice().createFenceUnique(vk::FenceCreateInfo());
    auto submitInfo = vk::CommandBufferSubmitInfo(m_renderingCommandBuffer);

    m_context.getQueue(VulkanContext::CommandBufferQueue::Compute).submit2(vk::SubmitInfo2({ }, { }, submitInfo, { }), *fence);
    vk::resultCheck(m_context.getDevice().waitForFences(*fence, true, std::numeric_limits<uint64_t>::max()), "Failed to wait for fence");
}

gpu::Metrics Renderer::downloadMetrics() const {
    auto device = m_context.getDevice();
    auto allocator = m_context.getAllocator();

    auto* metricsBuffer = static_cast<gpu::Metrics*>(allocator.mapMemory(*m_metricsBuffer.second));
    gpu::Metrics metrics = *metricsBuffer;
    allocator.unmapMemory(*m_metricsBuffer.second);

    return metrics;
}
