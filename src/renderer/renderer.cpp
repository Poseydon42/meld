#include "renderer.h"

#include <cassert>

#include "interop/metrics.slang"
#include "interop/ray.slang"
#include "interop/scene.slang"
#include "interop/wave_data.slang"

constexpr auto g_renderTargeImageFormat = vk::Format::eR32G32B32A32Sfloat;
constexpr auto g_backbufferCount = 4;

static std::pair<vma::UniqueBuffer, vma::UniqueAllocation> createBuffer(VulkanContext& context, vk::DeviceSize size, vk::BufferUsageFlags usage, vma::MemoryUsage memoryUsage) {
    auto result = context.getAllocator().createBufferUnique(
        vk::BufferCreateInfo({ }, size, usage),
        vma::AllocationCreateInfo({ }, memoryUsage));
    return std::move(result);
}

static vk::UniqueSemaphore createTimelineSemaphore(VulkanContext& context) {
    vk::StructureChain<vk::SemaphoreCreateInfo, vk::SemaphoreTypeCreateInfo> createInfo = {
        vk::SemaphoreCreateInfo(),
        vk::SemaphoreTypeCreateInfo(vk::SemaphoreType::eTimeline)
    };
    return context.getDevice().createSemaphoreUnique(createInfo.get<vk::SemaphoreCreateInfo>());
}

Renderer::Renderer(const Config& config, VulkanContext& context)
    : m_config(config)
    , m_context(context)
    , m_rayGenJob(context, "shaders/raygen.spv")
    , m_rayCastJob(context, "shaders/raycast.spv")
    , m_orchestratingSemaphore(createTimelineSemaphore(m_context))
    , m_sceneBuffer(createBuffer(m_context, sizeof(gpu::Scene), vk::BufferUsageFlagBits::eUniformBuffer, vma::MemoryUsage::eCpuToGpu))
    , m_metricsBuffer(createBuffer(context, sizeof(gpu::Metrics), vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress, vma::MemoryUsage::eGpuToCpu))
    , m_maxRaysInWave(m_config.imageWidth * m_config.imageHeight)
    , m_rayQueueBuffer(createBuffer(context, m_maxRaysInWave * sizeof(gpu::Ray), vk::BufferUsageFlagBits::eStorageBuffer, vma::MemoryUsage::eGpuOnly))
    , m_rayCountInWaveBuffer(createBuffer(context, m_config.maxRayBounces * sizeof(uint32_t), vk::BufferUsageFlagBits::eStorageBuffer, vma::MemoryUsage::eGpuOnly))
    , m_primitivesBuffer(context, 0, vk::BufferUsageFlagBits::eStorageBuffer)
    , m_materialsBuffer(context, 0, vk::BufferUsageFlagBits::eStorageBuffer) {

    std::array imageUserQueues = { m_context.getQueueFamilyIndex(VulkanContext::CommandBufferQueue::Compute), m_context.getQueueFamilyIndex(VulkanContext::CommandBufferQueue::Graphics) };
    for (uint32_t index = 0; index < g_backbufferCount; index++) {
        auto image = context.getAllocator().createImageUnique(
            vk::ImageCreateInfo(
                { }, vk::ImageType::e2D, g_renderTargeImageFormat,
                vk::Extent3D(m_config.imageWidth, m_config.imageHeight, 1), 1, 1,
                vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst,
                vk::SharingMode::eConcurrent, imageUserQueues),
            vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
        auto imageView = context.getDevice().createImageViewUnique(
            vk::ImageViewCreateInfo(
                { }, *image.first, vk::ImageViewType::e2D, g_renderTargeImageFormat, { },
                vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
        auto commandBuffer = context.allocateCommandBuffer(VulkanContext::CommandBufferQueue::Compute);

        m_backbuffer.emplace_back(std::move(image), std::move(imageView), std::move(commandBuffer));
    }
}

Renderer::~Renderer() {
    m_context.getDevice().waitIdle();
}

void Renderer::prepareForRendering(const Scene& scene) {
    assert(!m_renderingStarted && "Rendering is already in progress");
    m_renderingStarted = true;

    prepareSceneBuffers(scene);

    m_rayGenJob.updateResources({
        { "g_Scene", *m_sceneBuffer.first },
        { "g_Rays", *m_rayQueueBuffer.first },
        { "g_RayCountInWave", *m_rayCountInWaveBuffer.first },
    });

    std::vector<vk::ImageView> backbufferImageViews;
    for (const auto& backbufferSlot : m_backbuffer)
        backbufferImageViews.push_back(*backbufferSlot.imageView);
    m_rayCastJob.updateResources({
        { "g_Backbuffer", backbufferImageViews },
        { "g_Scene", *m_sceneBuffer.first },
        { "g_Primitives", m_primitivesBuffer.get() },
        { "g_Materials", m_materialsBuffer.get() },
        { "g_Rays", *m_rayQueueBuffer.first },
        { "g_RayCountInWave", *m_rayCountInWaveBuffer.first },
    });

    clearImages();
}

void Renderer::topUpRenderQueue() {
    assert(m_renderingStarted && "Rendering hasn't been started yet");

    auto device = m_context.getDevice();
    auto lastCompletedImage = device.getSemaphoreCounterValue(*m_orchestratingSemaphore);
    auto backbufferSize = m_backbuffer.size();

    while (m_lastSubmittedSemaphoreValue < lastCompletedImage + backbufferSize) {
        auto sampleIdx = ++m_lastSubmittedSemaphoreValue;
        auto commandBuffer = recordCommandBuffer(sampleIdx);

        auto waitValue = (sampleIdx >= backbufferSize ? sampleIdx - backbufferSize : 0);
        auto waitSemaphoreInfo = vk::SemaphoreSubmitInfo(
            *m_orchestratingSemaphore, waitValue, vk::PipelineStageFlagBits2::eBottomOfPipe);
        auto commandBufferInfo = vk::CommandBufferSubmitInfo(commandBuffer);
        auto signalSemaphoreInfo = vk::SemaphoreSubmitInfo(
            *m_orchestratingSemaphore, sampleIdx, vk::PipelineStageFlagBits2::eComputeShader);

        auto submitInfo = vk::SubmitInfo2({ }, waitSemaphoreInfo, commandBufferInfo, signalSemaphoreInfo);
        auto queue = m_context.getQueue(VulkanContext::CommandBufferQueue::Compute);
        queue.submit2(submitInfo);
    }
}

std::optional<Renderer::RenderedImage> Renderer::getMostUpToDateImage() const {
    auto currentSemaphoreValue = m_context.getDevice().getSemaphoreCounterValue(*m_orchestratingSemaphore);
    
    // I.e. if we haven't rendered a single image yet
    if (currentSemaphoreValue == 0)
        return {};

    // FIXME: this means we will actually return the second last rendered image, because the image that was just finished rendering could still
    //        be used for reading by the raycasting kernel, so to avoid running into issues around synchronization and different layout requirements,
    //        we return an older image. In the future we should switch to using VK_IMAGE_LAYOUT_GENERAL everywhere and avoid this issue altogether.
    auto backbufferSlot = (currentSemaphoreValue - 1) % m_backbuffer.size();
    return RenderedImage {
        .width = m_config.imageWidth,
        .height = m_config.imageHeight,
        .format = g_renderTargeImageFormat,
        .layout = vk::ImageLayout::eGeneral,
        .image = *m_backbuffer[backbufferSlot].image.first,
        .semaphore = *m_orchestratingSemaphore,
        .waitSemaphoreValue = currentSemaphoreValue,
        .signalSemaphoreValue = backbufferSlot + m_backbuffer.size()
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

vk::CommandBuffer Renderer::recordCommandBuffer(uint32_t sampleIdx) {
    constexpr auto simpleColorImageSubresourceRange = vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
    
    auto backbufferReadSlot = (sampleIdx + m_backbuffer.size() - 1) % m_backbuffer.size(); // NOTE: add (size - 1) to avoid underflow
    auto backbufferWriteSlot = sampleIdx % m_backbuffer.size();
    
    auto commandBuffer = m_backbuffer[backbufferWriteSlot].commandBuffer;
    commandBuffer.begin(vk::CommandBufferBeginInfo());

    // Need two barriers here: on backbuffer[backbufferSlot - 1] from write to read
    //                         on backbuffer[backbufferSlot] from read to write
    auto readBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead,
        vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
        *m_backbuffer[backbufferReadSlot].image.first, simpleColorImageSubresourceRange
    );
    auto writeBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eBottomOfPipe, vk::AccessFlagBits2::eMemoryRead,
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eMemoryWrite,
        vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
        *m_backbuffer[backbufferWriteSlot].image.first, simpleColorImageSubresourceRange
    );
    std::array imageBarriers = { readBarrier, writeBarrier };
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({}, {}, {}, imageBarriers));

    // Launch the ray generation and ray casting compute shaders:
    // For each sample:
    //  Launch the ray generation shader
    //  For each ray depth:
    //     Launch the ray casting shader
    m_rayGenJob.dispatch(commandBuffer, {}, m_config.imageWidth, m_config.imageHeight, 1, 0, 0, sampleIdx);
    for (uint32_t rayIdx = 0; rayIdx < m_config.maxRayBounces; rayIdx++) {
        auto rayQueueBufferBarrier = vk::BufferMemoryBarrier2(
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
            vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, *m_rayQueueBuffer.first, 0, vk::WholeSize
        );
        auto rayCountInWaveBufferBarrier = vk::BufferMemoryBarrier2(
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
            vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, *m_rayCountInWaveBuffer.first, 0, vk::WholeSize
        );
        std::array bufferBarriers = { rayQueueBufferBarrier, rayCountInWaveBufferBarrier };
        commandBuffer.pipelineBarrier2(vk::DependencyInfo({}, {}, bufferBarriers));

        gpu::WaveData waveData = {
            .readFromBackbuffer = static_cast<uint32_t>(backbufferReadSlot),
            .writeToBackbuffer = static_cast<uint32_t>(backbufferWriteSlot),
            .sampleIndex = sampleIdx
        };
        std::span<uint8_t> waveDataBytes = std::span(reinterpret_cast<uint8_t*>(&waveData), sizeof(waveData));

        m_rayCastJob.dispatch(commandBuffer, waveDataBytes, m_maxRaysInWave, 1, 1, 0, rayIdx, 0);
    }

    commandBuffer.end();
    return commandBuffer;
}

void Renderer::clearImages() {
    auto commandBuffer = m_context.allocateCommandBuffer(VulkanContext::CommandBufferQueue::Compute);

    commandBuffer.begin(vk::CommandBufferBeginInfo());
    
    std::vector<vk::ImageMemoryBarrier2> barriersBeforeClear, barriersAfterClear;
    for (const auto& backbufferImage : m_backbuffer) {
        barriersBeforeClear.push_back(vk::ImageMemoryBarrier2(
            vk::PipelineStageFlagBits2::eBottomOfPipe, vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
            vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
            vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
            *backbufferImage.image.first,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)
        ));

        barriersAfterClear.push_back(vk::ImageMemoryBarrier2(
            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
            vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral,
            vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
            *backbufferImage.image.first,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)
        ));
    }
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({}, {}, {}, barriersBeforeClear));

    for (const auto& backbufferImage : m_backbuffer) {
        commandBuffer.clearColorImage(
            *backbufferImage.image.first, vk::ImageLayout::eTransferDstOptimal,
            vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f),
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)
        );
    }

    commandBuffer.pipelineBarrier2(vk::DependencyInfo({}, {}, {}, barriersAfterClear));
    commandBuffer.end();
    
    auto commandBufferSubmitInfo = vk::CommandBufferSubmitInfo(commandBuffer);
    m_context.getQueue(VulkanContext::CommandBufferQueue::Compute).submit2(vk::SubmitInfo2({}, {}, commandBufferSubmitInfo));
}

gpu::Metrics Renderer::downloadMetrics() const {
    auto device = m_context.getDevice();
    auto allocator = m_context.getAllocator();

    auto* metricsBuffer = static_cast<gpu::Metrics*>(allocator.mapMemory(*m_metricsBuffer.second));
    gpu::Metrics metrics = *metricsBuffer;
    allocator.unmapMemory(*m_metricsBuffer.second);

    return metrics;
}
