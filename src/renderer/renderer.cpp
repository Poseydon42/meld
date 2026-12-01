#include "renderer.h"

#include <cassert>

#include "interop/metrics.slang"
#include "interop/ray.slang"
#include "interop/scene.slang"

constexpr auto g_renderTargeImageFormat = vk::Format::eR32G32B32A32Sfloat;

static std::pair<vma::UniqueBuffer, vma::UniqueAllocation> createBuffer(VulkanContext& context, vk::DeviceSize size, vk::BufferUsageFlags usage, vma::MemoryUsage memoryUsage) {
    auto result = context.getAllocator().createBufferUnique(
        vk::BufferCreateInfo({ }, size, usage),
        vma::AllocationCreateInfo({ }, memoryUsage));
    return std::move(result);
}

Renderer::Renderer(const Config& config, VulkanContext& context)
    : m_config(config)
    , m_context(context)
    , m_rayGenJob(context, "shaders/raygen.spv")
    , m_rayCastJob(context, "shaders/raycast.spv")
    , m_sceneBuffer(createBuffer(m_context, sizeof(gpu::Scene), vk::BufferUsageFlagBits::eUniformBuffer, vma::MemoryUsage::eCpuToGpu))
    , m_metricsBuffer(createBuffer(context, sizeof(gpu::Metrics), vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress, vma::MemoryUsage::eGpuToCpu))
    , m_maxRaysInWave(m_config.imageWidth * m_config.imageHeight)
    , m_rayQueueBuffer(createBuffer(context, m_maxRaysInWave * sizeof(gpu::Ray), vk::BufferUsageFlagBits::eStorageBuffer, vma::MemoryUsage::eGpuOnly))
    , m_rayCountInWaveBuffer(createBuffer(context, m_config.maxRayBounces * sizeof(uint32_t), vk::BufferUsageFlagBits::eStorageBuffer, vma::MemoryUsage::eGpuOnly))
    , m_primitivesBuffer(context, 0, vk::BufferUsageFlagBits::eStorageBuffer)
    , m_materialsBuffer(context, 0, vk::BufferUsageFlagBits::eStorageBuffer) {

    std::array imageUserQueues = { m_context.getQueueFamilyIndex(VulkanContext::CommandBufferQueue::Compute), m_context.getQueueFamilyIndex(VulkanContext::CommandBufferQueue::Graphics) };
    m_renderTargetImage = context.getAllocator().createImageUnique(
        vk::ImageCreateInfo(
            { }, vk::ImageType::e2D, g_renderTargeImageFormat,
            vk::Extent3D(m_config.imageWidth, m_config.imageHeight, 1), 1, 1,
            vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst,
            vk::SharingMode::eConcurrent, imageUserQueues),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
    m_renderTargetImageView = context.getDevice().createImageViewUnique(
        vk::ImageViewCreateInfo(
            { }, *m_renderTargetImage.first, vk::ImageViewType::e2D, g_renderTargeImageFormat, { },
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
}

Renderer::~Renderer() {
}

void Renderer::beginRendering(const Scene& scene) {
    assert(!m_renderingStarted && "Rendering is already in progress");
    m_renderingStarted = true;

    prepareSceneBuffers(scene);

    m_rayGenJob.updateResources({
        { "g_Scene", *m_sceneBuffer.first },
        { "g_Rays", *m_rayQueueBuffer.first },
        { "g_RayCountInWave", *m_rayCountInWaveBuffer.first },
    });
    m_rayCastJob.updateResources({
        { "g_Output", *m_renderTargetImageView },
        { "g_Scene", *m_sceneBuffer.first },
        { "g_Primitives", m_primitivesBuffer.get() },
        { "g_Materials", m_materialsBuffer.get() },
        { "g_Rays", *m_rayQueueBuffer.first },
        { "g_RayCountInWave", *m_rayCountInWaveBuffer.first },
    });

    auto device = m_context.getDevice();
    auto commandBuffer = recordCommandBuffer();
    m_renderingFinishedFence = std::move(device.createFenceUnique(vk::FenceCreateInfo { }));

    m_context.submitCommandBuffer(
        commandBuffer,
        *m_renderingFinishedFence,
        VulkanContext::CommandBufferQueue::Compute);
}

bool Renderer::isRenderingComplete() const {
    assert(m_renderingStarted && "Rendering has not been started");

    auto device = m_context.getDevice();
    return device.getFenceStatus(*m_renderingFinishedFence) == vk::Result::eSuccess;
}

Renderer::RenderedImage Renderer::getRenderedImage() const {
    assert(isRenderingComplete() && "Rendering is not complete yet");

    return {
        .width = m_config.imageWidth,
        .height = m_config.imageHeight,
        .format = g_renderTargeImageFormat,
        .layout = vk::ImageLayout::eGeneral,
        .image = *m_renderTargetImage.first,
        .metrics = downloadMetrics(),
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

vk::CommandBuffer Renderer::recordCommandBuffer() {
    auto commandBuffer = m_context.allocateCommandBuffer(VulkanContext::CommandBufferQueue::Compute);
    constexpr auto simpleColorImageSubresourceRange = vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
    constexpr auto fullMemoryBarrier = vk::MemoryBarrier2(
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);

    commandBuffer.begin(vk::CommandBufferBeginInfo());

    // Clear the render target image to black for correct accumulation of samples
    auto renderTargetToTransferDstBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eTopOfPipe, { },
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
        { }, { }, *m_renderTargetImage.first, simpleColorImageSubresourceRange);
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, renderTargetToTransferDstBarrier));
    commandBuffer.clearColorImage(
        *m_renderTargetImage.first, vk::ImageLayout::eTransferDstOptimal,
        vk::ClearColorValue(0.0f, 0.0f, 0.0f, 1.0f),
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    auto renderTargetToGeneralBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
        vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral,
        { }, { }, *m_renderTargetImage.first, simpleColorImageSubresourceRange);
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, renderTargetToGeneralBarrier));

    // Launch the ray generation and ray casting compute shaders:
    // For each sample:
    //  Launch the ray generation shader
    //  For each ray depth:
    //     Launch the ray casting shader
    for (uint32_t sampleIdx = 0; sampleIdx < m_config.samplesPerPixel; sampleIdx++) {
        commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, fullMemoryBarrier));
        m_rayGenJob.dispatch(commandBuffer, m_config.imageWidth, m_config.imageHeight, 1, 0, 0, sampleIdx);
        for (uint32_t rayIdx = 0; rayIdx < m_config.maxRayBounces; rayIdx++) {
            commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, fullMemoryBarrier));
            m_rayCastJob.dispatch(commandBuffer, m_maxRaysInWave, 1, 1, 0, rayIdx, 0);
        }
    }

    commandBuffer.end();
    return commandBuffer;
}

gpu::Metrics Renderer::downloadMetrics() const {
    auto device = m_context.getDevice();
    auto allocator = m_context.getAllocator();

    auto* metricsBuffer = static_cast<gpu::Metrics*>(allocator.mapMemory(*m_metricsBuffer.second));
    gpu::Metrics metrics = *metricsBuffer;
    allocator.unmapMemory(*m_metricsBuffer.second);

    return metrics;
}
