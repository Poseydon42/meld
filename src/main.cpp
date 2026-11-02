#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <chrono>
#include <cstdint>
#include <glm/glm.hpp>
#include <print>
#include <random>
#include <stb_image_write.h>

#include "interop/material.slang"
#include "interop/primitive.slang"
#include "interop/ray.slang"
#include "interop/scene.slang"
#include "vulkan/compute_job.h"
#include "vulkan/vulkan_context.h"

constexpr auto g_renderTargeImageFormat = vk::Format::eR32G32B32A32Sfloat;
constexpr auto g_outputImageFormat = vk::Format::eR8G8B8A8Unorm;
constexpr auto g_OutputImageExtent = vk::Extent3D(1920, 1080, 1);
constexpr auto g_MaxPrimitivesCount = 1024;
constexpr auto g_PrimitivesBufferSize = g_MaxPrimitivesCount * sizeof(gpu::Primitive);
constexpr auto g_MaxMaterialsCount = 1024;
constexpr auto g_MaterialsBufferSize = g_MaxMaterialsCount * sizeof(gpu::Material);
constexpr auto g_RayCount = g_OutputImageExtent.width * g_OutputImageExtent.height;
constexpr auto g_SamplesPerPixel = 256;
constexpr auto g_maxRayDepth = 8;

std::chrono::high_resolution_clock::time_point g_lastTime;

static float printMetric(std::string_view metric) {
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - g_lastTime).count();
    std::println("{}: {} s", metric, duration / 1000.0f);

    g_lastTime = std::chrono::high_resolution_clock::now();
    return duration / 1000.0f;
}

static void setupScene(
    vma::Allocator& allocator, vma::Allocation& sceneBuffer,
    vma::Allocation& primitivesBuffer, vma::Allocation& materialsBuffer,
    vk::DeviceAddress metricsBufferAddress) {
    auto* scene = static_cast<gpu::Scene*>(allocator.mapMemory(sceneBuffer));
    scene->camera = {
        .position = glm::vec3(18.0f, 9.0f, 18.0f),
        .direction = -glm::vec3(18.0f, 9.0f, 18.0f),
        .up = glm::vec3(0.0f, 1.0f, 0.0f),
        .verticalFov = 75.0f,
        .focalLength = 1.0f,
        .imageDimensions = glm::vec2(g_OutputImageExtent.width, g_OutputImageExtent.height),
    };
    scene->numPrimitives = 1 + 7 * 7;
    scene->maxRayDepth = g_maxRayDepth;
    scene->samplesPerPixel = g_SamplesPerPixel;
    scene->backgroundMaterialIndex = g_MaxMaterialsCount - 1;
    scene->metrics = reinterpret_cast<gpu::Metrics*>(metricsBufferAddress);
    allocator.unmapMemory(sceneBuffer);

    std::mt19937 rng(69420);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    auto* primitives = static_cast<gpu::Primitive*>(allocator.mapMemory(primitivesBuffer));
    *primitives++ = {
        .center = glm::vec3(0.0f, -1000.5f, 0.0f),
        .radius = 1000.0f,
        .materialIndex = 0,
    };
    uint32_t idx = 1;
    for (int x = -3; x <= 3; x++) {
        for (int z = -3; z <= 3; z++) {
            float radius = dist(rng) * 1.5f + 0.3f; // [0.3, 1.8]
            float centerX = 4.0f * x + (2.0f * dist(rng) - 1.0f) * 0.8f;
            float centerZ = 4.0f * z + (2.0f * dist(rng) - 1.0f) * 0.8f;
            float centerY = radius + 1.5 * dist(rng);
            *primitives++ = {
                .center = glm::vec3(centerX, centerY, centerZ),
                .radius = radius,
                .materialIndex = idx++,
            };
        }
    }
    allocator.unmapMemory(primitivesBuffer);

    auto* materials = static_cast<gpu::Material*>(allocator.mapMemory(materialsBuffer));
    materials[g_MaxMaterialsCount - 1] = {
        .albedo = glm::vec3(0.0f),
        .emission = glm::vec3(0.5f, 0.7f, 1.0f),
        .type = gpu::MaterialType::SimpleSky,
    };
    *materials++ = {
        .albedo = glm::vec3(0.8f, 0.8f, 0.0f),
        .emission = glm::vec3(0.0f),
        .type = gpu::MaterialType::Lambertian,
    };
    for (int x = -4; x <= 4; x++) {
        for (int y = -4; y <= 4; y++) {
            float type = dist(rng);
            glm::vec3 color = glm::vec3(dist(rng), dist(rng), dist(rng));
            color *= color;
            if (type < 0.7f) {
                *materials++ = {
                    .albedo = color,
                    .emission = glm::vec3(0.0f),
                    .type = gpu::MaterialType::Lambertian,
                };
            } else if (type < 0.9f) {
                *materials++ = {
                    .albedo = color,
                    .emission = glm::vec3(0.0f),
                    .fuzziness = dist(rng) * 0.3f,
                    .type = gpu::MaterialType::Metal,
                };
            } else {
                *materials++ = {
                    .albedo = glm::vec3(1.0f),
                    .emission = glm::vec3(0.0f),
                    .refractionIndex = 1.5f,
                    .type = gpu::MaterialType::Dielectric,
                };
            }
        }
    }
    allocator.unmapMemory(materialsBuffer);
}

int main() {
    g_lastTime = std::chrono::high_resolution_clock::now();

    auto vulkanContext = VulkanContext(true);
    auto device = vulkanContext.getDevice();
    auto allocator = vulkanContext.getAllocator();

    auto renderTargetImage = allocator.createImageUnique(
        vk::ImageCreateInfo(
            { }, vk::ImageType::e2D, g_renderTargeImageFormat,
            g_OutputImageExtent, 1, 1,
            vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
    auto renderTargetImageView = device.createImageViewUnique(vk::ImageViewCreateInfo({ }, *renderTargetImage.first, vk::ImageViewType::e2D, g_renderTargeImageFormat, { }, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
    auto outputImage = allocator.createImageUnique(
        vk::ImageCreateInfo(
            { }, vk::ImageType::e2D, g_outputImageFormat,
            g_OutputImageExtent, 1, 1, vk::SampleCountFlagBits::e1,
            vk::ImageTiling::eOptimal, vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
    auto stagingBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo(
            { }, g_OutputImageExtent.width * g_OutputImageExtent.height * 4, vk::BufferUsageFlagBits::eTransferDst),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuToCpu));

    auto sceneBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, sizeof(gpu::Scene), vk::BufferUsageFlagBits::eUniformBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto rayQueueBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, g_RayCount * sizeof(gpu::Ray), vk::BufferUsageFlagBits::eStorageBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
    auto rayCountInWaveBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, g_maxRayDepth * sizeof(uint32_t), vk::BufferUsageFlagBits::eStorageBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
    auto primitivesBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, g_PrimitivesBufferSize, vk::BufferUsageFlagBits::eStorageBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto materialsBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, g_MaterialsBufferSize, vk::BufferUsageFlagBits::eStorageBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto metricsBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, sizeof(gpu::Metrics), vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuToCpu));
    auto metricsBufferAddress = device.getBufferAddress(vk::BufferDeviceAddressInfo(*metricsBuffer.first));
    setupScene(allocator, *sceneBuffer.second, *primitivesBuffer.second, *materialsBuffer.second, metricsBufferAddress);

    auto raygenJob = ComputeJob(vulkanContext, "shaders/raygen.spv");
    std::unordered_map<std::string, ComputeJob::ResourceType> raygenJobResources = {
        { "g_Scene", *sceneBuffer.first },
        { "g_Rays", *rayQueueBuffer.first },
        { "g_RayCountInWave", *rayCountInWaveBuffer.first },
    };
    raygenJob.updateResources(raygenJobResources);

    auto raycastJob = ComputeJob(vulkanContext, "shaders/raycast.spv");
    std::unordered_map<std::string, ComputeJob::ResourceType> renderJobResources = {
        { "g_Output", *renderTargetImageView },
        { "g_Scene", *sceneBuffer.first },
        { "g_Primitives", *primitivesBuffer.first },
        { "g_Materials", *materialsBuffer.first },
        { "g_Rays", *rayQueueBuffer.first },
        { "g_RayCountInWave", *rayCountInWaveBuffer.first },
    };
    raycastJob.updateResources(renderJobResources);

    auto commandBuffer = vulkanContext.allocateCommandBuffer();
    commandBuffer.begin(vk::CommandBufferBeginInfo());
    commandBuffer.pipelineBarrier(
        vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eTransfer,
        { }, nullptr, nullptr,
        vk::ImageMemoryBarrier(
            { }, vk::AccessFlagBits::eTransferWrite,
            vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
            { }, { }, *renderTargetImage.first,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
    commandBuffer.clearColorImage(
        *renderTargetImage.first, vk::ImageLayout::eTransferDstOptimal,
        vk::ClearColorValue(0.0f, 0.0f, 0.0f, 1.0f),
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    commandBuffer.pipelineBarrier(
        vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
        { }, nullptr, nullptr,
        vk::ImageMemoryBarrier(
            vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
            vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral,
            { }, { }, *renderTargetImage.first,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));

    auto memoryBarrier = vk::MemoryBarrier2(
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderWrite,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    for (uint32_t sampleIdx = 0; sampleIdx < g_SamplesPerPixel; sampleIdx++) {
        commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, 1, &memoryBarrier));
        raygenJob.dispatch(commandBuffer, g_OutputImageExtent.width, g_OutputImageExtent.height, 1, 0, 0, sampleIdx);
        for (uint32_t rayIdx = 0; rayIdx < g_maxRayDepth; rayIdx++) {
            commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, 1, &memoryBarrier));
            raycastJob.dispatch(commandBuffer, g_RayCount, 1, 1, 0, rayIdx, 0);
        }
    }

    auto renderTargetToTransferSrcBarrier = vk::ImageMemoryBarrier(
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eTransferRead,
        vk::ImageLayout::eGeneral, vk::ImageLayout::eTransferSrcOptimal,
        { }, { }, *renderTargetImage.first,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    auto outputImageToTransferDstBarrier = vk::ImageMemoryBarrier(
        { }, vk::AccessFlagBits::eTransferWrite,
        vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
        { }, { }, *outputImage.first,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    commandBuffer.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer,
        { }, nullptr, nullptr,
        { renderTargetToTransferSrcBarrier, outputImageToTransferDstBarrier });
    commandBuffer.blitImage(
        *renderTargetImage.first, vk::ImageLayout::eTransferSrcOptimal,
        *outputImage.first, vk::ImageLayout::eTransferDstOptimal,
        vk::ImageBlit(vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1), { vk::Offset3D(0, 0, 0), vk::Offset3D(g_OutputImageExtent.width, g_OutputImageExtent.height, 1) },
            vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1), { vk::Offset3D(0, 0, 0), vk::Offset3D(g_OutputImageExtent.width, g_OutputImageExtent.height, 1) }),
        vk::Filter::eNearest);

    commandBuffer.pipelineBarrier(
        vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer,
        { }, nullptr, nullptr,
        vk::ImageMemoryBarrier(
            vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eTransferRead,
            vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eTransferSrcOptimal,
            { }, { }, *outputImage.first,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
    commandBuffer.copyImageToBuffer(
        *outputImage.first, vk::ImageLayout::eTransferSrcOptimal,
        *stagingBuffer.first, vk::BufferImageCopy(0, 0, 0, vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1), vk::Offset3D(0, 0, 0), g_OutputImageExtent));
    commandBuffer.end();

    auto waitFence = device.createFenceUnique(vk::FenceCreateInfo());
    vulkanContext.submitCommandBuffer(commandBuffer, *waitFence);
    printMetric("Time until submit");

    vk::resultCheck(device.waitForFences(*waitFence, true, std::numeric_limits<uint64_t>::max()), "Wait for fence failed");
    auto gpuTime = printMetric("GPU time");

    const auto* metrics = static_cast<const gpu::Metrics*>(allocator.mapMemory(*metricsBuffer.second));
    std::println("Rays traced: {}", metrics->raysTraced);
    std::println("Rays/s: {:3.2f}M", static_cast<float>(metrics->raysTraced) / gpuTime / 1'000'000.0f);
    std::println("SDF evaluations: {}", metrics->sdfEvaluations);
    std::println("SDF evaluations/ray: {:4.2f}", static_cast<float>(metrics->sdfEvaluations) / metrics->raysTraced);
    allocator.unmapMemory(*metricsBuffer.second);

    auto* imageData = allocator.mapMemory(*stagingBuffer.second);
    stbi_write_png("output.png", g_OutputImageExtent.width, g_OutputImageExtent.height, 4, imageData, 4 * g_OutputImageExtent.width);
    allocator.unmapMemory(*stagingBuffer.second);

    printMetric("Image write time");

    return 0;
}
