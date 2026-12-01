#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <chrono>
#include <glm/glm.hpp>
#include <memory>
#include <print>
#include <random>
#include <stb_image_write.h>
#include <thread>

#include "interop/material.slang"
#include "renderer/renderer.h"
#include "ui/window.h"
#include "vulkan/vulkan_context.h"

constexpr auto g_rendererConfig = Renderer::Config {
    .imageWidth = 1920,
    .imageHeight = 1080,
    .maxRayBounces = 8,
    .samplesPerPixel = 256,
};

std::chrono::high_resolution_clock::time_point g_lastTime;

static float printMetric(std::string_view metric) {
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - g_lastTime).count();
    std::println("{}: {} s", metric, duration / 1000.0f);

    g_lastTime = std::chrono::high_resolution_clock::now();
    return duration / 1000.0f;
}

static Scene setupScene() {
    auto camera = gpu::Camera {
        .position = glm::vec3(18.0f, 9.0f, 18.0f),
        .direction = -glm::vec3(18.0f, 9.0f, 18.0f),
        .up = glm::vec3(0.0f, 1.0f, 0.0f),
        .verticalFov = 75.0f,
        .focalLength = 1.0f,
        // TODO: this should not be a property of the camera, but rather a property of the renderer
        //       (it already is, as we supply it in Renderer::Config, so this duplicates that information
        //        and can lead to inconsistencies if they are not kept in sync)
        .imageDimensions = glm::vec2(g_rendererConfig.imageWidth, g_rendererConfig.imageHeight),
    };
    auto backgroundMaterial = gpu::Material {
        .albedo = glm::vec3(0.0f),
        .emission = glm::vec3(0.5f, 0.7f, 1.0f),
        .type = gpu::MaterialType::SimpleSky,
    };
    auto scene = Scene(backgroundMaterial, camera);

    auto groundMaterial = std::make_shared<gpu::Material>(gpu::Material {
        .albedo = glm::vec3(0.8f, 0.8f, 0.0f),
        .emission = glm::vec3(0.0f),
        .type = gpu::MaterialType::Lambertian,
    });
    auto ground = Object(Primitive {
                             .type = Primitive::Type::Sphere,
                             .center = glm::vec3(0.0f, -1000.5f, 0.0f),
                             .sphere = { .radius = 1000.0f },
                         },
        groundMaterial);
    scene.addObject(std::move(ground));

    std::mt19937 rng(69420);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (int x = -3; x <= 3; x++) {
        for (int z = -3; z <= 3; z++) {
            float type = dist(rng);
            glm::vec3 color = glm::vec3(dist(rng), dist(rng), dist(rng));
            color *= color;

            std::shared_ptr<gpu::Material> material;
            if (type < 0.7f) {
                material = std::make_shared<gpu::Material>(gpu::Material {
                    .albedo = color,
                    .emission = glm::vec3(0.0f),
                    .type = gpu::MaterialType::Lambertian,
                });
            } else if (type < 0.9f) {
                material = std::make_shared<gpu::Material>(gpu::Material {
                    .albedo = color,
                    .emission = glm::vec3(0.0f),
                    .fuzziness = dist(rng) * 0.3f,
                    .type = gpu::MaterialType::Metal,
                });
            } else {
                material = std::make_shared<gpu::Material>(gpu::Material {
                    .albedo = glm::vec3(1.0f),
                    .emission = glm::vec3(0.0f),
                    .refractionIndex = 1.5f,
                    .type = gpu::MaterialType::Dielectric,
                });
            }

            float radius = dist(rng) * 1.5f + 0.3f; // [0.3, 1.8]
            float centerX = 4.0f * x + (2.0f * dist(rng) - 1.0f) * 0.8f;
            float centerZ = 4.0f * z + (2.0f * dist(rng) - 1.0f) * 0.8f;
            float centerY = radius + 1.5 * dist(rng);
            auto sphere = Object(Primitive {
                                     .type = Primitive::Type::Sphere,
                                     .center = glm::vec3(centerX, centerY, centerZ),
                                     .sphere = { .radius = radius },
                                 },
                material);

            scene.addObject(std::move(sphere));
        }
    }

    return scene;
}

int main() {
    g_lastTime = std::chrono::high_resolution_clock::now();

    auto instanceExtensions = Window::getRequiredInstanceExtensions();
    auto deviceExtensions = Window::getRequiredDeviceExtensions();
    VulkanContext vulkanContext(true, instanceExtensions, deviceExtensions);
    Window window(g_rendererConfig.imageWidth, g_rendererConfig.imageHeight, "Raytracer");
    window.initialize(vulkanContext);

    auto renderer = Renderer(g_rendererConfig, vulkanContext);

    auto scene = setupScene();
    renderer.beginRendering(scene);
    printMetric("Time until rendering started");

    while (!renderer.isRenderingComplete()) {
        window.pollEvents();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    auto gpuTime = printMetric("GPU time");

    auto renderingResult = renderer.getRenderedImage();
    const auto& metrics = renderingResult.metrics;

    std::println("Rays traced: {}", metrics.raysTraced);
    std::println("Rays/s: {:3.2f}M", static_cast<float>(metrics.raysTraced) / gpuTime / 1'000'000.0f);
    std::println("SDF evaluations: {}", metrics.sdfEvaluations);
    std::println("SDF evaluations/ray: {:4.2f}", static_cast<float>(metrics.sdfEvaluations) / metrics.raysTraced);
    std::println("Time per sample: {:3.2f} ms", gpuTime * 1000.0f / g_rendererConfig.samplesPerPixel);

    auto device = vulkanContext.getDevice();
    auto allocator = vulkanContext.getAllocator();

    auto stagingImage = allocator.createImageUnique(
        vk::ImageCreateInfo(
            { }, vk::ImageType::e2D, vk::Format::eR8G8B8A8Unorm,
            vk::Extent3D(renderingResult.width, renderingResult.height, 1),
            1, 1, vk::SampleCountFlagBits::e1, vk::ImageTiling::eLinear,
            vk::ImageUsageFlagBits::eTransferDst),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuToCpu));

    auto imageTransferCommandBuffer = vulkanContext.allocateCommandBuffer(VulkanContext::CommandBufferQueue::Graphics);
    imageTransferCommandBuffer.begin(vk::CommandBufferBeginInfo());

    auto renderedImageBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead,
        renderingResult.layout, vk::ImageLayout::eTransferSrcOptimal,
        { }, { }, renderingResult.image,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    auto stagingImageBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eTopOfPipe, { },
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
        { }, { }, *stagingImage.first,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    std::array<vk::ImageMemoryBarrier2, 2> barriers = { renderedImageBarrier, stagingImageBarrier };
    imageTransferCommandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, barriers));

    auto blitRegion = vk::ImageBlit2(
        vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1),
        { vk::Offset3D(0, 0, 0), vk::Offset3D(renderingResult.width, renderingResult.height, 1) },
        vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1),
        { vk::Offset3D(0, 0, 0), vk::Offset3D(renderingResult.width, renderingResult.height, 1) });
    imageTransferCommandBuffer.blitImage2(
        vk::BlitImageInfo2(
            renderingResult.image, vk::ImageLayout::eTransferSrcOptimal,
            *stagingImage.first, vk::ImageLayout::eTransferDstOptimal,
            blitRegion, vk::Filter::eNearest));

    auto hostReadBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead,
        vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral,
        { }, { }, *stagingImage.first,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    imageTransferCommandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, hostReadBarrier));
    imageTransferCommandBuffer.end();

    auto transferFence = device.createFenceUnique(vk::FenceCreateInfo());
    vulkanContext.submitCommandBuffer(
        imageTransferCommandBuffer,
        *transferFence,
        VulkanContext::CommandBufferQueue::Graphics);
    if (device.waitForFences(*transferFence, true, -1) != vk::Result::eSuccess) {
        std::println("Failed to wait for fence after image transfer");
        return -1;
    }
    
    auto* imageData = static_cast<uint8_t*>(allocator.mapMemory(*stagingImage.second));
    stbi_write_png("output.png", renderingResult.width, renderingResult.height, 4, imageData, 4 * renderingResult.width);
    allocator.unmapMemory(*stagingImage.second);

    printMetric("Image transfer and write time");

    return 0;
}
