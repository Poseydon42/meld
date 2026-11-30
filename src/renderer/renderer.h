#pragma once

#include <cstdint>
#include <vulkan/vulkan.hpp>

#include "scene/scene.h"
#include "vulkan/compute_job.h"
#include "vulkan/resizable_buffer.h"
#include "vulkan/vulkan_context.h"

class Renderer {
public:
    struct Config {
        uint32_t imageWidth;
        uint32_t imageHeight;
        uint32_t maxRayBounces;
        uint32_t samplesPerPixel;
    };

    Renderer(const Config& config, VulkanContext& context);

    ~Renderer();

    void beginRendering(const Scene& scene);

    bool isRenderingComplete() const;

    struct RenderedImage {
        uint32_t width;
        uint32_t height;
        vk::Format format;
        vk::ImageLayout layout;
        vk::Image image;
        gpu::Metrics metrics;
    };
    RenderedImage getRenderedImage() const;

private:
    Config m_config;

    VulkanContext& m_context;

    ComputeJob m_rayGenJob;
    ComputeJob m_rayCastJob;

    using ImageType = std::pair<vma::UniqueImage, vma::UniqueAllocation>;
    using BufferType = std::pair<vma::UniqueBuffer, vma::UniqueAllocation>;

    ImageType m_renderTargetImage;
    vk::UniqueImageView m_renderTargetImageView;

    BufferType m_sceneBuffer;
    BufferType m_metricsBuffer;
    
    uint32_t m_maxRaysInWave = 0;
    BufferType m_rayQueueBuffer;
    BufferType m_rayCountInWaveBuffer;

    ResizableBuffer m_primitivesBuffer;
    ResizableBuffer m_materialsBuffer;

    bool m_renderingStarted = false;
    vk::UniqueFence m_renderingFinishedFence;

    void prepareSceneBuffers(const Scene& scene);

    vk::CommandBuffer recordCommandBuffer();

    gpu::Metrics downloadMetrics() const;
};
