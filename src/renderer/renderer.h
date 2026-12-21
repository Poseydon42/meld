#pragma once

#include <cstdint>
#include <optional>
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

    void prepareForRendering(const Scene& scene);

    void topUpRenderQueue();

    struct RenderedImage {
        uint32_t width;
        uint32_t height;
        vk::Format format;
        vk::ImageLayout layout;
        vk::Image image;
        vk::Semaphore semaphore;
        uint64_t waitSemaphoreValue;
        uint64_t signalSemaphoreValue;
    };
    std::optional<RenderedImage> getMostUpToDateImage() const;

private:
    Config m_config;

    VulkanContext& m_context;

    ComputeJob m_rayGenJob;
    ComputeJob m_rayCastJob;

    using ImageType = std::pair<vma::UniqueImage, vma::UniqueAllocation>;
    using BufferType = std::pair<vma::UniqueBuffer, vma::UniqueAllocation>;

    struct BackbufferSlot {
        ImageType image;
        vk::UniqueImageView imageView;
        vk::CommandBuffer commandBuffer;
    };
    std::vector<BackbufferSlot> m_backbuffer;
    vk::UniqueSemaphore m_orchestratingSemaphore;
    uint64_t m_lastSubmittedSemaphoreValue = 0;

    BufferType m_sceneBuffer;
    BufferType m_metricsBuffer;
    
    uint32_t m_maxRaysInWave = 0;
    BufferType m_rayQueueBuffer;
    BufferType m_rayCountInWaveBuffer;

    ResizableBuffer m_primitivesBuffer;
    ResizableBuffer m_materialsBuffer;

    bool m_renderingStarted = false;

    void prepareSceneBuffers(const Scene& scene);

    vk::CommandBuffer recordCommandBuffer(uint32_t sampleIdx);

    void clearImages();

    gpu::Metrics downloadMetrics() const;
};
