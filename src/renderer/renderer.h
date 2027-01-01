#pragma once

#include <cstdint>
#include <mutex>
#include <optional>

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

        vk::Semaphore signalSemaphore;
        uint64_t signalSemaphoreValue;
    };
    std::optional<RenderedImage> acquireImageForPresentation();

private:
    Config m_config;

    VulkanContext& m_context;

    ComputeJob m_rayGenJob;
    ComputeJob m_rayCastJob;
    ComputeJob m_blitJob;
    vk::UniqueSampler m_blitSampler;

    using ImageType = std::pair<vma::UniqueImage, vma::UniqueAllocation>;
    using BufferType = std::pair<vma::UniqueBuffer, vma::UniqueAllocation>;

    ImageType m_renderTarget;
    vk::UniqueImageView m_renderTargetView;
    vk::UniqueSemaphore m_renderingSemaphore;
    uint64_t m_lastSubmittedRenderingSemaphoreValue = 0;
    vk::CommandBuffer m_renderingCommandBuffer;

    vk::UniqueSemaphore m_presentationSemaphore;
    uint64_t m_lastSubmittedPresentationSemaphoreValue = 0;

    struct CompletedImageSlot {
        enum class State {
            /// The image is not in use by the UI thread; the rendering thread is free to copy its result here.
            AvailableForRendering,

            /// The image has been claimed by the rendering thread; there is a write into this image somewhere in a GPU queue.
            ReleasedForRendering,

            /// The image contains the most up-to-date rendering result; it can be given to the UI for presentation.
            ReadyForPresentation,

            /// The image has been given to the UI thread; the rendering thread should not reuse it without checking
            /// whether the UI thread has released it.
            ReleasedForPresentation,
        } state = Renderer::CompletedImageSlot::State::AvailableForRendering;

        /// The value of the rendering semaphore the rendering code will signal when it has finished copying
        /// the rendering result into this image.
        uint64_t renderingSemaphoreCompleteValue = 0;

        /// The value of the presentation semaphore that the UI code will signal when it has finished using
        /// the image for presentation in the UI.
        uint64_t presentationSemaphoreCompleteValue = 0;

        ImageType image;
        vk::UniqueImageView imageView;
    };
    std::vector<CompletedImageSlot> m_completedImages;
    std::mutex m_globalMutex;

    BufferType m_sceneBuffer;
    BufferType m_metricsBuffer;

    uint32_t m_maxRaysInWave = 0;
    BufferType m_rayQueueBuffer;
    BufferType m_rayCountInWaveBuffer;

    ResizableBuffer m_primitivesBuffer;
    ResizableBuffer m_materialsBuffer;

    bool m_renderingStarted = false;

    void prepareSceneBuffers(const Scene& scene);

    // NOTE: the caller of this function must acquire the mutex prior to calling it
    void updateCompletedImagesStatus();

    // NOTE: the caller of this function must acquire the mutex prior to calling it
    std::optional<uint32_t> acquireImageForRendering();

    void recordCommandBuffer(uint32_t sampleIdx, uint32_t completedImageIdx);

    void clearRenderTarget();

    gpu::Metrics downloadMetrics() const;
};
