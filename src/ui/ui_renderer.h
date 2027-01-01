#pragma once

#include <optional>

#include "renderer/renderer.h"
#include "ui/window.h"
#include "vulkan/vulkan_context.h"

class UIRenderer {
public:
    UIRenderer(Window& window, VulkanContext& context, Renderer& renderer);

    ~UIRenderer();

    void run();

private:
    Window& m_window;
    VulkanContext& m_context;
    Renderer& m_renderer;

    void renderUI(
        vk::CommandBuffer commandBuffer, vk::Image swapchainImage,
        vk::Extent2D swapchainImageExtent, vk::ImageView swapchainImageView,
        std::optional<vk::SemaphoreSubmitInfo>& signalSemaphoreInfo);
};
