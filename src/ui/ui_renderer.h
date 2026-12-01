#pragma once

#include "ui/window.h"
#include "vulkan/vulkan_context.h"

class UIRenderer {
public:
    UIRenderer(Window& window, VulkanContext& context);

    void run();

private:
    Window& m_window;
    VulkanContext& m_context;

    void renderUI(vk::CommandBuffer commandBuffer, vk::Image swapchainImage, vk::ImageView swapchainImageView);
};
