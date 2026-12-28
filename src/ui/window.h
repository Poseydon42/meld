#pragma once

#ifndef GLFW_INCLUDE_VULKAN
#define GLFW_INCLUDE_VULKAN
#endif
#include <GLFW/glfw3.h>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vulkan/vulkan_context.h"

class Window {
public:
    struct SwapchainImage {
        vk::Image image;
        vk::UniqueImageView imageView;
        vk::UniqueSemaphore renderFinishedSemaphore;
        vk::Format format;
        vk::Extent2D extent;
    };

    Window(uint32_t width, uint32_t height, std::string_view title);

    ~Window();

    static std::vector<std::string> getRequiredInstanceExtensions();
    static std::vector<std::string> getRequiredDeviceExtensions();

    bool shouldClose() const;
    void pollEvents() const;

    // The context must outlive this window.
    void initialize(VulkanContext& context);

    // Signal the image semaphore after rendering, and leave its image in ePresentSrcKHR.
    std::optional<const SwapchainImage*> beginFrame();
    void endFrame();

    const GLFWwindow* getGLFWWindow() const { return m_window; }
    GLFWwindow* getGLFWWindow() { return m_window; }

    vk::Format swapchainImageFormat() const { return m_format; }

private:
    GLFWwindow* m_window = nullptr;
    VulkanContext* m_context = nullptr;

    vk::UniqueSurfaceKHR m_surface;
    vk::Format m_format;
    vk::UniqueSwapchainKHR m_swapchain;
    std::vector<SwapchainImage> m_swapchainImages;

    uint32_t m_currentImageIndex = 0;
    bool m_frameActive = false;
    bool m_swapchainNeedsRecreation = true;

    void createSwapchain();
    void destroySwapchain();
    bool recreateSwapchain();
};