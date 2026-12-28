#include "window.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <exception>
#include <limits>
#include <string>

static bool g_glfwInitialized = false;

static void verify(bool condition) {
    assert(condition);
    if (!condition)
        std::terminate();
}

static void ensureGLFWInitialized() {
    if (g_glfwInitialized)
        return;
    verify(glfwInit() == GLFW_TRUE);
    g_glfwInitialized = true;
}

static vk::SurfaceFormatKHR chooseSurfaceFormat(const std::vector<vk::SurfaceFormatKHR>& formats) {
    verify(!formats.empty());
    auto preferred = std::find_if(formats.begin(), formats.end(), [](const auto& format) {
        return format.format == vk::Format::eB8G8R8A8Unorm &&
            format.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear;
    });
    return preferred != formats.end() ? *preferred : formats.front();
}

static vk::Extent2D chooseExtent(GLFWwindow* window, const vk::SurfaceCapabilitiesKHR& capabilities) {
    if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max())
        return capabilities.currentExtent;

    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(window, &width, &height);
    return {
        std::clamp(static_cast<uint32_t>(width), capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
        std::clamp(static_cast<uint32_t>(height), capabilities.minImageExtent.height, capabilities.maxImageExtent.height),
    };
}

Window::Window(uint32_t width, uint32_t height, std::string_view title) {
    ensureGLFWInitialized();
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    auto ownedTitle = std::string(title);
    m_window = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height), ownedTitle.c_str(), nullptr, nullptr);
    verify(m_window != nullptr);
}

Window::~Window() {
    if (m_context)
        m_context->getQueue(VulkanContext::CommandBufferQueue::Graphics).waitIdle();
    destroySwapchain();
    m_surface.reset();
    
    if (m_window)
        glfwDestroyWindow(m_window);
    if (g_glfwInitialized) {
        glfwTerminate();
        g_glfwInitialized = false;
    }
}

std::vector<std::string> Window::getRequiredInstanceExtensions() {
    ensureGLFWInitialized();
    uint32_t extensionCount = 0;
    const char** extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
    verify(extensions && extensionCount > 0);

    std::vector<std::string> result;
    result.reserve(extensionCount);
    for (uint32_t idx = 0; idx < extensionCount; ++idx)
        result.emplace_back(extensions[idx]);
    return result;
}

std::vector<std::string> Window::getRequiredDeviceExtensions() {
    return { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
}

bool Window::shouldClose() const {
    return glfwWindowShouldClose(m_window) == GLFW_TRUE;
}

void Window::pollEvents() const {
    glfwPollEvents();
}

void Window::initialize(VulkanContext& context) {
    verify(!m_context);
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    auto result = glfwCreateWindowSurface(static_cast<VkInstance>(context.getInstance()), m_window, nullptr, &surface);
    verify(result == VK_SUCCESS);

    m_surface = vk::UniqueSurfaceKHR(
        vk::SurfaceKHR(surface),
        vk::ObjectDestroy<vk::Instance, VULKAN_HPP_DEFAULT_DISPATCHER_TYPE>(context.getInstance()));
    context.initializeDevice(*m_surface);
    m_context = &context;
    
    int framebufferWidth = 0;
    int framebufferHeight = 0;
    glfwGetFramebufferSize(m_window, &framebufferWidth, &framebufferHeight);
    if (framebufferWidth > 0 && framebufferHeight > 0)
        createSwapchain();
}

std::optional<const Window::SwapchainImage*> Window::beginFrame() {
    verify(m_context != nullptr);
    verify(!m_frameActive);

    int framebufferWidth = 0;
    int framebufferHeight = 0;
    glfwGetFramebufferSize(m_window, &framebufferWidth, &framebufferHeight);
    if (shouldClose() || framebufferWidth == 0 || framebufferHeight == 0)
        return std::nullopt;

    if (m_swapchainNeedsRecreation || !m_swapchain ||
        static_cast<uint32_t>(framebufferWidth) != m_swapchainImages.front().extent.width ||
        static_cast<uint32_t>(framebufferHeight) != m_swapchainImages.front().extent.height) {
        m_swapchainNeedsRecreation = true;
        if (!recreateSwapchain())
            return std::nullopt;
    }

    auto device = m_context->getDevice();
    while (true) {
        auto imageAcquiredFence = device.createFenceUnique(vk::FenceCreateInfo());
        auto acquireResult = device.acquireNextImageKHR(
            *m_swapchain,
            std::numeric_limits<uint64_t>::max(),
            vk::Semaphore(),
            *imageAcquiredFence);
        if (acquireResult.result == vk::Result::eErrorOutOfDateKHR) {
            m_swapchainNeedsRecreation = true;
            if (!recreateSwapchain())
                return std::nullopt;
            continue;
        }
        verify(acquireResult.result == vk::Result::eSuccess || acquireResult.result == vk::Result::eSuboptimalKHR);
        m_currentImageIndex = acquireResult.value;
        auto waitResult = device.waitForFences(*imageAcquiredFence, true, std::numeric_limits<uint64_t>::max());
        verify(waitResult == vk::Result::eSuccess);
        m_frameActive = true;
        if (acquireResult.result == vk::Result::eSuboptimalKHR)
            m_swapchainNeedsRecreation = true;
        return &m_swapchainImages[m_currentImageIndex];
    }
}

void Window::endFrame() {
    verify(m_context && m_frameActive);
    auto queue = m_context->getQueue(VulkanContext::CommandBufferQueue::Graphics);

    std::array swapchains = { *m_swapchain };
    std::array imageIndices = { m_currentImageIndex };
    std::array waitSemaphores = { *m_swapchainImages[m_currentImageIndex].renderFinishedSemaphore };
    auto presentInfo = vk::PresentInfoKHR()
                           .setWaitSemaphores(waitSemaphores)
                           .setSwapchains(swapchains)
                           .setImageIndices(imageIndices);
    auto presentResult = queue.presentKHR(presentInfo);
    verify(presentResult == vk::Result::eSuccess || presentResult == vk::Result::eSuboptimalKHR ||
        presentResult == vk::Result::eErrorOutOfDateKHR);

    auto shouldRecreate = m_swapchainNeedsRecreation || presentResult == vk::Result::eSuboptimalKHR ||
        presentResult == vk::Result::eErrorOutOfDateKHR;
    m_frameActive = false;
    if (shouldRecreate) {
        m_swapchainNeedsRecreation = true;
        recreateSwapchain();
    }
}

void Window::createSwapchain() {
    auto physicalDevice = m_context->getPhysicalDevice();
    auto surface = *m_surface;
    auto capabilities = physicalDevice.getSurfaceCapabilitiesKHR(surface);
    verify((capabilities.supportedUsageFlags & vk::ImageUsageFlagBits::eColorAttachment) != vk::ImageUsageFlags());
    verify((capabilities.supportedCompositeAlpha & vk::CompositeAlphaFlagBitsKHR::eOpaque) != vk::CompositeAlphaFlagsKHR());

    auto formats = physicalDevice.getSurfaceFormatsKHR(surface);
    auto surfaceFormat = chooseSurfaceFormat(formats);
    m_format = surfaceFormat.format;
    auto extent = chooseExtent(m_window, capabilities);
    auto imageCount = capabilities.minImageCount;

    auto createInfo = vk::SwapchainCreateInfoKHR()
                          .setSurface(surface)
                          .setMinImageCount(imageCount)
                          .setImageFormat(m_format)
                          .setImageColorSpace(surfaceFormat.colorSpace)
                          .setImageExtent(extent)
                          .setImageArrayLayers(1)
                          .setImageUsage(vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferDst)
                          .setImageSharingMode(vk::SharingMode::eExclusive)
                          .setPreTransform(capabilities.currentTransform)
                          .setCompositeAlpha(vk::CompositeAlphaFlagBitsKHR::eOpaque)
                          .setPresentMode(vk::PresentModeKHR::eFifo)
                          .setClipped(VK_TRUE);
    m_swapchain = m_context->getDevice().createSwapchainKHRUnique(createInfo);

    
    auto images = m_context->getDevice().getSwapchainImagesKHR(*m_swapchain);
    verify(!images.empty());
    m_swapchainImages.reserve(images.size());
    for (auto image : images) {
        m_swapchainImages.push_back({
            .image = image,
            .imageView = m_context->getDevice().createImageViewUnique(vk::ImageViewCreateInfo(
                { }, image, vk::ImageViewType::e2D, m_format, { },
                vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1))),
            .renderFinishedSemaphore = m_context->getDevice().createSemaphoreUnique(vk::SemaphoreCreateInfo()),
            .format = m_format,
            .extent = extent,
        });
    }
    m_swapchainNeedsRecreation = false;
}

void Window::destroySwapchain() {
    m_swapchainImages.clear();
    m_swapchain.reset();
}

bool Window::recreateSwapchain() {
    int framebufferWidth = 0;
    int framebufferHeight = 0;
    glfwGetFramebufferSize(m_window, &framebufferWidth, &framebufferHeight);
    if (shouldClose() || framebufferWidth == 0 || framebufferHeight == 0)
        return false;

    m_context->getQueue(VulkanContext::CommandBufferQueue::Graphics).waitIdle();
    
    destroySwapchain();
    createSwapchain();
    return true;
}