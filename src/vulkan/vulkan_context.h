#pragma once

#ifndef VULKAN_HPP_DISPATCH_LOADER_DYNAMIC
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#endif

#include <renderdoc_app.h>
#include <vulkan-memory-allocator-hpp/vk_mem_alloc.hpp>
#include <vulkan/vulkan.hpp>

constexpr auto g_vulkanVersion = VK_API_VERSION_1_3;
constexpr auto g_maxDescriptorSets = 1024;
constexpr auto g_maxDescriptorsPerType = 8192;

class VulkanContext {
public:
    VulkanContext(bool connectToRenderDoc = false);

    ~VulkanContext();

    vk::UniqueDescriptorSet allocateDescriptorSet(vk::DescriptorSetLayout layout);

    vk::CommandBuffer allocateCommandBuffer();

    void submitCommandBuffer(vk::CommandBuffer commandBuffer, vk::Fence signalFence);

    vk::Device getDevice() const { return *m_device; }
    const vma::Allocator& getAllocator() const { return *m_allocator; }

private:
    vk::UniqueInstance m_instance;
    vk::UniqueDebugUtilsMessengerEXT m_debugMessenger;
    vk::UniqueDevice m_device;
    vk::Queue m_computeQueue;
    vk::UniqueCommandPool m_computeCommandPool;
    vma::UniqueAllocator m_allocator;
    vk::UniqueDescriptorPool m_descriptorPool;

    bool m_connectToRenderDoc;
    RENDERDOC_API_1_1_2* m_renderdocApi = nullptr;
};
