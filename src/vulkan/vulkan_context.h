#pragma once

#ifndef VULKAN_HPP_DISPATCH_LOADER_DYNAMIC
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#endif

#include <array>
#include <bit>
#include <mutex>
#include <optional>
#include <renderdoc_app.h>
#include <span>
#include <string>
#include <vector>
#include <vulkan-memory-allocator-hpp/vk_mem_alloc.hpp>
#include <vulkan/vulkan.hpp>

constexpr auto g_vulkanVersion = VK_API_VERSION_1_3;
constexpr auto g_maxDescriptorSets = 1024;
constexpr auto g_maxDescriptorsPerType = 8192;

class VulkanContext {
public:
    enum class CommandBufferQueue {
        Graphics = 0,
        Compute = 1,
    };

    VulkanContext(
        bool connectToRenderDoc = false,
        std::span<const std::string> instanceExtensions = { },
        std::span<const std::string> deviceExtensions = { });

    ~VulkanContext();

    void initializeDevice(vk::SurfaceKHR surface = { });

    vk::UniqueDescriptorSet allocateDescriptorSet(vk::DescriptorSetLayout layout);

    vk::CommandBuffer allocateCommandBuffer(CommandBufferQueue queue);

    template <typename ObjectType>
    void setObjectName(ObjectType object, std::string_view name) {
        std::lock_guard guard(m_globalMutex);
        m_device->setDebugUtilsObjectNameEXT(vk::DebugUtilsObjectNameInfoEXT(
            ObjectType::objectType, std::bit_cast<uint64_t>(object), name.data()));
    }

    uint32_t vulkanVersion() const { return g_vulkanVersion; }

    vk::Instance getInstance() const { return *m_instance; }
    vk::PhysicalDevice getPhysicalDevice() const { return m_physicalDevice; }

    uint32_t getQueueFamilyIndex(CommandBufferQueue queue) const { return queueResources(queue).familyIndex.value(); }
    vk::Queue getQueue(CommandBufferQueue queue) const { return queueResources(queue).queue; }

    vk::Device getDevice() const { return *m_device; }
    const vma::Allocator& getAllocator() const { return *m_allocator; }

private:
    struct QueueResources {
        vk::Queue queue;
        std::optional<uint32_t> familyIndex;
        vk::UniqueCommandPool commandPool;
    };

    std::mutex m_globalMutex;

    vk::UniqueInstance m_instance;
    vk::UniqueDebugUtilsMessengerEXT m_debugMessenger;

    std::vector<std::string> m_instanceExtensions;
    std::vector<std::string> m_deviceExtensions;

    vk::PhysicalDevice m_physicalDevice;
    vk::UniqueDevice m_device;
    std::array<QueueResources, 2> m_queueResources;

    vma::UniqueAllocator m_allocator;
    vk::UniqueDescriptorPool m_descriptorPool;

    bool m_connectToRenderDoc;
    RENDERDOC_API_1_1_2* m_renderdocApi = nullptr;

    QueueResources& queueResources(CommandBufferQueue queue) {
        return m_queueResources[static_cast<size_t>(queue)];
    }

    const QueueResources& queueResources(CommandBufferQueue queue) const {
        return m_queueResources[static_cast<size_t>(queue)];
    }

    void printContextInformation() const;
};
