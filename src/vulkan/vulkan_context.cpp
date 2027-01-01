#define VMA_IMPLEMENTATION
#include "vulkan_context.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <optional>
#include <print>
#include <vector>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static RENDERDOC_API_1_1_2* InitRenderDocAPI() {
    RENDERDOC_API_1_1_2* renderdocApi = nullptr;
    if (HMODULE module = GetModuleHandleA("renderdoc.dll")) {
        pRENDERDOC_GetAPI renderdocGetAPI = (pRENDERDOC_GetAPI)GetProcAddress(module, "RENDERDOC_GetAPI");
        int ret = renderdocGetAPI(eRENDERDOC_API_Version_1_1_2, (void**)&renderdocApi);
        assert(ret == 1);
    }
    return renderdocApi;
}

#endif

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity, VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData, void* pUserData) {
    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        std::println("Validation layer: {}\n", pCallbackData->pMessage);
        std::flush(std::cout);
    }
    return VK_FALSE;
}

struct QueueFamilySelection {
    uint32_t compute;
    std::optional<uint32_t> graphics;
};

struct DeviceSelection {
    vk::PhysicalDevice physicalDevice;
    QueueFamilySelection queueFamilies;
};

static std::optional<QueueFamilySelection> selectQueueFamilies(
    vk::PhysicalDevice physicalDevice,
    vk::SurfaceKHR surface) {
    std::optional<uint32_t> computeQueueFamily;
    std::optional<uint32_t> dedicatedComputeQueueFamily;
    std::optional<uint32_t> graphicsQueueFamily;
    auto queueFamilies = physicalDevice.getQueueFamilyProperties();
    for (size_t idx = 0; idx < queueFamilies.size(); ++idx) {
        const auto queueFamilyIndex = static_cast<uint32_t>(idx);
        const auto& queueFamily = queueFamilies[idx];
        if (queueFamily.queueCount == 0)
            continue;

        if (queueFamily.queueFlags & vk::QueueFlagBits::eCompute) {
            if (!computeQueueFamily)
                computeQueueFamily = queueFamilyIndex;
            if (!(queueFamily.queueFlags & vk::QueueFlagBits::eGraphics) && !dedicatedComputeQueueFamily)
                dedicatedComputeQueueFamily = queueFamilyIndex;
        }

        constexpr auto requiredGraphicsFlags = vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eTransfer;
        if ((queueFamily.queueFlags & requiredGraphicsFlags) != requiredGraphicsFlags)
            continue;
        if (surface && !physicalDevice.getSurfaceSupportKHR(queueFamilyIndex, surface))
            continue;
        if (!graphicsQueueFamily)
            graphicsQueueFamily = queueFamilyIndex;
    }

    if (!computeQueueFamily || (surface && !graphicsQueueFamily))
        return std::nullopt;
    return QueueFamilySelection {
        .compute = dedicatedComputeQueueFamily.value_or(*computeQueueFamily),
        .graphics = graphicsQueueFamily,
    };
}

static std::optional<DeviceSelection> selectSuitableDevice(
    vk::Instance instance,
    vk::SurfaceKHR surface,
    std::span<const std::string> requiredExtensions) {
    std::optional<DeviceSelection> fallbackDevice;
    auto physicalDevices = instance.enumeratePhysicalDevices();
    for (auto physicalDevice : physicalDevices) {
        auto extensions = physicalDevice.enumerateDeviceExtensionProperties();
        bool supportsRequiredExtensions = std::all_of(requiredExtensions.begin(), requiredExtensions.end(), [&extensions](const auto& requiredExtension) {
            return std::any_of(extensions.begin(), extensions.end(), [&requiredExtension](const auto& extension) {
                return std::strcmp(extension.extensionName, requiredExtension.c_str()) == 0;
            });
        });
        if (!supportsRequiredExtensions)
            continue;

        auto queueFamilies = selectQueueFamilies(physicalDevice, surface);
        if (!queueFamilies)
            continue;

        auto candidate = DeviceSelection { physicalDevice, *queueFamilies };
        if (physicalDevice.getProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu)
            return candidate;
        if (!fallbackDevice)
            fallbackDevice = candidate;
    }
    return fallbackDevice;
}

VulkanContext::VulkanContext(
    bool connectToRenderDoc,
    std::span<const std::string> instanceExtensions,
    std::span<const std::string> deviceExtensions)
    : m_connectToRenderDoc(connectToRenderDoc) {
    m_instanceExtensions.assign(instanceExtensions.begin(), instanceExtensions.end());
    m_deviceExtensions.assign(deviceExtensions.begin(), deviceExtensions.end());

    if (m_connectToRenderDoc)
        m_renderdocApi = InitRenderDocAPI();
    if (m_renderdocApi)
        m_renderdocApi->StartFrameCapture(NULL, NULL);

    VULKAN_HPP_DEFAULT_DISPATCHER.init(vkGetInstanceProcAddr);
    auto appInfo = vk::ApplicationInfo(
        "Raytracer",
        VK_MAKE_VERSION(0, 1, 0),
        "Raytracer Engine",
        VK_MAKE_VERSION(0, 1, 0),
        g_vulkanVersion);

    std::array<const char*, 1> enabledInstanceLayers = {
        "VK_LAYER_KHRONOS_validation",
    };
    std::vector<const char*> enabledInstanceExtensions;
    enabledInstanceExtensions.reserve(m_instanceExtensions.size() + 1);
    for (const auto& extension : m_instanceExtensions)
        enabledInstanceExtensions.push_back(extension.c_str());
    auto debugUtilsAlreadyEnabled = std::any_of(enabledInstanceExtensions.begin(), enabledInstanceExtensions.end(), [](const char* extension) {
        return std::strcmp(extension, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0;
    });
    if (!debugUtilsAlreadyEnabled)
        enabledInstanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    m_instance = vk::createInstanceUnique(vk::InstanceCreateInfo({ }, &appInfo, enabledInstanceLayers, enabledInstanceExtensions));
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*m_instance);

    m_debugMessenger = m_instance->createDebugUtilsMessengerEXTUnique(vk::DebugUtilsMessengerCreateInfoEXT(
        { }, vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning | vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
        vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral | vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance | vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
        debugCallback));
}

void VulkanContext::initializeDevice(vk::SurfaceKHR surface) {
    assert(!m_device);
    auto selection = selectSuitableDevice(*m_instance, surface, m_deviceExtensions);
    assert(selection.has_value());
    m_physicalDevice = selection->physicalDevice;
    auto& computeResources = queueResources(CommandBufferQueue::Compute);
    auto& graphicsResources = queueResources(CommandBufferQueue::Graphics);
    computeResources.familyIndex = selection->queueFamilies.compute;
    graphicsResources.familyIndex = selection->queueFamilies.graphics;
    auto physicalDevice = m_physicalDevice;
    auto queuePriority = 1.0f;
    std::vector<uint32_t> queueFamilyIndices = { *computeResources.familyIndex };
    if (graphicsResources.familyIndex && *graphicsResources.familyIndex != *computeResources.familyIndex)
        queueFamilyIndices.push_back(*graphicsResources.familyIndex);
    std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
    queueCreateInfos.reserve(queueFamilyIndices.size());
    for (auto queueFamilyIndex : queueFamilyIndices)
        queueCreateInfos.push_back(vk::DeviceQueueCreateInfo({ }, queueFamilyIndex, 1, &queuePriority));

    auto features = vk::PhysicalDeviceFeatures()
                        .setShaderInt64(true);
    std::vector<const char*> enabledDeviceExtensions;
    enabledDeviceExtensions.reserve(m_deviceExtensions.size());
    for (const auto& extension : m_deviceExtensions)
        enabledDeviceExtensions.push_back(extension.c_str());
    vk::StructureChain<vk::DeviceCreateInfo, vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features> deviceCreateInfo(
        vk::DeviceCreateInfo()
            .setQueueCreateInfos(queueCreateInfos)
            .setPEnabledExtensionNames(enabledDeviceExtensions)
            .setPEnabledFeatures(&features),
        vk::PhysicalDeviceVulkan12Features()
            .setTimelineSemaphore(true)
            .setRuntimeDescriptorArray(true)
            .setDescriptorIndexing(true)
            .setBufferDeviceAddress(true)
            .setScalarBlockLayout(true)
            .setShaderBufferInt64Atomics(true)
            .setShaderSharedInt64Atomics(true),
        vk::PhysicalDeviceVulkan13Features()
            .setDynamicRendering(true)
            .setSynchronization2(true));
    m_device = physicalDevice.createDeviceUnique(deviceCreateInfo.get<vk::DeviceCreateInfo>());
    computeResources.queue = m_device->getQueue(*computeResources.familyIndex, 0);
    computeResources.commandPool = m_device->createCommandPoolUnique(
        vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer, *computeResources.familyIndex));
    if (graphicsResources.familyIndex) {
        graphicsResources.queue = m_device->getQueue(*graphicsResources.familyIndex, 0);
        graphicsResources.commandPool = m_device->createCommandPoolUnique(
            vk::CommandPoolCreateInfo({ }, *graphicsResources.familyIndex));
    }

    auto vmaFunctions = vma::functionsFromDispatcher(m_device.getDispatch());
    m_allocator = vma::createAllocatorUnique(
        vma::AllocatorCreateInfo()
            .setInstance(*m_instance)
            .setPhysicalDevice(physicalDevice)
            .setDevice(*m_device)
            .setPVulkanFunctions(&vmaFunctions)
            .setFlags(vma::AllocatorCreateFlagBits::eBufferDeviceAddress));

    std::array<vk::DescriptorPoolSize, 6> descriptorPoolSizes = {
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageImage, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eUniformBuffer, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eCombinedImageSampler, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eSampler, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eSampledImage, g_maxDescriptorsPerType),
    };
    m_descriptorPool = m_device->createDescriptorPoolUnique(
        vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, g_maxDescriptorSets, descriptorPoolSizes));

    printContextInformation();
}

VulkanContext::~VulkanContext() {
    if (m_renderdocApi)
        m_renderdocApi->EndFrameCapture(NULL, NULL);
}

vk::UniqueDescriptorSet VulkanContext::allocateDescriptorSet(vk::DescriptorSetLayout layout) {
    std::lock_guard guard(m_globalMutex);

    return std::move(m_device->allocateDescriptorSetsUnique(vk::DescriptorSetAllocateInfo(*m_descriptorPool, layout)).front());
}

vk::CommandBuffer VulkanContext::allocateCommandBuffer(CommandBufferQueue queue) {
    std::lock_guard guard(m_globalMutex);

    const auto& resources = queueResources(queue);
    assert(resources.commandPool);
    return m_device->allocateCommandBuffers(vk::CommandBufferAllocateInfo(
                                                *resources.commandPool, vk::CommandBufferLevel::ePrimary, 1))
        .front();
}

void VulkanContext::printContextInformation() const {
    auto properties = m_physicalDevice.getProperties2().properties;
    std::println("Initialized Vulkan context with");
    std::println("  GPU: {}", properties.deviceName.data());
    std::println("  API version: {}.{}.{}", VK_VERSION_MAJOR(properties.apiVersion),
        VK_VERSION_MINOR(properties.apiVersion), VK_VERSION_PATCH(properties.apiVersion));
    std::println("  Graphics Queue Family: {}", queueResources(CommandBufferQueue::Graphics).familyIndex.value_or(-1));
    std::println("  Compute Queue Family: {}", queueResources(CommandBufferQueue::Compute).familyIndex.value_or(-1));
}
