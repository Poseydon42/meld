#define VMA_IMPLEMENTATION
#include "vulkan_context.h"

#include <cassert>
#include <print>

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
    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        std::println("Validation layer: {}\n", pCallbackData->pMessage);
    return VK_FALSE;
}

static vk::PhysicalDevice selectSuitableDevice(const vk::Instance& instance) {
    auto physicalDevices = instance.enumeratePhysicalDevices();
    uint32_t selectedDeviceIndex = 0;
    for (size_t idx = 0; idx < physicalDevices.size(); ++idx) {
        auto deviceProperties = physicalDevices[idx].getProperties();
        if (deviceProperties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
            selectedDeviceIndex = static_cast<uint32_t>(idx);
            break;
        }
    }
    return physicalDevices[selectedDeviceIndex];
}

static uint32_t findComputeQueueFamilyIndex(const vk::PhysicalDevice& physicalDevice) {
    auto queueFamilyProperties = physicalDevice.getQueueFamilyProperties();
    for (size_t idx = 0; idx < queueFamilyProperties.size(); ++idx) {
        if ((queueFamilyProperties[idx].queueFlags & vk::QueueFlagBits::eCompute) &&
            (queueFamilyProperties[idx].queueFlags & vk::QueueFlagBits::eTransfer) &&
            !(queueFamilyProperties[idx].queueFlags & vk::QueueFlagBits::eGraphics)) {
            return static_cast<uint32_t>(idx);
        }
    }
    // Fallback if we can't find a compute+transfer-only queue
    for (size_t idx = 0; idx < queueFamilyProperties.size(); ++idx) {
        if (queueFamilyProperties[idx].queueFlags & vk::QueueFlagBits::eCompute) {
            return static_cast<uint32_t>(idx);
        }
    }
    assert(false && "Unreachable, Vulkan guarantees at least one compute queue per device");
    return 0;
}

VulkanContext::VulkanContext(bool connectToRenderDoc)
    : m_connectToRenderDoc(connectToRenderDoc) {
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

    std::array<const char* const, 1> enabledInstanceLayers = {
        "VK_LAYER_KHRONOS_validation",
    };
    std::array<const char* const, 1> enabledInstanceExtensions = {
        VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
    };
    m_instance = vk::createInstanceUnique(vk::InstanceCreateInfo({ }, &appInfo, enabledInstanceLayers, enabledInstanceExtensions));
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*m_instance);

    m_debugMessenger = m_instance->createDebugUtilsMessengerEXTUnique(vk::DebugUtilsMessengerCreateInfoEXT(
        { }, vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning | vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
        vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral | vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance | vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
        debugCallback));

    auto physicalDevice = selectSuitableDevice(*m_instance);
    uint32_t computeQueueFamilyIndex = findComputeQueueFamilyIndex(physicalDevice);
    auto queuePriority = 1.0f;
    auto queueCreateInfo = vk::DeviceQueueCreateInfo({ }, computeQueueFamilyIndex, 1, &queuePriority);

    auto features = vk::PhysicalDeviceFeatures()
                        .setShaderInt64(true);
    vk::StructureChain<vk::DeviceCreateInfo, vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features> deviceCreateInfo(
        vk::DeviceCreateInfo()
            .setQueueCreateInfos(queueCreateInfo)
            .setPEnabledFeatures(&features),
        vk::PhysicalDeviceVulkan12Features()
            .setDescriptorIndexing(true)
            .setBufferDeviceAddress(true)
            .setScalarBlockLayout(true)
            .setShaderBufferInt64Atomics(true)
            .setShaderSharedInt64Atomics(true),
        vk::PhysicalDeviceVulkan13Features()
            .setSynchronization2(true));
    m_device = physicalDevice.createDeviceUnique(deviceCreateInfo.get<vk::DeviceCreateInfo>());
    m_computeQueue = m_device->getQueue(computeQueueFamilyIndex, 0);

    m_computeCommandPool = m_device->createCommandPoolUnique(vk::CommandPoolCreateInfo({ }, computeQueueFamilyIndex));

    auto vmaFunctions = vma::functionsFromDispatcher(m_device.getDispatch());
    m_allocator = vma::createAllocatorUnique(
        vma::AllocatorCreateInfo()
            .setInstance(*m_instance)
            .setPhysicalDevice(physicalDevice)
            .setDevice(*m_device)
            .setPVulkanFunctions(&vmaFunctions)
            .setFlags(vma::AllocatorCreateFlagBits::eBufferDeviceAddress));

    std::array<vk::DescriptorPoolSize, 5> descriptorPoolSizes = {
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageImage, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eUniformBuffer, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eCombinedImageSampler, g_maxDescriptorsPerType),
        vk::DescriptorPoolSize(vk::DescriptorType::eSampler, g_maxDescriptorsPerType),
    };
    m_descriptorPool = m_device->createDescriptorPoolUnique(
        vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, g_maxDescriptorSets, descriptorPoolSizes));
}

VulkanContext::~VulkanContext() {
    if (m_renderdocApi)
        m_renderdocApi->EndFrameCapture(NULL, NULL);
}

vk::UniqueDescriptorSet VulkanContext::allocateDescriptorSet(vk::DescriptorSetLayout layout) {
    return std::move(m_device->allocateDescriptorSetsUnique(vk::DescriptorSetAllocateInfo(*m_descriptorPool, layout)).front());
}

vk::CommandBuffer VulkanContext::allocateCommandBuffer() {
    return m_device->allocateCommandBuffers(vk::CommandBufferAllocateInfo(*m_computeCommandPool, vk::CommandBufferLevel::ePrimary, 1)).front();
}

void VulkanContext::submitCommandBuffer(vk::CommandBuffer commandBuffer, vk::Fence signalFence) {
    m_computeQueue.submit(vk::SubmitInfo(0, nullptr, nullptr, 1, &commandBuffer), signalFence);
}
