#define WIN32_LEAN_AND_MEAN
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#define VMA_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <glm/glm.hpp>
#include <iostream>
#include <random>
#include <renderdoc_app.h>
#include <stb_image_write.h>
#include <vulkan-memory-allocator-hpp/vk_mem_alloc.hpp>
#include <vulkan/vulkan.hpp>
#include <windows.h>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

struct Camera {
    glm::vec3 position;
    glm::vec3 direction;
    glm::vec3 up;
    float verticalFov;
    float focalLength;
};

struct Scene {
    Camera camera;
    uint32_t backgroundMaterialIndex;
    uint32_t samplePerPixel;
    uint32_t maxBounces;
    uint32_t numPrimitives;
};

struct Primitive {
    glm::vec3 center;
    float radius;
    uint32_t materialIndex;
    uint32_t padding[3];
};

enum class MaterialType : uint32_t {
    Lambertian = 0,
    Metal = 1,
    Dielectric = 2,
};

struct Material {
    glm::vec3 albedo;
    glm::vec3 emission;
    float fuzziness;
    float refractionIndex;
    MaterialType type;
};

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
    void* pUserData) {
    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        std::cerr << "Validation layer: " << pCallbackData->pMessage << std::endl;
    return VK_FALSE;
}

constexpr auto g_VulkanVersion = VK_API_VERSION_1_3;
constexpr auto g_OutputImageFormat = vk::Format::eR8G8B8A8Unorm;
constexpr auto g_OutputImageExtent = vk::Extent3D(1920, 1080, 1);
constexpr auto g_MaxPrimitivesCount = 1024;
constexpr auto g_PrimitivesBufferSize = g_MaxPrimitivesCount * sizeof(Primitive);
constexpr auto g_MaxMaterialsCount = 1024;
constexpr auto g_MaterialsBufferSize = g_MaxMaterialsCount * sizeof(Material);
constexpr auto g_ShaderLocalGroupSize = 8;
constexpr auto g_SamplesPerPixel = 256;
constexpr auto g_MaxBounces = 8;

int main() {
    auto startTime = std::chrono::high_resolution_clock::now();

    RENDERDOC_API_1_1_2* renderdocApi = nullptr;
    if (HMODULE module = GetModuleHandleA("renderdoc.dll")) {
        pRENDERDOC_GetAPI renderdocGetAPI = (pRENDERDOC_GetAPI)GetProcAddress(module, "RENDERDOC_GetAPI");
        int ret = renderdocGetAPI(eRENDERDOC_API_Version_1_1_2, (void**)&renderdocApi);
        assert(ret == 1);
    }
    if (renderdocApi)
        renderdocApi->StartFrameCapture(NULL, NULL);

    VULKAN_HPP_DEFAULT_DISPATCHER.init(vkGetInstanceProcAddr);
    auto appInfo = vk::ApplicationInfo(
        "Raytracer",
        VK_MAKE_VERSION(0, 1, 0),
        "Raytracer Engine",
        VK_MAKE_VERSION(0, 1, 0),
        g_VulkanVersion);

    std::array<const char* const, 1> enabledInstanceLayers = {
        "VK_LAYER_KHRONOS_validation",
    };
    std::array<const char* const, 1> enabledInstanceExtensions = {
        VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
    };
    auto instance = vk::createInstanceUnique(vk::InstanceCreateInfo({ }, &appInfo, enabledInstanceLayers, enabledInstanceExtensions));
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);

    auto debugMessenger = instance->createDebugUtilsMessengerEXTUnique(vk::DebugUtilsMessengerCreateInfoEXT(
        { }, vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning | vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
        vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral | vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance | vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
        debugCallback));

    auto physicalDevices = instance->enumeratePhysicalDevices();
    size_t selectedDeviceIndex = 0;
    for (size_t idx = 0; idx < physicalDevices.size(); ++idx) {
        auto deviceProperties = physicalDevices[idx].getProperties();
        if (deviceProperties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
            selectedDeviceIndex = idx;
            break;
        }
    }

    uint32_t computeQueueFamilyIndex = -1;
    auto queueFamilyProperties = physicalDevices[selectedDeviceIndex].getQueueFamilyProperties();
    for (size_t idx = 0; idx < queueFamilyProperties.size(); ++idx) {
        if (queueFamilyProperties[idx].queueFlags & vk::QueueFlagBits::eCompute) {
            computeQueueFamilyIndex = static_cast<uint32_t>(idx);
            break;
        }
    }
    auto queuePriority = 1.0f;
    auto queueCreateInfo = vk::DeviceQueueCreateInfo({ }, computeQueueFamilyIndex, 1, &queuePriority);

    auto physicalDevice = physicalDevices[selectedDeviceIndex];
    vk::StructureChain<vk::DeviceCreateInfo, vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features> deviceCreateInfo(
        vk::DeviceCreateInfo()
            .setQueueCreateInfos(queueCreateInfo),
        vk::PhysicalDeviceVulkan12Features()
            .setDescriptorIndexing(true)
            .setBufferDeviceAddress(true)
            .setScalarBlockLayout(true),
        vk::PhysicalDeviceVulkan13Features()
            .setSynchronization2(true));
    auto device = physicalDevice.createDeviceUnique(deviceCreateInfo.get<vk::DeviceCreateInfo>());
    auto queue = device->getQueue(computeQueueFamilyIndex, 0);

    // What I need:
    //  - 1. Command buffer
    //  - 2. Data buffer + output image
    //  - 3. Descriptors
    //  - 4. Shader
    //  - 5. Pipeline layout + pipeline
    //  - 6. Record command buffer
    //  - 7. Submit command buffer
    //  - 8. Download image and save to file
    auto commandPool = device->createCommandPoolUnique(vk::CommandPoolCreateInfo({ }, computeQueueFamilyIndex));
    auto commandBuffer = device->allocateCommandBuffers(vk::CommandBufferAllocateInfo(*commandPool, vk::CommandBufferLevel::ePrimary, 1))[0];

    auto vmaFunctions = vma::functionsFromDispatcher(device.getDispatch());
    auto allocator = vma::createAllocatorUnique(
        vma::AllocatorCreateInfo()
            .setInstance(*instance)
            .setPhysicalDevice(physicalDevice)
            .setDevice(*device)
            .setPVulkanFunctions(&vmaFunctions));

    auto outputImage = allocator->createImageUnique(
        vk::ImageCreateInfo(
            { }, vk::ImageType::e2D, g_OutputImageFormat,
            g_OutputImageExtent, 1, 1,
            vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
    auto outputImageView = device->createImageViewUnique(vk::ImageViewCreateInfo({ }, *outputImage.first, vk::ImageViewType::e2D, g_OutputImageFormat, { }, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
    auto stagingBuffer = allocator->createBufferUnique(
        vk::BufferCreateInfo(
            { }, g_OutputImageExtent.width * g_OutputImageExtent.height * 4, vk::BufferUsageFlagBits::eTransferDst),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuToCpu));

    auto sceneBuffer = allocator->createBufferUnique(
        vk::BufferCreateInfo({ }, sizeof(Scene), vk::BufferUsageFlagBits::eUniformBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto primitivesBuffer = allocator->createBufferUnique(
        vk::BufferCreateInfo({ }, g_PrimitivesBufferSize, vk::BufferUsageFlagBits::eStorageBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto materialsBuffer = allocator->createBufferUnique(
        vk::BufferCreateInfo({ }, g_MaterialsBufferSize, vk::BufferUsageFlagBits::eStorageBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto* scene = static_cast<Scene*>(allocator->mapMemory(*sceneBuffer.second));
    scene->camera = {
        .position = glm::vec3(18.0f, 9.0f, 18.0f),
        .direction = -glm::vec3(18.0f, 9.0f, 18.0f),
        .up = glm::vec3(0.0f, 1.0f, 0.0f),
        .verticalFov = 75.0f,
        .focalLength = 1.0f,
    };
    scene->numPrimitives = 1 + 7 * 7;
    scene->maxBounces = g_MaxBounces;
    scene->samplePerPixel = g_SamplesPerPixel;
    scene->backgroundMaterialIndex = g_MaxMaterialsCount - 1;
    allocator->unmapMemory(*sceneBuffer.second);

    std::mt19937 rng(std::random_device { }());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    auto* primitives = static_cast<Primitive*>(allocator->mapMemory(*primitivesBuffer.second));
    *primitives++ = {
        .center = glm::vec3(0.0f, -1000.5f, 0.0f),
        .radius = 1000.0f,
        .materialIndex = 0,
    };
    uint32_t idx = 1;
    for (int x = -3; x <= 3; x++) {
        for (int z = -3; z <= 3; z++) {
            float radius = dist(rng) * 1.5f + 0.3f; // [0.3, 1.8]
            float centerX = 4.0f * x + (2.0f * dist(rng) - 1.0f) * 0.8f;
            float centerZ = 4.0f * z + (2.0f * dist(rng) - 1.0f) * 0.8f;
            float centerY = radius + 1.5 * dist(rng);
            *primitives++ = {
                .center = glm::vec3(centerX, centerY, centerZ),
                .radius = radius,
                .materialIndex = idx++,
            };
        }
    }
    allocator->unmapMemory(*primitivesBuffer.second);

    auto* materials = static_cast<Material*>(allocator->mapMemory(*materialsBuffer.second));
    materials[g_MaxMaterialsCount - 1] = {
        .albedo = glm::vec3(0.0f),
        .emission = glm::vec3(0.5f, 0.7f, 1.0f),
        .type = MaterialType::Lambertian,
    };
    *materials++ = {
        .albedo = glm::vec3(0.8f, 0.8f, 0.0f),
        .emission = glm::vec3(0.0f),
        .type = MaterialType::Lambertian,
    };
    for (int x = -4; x <= 4; x++) {
        for (int y = -4; y <= 4; y++) {
            float type = dist(rng);
            glm::vec3 color = glm::vec3(dist(rng), dist(rng), dist(rng));
            color *= color;
            if (type < 0.7f) {
                *materials++ = {
                    .albedo = color,
                    .emission = glm::vec3(0.0f),
                    .type = MaterialType::Lambertian,
                };
            } else if (type < 0.9f) {
                *materials++ = {
                    .albedo = color,
                    .emission = glm::vec3(0.0f),
                    .fuzziness = dist(rng) * 0.3f,
                    .type = MaterialType::Metal,
                };
            } else {
                *materials++ = {
                    .albedo = glm::vec3(1.0f),
                    .emission = glm::vec3(0.0f),
                    .refractionIndex = 1.5f,
                    .type = MaterialType::Dielectric,
                };
            }
        }
    }
    allocator->unmapMemory(*materialsBuffer.second);

    std::array<vk::DescriptorSetLayoutBinding, 4> descriptorSetLayoutBindings = {
        vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eCompute),
        vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eCompute),
        vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
        vk::DescriptorSetLayoutBinding(3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
    };
    auto descriptorSetLayout = device->createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({ }, descriptorSetLayoutBindings));
    auto descriptorSetLayoutObject = descriptorSetLayout.get();
    std::array<vk::DescriptorPoolSize, 3> descriptorPoolSizes = {
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageImage, 1024),
        vk::DescriptorPoolSize(vk::DescriptorType::eUniformBuffer, 1024),
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, 1024),
    };
    auto descriptorPool = device->createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo({ }, 1, descriptorPoolSizes));
    auto descriptorSet = device->allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*descriptorPool, 1, &descriptorSetLayoutObject)).front();
    auto outputImageWriteInfo = vk::DescriptorImageInfo({ }, *outputImageView, vk::ImageLayout::eGeneral);
    auto sceneBufferWriteInfo = vk::DescriptorBufferInfo(*sceneBuffer.first, 0, sizeof(Scene));
    auto primitivesBufferWriteInfo = vk::DescriptorBufferInfo(*primitivesBuffer.first, 0, g_PrimitivesBufferSize);
    auto materialsBufferWriteInfo = vk::DescriptorBufferInfo(*materialsBuffer.first, 0, g_MaterialsBufferSize);
    std::array<vk::WriteDescriptorSet, 4> writeDescriptorSets = {
        vk::WriteDescriptorSet(descriptorSet, 0, 0, 1, vk::DescriptorType::eStorageImage, &outputImageWriteInfo),
        vk::WriteDescriptorSet(descriptorSet, 1, 0, 1, vk::DescriptorType::eUniformBuffer, nullptr, &sceneBufferWriteInfo),
        vk::WriteDescriptorSet(descriptorSet, 2, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &primitivesBufferWriteInfo),
        vk::WriteDescriptorSet(descriptorSet, 3, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &materialsBufferWriteInfo),
    };
    device->updateDescriptorSets(writeDescriptorSets, nullptr);

    auto shaderFile = std::ifstream("./shaders/main.spv", std::ios::binary);
    shaderFile.seekg(0, std::ios_base::end);
    auto shaderSize = static_cast<size_t>(shaderFile.tellg());
    shaderFile.seekg(0, std::ios_base::beg);
    std::vector<uint32_t> shaderCode(shaderSize / sizeof(uint32_t));
    shaderFile.read(reinterpret_cast<char*>(shaderCode.data()), shaderSize);
    auto shader = device->createShaderModuleUnique(vk::ShaderModuleCreateInfo({ }, shaderSize, shaderCode.data()));

    auto pipelineLayout = device->createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo({ }, 1, &descriptorSetLayoutObject));
    auto pipeline = std::move(device->createComputePipelinesUnique(
                                        nullptr,
                                        vk::ComputePipelineCreateInfo(
                                            { }, vk::PipelineShaderStageCreateInfo({ }, vk::ShaderStageFlagBits::eCompute, *shader, "main"),
                                            *pipelineLayout))
            .value.front());

    commandBuffer.begin(vk::CommandBufferBeginInfo());
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout, 0, descriptorSet, nullptr);
    commandBuffer.pipelineBarrier(
        vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eComputeShader,
        { }, nullptr, nullptr,
        vk::ImageMemoryBarrier(
            { }, vk::AccessFlagBits::eShaderWrite,
            vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
            { }, { }, *outputImage.first,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
    commandBuffer.dispatch(
        (g_OutputImageExtent.width + g_ShaderLocalGroupSize - 1) / g_ShaderLocalGroupSize,
        (g_OutputImageExtent.height + g_ShaderLocalGroupSize - 1) / g_ShaderLocalGroupSize,
        g_SamplesPerPixel);
    commandBuffer.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer,
        { }, nullptr, nullptr,
        vk::ImageMemoryBarrier(
            vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eTransferRead,
            vk::ImageLayout::eGeneral, vk::ImageLayout::eTransferSrcOptimal,
            { }, { }, *outputImage.first,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
    commandBuffer.copyImageToBuffer(
        *outputImage.first, vk::ImageLayout::eTransferSrcOptimal,
        *stagingBuffer.first, vk::BufferImageCopy(0, 0, 0, vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1), vk::Offset3D(0, 0, 0), g_OutputImageExtent));
    commandBuffer.end();

    queue.submit(vk::SubmitInfo(nullptr, nullptr, commandBuffer, nullptr));
    device->waitIdle();

    auto* imageData = allocator->mapMemory(*stagingBuffer.second);
    stbi_write_png("output.png", g_OutputImageExtent.width, g_OutputImageExtent.height, 4, imageData, 4 * g_OutputImageExtent.width);
    allocator->unmapMemory(*stagingBuffer.second);

    if (renderdocApi)
        renderdocApi->EndFrameCapture(NULL, NULL);

    auto endTime = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
    std::cout << "Rendering took " << (duration / 1000.0f) << " seconds." << std::endl;
    return 0;
}
