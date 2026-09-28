#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <glm/glm.hpp>
#include <iostream>
#include <random>
#include <stb_image_write.h>

#include "vulkan/vulkan_context.h"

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

constexpr auto g_OutputImageFormat = vk::Format::eR8G8B8A8Unorm;
constexpr auto g_OutputImageExtent = vk::Extent3D(1920, 1080, 1);
constexpr auto g_MaxPrimitivesCount = 1024;
constexpr auto g_PrimitivesBufferSize = g_MaxPrimitivesCount * sizeof(Primitive);
constexpr auto g_MaxMaterialsCount = 1024;
constexpr auto g_MaterialsBufferSize = g_MaxMaterialsCount * sizeof(Material);
constexpr auto g_ShaderLocalGroupSize = 8;
constexpr auto g_SamplesPerPixel = 128;
constexpr auto g_MaxBounces = 16;

int main() {
    auto startTime = std::chrono::high_resolution_clock::now();

    auto vulkanContext = VulkanContext(true);
    auto device = vulkanContext.getDevice();
    auto allocator = vulkanContext.getAllocator();

    auto outputImage = allocator.createImageUnique(
        vk::ImageCreateInfo(
            { }, vk::ImageType::e2D, g_OutputImageFormat,
            g_OutputImageExtent, 1, 1,
            vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuOnly));
    auto outputImageView = device.createImageViewUnique(vk::ImageViewCreateInfo({ }, *outputImage.first, vk::ImageViewType::e2D, g_OutputImageFormat, { }, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)));
    auto stagingBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo(
            { }, g_OutputImageExtent.width * g_OutputImageExtent.height * 4, vk::BufferUsageFlagBits::eTransferDst),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eGpuToCpu));

    auto sceneBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, sizeof(Scene), vk::BufferUsageFlagBits::eUniformBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto primitivesBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, g_PrimitivesBufferSize, vk::BufferUsageFlagBits::eStorageBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto materialsBuffer = allocator.createBufferUnique(
        vk::BufferCreateInfo({ }, g_MaterialsBufferSize, vk::BufferUsageFlagBits::eStorageBuffer),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    auto* scene = static_cast<Scene*>(allocator.mapMemory(*sceneBuffer.second));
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
    allocator.unmapMemory(*sceneBuffer.second);

    std::mt19937 rng(std::random_device { }());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    auto* primitives = static_cast<Primitive*>(allocator.mapMemory(*primitivesBuffer.second));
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
    allocator.unmapMemory(*primitivesBuffer.second);

    auto* materials = static_cast<Material*>(allocator.mapMemory(*materialsBuffer.second));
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
    allocator.unmapMemory(*materialsBuffer.second);

    std::array<vk::DescriptorSetLayoutBinding, 4> descriptorSetLayoutBindings = {
        vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eCompute),
        vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eCompute),
        vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
        vk::DescriptorSetLayoutBinding(3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
    };
    auto descriptorSetLayout = device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({ }, descriptorSetLayoutBindings));
    auto descriptorSetLayoutObject = descriptorSetLayout.get();
    std::array<vk::DescriptorPoolSize, 3> descriptorPoolSizes = {
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageImage, 1024),
        vk::DescriptorPoolSize(vk::DescriptorType::eUniformBuffer, 1024),
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, 1024),
    };
    auto descriptorPool = device.createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo({ }, 1, descriptorPoolSizes));
    auto descriptorSet = device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*descriptorPool, 1, &descriptorSetLayoutObject)).front();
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
    device.updateDescriptorSets(writeDescriptorSets, nullptr);

    auto shaderFile = std::ifstream("./shaders/main.spv", std::ios::binary);
    shaderFile.seekg(0, std::ios_base::end);
    auto shaderSize = static_cast<size_t>(shaderFile.tellg());
    shaderFile.seekg(0, std::ios_base::beg);
    std::vector<uint32_t> shaderCode(shaderSize / sizeof(uint32_t));
    shaderFile.read(reinterpret_cast<char*>(shaderCode.data()), shaderSize);
    auto shader = device.createShaderModuleUnique(vk::ShaderModuleCreateInfo({ }, shaderSize, shaderCode.data()));

    auto pipelineLayout = device.createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo({ }, 1, &descriptorSetLayoutObject));
    auto pipeline = std::move(device.createComputePipelinesUnique(
                                                           nullptr,
                                                           vk::ComputePipelineCreateInfo(
                                                               { }, vk::PipelineShaderStageCreateInfo({ }, vk::ShaderStageFlagBits::eCompute, *shader, "main"),
                                                               *pipelineLayout))
            .value.front());

    auto commandBuffer = vulkanContext.allocateCommandBuffer();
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

    auto waitFence = device.createFenceUnique(vk::FenceCreateInfo());
    vulkanContext.submitCommandBuffer(commandBuffer, *waitFence);
    vk::resultCheck(device.waitForFences(*waitFence, true, std::numeric_limits<uint64_t>::max()), "Wait for fence failed");

    auto* imageData = allocator.mapMemory(*stagingBuffer.second);
    stbi_write_png("output.png", g_OutputImageExtent.width, g_OutputImageExtent.height, 4, imageData, 4 * g_OutputImageExtent.width);
    allocator.unmapMemory(*stagingBuffer.second);

    auto endTime = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
    std::cout << "Rendering took " << (duration / 1000.0f) << " seconds." << std::endl;
    return 0;
}
