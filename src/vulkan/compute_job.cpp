#include "compute_job.h"

#include <cassert>
#include <print>
#include <ranges>
#include <spirv_reflect.h>
#include <vector>

#include "filesystem.h"
#include "vulkan/vulkan_context.h"

static std::unordered_map<std::string, vk::DescriptorSetLayoutBinding> extractBindings(const SpvReflectShaderModule& module) {
    uint32_t descriptorBindingCount = 0;
    auto result = spvReflectEnumerateDescriptorBindings(&module, &descriptorBindingCount, nullptr);
    assert(result == SPV_REFLECT_RESULT_SUCCESS);
    std::vector<SpvReflectDescriptorBinding*> descriptorBindings(descriptorBindingCount);
    result = spvReflectEnumerateDescriptorBindings(&module, &descriptorBindingCount, descriptorBindings.data());
    assert(result == SPV_REFLECT_RESULT_SUCCESS);

    std::unordered_map<std::string, vk::DescriptorSetLayoutBinding> bindings;
    for (const auto* binding : descriptorBindings) {
        bindings[binding->name] = vk::DescriptorSetLayoutBinding(
            binding->binding,
            static_cast<vk::DescriptorType>(binding->descriptor_type),
            binding->count,
            static_cast<vk::ShaderStageFlagBits>(module.shader_stage),
            nullptr);
    }
    return bindings;
}

static vk::PushConstantRange extractPushConstantRange(const SpvReflectShaderModule& module) {
    uint32_t pushConstantBlockCount = 0;
    auto result = spvReflectEnumeratePushConstantBlocks(&module, &pushConstantBlockCount, nullptr);
    assert(result == SPV_REFLECT_RESULT_SUCCESS);
    std::vector<SpvReflectBlockVariable*> pushConstantBlocks(pushConstantBlockCount);
    result = spvReflectEnumeratePushConstantBlocks(&module, &pushConstantBlockCount, pushConstantBlocks.data());
    assert(result == SPV_REFLECT_RESULT_SUCCESS);

    assert(pushConstantBlockCount <= 1 && "More than one push constant block is not supported");
    if (pushConstantBlockCount == 0)
        return { };

    const auto& block = pushConstantBlocks[0];
    return vk::PushConstantRange(vk::ShaderStageFlagBits::eCompute, block->offset, block->size);
}

static void extractGroupSize(const SpvReflectShaderModule& module, uint32_t& groupSizeX, uint32_t& groupSizeY, uint32_t& groupSizeZ) {
    const auto& entryPoint = module.entry_points[0];
    groupSizeX = entryPoint.local_size.x;
    groupSizeY = entryPoint.local_size.y;
    groupSizeZ = entryPoint.local_size.z;
}

ComputeJob::ComputeJob(VulkanContext& context, std::string_view shaderFile)
    : m_device(context.getDevice()) {

    auto shaderCode = fs::readFile(shaderFile);
    SpvReflectShaderModule spvShaderModule;
    auto result = spvReflectCreateShaderModule(shaderCode.size(), shaderCode.data(), &spvShaderModule);
    assert(result == SPV_REFLECT_RESULT_SUCCESS);
    extractGroupSize(spvShaderModule, m_groupSizeX, m_groupSizeY, m_groupSizeZ);
    m_resourceBindings = extractBindings(spvShaderModule);
    m_pushConstantRange = extractPushConstantRange(spvShaderModule);
    spvReflectDestroyShaderModule(&spvShaderModule);

    auto vulkanBindings = m_resourceBindings | std::views::transform([](const auto& pair) { return pair.second; }) | std::ranges::to<std::vector<vk::DescriptorSetLayoutBinding>>();
    m_descriptorSetLayout = m_device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({ }, vulkanBindings));
    m_descriptorSet = context.allocateDescriptorSet(*m_descriptorSetLayout);

    auto shaderModule = m_device.createShaderModuleUnique(vk::ShaderModuleCreateInfo({ }, shaderCode.size(), reinterpret_cast<const uint32_t*>(shaderCode.data())));
    auto vkDescriptorSetLayout = *m_descriptorSetLayout;
    auto pipelineLayoutCreateInfo = vk::PipelineLayoutCreateInfo({ }, vkDescriptorSetLayout);
    if (m_pushConstantRange.size > 0)
        pipelineLayoutCreateInfo.setPushConstantRanges(m_pushConstantRange);
    m_pipelineLayout = m_device.createPipelineLayoutUnique(pipelineLayoutCreateInfo);

    m_pipeline = std::move(m_device.createComputePipelinesUnique(
                                       { }, vk::ComputePipelineCreateInfo(vk::PipelineCreateFlagBits::eDispatchBase, vk::PipelineShaderStageCreateInfo({ }, vk::ShaderStageFlagBits::eCompute, *shaderModule, "main"), *m_pipelineLayout))
            .value.front());

    context.setObjectName(*m_descriptorSetLayout, std::format("DescriptorSetLayout(ComputeJob {})", shaderFile));
    context.setObjectName(*m_descriptorSet, std::format("DescriptorSet(ComputeJob {})", shaderFile));
    context.setObjectName(*m_pipeline, std::format("Pipeline(ComputeJob {})", shaderFile));
    context.setObjectName(*m_pipelineLayout, std::format("PipelineLayout(ComputeJob {})", shaderFile));
}

void ComputeJob::updateResources(std::unordered_map<std::string, ResourceType> resources) {
    std::vector<vk::WriteDescriptorSet> writeDescriptorSets;
    std::vector<vk::DescriptorBufferInfo> bufferInfos;
    std::vector<vk::DescriptorImageInfo> imageInfos;

    // We need pointer stability into both these vectors, so we reserve the space upfront to avoid reallocations.
    size_t bufferCount = 0;
    size_t imageCount = 0;
    for (const auto& [name, resource] : resources) {
        if (!m_resourceBindings.contains(name))
            continue;

        const auto& binding = m_resourceBindings[name];
        if (binding.descriptorType == vk::DescriptorType::eStorageBuffer || binding.descriptorType == vk::DescriptorType::eUniformBuffer)
            bufferCount += binding.descriptorCount;
        else if (binding.descriptorType == vk::DescriptorType::eStorageImage
            || binding.descriptorType == vk::DescriptorType::eSampledImage
            || binding.descriptorType == vk::DescriptorType::eSampler)
            imageCount += binding.descriptorCount;
        else
            assert(false && "Unsupported descriptor type");
    }
    bufferInfos.reserve(bufferCount);
    imageInfos.reserve(imageCount);

    for (const auto& [name, resource] : resources) {
        if (!m_resourceBindings.contains(name)) {
            std::println("Warning: resource '{}' not found in compute job descriptor set layout. Skipping.", name);
            continue;
        }
        uint32_t binding = m_resourceBindings[name].binding;

        vk::WriteDescriptorSet writeDescriptorSet;
        writeDescriptorSet.dstSet = *m_descriptorSet;
        writeDescriptorSet.dstBinding = binding;
        writeDescriptorSet.descriptorCount = m_resourceBindings[name].descriptorCount;
        writeDescriptorSet.descriptorType = m_resourceBindings[name].descriptorType;

        if (std::holds_alternative<vk::Buffer>(resource)) {
            vk::Buffer buffer = std::get<vk::Buffer>(resource);
            vk::DescriptorBufferInfo bufferInfo(buffer, 0, VK_WHOLE_SIZE);
            bufferInfos.push_back(bufferInfo);
            writeDescriptorSet.pBufferInfo = &bufferInfos.back();
        } else if (std::holds_alternative<vk::ImageView>(resource)) {
            vk::ImageView imageView = std::get<vk::ImageView>(resource);
            vk::DescriptorImageInfo imageInfo({ }, imageView, vk::ImageLayout::eGeneral);
            imageInfos.push_back(imageInfo);
            writeDescriptorSet.pImageInfo = &imageInfos.back();
        } else if (std::holds_alternative<std::vector<vk::ImageView>>(resource)) {
            const auto& imageViews = std::get<std::vector<vk::ImageView>>(resource);
            for (size_t index = 0; index < imageViews.size(); index++) {
                vk::DescriptorImageInfo imageInfo({ }, imageViews[index], vk::ImageLayout::eGeneral);
                imageInfos.push_back(imageInfo);
            }
            writeDescriptorSet.pImageInfo = &imageInfos[imageInfos.size() - imageViews.size()];
        } else if (std::holds_alternative<vk::Sampler>(resource)) {
            vk::Sampler sampler = std::get<vk::Sampler>(resource);
            vk::DescriptorImageInfo samplerInfo(sampler, { }, { });
            imageInfos.push_back(samplerInfo);
            writeDescriptorSet.pImageInfo = &imageInfos.back();
        } else {
            std::println("Warning: resource '{}' has unsupported type. Skipping.", name);
            continue;
        }

        writeDescriptorSets.push_back(writeDescriptorSet);
    }
    m_device.updateDescriptorSets(writeDescriptorSets, nullptr);
}

void ComputeJob::update(std::string_view name, ResourceType value) {
    updateResources({ { std::string(name), value } });
}

void ComputeJob::dispatch(
    vk::CommandBuffer commandBuffer, std::optional<std::span<uint8_t>> pushConstants,
    uint32_t threadCountX, uint32_t threadCountY, uint32_t threadCountZ,
    uint32_t baseX, uint32_t baseY, uint32_t baseZ) const {
    uint32_t groupCountX = (threadCountX + m_groupSizeX - 1) / m_groupSizeX;
    uint32_t groupCountY = (threadCountY + m_groupSizeY - 1) / m_groupSizeY;
    uint32_t groupCountZ = (threadCountZ + m_groupSizeZ - 1) / m_groupSizeZ;

    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *m_pipeline);
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *m_pipelineLayout, 0, *m_descriptorSet, nullptr);

    if (pushConstants.has_value()) {
        commandBuffer.pushConstants(
            *m_pipelineLayout, vk::ShaderStageFlagBits::eCompute,
            m_pushConstantRange.offset, m_pushConstantRange.size, pushConstants.value().data());
    }

    commandBuffer.dispatchBase(baseX, baseY, baseZ, groupCountX, groupCountY, groupCountZ);
}
