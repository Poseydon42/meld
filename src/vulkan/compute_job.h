#pragma once

#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <variant>

#include "vulkan/vulkan_context.h"

class ComputeJob {
public:
    using ResourceType = std::variant<vk::Buffer, vk::ImageView, std::vector<vk::ImageView>, vk::Sampler>;

    ComputeJob(VulkanContext& context, std::string_view shaderFile);

    void updateResources(std::unordered_map<std::string, ResourceType> resources);

    void update(std::string_view name, ResourceType value);

    void dispatch(
        vk::CommandBuffer commandBuffer, std::optional<std::span<uint8_t>> pushConstants,
        uint32_t threadCountX, uint32_t threadCountY, uint32_t threadCountZ,
        uint32_t baseX = 0, uint32_t baseY = 0, uint32_t baseZ = 0) const;

private:
    vk::Device m_device;

    vk::UniqueDescriptorSetLayout m_descriptorSetLayout;
    vk::UniqueDescriptorSet m_descriptorSet;
    std::unordered_map<std::string, vk::DescriptorSetLayoutBinding> m_resourceBindings;
    vk::PushConstantRange m_pushConstantRange;

    vk::UniquePipeline m_pipeline;
    vk::UniquePipelineLayout m_pipelineLayout;

    uint32_t m_groupSizeX = 1, m_groupSizeY = 1, m_groupSizeZ = 1;
};
