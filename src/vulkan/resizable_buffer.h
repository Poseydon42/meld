#pragma once

#include <vulkan/vulkan.hpp>
#include <vulkan-memory-allocator-hpp/vk_mem_alloc.hpp>

class VulkanContext;

class ResizableBuffer {
public:
    ResizableBuffer(VulkanContext& context, vk::DeviceSize initialSize, vk::BufferUsageFlags usage);

    void uploadData(const void* data, size_t size);

    vk::Buffer get() const { return *m_buffer.first; }

private:
    VulkanContext& m_context;
    vk::BufferUsageFlags m_usage;
    
    std::pair<vma::UniqueBuffer, vma::UniqueAllocation> m_buffer;
    vk::DeviceSize m_currentSize = 0;

    void ensureSize(vk::DeviceSize newSize);
};
