#include "resizable_buffer.h"

#include "vulkan/vulkan_context.h"

ResizableBuffer::ResizableBuffer(VulkanContext& context, vk::DeviceSize initialSize, vk::BufferUsageFlags usage)
    : m_context(context)
    , m_usage(usage)
    , m_buffer(nullptr, nullptr) {
    ensureSize(initialSize);
}

void ResizableBuffer::uploadData(const void* data, size_t size) {
    if (size == 0)
        return;

    ensureSize(size);

    auto allocator = m_context.getAllocator();
    auto* mappedMemory = allocator.mapMemory(*m_buffer.second);
    std::memcpy(mappedMemory, data, size);
    allocator.unmapMemory(*m_buffer.second);
}

void ResizableBuffer::ensureSize(vk::DeviceSize newSize) {
    if (newSize <= m_currentSize)
        return;

    m_buffer = m_context.getAllocator().createBufferUnique(
        vk::BufferCreateInfo({ }, newSize, m_usage),
        vma::AllocationCreateInfo({ }, vma::MemoryUsage::eCpuToGpu));
    m_currentSize = newSize;
}
