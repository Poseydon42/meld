#include "ui_renderer.h"

#include <chrono>
#include <thread>

UIRenderer::UIRenderer(Window& window, VulkanContext& context)
    : m_window(window)
    , m_context(context) {
}

void UIRenderer::run() {
    do {
        m_window.pollEvents();

        auto swapchainImage = m_window.beginFrame();
        if (!swapchainImage) {
            using namespace std::chrono_literals;

            std::this_thread::sleep_for(2ms);
            continue;
        }

        auto commandBuffer = m_context.allocateCommandBuffer(VulkanContext::CommandBufferQueue::Graphics);
        commandBuffer.begin(vk::CommandBufferBeginInfo());

        renderUI(commandBuffer, swapchainImage.value()->image, *swapchainImage.value()->imageView);

        commandBuffer.end();
        auto queue = m_context.getQueue(VulkanContext::CommandBufferQueue::Graphics);
        auto submitInfo = vk::CommandBufferSubmitInfo(commandBuffer);
        auto signalSemaphoreInfo = vk::SemaphoreSubmitInfo(*swapchainImage.value()->renderFinishedSemaphore);
        queue.submit2(vk::SubmitInfo2({}, {}, submitInfo, signalSemaphoreInfo));

        m_window.endFrame();
    } while (!m_window.shouldClose());
}

void UIRenderer::renderUI(vk::CommandBuffer commandBuffer, vk::Image swapchainImage, vk::ImageView swapchainImageView) {
    auto imageToTransferDstBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eBottomOfPipe, vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
        { }, { }, swapchainImage, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, imageToTransferDstBarrier));

    commandBuffer.clearColorImage(
        swapchainImage, vk::ImageLayout::eTransferDstOptimal,
        vk::ClearColorValue(std::array<float, 4> { 1.0f, 0.5f, 0.0f, 1.0f }),
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));

    auto imageToPresentBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::PipelineStageFlagBits2::eBottomOfPipe, { },
        vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::ePresentSrcKHR,
        { }, { }, swapchainImage, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, imageToPresentBarrier));
}
