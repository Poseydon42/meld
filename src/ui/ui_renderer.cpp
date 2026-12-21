#include "ui_renderer.h"

#include <chrono>
#include <thread>

UIRenderer::UIRenderer(Window& window, VulkanContext& context, Renderer& renderer)
    : m_window(window)
    , m_context(context)
    , m_renderer(renderer) {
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

        renderUI(commandBuffer, swapchainImage.value()->image, swapchainImage.value()->extent, *swapchainImage.value()->imageView);

        commandBuffer.end();
        auto queue = m_context.getQueue(VulkanContext::CommandBufferQueue::Graphics);
        auto submitInfo = vk::CommandBufferSubmitInfo(commandBuffer);
        auto signalSemaphoreInfo = vk::SemaphoreSubmitInfo(*swapchainImage.value()->renderFinishedSemaphore);
        queue.submit2(vk::SubmitInfo2({ }, { }, submitInfo, signalSemaphoreInfo));

        m_window.endFrame();
    } while (!m_window.shouldClose());
}

void UIRenderer::renderUI(
    vk::CommandBuffer commandBuffer, vk::Image swapchainImage,
    vk::Extent2D swapchainImageExtent, vk::ImageView swapchainImageView) {
    auto renderedImage = m_renderer.getMostUpToDateImage();

    auto swapchainImageToTransferDst = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eBottomOfPipe, vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, swapchainImage,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    std::vector barriersBeforeBlit = { swapchainImageToTransferDst };

    if (renderedImage.has_value()) {
        // NOTE: technically we can transfer the image into TRANSFER_SRC_OPTIMAL here, but that causes problems
        //       since these images stay permanently bound to a descriptor set that is used on the GPU, even if
        //       the specific image we've been given isn't used at this time. I couldn't find a way to make the
        //       validation layers shut up about this, so the workaround is to just keep everything in GENERAL.
        assert(renderedImage.value().layout == vk::ImageLayout::eGeneral);
        auto renderedImageBarrier = vk::ImageMemoryBarrier2(
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eMemoryWrite,
            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead,
            renderedImage.value().layout, renderedImage.value().layout,
            vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, renderedImage.value().image,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
        barriersBeforeBlit.push_back(renderedImageBarrier);
    }

    commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, barriersBeforeBlit));

    if (renderedImage.has_value()) {
        std::array srcOffsets = {
            vk::Offset3D(0, 0, 0),
            vk::Offset3D(renderedImage.value().width, renderedImage.value().height, 1)
        };
        std::array dstOffsets = {
            vk::Offset3D(0, 0, 0),
            vk::Offset3D(swapchainImageExtent.width, swapchainImageExtent.height, 1)
        };
        auto blit = vk::ImageBlit2(
            vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1), srcOffsets,
            vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1), dstOffsets);
        commandBuffer.blitImage2(vk::BlitImageInfo2(
            renderedImage.value().image, renderedImage.value().layout,
            swapchainImage, vk::ImageLayout::eTransferDstOptimal,
            blit, vk::Filter::eLinear));
    }

    auto imageToPresentBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::PipelineStageFlagBits2::eBottomOfPipe, { },
        vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::ePresentSrcKHR,
        { }, { }, swapchainImage, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, imageToPresentBarrier));
}
