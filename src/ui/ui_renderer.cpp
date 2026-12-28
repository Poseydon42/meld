#include "ui_renderer.h"

#include <chrono>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <print>
#include <thread>
#include <vulkan/vulkan_to_string.hpp>

void ImGuiCheckResultCallback(VkResult result) {
    if (result != VK_SUCCESS) {
        std::println("Vulkan error within ImGui: {}", vk::to_string(static_cast<vk::Result>(result)));
    }
}

UIRenderer::UIRenderer(Window& window, VulkanContext& context, Renderer& renderer)
    : m_window(window)
    , m_context(context)
    , m_renderer(renderer) {
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.ConfigFlags |= (ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable);

    ImGui_ImplGlfw_InitForVulkan(window.getGLFWWindow(), true);

    auto colorAttachmentFormat = static_cast<VkFormat>(window.swapchainImageFormat());
    ImGui_ImplVulkan_InitInfo vulkanInitInfo = {
        .ApiVersion = context.vulkanVersion(),
        .Instance = context.getInstance(),
        .PhysicalDevice = context.getPhysicalDevice(),
        .Device = context.getDevice(),
        .QueueFamily = context.getQueueFamilyIndex(VulkanContext::CommandBufferQueue::Graphics),
        .Queue = context.getQueue(VulkanContext::CommandBufferQueue::Graphics),
        .DescriptorPool = VK_NULL_HANDLE, // NOTE: setting DescriptorPoolSize > 0 will make ImGUI create its own descriptor set pool
        .DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLER_POOL_SIZE + IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE,

        .MinImageCount = 3,
        .ImageCount = 3,

        .PipelineCache = VK_NULL_HANDLE,
        .PipelineInfoMain = {
            .RenderPass = VK_NULL_HANDLE,
            .Subpass = 0,
            .MSAASamples = VK_SAMPLE_COUNT_1_BIT,
            .PipelineRenderingCreateInfo = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                .colorAttachmentCount = 1,
                .pColorAttachmentFormats = &colorAttachmentFormat,
            } },

        .UseDynamicRendering = true,

        .Allocator = nullptr,
        .CheckVkResultFn = ImGuiCheckResultCallback,
        .MinAllocationSize = 1024 * 1024,
    };

    ImGui_ImplVulkan_Init(&vulkanInitInfo);
}

UIRenderer::~UIRenderer() {
    m_context.getQueue(VulkanContext::CommandBufferQueue::Graphics).waitIdle();

    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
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

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    ImGui::ShowDemoWindow();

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

    auto imageToColorAttachmentBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
        vk::PipelineStageFlagBits2::eColorAttachmentOutput, vk::AccessFlagBits2::eColorAttachmentWrite,
        vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eColorAttachmentOptimal,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, swapchainImage,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({ }, { }, { }, imageToColorAttachmentBarrier));

    auto colorAttachment = vk::RenderingAttachmentInfo(
        swapchainImageView, vk::ImageLayout::eColorAttachmentOptimal, vk::ResolveModeFlagBits::eNone,
        { }, { }, vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eStore, { });
    auto renderingInfo = vk::RenderingInfo(
        { }, vk::Rect2D({ 0, 0 }, swapchainImageExtent), 1, 0,
        colorAttachment, nullptr, nullptr);
    commandBuffer.beginRendering(renderingInfo);

    ImGui::EndFrame();
    ImGui::Render();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), commandBuffer);

    commandBuffer.endRendering();

    auto imageToPresentSrcBarrier = vk::ImageMemoryBarrier2(
        vk::PipelineStageFlagBits2::eColorAttachmentOutput, vk::AccessFlagBits2::eColorAttachmentWrite,
        vk::PipelineStageFlagBits2::eBottomOfPipe, { },
        vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::ePresentSrcKHR,
        vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, swapchainImage,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    commandBuffer.pipelineBarrier2(vk::DependencyInfo({}, {}, {}, imageToPresentSrcBarrier));
}
