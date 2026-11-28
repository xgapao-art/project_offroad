#include "renderer/VulkanFrameExecutor.hpp"

#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanFrameSync.hpp"
#include "renderer/VulkanSwapchain.hpp"
#include "renderer/VulkanSwapchainImageViews.hpp"

#include <limits>

namespace offroad::renderer {

namespace {

FrameStatus classifyErrorResult(VkResult res) noexcept {
    return (res == VK_ERROR_DEVICE_LOST) ? FrameStatus::DeviceLost : FrameStatus::Error;
}

} // namespace

std::optional<VulkanFrameExecutor> VulkanFrameExecutor::create(
    VkDevice device,
    VkQueue graphicsQueue,
    VkQueue presentQueue,
    std::string& error,
    FrameExecutorOps ops
) {
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanFrameExecutor with a null VkDevice.";
        return std::nullopt;
    }

    if (graphicsQueue == VK_NULL_HANDLE || presentQueue == VK_NULL_HANDLE) {
        error = "Cannot create VulkanFrameExecutor with a null graphics or present VkQueue.";
        return std::nullopt;
    }

    if (!ops.acquire_next_image || !ops.begin_command_buffer ||
        !ops.end_command_buffer || !ops.cmd_pipeline_barrier ||
        !ops.cmd_begin_rendering || !ops.cmd_end_rendering ||
        !ops.queue_submit || !ops.queue_present) {
        error = "Cannot create VulkanFrameExecutor: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    error.clear();
    return VulkanFrameExecutor(device, graphicsQueue, presentQueue, ops);
}

std::optional<VulkanFrameExecutor> VulkanFrameExecutor::create(
    const VulkanDevice& device,
    std::string& error
) {
    return create(
        device.handle(),
        device.graphicsQueue(),
        device.presentQueue(),
        error
    );
}

VulkanFrameExecutor::VulkanFrameExecutor(
    VkDevice device,
    VkQueue graphicsQueue,
    VkQueue presentQueue,
    FrameExecutorOps ops
) noexcept
    : device_(device)
    , graphics_queue_(graphicsQueue)
    , present_queue_(presentQueue)
    , ops_(ops) {}

bool VulkanFrameExecutor::isSessionInvalidated() const noexcept {
    return session_invalidated_;
}

FrameStatus VulkanFrameExecutor::renderFrame(
    const VulkanSwapchain& swapchain,
    const VulkanSwapchainImageViews& imageViews,
    VulkanFrameSync& frameSync,
    VulkanCommandPool& commandPool,
    const VkClearColorValue& clearColor,
    std::string& error
) {
    return renderFrame(
        swapchain.handle(),
        swapchain.extent(),
        swapchain.images(),
        imageViews.views(),
        frameSync,
        commandPool,
        clearColor,
        error
    );
}

FrameStatus VulkanFrameExecutor::renderFrame(
    VkSwapchainKHR swapchain,
    VkExtent2D extent,
    const std::vector<VkImage>& images,
    const std::vector<VkImageView>& imageViews,
    VulkanFrameSync& frameSync,
    VulkanCommandPool& commandPool,
    const VkClearColorValue& clearColor,
    std::string& error
) {
    if (session_invalidated_) {
        error = "Cannot render frame: rendering session was invalidated after a fatal submission failure.";
        return FrameStatus::Error;
    }

    if (device_ == VK_NULL_HANDLE || graphics_queue_ == VK_NULL_HANDLE ||
        present_queue_ == VK_NULL_HANDLE) {
        error = "Cannot render frame: VulkanFrameExecutor is not initialized.";
        return FrameStatus::Error;
    }

    if (swapchain == VK_NULL_HANDLE || extent.width == 0 || extent.height == 0) {
        error = "Cannot render frame: invalid swapchain handle or zero extent.";
        return FrameStatus::Error;
    }

    if (images.empty() || images.size() != imageViews.size()) {
        error = "Cannot render frame: swapchain image and image view counts do not match.";
        return FrameStatus::Error;
    }

    if (frameSync.empty() || frameSync.swapchainImageCount() != images.size()) {
        error = "Cannot render frame: VulkanFrameSync swapchain image count mismatch.";
        return FrameStatus::Error;
    }

    if (commandPool.commandBufferCount() < frameSync.framesInFlight()) {
        error = "Cannot render frame: VulkanCommandPool has fewer command buffers than frames in flight.";
        return FrameStatus::Error;
    }

    const std::uint32_t frameIndex = frameSync.currentFrameIndex();

    const FenceWaitStatus frameWait = frameSync.waitForFrame(frameIndex, error);
    if (frameWait != FenceWaitStatus::Signaled) {
        if (frameWait == FenceWaitStatus::Timeout && error.empty()) {
            error = "Timed out waiting for frame fence.";
        }
        return FrameStatus::Error;
    }

    const VkSemaphore imageAvailableSemaphore = frameSync.imageAvailableSemaphores()[frameIndex];
    std::uint32_t imageIndex = 0;
    const VkResult acquireRes = ops_.acquire_next_image(
        device_,
        swapchain,
        std::numeric_limits<std::uint64_t>::max(),
        imageAvailableSemaphore,
        VK_NULL_HANDLE,
        &imageIndex
    );

    bool acquireSuboptimal = false;
    if (acquireRes == VK_ERROR_OUT_OF_DATE_KHR) {
        error.clear();
        return FrameStatus::SwapchainOutOfDate;
    }
    if (acquireRes == VK_SUBOPTIMAL_KHR) {
        acquireSuboptimal = true;
    } else if (acquireRes != VK_SUCCESS) {
        error = "vkAcquireNextImageKHR failed (VkResult " +
                std::to_string(static_cast<int>(acquireRes)) + ").";
        return classifyErrorResult(acquireRes);
    }

    if (imageIndex >= images.size()) {
        error = "vkAcquireNextImageKHR returned out-of-range imageIndex " +
                std::to_string(imageIndex) + ".";
        return FrameStatus::Error;
    }

    const FenceWaitStatus imageWait = frameSync.waitForImageInFlight(imageIndex, frameIndex, error);
    if (imageWait == FenceWaitStatus::Timeout || imageWait == FenceWaitStatus::Error) {
        if (imageWait == FenceWaitStatus::Timeout && error.empty()) {
            error = "Timed out waiting for image-in-flight fence.";
        }
        return FrameStatus::Error;
    }

    if (!commandPool.resetCommandBuffer(frameIndex, error)) {
        return FrameStatus::Error;
    }

    const VkCommandBuffer cmd = commandPool.commandBuffer(frameIndex);
    if (cmd == VK_NULL_HANDLE) {
        error = "Cannot record frame: command buffer is VK_NULL_HANDLE.";
        return FrameStatus::Error;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    const VkResult beginRes = ops_.begin_command_buffer(cmd, &beginInfo);
    if (beginRes != VK_SUCCESS) {
        error = "vkBeginCommandBuffer failed (VkResult " +
                std::to_string(static_cast<int>(beginRes)) + ").";
        return classifyErrorResult(beginRes);
    }

    VkImageMemoryBarrier toColorBarrier{};
    toColorBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toColorBarrier.srcAccessMask = 0;
    toColorBarrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toColorBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toColorBarrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toColorBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColorBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColorBarrier.image = images[imageIndex];
    toColorBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toColorBarrier.subresourceRange.baseMipLevel = 0;
    toColorBarrier.subresourceRange.levelCount = 1;
    toColorBarrier.subresourceRange.baseArrayLayer = 0;
    toColorBarrier.subresourceRange.layerCount = 1;

    ops_.cmd_pipeline_barrier(
        cmd,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toColorBarrier
    );

    VkRenderingAttachmentInfo colorAttachment{};
    colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAttachment.imageView = imageViews[imageIndex];
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.clearValue.color = clearColor;

    VkRenderingInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderingInfo.renderArea = VkRect2D{{0, 0}, extent};
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachments = &colorAttachment;

    ops_.cmd_begin_rendering(cmd, &renderingInfo);
    ops_.cmd_end_rendering(cmd);

    VkImageMemoryBarrier toPresentBarrier{};
    toPresentBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toPresentBarrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toPresentBarrier.dstAccessMask = 0;
    toPresentBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toPresentBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    toPresentBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toPresentBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toPresentBarrier.image = images[imageIndex];
    toPresentBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toPresentBarrier.subresourceRange.baseMipLevel = 0;
    toPresentBarrier.subresourceRange.levelCount = 1;
    toPresentBarrier.subresourceRange.baseArrayLayer = 0;
    toPresentBarrier.subresourceRange.layerCount = 1;

    ops_.cmd_pipeline_barrier(
        cmd,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toPresentBarrier
    );

    const VkResult endRes = ops_.end_command_buffer(cmd);
    if (endRes != VK_SUCCESS) {
        error = "vkEndCommandBuffer failed (VkResult " +
                std::to_string(static_cast<int>(endRes)) + ").";
        return classifyErrorResult(endRes);
    }

    if (!frameSync.resetFrameFence(frameIndex, error)) {
        return FrameStatus::Error;
    }

    const VkSemaphore renderFinishedSemaphore = frameSync.renderFinishedSemaphores()[imageIndex];
    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkFence frameFence = frameSync.inFlightFences()[frameIndex];

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.waitSemaphoreCount = 1;
    submitInfo.pWaitSemaphores = &imageAvailableSemaphore;
    submitInfo.pWaitDstStageMask = &waitStage;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;
    submitInfo.signalSemaphoreCount = 1;
    submitInfo.pSignalSemaphores = &renderFinishedSemaphore;

    const VkResult submitRes = ops_.queue_submit(graphics_queue_, 1, &submitInfo, frameFence);
    if (submitRes != VK_SUCCESS) {
        session_invalidated_ = true;
        error = "vkQueueSubmit failed after fence reset (VkResult " +
                std::to_string(static_cast<int>(submitRes)) + ").";
        return classifyErrorResult(submitRes);
    }

    if (!frameSync.markImageInFlight(imageIndex, frameIndex, error)) {
        session_invalidated_ = true;
        return FrameStatus::Error;
    }

    VkPresentInfoKHR presentInfo{};
    presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = &renderFinishedSemaphore;
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &swapchain;
    presentInfo.pImageIndices = &imageIndex;

    const VkResult presentRes = ops_.queue_present(present_queue_, &presentInfo);

    frameSync.advanceFrame();

    if (presentRes == VK_ERROR_DEVICE_LOST) {
        error = "vkQueuePresentKHR failed with VK_ERROR_DEVICE_LOST.";
        return FrameStatus::DeviceLost;
    }
    if (presentRes == VK_ERROR_OUT_OF_DATE_KHR) {
        error.clear();
        return FrameStatus::SwapchainOutOfDate;
    }
    if (presentRes != VK_SUCCESS && presentRes != VK_SUBOPTIMAL_KHR) {
        error = "vkQueuePresentKHR failed (VkResult " +
                std::to_string(static_cast<int>(presentRes)) + ").";
        return FrameStatus::Error;
    }

    error.clear();
    if (acquireSuboptimal || presentRes == VK_SUBOPTIMAL_KHR) {
        return FrameStatus::SwapchainSuboptimal;
    }
    return FrameStatus::Rendered;
}

} // namespace offroad::renderer
