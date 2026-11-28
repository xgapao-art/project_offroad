#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

class VulkanCommandPool;
class VulkanDevice;
class VulkanFrameSync;
class VulkanSwapchain;
class VulkanSwapchainImageViews;

enum class FrameStatus {
    Rendered,
    SwapchainSuboptimal,
    SwapchainOutOfDate,
    DeviceLost,
    Error
};

struct FrameExecutorOps {
    using AcquireNextImageFn = VkResult (*)(
        VkDevice,
        VkSwapchainKHR,
        std::uint64_t,
        VkSemaphore,
        VkFence,
        std::uint32_t*
    );
    using BeginCommandBufferFn = VkResult (*)(
        VkCommandBuffer,
        const VkCommandBufferBeginInfo*
    );
    using EndCommandBufferFn = VkResult (*)(
        VkCommandBuffer
    );
    using CmdPipelineBarrierFn = void (*)(
        VkCommandBuffer,
        VkPipelineStageFlags,
        VkPipelineStageFlags,
        VkDependencyFlags,
        std::uint32_t,
        const VkMemoryBarrier*,
        std::uint32_t,
        const VkBufferMemoryBarrier*,
        std::uint32_t,
        const VkImageMemoryBarrier*
    );
    using CmdBeginRenderingFn = void (*)(
        VkCommandBuffer,
        const VkRenderingInfo*
    );
    using CmdEndRenderingFn = void (*)(
        VkCommandBuffer
    );
    using QueueSubmitFn = VkResult (*)(
        VkQueue,
        std::uint32_t,
        const VkSubmitInfo*,
        VkFence
    );
    using QueuePresentFn = VkResult (*)(
        VkQueue,
        const VkPresentInfoKHR*
    );

    AcquireNextImageFn acquire_next_image = vkAcquireNextImageKHR;
    BeginCommandBufferFn begin_command_buffer = vkBeginCommandBuffer;
    EndCommandBufferFn end_command_buffer = vkEndCommandBuffer;
    CmdPipelineBarrierFn cmd_pipeline_barrier = vkCmdPipelineBarrier;
    CmdBeginRenderingFn cmd_begin_rendering = vkCmdBeginRendering;
    CmdEndRenderingFn cmd_end_rendering = vkCmdEndRendering;
    QueueSubmitFn queue_submit = vkQueueSubmit;
    QueuePresentFn queue_present = vkQueuePresentKHR;
};

// Non-owning Vulkan 1.3 dynamic-rendering frame coordinator.
//
// WSI / synchronization model:
// - `image_available_semaphores` is indexed by `frameIndex` (frames in flight).
//   Waiting on `in_flight_fences[frameIndex]` guarantees the previous submission
//   that waited on `image_available_semaphores[frameIndex]` has finished.
// - `render_finished_semaphores` is indexed by acquired swapchain `imageIndex`.
//   Waiting on `images_in_flight[imageIndex]` only guarantees that the prior
//   graphics submission for `imageIndex` completed; safe reuse of
//   `render_finished_semaphores[imageIndex]` relies on WSI reacquiring that
//   same `imageIndex` via `vkAcquireNextImageKHR`, which guarantees the
//   presentation engine has consumed the previous `vkQueuePresentKHR` wait.
class VulkanFrameExecutor {
public:
    [[nodiscard]]
    static std::optional<VulkanFrameExecutor> create(
        VkDevice device,
        VkQueue graphicsQueue,
        VkQueue presentQueue,
        std::string& error,
        FrameExecutorOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanFrameExecutor> create(
        const VulkanDevice& device,
        std::string& error
    );

    [[nodiscard]]
    FrameStatus renderFrame(
        const VulkanSwapchain& swapchain,
        const VulkanSwapchainImageViews& imageViews,
        VulkanFrameSync& frameSync,
        VulkanCommandPool& commandPool,
        const VkClearColorValue& clearColor,
        std::string& error
    );

    [[nodiscard]]
    FrameStatus renderFrame(
        VkSwapchainKHR swapchain,
        VkExtent2D extent,
        const std::vector<VkImage>& images,
        const std::vector<VkImageView>& imageViews,
        VulkanFrameSync& frameSync,
        VulkanCommandPool& commandPool,
        const VkClearColorValue& clearColor,
        std::string& error
    );

    [[nodiscard]]
    bool isSessionInvalidated() const noexcept;

private:
    VulkanFrameExecutor(
        VkDevice device,
        VkQueue graphicsQueue,
        VkQueue presentQueue,
        FrameExecutorOps ops
    ) noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    VkQueue present_queue_ = VK_NULL_HANDLE;
    FrameExecutorOps ops_{};
    bool session_invalidated_ = false;
};

} // namespace offroad::renderer
