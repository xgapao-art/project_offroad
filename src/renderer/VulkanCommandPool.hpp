#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

class VulkanDevice;
class VulkanFrameSync;

struct CommandPoolOps {
    using CreateCommandPoolFn = VkResult (*)(
        VkDevice,
        const VkCommandPoolCreateInfo*,
        const VkAllocationCallbacks*,
        VkCommandPool*
    );
    using DestroyCommandPoolFn = void (*)(
        VkDevice,
        VkCommandPool,
        const VkAllocationCallbacks*
    );
    using AllocateCommandBuffersFn = VkResult (*)(
        VkDevice,
        const VkCommandBufferAllocateInfo*,
        VkCommandBuffer*
    );
    using ResetCommandBufferFn = VkResult (*)(
        VkCommandBuffer,
        VkCommandBufferResetFlags
    );

    CreateCommandPoolFn create_command_pool = vkCreateCommandPool;
    DestroyCommandPoolFn destroy_command_pool = vkDestroyCommandPool;
    AllocateCommandBuffersFn allocate_command_buffers = vkAllocateCommandBuffers;
    ResetCommandBufferFn reset_command_buffer = vkResetCommandBuffer;
};

class VulkanCommandPool {
public:
    [[nodiscard]]
    static std::optional<VulkanCommandPool> create(
        VkDevice device,
        std::uint32_t queueFamilyIndex,
        std::uint32_t commandBufferCount,
        std::string& error,
        CommandPoolOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanCommandPool> create(
        const VulkanDevice& device,
        const VulkanFrameSync& frameSync,
        std::string& error
    );

    ~VulkanCommandPool();

    VulkanCommandPool(const VulkanCommandPool&) = delete;
    VulkanCommandPool& operator=(const VulkanCommandPool&) = delete;

    VulkanCommandPool(VulkanCommandPool&& other) noexcept;
    VulkanCommandPool& operator=(VulkanCommandPool&& other) noexcept;

    [[nodiscard]]
    VkCommandPool handle() const noexcept;

    [[nodiscard]]
    VkDevice device() const noexcept;

    [[nodiscard]]
    std::uint32_t queueFamilyIndex() const noexcept;

    [[nodiscard]]
    std::uint32_t commandBufferCount() const noexcept;

    [[nodiscard]]
    VkCommandBuffer commandBuffer(std::uint32_t frameIndex) const noexcept;

    [[nodiscard]]
    const std::vector<VkCommandBuffer>& commandBuffers() const noexcept;

    // Resets the primary command buffer for `frameIndex` using flags = 0.
    //
    // Preconditions:
    // - VulkanFrameSync::waitForFrame(frameIndex) returned
    //   FenceWaitStatus::Signaled in the current frame cycle.
    // - The corresponding frame fence has not yet been reset.
    // - The command buffer is not pending execution through another submission.
    // - Command-pool access is externally synchronized; the initial
    //   implementation assumes single-threaded access or caller-provided
    //   synchronization.
    [[nodiscard]]
    bool resetCommandBuffer(
        std::uint32_t frameIndex,
        std::string& error
    );

    // Marks the command pool session as fatally wedged with unconfirmed
    // in-flight GPU work. Disables vkDestroyCommandPool() in teardown and
    // rejects subsequent command-buffer resets.
    void markSessionFatalInFlight() noexcept;

    [[nodiscard]]
    bool isSessionFatalInFlight() const noexcept;

private:
    VulkanCommandPool(
        VkDevice device,
        std::uint32_t queueFamilyIndex,
        VkCommandPool pool,
        CommandPoolOps ops
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    std::uint32_t queue_family_index_ = 0;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    CommandPoolOps ops_{};
    std::vector<VkCommandBuffer> command_buffers_;
    bool fatal_in_flight_ = false;
};

} // namespace offroad::renderer
