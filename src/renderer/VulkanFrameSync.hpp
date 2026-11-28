#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

inline constexpr std::uint32_t kDefaultFramesInFlight = 2;

enum class FenceWaitStatus {
    Signaled,
    NotRequired,
    Timeout,
    Error
};

struct SwapchainSyncOps {
    using CreateSemaphoreFn = VkResult (*)(
        VkDevice,
        const VkSemaphoreCreateInfo*,
        const VkAllocationCallbacks*,
        VkSemaphore*
    );
    using DestroySemaphoreFn = void (*)(
        VkDevice,
        VkSemaphore,
        const VkAllocationCallbacks*
    );
    using CreateFenceFn = VkResult (*)(
        VkDevice,
        const VkFenceCreateInfo*,
        const VkAllocationCallbacks*,
        VkFence*
    );
    using DestroyFenceFn = void (*)(
        VkDevice,
        VkFence,
        const VkAllocationCallbacks*
    );
    using WaitForFencesFn = VkResult (*)(
        VkDevice,
        std::uint32_t,
        const VkFence*,
        VkBool32,
        std::uint64_t
    );
    using ResetFencesFn = VkResult (*)(
        VkDevice,
        std::uint32_t,
        const VkFence*
    );

    CreateSemaphoreFn create_semaphore = vkCreateSemaphore;
    DestroySemaphoreFn destroy_semaphore = vkDestroySemaphore;
    CreateFenceFn create_fence = vkCreateFence;
    DestroyFenceFn destroy_fence = vkDestroyFence;
    WaitForFencesFn wait_for_fences = vkWaitForFences;
    ResetFencesFn reset_fences = vkResetFences;
};

class VulkanFrameSync {
public:
    [[nodiscard]]
    static std::optional<VulkanFrameSync> create(
        VkDevice device,
        std::uint32_t framesInFlight,
        std::size_t swapchainImageCount,
        std::string& error,
        SwapchainSyncOps ops = {}
    );

    ~VulkanFrameSync();

    VulkanFrameSync(const VulkanFrameSync&) = delete;
    VulkanFrameSync& operator=(const VulkanFrameSync&) = delete;

    VulkanFrameSync(VulkanFrameSync&& other) noexcept;
    VulkanFrameSync& operator=(VulkanFrameSync&& other) noexcept;

    [[nodiscard]]
    std::uint32_t framesInFlight() const noexcept;

    [[nodiscard]]
    std::size_t swapchainImageCount() const noexcept;

    [[nodiscard]]
    std::uint32_t currentFrameIndex() const noexcept;

    void advanceFrame() noexcept;

    [[nodiscard]]
    FenceWaitStatus waitForFrame(
        std::uint32_t frameIndex,
        std::string& error,
        std::uint64_t timeoutNs = std::numeric_limits<std::uint64_t>::max()
    ) const;

    [[nodiscard]]
    bool resetFrameFence(
        std::uint32_t frameIndex,
        std::string& error
    );

    /// Precondition: The caller must have already completed waitForFrame(frameIndex)
    /// with FenceWaitStatus::Signaled during the current frame cycle before calling
    /// waitForImageInFlight(), and must not have reset that frame fence yet.
    /// Because the current frame's fence is guaranteed to be signaled, waiting again
    /// when images_in_flight_[imageIndex] == in_flight_fences_[frameIndex] is safely
    /// skipped and FenceWaitStatus::NotRequired is returned.
    [[nodiscard]]
    FenceWaitStatus waitForImageInFlight(
        std::size_t imageIndex,
        std::uint32_t frameIndex,
        std::string& error,
        std::uint64_t timeoutNs = std::numeric_limits<std::uint64_t>::max()
    ) const;

    [[nodiscard]]
    bool markImageInFlight(
        std::size_t imageIndex,
        std::uint32_t frameIndex,
        std::string& error
    );

    void clearImageTracking() noexcept;

    [[nodiscard]]
    const std::vector<VkSemaphore>& imageAvailableSemaphores() const noexcept;

    [[nodiscard]]
    const std::vector<VkFence>& inFlightFences() const noexcept;

    [[nodiscard]]
    const std::vector<VkSemaphore>& renderFinishedSemaphores() const noexcept;

    [[nodiscard]]
    const std::vector<VkFence>& imagesInFlight() const noexcept;

    [[nodiscard]]
    bool empty() const noexcept;

private:
    VulkanFrameSync(
        VkDevice device,
        std::uint32_t framesInFlight,
        std::size_t swapchainImageCount,
        SwapchainSyncOps ops
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    std::uint32_t frames_in_flight_ = 0;
    std::size_t swapchain_image_count_ = 0;
    std::uint32_t current_frame_ = 0;
    SwapchainSyncOps ops_{};

    std::vector<VkSemaphore> image_available_semaphores_;
    std::vector<VkFence> in_flight_fences_;
    std::vector<VkSemaphore> render_finished_semaphores_;
    std::vector<VkFence> images_in_flight_;
};

} // namespace offroad::renderer
