#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

inline constexpr std::uint32_t kDefaultFramesInFlight = 2;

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

    CreateSemaphoreFn create_semaphore = vkCreateSemaphore;
    DestroySemaphoreFn destroy_semaphore = vkDestroySemaphore;
    CreateFenceFn create_fence = vkCreateFence;
    DestroyFenceFn destroy_fence = vkDestroyFence;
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
    const std::vector<VkSemaphore>& imageAvailableSemaphores() const noexcept;

    [[nodiscard]]
    const std::vector<VkFence>& inFlightFences() const noexcept;

    [[nodiscard]]
    const std::vector<VkSemaphore>& renderFinishedSemaphores() const noexcept;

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
    SwapchainSyncOps ops_{};

    std::vector<VkSemaphore> image_available_semaphores_;
    std::vector<VkFence> in_flight_fences_;
    std::vector<VkSemaphore> render_finished_semaphores_;
};

} // namespace offroad::renderer
