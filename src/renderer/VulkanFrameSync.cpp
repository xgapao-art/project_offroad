#include "renderer/VulkanFrameSync.hpp"

#include <utility>

namespace offroad::renderer {

std::optional<VulkanFrameSync> VulkanFrameSync::create(
    VkDevice device,
    std::uint32_t framesInFlight,
    std::size_t swapchainImageCount,
    std::string& error,
    SwapchainSyncOps ops
) {
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create Vulkan frame synchronization primitives with a null VkDevice.";
        return std::nullopt;
    }

    if (framesInFlight == 0) {
        error = "Cannot create Vulkan frame synchronization primitives: framesInFlight must be > 0.";
        return std::nullopt;
    }

    if (swapchainImageCount == 0) {
        error = "Cannot create Vulkan frame synchronization primitives: swapchainImageCount must be > 0.";
        return std::nullopt;
    }

    if (!ops.create_semaphore || !ops.destroy_semaphore ||
        !ops.create_fence || !ops.destroy_fence) {
        error = "Cannot create Vulkan frame synchronization primitives: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    VulkanFrameSync sync(device, framesInFlight, swapchainImageCount, ops);
    sync.image_available_semaphores_.reserve(framesInFlight);
    sync.in_flight_fences_.reserve(framesInFlight);
    sync.render_finished_semaphores_.reserve(swapchainImageCount);

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (std::uint32_t i = 0; i < framesInFlight; ++i) {
        VkSemaphore semaphore = VK_NULL_HANDLE;
        const VkResult res = ops.create_semaphore(device, &semaphoreInfo, nullptr, &semaphore);
        if (res != VK_SUCCESS || semaphore == VK_NULL_HANDLE) {
            error = "vkCreateSemaphore failed for image_available[" + std::to_string(i) +
                    "] (VkResult " + std::to_string(static_cast<int>(res)) + ").";
            return std::nullopt;
        }
        sync.image_available_semaphores_.push_back(semaphore);
    }

    for (std::uint32_t i = 0; i < framesInFlight; ++i) {
        VkFence fence = VK_NULL_HANDLE;
        const VkResult res = ops.create_fence(device, &fenceInfo, nullptr, &fence);
        if (res != VK_SUCCESS || fence == VK_NULL_HANDLE) {
            error = "vkCreateFence failed for in_flight[" + std::to_string(i) +
                    "] (VkResult " + std::to_string(static_cast<int>(res)) + ").";
            return std::nullopt;
        }
        sync.in_flight_fences_.push_back(fence);
    }

    for (std::size_t i = 0; i < swapchainImageCount; ++i) {
        VkSemaphore semaphore = VK_NULL_HANDLE;
        const VkResult res = ops.create_semaphore(device, &semaphoreInfo, nullptr, &semaphore);
        if (res != VK_SUCCESS || semaphore == VK_NULL_HANDLE) {
            error = "vkCreateSemaphore failed for render_finished[" + std::to_string(i) +
                    "] (VkResult " + std::to_string(static_cast<int>(res)) + ").";
            return std::nullopt;
        }
        sync.render_finished_semaphores_.push_back(semaphore);
    }

    return sync;
}

VulkanFrameSync::VulkanFrameSync(
    VkDevice device,
    std::uint32_t framesInFlight,
    std::size_t swapchainImageCount,
    SwapchainSyncOps ops
) noexcept
    : device_(device)
    , frames_in_flight_(framesInFlight)
    , swapchain_image_count_(swapchainImageCount)
    , ops_(ops) {}

VulkanFrameSync::~VulkanFrameSync() {
    release();
}

VulkanFrameSync::VulkanFrameSync(VulkanFrameSync&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , frames_in_flight_(std::exchange(other.frames_in_flight_, 0))
    , swapchain_image_count_(std::exchange(other.swapchain_image_count_, 0))
    , ops_(other.ops_)
    , image_available_semaphores_(std::move(other.image_available_semaphores_))
    , in_flight_fences_(std::move(other.in_flight_fences_))
    , render_finished_semaphores_(std::move(other.render_finished_semaphores_)) {}

VulkanFrameSync& VulkanFrameSync::operator=(VulkanFrameSync&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        frames_in_flight_ = std::exchange(other.frames_in_flight_, 0);
        swapchain_image_count_ = std::exchange(other.swapchain_image_count_, 0);
        ops_ = other.ops_;
        image_available_semaphores_ = std::move(other.image_available_semaphores_);
        in_flight_fences_ = std::move(other.in_flight_fences_);
        render_finished_semaphores_ = std::move(other.render_finished_semaphores_);
    }
    return *this;
}

void VulkanFrameSync::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (ops_.destroy_semaphore) {
            for (VkSemaphore sem : render_finished_semaphores_) {
                if (sem != VK_NULL_HANDLE) {
                    ops_.destroy_semaphore(device_, sem, nullptr);
                }
            }
            for (VkSemaphore sem : image_available_semaphores_) {
                if (sem != VK_NULL_HANDLE) {
                    ops_.destroy_semaphore(device_, sem, nullptr);
                }
            }
        }
        if (ops_.destroy_fence) {
            for (VkFence fence : in_flight_fences_) {
                if (fence != VK_NULL_HANDLE) {
                    ops_.destroy_fence(device_, fence, nullptr);
                }
            }
        }
    }

    render_finished_semaphores_.clear();
    in_flight_fences_.clear();
    image_available_semaphores_.clear();
    device_ = VK_NULL_HANDLE;
    frames_in_flight_ = 0;
    swapchain_image_count_ = 0;
}

std::uint32_t VulkanFrameSync::framesInFlight() const noexcept {
    return frames_in_flight_;
}

std::size_t VulkanFrameSync::swapchainImageCount() const noexcept {
    return swapchain_image_count_;
}

const std::vector<VkSemaphore>& VulkanFrameSync::imageAvailableSemaphores() const noexcept {
    return image_available_semaphores_;
}

const std::vector<VkFence>& VulkanFrameSync::inFlightFences() const noexcept {
    return in_flight_fences_;
}

const std::vector<VkSemaphore>& VulkanFrameSync::renderFinishedSemaphores() const noexcept {
    return render_finished_semaphores_;
}

bool VulkanFrameSync::empty() const noexcept {
    return image_available_semaphores_.empty() &&
           in_flight_fences_.empty() &&
           render_finished_semaphores_.empty();
}

} // namespace offroad::renderer
