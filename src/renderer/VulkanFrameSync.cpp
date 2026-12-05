#include "renderer/VulkanFrameSync.hpp"

#include <algorithm>
#include <utility>

namespace offroad::renderer {

namespace {

FenceWaitStatus mapFenceWaitResult(
    VkResult res,
    const char* context,
    std::string& error
) {
    if (res == VK_SUCCESS) {
        error.clear();
        return FenceWaitStatus::Signaled;
    }
    if (res == VK_TIMEOUT) {
        error.clear();
        return FenceWaitStatus::Timeout;
    }
    error = std::string(context) + " failed (VkResult " +
            std::to_string(static_cast<int>(res)) + ").";
    return FenceWaitStatus::Error;
}

} // namespace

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
        !ops.create_fence || !ops.destroy_fence ||
        !ops.wait_for_fences || !ops.reset_fences) {
        error = "Cannot create Vulkan frame synchronization primitives: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    VulkanFrameSync sync(device, framesInFlight, swapchainImageCount, ops);
    sync.image_available_semaphores_.reserve(framesInFlight);
    sync.in_flight_fences_.reserve(framesInFlight);
    sync.render_finished_semaphores_.reserve(swapchainImageCount);
    sync.images_in_flight_.assign(swapchainImageCount, VK_NULL_HANDLE);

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
    , current_frame_(std::exchange(other.current_frame_, 0))
    , ops_(other.ops_)
    , image_available_semaphores_(std::move(other.image_available_semaphores_))
    , in_flight_fences_(std::move(other.in_flight_fences_))
    , render_finished_semaphores_(std::move(other.render_finished_semaphores_))
    , images_in_flight_(std::move(other.images_in_flight_)) {
    other.images_in_flight_.clear();
}

VulkanFrameSync& VulkanFrameSync::operator=(VulkanFrameSync&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        frames_in_flight_ = std::exchange(other.frames_in_flight_, 0);
        swapchain_image_count_ = std::exchange(other.swapchain_image_count_, 0);
        current_frame_ = std::exchange(other.current_frame_, 0);
        ops_ = other.ops_;
        image_available_semaphores_ = std::move(other.image_available_semaphores_);
        in_flight_fences_ = std::move(other.in_flight_fences_);
        render_finished_semaphores_ = std::move(other.render_finished_semaphores_);
        images_in_flight_ = std::move(other.images_in_flight_);
        other.images_in_flight_.clear();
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

    images_in_flight_.clear();
    render_finished_semaphores_.clear();
    in_flight_fences_.clear();
    image_available_semaphores_.clear();
    device_ = VK_NULL_HANDLE;
    frames_in_flight_ = 0;
    swapchain_image_count_ = 0;
    current_frame_ = 0;
}

std::uint32_t VulkanFrameSync::framesInFlight() const noexcept {
    return frames_in_flight_;
}

std::size_t VulkanFrameSync::swapchainImageCount() const noexcept {
    return swapchain_image_count_;
}

std::uint32_t VulkanFrameSync::currentFrameIndex() const noexcept {
    return current_frame_;
}

void VulkanFrameSync::advanceFrame() noexcept {
    if (frames_in_flight_ == 0) {
        return;
    }
    current_frame_ = (current_frame_ + 1) % frames_in_flight_;
}

FenceWaitStatus VulkanFrameSync::waitForFrame(
    std::uint32_t frameIndex,
    std::string& error,
    std::uint64_t timeoutNs
) const {
    if (device_ == VK_NULL_HANDLE || empty()) {
        error = "Cannot wait for frame: VulkanFrameSync is empty or moved-from.";
        return FenceWaitStatus::Error;
    }

    if (frameIndex >= in_flight_fences_.size()) {
        error = "Cannot wait for frame: frameIndex " + std::to_string(frameIndex) +
                " out of range (" + std::to_string(in_flight_fences_.size()) + ").";
        return FenceWaitStatus::Error;
    }

    if (!ops_.wait_for_fences) {
        error = "Cannot wait for frame: wait_for_fences function pointer is null.";
        return FenceWaitStatus::Error;
    }

    const VkFence fence = in_flight_fences_[frameIndex];
    const VkResult res = ops_.wait_for_fences(device_, 1, &fence, VK_TRUE, timeoutNs);
    return mapFenceWaitResult(res, "vkWaitForFences(frame)", error);
}

bool VulkanFrameSync::resetFrameFence(
    std::uint32_t frameIndex,
    std::string& error
) {
    if (device_ == VK_NULL_HANDLE || empty()) {
        error = "Cannot reset frame fence: VulkanFrameSync is empty or moved-from.";
        return false;
    }

    if (frameIndex >= in_flight_fences_.size()) {
        error = "Cannot reset frame fence: frameIndex " + std::to_string(frameIndex) +
                " out of range (" + std::to_string(in_flight_fences_.size()) + ").";
        return false;
    }

    if (!ops_.reset_fences) {
        error = "Cannot reset frame fence: reset_fences function pointer is null.";
        return false;
    }

    const VkFence fence = in_flight_fences_[frameIndex];
    const VkResult res = ops_.reset_fences(device_, 1, &fence);
    if (res != VK_SUCCESS) {
        error = "vkResetFences failed for frame " + std::to_string(frameIndex) +
                " (VkResult " + std::to_string(static_cast<int>(res)) + ").";
        return false;
    }

    // Any swapchain image previously associated with this fence has already finished
    // (waitForFrame completed before resetFrameFence), so clear stale tracking to
    // prevent false waitForImageInFlight waits once this fence is reused.
    for (VkFence& tracked : images_in_flight_) {
        if (tracked == fence) {
            tracked = VK_NULL_HANDLE;
        }
    }

    error.clear();
    return true;
}

FenceWaitStatus VulkanFrameSync::waitForImageInFlight(
    std::size_t imageIndex,
    std::uint32_t frameIndex,
    std::string& error,
    std::uint64_t timeoutNs
) const {
    if (device_ == VK_NULL_HANDLE || empty()) {
        error = "Cannot wait for image in flight: VulkanFrameSync is empty or moved-from.";
        return FenceWaitStatus::Error;
    }

    if (imageIndex >= images_in_flight_.size()) {
        error = "Cannot wait for image in flight: imageIndex " + std::to_string(imageIndex) +
                " out of range (" + std::to_string(images_in_flight_.size()) + ").";
        return FenceWaitStatus::Error;
    }

    if (frameIndex >= in_flight_fences_.size()) {
        error = "Cannot wait for image in flight: frameIndex " + std::to_string(frameIndex) +
                " out of range (" + std::to_string(in_flight_fences_.size()) + ").";
        return FenceWaitStatus::Error;
    }

    const VkFence imageFence = images_in_flight_[imageIndex];
    if (imageFence == VK_NULL_HANDLE || imageFence == in_flight_fences_[frameIndex]) {
        error.clear();
        return FenceWaitStatus::NotRequired;
    }

    if (!ops_.wait_for_fences) {
        error = "Cannot wait for image in flight: wait_for_fences function pointer is null.";
        return FenceWaitStatus::Error;
    }

    const VkResult res = ops_.wait_for_fences(device_, 1, &imageFence, VK_TRUE, timeoutNs);
    return mapFenceWaitResult(res, "vkWaitForFences(image_in_flight)", error);
}

bool VulkanFrameSync::markImageInFlight(
    std::size_t imageIndex,
    std::uint32_t frameIndex,
    std::string& error
) {
    if (device_ == VK_NULL_HANDLE || empty()) {
        error = "Cannot mark image in flight: VulkanFrameSync is empty or moved-from.";
        return false;
    }

    if (imageIndex >= images_in_flight_.size()) {
        error = "Cannot mark image in flight: imageIndex " + std::to_string(imageIndex) +
                " out of range (" + std::to_string(images_in_flight_.size()) + ").";
        return false;
    }

    if (frameIndex >= in_flight_fences_.size()) {
        error = "Cannot mark image in flight: frameIndex " + std::to_string(frameIndex) +
                " out of range (" + std::to_string(in_flight_fences_.size()) + ").";
        return false;
    }

    images_in_flight_[imageIndex] = in_flight_fences_[frameIndex];
    error.clear();
    return true;
}

void VulkanFrameSync::clearImageTracking() noexcept {
    std::fill(images_in_flight_.begin(), images_in_flight_.end(), VK_NULL_HANDLE);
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

const std::vector<VkFence>& VulkanFrameSync::imagesInFlight() const noexcept {
    return images_in_flight_;
}

bool VulkanFrameSync::empty() const noexcept {
    return image_available_semaphores_.empty() &&
           in_flight_fences_.empty() &&
           render_finished_semaphores_.empty();
}

} // namespace offroad::renderer
