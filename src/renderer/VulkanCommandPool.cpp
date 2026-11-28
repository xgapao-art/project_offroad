#include "renderer/VulkanCommandPool.hpp"

#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanFrameSync.hpp"

#include <utility>

namespace offroad::renderer {

std::optional<VulkanCommandPool> VulkanCommandPool::create(
    VkDevice device,
    std::uint32_t queueFamilyIndex,
    std::uint32_t commandBufferCount,
    std::string& error,
    CommandPoolOps ops
) {
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create Vulkan command pool with a null VkDevice.";
        return std::nullopt;
    }

    if (commandBufferCount == 0) {
        error = "Cannot create Vulkan command pool: commandBufferCount must be > 0.";
        return std::nullopt;
    }

    if (!ops.create_command_pool || !ops.destroy_command_pool ||
        !ops.allocate_command_buffers || !ops.reset_command_buffer) {
        error = "Cannot create Vulkan command pool: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queueFamilyIndex;

    VkCommandPool rawPool = VK_NULL_HANDLE;
    const VkResult createRes = ops.create_command_pool(device, &poolInfo, nullptr, &rawPool);
    if (createRes != VK_SUCCESS || rawPool == VK_NULL_HANDLE) {
        error = "vkCreateCommandPool failed (VkResult " +
                std::to_string(static_cast<int>(createRes)) + ").";
        return std::nullopt;
    }

    // Wrap the pool immediately so any subsequent failure destroys it once.
    VulkanCommandPool commandPool(device, queueFamilyIndex, rawPool, ops);
    commandPool.command_buffers_.assign(commandBufferCount, VK_NULL_HANDLE);

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = rawPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = commandBufferCount;

    const VkResult allocRes = ops.allocate_command_buffers(
        device,
        &allocInfo,
        commandPool.command_buffers_.data()
    );
    if (allocRes != VK_SUCCESS) {
        error = "vkAllocateCommandBuffers failed (VkResult " +
                std::to_string(static_cast<int>(allocRes)) + ").";
        return std::nullopt;
    }

    for (std::uint32_t i = 0; i < commandBufferCount; ++i) {
        if (commandPool.command_buffers_[i] == VK_NULL_HANDLE) {
            error = "vkAllocateCommandBuffers returned VK_NULL_HANDLE for command buffer[" +
                    std::to_string(i) + "].";
            return std::nullopt;
        }
    }

    error.clear();
    return commandPool;
}

std::optional<VulkanCommandPool> VulkanCommandPool::create(
    const VulkanDevice& device,
    const VulkanFrameSync& frameSync,
    std::string& error
) {
    return create(
        device.handle(),
        device.graphicsQueueFamily(),
        frameSync.framesInFlight(),
        error
    );
}

VulkanCommandPool::VulkanCommandPool(
    VkDevice device,
    std::uint32_t queueFamilyIndex,
    VkCommandPool pool,
    CommandPoolOps ops
) noexcept
    : device_(device)
    , queue_family_index_(queueFamilyIndex)
    , pool_(pool)
    , ops_(ops) {}

VulkanCommandPool::~VulkanCommandPool() {
    release();
}

VulkanCommandPool::VulkanCommandPool(VulkanCommandPool&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , queue_family_index_(std::exchange(other.queue_family_index_, 0))
    , pool_(std::exchange(other.pool_, VK_NULL_HANDLE))
    , ops_(other.ops_)
    , command_buffers_(std::move(other.command_buffers_))
    , fatal_in_flight_(std::exchange(other.fatal_in_flight_, false)) {
    other.command_buffers_.clear();
}

VulkanCommandPool& VulkanCommandPool::operator=(VulkanCommandPool&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        queue_family_index_ = std::exchange(other.queue_family_index_, 0);
        pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
        ops_ = other.ops_;
        command_buffers_ = std::move(other.command_buffers_);
        fatal_in_flight_ = std::exchange(other.fatal_in_flight_, false);
        other.command_buffers_.clear();
    }
    return *this;
}

VkCommandPool VulkanCommandPool::handle() const noexcept {
    return pool_;
}

VkDevice VulkanCommandPool::device() const noexcept {
    return device_;
}

std::uint32_t VulkanCommandPool::queueFamilyIndex() const noexcept {
    return queue_family_index_;
}

std::uint32_t VulkanCommandPool::commandBufferCount() const noexcept {
    return static_cast<std::uint32_t>(command_buffers_.size());
}

VkCommandBuffer VulkanCommandPool::commandBuffer(std::uint32_t frameIndex) const noexcept {
    if (frameIndex >= command_buffers_.size()) {
        return VK_NULL_HANDLE;
    }
    return command_buffers_[frameIndex];
}

const std::vector<VkCommandBuffer>& VulkanCommandPool::commandBuffers() const noexcept {
    return command_buffers_;
}

bool VulkanCommandPool::resetCommandBuffer(
    std::uint32_t frameIndex,
    std::string& error
) {
    if (fatal_in_flight_) {
        error = "Cannot reset command buffer: Vulkan session is marked fatal in-flight.";
        return false;
    }

    if (device_ == VK_NULL_HANDLE || pool_ == VK_NULL_HANDLE) {
        error = "Cannot reset command buffer: VulkanCommandPool is not initialized.";
        return false;
    }

    if (frameIndex >= command_buffers_.size()) {
        error = "Cannot reset command buffer: frameIndex " +
                std::to_string(frameIndex) + " is out of range.";
        return false;
    }

    const VkCommandBuffer buffer = command_buffers_[frameIndex];
    if (buffer == VK_NULL_HANDLE) {
        error = "Cannot reset command buffer: command buffer[" +
                std::to_string(frameIndex) + "] is VK_NULL_HANDLE.";
        return false;
    }

    if (!ops_.reset_command_buffer) {
        error = "Cannot reset command buffer: reset_command_buffer function pointer is null.";
        return false;
    }

    const VkResult res = ops_.reset_command_buffer(buffer, 0);
    if (res != VK_SUCCESS) {
        error = "vkResetCommandBuffer failed for command buffer[" +
                std::to_string(frameIndex) + "] (VkResult " +
                std::to_string(static_cast<int>(res)) + ").";
        return false;
    }

    error.clear();
    return true;
}

void VulkanCommandPool::markSessionFatalInFlight() noexcept {
    fatal_in_flight_ = true;
}

bool VulkanCommandPool::isSessionFatalInFlight() const noexcept {
    return fatal_in_flight_;
}

void VulkanCommandPool::release() noexcept {
    if (device_ != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE &&
        ops_.destroy_command_pool && !fatal_in_flight_) {
        ops_.destroy_command_pool(device_, pool_, nullptr);
    }
    command_buffers_.clear();
    pool_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    queue_family_index_ = 0;
    fatal_in_flight_ = false;
}

} // namespace offroad::renderer
