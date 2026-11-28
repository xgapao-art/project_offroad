#include "renderer/VulkanBuffer.hpp"

#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDevice.hpp"

#include <cstring>
#include <limits>
#include <utility>

namespace offroad::renderer {

namespace {

bool checkedAddDeviceSize(VkDeviceSize a, VkDeviceSize b, VkDeviceSize& out) noexcept {
    if (a > std::numeric_limits<VkDeviceSize>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool hasRequiredBufferOps(const BufferOps& ops) noexcept {
    return ops.get_physical_device_memory_properties &&
           ops.create_buffer &&
           ops.destroy_buffer &&
           ops.get_buffer_memory_requirements &&
           ops.allocate_memory &&
           ops.free_memory &&
           ops.bind_buffer_memory &&
           ops.map_memory &&
           ops.unmap_memory;
}

bool hasRequiredUploadOps(const BufferUploadOps& ops) noexcept {
    return ops.allocate_command_buffers &&
           ops.free_command_buffers &&
           ops.begin_command_buffer &&
           ops.end_command_buffer &&
           ops.cmd_copy_buffer &&
           ops.create_fence &&
           ops.destroy_fence &&
           ops.wait_for_fences &&
           ops.queue_submit &&
           ops.queue_wait_idle &&
           ops.device_wait_idle;
}

std::optional<std::uint32_t> findMemoryTypeIndex(
    const VkPhysicalDeviceMemoryProperties& props,
    std::uint32_t typeFilter,
    VkMemoryPropertyFlags requiredFlags
) noexcept {
    for (std::uint32_t i = 0; i < props.memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        const bool typeSupported = (typeFilter & (1u << i)) != 0;
        const bool propsMatch =
            (props.memoryTypes[i].propertyFlags & requiredFlags) == requiredFlags;
        if (typeSupported && propsMatch) {
            return i;
        }
    }
    return std::nullopt;
}

struct ScopedCommandBuffer {
    VkDevice device = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    BufferUploadOps::FreeCommandBuffersFn free_fn = nullptr;

    void dismiss() noexcept {
        cmd = VK_NULL_HANDLE;
    }

    ~ScopedCommandBuffer() {
        if (device != VK_NULL_HANDLE && pool != VK_NULL_HANDLE &&
            cmd != VK_NULL_HANDLE && free_fn) {
            free_fn(device, pool, 1, &cmd);
        }
    }
};

struct ScopedFence {
    VkDevice device = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    BufferUploadOps::DestroyFenceFn destroy_fn = nullptr;

    void dismiss() noexcept {
        fence = VK_NULL_HANDLE;
    }

    ~ScopedFence() {
        if (device != VK_NULL_HANDLE && fence != VK_NULL_HANDLE && destroy_fn) {
            destroy_fn(device, fence, nullptr);
        }
    }
};

} // namespace

std::optional<VulkanBuffer> VulkanBuffer::create(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags memoryProperties,
    std::string& error,
    BufferOps ops
) {
    if (physicalDevice == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanBuffer with a null VkPhysicalDevice or VkDevice.";
        return std::nullopt;
    }

    if (size == 0) {
        error = "Cannot create VulkanBuffer: size must be > 0.";
        return std::nullopt;
    }

    if (usage == 0) {
        error = "Cannot create VulkanBuffer: usage must not be zero.";
        return std::nullopt;
    }

    if (!hasRequiredBufferOps(ops)) {
        error = "Cannot create VulkanBuffer: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer rawBuffer = VK_NULL_HANDLE;
    const VkResult createRes = ops.create_buffer(device, &bufferInfo, nullptr, &rawBuffer);
    if (createRes != VK_SUCCESS || rawBuffer == VK_NULL_HANDLE) {
        error = "vkCreateBuffer failed (VkResult " +
                std::to_string(static_cast<int>(createRes)) + ").";
        return std::nullopt;
    }

    // Wrap immediately so any subsequent failure destroys rawBuffer once.
    VulkanBuffer result(device, rawBuffer, VK_NULL_HANDLE, size, 0, ops);

    VkMemoryRequirements memReqs{};
    ops.get_buffer_memory_requirements(device, rawBuffer, &memReqs);
    if (memReqs.size < size) {
        error = "vkGetBufferMemoryRequirements returned invalid size smaller than requested buffer size.";
        return std::nullopt;
    }

    VkPhysicalDeviceMemoryProperties memProps{};
    ops.get_physical_device_memory_properties(physicalDevice, &memProps);

    const auto memTypeIndex = findMemoryTypeIndex(
        memProps,
        memReqs.memoryTypeBits,
        memoryProperties
    );
    if (!memTypeIndex.has_value()) {
        error = "Failed to find suitable Vulkan memory type for buffer.";
        return std::nullopt;
    }

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReqs.size;
    allocInfo.memoryTypeIndex = *memTypeIndex;

    VkDeviceMemory rawMemory = VK_NULL_HANDLE;
    const VkResult allocRes = ops.allocate_memory(device, &allocInfo, nullptr, &rawMemory);
    if (allocRes != VK_SUCCESS || rawMemory == VK_NULL_HANDLE) {
        error = "vkAllocateMemory failed (VkResult " +
                std::to_string(static_cast<int>(allocRes)) + ").";
        return std::nullopt;
    }
    result.memory_ = rawMemory;
    result.memory_properties_ = memProps.memoryTypes[*memTypeIndex].propertyFlags;

    const VkResult bindRes = ops.bind_buffer_memory(device, rawBuffer, rawMemory, 0);
    if (bindRes != VK_SUCCESS) {
        error = "vkBindBufferMemory failed (VkResult " +
                std::to_string(static_cast<int>(bindRes)) + ").";
        return std::nullopt;
    }

    error.clear();
    return result;
}

std::optional<VulkanBuffer> VulkanBuffer::create(
    const VulkanDevice& device,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags memoryProperties,
    std::string& error
) {
    return create(
        device.physicalDevice(),
        device.handle(),
        size,
        usage,
        memoryProperties,
        error
    );
}

BufferUploadResult VulkanBuffer::createDeviceLocalWithData(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    VkQueue queue,
    VkCommandPool commandPool,
    VkBufferUsageFlags usage,
    std::span<const std::uint8_t> data,
    BufferOps bufferOps,
    BufferUploadOps uploadOps
) {
    BufferUploadResult result;
    if (physicalDevice == VK_NULL_HANDLE || device == VK_NULL_HANDLE ||
        queue == VK_NULL_HANDLE || commandPool == VK_NULL_HANDLE) {
        result.status = BufferUploadStatus::Error;
        result.error = "Cannot upload VulkanBuffer: invalid device, queue, or command pool handle.";
        return result;
    }

    if (data.empty()) {
        result.status = BufferUploadStatus::Error;
        result.error = "Cannot upload VulkanBuffer: data span must not be empty.";
        return result;
    }

    if (usage == 0) {
        result.status = BufferUploadStatus::Error;
        result.error = "Cannot upload VulkanBuffer: usage must not be zero.";
        return result;
    }

    if (!hasRequiredBufferOps(bufferOps) || !hasRequiredUploadOps(uploadOps)) {
        result.status = BufferUploadStatus::Error;
        result.error = "Cannot upload VulkanBuffer: invalid Vulkan function pointers.";
        return result;
    }

    const VkDeviceSize byteSize = static_cast<VkDeviceSize>(data.size());

    auto staging = create(
        physicalDevice,
        device,
        byteSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        result.error,
        bufferOps
    );
    if (!staging) {
        result.status = BufferUploadStatus::Error;
        return result;
    }

    if (!staging->uploadHostData(data, result.error)) {
        result.status = BufferUploadStatus::Error;
        return result;
    }

    auto dst = create(
        physicalDevice,
        device,
        byteSize,
        usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        result.error,
        bufferOps
    );
    if (!dst) {
        result.status = BufferUploadStatus::Error;
        return result;
    }

    VkCommandBufferAllocateInfo cmdAlloc{};
    cmdAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmdAlloc.commandPool = commandPool;
    cmdAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdAlloc.commandBufferCount = 1;

    VkCommandBuffer rawCmd = VK_NULL_HANDLE;
    const VkResult allocCmdRes = uploadOps.allocate_command_buffers(device, &cmdAlloc, &rawCmd);
    if (allocCmdRes != VK_SUCCESS || rawCmd == VK_NULL_HANDLE) {
        result.status = (allocCmdRes == VK_ERROR_DEVICE_LOST)
            ? BufferUploadStatus::DeviceLost
            : BufferUploadStatus::Error;
        result.error = "vkAllocateCommandBuffers failed during buffer upload (VkResult " +
                       std::to_string(static_cast<int>(allocCmdRes)) + ").";
        return result;
    }
    ScopedCommandBuffer cmdGuard{device, commandPool, rawCmd, uploadOps.free_command_buffers};

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const VkResult beginRes = uploadOps.begin_command_buffer(rawCmd, &beginInfo);
    if (beginRes != VK_SUCCESS) {
        result.status = (beginRes == VK_ERROR_DEVICE_LOST)
            ? BufferUploadStatus::DeviceLost
            : BufferUploadStatus::Error;
        result.error = "vkBeginCommandBuffer failed during buffer upload (VkResult " +
                       std::to_string(static_cast<int>(beginRes)) + ").";
        return result;
    }

    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = 0;
    copyRegion.size = byteSize;
    uploadOps.cmd_copy_buffer(rawCmd, staging->handle(), dst->handle(), 1, &copyRegion);

    const VkResult endRes = uploadOps.end_command_buffer(rawCmd);
    if (endRes != VK_SUCCESS) {
        result.status = (endRes == VK_ERROR_DEVICE_LOST)
            ? BufferUploadStatus::DeviceLost
            : BufferUploadStatus::Error;
        result.error = "vkEndCommandBuffer failed during buffer upload (VkResult " +
                       std::to_string(static_cast<int>(endRes)) + ").";
        return result;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence rawFence = VK_NULL_HANDLE;
    const VkResult fenceRes = uploadOps.create_fence(device, &fenceInfo, nullptr, &rawFence);
    if (fenceRes != VK_SUCCESS || rawFence == VK_NULL_HANDLE) {
        result.status = (fenceRes == VK_ERROR_DEVICE_LOST)
            ? BufferUploadStatus::DeviceLost
            : BufferUploadStatus::Error;
        result.error = "vkCreateFence failed during buffer upload (VkResult " +
                       std::to_string(static_cast<int>(fenceRes)) + ").";
        return result;
    }
    ScopedFence fenceGuard{device, rawFence, uploadOps.destroy_fence};

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &rawCmd;

    const VkResult submitRes = uploadOps.queue_submit(queue, 1, &submitInfo, rawFence);
    if (submitRes != VK_SUCCESS) {
        result.status = (submitRes == VK_ERROR_DEVICE_LOST)
            ? BufferUploadStatus::DeviceLost
            : BufferUploadStatus::Error;
        result.error = "vkQueueSubmit failed during buffer upload (VkResult " +
                       std::to_string(static_cast<int>(submitRes)) + ").";
        return result;
    }

    const VkResult waitRes = uploadOps.wait_for_fences(
        device,
        1,
        &rawFence,
        VK_TRUE,
        std::numeric_limits<std::uint64_t>::max()
    );
    if (waitRes == VK_ERROR_DEVICE_LOST) {
        result.status = BufferUploadStatus::DeviceLost;
        result.error = "vkWaitForFences failed during buffer upload with VK_ERROR_DEVICE_LOST.";
        return result;
    }
    if (waitRes != VK_SUCCESS) {
        const VkResult queueIdleRes = uploadOps.queue_wait_idle(queue);
        if (queueIdleRes == VK_SUCCESS) {
            result.status = BufferUploadStatus::Error;
            result.error = "vkWaitForFences failed during buffer upload (VkResult " +
                           std::to_string(static_cast<int>(waitRes)) +
                           "); queue idle confirmed and upload resources released.";
            return result;
        }
        if (queueIdleRes == VK_ERROR_DEVICE_LOST) {
            result.status = BufferUploadStatus::DeviceLost;
            result.error = "vkWaitForFences failed (VkResult " +
                           std::to_string(static_cast<int>(waitRes)) +
                           ") and vkQueueWaitIdle reported VK_ERROR_DEVICE_LOST.";
            return result;
        }

        const VkResult deviceIdleRes = uploadOps.device_wait_idle(device);
        if (deviceIdleRes == VK_SUCCESS) {
            result.status = BufferUploadStatus::Error;
            result.error = "vkWaitForFences failed (VkResult " +
                           std::to_string(static_cast<int>(waitRes)) +
                           ") and vkQueueWaitIdle failed (VkResult " +
                           std::to_string(static_cast<int>(queueIdleRes)) +
                           "); device idle confirmed and upload resources released.";
            return result;
        }
        if (deviceIdleRes == VK_ERROR_DEVICE_LOST) {
            result.status = BufferUploadStatus::DeviceLost;
            result.error = "vkWaitForFences and vkQueueWaitIdle failed, and "
                           "vkDeviceWaitIdle reported VK_ERROR_DEVICE_LOST.";
            return result;
        }

        // Neither fence wait nor queue/device idle confirmed completion, and
        // device loss was not reported. Retain live handle ownership without
        // invoking destructors so in-flight GPU resources are not destroyed.
        RetainedInFlightUpload retained{};
        retained.staging_buffer = staging->handle();
        retained.staging_memory = staging->memory();
        retained.destination_buffer = dst->handle();
        retained.destination_memory = dst->memory();
        retained.command_buffer = rawCmd;
        retained.fence = rawFence;

        fenceGuard.dismiss();
        cmdGuard.dismiss();
        staging->abandonWithoutDestroy();
        dst->abandonWithoutDestroy();

        result.status = BufferUploadStatus::SessionFatalInFlight;
        result.retained_in_flight = retained;
        result.error = "vkWaitForFences (VkResult " + std::to_string(static_cast<int>(waitRes)) +
                       "), vkQueueWaitIdle (VkResult " + std::to_string(static_cast<int>(queueIdleRes)) +
                       "), and vkDeviceWaitIdle (VkResult " + std::to_string(static_cast<int>(deviceIdleRes)) +
                       ") all failed; Vulkan session is fatally wedged with in-flight handles retained.";
        return result;
    }

    result.status = BufferUploadStatus::Succeeded;
    result.buffer = std::move(dst);
    result.error.clear();
    return result;
}

BufferUploadResult VulkanBuffer::createDeviceLocalWithData(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    VkBufferUsageFlags usage,
    std::span<const std::uint8_t> data
) {
    if (device.isSessionFatalInFlight() || commandPool.isSessionFatalInFlight()) {
        BufferUploadResult result;
        result.status = BufferUploadStatus::SessionFatalInFlight;
        result.error = "Cannot upload VulkanBuffer: Vulkan session is already marked fatal in-flight.";
        return result;
    }

    auto result = createDeviceLocalWithData(
        device.physicalDevice(),
        device.handle(),
        device.graphicsQueue(),
        commandPool.handle(),
        usage,
        data
    );
    if (result.status == BufferUploadStatus::SessionFatalInFlight) {
        device.markSessionFatalInFlight();
        commandPool.markSessionFatalInFlight();
    }
    return result;
}

VulkanBuffer::VulkanBuffer(
    VkDevice device,
    VkBuffer buffer,
    VkDeviceMemory memory,
    VkDeviceSize size,
    VkMemoryPropertyFlags memoryProperties,
    BufferOps ops
) noexcept
    : device_(device)
    , buffer_(buffer)
    , memory_(memory)
    , size_(size)
    , memory_properties_(memoryProperties)
    , ops_(ops) {}

VulkanBuffer::~VulkanBuffer() {
    release();
}

VulkanBuffer::VulkanBuffer(VulkanBuffer&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , buffer_(std::exchange(other.buffer_, VK_NULL_HANDLE))
    , memory_(std::exchange(other.memory_, VK_NULL_HANDLE))
    , size_(std::exchange(other.size_, 0))
    , memory_properties_(std::exchange(other.memory_properties_, 0))
    , ops_(other.ops_) {}

VulkanBuffer& VulkanBuffer::operator=(VulkanBuffer&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
        memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
        size_ = std::exchange(other.size_, 0);
        memory_properties_ = std::exchange(other.memory_properties_, 0);
        ops_ = other.ops_;
    }
    return *this;
}

bool VulkanBuffer::uploadHostData(
    std::span<const std::uint8_t> data,
    std::string& error,
    VkDeviceSize dstOffset
) {
    if (device_ == VK_NULL_HANDLE || buffer_ == VK_NULL_HANDLE || memory_ == VK_NULL_HANDLE) {
        error = "Cannot upload host data: VulkanBuffer is not initialized.";
        return false;
    }

    constexpr VkMemoryPropertyFlags kRequiredCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if ((memory_properties_ & kRequiredCoherent) != kRequiredCoherent) {
        error = "Cannot upload host data: buffer memory is not HOST_VISIBLE | HOST_COHERENT.";
        return false;
    }

    if (data.empty()) {
        error.clear();
        return true;
    }

    VkDeviceSize endOffset = 0;
    if (!checkedAddDeviceSize(dstOffset, static_cast<VkDeviceSize>(data.size()), endOffset) ||
        endOffset > size_) {
        error = "Cannot upload host data: offset + data size exceeds buffer size.";
        return false;
    }

    if (!ops_.map_memory || !ops_.unmap_memory) {
        error = "Cannot upload host data: map_memory or unmap_memory is null.";
        return false;
    }

    void* mapped = nullptr;
    const VkResult mapRes = ops_.map_memory(
        device_,
        memory_,
        dstOffset,
        static_cast<VkDeviceSize>(data.size()),
        0,
        &mapped
    );
    if (mapRes != VK_SUCCESS || mapped == nullptr) {
        error = "vkMapMemory failed (VkResult " +
                std::to_string(static_cast<int>(mapRes)) + ").";
        return false;
    }

    std::memcpy(mapped, data.data(), data.size());
    ops_.unmap_memory(device_, memory_);
    error.clear();
    return true;
}

VkBuffer VulkanBuffer::handle() const noexcept {
    return buffer_;
}

VkDeviceMemory VulkanBuffer::memory() const noexcept {
    return memory_;
}

VkDevice VulkanBuffer::device() const noexcept {
    return device_;
}

VkDeviceSize VulkanBuffer::size() const noexcept {
    return size_;
}

VkMemoryPropertyFlags VulkanBuffer::memoryProperties() const noexcept {
    return memory_properties_;
}

void VulkanBuffer::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (buffer_ != VK_NULL_HANDLE && ops_.destroy_buffer) {
            ops_.destroy_buffer(device_, buffer_, nullptr);
        }
        if (memory_ != VK_NULL_HANDLE && ops_.free_memory) {
            ops_.free_memory(device_, memory_, nullptr);
        }
    }
    abandonWithoutDestroy();
}

void VulkanBuffer::abandonWithoutDestroy() noexcept {
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    size_ = 0;
    memory_properties_ = 0;
}

} // namespace offroad::renderer
