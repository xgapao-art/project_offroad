#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace offroad::renderer {

class VulkanCommandPool;
class VulkanDevice;

struct BufferOps {
    using GetPhysicalDeviceMemoryPropertiesFn = void (*)(
        VkPhysicalDevice,
        VkPhysicalDeviceMemoryProperties*
    );
    using CreateBufferFn = VkResult (*)(
        VkDevice,
        const VkBufferCreateInfo*,
        const VkAllocationCallbacks*,
        VkBuffer*
    );
    using DestroyBufferFn = void (*)(
        VkDevice,
        VkBuffer,
        const VkAllocationCallbacks*
    );
    using GetBufferMemoryRequirementsFn = void (*)(
        VkDevice,
        VkBuffer,
        VkMemoryRequirements*
    );
    using AllocateMemoryFn = VkResult (*)(
        VkDevice,
        const VkMemoryAllocateInfo*,
        const VkAllocationCallbacks*,
        VkDeviceMemory*
    );
    using FreeMemoryFn = void (*)(
        VkDevice,
        VkDeviceMemory,
        const VkAllocationCallbacks*
    );
    using BindBufferMemoryFn = VkResult (*)(
        VkDevice,
        VkBuffer,
        VkDeviceMemory,
        VkDeviceSize
    );
    using MapMemoryFn = VkResult (*)(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        VkMemoryMapFlags,
        void**
    );
    using UnmapMemoryFn = void (*)(
        VkDevice,
        VkDeviceMemory
    );

    GetPhysicalDeviceMemoryPropertiesFn get_physical_device_memory_properties =
        vkGetPhysicalDeviceMemoryProperties;
    CreateBufferFn create_buffer = vkCreateBuffer;
    DestroyBufferFn destroy_buffer = vkDestroyBuffer;
    GetBufferMemoryRequirementsFn get_buffer_memory_requirements =
        vkGetBufferMemoryRequirements;
    AllocateMemoryFn allocate_memory = vkAllocateMemory;
    FreeMemoryFn free_memory = vkFreeMemory;
    BindBufferMemoryFn bind_buffer_memory = vkBindBufferMemory;
    MapMemoryFn map_memory = vkMapMemory;
    UnmapMemoryFn unmap_memory = vkUnmapMemory;
};

struct BufferUploadOps {
    using AllocateCommandBuffersFn = VkResult (*)(
        VkDevice,
        const VkCommandBufferAllocateInfo*,
        VkCommandBuffer*
    );
    using FreeCommandBuffersFn = void (*)(
        VkDevice,
        VkCommandPool,
        std::uint32_t,
        const VkCommandBuffer*
    );
    using BeginCommandBufferFn = VkResult (*)(
        VkCommandBuffer,
        const VkCommandBufferBeginInfo*
    );
    using EndCommandBufferFn = VkResult (*)(
        VkCommandBuffer
    );
    using CmdCopyBufferFn = void (*)(
        VkCommandBuffer,
        VkBuffer,
        VkBuffer,
        std::uint32_t,
        const VkBufferCopy*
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
    using QueueSubmitFn = VkResult (*)(
        VkQueue,
        std::uint32_t,
        const VkSubmitInfo*,
        VkFence
    );
    using QueueWaitIdleFn = VkResult (*)(
        VkQueue
    );
    using DeviceWaitIdleFn = VkResult (*)(
        VkDevice
    );

    AllocateCommandBuffersFn allocate_command_buffers = vkAllocateCommandBuffers;
    FreeCommandBuffersFn free_command_buffers = vkFreeCommandBuffers;
    BeginCommandBufferFn begin_command_buffer = vkBeginCommandBuffer;
    EndCommandBufferFn end_command_buffer = vkEndCommandBuffer;
    CmdCopyBufferFn cmd_copy_buffer = vkCmdCopyBuffer;
    CmdPipelineBarrierFn cmd_pipeline_barrier = vkCmdPipelineBarrier;
    CreateFenceFn create_fence = vkCreateFence;
    DestroyFenceFn destroy_fence = vkDestroyFence;
    WaitForFencesFn wait_for_fences = vkWaitForFences;
    QueueSubmitFn queue_submit = vkQueueSubmit;
    QueueWaitIdleFn queue_wait_idle = vkQueueWaitIdle;
    DeviceWaitIdleFn device_wait_idle = vkDeviceWaitIdle;
};

enum class BufferUploadStatus {
    Succeeded,
    Error,
    DeviceLost,
    SessionFatalInFlight
};

struct RetainedInFlightUpload {
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory = VK_NULL_HANDLE;
    VkBuffer destination_buffer = VK_NULL_HANDLE;
    VkDeviceMemory destination_memory = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE; // Owned by VkCommandPool
    VkFence fence = VK_NULL_HANDLE;
};

class VulkanBuffer;

struct BufferUploadResult;
struct BatchedBufferUploadRequest;
struct BatchedBufferUploadResult;
struct BufferReadbackResult;

class VulkanBuffer {
public:
    [[nodiscard]]
    static std::optional<VulkanBuffer> create(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags memoryProperties,
        std::string& error,
        BufferOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanBuffer> create(
        const VulkanDevice& device,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags memoryProperties,
        std::string& error
    );

    // Uploads `data` to a device-local buffer via a temporary HOST_VISIBLE |
    // HOST_COHERENT staging buffer and one-shot queue copy.
    //
    // External synchronization:
    // - The caller must externally synchronize `queue` and `commandPool`.
    // - Intended for serialized asset uploads (e.g. startup/loading), not
    //   concurrent frame-loop use with the same queue or command pool.
    //
    // Fatal-state contract:
    // - If vkWaitForFences, vkQueueWaitIdle, and vkDeviceWaitIdle all fail
    //   without VK_ERROR_DEVICE_LOST, GPU completion cannot be confirmed.
    //   The method returns BufferUploadStatus::SessionFatalInFlight with the
    //   live handles retained in `retained_in_flight` (not destroyed). The
    //   caller must treat the Vulkan session as fatally failed, must not
    //   continue rendering or uploads, and must terminate without ordinary
    //   vkDestroyCommandPool / vkDestroyDevice teardown (catastrophic driver
    //   failure recovery, not normal Vulkan cleanup).
    [[nodiscard]]
    static BufferUploadResult createDeviceLocalWithData(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkQueue queue,
        VkCommandPool commandPool,
        VkBufferUsageFlags usage,
        std::span<const std::uint8_t> data,
        BufferOps bufferOps = {},
        BufferUploadOps uploadOps = {}
    );

    [[nodiscard]]
    static BufferUploadResult createDeviceLocalWithData(
        VulkanDevice& device,
        VulkanCommandPool& commandPool,
        VkBufferUsageFlags usage,
        std::span<const std::uint8_t> data
    );

    // Diagnostic-only upload helper: allocates a buffer directly in
    // HOST_VISIBLE | HOST_COHERENT memory and copies `data` without staging.
    // Fails explicitly if HOST_VISIBLE | HOST_COHERENT memory is unavailable.
    [[nodiscard]]
    static BufferUploadResult createHostVisibleWithData(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkBufferUsageFlags usage,
        std::span<const std::uint8_t> data,
        BufferOps bufferOps = {}
    );

    [[nodiscard]]
    static BufferUploadResult createHostVisibleWithData(
        const VulkanDevice& device,
        VkBufferUsageFlags usage,
        std::span<const std::uint8_t> data
    );

    [[nodiscard]]
    static BatchedBufferUploadResult createBatchedDeviceLocalWithData(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkQueue queue,
        VkCommandPool commandPool,
        std::span<const BatchedBufferUploadRequest> requests,
        BufferOps bufferOps = {},
        BufferUploadOps uploadOps = {}
    );

    [[nodiscard]]
    static BatchedBufferUploadResult createBatchedDeviceLocalWithData(
        VulkanDevice& device,
        VulkanCommandPool& commandPool,
        std::span<const BatchedBufferUploadRequest> requests
    );

    [[nodiscard]]
    static BufferReadbackResult readbackBufferData(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkQueue queue,
        VkCommandPool commandPool,
        const VulkanBuffer& sourceBuffer,
        BufferOps bufferOps = {},
        BufferUploadOps uploadOps = {}
    );

    [[nodiscard]]
    static BufferReadbackResult readbackBufferData(
        VulkanDevice& device,
        VulkanCommandPool& commandPool,
        const VulkanBuffer& sourceBuffer
    );

    ~VulkanBuffer();

    VulkanBuffer(const VulkanBuffer&) = delete;
    VulkanBuffer& operator=(const VulkanBuffer&) = delete;

    VulkanBuffer(VulkanBuffer&& other) noexcept;
    VulkanBuffer& operator=(VulkanBuffer&& other) noexcept;

    [[nodiscard]]
    bool uploadHostData(
        std::span<const std::uint8_t> data,
        std::string& error,
        VkDeviceSize dstOffset = 0
    );

    /// Lazily maps the entire HOST_VISIBLE | HOST_COHERENT buffer once and copies
    /// `data` into the persistent mapping without per-call vkMapMemory/vkUnmapMemory.
    /// Automatically unmapped when the VulkanBuffer is destroyed or moved over.
    [[nodiscard]]
    bool uploadHostDataPersistent(
        std::span<const std::uint8_t> data,
        std::string& error,
        VkDeviceSize dstOffset = 0
    );

    [[nodiscard]]
    VkBuffer handle() const noexcept;

    [[nodiscard]]
    VkDeviceMemory memory() const noexcept;

    [[nodiscard]]
    VkDevice device() const noexcept;

    [[nodiscard]]
    VkDeviceSize size() const noexcept;

    [[nodiscard]]
    VkMemoryPropertyFlags memoryProperties() const noexcept;

private:
    VulkanBuffer(
        VkDevice device,
        VkBuffer buffer,
        VkDeviceMemory memory,
        VkDeviceSize size,
        VkMemoryPropertyFlags memoryProperties,
        BufferOps ops
    ) noexcept;

    void release() noexcept;
    void abandonWithoutDestroy() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    VkMemoryPropertyFlags memory_properties_ = 0;
    void* persistent_mapped_ = nullptr;
    BufferOps ops_{};
};

struct BufferUploadResult {
    BufferUploadStatus status = BufferUploadStatus::Error;
    std::optional<VulkanBuffer> buffer;
    std::optional<RetainedInFlightUpload> retained_in_flight;
    std::string error;
};

struct BatchedBufferUploadRequest {
    VkBufferUsageFlags usage = 0;
    std::span<const std::uint8_t> data;
};

struct BatchedBufferUploadResult {
    BufferUploadStatus status = BufferUploadStatus::Error;
    std::vector<VulkanBuffer> buffers;
    std::vector<RetainedInFlightUpload> retained_in_flight;
    std::string error;
};

struct BufferReadbackResult {
    BufferUploadStatus status = BufferUploadStatus::Error;
    std::vector<std::uint8_t> data;
    std::string error;
};

} // namespace offroad::renderer
