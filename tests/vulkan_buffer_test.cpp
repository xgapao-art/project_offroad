#include "renderer/VulkanBuffer.hpp"
#include "renderer/VulkanCommandPool.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace offroad::renderer;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

VkPhysicalDevice fakePhysicalDevice(std::uintptr_t id) {
    return reinterpret_cast<VkPhysicalDevice>(id);
}

VkDevice fakeDevice(std::uintptr_t id) {
    return reinterpret_cast<VkDevice>(id);
}

VkQueue fakeQueue(std::uintptr_t id) {
    return reinterpret_cast<VkQueue>(id);
}

VkCommandPool fakeCommandPool(std::uintptr_t id) {
    return reinterpret_cast<VkCommandPool>(id);
}

struct BufferMockTracker {
    int create_buffer_calls = 0;
    int destroy_buffer_calls = 0;
    int allocate_memory_calls = 0;
    int free_memory_calls = 0;
    int bind_calls = 0;
    int map_calls = 0;
    int unmap_calls = 0;

    int alloc_cmd_calls = 0;
    int free_cmd_calls = 0;
    int copy_calls = 0;
    int create_fence_calls = 0;
    int destroy_fence_calls = 0;
    int submit_calls = 0;
    int wait_fence_calls = 0;
    int queue_wait_idle_calls = 0;
    int device_wait_idle_calls = 0;

    std::vector<std::string> destroy_order;
    std::vector<VkBufferUsageFlags> created_usages;
    std::vector<VkMemoryPropertyFlags> allocated_mem_props;
    std::vector<std::uint8_t> mapped_storage;
    VkBufferCopy last_copy_region{};

    VkPhysicalDeviceMemoryProperties mem_props{};
    VkResult next_create_buffer_result = VK_SUCCESS;
    bool return_null_buffer = false;
    VkResult next_alloc_memory_result = VK_SUCCESS;
    bool return_null_memory = false;
    VkResult next_bind_result = VK_SUCCESS;
    VkResult next_map_result = VK_SUCCESS;
    VkResult next_submit_result = VK_SUCCESS;
    VkResult next_wait_result = VK_SUCCESS;
    VkResult next_queue_wait_idle_result = VK_SUCCESS;
    VkResult next_device_wait_idle_result = VK_SUCCESS;

    std::uintptr_t next_buf_id = 0x1000;
    std::uintptr_t next_mem_id = 0x2000;

    static BufferMockTracker*& active() {
        static BufferMockTracker* ptr = nullptr;
        return ptr;
    }
};

void initDefaultMemProps(BufferMockTracker& t) {
    t.mem_props = VkPhysicalDeviceMemoryProperties{};
    t.mem_props.memoryTypeCount = 2;
    t.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    t.mem_props.memoryTypes[1].propertyFlags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
}

void mockGetPhysMemProps(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* pProperties) {
    *pProperties = BufferMockTracker::active()->mem_props;
}

VkResult mockCreateBuffer(
    VkDevice,
    const VkBufferCreateInfo* pCreateInfo,
    const VkAllocationCallbacks*,
    VkBuffer* pBuffer
) {
    auto* t = BufferMockTracker::active();
    ++t->create_buffer_calls;
    t->created_usages.push_back(pCreateInfo->usage);
    if (t->next_create_buffer_result != VK_SUCCESS) {
        *pBuffer = VK_NULL_HANDLE;
        return t->next_create_buffer_result;
    }
    if (t->return_null_buffer) {
        *pBuffer = VK_NULL_HANDLE;
        return VK_SUCCESS;
    }
    *pBuffer = reinterpret_cast<VkBuffer>(++t->next_buf_id);
    return VK_SUCCESS;
}

void mockDestroyBuffer(VkDevice, VkBuffer, const VkAllocationCallbacks*) {
    auto* t = BufferMockTracker::active();
    ++t->destroy_buffer_calls;
    t->destroy_order.push_back("destroy_buffer");
}

void mockGetBufferMemReqs(VkDevice, VkBuffer, VkMemoryRequirements* pMemoryRequirements) {
    pMemoryRequirements->size = 256;
    pMemoryRequirements->alignment = 16;
    pMemoryRequirements->memoryTypeBits = 0x3u;
}

VkResult mockAllocateMemory(
    VkDevice,
    const VkMemoryAllocateInfo* pAllocateInfo,
    const VkAllocationCallbacks*,
    VkDeviceMemory* pMemory
) {
    auto* t = BufferMockTracker::active();
    ++t->allocate_memory_calls;
    t->allocated_mem_props.push_back(
        t->mem_props.memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags
    );
    if (t->next_alloc_memory_result != VK_SUCCESS) {
        *pMemory = VK_NULL_HANDLE;
        return t->next_alloc_memory_result;
    }
    if (t->return_null_memory) {
        *pMemory = VK_NULL_HANDLE;
        return VK_SUCCESS;
    }
    *pMemory = reinterpret_cast<VkDeviceMemory>(++t->next_mem_id);
    return VK_SUCCESS;
}

void mockFreeMemory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
    auto* t = BufferMockTracker::active();
    ++t->free_memory_calls;
    t->destroy_order.push_back("free_memory");
}

VkResult mockBindBufferMemory(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) {
    auto* t = BufferMockTracker::active();
    ++t->bind_calls;
    return t->next_bind_result;
}

VkResult mockMapMemory(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize size, VkMemoryMapFlags, void** ppData) {
    auto* t = BufferMockTracker::active();
    ++t->map_calls;
    if (t->next_map_result != VK_SUCCESS) {
        *ppData = nullptr;
        return t->next_map_result;
    }
    t->mapped_storage.assign(static_cast<std::size_t>(size), 0);
    *ppData = t->mapped_storage.data();
    return VK_SUCCESS;
}

void mockUnmapMemory(VkDevice, VkDeviceMemory) {
    ++BufferMockTracker::active()->unmap_calls;
}

VkResult mockAllocCmds(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer* pCmds) {
    ++BufferMockTracker::active()->alloc_cmd_calls;
    *pCmds = reinterpret_cast<VkCommandBuffer>(0x5001);
    return VK_SUCCESS;
}

void mockFreeCmds(VkDevice, VkCommandPool, std::uint32_t, const VkCommandBuffer*) {
    ++BufferMockTracker::active()->free_cmd_calls;
}

VkResult mockBeginCmd(VkCommandBuffer, const VkCommandBufferBeginInfo*) { return VK_SUCCESS; }
VkResult mockEndCmd(VkCommandBuffer) { return VK_SUCCESS; }

void mockCmdCopyBuffer(VkCommandBuffer, VkBuffer, VkBuffer, std::uint32_t, const VkBufferCopy* pRegions) {
    auto* t = BufferMockTracker::active();
    ++t->copy_calls;
    t->last_copy_region = pRegions[0];
}

VkResult mockCreateFence(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* pFence) {
    ++BufferMockTracker::active()->create_fence_calls;
    *pFence = reinterpret_cast<VkFence>(0x6001);
    return VK_SUCCESS;
}

void mockDestroyFence(VkDevice, VkFence, const VkAllocationCallbacks*) {
    ++BufferMockTracker::active()->destroy_fence_calls;
}

VkResult mockWaitFences(VkDevice, std::uint32_t, const VkFence*, VkBool32, std::uint64_t) {
    auto* t = BufferMockTracker::active();
    ++t->wait_fence_calls;
    return t->next_wait_result;
}

VkResult mockQueueSubmit(VkQueue, std::uint32_t, const VkSubmitInfo*, VkFence) {
    auto* t = BufferMockTracker::active();
    ++t->submit_calls;
    return t->next_submit_result;
}

VkResult mockQueueWaitIdle(VkQueue) {
    auto* t = BufferMockTracker::active();
    ++t->queue_wait_idle_calls;
    return t->next_queue_wait_idle_result;
}

VkResult mockDeviceWaitIdle(VkDevice) {
    auto* t = BufferMockTracker::active();
    ++t->device_wait_idle_calls;
    return t->next_device_wait_idle_result;
}

BufferOps makeBufferOps() {
    BufferOps ops{};
    ops.get_physical_device_memory_properties = mockGetPhysMemProps;
    ops.create_buffer = mockCreateBuffer;
    ops.destroy_buffer = mockDestroyBuffer;
    ops.get_buffer_memory_requirements = mockGetBufferMemReqs;
    ops.allocate_memory = mockAllocateMemory;
    ops.free_memory = mockFreeMemory;
    ops.bind_buffer_memory = mockBindBufferMemory;
    ops.map_memory = mockMapMemory;
    ops.unmap_memory = mockUnmapMemory;
    return ops;
}

BufferUploadOps makeUploadOps() {
    BufferUploadOps ops{};
    ops.allocate_command_buffers = mockAllocCmds;
    ops.free_command_buffers = mockFreeCmds;
    ops.begin_command_buffer = mockBeginCmd;
    ops.end_command_buffer = mockEndCmd;
    ops.cmd_copy_buffer = mockCmdCopyBuffer;
    ops.create_fence = mockCreateFence;
    ops.destroy_fence = mockDestroyFence;
    ops.wait_for_fences = mockWaitFences;
    ops.queue_submit = mockQueueSubmit;
    ops.queue_wait_idle = mockQueueWaitIdle;
    ops.device_wait_idle = mockDeviceWaitIdle;
    return ops;
}

void testCreateMoveAndDestructionOrder() {
    BufferMockTracker tracker{};
    initDefaultMemProps(tracker);
    BufferMockTracker::active() = &tracker;
    std::string error = "stale";

    {
        auto buf = VulkanBuffer::create(
            fakePhysicalDevice(1),
            fakeDevice(2),
            128,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            error,
            makeBufferOps()
        );
        CHECK(buf.has_value());
        CHECK(error.empty());
        CHECK(buf->handle() != VK_NULL_HANDLE);
        CHECK(buf->memory() != VK_NULL_HANDLE);
        CHECK(buf->size() == 128);

        const std::vector<std::uint8_t> payload = {10, 20, 30, 40};
        CHECK(buf->uploadHostData(payload, error));
        CHECK(tracker.map_calls == 1);
        CHECK(tracker.unmap_calls == 1);
        CHECK(tracker.mapped_storage == payload);

        // Overflow / out-of-range check
        CHECK(!buf->uploadHostData(payload, error, 126));
        CHECK(!buf->uploadHostData(payload, error, std::numeric_limits<VkDeviceSize>::max()));

        VulkanBuffer moved(std::move(*buf));
        CHECK(buf->handle() == VK_NULL_HANDLE);
        CHECK(buf->memory() == VK_NULL_HANDLE);
        CHECK(buf->size() == 0);
        CHECK(!buf->uploadHostData(payload, error));
        CHECK(!error.empty());
        CHECK(moved.handle() != VK_NULL_HANDLE);

        // Move assignment replacing an already-initialized buffer destroys the old one
        auto other = VulkanBuffer::create(
            fakePhysicalDevice(1),
            fakeDevice(2),
            64,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            error,
            makeBufferOps()
        );
        CHECK(other.has_value());
        moved = std::move(*other);
        CHECK(tracker.destroy_buffer_calls == 1);
        CHECK(tracker.free_memory_calls == 1);
        CHECK(moved.size() == 64);

        auto* selfPtr = &moved;
        moved = std::move(*selfPtr);
        CHECK(moved.handle() != VK_NULL_HANDLE);
    }

    CHECK(tracker.destroy_buffer_calls == 2);
    CHECK(tracker.free_memory_calls == 2);
    CHECK(tracker.destroy_order.size() == 4);
    CHECK(tracker.destroy_order[0] == "destroy_buffer");
    CHECK(tracker.destroy_order[1] == "free_memory");
}

void testNonCoherentMemoryAndValidation() {
    // 1. Non-coherent HOST_VISIBLE memory rejected by uploadHostData
    {
        BufferMockTracker tracker{};
        tracker.mem_props = VkPhysicalDeviceMemoryProperties{};
        tracker.mem_props.memoryTypeCount = 1;
        tracker.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        BufferMockTracker::active() = &tracker;
        std::string error;

        auto buf = VulkanBuffer::create(
            fakePhysicalDevice(1),
            fakeDevice(2),
            64,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            error,
            makeBufferOps()
        );
        CHECK(buf.has_value());
        CHECK(buf->memoryProperties() == VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        const std::vector<std::uint8_t> payload = {1, 2, 3, 4};
        CHECK(!buf->uploadHostData(payload, error));
        CHECK(error.find("HOST_COHERENT") != std::string::npos);
        CHECK(tracker.map_calls == 0);
    }

    // 2. Zero size, null handle on VK_SUCCESS, and empty upload data
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        BufferMockTracker::active() = &tracker;
        std::string error;

        CHECK(!VulkanBuffer::create(
            fakePhysicalDevice(1), fakeDevice(2), 0,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            error, makeBufferOps()
        ).has_value());

        tracker.return_null_buffer = true;
        CHECK(!VulkanBuffer::create(
            fakePhysicalDevice(1), fakeDevice(2), 64,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            error, makeBufferOps()
        ).has_value());
        CHECK(tracker.destroy_buffer_calls == 0);

        tracker.return_null_buffer = false;
        tracker.return_null_memory = true;
        CHECK(!VulkanBuffer::create(
            fakePhysicalDevice(1), fakeDevice(2), 64,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            error, makeBufferOps()
        ).has_value());
        CHECK(tracker.destroy_buffer_calls == 1);
        CHECK(tracker.free_memory_calls == 0);

        const auto emptyRes = VulkanBuffer::createDeviceLocalWithData(
            fakePhysicalDevice(1), fakeDevice(2), fakeQueue(3), fakeCommandPool(4),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, {}, makeBufferOps(), makeUploadOps()
        );
        CHECK(emptyRes.status == BufferUploadStatus::Error);
        CHECK(!emptyRes.buffer.has_value());
    }
}

void testPartialCreationFailureCleanup() {
    // 1. No matching memory type -> buffer destroyed, memory not freed
    {
        BufferMockTracker tracker{};
        tracker.mem_props.memoryTypeCount = 0;
        BufferMockTracker::active() = &tracker;
        std::string error;
        CHECK(!VulkanBuffer::create(
            fakePhysicalDevice(1), fakeDevice(2), 64,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            error, makeBufferOps()
        ).has_value());
        CHECK(tracker.destroy_buffer_calls == 1);
        CHECK(tracker.free_memory_calls == 0);
    }

    // 2. vkAllocateMemory failure -> buffer destroyed, memory not freed
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        tracker.next_alloc_memory_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        BufferMockTracker::active() = &tracker;
        std::string error;
        CHECK(!VulkanBuffer::create(
            fakePhysicalDevice(1), fakeDevice(2), 64,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            error, makeBufferOps()
        ).has_value());
        CHECK(tracker.destroy_buffer_calls == 1);
        CHECK(tracker.free_memory_calls == 0);
    }

    // 3. vkBindBufferMemory failure -> both destroyed/freed once in order
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        tracker.next_bind_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        BufferMockTracker::active() = &tracker;
        std::string error;
        CHECK(!VulkanBuffer::create(
            fakePhysicalDevice(1), fakeDevice(2), 64,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            error, makeBufferOps()
        ).has_value());
        CHECK(tracker.destroy_buffer_calls == 1);
        CHECK(tracker.free_memory_calls == 1);
        CHECK(tracker.destroy_order[0] == "destroy_buffer");
        CHECK(tracker.destroy_order[1] == "free_memory");
    }
}

void testStagingUploadAndFailures() {
    // 1. Successful device-local staging upload
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        BufferMockTracker::active() = &tracker;
        const std::vector<std::uint8_t> data = {1, 2, 3, 4, 5, 6};

        auto res = VulkanBuffer::createDeviceLocalWithData(
            fakePhysicalDevice(1),
            fakeDevice(2),
            fakeQueue(3),
            fakeCommandPool(4),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            data,
            makeBufferOps(),
            makeUploadOps()
        );
        CHECK(res.status == BufferUploadStatus::Succeeded);
        CHECK(res.buffer.has_value());
        CHECK(!res.retained_in_flight.has_value());
        CHECK(res.error.empty());
        CHECK(tracker.create_buffer_calls == 2);
        CHECK(tracker.created_usages[0] == VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        CHECK(tracker.created_usages[1] ==
              (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
        CHECK(tracker.copy_calls == 1);
        CHECK(tracker.last_copy_region.size == 6);
        CHECK(tracker.submit_calls == 1);
        CHECK(tracker.wait_fence_calls == 1);
        CHECK(tracker.destroy_fence_calls == 1);
        CHECK(tracker.free_cmd_calls == 1);
        // Staging buffer already destroyed; destination still alive
        CHECK(tracker.destroy_buffer_calls == 1);
        CHECK(tracker.free_memory_calls == 1);
    }

    // 2. Submit failure cleans up staging, destination, fence, and command buffer
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        tracker.next_submit_result = VK_ERROR_DEVICE_LOST;
        BufferMockTracker::active() = &tracker;
        const std::vector<std::uint8_t> data = {1, 2, 3, 4};

        auto res = VulkanBuffer::createDeviceLocalWithData(
            fakePhysicalDevice(1),
            fakeDevice(2),
            fakeQueue(3),
            fakeCommandPool(4),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            data,
            makeBufferOps(),
            makeUploadOps()
        );
        CHECK(res.status == BufferUploadStatus::DeviceLost);
        CHECK(!res.buffer.has_value());
        CHECK(!res.error.empty());
        CHECK(tracker.destroy_fence_calls == 1);
        CHECK(tracker.free_cmd_calls == 1);
        CHECK(tracker.destroy_buffer_calls == 2);
        CHECK(tracker.free_memory_calls == 2);
    }

    // 3. Post-submit wait failure: VK_ERROR_DEVICE_LOST skips idle calls and cleans up
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        tracker.next_wait_result = VK_ERROR_DEVICE_LOST;
        BufferMockTracker::active() = &tracker;
        const std::vector<std::uint8_t> data = {1, 2, 3, 4};

        auto res = VulkanBuffer::createDeviceLocalWithData(
            fakePhysicalDevice(1), fakeDevice(2), fakeQueue(3), fakeCommandPool(4),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, data, makeBufferOps(), makeUploadOps()
        );
        CHECK(res.status == BufferUploadStatus::DeviceLost);
        CHECK(res.error.find("VK_ERROR_DEVICE_LOST") != std::string::npos);
        CHECK(tracker.queue_wait_idle_calls == 0);
        CHECK(tracker.device_wait_idle_calls == 0);
        CHECK(tracker.destroy_fence_calls == 1);
        CHECK(tracker.free_cmd_calls == 1);
        CHECK(tracker.destroy_buffer_calls == 2);
        CHECK(tracker.free_memory_calls == 2);
    }

    // 4. Post-submit VK_TIMEOUT + queue_wait_idle == VK_SUCCESS -> skips device_wait_idle, cleans up
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        tracker.next_wait_result = VK_TIMEOUT;
        tracker.next_queue_wait_idle_result = VK_SUCCESS;
        BufferMockTracker::active() = &tracker;
        const std::vector<std::uint8_t> data = {1, 2, 3, 4};

        auto res = VulkanBuffer::createDeviceLocalWithData(
            fakePhysicalDevice(1), fakeDevice(2), fakeQueue(3), fakeCommandPool(4),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, data, makeBufferOps(), makeUploadOps()
        );
        CHECK(res.status == BufferUploadStatus::Error);
        CHECK(tracker.queue_wait_idle_calls == 1);
        CHECK(tracker.device_wait_idle_calls == 0);
        CHECK(tracker.destroy_fence_calls == 1);
        CHECK(tracker.free_cmd_calls == 1);
        CHECK(tracker.destroy_buffer_calls == 2);
        CHECK(tracker.free_memory_calls == 2);
    }

    // 5. Post-submit VK_TIMEOUT + queue_wait_idle failure + device_wait_idle == VK_SUCCESS -> cleans up
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        tracker.next_wait_result = VK_TIMEOUT;
        tracker.next_queue_wait_idle_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        tracker.next_device_wait_idle_result = VK_SUCCESS;
        BufferMockTracker::active() = &tracker;
        const std::vector<std::uint8_t> data = {1, 2, 3, 4};

        auto res = VulkanBuffer::createDeviceLocalWithData(
            fakePhysicalDevice(1), fakeDevice(2), fakeQueue(3), fakeCommandPool(4),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, data, makeBufferOps(), makeUploadOps()
        );
        CHECK(res.status == BufferUploadStatus::Error);
        CHECK(tracker.queue_wait_idle_calls == 1);
        CHECK(tracker.device_wait_idle_calls == 1);
        CHECK(tracker.destroy_fence_calls == 1);
        CHECK(tracker.free_cmd_calls == 1);
        CHECK(tracker.destroy_buffer_calls == 2);
        CHECK(tracker.free_memory_calls == 2);
    }

    // 6. Post-submit VK_TIMEOUT + queue_wait_idle failure + device_wait_idle == DEVICE_LOST -> cleans up
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        tracker.next_wait_result = VK_TIMEOUT;
        tracker.next_queue_wait_idle_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        tracker.next_device_wait_idle_result = VK_ERROR_DEVICE_LOST;
        BufferMockTracker::active() = &tracker;
        const std::vector<std::uint8_t> data = {1, 2, 3, 4};

        auto res = VulkanBuffer::createDeviceLocalWithData(
            fakePhysicalDevice(1), fakeDevice(2), fakeQueue(3), fakeCommandPool(4),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, data, makeBufferOps(), makeUploadOps()
        );
        CHECK(res.status == BufferUploadStatus::DeviceLost);
        CHECK(tracker.queue_wait_idle_calls == 1);
        CHECK(tracker.device_wait_idle_calls == 1);
        CHECK(tracker.destroy_fence_calls == 1);
        CHECK(tracker.free_cmd_calls == 1);
        CHECK(tracker.destroy_buffer_calls == 2);
        CHECK(tracker.free_memory_calls == 2);
    }

    // 7. All three waits fail without DEVICE_LOST -> SessionFatalInFlight, retains handles, no destruction
    {
        BufferMockTracker tracker{};
        initDefaultMemProps(tracker);
        tracker.next_wait_result = VK_TIMEOUT;
        tracker.next_queue_wait_idle_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        tracker.next_device_wait_idle_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        BufferMockTracker::active() = &tracker;
        const std::vector<std::uint8_t> data = {1, 2, 3, 4};

        auto res = VulkanBuffer::createDeviceLocalWithData(
            fakePhysicalDevice(1), fakeDevice(2), fakeQueue(3), fakeCommandPool(4),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, data, makeBufferOps(), makeUploadOps()
        );
        CHECK(res.status == BufferUploadStatus::SessionFatalInFlight);
        CHECK(!res.buffer.has_value());
        CHECK(res.retained_in_flight.has_value());
        CHECK(res.retained_in_flight->staging_buffer != VK_NULL_HANDLE);
        CHECK(res.retained_in_flight->staging_memory != VK_NULL_HANDLE);
        CHECK(res.retained_in_flight->destination_buffer != VK_NULL_HANDLE);
        CHECK(res.retained_in_flight->destination_memory != VK_NULL_HANDLE);
        CHECK(res.retained_in_flight->command_buffer != VK_NULL_HANDLE);
        CHECK(res.retained_in_flight->fence != VK_NULL_HANDLE);
        CHECK(tracker.queue_wait_idle_calls == 1);
        CHECK(tracker.device_wait_idle_calls == 1);
        CHECK(tracker.destroy_fence_calls == 0);
        CHECK(tracker.free_cmd_calls == 0);
        CHECK(tracker.destroy_buffer_calls == 0);
        CHECK(tracker.free_memory_calls == 0);
    }

    // 8. Fatal-session guard on VulkanCommandPool prevents subsequent reset & skips destroy_command_pool
    {
        static int poolDestroyCalls = 0;
        static int cmdResetCalls = 0;
        poolDestroyCalls = 0;
        cmdResetCalls = 0;

        CommandPoolOps poolOps{};
        poolOps.create_command_pool = [](VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool* p) {
            *p = reinterpret_cast<VkCommandPool>(0x7777);
            return VK_SUCCESS;
        };
        poolOps.destroy_command_pool = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) {
            ++poolDestroyCalls;
        };
        poolOps.allocate_command_buffers = [](VkDevice, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* out) {
            for (std::uint32_t i = 0; i < info->commandBufferCount; ++i) {
                out[i] = reinterpret_cast<VkCommandBuffer>(static_cast<std::uintptr_t>(0x8000 + i));
            }
            return VK_SUCCESS;
        };
        poolOps.reset_command_buffer = [](VkCommandBuffer, VkCommandBufferResetFlags) {
            ++cmdResetCalls;
            return VK_SUCCESS;
        };

        std::string err;
        {
            auto pool = VulkanCommandPool::create(fakeDevice(2), 0, 2, err, poolOps);
            CHECK(pool.has_value());
            pool->markSessionFatalInFlight();
            CHECK(pool->isSessionFatalInFlight());
            CHECK(!pool->resetCommandBuffer(0, err));
            CHECK(cmdResetCalls == 0);
        }
        CHECK(poolDestroyCalls == 0);
    }
}

} // namespace

int main() {
    testCreateMoveAndDestructionOrder();
    testNonCoherentMemoryAndValidation();
    testPartialCreationFailureCleanup();
    testStagingUploadAndFailures();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanBuffer tests passed.\n";
    return 0;
}
