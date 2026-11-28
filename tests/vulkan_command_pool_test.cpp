#include "renderer/VulkanCommandPool.hpp"

#include <cstdint>
#include <iostream>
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

VkDevice fakeDevice(std::uintptr_t id) {
    return reinterpret_cast<VkDevice>(id);
}

struct CommandPoolMockTracker {
    int create_calls = 0;
    int destroy_calls = 0;
    int allocate_calls = 0;
    int reset_calls = 0;

    VkDevice last_create_device = VK_NULL_HANDLE;
    VkCommandPoolCreateFlags last_create_flags = 0;
    std::uint32_t last_queue_family = 0;

    VkDevice last_destroy_device = VK_NULL_HANDLE;
    VkCommandPool last_destroyed_pool = VK_NULL_HANDLE;
    std::vector<VkCommandPool> destroyed_pools;

    VkCommandPool last_alloc_pool = VK_NULL_HANDLE;
    VkCommandBufferLevel last_alloc_level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    std::uint32_t last_alloc_count = 0;

    VkCommandBuffer last_reset_buffer = VK_NULL_HANDLE;
    VkCommandBufferResetFlags last_reset_flags = 0xFFFFFFFFu;

    VkResult next_create_result = VK_SUCCESS;
    bool return_null_pool = false;
    VkResult next_alloc_result = VK_SUCCESS;
    int null_alloc_index = -1;
    VkResult next_reset_result = VK_SUCCESS;

    std::uintptr_t next_pool_id = 0x3000;

    static CommandPoolMockTracker*& active() {
        static CommandPoolMockTracker* ptr = nullptr;
        return ptr;
    }
};

VkResult mockCreateCommandPool(
    VkDevice device,
    const VkCommandPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* /*pAllocator*/,
    VkCommandPool* pCommandPool
) {
    auto* t = CommandPoolMockTracker::active();
    ++t->create_calls;
    t->last_create_device = device;
    t->last_create_flags = pCreateInfo->flags;
    t->last_queue_family = pCreateInfo->queueFamilyIndex;

    if (t->next_create_result != VK_SUCCESS) {
        *pCommandPool = VK_NULL_HANDLE;
        return t->next_create_result;
    }

    if (t->return_null_pool) {
        *pCommandPool = VK_NULL_HANDLE;
        return VK_SUCCESS;
    }

    ++t->next_pool_id;
    *pCommandPool = reinterpret_cast<VkCommandPool>(t->next_pool_id);
    return VK_SUCCESS;
}

void mockDestroyCommandPool(
    VkDevice device,
    VkCommandPool commandPool,
    const VkAllocationCallbacks* /*pAllocator*/
) {
    auto* t = CommandPoolMockTracker::active();
    ++t->destroy_calls;
    t->last_destroy_device = device;
    t->last_destroyed_pool = commandPool;
    t->destroyed_pools.push_back(commandPool);
}

VkResult mockAllocateCommandBuffers(
    VkDevice /*device*/,
    const VkCommandBufferAllocateInfo* pAllocateInfo,
    VkCommandBuffer* pCommandBuffers
) {
    auto* t = CommandPoolMockTracker::active();
    ++t->allocate_calls;
    t->last_alloc_pool = pAllocateInfo->commandPool;
    t->last_alloc_level = pAllocateInfo->level;
    t->last_alloc_count = pAllocateInfo->commandBufferCount;

    if (t->next_alloc_result != VK_SUCCESS) {
        return t->next_alloc_result;
    }

    for (std::uint32_t i = 0; i < pAllocateInfo->commandBufferCount; ++i) {
        if (static_cast<int>(i) == t->null_alloc_index) {
            pCommandBuffers[i] = VK_NULL_HANDLE;
        } else {
            pCommandBuffers[i] = reinterpret_cast<VkCommandBuffer>(
                static_cast<std::uintptr_t>(0x4000 + i + 1)
            );
        }
    }
    return VK_SUCCESS;
}

VkResult mockResetCommandBuffer(
    VkCommandBuffer commandBuffer,
    VkCommandBufferResetFlags flags
) {
    auto* t = CommandPoolMockTracker::active();
    ++t->reset_calls;
    t->last_reset_buffer = commandBuffer;
    t->last_reset_flags = flags;
    return t->next_reset_result;
}

CommandPoolOps makeMockOps() {
    CommandPoolOps ops{};
    ops.create_command_pool = mockCreateCommandPool;
    ops.destroy_command_pool = mockDestroyCommandPool;
    ops.allocate_command_buffers = mockAllocateCommandBuffers;
    ops.reset_command_buffer = mockResetCommandBuffer;
    return ops;
}

void testValidCreationAndDestruction() {
    CommandPoolMockTracker tracker{};
    CommandPoolMockTracker::active() = &tracker;
    const VkDevice dev = fakeDevice(0x101);
    const std::uint32_t queueFamily = 3;
    const std::uint32_t bufferCount = 2;

    VkCommandPool createdPool = VK_NULL_HANDLE;
    {
        std::string error = "stale";
        auto pool = VulkanCommandPool::create(dev, queueFamily, bufferCount, error, makeMockOps());
        CHECK(pool.has_value());
        CHECK(error.empty());

        CHECK(tracker.create_calls == 1);
        CHECK(tracker.allocate_calls == 1);
        CHECK(tracker.destroy_calls == 0);

        CHECK(tracker.last_create_device == dev);
        CHECK(tracker.last_create_flags == VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
        CHECK((tracker.last_create_flags & VK_COMMAND_POOL_CREATE_TRANSIENT_BIT) == 0);
        CHECK(tracker.last_queue_family == queueFamily);

        CHECK(tracker.last_alloc_pool == pool->handle());
        CHECK(tracker.last_alloc_level == VK_COMMAND_BUFFER_LEVEL_PRIMARY);
        CHECK(tracker.last_alloc_count == bufferCount);

        createdPool = pool->handle();
        CHECK(createdPool != VK_NULL_HANDLE);
        CHECK(pool->device() == dev);
        CHECK(pool->queueFamilyIndex() == queueFamily);
        CHECK(pool->commandBufferCount() == bufferCount);
        CHECK(pool->commandBuffers().size() == bufferCount);
        CHECK(pool->commandBuffer(0) != VK_NULL_HANDLE);
        CHECK(pool->commandBuffer(1) != VK_NULL_HANDLE);
        CHECK(pool->commandBuffer(0) != pool->commandBuffer(1));
        CHECK(pool->commandBuffer(2) == VK_NULL_HANDLE);
    }

    CHECK(tracker.destroy_calls == 1);
    CHECK(tracker.last_destroy_device == dev);
    CHECK(tracker.last_destroyed_pool == createdPool);
}

void testValidationAndMissingOps() {
    CommandPoolMockTracker tracker{};
    CommandPoolMockTracker::active() = &tracker;
    std::string error;

    CHECK(!VulkanCommandPool::create(VK_NULL_HANDLE, 0, 2, error, makeMockOps()).has_value());
    CHECK(!error.empty());

    CHECK(!VulkanCommandPool::create(fakeDevice(1), 0, 0, error, makeMockOps()).has_value());
    CHECK(!error.empty());

    {
        auto ops = makeMockOps();
        ops.create_command_pool = nullptr;
        CHECK(!VulkanCommandPool::create(fakeDevice(1), 0, 2, error, ops).has_value());
        CHECK(!error.empty());
    }
    {
        auto ops = makeMockOps();
        ops.destroy_command_pool = nullptr;
        CHECK(!VulkanCommandPool::create(fakeDevice(1), 0, 2, error, ops).has_value());
        CHECK(!error.empty());
    }
    {
        auto ops = makeMockOps();
        ops.allocate_command_buffers = nullptr;
        CHECK(!VulkanCommandPool::create(fakeDevice(1), 0, 2, error, ops).has_value());
        CHECK(!error.empty());
    }
    {
        auto ops = makeMockOps();
        ops.reset_command_buffer = nullptr;
        CHECK(!VulkanCommandPool::create(fakeDevice(1), 0, 2, error, ops).has_value());
        CHECK(!error.empty());
    }

    CHECK(tracker.create_calls == 0);
    CHECK(tracker.allocate_calls == 0);
    CHECK(tracker.destroy_calls == 0);
}

void testPoolCreationFailures() {
    {
        CommandPoolMockTracker tracker{};
        tracker.next_create_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        CommandPoolMockTracker::active() = &tracker;

        std::string error;
        auto pool = VulkanCommandPool::create(fakeDevice(1), 0, 2, error, makeMockOps());
        CHECK(!pool.has_value());
        CHECK(!error.empty());
        CHECK(tracker.create_calls == 1);
        CHECK(tracker.allocate_calls == 0);
        CHECK(tracker.destroy_calls == 0);
    }
    {
        CommandPoolMockTracker tracker{};
        tracker.return_null_pool = true;
        CommandPoolMockTracker::active() = &tracker;

        std::string error;
        auto pool = VulkanCommandPool::create(fakeDevice(1), 0, 2, error, makeMockOps());
        CHECK(!pool.has_value());
        CHECK(!error.empty());
        CHECK(tracker.create_calls == 1);
        CHECK(tracker.allocate_calls == 0);
        CHECK(tracker.destroy_calls == 0);
    }
}

void testAllocationFailuresAndNullOutputs() {
    {
        CommandPoolMockTracker tracker{};
        tracker.next_alloc_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        CommandPoolMockTracker::active() = &tracker;

        std::string error;
        auto pool = VulkanCommandPool::create(fakeDevice(1), 0, 2, error, makeMockOps());
        CHECK(!pool.has_value());
        CHECK(!error.empty());
        CHECK(tracker.create_calls == 1);
        CHECK(tracker.allocate_calls == 1);
        CHECK(tracker.destroy_calls == 1);
    }
    {
        CommandPoolMockTracker tracker{};
        tracker.null_alloc_index = 1;
        CommandPoolMockTracker::active() = &tracker;

        std::string error;
        auto pool = VulkanCommandPool::create(fakeDevice(1), 0, 3, error, makeMockOps());
        CHECK(!pool.has_value());
        CHECK(error.find("[1]") != std::string::npos);
        CHECK(tracker.create_calls == 1);
        CHECK(tracker.allocate_calls == 1);
        CHECK(tracker.destroy_calls == 1);
    }
}

void testResetCommandBuffer() {
    CommandPoolMockTracker tracker{};
    CommandPoolMockTracker::active() = &tracker;
    std::string error;

    auto pool = VulkanCommandPool::create(fakeDevice(1), 0, 2, error, makeMockOps());
    CHECK(pool.has_value());

    error = "stale";
    CHECK(pool->resetCommandBuffer(1, error));
    CHECK(error.empty());
    CHECK(tracker.reset_calls == 1);
    CHECK(tracker.last_reset_buffer == pool->commandBuffer(1));
    CHECK(tracker.last_reset_flags == 0);

    tracker.next_reset_result = VK_ERROR_DEVICE_LOST;
    CHECK(!pool->resetCommandBuffer(0, error));
    CHECK(!error.empty());
    CHECK(tracker.reset_calls == 2);

    error.clear();
    CHECK(!pool->resetCommandBuffer(2, error));
    CHECK(!error.empty());
    CHECK(tracker.reset_calls == 2);

    VulkanCommandPool moved = std::move(*pool);
    error.clear();
    CHECK(!pool->resetCommandBuffer(0, error));
    CHECK(!error.empty());
    CHECK(tracker.reset_calls == 2);

    tracker.next_reset_result = VK_SUCCESS;
    CHECK(moved.resetCommandBuffer(0, error));
    CHECK(error.empty());
    CHECK(tracker.reset_calls == 3);
}

void testMoveSemantics() {
    CommandPoolMockTracker tracker{};
    CommandPoolMockTracker::active() = &tracker;
    std::string error;

    VkCommandPool firstHandle = VK_NULL_HANDLE;
    VkCommandPool secondHandle = VK_NULL_HANDLE;

    {
        auto a = VulkanCommandPool::create(fakeDevice(1), 1, 2, error, makeMockOps());
        auto b = VulkanCommandPool::create(fakeDevice(1), 2, 3, error, makeMockOps());
        CHECK(a.has_value() && b.has_value());

        firstHandle = a->handle();
        secondHandle = b->handle();
        CHECK(firstHandle != secondHandle);

        VulkanCommandPool c(std::move(*a));
        CHECK(a->handle() == VK_NULL_HANDLE);
        CHECK(a->device() == VK_NULL_HANDLE);
        CHECK(a->commandBufferCount() == 0);
        CHECK(a->commandBuffers().empty());
        CHECK(a->commandBuffer(0) == VK_NULL_HANDLE);
        CHECK(c.handle() == firstHandle);
        CHECK(c.commandBufferCount() == 2);
        CHECK(tracker.destroy_calls == 0);

        c = std::move(*b);
        CHECK(tracker.destroy_calls == 1);
        CHECK(tracker.destroyed_pools.size() == 1);
        CHECK(tracker.destroyed_pools[0] == firstHandle);
        CHECK(b->handle() == VK_NULL_HANDLE);
        CHECK(b->device() == VK_NULL_HANDLE);
        CHECK(b->commandBufferCount() == 0);
        CHECK(b->commandBuffers().empty());
        CHECK(c.handle() == secondHandle);
        CHECK(c.queueFamilyIndex() == 2);
        CHECK(c.commandBufferCount() == 3);

        // Self-move assignment must not destroy the owned pool.
        auto* selfPtr = &c;
        c = std::move(*selfPtr);
        CHECK(tracker.destroy_calls == 1);
        CHECK(c.handle() == secondHandle);
    }

    CHECK(tracker.destroy_calls == 2);
    CHECK(tracker.destroyed_pools.size() == 2);
    CHECK(tracker.destroyed_pools[1] == secondHandle);
}

} // namespace

int main() {
    testValidCreationAndDestruction();
    testValidationAndMissingOps();
    testPoolCreationFailures();
    testAllocationFailuresAndNullOutputs();
    testResetCommandBuffer();
    testMoveSemantics();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanCommandPool tests passed.\n";
    return 0;
}
