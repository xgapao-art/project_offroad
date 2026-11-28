#include "renderer/VulkanFrameSync.hpp"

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

struct SyncMockTracker {
    int total_creates = 0;
    int semaphores_created = 0;
    int semaphores_destroyed = 0;
    int fences_created = 0;
    int fences_destroyed = 0;
    int fail_on_create_index = -1;
    bool return_null_on_fail = false;
    std::vector<VkFenceCreateFlags> fence_flags;

    static SyncMockTracker*& active() {
        static SyncMockTracker* ptr = nullptr;
        return ptr;
    }
};

VkResult mockCreateSemaphore(
    VkDevice /*device*/,
    const VkSemaphoreCreateInfo* /*pCreateInfo*/,
    const VkAllocationCallbacks* /*pAllocator*/,
    VkSemaphore* pSemaphore
) {
    auto* t = SyncMockTracker::active();
    if (t->fail_on_create_index == t->total_creates) {
        *pSemaphore = VK_NULL_HANDLE;
        return t->return_null_on_fail ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    ++t->total_creates;
    ++t->semaphores_created;
    *pSemaphore = reinterpret_cast<VkSemaphore>(static_cast<std::uintptr_t>(0x1000 + t->semaphores_created));
    return VK_SUCCESS;
}

void mockDestroySemaphore(
    VkDevice /*device*/,
    VkSemaphore /*semaphore*/,
    const VkAllocationCallbacks* /*pAllocator*/
) {
    ++SyncMockTracker::active()->semaphores_destroyed;
}

VkResult mockCreateFence(
    VkDevice /*device*/,
    const VkFenceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* /*pAllocator*/,
    VkFence* pFence
) {
    auto* t = SyncMockTracker::active();
    if (t->fail_on_create_index == t->total_creates) {
        *pFence = VK_NULL_HANDLE;
        return t->return_null_on_fail ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    t->fence_flags.push_back(pCreateInfo->flags);
    ++t->total_creates;
    ++t->fences_created;
    *pFence = reinterpret_cast<VkFence>(static_cast<std::uintptr_t>(0x2000 + t->fences_created));
    return VK_SUCCESS;
}

void mockDestroyFence(
    VkDevice /*device*/,
    VkFence /*fence*/,
    const VkAllocationCallbacks* /*pAllocator*/
) {
    ++SyncMockTracker::active()->fences_destroyed;
}

SwapchainSyncOps makeMockOps() {
    return SwapchainSyncOps{
        mockCreateSemaphore,
        mockDestroySemaphore,
        mockCreateFence,
        mockDestroyFence
    };
}

void testValidCreationAndDestruction() {
    SyncMockTracker tracker;
    SyncMockTracker::active() = &tracker;
    std::string error;

    {
        auto sync = VulkanFrameSync::create(fakeDevice(1), 2, 3, error, makeMockOps());
        CHECK(sync.has_value());
        CHECK(error.empty());
        CHECK(!sync->empty());
        CHECK(sync->framesInFlight() == 2);
        CHECK(sync->swapchainImageCount() == 3);
        CHECK(sync->imageAvailableSemaphores().size() == 2);
        CHECK(sync->inFlightFences().size() == 2);
        CHECK(sync->renderFinishedSemaphores().size() == 3);
        CHECK(tracker.semaphores_created == 5);
        CHECK(tracker.fences_created == 2);
        CHECK(tracker.fence_flags.size() == 2);
        CHECK(tracker.fence_flags[0] == VK_FENCE_CREATE_SIGNALED_BIT);
        CHECK(tracker.fence_flags[1] == VK_FENCE_CREATE_SIGNALED_BIT);
        CHECK(tracker.semaphores_destroyed == 0);
        CHECK(tracker.fences_destroyed == 0);
    }

    CHECK(tracker.semaphores_destroyed == 5);
    CHECK(tracker.fences_destroyed == 2);
}

void testInvalidInputsMakeNoVulkanCalls() {
    SyncMockTracker tracker;
    SyncMockTracker::active() = &tracker;
    const auto ops = makeMockOps();
    std::string error;

    CHECK(!VulkanFrameSync::create(VK_NULL_HANDLE, 2, 3, error, ops).has_value());
    CHECK(!error.empty());

    CHECK(!VulkanFrameSync::create(fakeDevice(1), 0, 3, error, ops).has_value());
    CHECK(!error.empty());

    CHECK(!VulkanFrameSync::create(fakeDevice(1), 2, 0, error, ops).has_value());
    CHECK(!error.empty());

    SwapchainSyncOps badOps = ops;
    badOps.create_semaphore = nullptr;
    CHECK(!VulkanFrameSync::create(fakeDevice(1), 2, 3, error, badOps).has_value());

    badOps = ops;
    badOps.destroy_semaphore = nullptr;
    CHECK(!VulkanFrameSync::create(fakeDevice(1), 2, 3, error, badOps).has_value());

    badOps = ops;
    badOps.create_fence = nullptr;
    CHECK(!VulkanFrameSync::create(fakeDevice(1), 2, 3, error, badOps).has_value());

    badOps = ops;
    badOps.destroy_fence = nullptr;
    CHECK(!VulkanFrameSync::create(fakeDevice(1), 2, 3, error, badOps).has_value());

    CHECK(tracker.total_creates == 0);
    CHECK(tracker.semaphores_destroyed == 0);
    CHECK(tracker.fences_destroyed == 0);
}

void testFailureAtEveryCreationPositionCleansUp() {
    constexpr int kTotalObjects = 2 + 2 + 3; // 2 image_available + 2 fences + 3 render_finished
    for (bool nullOnSuccess : {false, true}) {
        for (int failAt = 0; failAt < kTotalObjects; ++failAt) {
            SyncMockTracker tracker;
            tracker.fail_on_create_index = failAt;
            tracker.return_null_on_fail = nullOnSuccess;
            SyncMockTracker::active() = &tracker;
            std::string error;

            auto sync = VulkanFrameSync::create(fakeDevice(1), 2, 3, error, makeMockOps());
            CHECK(!sync.has_value());
            CHECK(!error.empty());
            CHECK(tracker.total_creates == failAt);
            CHECK(tracker.semaphores_destroyed == tracker.semaphores_created);
            CHECK(tracker.fences_destroyed == tracker.fences_created);
        }
    }
}

void testMoveConstructionAndAssignment() {
    SyncMockTracker tracker;
    SyncMockTracker::active() = &tracker;
    const auto ops = makeMockOps();
    std::string error;

    {
        auto a = VulkanFrameSync::create(fakeDevice(1), 2, 3, error, ops);
        CHECK(a.has_value());

        VulkanFrameSync movedCtor(std::move(*a));
        CHECK(a->empty());
        CHECK(a->framesInFlight() == 0);
        CHECK(a->swapchainImageCount() == 0);
        CHECK(movedCtor.framesInFlight() == 2);
        CHECK(movedCtor.swapchainImageCount() == 3);
        CHECK(tracker.semaphores_destroyed == 0);
        CHECK(tracker.fences_destroyed == 0);

        auto b = VulkanFrameSync::create(fakeDevice(1), 1, 2, error, ops);
        CHECK(b.has_value());

        // Move-assign over an already initialized object destroys previous objects cleanly.
        movedCtor = std::move(*b);
        CHECK(b->empty());
        CHECK(movedCtor.framesInFlight() == 1);
        CHECK(movedCtor.swapchainImageCount() == 2);
        CHECK(tracker.semaphores_destroyed == 5);
        CHECK(tracker.fences_destroyed == 2);
    }

    // All 8 semaphores (5 + 3) and 3 fences (2 + 1) destroyed exactly once.
    CHECK(tracker.semaphores_created == 8);
    CHECK(tracker.semaphores_destroyed == 8);
    CHECK(tracker.fences_created == 3);
    CHECK(tracker.fences_destroyed == 3);
}

} // namespace

int main() {
    testValidCreationAndDestruction();
    testInvalidInputsMakeNoVulkanCalls();
    testFailureAtEveryCreationPositionCleansUp();
    testMoveConstructionAndAssignment();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan frame sync tests passed.\n";
    return 0;
}
