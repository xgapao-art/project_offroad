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

    int wait_calls = 0;
    VkFence last_waited_fence = VK_NULL_HANDLE;
    std::uint32_t last_wait_count = 0;
    VkBool32 last_wait_all = VK_FALSE;
    std::uint64_t last_wait_timeout = 0;
    VkResult next_wait_result = VK_SUCCESS;

    int reset_calls = 0;
    VkFence last_reset_fence = VK_NULL_HANDLE;
    std::uint32_t last_reset_count = 0;
    VkResult next_reset_result = VK_SUCCESS;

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

VkResult mockWaitForFences(
    VkDevice /*device*/,
    std::uint32_t fenceCount,
    const VkFence* pFences,
    VkBool32 waitAll,
    std::uint64_t timeout
) {
    auto* t = SyncMockTracker::active();
    ++t->wait_calls;
    t->last_wait_count = fenceCount;
    t->last_waited_fence = (fenceCount > 0 && pFences) ? pFences[0] : VK_NULL_HANDLE;
    t->last_wait_all = waitAll;
    t->last_wait_timeout = timeout;
    return t->next_wait_result;
}

VkResult mockResetFences(
    VkDevice /*device*/,
    std::uint32_t fenceCount,
    const VkFence* pFences
) {
    auto* t = SyncMockTracker::active();
    ++t->reset_calls;
    t->last_reset_count = fenceCount;
    t->last_reset_fence = (fenceCount > 0 && pFences) ? pFences[0] : VK_NULL_HANDLE;
    return t->next_reset_result;
}

SwapchainSyncOps makeMockOps() {
    return SwapchainSyncOps{
        mockCreateSemaphore,
        mockDestroySemaphore,
        mockCreateFence,
        mockDestroyFence,
        mockWaitForFences,
        mockResetFences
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
        CHECK(sync->currentFrameIndex() == 0);
        CHECK(sync->imageAvailableSemaphores().size() == 2);
        CHECK(sync->inFlightFences().size() == 2);
        CHECK(sync->renderFinishedSemaphores().size() == 3);
        CHECK(sync->imagesInFlight().size() == 3);
        for (VkFence f : sync->imagesInFlight()) {
            CHECK(f == VK_NULL_HANDLE);
        }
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

    badOps = ops;
    badOps.wait_for_fences = nullptr;
    CHECK(!VulkanFrameSync::create(fakeDevice(1), 2, 3, error, badOps).has_value());

    badOps = ops;
    badOps.reset_fences = nullptr;
    CHECK(!VulkanFrameSync::create(fakeDevice(1), 2, 3, error, badOps).has_value());

    CHECK(tracker.total_creates == 0);
    CHECK(tracker.semaphores_destroyed == 0);
    CHECK(tracker.fences_destroyed == 0);
}

void testFailureAtEveryCreationPositionCleansUp() {
    constexpr int kTotalObjects = 2 + 2 + 3;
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

void testFrameIndexCycling() {
    SyncMockTracker tracker;
    SyncMockTracker::active() = &tracker;
    std::string error;

    // 2 frames in flight
    auto sync2 = VulkanFrameSync::create(fakeDevice(1), 2, 3, error, makeMockOps());
    CHECK(sync2.has_value());
    CHECK(sync2->currentFrameIndex() == 0);
    sync2->advanceFrame();
    CHECK(sync2->currentFrameIndex() == 1);
    sync2->advanceFrame();
    CHECK(sync2->currentFrameIndex() == 0);
    sync2->advanceFrame();
    CHECK(sync2->currentFrameIndex() == 1);

    // 3 frames in flight
    auto sync3 = VulkanFrameSync::create(fakeDevice(1), 3, 3, error, makeMockOps());
    CHECK(sync3.has_value());
    CHECK(sync3->currentFrameIndex() == 0);
    sync3->advanceFrame();
    CHECK(sync3->currentFrameIndex() == 1);
    sync3->advanceFrame();
    CHECK(sync3->currentFrameIndex() == 2);
    sync3->advanceFrame();
    CHECK(sync3->currentFrameIndex() == 0);
}

void testWaitForFrameAndResetFrameFence() {
    SyncMockTracker tracker;
    SyncMockTracker::active() = &tracker;
    std::string error;

    auto sync = VulkanFrameSync::create(fakeDevice(1), 2, 3, error, makeMockOps());
    CHECK(sync.has_value());
    CHECK(sync->markImageInFlight(0, 0, error));

    // Signaled
    tracker.next_wait_result = VK_SUCCESS;
    CHECK(sync->waitForFrame(1, error, 12345) == FenceWaitStatus::Signaled);
    CHECK(error.empty());
    CHECK(tracker.wait_calls == 1);
    CHECK(tracker.last_waited_fence == sync->inFlightFences()[1]);
    CHECK(tracker.last_wait_count == 1);
    CHECK(tracker.last_wait_all == VK_TRUE);
    CHECK(tracker.last_wait_timeout == 12345);

    // Timeout
    tracker.next_wait_result = VK_TIMEOUT;
    CHECK(sync->waitForFrame(0, error, 500) == FenceWaitStatus::Timeout);
    CHECK(error.empty());

    // Error preserves state
    tracker.next_wait_result = VK_ERROR_DEVICE_LOST;
    CHECK(sync->waitForFrame(0, error) == FenceWaitStatus::Error);
    CHECK(!error.empty());
    CHECK(sync->currentFrameIndex() == 0);
    CHECK(sync->imagesInFlight()[0] == sync->inFlightFences()[0]);

    // Invalid frame index -> no Vulkan call
    const int callsBeforeInvalid = tracker.wait_calls;
    CHECK(sync->waitForFrame(2, error) == FenceWaitStatus::Error);
    CHECK(!error.empty());
    CHECK(tracker.wait_calls == callsBeforeInvalid);

    // Reset success
    tracker.next_reset_result = VK_SUCCESS;
    CHECK(sync->resetFrameFence(1, error));
    CHECK(error.empty());
    CHECK(tracker.reset_calls == 1);
    CHECK(tracker.last_reset_fence == sync->inFlightFences()[1]);
    CHECK(tracker.last_reset_count == 1);

    // Reset failure preserves state
    tracker.next_reset_result = VK_ERROR_DEVICE_LOST;
    CHECK(!sync->resetFrameFence(0, error));
    CHECK(!error.empty());
    CHECK(sync->currentFrameIndex() == 0);
    CHECK(sync->imagesInFlight()[0] == sync->inFlightFences()[0]);

    // Invalid frame index on reset -> no Vulkan call
    const int resetsBeforeInvalid = tracker.reset_calls;
    CHECK(!sync->resetFrameFence(99, error));
    CHECK(tracker.reset_calls == resetsBeforeInvalid);
}

void testImageOwnershipTracking() {
    SyncMockTracker tracker;
    SyncMockTracker::active() = &tracker;
    std::string error;

    auto sync = VulkanFrameSync::create(fakeDevice(1), 2, 3, error, makeMockOps());
    CHECK(sync.has_value());

    // 1. No fence associated -> NotRequired without calling vkWaitForFences for the image
    tracker.next_wait_result = VK_SUCCESS;
    CHECK(sync->waitForFrame(0, error) == FenceWaitStatus::Signaled);
    const int waitsAfterFrame0Start = tracker.wait_calls;
    CHECK(sync->waitForImageInFlight(0, 0, error) == FenceWaitStatus::NotRequired);
    CHECK(error.empty());
    CHECK(tracker.wait_calls == waitsAfterFrame0Start);

    // 2. Associate image 0 with frame 0 fence
    CHECK(sync->markImageInFlight(0, 0, error));
    CHECK(error.empty());
    CHECK(sync->imagesInFlight()[0] == sync->inFlightFences()[0]);

    // 3. Same frame fence -> NotRequired without calling vkWaitForFences for the image
    tracker.next_wait_result = VK_SUCCESS;
    CHECK(sync->waitForFrame(0, error) == FenceWaitStatus::Signaled);
    const int waitsAfterSameFrame = tracker.wait_calls;
    CHECK(sync->waitForImageInFlight(0, 0, error) == FenceWaitStatus::NotRequired);
    CHECK(error.empty());
    CHECK(tracker.wait_calls == waitsAfterSameFrame);

    // 4. Different frame (frame 1) -> waits on frame 0's fence
    tracker.next_wait_result = VK_SUCCESS;
    CHECK(sync->waitForFrame(1, error) == FenceWaitStatus::Signaled);
    const int waitsBeforeOtherFrame = tracker.wait_calls;
    CHECK(sync->waitForImageInFlight(0, 1, error, 777) == FenceWaitStatus::Signaled);
    CHECK(tracker.wait_calls == waitsBeforeOtherFrame + 1);
    CHECK(tracker.last_waited_fence == sync->inFlightFences()[0]);
    CHECK(tracker.last_wait_timeout == 777);

    // 5. Timeout and error from waitForImageInFlight
    tracker.next_wait_result = VK_SUCCESS;
    CHECK(sync->waitForFrame(1, error) == FenceWaitStatus::Signaled);
    tracker.next_wait_result = VK_TIMEOUT;
    CHECK(sync->waitForImageInFlight(0, 1, error, 100) == FenceWaitStatus::Timeout);

    tracker.next_wait_result = VK_SUCCESS;
    CHECK(sync->waitForFrame(1, error) == FenceWaitStatus::Signaled);
    tracker.next_wait_result = VK_ERROR_DEVICE_LOST;
    CHECK(sync->waitForImageInFlight(0, 1, error) == FenceWaitStatus::Error);
    CHECK(!error.empty());
    CHECK(sync->imagesInFlight()[0] == sync->inFlightFences()[0]);

    // 6. Invalid indices -> Error without calling Vulkan
    const int waitsBeforeInvalid = tracker.wait_calls;
    CHECK(sync->waitForImageInFlight(3, 0, error) == FenceWaitStatus::Error);
    CHECK(sync->waitForImageInFlight(0, 2, error) == FenceWaitStatus::Error);
    CHECK(tracker.wait_calls == waitsBeforeInvalid);

    CHECK(!sync->markImageInFlight(3, 0, error));
    CHECK(!sync->markImageInFlight(0, 2, error));
    CHECK(sync->imagesInFlight()[0] == sync->inFlightFences()[0]);

    // 7. clearImageTracking resets all entries to VK_NULL_HANDLE (does not destroy fences)
    sync->clearImageTracking();
    CHECK(tracker.fences_destroyed == 0);
    for (VkFence f : sync->imagesInFlight()) {
        CHECK(f == VK_NULL_HANDLE);
    }
    tracker.next_wait_result = VK_SUCCESS;
    CHECK(sync->waitForFrame(1, error) == FenceWaitStatus::Signaled);
    const int waitsAfterClear = tracker.wait_calls;
    CHECK(sync->waitForImageInFlight(0, 1, error) == FenceWaitStatus::NotRequired);
    CHECK(tracker.wait_calls == waitsAfterClear);
}

void testMoveAndMovedFromState() {
    SyncMockTracker tracker;
    SyncMockTracker::active() = &tracker;
    const auto ops = makeMockOps();
    std::string error;

    {
        auto a = VulkanFrameSync::create(fakeDevice(1), 2, 3, error, ops);
        CHECK(a.has_value());
        a->advanceFrame();
        CHECK(a->currentFrameIndex() == 1);
        CHECK(a->markImageInFlight(2, 1, error));
        const VkFence expectedFence = a->inFlightFences()[1];

        VulkanFrameSync movedCtor(std::move(*a));
        CHECK(a->empty());
        CHECK(a->framesInFlight() == 0);
        CHECK(a->swapchainImageCount() == 0);
        CHECK(a->currentFrameIndex() == 0);
        CHECK(a->imagesInFlight().empty());

        // Moved-from operations fail safely and advanceFrame is a safe no-op
        a->advanceFrame();
        CHECK(a->currentFrameIndex() == 0);
        CHECK(a->waitForFrame(0, error) == FenceWaitStatus::Error);
        CHECK(!a->resetFrameFence(0, error));
        CHECK(a->waitForImageInFlight(0, 0, error) == FenceWaitStatus::Error);
        CHECK(!a->markImageInFlight(0, 0, error));

        CHECK(movedCtor.currentFrameIndex() == 1);
        CHECK(movedCtor.imagesInFlight().size() == 3);
        CHECK(movedCtor.imagesInFlight()[2] == expectedFence);

        // Self-move assignment preserves state
        VulkanFrameSync& selfRef = movedCtor;
        movedCtor = std::move(selfRef);
        CHECK(movedCtor.currentFrameIndex() == 1);
        CHECK(movedCtor.imagesInFlight()[2] == expectedFence);
        CHECK(tracker.semaphores_destroyed == 0);
        CHECK(tracker.fences_destroyed == 0);

        auto b = VulkanFrameSync::create(fakeDevice(1), 1, 2, error, ops);
        CHECK(b.has_value());

        // Move-assign over initialized object destroys previous objects cleanly.
        movedCtor = std::move(*b);
        CHECK(b->empty());
        CHECK(b->currentFrameIndex() == 0);
        CHECK(b->imagesInFlight().empty());
        CHECK(movedCtor.framesInFlight() == 1);
        CHECK(movedCtor.swapchainImageCount() == 2);
        CHECK(movedCtor.currentFrameIndex() == 0);
        CHECK(tracker.semaphores_destroyed == 5);
        CHECK(tracker.fences_destroyed == 2);
    }

    CHECK(tracker.semaphores_created == 8);
    CHECK(tracker.semaphores_destroyed == 8);
    CHECK(tracker.fences_created == 3);
    CHECK(tracker.fences_destroyed == 3);
}

void testResetFrameFenceClearsStaleImageTracking() {
    SyncMockTracker tracker;
    SyncMockTracker::active() = &tracker;
    const auto ops = makeMockOps();
    std::string error;

    auto sync = VulkanFrameSync::create(fakeDevice(1), 2, 3, error, ops);
    CHECK(sync.has_value());

    // Frame slot 0 renders image 0.
    CHECK(sync->waitForFrame(0, error) == FenceWaitStatus::Signaled);
    CHECK(sync->resetFrameFence(0, error));
    CHECK(sync->markImageInFlight(0, 0, error));
    CHECK(sync->imagesInFlight()[0] == sync->inFlightFences()[0]);

    // Later, frame slot 0 finishes and resets its fence to render image 2.
    // Image 0 must no longer point to slot 0's reused fence.
    CHECK(sync->waitForFrame(0, error) == FenceWaitStatus::Signaled);
    CHECK(sync->resetFrameFence(0, error));
    CHECK(sync->imagesInFlight()[0] == VK_NULL_HANDLE);
    CHECK(sync->markImageInFlight(2, 0, error));
    CHECK(sync->imagesInFlight()[2] == sync->inFlightFences()[0]);

    // Frame slot 1 acquires image 0 -> no false wait on slot 0's newer submission.
    CHECK(sync->waitForFrame(1, error) == FenceWaitStatus::Signaled);
    const int waitsBefore = tracker.wait_calls;
    CHECK(sync->waitForImageInFlight(0, 1, error) == FenceWaitStatus::NotRequired);
    CHECK(tracker.wait_calls == waitsBefore);
}

} // namespace

int main() {
    testValidCreationAndDestruction();
    testInvalidInputsMakeNoVulkanCalls();
    testFailureAtEveryCreationPositionCleansUp();
    testFrameIndexCycling();
    testWaitForFrameAndResetFrameFence();
    testImageOwnershipTracking();
    testMoveAndMovedFromState();
    testResetFrameFenceClearsStaleImageTracking();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan frame sync tests passed.\n";
    return 0;
}
