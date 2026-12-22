#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanFrameExecutor.hpp"
#include "renderer/VulkanFrameSync.hpp"

#include <cstdint>
#include <cstring>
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

VkQueue fakeQueue(std::uintptr_t id) {
    return reinterpret_cast<VkQueue>(id);
}

VkSwapchainKHR fakeSwapchain(std::uintptr_t id) {
    return reinterpret_cast<VkSwapchainKHR>(id);
}

struct FrameMockTracker {
    int wait_fence_calls = 0;
    int reset_fence_calls = 0;
    int reset_cmd_calls = 0;
    int begin_cmd_calls = 0;
    int end_cmd_calls = 0;
    int barrier_calls = 0;
    int begin_rendering_calls = 0;
    int end_rendering_calls = 0;
    int bind_pipeline_calls = 0;
    int set_viewport_calls = 0;
    int set_scissor_calls = 0;
    int bind_vertex_calls = 0;
    int bind_index_calls = 0;
    int push_constants_calls = 0;
    int draw_indexed_calls = 0;
    int submit_calls = 0;
    int present_calls = 0;
    int acquire_calls = 0;
    int copy_buffer_to_image_calls = 0;

    std::uint32_t last_drawn_index_count = 0;
    bool last_rendering_had_depth = false;

    std::vector<VkFence> waited_fences;
    std::vector<VkFence> reset_fences;
    std::vector<VkSemaphore> acquire_semaphores;
    std::vector<VkSemaphore> submit_wait_semaphores;
    std::vector<VkSemaphore> submit_signal_semaphores;
    std::vector<VkFence> submit_fences;
    std::vector<VkPipelineStageFlags> submit_wait_stages;
    std::vector<VkSemaphore> present_wait_semaphores;

    std::vector<VkImageMemoryBarrier> barriers;
    std::vector<VkPipelineStageFlags> barrier_src_stages;
    std::vector<VkPipelineStageFlags> barrier_dst_stages;

    VkCommandBufferUsageFlags last_begin_flags = 0;
    VkRenderingInfo last_rendering_info{};
    VkRenderingAttachmentInfo last_color_attachment{};

    std::vector<std::uint32_t> acquire_image_sequence;
    std::size_t acquire_seq_pos = 0;
    VkResult next_acquire_result = VK_SUCCESS;
    VkResult next_reset_cmd_result = VK_SUCCESS;
    VkResult next_begin_cmd_result = VK_SUCCESS;
    VkResult next_end_cmd_result = VK_SUCCESS;
    VkResult next_submit_result = VK_SUCCESS;
    VkResult next_present_result = VK_SUCCESS;

    std::uintptr_t next_sem_id = 0x1000;
    std::uintptr_t next_fence_id = 0x2000;
    std::uintptr_t next_pool_id = 0x3000;

    static FrameMockTracker*& active() {
        static FrameMockTracker* ptr = nullptr;
        return ptr;
    }
};

VkResult mockCreateSemaphore(
    VkDevice /*device*/,
    const VkSemaphoreCreateInfo* /*pCreateInfo*/,
    const VkAllocationCallbacks* /*pAllocator*/,
    VkSemaphore* pSemaphore
) {
    auto* t = FrameMockTracker::active();
    *pSemaphore = reinterpret_cast<VkSemaphore>(++t->next_sem_id);
    return VK_SUCCESS;
}

void mockDestroySemaphore(VkDevice, VkSemaphore, const VkAllocationCallbacks*) {}

VkResult mockCreateFence(
    VkDevice /*device*/,
    const VkFenceCreateInfo* /*pCreateInfo*/,
    const VkAllocationCallbacks* /*pAllocator*/,
    VkFence* pFence
) {
    auto* t = FrameMockTracker::active();
    *pFence = reinterpret_cast<VkFence>(++t->next_fence_id);
    return VK_SUCCESS;
}

void mockDestroyFence(VkDevice, VkFence, const VkAllocationCallbacks*) {}

VkResult mockWaitForFences(
    VkDevice /*device*/,
    std::uint32_t /*fenceCount*/,
    const VkFence* pFences,
    VkBool32 /*waitAll*/,
    std::uint64_t /*timeout*/
) {
    auto* t = FrameMockTracker::active();
    ++t->wait_fence_calls;
    t->waited_fences.push_back(pFences[0]);
    return VK_SUCCESS;
}

VkResult mockResetFences(
    VkDevice /*device*/,
    std::uint32_t /*fenceCount*/,
    const VkFence* pFences
) {
    auto* t = FrameMockTracker::active();
    ++t->reset_fence_calls;
    t->reset_fences.push_back(pFences[0]);
    return VK_SUCCESS;
}

VkResult mockCreateCommandPool(
    VkDevice /*device*/,
    const VkCommandPoolCreateInfo* /*pCreateInfo*/,
    const VkAllocationCallbacks* /*pAllocator*/,
    VkCommandPool* pCommandPool
) {
    auto* t = FrameMockTracker::active();
    *pCommandPool = reinterpret_cast<VkCommandPool>(++t->next_pool_id);
    return VK_SUCCESS;
}

void mockDestroyCommandPool(VkDevice, VkCommandPool, const VkAllocationCallbacks*) {}

VkResult mockAllocateCommandBuffers(
    VkDevice /*device*/,
    const VkCommandBufferAllocateInfo* pAllocateInfo,
    VkCommandBuffer* pCommandBuffers
) {
    for (std::uint32_t i = 0; i < pAllocateInfo->commandBufferCount; ++i) {
        pCommandBuffers[i] = reinterpret_cast<VkCommandBuffer>(
            static_cast<std::uintptr_t>(0x4000 + i + 1)
        );
    }
    return VK_SUCCESS;
}

VkResult mockResetCommandBuffer(VkCommandBuffer, VkCommandBufferResetFlags) {
    auto* t = FrameMockTracker::active();
    ++t->reset_cmd_calls;
    return t->next_reset_cmd_result;
}

VkResult mockAcquireNextImage(
    VkDevice /*device*/,
    VkSwapchainKHR /*swapchain*/,
    std::uint64_t /*timeout*/,
    VkSemaphore semaphore,
    VkFence /*fence*/,
    std::uint32_t* pImageIndex
) {
    auto* t = FrameMockTracker::active();
    ++t->acquire_calls;
    t->acquire_semaphores.push_back(semaphore);
    if (t->next_acquire_result != VK_SUCCESS && t->next_acquire_result != VK_SUBOPTIMAL_KHR) {
        return t->next_acquire_result;
    }
    if (!t->acquire_image_sequence.empty()) {
        *pImageIndex = t->acquire_image_sequence[t->acquire_seq_pos % t->acquire_image_sequence.size()];
        ++t->acquire_seq_pos;
    } else {
        *pImageIndex = 0;
    }
    return t->next_acquire_result;
}

VkResult mockBeginCommandBuffer(VkCommandBuffer, const VkCommandBufferBeginInfo* pBeginInfo) {
    auto* t = FrameMockTracker::active();
    ++t->begin_cmd_calls;
    t->last_begin_flags = pBeginInfo->flags;
    return t->next_begin_cmd_result;
}

VkResult mockEndCommandBuffer(VkCommandBuffer) {
    auto* t = FrameMockTracker::active();
    ++t->end_cmd_calls;
    return t->next_end_cmd_result;
}

void mockCmdPipelineBarrier(
    VkCommandBuffer,
    VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask,
    VkDependencyFlags,
    std::uint32_t,
    const VkMemoryBarrier*,
    std::uint32_t,
    const VkBufferMemoryBarrier*,
    std::uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers
) {
    auto* t = FrameMockTracker::active();
    ++t->barrier_calls;
    t->barrier_src_stages.push_back(srcStageMask);
    t->barrier_dst_stages.push_back(dstStageMask);
    for (std::uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
        t->barriers.push_back(pImageMemoryBarriers[i]);
    }
}

void mockCmdBeginRendering(VkCommandBuffer, const VkRenderingInfo* pRenderingInfo) {
    auto* t = FrameMockTracker::active();
    ++t->begin_rendering_calls;
    t->last_rendering_info = *pRenderingInfo;
    t->last_rendering_had_depth = (pRenderingInfo->pDepthAttachment != nullptr);
    if (pRenderingInfo->colorAttachmentCount > 0 && pRenderingInfo->pColorAttachments) {
        t->last_color_attachment = pRenderingInfo->pColorAttachments[0];
    }
}

void mockCmdEndRendering(VkCommandBuffer) {
    ++FrameMockTracker::active()->end_rendering_calls;
}

void mockCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {
    ++FrameMockTracker::active()->bind_pipeline_calls;
}
void mockCmdSetViewport(VkCommandBuffer, std::uint32_t, std::uint32_t, const VkViewport*) {
    ++FrameMockTracker::active()->set_viewport_calls;
}
void mockCmdCopyBufferToImage(
    VkCommandBuffer,
    VkBuffer,
    VkImage,
    VkImageLayout,
    std::uint32_t,
    const VkBufferImageCopy*
) {
    ++FrameMockTracker::active()->copy_buffer_to_image_calls;
}
void mockCmdSetScissor(VkCommandBuffer, std::uint32_t, std::uint32_t, const VkRect2D*) {
    ++FrameMockTracker::active()->set_scissor_calls;
}
void mockCmdBindVertexBuffers(VkCommandBuffer, std::uint32_t, std::uint32_t, const VkBuffer*, const VkDeviceSize*) {
    ++FrameMockTracker::active()->bind_vertex_calls;
}
void mockCmdBindIndexBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkIndexType) {
    ++FrameMockTracker::active()->bind_index_calls;
}
void mockCmdPushConstants(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, std::uint32_t, std::uint32_t, const void*) {
    ++FrameMockTracker::active()->push_constants_calls;
}
void mockCmdDrawIndexed(VkCommandBuffer, std::uint32_t indexCount, std::uint32_t, std::uint32_t, std::int32_t, std::uint32_t) {
    auto* t = FrameMockTracker::active();
    ++t->draw_indexed_calls;
    t->last_drawn_index_count = indexCount;
}
void mockCmdDraw(VkCommandBuffer, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) {}
void mockCmdBindDescriptorSets(
    VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout,
    std::uint32_t, std::uint32_t, const VkDescriptorSet*,
    std::uint32_t, const std::uint32_t*
) {}

VkResult mockQueueSubmit(
    VkQueue,
    std::uint32_t submitCount,
    const VkSubmitInfo* pSubmits,
    VkFence fence
) {
    auto* t = FrameMockTracker::active();
    ++t->submit_calls;
    if (submitCount > 0 && pSubmits) {
        t->submit_wait_semaphores.push_back(pSubmits[0].pWaitSemaphores[0]);
        t->submit_wait_stages.push_back(pSubmits[0].pWaitDstStageMask[0]);
        t->submit_signal_semaphores.push_back(pSubmits[0].pSignalSemaphores[0]);
    }
    t->submit_fences.push_back(fence);
    return t->next_submit_result;
}

VkResult mockQueuePresent(VkQueue, const VkPresentInfoKHR* pPresentInfo) {
    auto* t = FrameMockTracker::active();
    ++t->present_calls;
    if (pPresentInfo->waitSemaphoreCount > 0 && pPresentInfo->pWaitSemaphores) {
        t->present_wait_semaphores.push_back(pPresentInfo->pWaitSemaphores[0]);
    }
    return t->next_present_result;
}

struct TestRig {
    std::optional<VulkanFrameSync> sync;
    std::optional<VulkanCommandPool> pool;
    std::optional<VulkanFrameExecutor> executor;
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    VkExtent2D extent{1280, 720};
    VkSwapchainKHR swapchain = fakeSwapchain(0x900);
};

TestRig makeRig(std::uint32_t framesInFlight = 2, std::size_t imageCount = 3) {
    TestRig rig;
    std::string error;

    SwapchainSyncOps syncOps{};
    syncOps.create_semaphore = mockCreateSemaphore;
    syncOps.destroy_semaphore = mockDestroySemaphore;
    syncOps.create_fence = mockCreateFence;
    syncOps.destroy_fence = mockDestroyFence;
    syncOps.wait_for_fences = mockWaitForFences;
    syncOps.reset_fences = mockResetFences;
    rig.sync = VulkanFrameSync::create(fakeDevice(1), framesInFlight, imageCount, error, syncOps);
    CHECK(rig.sync.has_value());

    CommandPoolOps poolOps{};
    poolOps.create_command_pool = mockCreateCommandPool;
    poolOps.destroy_command_pool = mockDestroyCommandPool;
    poolOps.allocate_command_buffers = mockAllocateCommandBuffers;
    poolOps.reset_command_buffer = mockResetCommandBuffer;
    rig.pool = VulkanCommandPool::create(fakeDevice(1), 0, framesInFlight, error, poolOps);
    CHECK(rig.pool.has_value());

    FrameExecutorOps execOps{};
    execOps.acquire_next_image = mockAcquireNextImage;
    execOps.begin_command_buffer = mockBeginCommandBuffer;
    execOps.end_command_buffer = mockEndCommandBuffer;
    execOps.cmd_pipeline_barrier = mockCmdPipelineBarrier;
    execOps.cmd_begin_rendering = mockCmdBeginRendering;
    execOps.cmd_end_rendering = mockCmdEndRendering;
    execOps.queue_submit = mockQueueSubmit;
    execOps.queue_present = mockQueuePresent;
    execOps.cmd_bind_pipeline = mockCmdBindPipeline;
    execOps.cmd_set_viewport = mockCmdSetViewport;
    execOps.cmd_set_scissor = mockCmdSetScissor;
    execOps.cmd_bind_vertex_buffers = mockCmdBindVertexBuffers;
    execOps.cmd_bind_index_buffer = mockCmdBindIndexBuffer;
    execOps.cmd_push_constants = mockCmdPushConstants;
    execOps.cmd_draw_indexed = mockCmdDrawIndexed;
    execOps.cmd_draw = mockCmdDraw;
    execOps.cmd_bind_descriptor_sets = mockCmdBindDescriptorSets;
    execOps.cmd_copy_buffer_to_image = mockCmdCopyBufferToImage;
    rig.executor = VulkanFrameExecutor::create(
        fakeDevice(1), fakeQueue(2), fakeQueue(3), error, execOps
    );
    CHECK(rig.executor.has_value());

    for (std::size_t i = 0; i < imageCount; ++i) {
        rig.images.push_back(reinterpret_cast<VkImage>(0x5000 + i + 1));
        rig.views.push_back(reinterpret_cast<VkImageView>(0x6000 + i + 1));
    }
    return rig;
}

void testNormalMultiFrameLoopAndDynamicRendering() {
    FrameMockTracker tracker{};
    tracker.acquire_image_sequence = {0, 1, 2, 0};
    FrameMockTracker::active() = &tracker;

    auto rig = makeRig(2, 3);
    const VkClearColorValue clear{{0.1f, 0.2f, 0.3f, 1.0f}};
    std::string error = "stale";

    for (int f = 0; f < 4; ++f) {
        const std::uint32_t expectedFrame = static_cast<std::uint32_t>(f % 2);
        const std::uint32_t expectedImg = static_cast<std::uint32_t>(f % 3);
        CHECK(rig.sync->currentFrameIndex() == expectedFrame);

        const FrameStatus st = rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, clear, error
        );
        CHECK(st == FrameStatus::Rendered);
        CHECK(error.empty());

        CHECK(tracker.acquire_semaphores.back() ==
              rig.sync->imageAvailableSemaphores()[expectedFrame]);
        CHECK(tracker.submit_wait_semaphores.back() ==
              rig.sync->imageAvailableSemaphores()[expectedFrame]);
        CHECK(tracker.submit_signal_semaphores.back() ==
              rig.sync->renderFinishedSemaphores()[expectedImg]);
        CHECK(tracker.present_wait_semaphores.back() ==
              rig.sync->renderFinishedSemaphores()[expectedImg]);
        CHECK(tracker.submit_fences.back() ==
              rig.sync->inFlightFences()[expectedFrame]);
        CHECK(tracker.submit_wait_stages.back() ==
              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    }

    CHECK(rig.sync->currentFrameIndex() == 0);
    CHECK(tracker.last_begin_flags == VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    CHECK(tracker.begin_rendering_calls == 4);
    CHECK(tracker.end_rendering_calls == 4);
    CHECK(tracker.last_rendering_info.colorAttachmentCount == 1);
    CHECK(tracker.last_rendering_info.renderArea.extent.width == 1280);
    CHECK(tracker.last_rendering_info.renderArea.extent.height == 720);
    CHECK(tracker.last_color_attachment.imageView == rig.views[0]);
    CHECK(tracker.last_color_attachment.imageLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    CHECK(tracker.last_color_attachment.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
    CHECK(tracker.last_color_attachment.storeOp == VK_ATTACHMENT_STORE_OP_STORE);
    CHECK(std::memcmp(&tracker.last_color_attachment.clearValue.color, &clear, sizeof(clear)) == 0);

    // Check first frame's 2 barriers
    CHECK(tracker.barriers.size() == 8);
    CHECK(tracker.barriers[0].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED);
    CHECK(tracker.barriers[0].newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    CHECK(tracker.barriers[0].srcAccessMask == 0);
    CHECK(tracker.barriers[0].dstAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    CHECK(tracker.barriers[1].oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    CHECK(tracker.barriers[1].newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    CHECK(tracker.barriers[1].srcAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    CHECK(tracker.barriers[1].dstAccessMask == 0);
}

void testCrossFrameSameImageWait() {
    FrameMockTracker tracker{};
    tracker.acquire_image_sequence = {0, 0};
    FrameMockTracker::active() = &tracker;

    auto rig = makeRig(2, 2);
    const VkClearColorValue clear{{0.0f, 0.0f, 0.0f, 1.0f}};
    std::string error;

    CHECK(rig.executor->renderFrame(
        rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, clear, error
    ) == FrameStatus::Rendered);
    CHECK(tracker.wait_fence_calls == 1);

    // Frame 1 acquires image 0, which is still tracked by Frame 0's fence -> extra wait.
    CHECK(rig.executor->renderFrame(
        rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, clear, error
    ) == FrameStatus::Rendered);
    CHECK(tracker.wait_fence_calls == 3);
    CHECK(tracker.waited_fences[1] == rig.sync->inFlightFences()[1]);
    CHECK(tracker.waited_fences[2] == rig.sync->inFlightFences()[0]);
}

void testAcquireOutOfDateAndSuboptimalPrecedence() {
    // 1. Acquire OUT_OF_DATE -> no fence reset, no cmd reset, no submit, no advance
    {
        FrameMockTracker tracker{};
        tracker.next_acquire_result = VK_ERROR_OUT_OF_DATE_KHR;
        FrameMockTracker::active() = &tracker;

        auto rig = makeRig(2, 2);
        std::string error;
        const FrameStatus st = rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
        );
        CHECK(st == FrameStatus::SwapchainOutOfDate);
        CHECK(tracker.reset_fence_calls == 0);
        CHECK(tracker.reset_cmd_calls == 0);
        CHECK(tracker.submit_calls == 0);
        CHECK(tracker.present_calls == 0);
        CHECK(rig.sync->currentFrameIndex() == 0);
    }

    // 2. Acquire SUBOPTIMAL + Present SUCCESS -> SwapchainSuboptimal, frame advances
    {
        FrameMockTracker tracker{};
        tracker.next_acquire_result = VK_SUBOPTIMAL_KHR;
        tracker.next_present_result = VK_SUCCESS;
        FrameMockTracker::active() = &tracker;

        auto rig = makeRig(2, 2);
        std::string error;
        const FrameStatus st = rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
        );
        CHECK(st == FrameStatus::SwapchainSuboptimal);
        CHECK(tracker.submit_calls == 1);
        CHECK(tracker.present_calls == 1);
        CHECK(rig.sync->currentFrameIndex() == 1);
    }

    // 3. Acquire SUBOPTIMAL + Present OUT_OF_DATE -> SwapchainOutOfDate precedence
    {
        FrameMockTracker tracker{};
        tracker.next_acquire_result = VK_SUBOPTIMAL_KHR;
        tracker.next_present_result = VK_ERROR_OUT_OF_DATE_KHR;
        FrameMockTracker::active() = &tracker;

        auto rig = makeRig(2, 2);
        std::string error;
        const FrameStatus st = rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
        );
        CHECK(st == FrameStatus::SwapchainOutOfDate);
        CHECK(tracker.submit_calls == 1);
        CHECK(tracker.present_calls == 1);
        CHECK(rig.sync->currentFrameIndex() == 1);
    }

    // 4. Acquire SUCCESS + Present SUBOPTIMAL -> SwapchainSuboptimal
    {
        FrameMockTracker tracker{};
        tracker.next_acquire_result = VK_SUCCESS;
        tracker.next_present_result = VK_SUBOPTIMAL_KHR;
        FrameMockTracker::active() = &tracker;

        auto rig = makeRig(2, 2);
        std::string error;
        const FrameStatus st = rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
        );
        CHECK(st == FrameStatus::SwapchainSuboptimal);
    }
}

void testSubmitFailureInvalidatesSessionAndPreventsFenceWait() {
    FrameMockTracker tracker{};
    tracker.next_submit_result = VK_ERROR_DEVICE_LOST;
    FrameMockTracker::active() = &tracker;

    auto rig = makeRig(2, 2);
    std::string error;

    const FrameStatus first = rig.executor->renderFrame(
        rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
    );
    CHECK(first == FrameStatus::DeviceLost);
    CHECK(rig.executor->isSessionInvalidated());
    CHECK(tracker.reset_fence_calls == 1);
    CHECK(tracker.submit_calls == 1);
    CHECK(tracker.present_calls == 0);
    CHECK(rig.sync->currentFrameIndex() == 0);
    CHECK(rig.sync->imagesInFlight()[0] == VK_NULL_HANDLE);

    // Subsequent call must reject immediately without waiting on the unsignaled fence.
    const int waitsBefore = tracker.wait_fence_calls;
    const FrameStatus second = rig.executor->renderFrame(
        rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
    );
    CHECK(second == FrameStatus::Error);
    CHECK(tracker.wait_fence_calls == waitsBefore);
    CHECK(tracker.acquire_calls == 1);
}

void testRecordingFailuresOccurBeforeFenceReset() {
    {
        FrameMockTracker tracker{};
        tracker.next_reset_cmd_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        FrameMockTracker::active() = &tracker;

        auto rig = makeRig(2, 2);
        std::string error;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
        ) == FrameStatus::Error);
        CHECK(tracker.reset_fence_calls == 0);
        CHECK(!rig.executor->isSessionInvalidated());
    }
    {
        FrameMockTracker tracker{};
        tracker.next_begin_cmd_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        FrameMockTracker::active() = &tracker;

        auto rig = makeRig(2, 2);
        std::string error;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
        ) == FrameStatus::Error);
        CHECK(tracker.reset_fence_calls == 0);
    }
    {
        FrameMockTracker tracker{};
        tracker.next_end_cmd_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        FrameMockTracker::active() = &tracker;

        auto rig = makeRig(2, 2);
        std::string error;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
        ) == FrameStatus::Error);
        CHECK(tracker.reset_fence_calls == 0);
    }
}

void testValidationAndRecreationBookkeeping() {
    FrameMockTracker tracker{};
    FrameMockTracker::active() = &tracker;
    std::string error;

    // Invalid factory inputs
    CHECK(!VulkanFrameExecutor::create(VK_NULL_HANDLE, fakeQueue(1), fakeQueue(2), error).has_value());
    CHECK(!VulkanFrameExecutor::create(fakeDevice(1), VK_NULL_HANDLE, fakeQueue(2), error).has_value());
    CHECK(!VulkanFrameExecutor::create(fakeDevice(1), fakeQueue(1), VK_NULL_HANDLE, error).has_value());
    {
        FrameExecutorOps ops{};
        ops.cmd_begin_rendering = nullptr;
        CHECK(!VulkanFrameExecutor::create(fakeDevice(1), fakeQueue(1), fakeQueue(2), error, ops).has_value());
    }

    auto rig = makeRig(2, 2);
    // Zero drawable extent
    CHECK(rig.executor->renderFrame(
        rig.swapchain, VkExtent2D{0, 720}, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
    ) == FrameStatus::Error);
    CHECK(rig.executor->renderFrame(
        rig.swapchain, VkExtent2D{1280, 0}, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
    ) == FrameStatus::Error);

    // Mismatched image/view counts
    std::vector<VkImageView> oneView{rig.views[0]};
    CHECK(rig.executor->renderFrame(
        rig.swapchain, rig.extent, rig.images, oneView, *rig.sync, *rig.pool, FrameRenderInputs{}, error
    ) == FrameStatus::Error);

    // Normal render then clearImageTracking (simulating same-count swapchain recreation)
    CHECK(rig.executor->renderFrame(
        rig.swapchain, rig.extent, rig.images, rig.views, *rig.sync, *rig.pool, FrameRenderInputs{}, error
    ) == FrameStatus::Rendered);
    CHECK(rig.sync->imagesInFlight()[0] != VK_NULL_HANDLE);
    rig.sync->clearImageTracking();
    CHECK(rig.sync->imagesInFlight()[0] == VK_NULL_HANDLE);
    CHECK(rig.sync->imagesInFlight()[1] == VK_NULL_HANDLE);
}

void testDepthAttachmentAndStaticMeshDrawBatch() {
    FrameMockTracker tracker{};
    FrameMockTracker::active() = &tracker;
    auto rig = makeRig(2, 2);
    std::string error;

    const VkImage fakeDepthImg = reinterpret_cast<VkImage>(0x7701);
    const VkImageView fakeDepthView = reinterpret_cast<VkImageView>(0x7702);
    const VkPipeline fakePipe = reinterpret_cast<VkPipeline>(0x8801);
    const VkPipelineLayout fakeLayout = reinterpret_cast<VkPipelineLayout>(0x8802);

    // 1. Mismatched depth arguments must fail (never silently downgrade to clear-only)
    {
        FrameRenderInputs badInputs{};
        badInputs.depth_image_handle = fakeDepthImg;
        badInputs.depth_image_view = VK_NULL_HANDLE;
        badInputs.depth_format = VK_FORMAT_D32_SFLOAT;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views,
            *rig.sync, *rig.pool, badInputs, error
        ) == FrameStatus::Error);
    }
    {
        FrameRenderInputs badInputs{};
        badInputs.depth_image_handle = VK_NULL_HANDLE;
        badInputs.depth_image_view = fakeDepthView;
        badInputs.depth_format = VK_FORMAT_D32_SFLOAT;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views,
            *rig.sync, *rig.pool, badInputs, error
        ) == FrameStatus::Error);
    }
    {
        FrameRenderInputs badInputs{};
        badInputs.depth_image_handle = fakeDepthImg;
        badInputs.depth_image_view = fakeDepthView;
        badInputs.depth_format = VK_FORMAT_UNDEFINED;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views,
            *rig.sync, *rig.pool, badInputs, error
        ) == FrameStatus::Error);
    }

    // 2. Invalid draw batch pipeline/layout fails before fence reset
    const std::vector<StaticMeshDrawCommand> cmds = {
        {reinterpret_cast<VkBuffer>(0x9001), reinterpret_cast<VkBuffer>(0x9002), 36, {}},
        {reinterpret_cast<VkBuffer>(0x9003), reinterpret_cast<VkBuffer>(0x9004), 72, {}}
    };
    StaticMeshDrawBatch badBatch{VK_NULL_HANDLE, fakeLayout, cmds};
    {
        FrameRenderInputs badBatchInputs{};
        badBatchInputs.depth_image_handle = fakeDepthImg;
        badBatchInputs.depth_image_view = fakeDepthView;
        badBatchInputs.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
        badBatchInputs.draw_batch = &badBatch;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views,
            *rig.sync, *rig.pool, badBatchInputs, error
        ) == FrameStatus::Error);
    }
    CHECK(tracker.reset_fence_calls == 0);

    // 3. Valid depth (D24_UNORM_S8_UINT) + 2-primitive draw batch
    StaticMeshDrawBatch goodBatch{fakePipe, fakeLayout, cmds};
    {
        FrameRenderInputs goodInputs{};
        goodInputs.depth_image_handle = fakeDepthImg;
        goodInputs.depth_image_view = fakeDepthView;
        goodInputs.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
        goodInputs.draw_batch = &goodBatch;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views,
            *rig.sync, *rig.pool, goodInputs, error
        ) == FrameStatus::Rendered);
    }
    CHECK(tracker.last_rendering_had_depth);
    CHECK(tracker.barriers.size() == 3); // color_to_attach, depth_to_attach, color_to_present
    CHECK(tracker.barriers[1].image == fakeDepthImg);
    CHECK(tracker.barriers[1].subresourceRange.aspectMask ==
          (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
    CHECK(tracker.barriers[1].srcAccessMask == VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    CHECK(tracker.barriers[1].dstAccessMask ==
          (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT));
    CHECK(tracker.bind_pipeline_calls == 1);
    CHECK(tracker.set_viewport_calls == 1);
    CHECK(tracker.set_scissor_calls == 1);
    CHECK(tracker.bind_vertex_calls == 2);
    CHECK(tracker.bind_index_calls == 2);
    CHECK(tracker.push_constants_calls == 2);
    CHECK(tracker.draw_indexed_calls == 2);
    CHECK(tracker.last_drawn_index_count == 72);

    // 4. Per-command pipeline override switches only when target pipeline changes
    const VkPipeline fakeDoubleSidedPipe = reinterpret_cast<VkPipeline>(0x8803);
    const std::vector<StaticMeshDrawCommand> mixedCmds = {
        {reinterpret_cast<VkBuffer>(0x9001), reinterpret_cast<VkBuffer>(0x9002), 36, {}, VK_NULL_HANDLE},
        {reinterpret_cast<VkBuffer>(0x9003), reinterpret_cast<VkBuffer>(0x9004), 72, {}, fakeDoubleSidedPipe},
        {reinterpret_cast<VkBuffer>(0x9005), reinterpret_cast<VkBuffer>(0x9006), 18, {}, fakeDoubleSidedPipe}
    };
    const int bindsBefore = tracker.bind_pipeline_calls;
    StaticMeshDrawBatch mixedBatch{fakePipe, fakeLayout, mixedCmds};
    {
        FrameRenderInputs mixedInputs{};
        mixedInputs.depth_image_handle = fakeDepthImg;
        mixedInputs.depth_image_view = fakeDepthView;
        mixedInputs.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
        mixedInputs.draw_batch = &mixedBatch;
        CHECK(rig.executor->renderFrame(
            rig.swapchain, rig.extent, rig.images, rig.views,
            *rig.sync, *rig.pool, mixedInputs, error
        ) == FrameStatus::Rendered);
    }
    CHECK(tracker.bind_pipeline_calls == bindsBefore + 2);
}

void testStagingImageUploadWarBarrier() {
    FrameMockTracker tracker{};
    tracker.acquire_image_sequence = {0};
    FrameMockTracker::active() = &tracker;

    TestRig rig = makeRig(2, 3);
    std::string error;

    BufferOps bufOps{};
    bufOps.get_physical_device_memory_properties = [](VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* props) {
        *props = VkPhysicalDeviceMemoryProperties{};
        props->memoryTypeCount = 1;
        props->memoryTypes[0].propertyFlags =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    };
    bufOps.create_buffer = [](VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer* out) {
        *out = reinterpret_cast<VkBuffer>(0x9A01);
        return VK_SUCCESS;
    };
    bufOps.destroy_buffer = [](VkDevice, VkBuffer, const VkAllocationCallbacks*) {};
    bufOps.get_buffer_memory_requirements = [](VkDevice, VkBuffer, VkMemoryRequirements* req) {
        *req = VkMemoryRequirements{32768, 16, 1};
    };
    bufOps.allocate_memory = [](VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory* out) {
        *out = reinterpret_cast<VkDeviceMemory>(0x9B01);
        return VK_SUCCESS;
    };
    bufOps.free_memory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {};
    bufOps.bind_buffer_memory = [](VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) {
        return VK_SUCCESS;
    };
    bufOps.map_memory = [](VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void** data) {
        static std::uint8_t dummy[16]{};
        *data = dummy;
        return VK_SUCCESS;
    };
    bufOps.unmap_memory = [](VkDevice, VkDeviceMemory) {};

    std::vector<VulkanBuffer> stagingBuffers;
    stagingBuffers.reserve(2);
    for (int i = 0; i < 2; ++i) {
        auto sb = VulkanBuffer::create(
            reinterpret_cast<VkPhysicalDevice>(0x1),
            fakeDevice(1),
            32768,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            error,
            bufOps
        );
        CHECK(sb.has_value());
        if (sb.has_value()) {
            stagingBuffers.push_back(std::move(*sb));
        }
    }

    const VkImage fakeIceImage = reinterpret_cast<VkImage>(0x77AA);
    const VehicleWetnessUploadData lagoonIceUpload{
        fakeIceImage,
        stagingBuffers,
        VkExtent3D{128, 128, 1},
        VkOffset3D{0, 0, 0},
        false
    };

    FrameRenderInputs inputs{};
    inputs.lagoon_ice = &lagoonIceUpload;
    CHECK(rig.executor->renderFrame(
        rig.swapchain, rig.extent, rig.images, rig.views,
        *rig.sync, *rig.pool, inputs, error
    ) == FrameStatus::Rendered);
    CHECK(tracker.copy_buffer_to_image_calls == 1);

    int preIdx = -1;
    int postIdx = -1;
    for (std::size_t i = 0; i < tracker.barriers.size(); ++i) {
        if (tracker.barriers[i].image == fakeIceImage) {
            if (preIdx < 0) {
                preIdx = static_cast<int>(i);
            } else if (postIdx < 0) {
                postIdx = static_cast<int>(i);
            }
        }
    }
    CHECK(preIdx >= 0);
    CHECK(postIdx > preIdx);
    if (preIdx >= 0 && postIdx > preIdx) {
        const auto pre = static_cast<std::size_t>(preIdx);
        const auto post = static_cast<std::size_t>(postIdx);
        const VkPipelineStageFlags kShaderReadStages =
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        CHECK(tracker.barrier_src_stages[pre] == kShaderReadStages);
        CHECK(tracker.barrier_dst_stages[pre] == VK_PIPELINE_STAGE_TRANSFER_BIT);
        CHECK(tracker.barriers[pre].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED);
        CHECK(tracker.barriers[pre].newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        CHECK(tracker.barriers[pre].dstAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT);

        CHECK(tracker.barrier_src_stages[post] == VK_PIPELINE_STAGE_TRANSFER_BIT);
        CHECK(tracker.barrier_dst_stages[post] == kShaderReadStages);
        CHECK(tracker.barriers[post].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        CHECK(tracker.barriers[post].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK(tracker.barriers[post].srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT);
        CHECK(tracker.barriers[post].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
    }
}

} // namespace

int main() {
    testNormalMultiFrameLoopAndDynamicRendering();
    testCrossFrameSameImageWait();
    testAcquireOutOfDateAndSuboptimalPrecedence();
    testSubmitFailureInvalidatesSessionAndPreventsFenceWait();
    testRecordingFailuresOccurBeforeFenceReset();
    testValidationAndRecreationBookkeeping();
    testDepthAttachmentAndStaticMeshDrawBatch();
    testStagingImageUploadWarBarrier();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanFrameExecutor tests passed.\n";
    return 0;
}
