#include "renderer/VulkanFrameExecutor.hpp"

#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDepthImage.hpp"
#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanFrameSync.hpp"
#include "renderer/VulkanGrassDeformMask.hpp"
#include "renderer/VulkanSwapchain.hpp"
#include "renderer/VulkanSwapchainImageViews.hpp"
#include "renderer/VulkanTrackMask.hpp"
#include "renderer/VulkanWaterSim.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace offroad::renderer {

namespace {

FrameStatus classifyErrorResult(VkResult res) noexcept {
    return (res == VK_ERROR_DEVICE_LOST) ? FrameStatus::DeviceLost : FrameStatus::Error;
}

double durationMs(
    std::chrono::steady_clock::time_point start,
    std::chrono::steady_clock::time_point end
) noexcept {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

} // namespace

std::optional<VulkanFrameExecutor> VulkanFrameExecutor::create(
    VkDevice device,
    VkQueue graphicsQueue,
    VkQueue presentQueue,
    std::string& error,
    FrameExecutorOps ops
) {
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanFrameExecutor with a null VkDevice.";
        return std::nullopt;
    }

    if (graphicsQueue == VK_NULL_HANDLE || presentQueue == VK_NULL_HANDLE) {
        error = "Cannot create VulkanFrameExecutor with a null graphics or present VkQueue.";
        return std::nullopt;
    }

    if (!ops.acquire_next_image || !ops.begin_command_buffer ||
        !ops.end_command_buffer || !ops.cmd_pipeline_barrier ||
        !ops.cmd_begin_rendering || !ops.cmd_end_rendering ||
        !ops.queue_submit || !ops.queue_present ||
        !ops.cmd_bind_pipeline || !ops.cmd_set_viewport ||
        !ops.cmd_set_scissor || !ops.cmd_bind_vertex_buffers ||
        !ops.cmd_bind_index_buffer || !ops.cmd_push_constants ||
        !ops.cmd_draw_indexed || !ops.cmd_draw ||
        !ops.cmd_bind_descriptor_sets) {
        error = "Cannot create VulkanFrameExecutor: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    error.clear();
    return VulkanFrameExecutor(device, graphicsQueue, presentQueue, ops);
}

std::optional<VulkanFrameExecutor> VulkanFrameExecutor::create(
    const VulkanDevice& device,
    std::string& error
) {
    return create(
        device.handle(),
        device.graphicsQueue(),
        device.presentQueue(),
        error
    );
}

VulkanFrameExecutor::VulkanFrameExecutor(
    VkDevice device,
    VkQueue graphicsQueue,
    VkQueue presentQueue,
    FrameExecutorOps ops
) noexcept
    : device_(device)
    , graphics_queue_(graphicsQueue)
    , present_queue_(presentQueue)
    , ops_(ops) {}

bool VulkanFrameExecutor::isSessionInvalidated() const noexcept {
    return session_invalidated_;
}

void VulkanFrameExecutor::setTimingEnabled(bool enabled) noexcept {
    timing_enabled_ = enabled;
    if (!enabled) {
        last_frame_timings_ = FramePhaseTimingsMs{};
    }
}

bool VulkanFrameExecutor::isTimingEnabled() const noexcept {
    return timing_enabled_;
}

const FramePhaseTimingsMs& VulkanFrameExecutor::lastFrameTimings() const noexcept {
    return last_frame_timings_;
}

FrameStatus VulkanFrameExecutor::renderFrame(
    const VulkanSwapchain& swapchain,
    const VulkanSwapchainImageViews& imageViews,
    VulkanFrameSync& frameSync,
    VulkanCommandPool& commandPool,
    const VkClearColorValue& clearColor,
    std::string& error
) {
    FrameRenderInputs inputs{};
    inputs.clear_color = clearColor;
    return renderFrame(
        swapchain,
        imageViews,
        frameSync,
        commandPool,
        inputs,
        error
    );
}

FrameStatus VulkanFrameExecutor::renderFrame(
    const VulkanSwapchain& swapchain,
    const VulkanSwapchainImageViews& imageViews,
    VulkanFrameSync& frameSync,
    VulkanCommandPool& commandPool,
    const FrameRenderInputs& inputs,
    std::string& error
) {
    FrameRenderInputs resolved = inputs;
    if (resolved.depth_image != nullptr) {
        resolved.depth_image_handle = resolved.depth_image->image();
        resolved.depth_image_view = resolved.depth_image->imageView();
        resolved.depth_format = resolved.depth_image->format();
    }
    return renderFrame(
        swapchain.handle(),
        swapchain.extent(),
        swapchain.images(),
        imageViews.views(),
        frameSync,
        commandPool,
        resolved,
        error
    );
}

FrameStatus VulkanFrameExecutor::renderFrame(
    VkSwapchainKHR swapchain,
    VkExtent2D extent,
    const std::vector<VkImage>& images,
    const std::vector<VkImageView>& imageViews,
    VulkanFrameSync& frameSync,
    VulkanCommandPool& commandPool,
    const VkClearColorValue& clearColor,
    std::string& error
) {
    FrameRenderInputs inputs{};
    inputs.clear_color = clearColor;
    return renderFrame(
        swapchain,
        extent,
        images,
        imageViews,
        frameSync,
        commandPool,
        inputs,
        error
    );
}

FrameStatus VulkanFrameExecutor::renderFrame(
    VkSwapchainKHR swapchain,
    VkExtent2D extent,
    const std::vector<VkImage>& images,
    const std::vector<VkImageView>& imageViews,
    VulkanFrameSync& frameSync,
    VulkanCommandPool& commandPool,
    const FrameRenderInputs& inputs,
    std::string& error
) {
    const VkImage depthImage = inputs.depth_image != nullptr
        ? inputs.depth_image->image()
        : inputs.depth_image_handle;
    const VkImageView depthImageView = inputs.depth_image != nullptr
        ? inputs.depth_image->imageView()
        : inputs.depth_image_view;
    const VkFormat depthFormat = inputs.depth_image != nullptr
        ? inputs.depth_image->format()
        : inputs.depth_format;
    const StaticMeshDrawBatch* drawBatch = inputs.draw_batch;
    const VkClearColorValue& clearColor = inputs.clear_color;
    const OverlayDrawData* overlay = inputs.overlay;
    const ShadowPassData* shadowPass = inputs.shadow_pass;
    VulkanTrackMask* trackMask = inputs.track_mask;
    const SmokeDrawData* smoke = inputs.smoke;
    const GrassDrawData* grass = inputs.grass;
    VulkanGrassDeformMask* grassDeformMask = inputs.grass_deform_mask;
    const WaterDrawData* water = inputs.water;
    VulkanWaterSim* waterSim = inputs.water_sim;
    const MudDrawData* mud = inputs.mud;
    const SsrSceneCopyData* ssr = inputs.ssr;
    const EnvCubemapPassData* envCubemap = inputs.env_cubemap;
    const VehicleWetnessUploadData* vehicleWetness = inputs.vehicle_wetness;
    const VehicleWetnessUploadData* lagoonIce = inputs.lagoon_ice;
    const PrecipitationDrawData* precipitation = inputs.precipitation;
    const VehicleWetnessUploadData* snowMask = inputs.snow_mask;
    VulkanTrackMask* trackProfileMask = inputs.track_profile_mask;
    const GpuTimestampPassConfig* gpuTimestamps = inputs.gpu_timestamps;
    const bool skipFrameFenceWait = inputs.skip_frame_fence_wait;
    if (session_invalidated_) {
        error = "Cannot render frame: rendering session was invalidated after a fatal submission failure.";
        return FrameStatus::Error;
    }

    if (device_ == VK_NULL_HANDLE || graphics_queue_ == VK_NULL_HANDLE ||
        present_queue_ == VK_NULL_HANDLE) {
        error = "Cannot render frame: VulkanFrameExecutor is not initialized.";
        return FrameStatus::Error;
    }

    if (swapchain == VK_NULL_HANDLE || extent.width == 0 || extent.height == 0) {
        error = "Cannot render frame: invalid swapchain handle or zero extent.";
        return FrameStatus::Error;
    }

    if (images.empty() || images.size() != imageViews.size()) {
        error = "Cannot render frame: swapchain image and image view counts do not match.";
        return FrameStatus::Error;
    }

    if (frameSync.empty() || frameSync.swapchainImageCount() != images.size()) {
        error = "Cannot render frame: VulkanFrameSync swapchain image count mismatch.";
        return FrameStatus::Error;
    }

    if (commandPool.commandBufferCount() < frameSync.framesInFlight()) {
        error = "Cannot render frame: VulkanCommandPool has fewer command buffers than frames in flight.";
        return FrameStatus::Error;
    }

    const bool hasAnyDepthArg =
        (depthImage != VK_NULL_HANDLE) || (depthImageView != VK_NULL_HANDLE);
    const bool hasCompleteDepthArg =
        (depthImage != VK_NULL_HANDLE) && (depthImageView != VK_NULL_HANDLE);
    if (hasAnyDepthArg && !hasCompleteDepthArg) {
        error = "Cannot render frame: depthImage and depthImageView must both be valid or both be null.";
        return FrameStatus::Error;
    }

    const VkImageAspectFlags depthAspectMask =
        hasCompleteDepthArg ? depthImageAspectMask(depthFormat) : 0;
    if (hasCompleteDepthArg && depthAspectMask == 0) {
        error = "Cannot render frame: invalid or unsupported depthFormat for depth attachment.";
        return FrameStatus::Error;
    }

    if (drawBatch != nullptr && !drawBatch->commands.empty()) {
        if (drawBatch->pipeline == VK_NULL_HANDLE ||
            drawBatch->pipeline_layout == VK_NULL_HANDLE) {
            error = "Cannot render frame: invalid static mesh pipeline or layout handle.";
            return FrameStatus::Error;
        }
    }

    const std::uint32_t frameIndex = frameSync.currentFrameIndex();

    const bool hasOverlayDraw = (overlay != nullptr && !overlay->vertices.empty());
    if (hasOverlayDraw) {
        if (overlay->pipeline == VK_NULL_HANDLE ||
            overlay->pipeline_layout == VK_NULL_HANDLE ||
            frameIndex >= overlay->frame_vertex_buffers.size() ||
            overlay->frame_vertex_buffers[frameIndex].handle() == VK_NULL_HANDLE) {
            error = "Cannot render frame: invalid overlay pipeline or vertex buffer.";
            return FrameStatus::Error;
        }
        const VkDeviceSize requiredBytes =
            static_cast<VkDeviceSize>(overlay->vertices.size() * sizeof(OverlayVertex));
        if (requiredBytes > overlay->frame_vertex_buffers[frameIndex].size()) {
            error = "Cannot render frame: overlay vertex data exceeds buffer capacity.";
            return FrameStatus::Error;
        }
    }

    const bool hasMudDraw = (mud != nullptr && !mud->vertices.empty());
    if (hasMudDraw) {
        if (mud->pipeline == VK_NULL_HANDLE ||
            mud->pipeline_layout == VK_NULL_HANDLE ||
            frameIndex >= mud->frame_vertex_buffers.size() ||
            mud->frame_vertex_buffers[frameIndex].handle() == VK_NULL_HANDLE) {
            error = "Cannot render frame: invalid mud pipeline or vertex buffer.";
            return FrameStatus::Error;
        }
        const VkDeviceSize requiredBytes =
            static_cast<VkDeviceSize>(mud->vertices.size() * sizeof(MudVertex));
        if (requiredBytes > mud->frame_vertex_buffers[frameIndex].size()) {
            error = "Cannot render frame: mud vertex data exceeds buffer capacity.";
            return FrameStatus::Error;
        }
    }

    const bool hasSmokeDraw = (smoke != nullptr && !smoke->vertices.empty());
    if (hasSmokeDraw) {
        if (smoke->pipeline == VK_NULL_HANDLE ||
            smoke->pipeline_layout == VK_NULL_HANDLE ||
            frameIndex >= smoke->frame_vertex_buffers.size() ||
            smoke->frame_vertex_buffers[frameIndex].handle() == VK_NULL_HANDLE) {
            error = "Cannot render frame: invalid smoke pipeline or vertex buffer.";
            return FrameStatus::Error;
        }
        const VkDeviceSize requiredBytes =
            static_cast<VkDeviceSize>(smoke->vertices.size() * sizeof(SmokeVertex));
        if (requiredBytes > smoke->frame_vertex_buffers[frameIndex].size()) {
            error = "Cannot render frame: smoke vertex data exceeds buffer capacity.";
            return FrameStatus::Error;
        }
    }

    const bool hasPrecipitationDraw = (precipitation != nullptr && !precipitation->vertices.empty());
    if (hasPrecipitationDraw) {
        if (precipitation->pipeline == VK_NULL_HANDLE ||
            precipitation->pipeline_layout == VK_NULL_HANDLE ||
            frameIndex >= precipitation->frame_vertex_buffers.size() ||
            precipitation->frame_vertex_buffers[frameIndex].handle() == VK_NULL_HANDLE) {
            error = "Cannot render frame: invalid precipitation pipeline or vertex buffer.";
            return FrameStatus::Error;
        }
        const VkDeviceSize requiredBytes =
            static_cast<VkDeviceSize>(precipitation->vertices.size() * sizeof(PrecipitationVertex));
        if (requiredBytes > precipitation->frame_vertex_buffers[frameIndex].size()) {
            error = "Cannot render frame: precipitation vertex data exceeds buffer capacity.";
            return FrameStatus::Error;
        }
    }

    if (shadowPass != nullptr) {
        if (shadowPass->shadow_image == VK_NULL_HANDLE ||
            shadowPass->shadow_image_view == VK_NULL_HANDLE ||
            shadowPass->extent.width == 0 || shadowPass->extent.height == 0 ||
            shadowPass->default_pipeline == VK_NULL_HANDLE ||
            shadowPass->pipeline_layout == VK_NULL_HANDLE) {
            error = "Cannot render frame: invalid shadow pass resources.";
            return FrameStatus::Error;
        }
    }

    last_frame_timings_ = FramePhaseTimingsMs{};
    const bool collectTimings = timing_enabled_;
    using Clock = std::chrono::steady_clock;

    if (!skipFrameFenceWait) {
        const auto tWaitStart = collectTimings ? Clock::now() : Clock::time_point{};
        const FenceWaitStatus frameWait = frameSync.waitForFrame(frameIndex, error);
        if (collectTimings) {
            last_frame_timings_.wait_fence_ms = durationMs(tWaitStart, Clock::now());
        }
        if (frameWait != FenceWaitStatus::Signaled) {
            if (frameWait == FenceWaitStatus::Timeout && error.empty()) {
                error = "Timed out waiting for frame fence.";
            }
            return FrameStatus::Error;
        }
    }

    const auto tHostUploadStart = collectTimings ? Clock::now() : Clock::time_point{};
    if (hasOverlayDraw && !overlay->skip_upload) {
        const auto vertexBytes = std::as_bytes(overlay->vertices);
        const std::span<const std::uint8_t> byteSpan(
            reinterpret_cast<const std::uint8_t*>(vertexBytes.data()),
            vertexBytes.size()
        );
        if (!overlay->frame_vertex_buffers[frameIndex].uploadHostDataPersistent(byteSpan, error)) {
            return FrameStatus::Error;
        }
    }

    if (hasMudDraw) {
        const auto vertexBytes = std::as_bytes(mud->vertices);
        const std::span<const std::uint8_t> byteSpan(
            reinterpret_cast<const std::uint8_t*>(vertexBytes.data()),
            vertexBytes.size()
        );
        if (!mud->frame_vertex_buffers[frameIndex].uploadHostDataPersistent(byteSpan, error)) {
            return FrameStatus::Error;
        }
    }

    if (hasSmokeDraw) {
        const auto vertexBytes = std::as_bytes(smoke->vertices);
        const std::span<const std::uint8_t> byteSpan(
            reinterpret_cast<const std::uint8_t*>(vertexBytes.data()),
            vertexBytes.size()
        );
        if (!smoke->frame_vertex_buffers[frameIndex].uploadHostDataPersistent(byteSpan, error)) {
            return FrameStatus::Error;
        }
    }

    if (hasPrecipitationDraw) {
        const auto vertexBytes = std::as_bytes(precipitation->vertices);
        const std::span<const std::uint8_t> byteSpan(
            reinterpret_cast<const std::uint8_t*>(vertexBytes.data()),
            vertexBytes.size()
        );
        if (!precipitation->frame_vertex_buffers[frameIndex].uploadHostDataPersistent(byteSpan, error)) {
            return FrameStatus::Error;
        }
    }
    if (collectTimings) {
        last_frame_timings_.host_uploads_ms = durationMs(tHostUploadStart, Clock::now());
    }

    const VkSemaphore imageAvailableSemaphore = frameSync.imageAvailableSemaphores()[frameIndex];
    std::uint32_t imageIndex = 0;
    const auto tAcquireStart = collectTimings ? Clock::now() : Clock::time_point{};
    const VkResult acquireRes = ops_.acquire_next_image(
        device_,
        swapchain,
        std::numeric_limits<std::uint64_t>::max(),
        imageAvailableSemaphore,
        VK_NULL_HANDLE,
        &imageIndex
    );
    if (collectTimings) {
        last_frame_timings_.acquire_image_ms = durationMs(tAcquireStart, Clock::now());
    }

    bool acquireSuboptimal = false;
    if (acquireRes == VK_ERROR_OUT_OF_DATE_KHR) {
        error.clear();
        return FrameStatus::SwapchainOutOfDate;
    }
    if (acquireRes == VK_SUBOPTIMAL_KHR) {
        acquireSuboptimal = true;
    } else if (acquireRes != VK_SUCCESS) {
        error = "vkAcquireNextImageKHR failed (VkResult " +
                std::to_string(static_cast<int>(acquireRes)) + ").";
        return classifyErrorResult(acquireRes);
    }

    if (imageIndex >= images.size()) {
        error = "vkAcquireNextImageKHR returned out-of-range imageIndex " +
                std::to_string(imageIndex) + ".";
        return FrameStatus::Error;
    }

    const auto tImageWaitStart = collectTimings ? Clock::now() : Clock::time_point{};
    const FenceWaitStatus imageWait = frameSync.waitForImageInFlight(imageIndex, frameIndex, error);
    if (collectTimings) {
        last_frame_timings_.wait_image_ms = durationMs(tImageWaitStart, Clock::now());
    }
    if (imageWait == FenceWaitStatus::Timeout || imageWait == FenceWaitStatus::Error) {
        if (imageWait == FenceWaitStatus::Timeout && error.empty()) {
            error = "Timed out waiting for image-in-flight fence.";
        }
        return FrameStatus::Error;
    }

    const auto tRecordStart = collectTimings ? Clock::now() : Clock::time_point{};
    if (!commandPool.resetCommandBuffer(frameIndex, error)) {
        return FrameStatus::Error;
    }

    const VkCommandBuffer cmd = commandPool.commandBuffer(frameIndex);
    if (cmd == VK_NULL_HANDLE) {
        error = "Cannot record frame: command buffer is VK_NULL_HANDLE.";
        return FrameStatus::Error;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    const VkResult beginRes = ops_.begin_command_buffer(cmd, &beginInfo);
    if (beginRes != VK_SUCCESS) {
        error = "vkBeginCommandBuffer failed (VkResult " +
                std::to_string(static_cast<int>(beginRes)) + ").";
        return classifyErrorResult(beginRes);
    }

    const bool writeGpuTimestamps =
        (gpuTimestamps != nullptr &&
         gpuTimestamps->query_pool != VK_NULL_HANDLE &&
         ops_.cmd_reset_query_pool != nullptr &&
         ops_.cmd_write_timestamp != nullptr);
    auto markGpuTimestamp = [&](std::uint32_t queryIdx, VkPipelineStageFlagBits stage) {
        if (writeGpuTimestamps) {
            ops_.cmd_write_timestamp(cmd, stage, gpuTimestamps->query_pool, queryIdx);
        }
    };
    if (writeGpuTimestamps) {
        ops_.cmd_reset_query_pool(cmd, gpuTimestamps->query_pool, 0, GpuTimestampPassConfig::kQueryCount);
        markGpuTimestamp(0u, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }

    if (trackMask != nullptr) {
        if (!trackMask->recordUpdate(cmd, frameIndex, error)) {
            return FrameStatus::Error;
        }
    }

    if (trackProfileMask != nullptr) {
        if (!trackProfileMask->recordUpdate(cmd, frameIndex, error)) {
            return FrameStatus::Error;
        }
    }

    if (grassDeformMask != nullptr) {
        if (!grassDeformMask->recordUpdate(cmd, frameIndex, error)) {
            return FrameStatus::Error;
        }
    }

    if (waterSim != nullptr) {
        const float simDt = water ? water->sim_delta_seconds : 0.0f;
        const bool simPaused = water ? water->sim_paused : true;
        if (!waterSim->recordUpdate(cmd, simDt, simPaused, error)) {
            return FrameStatus::Error;
        }
    }
    markGpuTimestamp(1u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

    if (shadowPass != nullptr) {
        VkImageMemoryBarrier toShadowDepthBarrier{};
        toShadowDepthBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toShadowDepthBarrier.srcAccessMask = 0;
        toShadowDepthBarrier.dstAccessMask =
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        toShadowDepthBarrier.oldLayout = shadow_initialized_
            ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            : VK_IMAGE_LAYOUT_UNDEFINED;
        toShadowDepthBarrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        toShadowDepthBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShadowDepthBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShadowDepthBarrier.image = shadowPass->shadow_image;
        toShadowDepthBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        toShadowDepthBarrier.subresourceRange.baseMipLevel = 0;
        toShadowDepthBarrier.subresourceRange.levelCount = 1;
        toShadowDepthBarrier.subresourceRange.baseArrayLayer = 0;
        toShadowDepthBarrier.subresourceRange.layerCount = 1;

        ops_.cmd_pipeline_barrier(
            cmd,
            shadow_initialized_
                ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            0,
            0, nullptr,
            0, nullptr,
            1, &toShadowDepthBarrier
        );

        VkRenderingAttachmentInfo shadowDepthAttachment{};
        shadowDepthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        shadowDepthAttachment.imageView = shadowPass->shadow_image_view;
        shadowDepthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        shadowDepthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        shadowDepthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        shadowDepthAttachment.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

        VkRenderingInfo shadowRenderingInfo{};
        shadowRenderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        shadowRenderingInfo.renderArea = VkRect2D{{0, 0}, shadowPass->extent};
        shadowRenderingInfo.layerCount = 1;
        shadowRenderingInfo.colorAttachmentCount = 0;
        shadowRenderingInfo.pColorAttachments = nullptr;
        shadowRenderingInfo.pDepthAttachment = &shadowDepthAttachment;

        ops_.cmd_begin_rendering(cmd, &shadowRenderingInfo);

        const bool hasEnvShadow = (drawBatch != nullptr && !drawBatch->commands.empty());
        const bool hasVehShadow = (ssr != nullptr && ssr->vehicle_draw_batch != nullptr &&
                                   !ssr->vehicle_draw_batch->commands.empty());
        if (hasEnvShadow || hasVehShadow) {
            VkPipeline boundShadowPipeline = shadowPass->default_pipeline;
            ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, boundShadowPipeline);

            VkViewport shadowViewport{};
            shadowViewport.x = 0.0f;
            shadowViewport.y = 0.0f;
            shadowViewport.width = static_cast<float>(shadowPass->extent.width);
            shadowViewport.height = static_cast<float>(shadowPass->extent.height);
            shadowViewport.minDepth = 0.0f;
            shadowViewport.maxDepth = 1.0f;
            ops_.cmd_set_viewport(cmd, 0, 1, &shadowViewport);

            VkRect2D shadowScissor{{0, 0}, shadowPass->extent};
            ops_.cmd_set_scissor(cmd, 0, 1, &shadowScissor);

            const VkDeviceSize zeroOffset = 0;
            VkBuffer boundShadowVb = VK_NULL_HANDLE;
            VkBuffer boundShadowIb = VK_NULL_HANDLE;
            auto drawShadowBatch = [&](const StaticMeshDrawBatch* batch) {
                if (batch == nullptr) {
                    return;
                }
                for (const auto& draw : batch->commands) {
                    if (draw.skip_shadow ||
                        draw.vertex_buffer == VK_NULL_HANDLE || draw.index_buffer == VK_NULL_HANDLE ||
                        draw.index_count == 0) {
                        continue;
                    }
                    const VkPipeline targetShadowPipeline =
                        (draw.shadow_pipeline != VK_NULL_HANDLE)
                            ? draw.shadow_pipeline
                            : shadowPass->default_pipeline;
                    if (targetShadowPipeline != boundShadowPipeline) {
                        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetShadowPipeline);
                        boundShadowPipeline = targetShadowPipeline;
                    }
                    if (draw.vertex_buffer != boundShadowVb) {
                        ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &draw.vertex_buffer, &zeroOffset);
                        boundShadowVb = draw.vertex_buffer;
                    }
                    if (draw.index_buffer != boundShadowIb) {
                        ops_.cmd_bind_index_buffer(cmd, draw.index_buffer, 0, VK_INDEX_TYPE_UINT32);
                        boundShadowIb = draw.index_buffer;
                    }
                    ops_.cmd_push_constants(
                        cmd,
                        shadowPass->pipeline_layout,
                        VK_SHADER_STAGE_VERTEX_BIT,
                        0,
                        sizeof(ShadowPushConstants),
                        &draw.shadow_push_constants
                    );
                    ops_.cmd_draw_indexed(cmd, draw.index_count, 1, draw.first_index, 0, 0);
                }
            };

            drawShadowBatch(drawBatch);
            if (hasVehShadow) {
                drawShadowBatch(ssr->vehicle_draw_batch);
            }
        }

        ops_.cmd_end_rendering(cmd);

        VkImageMemoryBarrier toShadowSampleBarrier{};
        toShadowSampleBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toShadowSampleBarrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        toShadowSampleBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toShadowSampleBarrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        toShadowSampleBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toShadowSampleBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShadowSampleBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShadowSampleBarrier.image = shadowPass->shadow_image;
        toShadowSampleBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        toShadowSampleBarrier.subresourceRange.baseMipLevel = 0;
        toShadowSampleBarrier.subresourceRange.levelCount = 1;
        toShadowSampleBarrier.subresourceRange.baseArrayLayer = 0;
        toShadowSampleBarrier.subresourceRange.layerCount = 1;

        ops_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0,
            0, nullptr,
            0, nullptr,
            1, &toShadowSampleBarrier
        );
        shadow_initialized_ = true;
    }
    markGpuTimestamp(2u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

    auto uploadStagingImage = [&](const VehicleWetnessUploadData* upload) {
        if (upload == nullptr ||
            upload->image == VK_NULL_HANDLE ||
            frameIndex >= upload->frame_staging_buffers.size() ||
            upload->frame_staging_buffers[frameIndex].handle() == VK_NULL_HANDLE ||
            ops_.cmd_copy_buffer_to_image == nullptr) {
            return;
        }
        VkImageMemoryBarrier toTransferDst{};
        toTransferDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toTransferDst.srcAccessMask = upload->preserve_existing ? VK_ACCESS_SHADER_READ_BIT : 0;
        toTransferDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toTransferDst.oldLayout = upload->preserve_existing
            ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            : VK_IMAGE_LAYOUT_UNDEFINED;
        toTransferDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toTransferDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransferDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransferDst.image = upload->image;
        toTransferDst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ops_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &toTransferDst
        );

        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageOffset = upload->offset;
        region.imageExtent = upload->extent;
        ops_.cmd_copy_buffer_to_image(
            cmd,
            upload->frame_staging_buffers[frameIndex].handle(),
            upload->image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &region
        );

        VkImageMemoryBarrier toShaderRead{};
        toShaderRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toShaderRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toShaderRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toShaderRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toShaderRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toShaderRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShaderRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShaderRead.image = upload->image;
        toShaderRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ops_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &toShaderRead
        );
    };
    uploadStagingImage(vehicleWetness);
    uploadStagingImage(lagoonIce);
    uploadStagingImage(snowMask);
    markGpuTimestamp(3u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

    if (envCubemap != nullptr &&
        envCubemap->color_image != VK_NULL_HANDLE &&
        envCubemap->depth_image != VK_NULL_HANDLE &&
        envCubemap->depth_view != VK_NULL_HANDLE &&
        envCubemap->size > 0u &&
        envCubemap->face_count > 0u &&
        envCubemap->front_cull_mesh_pipeline != VK_NULL_HANDLE) {
        const VkExtent2D cubeExtent{envCubemap->size, envCubemap->size};
        const std::uint32_t clampedCount = std::min<std::uint32_t>(envCubemap->face_count, 6u);
        for (std::uint32_t fi = 0; fi < clampedCount; ++fi) {
            const std::uint32_t face = (envCubemap->face_start + fi) % 6u;
            if (envCubemap->face_views[face] == VK_NULL_HANDLE ||
                envCubemap->scene_descriptor_sets[face] == VK_NULL_HANDLE) {
                continue;
            }

            VkImageMemoryBarrier cubeColorToAttach{};
            cubeColorToAttach.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            cubeColorToAttach.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            cubeColorToAttach.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            cubeColorToAttach.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            cubeColorToAttach.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            cubeColorToAttach.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            cubeColorToAttach.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            cubeColorToAttach.image = envCubemap->color_image;
            cubeColorToAttach.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, face, 1};

            VkImageMemoryBarrier cubeDepthToAttach{};
            cubeDepthToAttach.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            cubeDepthToAttach.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            cubeDepthToAttach.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            cubeDepthToAttach.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            cubeDepthToAttach.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            cubeDepthToAttach.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            cubeDepthToAttach.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            cubeDepthToAttach.image = envCubemap->depth_image;
            cubeDepthToAttach.subresourceRange = {depthAspectMask, 0, 1, 0, 1};

            std::array<VkImageMemoryBarrier, 2> preCubeBarriers{cubeColorToAttach, cubeDepthToAttach};
            ops_.cmd_pipeline_barrier(
                cmd,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                0, 0, nullptr, 0, nullptr,
                static_cast<std::uint32_t>(preCubeBarriers.size()), preCubeBarriers.data()
            );

            VkRenderingAttachmentInfo cubeColorAtt{};
            cubeColorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            cubeColorAtt.imageView = envCubemap->face_views[face];
            cubeColorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            cubeColorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            cubeColorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            cubeColorAtt.clearValue.color = clearColor;

            VkRenderingAttachmentInfo cubeDepthAtt{};
            cubeDepthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            cubeDepthAtt.imageView = envCubemap->depth_view;
            cubeDepthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            cubeDepthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            cubeDepthAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            cubeDepthAtt.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

            VkRenderingInfo cubeRenderInfo{};
            cubeRenderInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            cubeRenderInfo.renderArea = VkRect2D{{0, 0}, cubeExtent};
            cubeRenderInfo.layerCount = 1;
            cubeRenderInfo.colorAttachmentCount = 1;
            cubeRenderInfo.pColorAttachments = &cubeColorAtt;
            cubeRenderInfo.pDepthAttachment = &cubeDepthAtt;

            ops_.cmd_begin_rendering(cmd, &cubeRenderInfo);

            VkViewport cubeViewport{
                0.0f, 0.0f,
                static_cast<float>(envCubemap->size),
                static_cast<float>(envCubemap->size),
                0.0f, 1.0f
            };
            ops_.cmd_set_viewport(cmd, 0, 1, &cubeViewport);
            VkRect2D cubeScissor{{0, 0}, cubeExtent};
            ops_.cmd_set_scissor(cmd, 0, 1, &cubeScissor);

            if (drawBatch != nullptr && !drawBatch->commands.empty()) {
                VkPipeline boundCubePipeline = envCubemap->front_cull_mesh_pipeline;
                ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, boundCubePipeline);
                ops_.cmd_bind_descriptor_sets(
                    cmd,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    drawBatch->pipeline_layout,
                    0,
                    1,
                    &envCubemap->scene_descriptor_sets[face],
                    0,
                    nullptr
                );
                const VkDeviceSize zeroOffset = 0;
                VkDescriptorSet boundCubeMatSet = VK_NULL_HANDLE;
                VkBuffer boundCubeVb = VK_NULL_HANDLE;
                VkBuffer boundCubeIb = VK_NULL_HANDLE;
                for (const auto& draw : drawBatch->commands) {
                    if (draw.skip_cubemap ||
                        draw.vertex_buffer == VK_NULL_HANDLE || draw.index_buffer == VK_NULL_HANDLE ||
                        draw.index_count == 0) {
                        continue;
                    }
                    const VkPipeline targetCubePipeline =
                        (draw.push_constants.flags[1] != 0u &&
                         envCubemap->front_cull_terrain_pipeline != VK_NULL_HANDLE)
                            ? envCubemap->front_cull_terrain_pipeline
                            : ((draw.push_constants.flags[0] != 0u &&
                                envCubemap->double_sided_mesh_pipeline != VK_NULL_HANDLE)
                                   ? envCubemap->double_sided_mesh_pipeline
                                   : envCubemap->front_cull_mesh_pipeline);
                    if (targetCubePipeline != boundCubePipeline) {
                        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetCubePipeline);
                        boundCubePipeline = targetCubePipeline;
                    }
                    const VkDescriptorSet targetMatSet =
                        (draw.material_descriptor_set != VK_NULL_HANDLE)
                            ? draw.material_descriptor_set
                            : drawBatch->default_material_descriptor_set;
                    if (targetMatSet != VK_NULL_HANDLE && targetMatSet != boundCubeMatSet) {
                        ops_.cmd_bind_descriptor_sets(
                            cmd,
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            drawBatch->pipeline_layout,
                            1,
                            1,
                            &targetMatSet,
                            0,
                            nullptr
                        );
                        boundCubeMatSet = targetMatSet;
                    }
                    if (draw.vertex_buffer != boundCubeVb) {
                        ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &draw.vertex_buffer, &zeroOffset);
                        boundCubeVb = draw.vertex_buffer;
                    }
                    if (draw.index_buffer != boundCubeIb) {
                        ops_.cmd_bind_index_buffer(cmd, draw.index_buffer, 0, VK_INDEX_TYPE_UINT32);
                        boundCubeIb = draw.index_buffer;
                    }
                    ops_.cmd_push_constants(
                        cmd,
                        drawBatch->pipeline_layout,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                        0,
                        sizeof(StaticMeshPushConstants),
                        &draw.push_constants
                    );
                    ops_.cmd_draw_indexed(cmd, draw.index_count, 1, draw.first_index, 0, 0);
                }
            }

            // Skip individual sub-pixel grass blades inside the 128x128 reflection cubemap
            // (terrain already provides the matching green/frosted/snow ground albedo).

            if (water != nullptr &&
                water->pipeline != VK_NULL_HANDLE &&
                water->pipeline_layout != VK_NULL_HANDLE &&
                water->vertex_buffer != VK_NULL_HANDLE &&
                water->index_buffer != VK_NULL_HANDLE &&
                water->index_count > 0 &&
                envCubemap->water_descriptor_sets[face] != VK_NULL_HANDLE) {
                ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, water->pipeline);
                ops_.cmd_bind_descriptor_sets(
                    cmd,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    water->pipeline_layout,
                    0,
                    1,
                    &envCubemap->water_descriptor_sets[face],
                    0,
                    nullptr
                );
                const VkDeviceSize zeroOffset = 0;
                ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &water->vertex_buffer, &zeroOffset);
                ops_.cmd_bind_index_buffer(cmd, water->index_buffer, 0, VK_INDEX_TYPE_UINT32);
                ops_.cmd_push_constants(
                    cmd,
                    water->pipeline_layout,
                    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                    0,
                    sizeof(WaterPushConstants),
                    &water->push_constants
                );
                ops_.cmd_draw_indexed(cmd, water->index_count, 1, 0, 0, 0);
            }

            ops_.cmd_end_rendering(cmd);

            if (envCubemap->mip_levels > 1u && ops_.cmd_blit_image != nullptr) {
                VkImageMemoryBarrier mip0ToSrc{};
                mip0ToSrc.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                mip0ToSrc.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                mip0ToSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                mip0ToSrc.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                mip0ToSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                mip0ToSrc.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                mip0ToSrc.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                mip0ToSrc.image = envCubemap->color_image;
                mip0ToSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, face, 1};
                ops_.cmd_pipeline_barrier(
                    cmd,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 0, nullptr, 1, &mip0ToSrc
                );

                std::int32_t mipWidth = static_cast<std::int32_t>(envCubemap->size);
                std::int32_t mipHeight = static_cast<std::int32_t>(envCubemap->size);
                for (std::uint32_t mip = 1; mip < envCubemap->mip_levels; ++mip) {
                    const std::int32_t nextWidth = std::max(1, mipWidth / 2);
                    const std::int32_t nextHeight = std::max(1, mipHeight / 2);

                    VkImageMemoryBarrier dstToTransfer{};
                    dstToTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    dstToTransfer.srcAccessMask = 0;
                    dstToTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    dstToTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    dstToTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    dstToTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    dstToTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    dstToTransfer.image = envCubemap->color_image;
                    dstToTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, face, 1};
                    ops_.cmd_pipeline_barrier(
                        cmd,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 0, nullptr, 0, nullptr, 1, &dstToTransfer
                    );

                    VkImageBlit blit{};
                    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, face, 1};
                    blit.srcOffsets[0] = {0, 0, 0};
                    blit.srcOffsets[1] = {mipWidth, mipHeight, 1};
                    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, face, 1};
                    blit.dstOffsets[0] = {0, 0, 0};
                    blit.dstOffsets[1] = {nextWidth, nextHeight, 1};
                    ops_.cmd_blit_image(
                        cmd,
                        envCubemap->color_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        envCubemap->color_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        1, &blit,
                        VK_FILTER_LINEAR
                    );

                    VkImageMemoryBarrier prevToRead{};
                    prevToRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    prevToRead.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    prevToRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    prevToRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    prevToRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    prevToRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    prevToRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    prevToRead.image = envCubemap->color_image;
                    prevToRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 1, face, 1};

                    const bool isLastMip = (mip + 1u == envCubemap->mip_levels);
                    VkImageMemoryBarrier curToNext{};
                    curToNext.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    curToNext.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    curToNext.dstAccessMask = isLastMip ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_TRANSFER_READ_BIT;
                    curToNext.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    curToNext.newLayout = isLastMip ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    curToNext.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    curToNext.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    curToNext.image = envCubemap->color_image;
                    curToNext.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, face, 1};

                    std::array<VkImageMemoryBarrier, 2> mipStepBarriers{prevToRead, curToNext};
                    ops_.cmd_pipeline_barrier(
                        cmd,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        isLastMip
                            ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                            : (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT),
                        0, 0, nullptr, 0, nullptr,
                        static_cast<std::uint32_t>(mipStepBarriers.size()), mipStepBarriers.data()
                    );

                    mipWidth = nextWidth;
                    mipHeight = nextHeight;
                }
            } else {
                VkImageMemoryBarrier cubeToRead{};
                cubeToRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cubeToRead.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                cubeToRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                cubeToRead.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                cubeToRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                cubeToRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                cubeToRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                cubeToRead.image = envCubemap->color_image;
                cubeToRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, face, 1};
                ops_.cmd_pipeline_barrier(
                    cmd,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, 1, &cubeToRead
                );
            }
        }
    }
    markGpuTimestamp(4u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

    const bool useOffscreenScene =
        inputs.scene_color_image != VK_NULL_HANDLE &&
        inputs.scene_color_view != VK_NULL_HANDLE &&
        inputs.scene_color_extent.width > 0 &&
        inputs.scene_color_extent.height > 0 &&
        ops_.cmd_blit_image != nullptr;
    const VkImage sceneColorImage = useOffscreenScene ? inputs.scene_color_image : images[imageIndex];
    const VkImageView sceneColorView = useOffscreenScene ? inputs.scene_color_view : imageViews[imageIndex];
    const VkExtent2D sceneExtent = useOffscreenScene ? inputs.scene_color_extent : extent;

    VkImageMemoryBarrier toColorBarrier{};
    toColorBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toColorBarrier.srcAccessMask = 0;
    toColorBarrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toColorBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toColorBarrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toColorBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColorBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColorBarrier.image = sceneColorImage;
    toColorBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toColorBarrier.subresourceRange.baseMipLevel = 0;
    toColorBarrier.subresourceRange.levelCount = 1;
    toColorBarrier.subresourceRange.baseArrayLayer = 0;
    toColorBarrier.subresourceRange.layerCount = 1;

    ops_.cmd_pipeline_barrier(
        cmd,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toColorBarrier
    );

    VkRenderingAttachmentInfo colorAttachment{};
    colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAttachment.imageView = sceneColorView;
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.clearValue.color = clearColor;

    VkRenderingAttachmentInfo depthAttachment{};
    if (hasCompleteDepthArg) {
        // Queue-ordered memory dependency: ensures prior frame's depth-stencil
        // writes complete and are available before UNDEFINED -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        // and LOAD_OP_CLEAR execute on the shared depth image.
        VkImageMemoryBarrier toDepthBarrier{};
        toDepthBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toDepthBarrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        toDepthBarrier.dstAccessMask =
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        toDepthBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        toDepthBarrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        toDepthBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDepthBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDepthBarrier.image = depthImage;
        toDepthBarrier.subresourceRange.aspectMask = depthAspectMask;
        toDepthBarrier.subresourceRange.baseMipLevel = 0;
        toDepthBarrier.subresourceRange.levelCount = 1;
        toDepthBarrier.subresourceRange.baseArrayLayer = 0;
        toDepthBarrier.subresourceRange.layerCount = 1;

        ops_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            0,
            0, nullptr,
            0, nullptr,
            1, &toDepthBarrier
        );

        depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depthAttachment.imageView = depthImageView;
        depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAttachment.storeOp = (ssr != nullptr) ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};
    }

    VkRenderingInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderingInfo.renderArea = VkRect2D{{0, 0}, sceneExtent};
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachments = &colorAttachment;
    if (hasCompleteDepthArg) {
        renderingInfo.pDepthAttachment = &depthAttachment;
    }

    ops_.cmd_begin_rendering(cmd, &renderingInfo);

    if (drawBatch != nullptr && !drawBatch->commands.empty()) {
        VkPipeline boundPipeline = drawBatch->pipeline;
        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, boundPipeline);

        if (drawBatch->descriptor_set != VK_NULL_HANDLE) {
            ops_.cmd_bind_descriptor_sets(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                drawBatch->pipeline_layout,
                0,
                1,
                &drawBatch->descriptor_set,
                0,
                nullptr
            );
        }

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(sceneExtent.width);
        viewport.height = static_cast<float>(sceneExtent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        ops_.cmd_set_viewport(cmd, 0, 1, &viewport);

        VkRect2D scissor{{0, 0}, sceneExtent};
        ops_.cmd_set_scissor(cmd, 0, 1, &scissor);

        const VkDeviceSize zeroOffset = 0;
        VkDescriptorSet boundMatSet = VK_NULL_HANDLE;
        VkBuffer boundMainVb = VK_NULL_HANDLE;
        VkBuffer boundMainIb = VK_NULL_HANDLE;
        for (const auto& draw : drawBatch->commands) {
            if (draw.skip_main ||
                draw.vertex_buffer == VK_NULL_HANDLE || draw.index_buffer == VK_NULL_HANDLE ||
                draw.index_count == 0) {
                continue;
            }
            const VkPipeline targetPipeline =
                (draw.pipeline != VK_NULL_HANDLE) ? draw.pipeline : drawBatch->pipeline;
            if (targetPipeline != boundPipeline) {
                ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetPipeline);
                boundPipeline = targetPipeline;
            }
            const VkDescriptorSet targetMatSet =
                (draw.material_descriptor_set != VK_NULL_HANDLE)
                    ? draw.material_descriptor_set
                    : drawBatch->default_material_descriptor_set;
            if (targetMatSet != VK_NULL_HANDLE && targetMatSet != boundMatSet) {
                ops_.cmd_bind_descriptor_sets(
                    cmd,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    drawBatch->pipeline_layout,
                    1,
                    1,
                    &targetMatSet,
                    0,
                    nullptr
                );
                boundMatSet = targetMatSet;
            }
            if (draw.vertex_buffer != boundMainVb) {
                ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &draw.vertex_buffer, &zeroOffset);
                boundMainVb = draw.vertex_buffer;
            }
            if (draw.index_buffer != boundMainIb) {
                ops_.cmd_bind_index_buffer(cmd, draw.index_buffer, 0, VK_INDEX_TYPE_UINT32);
                boundMainIb = draw.index_buffer;
            }
            ops_.cmd_push_constants(
                cmd,
                drawBatch->pipeline_layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                sizeof(StaticMeshPushConstants),
                &draw.push_constants
            );
            ops_.cmd_draw_indexed(cmd, draw.index_count, 1, draw.first_index, 0, 0);
        }
    }

    if (grass != nullptr &&
        grass->pipeline != VK_NULL_HANDLE &&
        grass->pipeline_layout != VK_NULL_HANDLE &&
        grass->vertex_buffer != VK_NULL_HANDLE &&
        grass->index_buffer != VK_NULL_HANDLE &&
        grass->instance_buffer != VK_NULL_HANDLE &&
        !grass->chunk_draws.empty()) {
        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grass->pipeline);
        if (grass->descriptor_set != VK_NULL_HANDLE) {
            ops_.cmd_bind_descriptor_sets(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                grass->pipeline_layout,
                0,
                1,
                &grass->descriptor_set,
                0,
                nullptr
            );
        }
        if (drawBatch == nullptr || drawBatch->commands.empty()) {
            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<float>(sceneExtent.width);
            viewport.height = static_cast<float>(sceneExtent.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            ops_.cmd_set_viewport(cmd, 0, 1, &viewport);

            VkRect2D scissor{{0, 0}, sceneExtent};
            ops_.cmd_set_scissor(cmd, 0, 1, &scissor);
        }

        const std::array<VkBuffer, 2> grassVbs{grass->vertex_buffer, grass->instance_buffer};
        const std::array<VkDeviceSize, 2> grassOffsets{0, 0};
        ops_.cmd_bind_vertex_buffers(cmd, 0, 2, grassVbs.data(), grassOffsets.data());
        ops_.cmd_bind_index_buffer(cmd, grass->index_buffer, 0, VK_INDEX_TYPE_UINT32);
        ops_.cmd_push_constants(
            cmd,
            grass->pipeline_layout,
            VK_SHADER_STAGE_VERTEX_BIT,
            0,
            sizeof(GrassPushConstants),
            &grass->push_constants
        );
        for (const auto& chunkDraw : grass->chunk_draws) {
            if (chunkDraw.archetype >= grass->archetype_lods.size() ||
                chunkDraw.lod >= grass->archetype_lods[chunkDraw.archetype].size() ||
                chunkDraw.instance_count == 0u) {
                continue;
            }
            const auto& lodRange = grass->archetype_lods[chunkDraw.archetype][chunkDraw.lod];
            if (lodRange.index_count == 0u) {
                continue;
            }
            ops_.cmd_draw_indexed(
                cmd,
                lodRange.index_count,
                chunkDraw.instance_count,
                lodRange.first_index,
                0,
                chunkDraw.first_instance
            );
        }
    }

    bool wroteSsrTimestamps = false;
    if (ssr != nullptr &&
        ssr->color_image != VK_NULL_HANDLE &&
        ssr->depth_image != VK_NULL_HANDLE &&
        ssr->vehicle_draw_batch != nullptr &&
        !ssr->vehicle_draw_batch->commands.empty() &&
        hasCompleteDepthArg &&
        ops_.cmd_copy_image != nullptr) {
        ops_.cmd_end_rendering(cmd);
        markGpuTimestamp(5u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

        auto makeBarrier = [](VkImage img, VkImageAspectFlags aspect,
                              VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                              VkImageLayout oldLayout, VkImageLayout newLayout) {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.srcAccessMask = srcAccess;
            b.dstAccessMask = dstAccess;
            b.oldLayout = oldLayout;
            b.newLayout = newLayout;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange = {aspect, 0, 1, 0, 1};
            return b;
        };

        std::array<VkImageMemoryBarrier, 4> preCopyBarriers{
            makeBarrier(sceneColorImage, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            makeBarrier(ssr->color_image, VK_IMAGE_ASPECT_COLOR_BIT,
                        0, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            makeBarrier(depthImage, depthAspectMask,
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            makeBarrier(ssr->depth_image, VK_IMAGE_ASPECT_DEPTH_BIT,
                        0, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
        };
        ops_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr,
            static_cast<std::uint32_t>(preCopyBarriers.size()), preCopyBarriers.data()
        );

        const VkExtent2D copyExt{
            std::min(sceneExtent.width, ssr->extent.width),
            std::min(sceneExtent.height, ssr->extent.height)
        };
        VkImageCopy colorCopy{};
        colorCopy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        colorCopy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        colorCopy.extent = {copyExt.width, copyExt.height, 1};
        ops_.cmd_copy_image(
            cmd,
            sceneColorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            ssr->color_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1, &colorCopy
        );

        VkImageCopy depthCopy{};
        depthCopy.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        depthCopy.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        depthCopy.extent = {copyExt.width, copyExt.height, 1};
        ops_.cmd_copy_image(
            cmd,
            depthImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            ssr->depth_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1, &depthCopy
        );

        std::array<VkImageMemoryBarrier, 4> postCopyBarriers{
            makeBarrier(sceneColorImage, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT,
                        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
            makeBarrier(ssr->color_image, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            makeBarrier(depthImage, depthAspectMask,
                        VK_ACCESS_TRANSFER_READ_BIT,
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            makeBarrier(ssr->depth_image, VK_IMAGE_ASPECT_DEPTH_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
        };
        ops_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr,
            static_cast<std::uint32_t>(postCopyBarriers.size()), postCopyBarriers.data()
        );

        colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        markGpuTimestamp(6u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        wroteSsrTimestamps = true;
        ops_.cmd_begin_rendering(cmd, &renderingInfo);

        const auto* vehBatch = ssr->vehicle_draw_batch;
        VkPipeline boundVehPipeline = vehBatch->pipeline;
        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, boundVehPipeline);
        if (vehBatch->descriptor_set != VK_NULL_HANDLE) {
            ops_.cmd_bind_descriptor_sets(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                vehBatch->pipeline_layout,
                0,
                1,
                &vehBatch->descriptor_set,
                0,
                nullptr
            );
        }
        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(sceneExtent.width);
        viewport.height = static_cast<float>(sceneExtent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        ops_.cmd_set_viewport(cmd, 0, 1, &viewport);
        VkRect2D scissor{{0, 0}, sceneExtent};
        ops_.cmd_set_scissor(cmd, 0, 1, &scissor);

        const VkDeviceSize zeroOffset = 0;
        VkDescriptorSet boundVehMatSet = VK_NULL_HANDLE;
        VkBuffer boundVehVb = VK_NULL_HANDLE;
        VkBuffer boundVehIb = VK_NULL_HANDLE;
        for (const auto& draw : vehBatch->commands) {
            if (draw.vertex_buffer == VK_NULL_HANDLE || draw.index_buffer == VK_NULL_HANDLE ||
                draw.index_count == 0) {
                continue;
            }
            const VkPipeline targetPipeline =
                (draw.pipeline != VK_NULL_HANDLE) ? draw.pipeline : vehBatch->pipeline;
            if (targetPipeline != boundVehPipeline) {
                ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetPipeline);
                boundVehPipeline = targetPipeline;
            }
            const VkDescriptorSet targetMatSet =
                (draw.material_descriptor_set != VK_NULL_HANDLE)
                    ? draw.material_descriptor_set
                    : vehBatch->default_material_descriptor_set;
            if (targetMatSet != VK_NULL_HANDLE && targetMatSet != boundVehMatSet) {
                ops_.cmd_bind_descriptor_sets(
                    cmd,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    vehBatch->pipeline_layout,
                    1,
                    1,
                    &targetMatSet,
                    0,
                    nullptr
                );
                boundVehMatSet = targetMatSet;
            }
            if (draw.vertex_buffer != boundVehVb) {
                ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &draw.vertex_buffer, &zeroOffset);
                boundVehVb = draw.vertex_buffer;
            }
            if (draw.index_buffer != boundVehIb) {
                ops_.cmd_bind_index_buffer(cmd, draw.index_buffer, 0, VK_INDEX_TYPE_UINT32);
                boundVehIb = draw.index_buffer;
            }
            ops_.cmd_push_constants(
                cmd,
                vehBatch->pipeline_layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                sizeof(StaticMeshPushConstants),
                &draw.push_constants
            );
            ops_.cmd_draw_indexed(cmd, draw.index_count, 1, draw.first_index, 0, 0);
        }
    }

    if (water != nullptr &&
        water->pipeline != VK_NULL_HANDLE &&
        water->pipeline_layout != VK_NULL_HANDLE &&
        water->vertex_buffer != VK_NULL_HANDLE &&
        water->index_buffer != VK_NULL_HANDLE &&
        water->index_count > 0) {
        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, water->pipeline);
        if (water->descriptor_set != VK_NULL_HANDLE) {
            ops_.cmd_bind_descriptor_sets(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                water->pipeline_layout,
                0,
                1,
                &water->descriptor_set,
                0,
                nullptr
            );
        }
        if (drawBatch == nullptr || drawBatch->commands.empty()) {
            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<float>(sceneExtent.width);
            viewport.height = static_cast<float>(sceneExtent.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            ops_.cmd_set_viewport(cmd, 0, 1, &viewport);

            VkRect2D scissor{{0, 0}, sceneExtent};
            ops_.cmd_set_scissor(cmd, 0, 1, &scissor);
        }
        const VkDeviceSize zeroOffset = 0;
        ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &water->vertex_buffer, &zeroOffset);
        ops_.cmd_bind_index_buffer(cmd, water->index_buffer, 0, VK_INDEX_TYPE_UINT32);
        ops_.cmd_push_constants(
            cmd,
            water->pipeline_layout,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0,
            sizeof(WaterPushConstants),
            &water->push_constants
        );
        ops_.cmd_draw_indexed(cmd, water->index_count, 1, 0, 0, 0);
    }

    if (hasMudDraw) {
        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mud->pipeline);

        if (drawBatch == nullptr || drawBatch->commands.empty()) {
            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<float>(sceneExtent.width);
            viewport.height = static_cast<float>(sceneExtent.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            ops_.cmd_set_viewport(cmd, 0, 1, &viewport);

            VkRect2D scissor{{0, 0}, sceneExtent};
            ops_.cmd_set_scissor(cmd, 0, 1, &scissor);
        }

        const VkBuffer mudVb = mud->frame_vertex_buffers[frameIndex].handle();
        const VkDeviceSize zeroOffset = 0;
        ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &mudVb, &zeroOffset);

        ops_.cmd_push_constants(
            cmd,
            mud->pipeline_layout,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0,
            sizeof(MudPushConstants),
            &mud->push_constants
        );
        ops_.cmd_draw(
            cmd,
            static_cast<std::uint32_t>(mud->vertices.size()),
            1,
            0,
            0
        );
    }

    if (hasSmokeDraw) {
        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, smoke->pipeline);

        if (drawBatch == nullptr || drawBatch->commands.empty()) {
            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<float>(sceneExtent.width);
            viewport.height = static_cast<float>(sceneExtent.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            ops_.cmd_set_viewport(cmd, 0, 1, &viewport);

            VkRect2D scissor{{0, 0}, sceneExtent};
            ops_.cmd_set_scissor(cmd, 0, 1, &scissor);
        }

        const VkBuffer smokeVb = smoke->frame_vertex_buffers[frameIndex].handle();
        const VkDeviceSize zeroOffset = 0;
        ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &smokeVb, &zeroOffset);

        ops_.cmd_push_constants(
            cmd,
            smoke->pipeline_layout,
            VK_SHADER_STAGE_VERTEX_BIT,
            0,
            sizeof(SmokePushConstants),
            &smoke->push_constants
        );
        ops_.cmd_draw(
            cmd,
            static_cast<std::uint32_t>(smoke->vertices.size()),
            1,
            0,
            0
        );
    }

    if (hasPrecipitationDraw) {
        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, precipitation->pipeline);

        if (drawBatch == nullptr || drawBatch->commands.empty()) {
            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<float>(sceneExtent.width);
            viewport.height = static_cast<float>(sceneExtent.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            ops_.cmd_set_viewport(cmd, 0, 1, &viewport);

            VkRect2D scissor{{0, 0}, sceneExtent};
            ops_.cmd_set_scissor(cmd, 0, 1, &scissor);
        }

        const VkBuffer precipVb = precipitation->frame_vertex_buffers[frameIndex].handle();
        const VkDeviceSize zeroOffset = 0;
        ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &precipVb, &zeroOffset);

        ops_.cmd_push_constants(
            cmd,
            precipitation->pipeline_layout,
            VK_SHADER_STAGE_VERTEX_BIT,
            0,
            sizeof(PrecipitationPushConstants),
            &precipitation->push_constants
        );
        ops_.cmd_draw(
            cmd,
            static_cast<std::uint32_t>(precipitation->vertices.size()),
            1,
            0,
            0
        );
    }

    if (useOffscreenScene) {
        ops_.cmd_end_rendering(cmd);

        std::array<VkImageMemoryBarrier, 2> preBlitBarriers{};
        preBlitBarriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        preBlitBarriers[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        preBlitBarriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        preBlitBarriers[0].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        preBlitBarriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        preBlitBarriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBlitBarriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBlitBarriers[0].image = sceneColorImage;
        preBlitBarriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        preBlitBarriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        preBlitBarriers[1].srcAccessMask = 0;
        preBlitBarriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        preBlitBarriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        preBlitBarriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        preBlitBarriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBlitBarriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBlitBarriers[1].image = images[imageIndex];
        preBlitBarriers[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        ops_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr,
            static_cast<std::uint32_t>(preBlitBarriers.size()), preBlitBarriers.data()
        );

        const double srcAspect = static_cast<double>(sceneExtent.width) / static_cast<double>(sceneExtent.height);
        const double dstAspect = static_cast<double>(extent.width) / static_cast<double>(extent.height);
        std::int32_t dstX0 = 0;
        std::int32_t dstY0 = 0;
        std::int32_t dstX1 = static_cast<std::int32_t>(extent.width);
        std::int32_t dstY1 = static_cast<std::int32_t>(extent.height);
        if (srcAspect > dstAspect) {
            const std::int32_t fitH = std::max(
                1,
                static_cast<std::int32_t>(std::lround(static_cast<double>(extent.width) / srcAspect))
            );
            dstY0 = (static_cast<std::int32_t>(extent.height) - fitH) / 2;
            dstY1 = dstY0 + fitH;
        } else if (srcAspect < dstAspect) {
            const std::int32_t fitW = std::max(
                1,
                static_cast<std::int32_t>(std::lround(static_cast<double>(extent.height) * srcAspect))
            );
            dstX0 = (static_cast<std::int32_t>(extent.width) - fitW) / 2;
            dstX1 = dstX0 + fitW;
        }

        const bool isLetterboxed =
            dstX0 != 0 || dstY0 != 0 ||
            dstX1 != static_cast<std::int32_t>(extent.width) ||
            dstY1 != static_cast<std::int32_t>(extent.height);
        if (isLetterboxed && ops_.cmd_clear_color_image != nullptr) {
            const VkClearColorValue blackClear{{0.0f, 0.0f, 0.0f, 1.0f}};
            const VkImageSubresourceRange fullColorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ops_.cmd_clear_color_image(
                cmd,
                images[imageIndex],
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                &blackClear,
                1,
                &fullColorRange
            );
            VkImageMemoryBarrier clearToBlitBarrier{};
            clearToBlitBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            clearToBlitBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            clearToBlitBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            clearToBlitBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            clearToBlitBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            clearToBlitBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            clearToBlitBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            clearToBlitBarrier.image = images[imageIndex];
            clearToBlitBarrier.subresourceRange = fullColorRange;
            ops_.cmd_pipeline_barrier(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr,
                1, &clearToBlitBarrier
            );
        }

        VkImageBlit blitRegion{};
        blitRegion.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blitRegion.srcOffsets[0] = {0, 0, 0};
        blitRegion.srcOffsets[1] = {
            static_cast<std::int32_t>(sceneExtent.width),
            static_cast<std::int32_t>(sceneExtent.height),
            1
        };
        blitRegion.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blitRegion.dstOffsets[0] = {dstX0, dstY0, 0};
        blitRegion.dstOffsets[1] = {dstX1, dstY1, 1};
        ops_.cmd_blit_image(
            cmd,
            sceneColorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            images[imageIndex], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1, &blitRegion,
            VK_FILTER_LINEAR
        );

        VkImageMemoryBarrier postBlitToUiBarrier{};
        postBlitToUiBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        postBlitToUiBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        postBlitToUiBarrier.dstAccessMask =
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        postBlitToUiBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        postBlitToUiBarrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        postBlitToUiBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postBlitToUiBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postBlitToUiBarrier.image = images[imageIndex];
        postBlitToUiBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ops_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0, 0, nullptr, 0, nullptr,
            1, &postBlitToUiBarrier
        );

        VkRenderingAttachmentInfo uiColorAttachment{};
        uiColorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        uiColorAttachment.imageView = imageViews[imageIndex];
        uiColorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        uiColorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        uiColorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo uiRenderingInfo{};
        uiRenderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        uiRenderingInfo.renderArea = VkRect2D{{0, 0}, extent};
        uiRenderingInfo.layerCount = 1;
        uiRenderingInfo.colorAttachmentCount = 1;
        uiRenderingInfo.pColorAttachments = &uiColorAttachment;
        ops_.cmd_begin_rendering(cmd, &uiRenderingInfo);

        VkViewport uiViewport{};
        uiViewport.x = 0.0f;
        uiViewport.y = 0.0f;
        uiViewport.width = static_cast<float>(extent.width);
        uiViewport.height = static_cast<float>(extent.height);
        uiViewport.minDepth = 0.0f;
        uiViewport.maxDepth = 1.0f;
        ops_.cmd_set_viewport(cmd, 0, 1, &uiViewport);
        VkRect2D uiScissor{{0, 0}, extent};
        ops_.cmd_set_scissor(cmd, 0, 1, &uiScissor);
    }

    if (hasOverlayDraw) {
        ops_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, overlay->pipeline);

        if (drawBatch == nullptr || drawBatch->commands.empty() || useOffscreenScene) {
            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<float>(extent.width);
            viewport.height = static_cast<float>(extent.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            ops_.cmd_set_viewport(cmd, 0, 1, &viewport);

            VkRect2D scissor{{0, 0}, extent};
            ops_.cmd_set_scissor(cmd, 0, 1, &scissor);
        }

        const VkBuffer overlayVb = overlay->frame_vertex_buffers[frameIndex].handle();
        const VkDeviceSize zeroOffset = 0;
        ops_.cmd_bind_vertex_buffers(cmd, 0, 1, &overlayVb, &zeroOffset);

        const OverlayPushConstants overlayPc{
            static_cast<float>(extent.width),
            static_cast<float>(extent.height)
        };
        ops_.cmd_push_constants(
            cmd,
            overlay->pipeline_layout,
            VK_SHADER_STAGE_VERTEX_BIT,
            0,
            sizeof(OverlayPushConstants),
            &overlayPc
        );
        ops_.cmd_draw(
            cmd,
            static_cast<std::uint32_t>(overlay->vertices.size()),
            1,
            0,
            0
        );
    }

    if (inputs.record_imgui != nullptr) {
        inputs.record_imgui(cmd, inputs.record_imgui_user_data);
    }

    ops_.cmd_end_rendering(cmd);

    VkImageMemoryBarrier toPresentBarrier{};
    toPresentBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toPresentBarrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toPresentBarrier.dstAccessMask = 0;
    toPresentBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toPresentBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    toPresentBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toPresentBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toPresentBarrier.image = images[imageIndex];
    toPresentBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toPresentBarrier.subresourceRange.baseMipLevel = 0;
    toPresentBarrier.subresourceRange.levelCount = 1;
    toPresentBarrier.subresourceRange.baseArrayLayer = 0;
    toPresentBarrier.subresourceRange.layerCount = 1;

    ops_.cmd_pipeline_barrier(
        cmd,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toPresentBarrier
    );
    if (!wroteSsrTimestamps) {
        markGpuTimestamp(5u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        markGpuTimestamp(6u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    markGpuTimestamp(7u, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

    const VkResult endRes = ops_.end_command_buffer(cmd);
    if (collectTimings) {
        last_frame_timings_.record_commands_ms = durationMs(tRecordStart, Clock::now());
    }
    if (endRes != VK_SUCCESS) {
        error = "vkEndCommandBuffer failed (VkResult " +
                std::to_string(static_cast<int>(endRes)) + ").";
        return classifyErrorResult(endRes);
    }

    const auto tSubmitStart = collectTimings ? Clock::now() : Clock::time_point{};
    if (!frameSync.resetFrameFence(frameIndex, error)) {
        return FrameStatus::Error;
    }

    const VkSemaphore renderFinishedSemaphore = frameSync.renderFinishedSemaphores()[imageIndex];
    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkFence frameFence = frameSync.inFlightFences()[frameIndex];

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.waitSemaphoreCount = 1;
    submitInfo.pWaitSemaphores = &imageAvailableSemaphore;
    submitInfo.pWaitDstStageMask = &waitStage;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;
    submitInfo.signalSemaphoreCount = 1;
    submitInfo.pSignalSemaphores = &renderFinishedSemaphore;

    const VkResult submitRes = ops_.queue_submit(graphics_queue_, 1, &submitInfo, frameFence);
    if (collectTimings) {
        last_frame_timings_.queue_submit_ms = durationMs(tSubmitStart, Clock::now());
    }
    if (submitRes != VK_SUCCESS) {
        session_invalidated_ = true;
        error = "vkQueueSubmit failed after fence reset (VkResult " +
                std::to_string(static_cast<int>(submitRes)) + ").";
        return classifyErrorResult(submitRes);
    }

    if (!frameSync.markImageInFlight(imageIndex, frameIndex, error)) {
        session_invalidated_ = true;
        return FrameStatus::Error;
    }

    VkPresentInfoKHR presentInfo{};
    presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = &renderFinishedSemaphore;
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &swapchain;
    presentInfo.pImageIndices = &imageIndex;

    const auto tPresentStart = collectTimings ? Clock::now() : Clock::time_point{};
    const VkResult presentRes = ops_.queue_present(present_queue_, &presentInfo);
    if (collectTimings) {
        last_frame_timings_.queue_present_ms = durationMs(tPresentStart, Clock::now());
        last_frame_timings_.valid = true;
    }

    frameSync.advanceFrame();

    if (presentRes == VK_ERROR_DEVICE_LOST) {
        error = "vkQueuePresentKHR failed with VK_ERROR_DEVICE_LOST.";
        return FrameStatus::DeviceLost;
    }
    if (presentRes == VK_ERROR_OUT_OF_DATE_KHR) {
        error.clear();
        return FrameStatus::SwapchainOutOfDate;
    }
    if (presentRes != VK_SUCCESS && presentRes != VK_SUBOPTIMAL_KHR) {
        error = "vkQueuePresentKHR failed (VkResult " +
                std::to_string(static_cast<int>(presentRes)) + ").";
        return FrameStatus::Error;
    }

    error.clear();
    if (acquireSuboptimal || presentRes == VK_SUBOPTIMAL_KHR) {
        return FrameStatus::SwapchainSuboptimal;
    }
    return FrameStatus::Rendered;
}

} // namespace offroad::renderer
