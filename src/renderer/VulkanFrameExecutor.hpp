#pragma once

#include "renderer/VulkanBuffer.hpp"
#include "renderer/VulkanGrassPipeline.hpp"
#include "renderer/VulkanMeshPipeline.hpp"
#include "renderer/VulkanMudPipeline.hpp"
#include "renderer/VulkanOverlayPipeline.hpp"
#include "renderer/VulkanPrecipitationPipeline.hpp"
#include "renderer/VulkanShadowPipeline.hpp"
#include "renderer/VulkanSmokePipeline.hpp"
#include "renderer/VulkanWaterPipeline.hpp"
#include "world/GrassSystem.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace offroad::renderer {

class VulkanCommandPool;
class VulkanDepthImage;
class VulkanDevice;
class VulkanFrameSync;
class VulkanSwapchain;
class VulkanSwapchainImageViews;
class VulkanTrackMask;
class VulkanGrassDeformMask;
class VulkanWaterSim;

struct StaticMeshDrawCommand {
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    std::uint32_t index_count = 0;
    StaticMeshPushConstants push_constants{};
    VkPipeline pipeline = VK_NULL_HANDLE;
    ShadowPushConstants shadow_push_constants{};
    VkPipeline shadow_pipeline = VK_NULL_HANDLE;
    VkDescriptorSet material_descriptor_set = VK_NULL_HANDLE;
    bool skip_cubemap = false;
    bool skip_shadow = false;
    bool skip_main = false;
    std::uint32_t first_index = 0;
};

struct StaticMeshDrawBatch {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    std::span<const StaticMeshDrawCommand> commands;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkDescriptorSet default_material_descriptor_set = VK_NULL_HANDLE;
};

struct ShadowPassData {
    VkImage shadow_image = VK_NULL_HANDLE;
    VkImageView shadow_image_view = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkPipeline default_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
};

struct OverlayDrawData {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    std::span<VulkanBuffer> frame_vertex_buffers;
    std::span<const OverlayVertex> vertices;
    bool skip_upload = false;
};

struct SmokeDrawData {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    std::span<VulkanBuffer> frame_vertex_buffers;
    std::span<const SmokeVertex> vertices;
    SmokePushConstants push_constants{};
};

struct MudDrawData {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    std::span<VulkanBuffer> frame_vertex_buffers;
    std::span<const MudVertex> vertices;
    MudPushConstants push_constants{};
};

struct PrecipitationDrawData {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    std::span<VulkanBuffer> frame_vertex_buffers;
    std::span<const PrecipitationVertex> vertices;
    PrecipitationPushConstants push_constants{};
};

struct SsrSceneCopyData {
    VkImage color_image = VK_NULL_HANDLE;
    VkImage depth_image = VK_NULL_HANDLE;
    VkExtent2D extent{};
    const StaticMeshDrawBatch* vehicle_draw_batch = nullptr;
};

struct EnvCubemapPassData {
    VkImage color_image = VK_NULL_HANDLE;
    std::array<VkImageView, 6> face_views{};
    VkImage depth_image = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    std::uint32_t size = 128;
    std::uint32_t mip_levels = 1;
    std::uint32_t face_start = 0;
    std::uint32_t face_count = 1;
    VkPipeline front_cull_mesh_pipeline = VK_NULL_HANDLE;
    VkPipeline front_cull_terrain_pipeline = VK_NULL_HANDLE;
    VkPipeline double_sided_mesh_pipeline = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 6> scene_descriptor_sets{};
    std::array<VkDescriptorSet, 6> water_descriptor_sets{};
};

struct VehicleWetnessUploadData {
    VkImage image = VK_NULL_HANDLE;
    std::span<const VulkanBuffer> frame_staging_buffers;
    VkExtent3D extent{12, 40, 24};
    VkOffset3D offset{0, 0, 0};
    bool preserve_existing = false;
};

struct GrassDrawData {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    VkBuffer instance_buffer = VK_NULL_HANDLE;
    std::array<std::array<offroad::world::GrassLodRange, 3>, offroad::world::kGrassArchetypeCount> archetype_lods{};
    std::span<const offroad::world::GrassChunkDraw> chunk_draws;
    GrassPushConstants push_constants{};
};

struct WaterDrawData {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    std::uint32_t index_count = 0;
    std::uint32_t first_index = 0;
    WaterPushConstants push_constants{};
    float sim_delta_seconds = 0.0f;
    bool sim_paused = true;
};

enum class FrameStatus {
    Rendered,
    SwapchainSuboptimal,
    SwapchainOutOfDate,
    DeviceLost,
    Error
};

struct GpuTimestampPassConfig {
    static constexpr std::uint32_t kQueryCount = 8u;
    VkQueryPool query_pool = VK_NULL_HANDLE;
};

struct FramePhaseTimingsMs {
    double wait_fence_ms = 0.0;
    double host_uploads_ms = 0.0;
    double acquire_image_ms = 0.0;
    double wait_image_ms = 0.0;
    double record_commands_ms = 0.0;
    double queue_submit_ms = 0.0;
    double queue_present_ms = 0.0;
    bool valid = false;
};

struct FrameExecutorOps {
    using AcquireNextImageFn = VkResult (*)(
        VkDevice,
        VkSwapchainKHR,
        std::uint64_t,
        VkSemaphore,
        VkFence,
        std::uint32_t*
    );
    using BeginCommandBufferFn = VkResult (*)(
        VkCommandBuffer,
        const VkCommandBufferBeginInfo*
    );
    using EndCommandBufferFn = VkResult (*)(
        VkCommandBuffer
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
    using CmdBeginRenderingFn = void (*)(
        VkCommandBuffer,
        const VkRenderingInfo*
    );
    using CmdEndRenderingFn = void (*)(
        VkCommandBuffer
    );
    using QueueSubmitFn = VkResult (*)(
        VkQueue,
        std::uint32_t,
        const VkSubmitInfo*,
        VkFence
    );
    using QueuePresentFn = VkResult (*)(
        VkQueue,
        const VkPresentInfoKHR*
    );
    using CmdBindPipelineFn = void (*)(
        VkCommandBuffer,
        VkPipelineBindPoint,
        VkPipeline
    );
    using CmdCopyImageFn = void (*)(
        VkCommandBuffer,
        VkImage,
        VkImageLayout,
        VkImage,
        VkImageLayout,
        std::uint32_t,
        const VkImageCopy*
    );
    using CmdBlitImageFn = void (*)(
        VkCommandBuffer,
        VkImage,
        VkImageLayout,
        VkImage,
        VkImageLayout,
        std::uint32_t,
        const VkImageBlit*,
        VkFilter
    );
    using CmdCopyBufferToImageFn = void (*)(
        VkCommandBuffer,
        VkBuffer,
        VkImage,
        VkImageLayout,
        std::uint32_t,
        const VkBufferImageCopy*
    );
    using CmdSetViewportFn = void (*)(
        VkCommandBuffer,
        std::uint32_t,
        std::uint32_t,
        const VkViewport*
    );
    using CmdSetScissorFn = void (*)(
        VkCommandBuffer,
        std::uint32_t,
        std::uint32_t,
        const VkRect2D*
    );
    using CmdBindVertexBuffersFn = void (*)(
        VkCommandBuffer,
        std::uint32_t,
        std::uint32_t,
        const VkBuffer*,
        const VkDeviceSize*
    );
    using CmdBindIndexBufferFn = void (*)(
        VkCommandBuffer,
        VkBuffer,
        VkDeviceSize,
        VkIndexType
    );
    using CmdPushConstantsFn = void (*)(
        VkCommandBuffer,
        VkPipelineLayout,
        VkShaderStageFlags,
        std::uint32_t,
        std::uint32_t,
        const void*
    );
    using CmdDrawIndexedFn = void (*)(
        VkCommandBuffer,
        std::uint32_t,
        std::uint32_t,
        std::uint32_t,
        std::int32_t,
        std::uint32_t
    );
    using CmdDrawFn = void (*)(
        VkCommandBuffer,
        std::uint32_t,
        std::uint32_t,
        std::uint32_t,
        std::uint32_t
    );
    using CmdBindDescriptorSetsFn = void (*)(
        VkCommandBuffer,
        VkPipelineBindPoint,
        VkPipelineLayout,
        std::uint32_t,
        std::uint32_t,
        const VkDescriptorSet*,
        std::uint32_t,
        const std::uint32_t*
    );
    using CmdResetQueryPoolFn = void (*)(
        VkCommandBuffer,
        VkQueryPool,
        std::uint32_t,
        std::uint32_t
    );
    using CmdWriteTimestampFn = void (*)(
        VkCommandBuffer,
        VkPipelineStageFlagBits,
        VkQueryPool,
        std::uint32_t
    );

    AcquireNextImageFn acquire_next_image = vkAcquireNextImageKHR;
    BeginCommandBufferFn begin_command_buffer = vkBeginCommandBuffer;
    EndCommandBufferFn end_command_buffer = vkEndCommandBuffer;
    CmdPipelineBarrierFn cmd_pipeline_barrier = vkCmdPipelineBarrier;
    CmdCopyImageFn cmd_copy_image = vkCmdCopyImage;
    CmdBlitImageFn cmd_blit_image = vkCmdBlitImage;
    CmdCopyBufferToImageFn cmd_copy_buffer_to_image = vkCmdCopyBufferToImage;
    CmdBeginRenderingFn cmd_begin_rendering = vkCmdBeginRendering;
    CmdEndRenderingFn cmd_end_rendering = vkCmdEndRendering;
    QueueSubmitFn queue_submit = vkQueueSubmit;
    QueuePresentFn queue_present = vkQueuePresentKHR;
    CmdBindPipelineFn cmd_bind_pipeline = vkCmdBindPipeline;
    CmdSetViewportFn cmd_set_viewport = vkCmdSetViewport;
    CmdSetScissorFn cmd_set_scissor = vkCmdSetScissor;
    CmdBindVertexBuffersFn cmd_bind_vertex_buffers = vkCmdBindVertexBuffers;
    CmdBindIndexBufferFn cmd_bind_index_buffer = vkCmdBindIndexBuffer;
    CmdPushConstantsFn cmd_push_constants = vkCmdPushConstants;
    CmdDrawIndexedFn cmd_draw_indexed = vkCmdDrawIndexed;
    CmdDrawFn cmd_draw = vkCmdDraw;
    CmdBindDescriptorSetsFn cmd_bind_descriptor_sets = vkCmdBindDescriptorSets;
    CmdResetQueryPoolFn cmd_reset_query_pool = vkCmdResetQueryPool;
    CmdWriteTimestampFn cmd_write_timestamp = vkCmdWriteTimestamp;
};

// Non-owning Vulkan 1.3 dynamic-rendering frame coordinator.
//
// WSI / synchronization model:
// - `image_available_semaphores` is indexed by `frameIndex` (frames in flight).
//   Waiting on `in_flight_fences[frameIndex]` guarantees the previous submission
//   that waited on `image_available_semaphores[frameIndex]` has finished.
// - `render_finished_semaphores` is indexed by acquired swapchain `imageIndex`.
//   Waiting on `images_in_flight[imageIndex]` only guarantees that the prior
//   graphics submission for `imageIndex` completed; safe reuse of
//   `render_finished_semaphores[imageIndex]` relies on WSI reacquiring that
//   same `imageIndex` via `vkAcquireNextImageKHR`, which guarantees the
//   presentation engine has consumed the previous `vkQueuePresentKHR` wait.
class VulkanFrameExecutor {
public:
    [[nodiscard]]
    static std::optional<VulkanFrameExecutor> create(
        VkDevice device,
        VkQueue graphicsQueue,
        VkQueue presentQueue,
        std::string& error,
        FrameExecutorOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanFrameExecutor> create(
        const VulkanDevice& device,
        std::string& error
    );

    [[nodiscard]]
    FrameStatus renderFrame(
        const VulkanSwapchain& swapchain,
        const VulkanSwapchainImageViews& imageViews,
        VulkanFrameSync& frameSync,
        VulkanCommandPool& commandPool,
        const VkClearColorValue& clearColor,
        std::string& error
    );

    [[nodiscard]]
    FrameStatus renderFrame(
        const VulkanSwapchain& swapchain,
        const VulkanSwapchainImageViews& imageViews,
        const VulkanDepthImage* depthImage,
        const StaticMeshDrawBatch* drawBatch,
        VulkanFrameSync& frameSync,
        VulkanCommandPool& commandPool,
        const VkClearColorValue& clearColor,
        std::string& error,
        const OverlayDrawData* overlay = nullptr,
        const ShadowPassData* shadowPass = nullptr,
        VulkanTrackMask* trackMask = nullptr,
        const SmokeDrawData* smoke = nullptr,
        const GrassDrawData* grass = nullptr,
        VulkanGrassDeformMask* grassDeformMask = nullptr,
        const WaterDrawData* water = nullptr,
        VulkanWaterSim* waterSim = nullptr,
        const MudDrawData* mud = nullptr,
        const SsrSceneCopyData* ssr = nullptr,
        const EnvCubemapPassData* envCubemap = nullptr,
        const VehicleWetnessUploadData* vehicleWetness = nullptr,
        const VehicleWetnessUploadData* lagoonIce = nullptr,
        const PrecipitationDrawData* precipitation = nullptr,
        const VehicleWetnessUploadData* snowMask = nullptr,
        VulkanTrackMask* trackProfileMask = nullptr,
        const GpuTimestampPassConfig* gpuTimestamps = nullptr,
        bool skipFrameFenceWait = false
    );

    [[nodiscard]]
    FrameStatus renderFrame(
        VkSwapchainKHR swapchain,
        VkExtent2D extent,
        const std::vector<VkImage>& images,
        const std::vector<VkImageView>& imageViews,
        VulkanFrameSync& frameSync,
        VulkanCommandPool& commandPool,
        const VkClearColorValue& clearColor,
        std::string& error
    );

    [[nodiscard]]
    FrameStatus renderFrame(
        VkSwapchainKHR swapchain,
        VkExtent2D extent,
        const std::vector<VkImage>& images,
        const std::vector<VkImageView>& imageViews,
        VkImage depthImage,
        VkImageView depthImageView,
        VkFormat depthFormat,
        const StaticMeshDrawBatch* drawBatch,
        VulkanFrameSync& frameSync,
        VulkanCommandPool& commandPool,
        const VkClearColorValue& clearColor,
        std::string& error,
        const OverlayDrawData* overlay = nullptr,
        const ShadowPassData* shadowPass = nullptr,
        VulkanTrackMask* trackMask = nullptr,
        const SmokeDrawData* smoke = nullptr,
        const GrassDrawData* grass = nullptr,
        VulkanGrassDeformMask* grassDeformMask = nullptr,
        const WaterDrawData* water = nullptr,
        VulkanWaterSim* waterSim = nullptr,
        const MudDrawData* mud = nullptr,
        const SsrSceneCopyData* ssr = nullptr,
        const EnvCubemapPassData* envCubemap = nullptr,
        const VehicleWetnessUploadData* vehicleWetness = nullptr,
        const VehicleWetnessUploadData* lagoonIce = nullptr,
        const PrecipitationDrawData* precipitation = nullptr,
        const VehicleWetnessUploadData* snowMask = nullptr,
        VulkanTrackMask* trackProfileMask = nullptr,
        const GpuTimestampPassConfig* gpuTimestamps = nullptr,
        bool skipFrameFenceWait = false
    );

    [[nodiscard]]
    bool isSessionInvalidated() const noexcept;

    void setTimingEnabled(bool enabled) noexcept;

    [[nodiscard]]
    bool isTimingEnabled() const noexcept;

    [[nodiscard]]
    const FramePhaseTimingsMs& lastFrameTimings() const noexcept;

private:
    VulkanFrameExecutor(
        VkDevice device,
        VkQueue graphicsQueue,
        VkQueue presentQueue,
        FrameExecutorOps ops
    ) noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    VkQueue present_queue_ = VK_NULL_HANDLE;
    FrameExecutorOps ops_{};
    bool session_invalidated_ = false;
    bool shadow_initialized_ = false;
    bool timing_enabled_ = false;
    FramePhaseTimingsMs last_frame_timings_{};
};

} // namespace offroad::renderer
