#pragma once

#include "renderer/VulkanBuffer.hpp"
#include "world/TireTrackSystem.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace offroad::renderer {

class VulkanCommandPool;
class VulkanDevice;

struct TrackMaskVertex {
    float world_x = 0.0f;
    float world_z = 0.0f;
    float compaction = 0.0f;
    float slip = 0.0f;
    float local_u = 0.0f;
    float local_v = 0.0f;
    float dir_x = 0.5f;
    float dir_z = 0.0f;
};

static_assert(sizeof(TrackMaskVertex) == 32);

struct TrackMaskPushConstants {
    float world_min_x = -100.0f;
    float world_min_z = -100.0f;
    float inv_world_size_x = 1.0f / 200.0f;
    float inv_world_size_z = 1.0f / 200.0f;
};

static_assert(sizeof(TrackMaskPushConstants) == 16);

struct TrackMaskConfig {
    std::uint32_t resolution = 4096;
    float world_min_x = -100.0f;
    float world_min_z = -100.0f;
    float world_size_x = 200.0f;
    float world_size_z = 200.0f;
    std::uint32_t frames_in_flight = 2;
    std::size_t max_segments_per_frame = 2048;
    bool use_overwrite_blend = false;
    bool use_rgba8_format = false;
};

struct TrackMaskFormatSelection {
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool is_preferred_r8g8 = false;
    bool supports_color_attachment = false;
    bool supports_sampled_image = false;
    bool supports_linear_filtering = false;
    bool supports_transfer_src = false;
};

struct TrackDecayExcludeBox {
    bool valid = false;
    std::array<float, 2> center_xz{0.0f, 0.0f};
    std::array<float, 2> forward_xz{0.0f, -1.0f};
    std::array<float, 2> right_xz{1.0f, 0.0f};
    float half_width_m = 0.0f;
    float half_length_m = 0.0f;
};

struct TrackMaskDebugStats {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::size_t non_zero_texels = 0;
    std::size_t r_non_zero_texels = 0;
    std::size_t g_non_zero_texels = 0;
    float max_r = 0.0f;
    float max_g = 0.0f;
};

[[nodiscard]]
std::optional<TrackMaskFormatSelection> selectTrackMaskFormat(
    VkPhysicalDevice physicalDevice,
    std::string& capabilityReport
) noexcept;

void appendTrackMaskQuadVertices(
    const offroad::world::TireTrackSegment& segment,
    std::vector<TrackMaskVertex>& outVertices
);

[[nodiscard]]
std::array<float, 2> worldXZToTrackMaskUV(
    float worldX,
    float worldZ,
    const TrackMaskConfig& config
) noexcept;

class VulkanTrackMask {
public:
    static constexpr std::uint32_t kDefaultResolution = 4096;

    [[nodiscard]]
    static std::optional<VulkanTrackMask> create(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        std::span<const std::uint8_t> fragmentSpirv,
        const TrackMaskConfig& config,
        std::string& error
    );

    [[nodiscard]]
    static std::optional<VulkanTrackMask> createFromFiles(
        const VulkanDevice& device,
        const std::filesystem::path& vertexSpirvPath,
        const std::filesystem::path& fragmentSpirvPath,
        const TrackMaskConfig& config,
        std::string& error
    );

    ~VulkanTrackMask();

    VulkanTrackMask(const VulkanTrackMask&) = delete;
    VulkanTrackMask& operator=(const VulkanTrackMask&) = delete;

    VulkanTrackMask(VulkanTrackMask&& other) noexcept;
    VulkanTrackMask& operator=(VulkanTrackMask&& other) noexcept;

    void enqueueSegments(std::span<const offroad::world::TireTrackSegment> segments);
    void enqueueSnowDecay(
        float freshSnowMeters,
        const TrackDecayExcludeBox* shelterBox = nullptr
    ) noexcept;
    void requestClear() noexcept;

    [[nodiscard]]
    bool recordUpdate(
        VkCommandBuffer cmd,
        std::uint32_t frameIndex,
        std::string& error
    );

    [[nodiscard]]
    std::optional<TrackMaskDebugStats> debugReadbackStats(
        VkPhysicalDevice physicalDevice,
        VkQueue queue,
        VkCommandPool commandPool,
        std::string& error
    ) const;

    [[nodiscard]] VkImage image() const noexcept;
    [[nodiscard]] VkImageView imageView() const noexcept;
    [[nodiscard]] VkSampler sampler() const noexcept;
    [[nodiscard]] VkFormat format() const noexcept;
    [[nodiscard]] VkExtent2D extent() const noexcept;
    [[nodiscard]] VkImageLayout currentLayout() const noexcept;
    [[nodiscard]] bool isInitialized() const noexcept;
    [[nodiscard]] bool hasPendingWork() const noexcept;
    [[nodiscard]] std::size_t pendingSegmentCount() const noexcept;
    [[nodiscard]] std::size_t totalSegmentsRasterized() const noexcept;
    [[nodiscard]] std::uint64_t updatePassCount() const noexcept;
    [[nodiscard]] const TrackMaskConfig& config() const noexcept;
    [[nodiscard]] const std::string& capabilityReport() const noexcept;

private:
    VulkanTrackMask(
        VkDevice device,
        VkImage image,
        VkDeviceMemory memory,
        VkImageView imageView,
        VkSampler sampler,
        VkPipelineLayout pipelineLayout,
        VkPipeline pipeline,
        VkPipeline decayPipeline,
        std::vector<VulkanBuffer> frameVertexBuffers,
        VkFormat format,
        TrackMaskConfig config,
        std::string capabilityReport
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkImageView image_view_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipeline decay_pipeline_ = VK_NULL_HANDLE;
    std::vector<VulkanBuffer> frame_vertex_buffers_{};
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    TrackMaskConfig config_{};
    std::string capability_report_{};

    VkImageLayout current_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    bool initialized_ = false;
    bool pending_clear_ = true;
    float pending_snow_decay_m_ = 0.0f;
    float pending_decay_norm_ = 0.0f;
    TrackDecayExcludeBox decay_exclude_box_{};
    std::vector<offroad::world::TireTrackSegment> pending_segments_{};
    std::vector<TrackMaskVertex> scratch_vertices_{};
    std::size_t total_segments_rasterized_ = 0;
    std::uint64_t update_pass_count_ = 0;
};

} // namespace offroad::renderer
