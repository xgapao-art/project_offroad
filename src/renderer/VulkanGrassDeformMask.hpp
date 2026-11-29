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

class VulkanDevice;

struct GrassWheelDirVertex {
    float world_x = 0.0f;
    float world_z = 0.0f;
    float dir_x = 0.0f;
    float dir_z = -1.0f;
    float edge = 0.0f;
};

static_assert(sizeof(GrassWheelDirVertex) == 20);

struct GrassWheelDirPushConstants {
    float world_min_x = -100.0f;
    float world_min_z = -100.0f;
    float inv_world_size_x = 1.0f / 200.0f;
    float inv_world_size_z = 1.0f / 200.0f;
};

static_assert(sizeof(GrassWheelDirPushConstants) == 16);

struct GrassBodyDeformPushConstants {
    float world_bounds[4]{-100.0f, -100.0f, 200.0f, 200.0f};
    float chassis_center_fwd[4]{0.0f, 0.0f, 0.0f, -1.0f};
    float chassis_right_half[4]{1.0f, 0.0f, 0.935f, 2.020f};
    float timing_params[4]{0.0f, 0.14f, 2.20f, 0.0f};
};

static_assert(sizeof(GrassBodyDeformPushConstants) == 64);

struct GrassDeformMaskConfig {
    std::uint32_t wheel_dir_resolution = 1024;
    std::uint32_t body_resolution = 512;
    float world_min_x = -100.0f;
    float world_min_z = -100.0f;
    float world_size_x = 200.0f;
    float world_size_z = 200.0f;
    std::uint32_t frames_in_flight = 2;
    std::size_t max_wheel_segments_per_frame = 2048;
    float body_attack_tau_sec = 0.14f;
    float body_recovery_tau_sec = 2.20f;
};

struct GrassBodyDeformInput {
    std::array<float, 2> chassis_center_xz{0.0f, 0.0f};
    std::array<float, 2> chassis_forward_xz{0.0f, -1.0f};
    std::array<float, 2> chassis_right_xz{1.0f, 0.0f};
    std::array<float, 2> chassis_half_extents{0.935f, 2.020f};
    float vehicle_speed_mps = 0.0f;
    float delta_seconds = 0.0f;
    bool paused = true;
    bool valid = false;
};

void appendGrassWheelDirQuadVertices(
    const offroad::world::TireTrackSegment& segment,
    std::vector<GrassWheelDirVertex>& outVertices
);

class VulkanGrassDeformMask {
public:
    [[nodiscard]]
    static std::optional<VulkanGrassDeformMask> createFromFiles(
        const VulkanDevice& device,
        const std::filesystem::path& wheelVertSpirvPath,
        const std::filesystem::path& wheelFragSpirvPath,
        const std::filesystem::path& bodyVertSpirvPath,
        const std::filesystem::path& bodyFragSpirvPath,
        const GrassDeformMaskConfig& config,
        std::string& error
    );

    [[nodiscard]]
    static std::optional<VulkanGrassDeformMask> create(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        std::span<const std::uint8_t> wheelVertSpirv,
        std::span<const std::uint8_t> wheelFragSpirv,
        std::span<const std::uint8_t> bodyVertSpirv,
        std::span<const std::uint8_t> bodyFragSpirv,
        const GrassDeformMaskConfig& config,
        std::string& error
    );

    ~VulkanGrassDeformMask();

    VulkanGrassDeformMask(const VulkanGrassDeformMask&) = delete;
    VulkanGrassDeformMask& operator=(const VulkanGrassDeformMask&) = delete;

    VulkanGrassDeformMask(VulkanGrassDeformMask&& other) noexcept;
    VulkanGrassDeformMask& operator=(VulkanGrassDeformMask&& other) noexcept;

    void enqueueWheelSegments(std::span<const offroad::world::TireTrackSegment> segments);
    void setBodyDeformInput(const GrassBodyDeformInput& input) noexcept;
    void requestClear() noexcept;

    [[nodiscard]]
    bool recordUpdate(
        VkCommandBuffer cmd,
        std::uint32_t frameIndex,
        std::string& error
    );

    [[nodiscard]] VkImageView wheelDirImageView() const noexcept;
    [[nodiscard]] VkSampler wheelDirSampler() const noexcept;
    [[nodiscard]] VkImageView bodyImageView() const noexcept;
    [[nodiscard]] VkImageView nextBodyImageView() const noexcept;
    [[nodiscard]] VkSampler bodySampler() const noexcept;
    [[nodiscard]] const GrassDeformMaskConfig& config() const noexcept;
    [[nodiscard]] bool isInitialized() const noexcept;

private:
    VulkanGrassDeformMask() = default;
    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    GrassDeformMaskConfig config_{};

    // Persistent wheel travel direction mask (1024x1024 R8G8B8A8_UNORM)
    VkImage wheel_image_ = VK_NULL_HANDLE;
    VkDeviceMemory wheel_memory_ = VK_NULL_HANDLE;
    VkImageView wheel_view_ = VK_NULL_HANDLE;
    VkSampler wheel_sampler_ = VK_NULL_HANDLE;
    VkPipelineLayout wheel_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline wheel_pipeline_ = VK_NULL_HANDLE;
    std::vector<VulkanBuffer> wheel_vertex_buffers_{};

    // Temporary body bending ping-pong masks (2x 512x512 R16G16B16A16_SFLOAT)
    std::array<VkImage, 2> body_images_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkDeviceMemory, 2> body_memories_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkImageView, 2> body_views_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSampler body_sampler_ = VK_NULL_HANDLE;
    VkDescriptorPool body_desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout body_desc_layout_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> body_desc_sets_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipelineLayout body_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline body_pipeline_ = VK_NULL_HANDLE;

    std::size_t body_read_index_ = 0;
    bool initialized_ = false;
    bool pending_clear_ = true;
    GrassBodyDeformInput body_input_{};
    std::vector<offroad::world::TireTrackSegment> pending_wheel_segments_{};
    std::vector<GrassWheelDirVertex> scratch_wheel_vertices_{};
};

} // namespace offroad::renderer
