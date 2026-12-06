#pragma once

#include "renderer/VulkanMeshPipeline.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace offroad::renderer {

struct WaterPushConstants {
    float water_params[4]{};    // x = water_level_y, y = min_x, z = min_z, w = inv_world_size_x
    float domain_and_time[4]{}; // x = inv_world_size_z, y = time_sec, z = foam_scale, w = unused
    float camera_pos[4]{};      // xyz = camera world pos
    float sun_dir[4]{};            // xyz = normalized sun dir
    float wind_params[4]{};        // x = wind_dir_x, y = wind_dir_z, z = wind_speed_mps, w = unused
    float wind_ripple_offset[4]{}; // xy = integrated 2D ripple phase offset, zw = unused
};

static_assert(sizeof(WaterPushConstants) == 96);

struct WaterBubbleRingUniforms {
    static constexpr std::size_t kMaxRings = 24;
    float rings[kMaxRings][4]{}; // x = posX, y = posZ, z = spawnTimeSec, w = bubbleRadiusM
};

static_assert(sizeof(WaterBubbleRingUniforms) == 24 * 16);

struct WaterPipelineConfig {
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
};

class VulkanWaterPipeline {
public:
    [[nodiscard]]
    static std::optional<VulkanWaterPipeline> create(
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        std::span<const std::uint8_t> fragmentSpirv,
        const WaterPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanWaterPipeline> createFromFiles(
        VkDevice device,
        const std::filesystem::path& vertexSpirvPath,
        const std::filesystem::path& fragmentSpirvPath,
        const WaterPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    ~VulkanWaterPipeline();

    VulkanWaterPipeline(const VulkanWaterPipeline&) = delete;
    VulkanWaterPipeline& operator=(const VulkanWaterPipeline&) = delete;

    VulkanWaterPipeline(VulkanWaterPipeline&& other) noexcept;
    VulkanWaterPipeline& operator=(VulkanWaterPipeline&& other) noexcept;

    [[nodiscard]] VkPipeline handle() const noexcept;
    [[nodiscard]] VkPipelineLayout layout() const noexcept;
    [[nodiscard]] VkDevice device() const noexcept;

private:
    VulkanWaterPipeline(
        VkDevice device,
        VkPipelineLayout layout,
        VkPipeline pipeline,
        MeshPipelineOps ops
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    MeshPipelineOps ops_{};
};

} // namespace offroad::renderer
