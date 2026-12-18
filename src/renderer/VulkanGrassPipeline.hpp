#pragma once

#include "renderer/VulkanMeshPipeline.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace offroad::renderer {

struct GrassPushConstants {
    float camera_pos[4]{0.0f, 0.0f, 0.0f, 100.0f}; // xyz = camera pos, w = max fade distance
    float wind_vel_time[4]{0.0f, 0.0f, 0.0f, 0.0f}; // x = wind_x, y = wind_z, z = time_sec, w = turbulence
    float wind_params[4]{0.0f, 0.0f, 0.0f, 0.0f}; // x = base_speed, y = gust_strength, z = cold_frost_factor, w = reserved
};

static_assert(sizeof(GrassPushConstants) == 48);

struct GrassPipelineConfig {
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
};

class VulkanGrassPipeline {
public:
    [[nodiscard]]
    static std::optional<VulkanGrassPipeline> create(
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        std::span<const std::uint8_t> fragmentSpirv,
        const GrassPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanGrassPipeline> createFromFiles(
        VkDevice device,
        const std::filesystem::path& vertexSpirvPath,
        const std::filesystem::path& fragmentSpirvPath,
        const GrassPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    ~VulkanGrassPipeline();

    VulkanGrassPipeline(const VulkanGrassPipeline&) = delete;
    VulkanGrassPipeline& operator=(const VulkanGrassPipeline&) = delete;

    VulkanGrassPipeline(VulkanGrassPipeline&& other) noexcept;
    VulkanGrassPipeline& operator=(VulkanGrassPipeline&& other) noexcept;

    [[nodiscard]] VkPipeline handle() const noexcept;
    [[nodiscard]] VkPipelineLayout layout() const noexcept;
    [[nodiscard]] VkDevice device() const noexcept;

private:
    VulkanGrassPipeline(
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
