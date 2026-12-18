#pragma once

#include "renderer/VulkanMeshPipeline.hpp"
#include "world/PrecipitationSystem.hpp"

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

struct PrecipitationVertex {
    float world_x = 0.0f;
    float world_y = 0.0f;
    float world_z = 0.0f;
    float corner_u = 0.0f;
    float corner_v = 0.0f;
    float dir_x = 0.0f;
    float dir_y = -1.0f;
    float dir_z = 0.0f;
    float color_r = 0.76f;
    float color_g = 0.85f;
    float color_b = 0.94f;
    float alpha = 0.0f;
    float half_width_m = 0.008f;
    float half_length_m = 0.25f;
    float kind = 0.0f; // 0 = rain, 1 = snow, 2 = hail
    float seed = 0.0f;
};

static_assert(sizeof(PrecipitationVertex) == 64);

struct PrecipitationPushConstants {
    float view_proj[16]{};
    float camera_pos[4]{0.0f, 2.0f, 0.0f, 1.0f};
    float camera_right[4]{1.0f, 0.0f, 0.0f, 0.0f};
    float camera_up[4]{0.0f, 1.0f, 0.0f, 0.0f};
};

static_assert(sizeof(PrecipitationPushConstants) == 112);

struct PrecipitationPipelineConfig {
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
};

/// Builds precipitation billboard vertices (6 per active particle) into `outVertices` without heap growth once reserved.
void buildPrecipitationBillboardVertices(
    std::span<const offroad::world::PrecipitationParticle> particles,
    std::vector<PrecipitationVertex>& outVertices
);

class VulkanPrecipitationPipeline {
public:
    static constexpr std::size_t kVerticesPerParticle = 6;
    static constexpr std::size_t kMaxPrecipitationVertices =
        offroad::world::PrecipitationSystem::kMaxParticles * kVerticesPerParticle;

    [[nodiscard]]
    static std::optional<VulkanPrecipitationPipeline> create(
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        std::span<const std::uint8_t> fragmentSpirv,
        const PrecipitationPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanPrecipitationPipeline> createFromFiles(
        VkDevice device,
        const std::filesystem::path& vertexSpirvPath,
        const std::filesystem::path& fragmentSpirvPath,
        const PrecipitationPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    ~VulkanPrecipitationPipeline();

    VulkanPrecipitationPipeline(const VulkanPrecipitationPipeline&) = delete;
    VulkanPrecipitationPipeline& operator=(const VulkanPrecipitationPipeline&) = delete;

    VulkanPrecipitationPipeline(VulkanPrecipitationPipeline&& other) noexcept;
    VulkanPrecipitationPipeline& operator=(VulkanPrecipitationPipeline&& other) noexcept;

    [[nodiscard]] VkPipeline handle() const noexcept;
    [[nodiscard]] VkPipelineLayout layout() const noexcept;
    [[nodiscard]] VkDevice device() const noexcept;

private:
    VulkanPrecipitationPipeline(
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
