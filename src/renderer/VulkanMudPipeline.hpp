#pragma once

#include "renderer/VulkanMeshPipeline.hpp"
#include "world/TireMudSystem.hpp"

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

struct MudVertex {
    float world_x = 0.0f;
    float world_y = 0.0f;
    float world_z = 0.0f;
    float corner_u = 0.0f;
    float corner_v = 0.0f;
    float color_r = 0.18f;
    float color_g = 0.13f;
    float color_b = 0.09f;
    float alpha = 1.0f;
    float size_m = 0.035f;
    float rotation_rad = 0.0f;
    float seed = 0.0f;
};

static_assert(sizeof(MudVertex) == 48);

struct MudPushConstants {
    float view_proj[16]{};
    float camera_right[4]{1.0f, 0.0f, 0.0f, 0.0f};
    float camera_up[4]{0.0f, 1.0f, 0.0f, 0.0f};
    float sun_dir[4]{0.0f, 1.0f, 0.0f, 0.0f};
};

static_assert(sizeof(MudPushConstants) == 112);

struct MudPipelineConfig {
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
};

/// Builds mud clod billboard vertices (6 per active clod) into `outVertices`.
void buildMudClodVertices(
    std::span<const offroad::world::MudClodParticle> particles,
    std::vector<MudVertex>& outVertices
);

class VulkanMudPipeline {
public:
    static constexpr std::size_t kVerticesPerParticle = 6;
    static constexpr std::size_t kMaxMudVertices =
        offroad::world::TireMudSystem::kMaxParticles * kVerticesPerParticle;

    [[nodiscard]]
    static std::optional<VulkanMudPipeline> create(
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        std::span<const std::uint8_t> fragmentSpirv,
        const MudPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanMudPipeline> createFromFiles(
        VkDevice device,
        const std::filesystem::path& vertexSpirvPath,
        const std::filesystem::path& fragmentSpirvPath,
        const MudPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    ~VulkanMudPipeline();

    VulkanMudPipeline(const VulkanMudPipeline&) = delete;
    VulkanMudPipeline& operator=(const VulkanMudPipeline&) = delete;

    VulkanMudPipeline(VulkanMudPipeline&& other) noexcept;
    VulkanMudPipeline& operator=(VulkanMudPipeline&& other) noexcept;

    [[nodiscard]] VkPipeline handle() const noexcept;
    [[nodiscard]] VkPipelineLayout layout() const noexcept;
    [[nodiscard]] VkDevice device() const noexcept;

private:
    VulkanMudPipeline(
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
