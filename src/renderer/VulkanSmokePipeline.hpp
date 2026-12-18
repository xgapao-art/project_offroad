#pragma once

#include "renderer/VulkanMeshPipeline.hpp"
#include "world/ExhaustSmokeSystem.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace offroad::renderer {

struct SmokeVertex {
    float world_x = 0.0f;
    float world_y = 0.0f;
    float world_z = 0.0f;
    float corner_u = 0.0f;
    float corner_v = 0.0f;
    float color_r = 0.1f;
    float color_g = 0.1f;
    float color_b = 0.1f;
    float alpha = 0.0f;
    float size_m = 0.2f;
    float rotation_rad = 0.0f;
    float seed = 0.0f;
};

static_assert(sizeof(SmokeVertex) == 48);

struct SmokePushConstants {
    float view_proj[16]{};
    float camera_right[4]{1.0f, 0.0f, 0.0f, 0.0f};
    float camera_up[4]{0.0f, 1.0f, 0.0f, 0.0f};
};

static_assert(sizeof(SmokePushConstants) == 96);

struct SmokePipelineConfig {
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
};

/// Builds back-to-front sorted camera-facing billboard vertices (6 per active particle)
/// into `outVertices` without per-frame heap growth once reserved.
void buildSortedSmokeBillboardVertices(
    std::span<const offroad::world::SmokeParticle> particles,
    const std::array<float, 3>& cameraPos,
    std::vector<std::pair<float, std::size_t>>& scratchSort,
    std::vector<SmokeVertex>& outVertices
);

void buildSortedSmokeBillboardVertices(
    std::span<const offroad::world::SmokeParticle> particlesA,
    std::span<const offroad::world::SmokeParticle> particlesB,
    const std::array<float, 3>& cameraPos,
    std::vector<std::pair<float, std::size_t>>& scratchSort,
    std::vector<SmokeVertex>& outVertices
);

void buildSortedSmokeBillboardVertices(
    std::span<const offroad::world::SmokeParticle> particlesA,
    std::span<const offroad::world::SmokeParticle> particlesB,
    std::span<const offroad::world::SmokeParticle> particlesC,
    const std::array<float, 3>& cameraPos,
    std::vector<std::pair<float, std::size_t>>& scratchSort,
    std::vector<SmokeVertex>& outVertices
);

class VulkanSmokePipeline {
public:
    static constexpr std::size_t kVerticesPerParticle = 6;
    static constexpr std::size_t kMaxSmokeVertices =
        (offroad::world::ExhaustSmokeSystem::kMaxParticles + 256u + 384u) * kVerticesPerParticle;

    [[nodiscard]]
    static std::optional<VulkanSmokePipeline> create(
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        std::span<const std::uint8_t> fragmentSpirv,
        const SmokePipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanSmokePipeline> createFromFiles(
        VkDevice device,
        const std::filesystem::path& vertexSpirvPath,
        const std::filesystem::path& fragmentSpirvPath,
        const SmokePipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    ~VulkanSmokePipeline();

    VulkanSmokePipeline(const VulkanSmokePipeline&) = delete;
    VulkanSmokePipeline& operator=(const VulkanSmokePipeline&) = delete;

    VulkanSmokePipeline(VulkanSmokePipeline&& other) noexcept;
    VulkanSmokePipeline& operator=(VulkanSmokePipeline&& other) noexcept;

    [[nodiscard]] VkPipeline handle() const noexcept;
    [[nodiscard]] VkPipelineLayout layout() const noexcept;
    [[nodiscard]] VkDevice device() const noexcept;

private:
    VulkanSmokePipeline(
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
