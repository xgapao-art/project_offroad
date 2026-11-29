#pragma once

#include "renderer/VulkanMeshPipeline.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace offroad::renderer {

struct ShadowPushConstants {
    float light_mvp[16]{};
};

static_assert(sizeof(ShadowPushConstants) == 64);

struct ShadowPipelineConfig {
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    StaticMeshVertexLayout vertex_layout{};
    VkCullModeFlags cull_mode = VK_CULL_MODE_BACK_BIT;
    float depth_bias_constant = 1.25f;
    float depth_bias_slope = 1.75f;
};

class VulkanShadowPipeline {
public:
    [[nodiscard]]
    static std::optional<VulkanShadowPipeline> create(
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        const ShadowPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanShadowPipeline> createFromFile(
        VkDevice device,
        const std::filesystem::path& vertexSpirvPath,
        const ShadowPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    ~VulkanShadowPipeline();

    VulkanShadowPipeline(const VulkanShadowPipeline&) = delete;
    VulkanShadowPipeline& operator=(const VulkanShadowPipeline&) = delete;

    VulkanShadowPipeline(VulkanShadowPipeline&& other) noexcept;
    VulkanShadowPipeline& operator=(VulkanShadowPipeline&& other) noexcept;

    [[nodiscard]]
    VkPipeline handle() const noexcept;

    [[nodiscard]]
    VkPipelineLayout layout() const noexcept;

    [[nodiscard]]
    VkDevice device() const noexcept;

private:
    VulkanShadowPipeline(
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
