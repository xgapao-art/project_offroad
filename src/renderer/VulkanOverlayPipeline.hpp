#pragma once

#include "renderer/VulkanMeshPipeline.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace offroad::renderer {

struct OverlayVertex {
    float x = 0.0f;
    float y = 0.0f;
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float a = 1.0f;
};

static_assert(sizeof(OverlayVertex) == 24);

struct OverlayPushConstants {
    float viewport_width = 1.0f;
    float viewport_height = 1.0f;
};

static_assert(sizeof(OverlayPushConstants) == 8);

struct OverlayPipelineConfig {
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
};

struct OverlayTextStyle {
    float origin_x = 16.0f;
    float origin_y = 16.0f;
    float pixel_scale = 2.0f;
    float shadow_offset_px = 1.5f;
    std::array<float, 4> text_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> shadow_color{0.0f, 0.0f, 0.0f, 0.80f};
};

// Appends 2D triangle-list vertices for `text` using the embedded 5x7 ASCII
// bitmap font into `outVertices` without allocating. Stops cleanly if
// `outVertices` capacity is reached and returns the total vertex count written.
[[nodiscard]]
std::size_t buildOverlayTextVertices(
    std::string_view text,
    const OverlayTextStyle& style,
    std::span<OverlayVertex> outVertices
) noexcept;

class VulkanOverlayPipeline {
public:
    [[nodiscard]]
    static std::optional<VulkanOverlayPipeline> create(
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        std::span<const std::uint8_t> fragmentSpirv,
        const OverlayPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanOverlayPipeline> createFromFiles(
        VkDevice device,
        const std::filesystem::path& vertexSpirvPath,
        const std::filesystem::path& fragmentSpirvPath,
        const OverlayPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    ~VulkanOverlayPipeline();

    VulkanOverlayPipeline(const VulkanOverlayPipeline&) = delete;
    VulkanOverlayPipeline& operator=(const VulkanOverlayPipeline&) = delete;

    VulkanOverlayPipeline(VulkanOverlayPipeline&& other) noexcept;
    VulkanOverlayPipeline& operator=(VulkanOverlayPipeline&& other) noexcept;

    [[nodiscard]]
    VkPipeline handle() const noexcept;

    [[nodiscard]]
    VkPipelineLayout layout() const noexcept;

    [[nodiscard]]
    VkDevice device() const noexcept;

private:
    VulkanOverlayPipeline(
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
