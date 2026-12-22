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
    std::array<float, 4> backdrop_color{0.0f, 0.0f, 0.0f, 0.0f};
    float backdrop_padding_px = 10.0f;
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

// Appends 2D triangle-list vertices for `text` (with UTF-8 Czech diacritics
// decoded onto the 5x7 font) at `inOutWriteIndex` without clearing existing vertices.
void appendOverlayTextVertices(
    std::string_view text,
    const OverlayTextStyle& style,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
) noexcept;

// Returns the maximum rendered column count across all lines of UTF-8 `text`.
[[nodiscard]]
std::size_t measureOverlayTextColumns(std::string_view text) noexcept;

/// Formats Jolt transmission gear index into `outBuf` (<0 -> "R"/"LR", 0 -> "N", >0 -> "D1".."D5"/"L1").
[[nodiscard]]
std::string_view formatTransmissionGearLabel(
    int currentGear,
    std::span<char> outBuf,
    bool lowRange = false
) noexcept;

/// Converts vehicle speed in m/s to rounded non-negative integer km/h.
[[nodiscard]]
std::uint32_t speedMpsToKmhRounded(float speedMps) noexcept;

/// Appends bottom-right gear & speed instrument HUD vertices (and optional parking-brake
/// warning symbol immediately to its left) into `outVertices` at `inOutWriteIndex`.
void appendVehicleInstrumentHudVertices(
    int currentGear,
    float speedMps,
    float viewportWidth,
    float viewportHeight,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex,
    bool parkingBrakeEngaged = false,
    bool lowRange = false,
    bool fourWheelDrive = false,
    bool diffLocksEnabled = false
) noexcept;

struct VehicleDamageHudState {
    bool is_tracked = false;
    float zone_front = 0.0f;
    float zone_rear = 0.0f;
    float zone_left = 0.0f;
    float zone_right = 0.0f;
    std::array<float, 4> wheel_health{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> wheel_deflation{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<bool, 4> wheel_bent{false, false, false, false};
    std::array<float, 2> track_damage{0.0f, 0.0f};
    float engine_health = 1.0f;
    bool engine_disabled = false;
};

/// Appends a compact top-down vehicle damage diagram directly above the bottom-right instrument cluster.
void appendVehicleDamageHudVertices(
    const VehicleDamageHudState& state,
    float viewportWidth,
    float viewportHeight,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
) noexcept;

/// Formats ambient air temperature in Celsius into `outBuf` (e.g. "+10.0 C", "0.0 C", "-5.0 C").
[[nodiscard]]
std::string_view formatAmbientTemperatureLabel(
    float temperatureC,
    std::span<char> outBuf
) noexcept;

/// Appends top-right ambient air temperature HUD vertices into `outVertices` at `inOutWriteIndex`.
/// Uses dark red for > 0 C and blue for <= 0 C.
void appendAmbientTemperatureHudVertices(
    float temperatureC,
    float viewportWidth,
    float viewportHeight,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
) noexcept;

/// Formats active precipitation label ("DRY", "LIGHT RAIN", "HEAVY SNOW", "HAILSTORM", ...).
[[nodiscard]]
std::string_view formatPrecipitationHudLabel(
    offroad::world::PrecipitationMode mode,
    float intensity,
    float rainWeight,
    float snowWeight,
    float hailWeight
) noexcept;

/// Appends top-right precipitation indicator HUD vertices directly beneath the temperature badge.
void appendPrecipitationHudVertices(
    offroad::world::PrecipitationMode mode,
    float intensity,
    float rainWeight,
    float snowWeight,
    float hailWeight,
    float viewportWidth,
    float viewportHeight,
    std::span<OverlayVertex> outVertices,
    std::size_t& inOutWriteIndex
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
