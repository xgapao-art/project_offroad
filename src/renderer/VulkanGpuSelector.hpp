#pragma once

#include "core/CliOptions.hpp"
#include "core/Config.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"
#include "renderer/VulkanSurface.hpp"

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace offroad::renderer {

enum class GpuSelectionSource {
    DefaultConfig,
    UserConfig,
    CommandLine
};

[[nodiscard]]
const char* toString(GpuSelectionSource source) noexcept;

struct GpuCandidateReport {
    std::string device_name;
    std::string device_uuid;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    bool suitable = false;
    bool suitability_inconclusive = false;
    std::string rejection_reason;
    std::optional<std::uint32_t> graphics_queue_family;
    std::optional<std::uint32_t> present_queue_family;
};

struct GpuSelectionResult {
    bool succeeded = false;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    std::size_t selected_device_index = 0;
    std::string device_name;
    std::string device_uuid;
    bool has_valid_device_uuid = false;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    bool supports_swapchain_extension = false;
    std::uint32_t graphics_queue_family = 0;
    std::uint32_t present_queue_family = 0;

    GpuSelectionSource selection_source = GpuSelectionSource::UserConfig;
    offroad::core::GpuSelection requested_mode = offroad::core::GpuSelection::Automatic;
    std::string requested_uuid;
    bool fallback_occurred = false;
    bool manual_recovery_triggered = false;
    std::string fallback_reason;
    std::string manual_recovery_reason;
    std::string selection_reason;
    std::string error_message;

    std::vector<GpuCandidateReport> candidates;
};

struct ManualRecoveryConfigResult {
    bool config_modified = false;
    bool config_saved = false;
    std::string save_error;
    std::vector<std::string> warnings;
};

[[nodiscard]]
std::string normalizeUuidHex(std::string_view uuid);

[[nodiscard]]
bool isUsableUuidString(std::string_view uuid);

[[nodiscard]]
GpuCandidateReport evaluateGpuSuitability(
    const PhysicalDeviceInfo& device,
    const DeviceSurfaceDiagnostics& surfaceDiag
);

[[nodiscard]]
GpuSelectionResult selectPhysicalGpu(
    const std::vector<PhysicalDeviceInfo>& devices,
    const std::vector<DeviceSurfaceDiagnostics>& surfaceDiagnostics,
    const offroad::core::GraphicsConfig& config,
    const offroad::core::GpuSelectionOverride& cliOverride = {},
    GpuSelectionSource configSource = GpuSelectionSource::UserConfig
);

[[nodiscard]]
ManualRecoveryConfigResult applyManualGpuRecovery(
    const GpuSelectionResult& selection,
    offroad::core::AppConfig& config,
    const std::filesystem::path& user_config_path
);

} // namespace offroad::renderer
