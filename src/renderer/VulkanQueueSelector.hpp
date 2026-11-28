#pragma once

#include "renderer/VulkanSurface.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

struct QueueFamilySelectionResult {
    bool succeeded = false;
    bool inconclusive = false;

    std::optional<std::uint32_t> graphics_family;
    std::optional<std::uint32_t> present_family;
    std::optional<std::uint32_t> compute_family;
    std::optional<std::uint32_t> transfer_family;

    bool graphics_and_present_shared = false;
    std::vector<std::uint32_t> unique_family_indices;
    std::string error_message;
};

[[nodiscard]]
QueueFamilySelectionResult selectQueueFamilies(
    const std::vector<QueueFamilyPresentInfo>& queueFamilies
);

[[nodiscard]]
QueueFamilySelectionResult selectQueueFamilies(
    const DeviceSurfaceDiagnostics& surfaceDiagnostics
);

} // namespace offroad::renderer
