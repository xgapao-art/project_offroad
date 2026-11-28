#pragma once

#include "renderer/VulkanGpuSelector.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"
#include "renderer/VulkanQueueSelector.hpp"
#include "renderer/VulkanSurface.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

struct DeviceQueueRequest {
    std::uint32_t queue_family_index = 0;
    std::uint32_t queue_count = 1;
    std::vector<float> queue_priorities{1.0f};
};

struct VulkanDevicePlanResult {
    bool succeeded = false;
    bool inconclusive = false;

    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    std::string device_name;

    std::optional<std::uint32_t> graphics_family;
    std::optional<std::uint32_t> present_family;
    std::optional<std::uint32_t> compute_family;
    std::optional<std::uint32_t> transfer_family;
    bool graphics_and_present_shared = false;

    std::vector<DeviceQueueRequest> queue_requests;
    std::vector<std::string> enabled_extensions;
    VkPhysicalDeviceFeatures enabled_features{};
    bool enable_dynamic_rendering = false;

    std::string error_message;
};

[[nodiscard]]
VulkanDevicePlanResult buildVulkanDevicePlan(
    const PhysicalDeviceInfo& physicalDevice,
    const DeviceSurfaceDiagnostics& surfaceDiagnostics,
    const QueueFamilySelectionResult& queueSelection
);

[[nodiscard]]
VulkanDevicePlanResult buildVulkanDevicePlan(
    const GpuSelectionResult& gpuSelection,
    const PhysicalDeviceInfo& physicalDevice,
    const DeviceSurfaceDiagnostics& surfaceDiagnostics,
    const QueueFamilySelectionResult& queueSelection
);

} // namespace offroad::renderer
