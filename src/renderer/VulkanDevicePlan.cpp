#include "renderer/VulkanDevicePlan.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace offroad::renderer {

namespace {

constexpr float kDefaultQueuePriority = 1.0f;

bool containsIndex(const std::vector<std::uint32_t>& indices, std::uint32_t target) noexcept {
    return std::find(indices.begin(), indices.end(), target) != indices.end();
}

} // namespace

VulkanDevicePlanResult buildVulkanDevicePlan(
    const PhysicalDeviceInfo& physicalDevice,
    const DeviceSurfaceDiagnostics& surfaceDiagnostics,
    const QueueFamilySelectionResult& queueSelection
) {
    VulkanDevicePlanResult plan;
    plan.physical_device = physicalDevice.handle;
    plan.device_name = physicalDevice.device_name;

    if (physicalDevice.handle == VK_NULL_HANDLE) {
        plan.error_message = "Cannot build Vulkan device plan with a null VkPhysicalDevice handle.";
        return plan;
    }

    if (surfaceDiagnostics.physical_device == VK_NULL_HANDLE) {
        plan.error_message =
            "Cannot build Vulkan device plan with a null surface diagnostics VkPhysicalDevice handle.";
        return plan;
    }

    if (surfaceDiagnostics.physical_device != physicalDevice.handle) {
        plan.error_message =
            "Cannot build Vulkan device plan: surface diagnostics VkPhysicalDevice handle "
            "does not match PhysicalDeviceInfo handle.";
        return plan;
    }

    if (physicalDevice.swapchain_extension_support == DeviceExtensionSupport::Unknown) {
        plan.inconclusive = true;
        plan.error_message =
            "Cannot build Vulkan device plan: device extension query failed (VkResult " +
            std::to_string(static_cast<int>(physicalDevice.swapchain_extension_query_result)) +
            "); VK_KHR_swapchain support is unknown.";
        return plan;
    }

    if (physicalDevice.swapchain_extension_support == DeviceExtensionSupport::Unsupported) {
        plan.error_message =
            "Cannot build Vulkan device plan: device '" + physicalDevice.device_name +
            "' does not support required extension " + VK_KHR_SWAPCHAIN_EXTENSION_NAME + ".";
        return plan;
    }

    if (!physicalDevice.supports_dynamic_rendering) {
        plan.error_message =
            "Cannot build Vulkan device plan: device '" + physicalDevice.device_name +
            "' does not support Vulkan 1.3 dynamicRendering.";
        return plan;
    }

    if (!queueSelection.succeeded) {
        plan.inconclusive = queueSelection.inconclusive;
        plan.error_message =
            "Cannot build Vulkan device plan: queue family selection failed (" +
            queueSelection.error_message + ").";
        return plan;
    }

    if (!queueSelection.graphics_family.has_value()) {
        plan.error_message =
            "Cannot build Vulkan device plan: missing mandatory graphics queue family.";
        return plan;
    }

    if (!queueSelection.present_family.has_value()) {
        plan.error_message =
            "Cannot build Vulkan device plan: missing mandatory presentation queue family.";
        return plan;
    }

    const bool expectedShared =
        (*queueSelection.graphics_family == *queueSelection.present_family);
    if (queueSelection.graphics_and_present_shared != expectedShared) {
        plan.error_message =
            "Cannot build Vulkan device plan: inconsistent graphics_and_present_shared flag.";
        return plan;
    }

    if (queueSelection.unique_family_indices.empty()) {
        plan.error_message =
            "Cannot build Vulkan device plan: unique_family_indices is empty.";
        return plan;
    }

    std::unordered_set<std::uint32_t> uniqueSet;
    uniqueSet.reserve(queueSelection.unique_family_indices.size());
    for (std::uint32_t idx : queueSelection.unique_family_indices) {
        if (!uniqueSet.insert(idx).second) {
            plan.error_message =
                "Cannot build Vulkan device plan: duplicate queue family index " +
                std::to_string(idx) + " in unique_family_indices.";
            return plan;
        }
    }

    if (!containsIndex(queueSelection.unique_family_indices, *queueSelection.graphics_family) ||
        !containsIndex(queueSelection.unique_family_indices, *queueSelection.present_family) ||
        (queueSelection.compute_family.has_value() &&
         !containsIndex(queueSelection.unique_family_indices, *queueSelection.compute_family)) ||
        (queueSelection.transfer_family.has_value() &&
         !containsIndex(queueSelection.unique_family_indices, *queueSelection.transfer_family))) {
        plan.error_message =
            "Cannot build Vulkan device plan: selected role family index is missing from "
            "unique_family_indices.";
        return plan;
    }

    for (std::uint32_t idx : queueSelection.unique_family_indices) {
        const bool usedByRole =
            (idx == *queueSelection.graphics_family) ||
            (idx == *queueSelection.present_family) ||
            (queueSelection.compute_family.has_value() && idx == *queueSelection.compute_family) ||
            (queueSelection.transfer_family.has_value() && idx == *queueSelection.transfer_family);
        if (!usedByRole) {
            plan.error_message =
                "Cannot build Vulkan device plan: unique_family_indices contains unused index " +
                std::to_string(idx) + ".";
            return plan;
        }
    }

    std::unordered_map<std::uint32_t, const QueueFamilyInfo*> deviceFamilies;
    deviceFamilies.reserve(physicalDevice.queue_families.size());
    for (const auto& qf : physicalDevice.queue_families) {
        if (!deviceFamilies.emplace(qf.index, &qf).second) {
            plan.error_message =
                "Cannot build Vulkan device plan: duplicate queue family index " +
                std::to_string(qf.index) + " in physical device diagnostics.";
            return plan;
        }
    }

    for (std::uint32_t idx : queueSelection.unique_family_indices) {
        const auto it = deviceFamilies.find(idx);
        if (it == deviceFamilies.end()) {
            plan.error_message =
                "Cannot build Vulkan device plan: selected queue family " +
                std::to_string(idx) + " does not exist in physical device diagnostics.";
            return plan;
        }
        if (it->second->queue_count == 0) {
            plan.error_message =
                "Cannot build Vulkan device plan: selected queue family " +
                std::to_string(idx) + " has zero queues.";
            return plan;
        }
    }

    if (!deviceFamilies.at(*queueSelection.graphics_family)->supports_graphics) {
        plan.error_message =
            "Cannot build Vulkan device plan: selected graphics queue family " +
            std::to_string(*queueSelection.graphics_family) + " does not support graphics.";
        return plan;
    }

    if (queueSelection.compute_family.has_value() &&
        !deviceFamilies.at(*queueSelection.compute_family)->supports_compute) {
        plan.error_message =
            "Cannot build Vulkan device plan: selected compute queue family " +
            std::to_string(*queueSelection.compute_family) + " does not support compute.";
        return plan;
    }

    if (queueSelection.transfer_family.has_value() &&
        !deviceFamilies.at(*queueSelection.transfer_family)->supports_transfer) {
        plan.error_message =
            "Cannot build Vulkan device plan: selected transfer queue family " +
            std::to_string(*queueSelection.transfer_family) + " does not support transfer.";
        return plan;
    }

    std::unordered_map<std::uint32_t, const QueueFamilyPresentInfo*> surfaceFamilies;
    surfaceFamilies.reserve(surfaceDiagnostics.queue_families.size());
    for (const auto& qf : surfaceDiagnostics.queue_families) {
        if (!surfaceFamilies.emplace(qf.queue_family_index, &qf).second) {
            plan.error_message =
                "Cannot build Vulkan device plan: duplicate queue family index " +
                std::to_string(qf.queue_family_index) + " in surface diagnostics.";
            return plan;
        }
    }

    const std::uint32_t presentIdx = *queueSelection.present_family;
    const auto surfIt = surfaceFamilies.find(presentIdx);
    if (surfIt == surfaceFamilies.end()) {
        plan.error_message =
            "Cannot build Vulkan device plan: selected presentation queue family " +
            std::to_string(presentIdx) + " is missing from surface diagnostics.";
        return plan;
    }

    const QueueFamilyPresentInfo* surfPresentQf = surfIt->second;
    const QueueFamilyInfo* devPresentQf = deviceFamilies.at(presentIdx);
    if (surfPresentQf->queue_count == 0) {
        plan.error_message =
            "Cannot build Vulkan device plan: selected presentation queue family " +
            std::to_string(presentIdx) + " has zero queues in surface diagnostics.";
        return plan;
    }

    if (surfPresentQf->queue_count != devPresentQf->queue_count) {
        plan.error_message =
            "Cannot build Vulkan device plan: queue count mismatch for presentation family " +
            std::to_string(presentIdx) + " (physical device=" +
            std::to_string(devPresentQf->queue_count) + ", surface diagnostics=" +
            std::to_string(surfPresentQf->queue_count) + ").";
        return plan;
    }

    if (!surfPresentQf->query_succeeded) {
        plan.inconclusive = true;
        plan.error_message =
            "Cannot build Vulkan device plan: presentation support query failed for queue family " +
            std::to_string(presentIdx) + " (VkResult " +
            std::to_string(static_cast<int>(surfPresentQf->query_result)) + ").";
        return plan;
    }

    if (!surfPresentQf->supports_present) {
        plan.error_message =
            "Cannot build Vulkan device plan: selected presentation queue family " +
            std::to_string(presentIdx) + " does not support presentation to this surface.";
        return plan;
    }

    std::vector<std::uint32_t> sortedIndices = queueSelection.unique_family_indices;
    std::sort(sortedIndices.begin(), sortedIndices.end());

    plan.queue_requests.reserve(sortedIndices.size());
    for (std::uint32_t idx : sortedIndices) {
        DeviceQueueRequest req;
        req.queue_family_index = idx;
        req.queue_count = 1;
        req.queue_priorities = {kDefaultQueuePriority};
        plan.queue_requests.push_back(std::move(req));
    }

    plan.graphics_family = queueSelection.graphics_family;
    plan.present_family = queueSelection.present_family;
    plan.compute_family = queueSelection.compute_family;
    plan.transfer_family = queueSelection.transfer_family;
    plan.graphics_and_present_shared = queueSelection.graphics_and_present_shared;

    plan.enabled_extensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    plan.enabled_features = VkPhysicalDeviceFeatures{};
    plan.enable_dynamic_rendering = true;
    plan.succeeded = true;
    return plan;
}

VulkanDevicePlanResult buildVulkanDevicePlan(
    const GpuSelectionResult& gpuSelection,
    const PhysicalDeviceInfo& physicalDevice,
    const DeviceSurfaceDiagnostics& surfaceDiagnostics,
    const QueueFamilySelectionResult& queueSelection
) {
    if (!gpuSelection.succeeded) {
        VulkanDevicePlanResult plan;
        plan.error_message =
            "Cannot build Vulkan device plan: GPU selection failed (" +
            gpuSelection.error_message + ").";
        return plan;
    }

    if (gpuSelection.physical_device != physicalDevice.handle) {
        VulkanDevicePlanResult plan;
        plan.error_message =
            "Cannot build Vulkan device plan: GpuSelectionResult handle does not match "
            "PhysicalDeviceInfo handle.";
        return plan;
    }

    return buildVulkanDevicePlan(physicalDevice, surfaceDiagnostics, queueSelection);
}

} // namespace offroad::renderer
