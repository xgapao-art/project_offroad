#include "renderer/VulkanGpuSelector.hpp"

#include <algorithm>
#include <cctype>
#include <tuple>

namespace offroad::renderer {

namespace {

int deviceTypePriority(VkPhysicalDeviceType type) noexcept {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 0;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 1;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_OTHER: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return 4;
        default: return 5;
    }
}

struct SuitableCandidate {
    std::size_t index = 0;
    const PhysicalDeviceInfo* device = nullptr;
    std::uint32_t graphics_queue = 0;
    std::uint32_t present_queue = 0;
};

bool isBetterCandidate(const SuitableCandidate& lhs, const SuitableCandidate& rhs) noexcept {
    const int lhsRank = deviceTypePriority(lhs.device->device_type);
    const int rhsRank = deviceTypePriority(rhs.device->device_type);
    if (lhsRank != rhsRank) {
        return lhsRank < rhsRank;
    }

    const bool lhsCombinedQueue = (lhs.graphics_queue == lhs.present_queue);
    const bool rhsCombinedQueue = (rhs.graphics_queue == rhs.present_queue);
    if (lhsCombinedQueue != rhsCombinedQueue) {
        return lhsCombinedQueue;
    }

    if (lhs.device->api_version != rhs.device->api_version) {
        return lhs.device->api_version > rhs.device->api_version;
    }

    return std::tie(
               lhs.device->device_name,
               lhs.device->vendor_id,
               lhs.device->device_id,
               lhs.device->device_uuid_str
           ) < std::tie(
               rhs.device->device_name,
               rhs.device->vendor_id,
               rhs.device->device_id,
               rhs.device->device_uuid_str
           );
}

std::string summarizeRejections(const std::vector<GpuCandidateReport>& candidates) {
    if (candidates.empty()) {
        return "no Vulkan physical devices were enumerated";
    }
    std::string summary;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (i > 0) summary += "; ";
        summary += candidates[i].device_name + ": " + candidates[i].rejection_reason;
    }
    return summary;
}

void populateSelectedDevice(
    GpuSelectionResult& result,
    const SuitableCandidate& chosen,
    std::string reason
) {
    result.succeeded = true;
    result.physical_device = chosen.device->handle;
    result.selected_device_index = chosen.index;
    result.device_name = chosen.device->device_name;
    result.device_uuid = chosen.device->device_uuid_str;
    result.has_valid_device_uuid = chosen.device->has_valid_device_uuid;
    result.device_type = chosen.device->device_type;
    result.supports_swapchain_extension =
        (chosen.device->swapchain_extension_support == DeviceExtensionSupport::Supported);
    result.graphics_queue_family = chosen.graphics_queue;
    result.present_queue_family = chosen.present_queue;
    result.selection_reason = std::move(reason);
}

} // namespace

const char* toString(GpuSelectionSource source) noexcept {
    switch (source) {
        case GpuSelectionSource::DefaultConfig: return "default_config";
        case GpuSelectionSource::UserConfig: return "user_config";
        case GpuSelectionSource::CommandLine: return "command_line";
    }
    return "user_config";
}

std::string normalizeUuidHex(std::string_view uuid) {
    std::string hex;
    hex.reserve(32);

    if (uuid.size() == 32) {
        for (char ch : uuid) {
            if (!std::isxdigit(static_cast<unsigned char>(ch))) {
                return {};
            }
            hex.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        return hex;
    }

    if (uuid.size() == 36) {
        for (std::size_t i = 0; i < uuid.size(); ++i) {
            const char ch = uuid[i];
            if (i == 8 || i == 13 || i == 18 || i == 23) {
                if (ch != '-') {
                    return {};
                }
            } else {
                if (!std::isxdigit(static_cast<unsigned char>(ch))) {
                    return {};
                }
                hex.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
            }
        }
        return hex;
    }

    return {};
}

bool isUsableUuidString(std::string_view uuid) {
    const std::string normalized = normalizeUuidHex(uuid);
    if (normalized.empty()) {
        return false;
    }
    return std::any_of(normalized.begin(), normalized.end(), [](char ch) {
        return ch != '0';
    });
}

GpuCandidateReport evaluateGpuSuitability(
    const PhysicalDeviceInfo& device,
    const DeviceSurfaceDiagnostics& surfaceDiag
) {
    GpuCandidateReport report;
    report.device_name = device.device_name;
    report.device_uuid = device.device_uuid_str;
    report.device_type = device.device_type;

    if (device.device_type == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        report.rejection_reason = "CPU software renderer is excluded";
        return report;
    }

    if (device.swapchain_extension_support == DeviceExtensionSupport::Unknown) {
        report.suitability_inconclusive = true;
        report.rejection_reason =
            "device extension query failed (VkResult " +
            std::to_string(static_cast<int>(device.swapchain_extension_query_result)) +
            "); VK_KHR_swapchain support is unknown";
        return report;
    }

    if (device.swapchain_extension_support == DeviceExtensionSupport::Unsupported) {
        report.rejection_reason = "missing required device extension VK_KHR_swapchain";
        return report;
    }

    std::optional<std::uint32_t> firstGraphics;
    std::optional<std::uint32_t> firstPresent;
    std::optional<std::uint32_t> combinedQueue;

    for (const auto& qf : surfaceDiag.queue_families) {
        if (qf.queue_count == 0) {
            continue;
        }

        const bool hasGraphics = qf.supports_graphics;
        const bool hasPresent = qf.query_succeeded && qf.supports_present;

        if (hasGraphics && !firstGraphics.has_value()) {
            firstGraphics = qf.queue_family_index;
        }
        if (hasPresent && !firstPresent.has_value()) {
            firstPresent = qf.queue_family_index;
        }
        if (hasGraphics && hasPresent && !combinedQueue.has_value()) {
            combinedQueue = qf.queue_family_index;
        }
    }

    if (combinedQueue.has_value()) {
        report.graphics_queue_family = combinedQueue;
        report.present_queue_family = combinedQueue;
    } else {
        report.graphics_queue_family = firstGraphics;
        report.present_queue_family = firstPresent;
    }

    if (!report.graphics_queue_family.has_value()) {
        report.rejection_reason = "no graphics-capable queue family";
        return report;
    }

    if (!report.present_queue_family.has_value()) {
        if (surfaceDiag.any_present_query_failed) {
            report.suitability_inconclusive = true;
            report.rejection_reason = "presentation support query failed";
        } else {
            report.rejection_reason = "no queue family supports presentation to this surface";
        }
        return report;
    }

    if (!surfaceDiag.capabilities_queried) {
        report.suitability_inconclusive = true;
        report.rejection_reason = "surface capabilities query failed";
        return report;
    }

    if ((surfaceDiag.capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) {
        report.rejection_reason = "surface does not support VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT";
        return report;
    }

    if (!surfaceDiag.formats_queried) {
        report.suitability_inconclusive = true;
        report.rejection_reason = "surface formats query failed";
        return report;
    }

    if (surfaceDiag.formats.empty()) {
        report.rejection_reason = "no usable surface formats";
        return report;
    }

    if (!surfaceDiag.present_modes_queried) {
        report.suitability_inconclusive = true;
        report.rejection_reason = "surface present modes query failed";
        return report;
    }

    if (surfaceDiag.present_modes.empty()) {
        report.rejection_reason = "no usable surface present modes";
        return report;
    }

    report.suitable = true;
    return report;
}

GpuSelectionResult selectPhysicalGpu(
    const std::vector<PhysicalDeviceInfo>& devices,
    const std::vector<DeviceSurfaceDiagnostics>& surfaceDiagnostics,
    const offroad::core::GraphicsConfig& config,
    const offroad::core::GpuSelectionOverride& cliOverride,
    GpuSelectionSource configSource
) {
    GpuSelectionResult result;
    result.selection_source = cliOverride.specified
        ? GpuSelectionSource::CommandLine
        : configSource;
    result.requested_mode = cliOverride.specified
        ? cliOverride.mode
        : config.gpu_selection;
    result.requested_uuid = cliOverride.specified
        ? cliOverride.device_uuid.value_or("")
        : config.preferred_gpu_uuid;

    if (devices.size() != surfaceDiagnostics.size()) {
        result.error_message =
            "Internal error: physical device count does not match surface diagnostics count.";
        return result;
    }

    std::vector<SuitableCandidate> suitableCandidates;
    result.candidates.reserve(devices.size());

    for (std::size_t i = 0; i < devices.size(); ++i) {
        auto report = evaluateGpuSuitability(devices[i], surfaceDiagnostics[i]);
        if (report.suitable) {
            suitableCandidates.push_back(SuitableCandidate{
                i,
                &devices[i],
                *report.graphics_queue_family,
                *report.present_queue_family
            });
        }
        result.candidates.push_back(std::move(report));
    }

    auto findUuidMatch = [&devices, &result](
        const std::string& normalizedRequestedUuid,
        std::optional<std::size_t>& outIndex
    ) {
        outIndex.reset();
        for (std::size_t i = 0; i < devices.size(); ++i) {
            if (!devices[i].has_valid_device_uuid) {
                continue;
            }
            const std::string devNorm = normalizeUuidHex(devices[i].device_uuid_str);
            if (!devNorm.empty() && devNorm == normalizedRequestedUuid) {
                outIndex = i;
                return;
            }
        }
        (void)result;
    };

    if (cliOverride.specified) {
        if (cliOverride.mode == offroad::core::GpuSelection::Manual) {
            const std::string requestedUuid = cliOverride.device_uuid.value_or("");
            if (!isUsableUuidString(requestedUuid)) {
                result.error_message =
                    "Command-line GPU selection failed: --gpu UUID is empty, invalid, or all-zero.";
                return result;
            }

            const std::string normRequested = normalizeUuidHex(requestedUuid);
            std::optional<std::size_t> matchedIndex;
            findUuidMatch(normRequested, matchedIndex);

            if (!matchedIndex.has_value()) {
                result.error_message =
                    "Command-line GPU selection failed: no physical device matched UUID '" +
                    requestedUuid + "'.";
                return result;
            }

            const auto& report = result.candidates[*matchedIndex];
            if (report.suitability_inconclusive) {
                result.error_message =
                    "Command-line GPU selection failed: suitability of device '" +
                    report.device_name + "' matching UUID '" + requestedUuid +
                    "' could not be determined (" + report.rejection_reason + ").";
                return result;
            }
            if (!report.suitable) {
                result.error_message =
                    "Command-line GPU selection failed: device '" + report.device_name +
                    "' matching UUID '" + requestedUuid +
                    "' is unsuitable (" + report.rejection_reason + ").";
                return result;
            }

            populateSelectedDevice(
                result,
                SuitableCandidate{
                    *matchedIndex,
                    &devices[*matchedIndex],
                    *report.graphics_queue_family,
                    *report.present_queue_family
                },
                "Command-line --gpu override matched requested UUID"
            );
            return result;
        }
        // cliOverride.mode == Automatic: fall through to Automatic selection below.
    } else if (config.gpu_selection == offroad::core::GpuSelection::Manual) {
        if (!isUsableUuidString(config.preferred_gpu_uuid)) {
            result.fallback_occurred = true;
            result.manual_recovery_triggered = true;
            result.manual_recovery_reason = "configured UUID is empty, invalid, or all-zero";
            result.fallback_reason = result.manual_recovery_reason + "; recovering to Automatic";
        } else {
            const std::string normRequested = normalizeUuidHex(config.preferred_gpu_uuid);
            std::optional<std::size_t> matchedIndex;
            findUuidMatch(normRequested, matchedIndex);

            if (!matchedIndex.has_value()) {
                result.fallback_occurred = true;
                result.manual_recovery_triggered = true;
                result.manual_recovery_reason = "configured GPU unavailable (UUID not found)";
                result.fallback_reason = result.manual_recovery_reason + "; recovering to Automatic";
            } else {
                const auto& report = result.candidates[*matchedIndex];
                if (report.suitability_inconclusive) {
                    result.error_message =
                        "Manual GPU selection failed: suitability of device '" +
                        report.device_name + "' matching UUID '" + config.preferred_gpu_uuid +
                        "' could not be determined (" + report.rejection_reason +
                        "); automatic recovery is not triggered for inconclusive queries.";
                    return result;
                }
                if (!report.suitable) {
                    result.fallback_occurred = true;
                    result.manual_recovery_triggered = true;
                    result.manual_recovery_reason =
                        "configured GPU '" + report.device_name + "' is unsuitable (" +
                        report.rejection_reason + ")";
                    result.fallback_reason = result.manual_recovery_reason + "; recovering to Automatic";
                } else {
                    populateSelectedDevice(
                        result,
                        SuitableCandidate{
                            *matchedIndex,
                            &devices[*matchedIndex],
                            *report.graphics_queue_family,
                            *report.present_queue_family
                        },
                        "Manual selection matched configured UUID"
                    );
                    return result;
                }
            }
        }
    } else if (config.gpu_selection == offroad::core::GpuSelection::Preferred) {
        if (!isUsableUuidString(config.preferred_gpu_uuid)) {
            result.fallback_occurred = true;
            result.fallback_reason =
                "preferred_gpu_uuid is empty, invalid, or all-zero; falling back to Automatic";
        } else {
            const std::string normRequested = normalizeUuidHex(config.preferred_gpu_uuid);
            std::optional<std::size_t> matchedIndex;
            findUuidMatch(normRequested, matchedIndex);

            if (!matchedIndex.has_value()) {
                result.fallback_occurred = true;
                result.fallback_reason =
                    "no physical device matched preferred UUID '" +
                    config.preferred_gpu_uuid + "'; falling back to Automatic";
            } else {
                const auto& report = result.candidates[*matchedIndex];
                if (!report.suitable) {
                    result.fallback_occurred = true;
                    result.fallback_reason =
                        "preferred device '" + report.device_name + "' is unsuitable (" +
                        report.rejection_reason + "); falling back to Automatic";
                } else {
                    populateSelectedDevice(
                        result,
                        SuitableCandidate{
                            *matchedIndex,
                            &devices[*matchedIndex],
                            *report.graphics_queue_family,
                            *report.present_queue_family
                        },
                        "Preferred selection matched configured UUID"
                    );
                    return result;
                }
            }
        }
    }

    // Automatic selection (or Preferred fallback)
    if (suitableCandidates.empty()) {
        result.error_message =
            "No suitable Vulkan GPU found (" + summarizeRejections(result.candidates) + ").";
        return result;
    }

    const auto bestIt = std::min_element(
        suitableCandidates.begin(),
        suitableCandidates.end(),
        isBetterCandidate
    );

    const bool ambiguousTie = std::any_of(
        suitableCandidates.begin(),
        suitableCandidates.end(),
        [&bestIt](const SuitableCandidate& candidate) {
            return &candidate != &(*bestIt) &&
                   !isBetterCandidate(*bestIt, candidate) &&
                   !isBetterCandidate(candidate, *bestIt);
        }
    );

    if (ambiguousTie) {
        result.error_message =
            "Automatic GPU selection failed: multiple suitable devices are indistinguishable "
            "under all stable selection criteria (candidate '" +
            bestIt->device->device_name + "' has an equivalent tie).";
        return result;
    }

    const std::string reason = result.manual_recovery_triggered
        ? "Manual GPU recovery switched to Automatic and selected best suitable " +
          std::string(toString(bestIt->device->device_type))
        : (result.fallback_occurred
               ? "Automatic fallback selected best suitable " +
                 std::string(toString(bestIt->device->device_type))
               : "Automatic selection chose best suitable " +
                 std::string(toString(bestIt->device->device_type)));

    populateSelectedDevice(result, *bestIt, reason);
    return result;
}

ManualRecoveryConfigResult applyManualGpuRecovery(
    const GpuSelectionResult& selection,
    offroad::core::AppConfig& config,
    const std::filesystem::path& user_config_path
) {
    ManualRecoveryConfigResult out;
    if (!selection.succeeded || !selection.manual_recovery_triggered) {
        return out;
    }

    config.graphics.gpu_selection = offroad::core::GpuSelection::Automatic;
    config.graphics.preferred_gpu_uuid.clear();
    out.config_modified = true;

    std::string saveError;
    if (offroad::core::Config::save(config, user_config_path, &saveError)) {
        out.config_saved = true;
    } else {
        out.config_saved = false;
        out.save_error = std::move(saveError);
        out.warnings.emplace_back(
            "Manual GPU recovery succeeded, but updated configuration could not be saved (" +
            out.save_error + "); next launch may attempt recovery again."
        );
    }

    return out;
}

} // namespace offroad::renderer
