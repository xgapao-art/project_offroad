#include "renderer/VulkanQueueSelector.hpp"

#include <algorithm>
#include <unordered_set>

namespace offroad::renderer {

namespace {

void addUniqueIndex(std::vector<std::uint32_t>& out, std::optional<std::uint32_t> index) {
    if (!index.has_value()) {
        return;
    }
    if (std::find(out.begin(), out.end(), *index) == out.end()) {
        out.push_back(*index);
    }
}

} // namespace

QueueFamilySelectionResult selectQueueFamilies(
    const std::vector<QueueFamilyPresentInfo>& queueFamilies
) {
    QueueFamilySelectionResult result;

    if (queueFamilies.empty()) {
        result.error_message = "No queue families available for the selected physical device.";
        return result;
    }

    std::unordered_set<std::uint32_t> seenIndices;
    seenIndices.reserve(queueFamilies.size());
    std::vector<const QueueFamilyPresentInfo*> sorted;
    sorted.reserve(queueFamilies.size());

    for (const auto& qf : queueFamilies) {
        if (!seenIndices.insert(qf.queue_family_index).second) {
            result.error_message =
                "Malformed queue family diagnostics: duplicate queue family index " +
                std::to_string(qf.queue_family_index) + ".";
            return result;
        }
        sorted.push_back(&qf);
    }

    // Sort ascending by queue_family_index so selection is independent of enumeration order.
    std::sort(
        sorted.begin(),
        sorted.end(),
        [](const QueueFamilyPresentInfo* a, const QueueFamilyPresentInfo* b) {
            return a->queue_family_index < b->queue_family_index;
        }
    );

    // 1. Mandatory graphics and presentation families (prefer combined family).
    std::optional<std::uint32_t> firstGraphics;
    std::optional<std::uint32_t> firstPresent;
    std::optional<std::uint32_t> combinedGraphicsPresent;
    bool anyPresentQueryFailed = false;

    for (const QueueFamilyPresentInfo* qf : sorted) {
        if (qf->queue_count == 0) {
            continue;
        }

        if (!qf->query_succeeded) {
            anyPresentQueryFailed = true;
        }

        const bool hasGraphics = qf->supports_graphics;
        const bool hasPresent = qf->query_succeeded && qf->supports_present;

        if (hasGraphics && !firstGraphics.has_value()) {
            firstGraphics = qf->queue_family_index;
        }
        if (hasPresent && !firstPresent.has_value()) {
            firstPresent = qf->queue_family_index;
        }
        if (hasGraphics && hasPresent && !combinedGraphicsPresent.has_value()) {
            combinedGraphicsPresent = qf->queue_family_index;
        }
    }

    if (combinedGraphicsPresent.has_value()) {
        result.graphics_family = combinedGraphicsPresent;
        result.present_family = combinedGraphicsPresent;
        result.graphics_and_present_shared = true;
    } else {
        result.graphics_family = firstGraphics;
        result.present_family = firstPresent;
        result.graphics_and_present_shared = false;
    }

    if (!result.graphics_family.has_value()) {
        result.error_message = "Device has no graphics-capable queue family with queue_count > 0.";
        return result;
    }

    if (!result.present_family.has_value()) {
        if (anyPresentQueryFailed) {
            result.inconclusive = true;
            result.error_message =
                "Presentation support is inconclusive: vkGetPhysicalDeviceSurfaceSupportKHR "
                "failed for one or more queue families.";
        } else {
            result.error_message =
                "Device has no presentation-capable queue family with queue_count > 0.";
        }
        return result;
    }

    // 2. Optional compute family:
    //    Tier 1: dedicated compute (!graphics && compute), lowest index.
    //    Tier 2: graphics + compute, preferring already-selected graphics family.
    std::optional<std::uint32_t> dedicatedCompute;
    std::optional<std::uint32_t> fallbackCompute;
    bool selectedGraphicsHasCompute = false;

    for (const QueueFamilyPresentInfo* qf : sorted) {
        if (qf->queue_count == 0 || !qf->supports_compute) {
            continue;
        }
        if (!qf->supports_graphics && !dedicatedCompute.has_value()) {
            dedicatedCompute = qf->queue_family_index;
        }
        if (qf->supports_graphics) {
            if (qf->queue_family_index == *result.graphics_family) {
                selectedGraphicsHasCompute = true;
            }
            if (!fallbackCompute.has_value()) {
                fallbackCompute = qf->queue_family_index;
            }
        }
    }

    if (dedicatedCompute.has_value()) {
        result.compute_family = dedicatedCompute;
    } else if (selectedGraphicsHasCompute) {
        result.compute_family = result.graphics_family;
    } else {
        result.compute_family = fallbackCompute;
    }

    // 3. Optional transfer family:
    //    Tier 1: dedicated transfer (!graphics && !compute && transfer), lowest index.
    //    Tier 2: non-graphics transfer (!graphics && transfer), preferring selected compute family.
    //    Tier 3: any transfer-capable family, preferring already-selected graphics/compute/present.
    std::optional<std::uint32_t> dedicatedTransfer;
    std::optional<std::uint32_t> nonGraphicsTransfer;
    std::optional<std::uint32_t> anyTransfer;
    bool selectedComputeHasTransfer = false;
    bool selectedGraphicsHasTransfer = false;
    bool selectedPresentHasTransfer = false;

    for (const QueueFamilyPresentInfo* qf : sorted) {
        if (qf->queue_count == 0 || !qf->supports_transfer) {
            continue;
        }
        if (!qf->supports_graphics && !qf->supports_compute && !dedicatedTransfer.has_value()) {
            dedicatedTransfer = qf->queue_family_index;
        }
        if (!qf->supports_graphics) {
            if (result.compute_family.has_value() &&
                qf->queue_family_index == *result.compute_family) {
                selectedComputeHasTransfer = true;
            }
            if (!nonGraphicsTransfer.has_value()) {
                nonGraphicsTransfer = qf->queue_family_index;
            }
        }
        if (qf->queue_family_index == *result.graphics_family) {
            selectedGraphicsHasTransfer = true;
        }
        if (qf->queue_family_index == *result.present_family) {
            selectedPresentHasTransfer = true;
        }
        if (!anyTransfer.has_value()) {
            anyTransfer = qf->queue_family_index;
        }
    }

    if (dedicatedTransfer.has_value()) {
        result.transfer_family = dedicatedTransfer;
    } else if (selectedComputeHasTransfer) {
        result.transfer_family = result.compute_family;
    } else if (nonGraphicsTransfer.has_value()) {
        result.transfer_family = nonGraphicsTransfer;
    } else if (selectedGraphicsHasTransfer) {
        result.transfer_family = result.graphics_family;
    } else if (selectedPresentHasTransfer) {
        result.transfer_family = result.present_family;
    } else {
        result.transfer_family = anyTransfer;
    }

    addUniqueIndex(result.unique_family_indices, result.graphics_family);
    addUniqueIndex(result.unique_family_indices, result.present_family);
    addUniqueIndex(result.unique_family_indices, result.compute_family);
    addUniqueIndex(result.unique_family_indices, result.transfer_family);
    std::sort(result.unique_family_indices.begin(), result.unique_family_indices.end());

    result.succeeded = true;
    return result;
}

QueueFamilySelectionResult selectQueueFamilies(
    const DeviceSurfaceDiagnostics& surfaceDiagnostics
) {
    return selectQueueFamilies(surfaceDiagnostics.queue_families);
}

} // namespace offroad::renderer
