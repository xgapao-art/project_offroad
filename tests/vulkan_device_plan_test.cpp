#include "renderer/VulkanDevicePlan.hpp"

#include <cstring>
#include <iostream>
#include <vector>

using namespace offroad::renderer;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

VkPhysicalDevice fakeHandle(std::uintptr_t id) {
    return reinterpret_cast<VkPhysicalDevice>(id);
}

QueueFamilyInfo makeDeviceQueueFamily(
    std::uint32_t index,
    std::uint32_t count,
    bool graphics,
    bool compute,
    bool transfer
) {
    QueueFamilyInfo qf;
    qf.index = index;
    qf.queue_count = count;
    qf.supports_graphics = graphics;
    qf.supports_compute = compute;
    qf.supports_transfer = transfer;
    return qf;
}

QueueFamilyPresentInfo makeSurfaceQueueFamily(
    std::uint32_t index,
    std::uint32_t count,
    bool graphics,
    bool compute,
    bool transfer,
    bool present,
    bool querySucceeded = true,
    VkResult queryResult = VK_SUCCESS
) {
    QueueFamilyPresentInfo qf;
    qf.queue_family_index = index;
    qf.queue_count = count;
    qf.supports_graphics = graphics;
    qf.supports_compute = compute;
    qf.supports_transfer = transfer;
    qf.query_succeeded = querySucceeded;
    qf.supports_present = present;
    qf.query_result = queryResult;
    return qf;
}

PhysicalDeviceInfo makeDevice(
    std::uintptr_t handleId = 1,
    DeviceExtensionSupport swapchainSupport = DeviceExtensionSupport::Supported
) {
    PhysicalDeviceInfo info;
    info.handle = fakeHandle(handleId);
    info.device_name = "Synthetic GPU";
    info.device_type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    info.swapchain_extension_support = swapchainSupport;
    info.supports_dynamic_rendering = true;
    info.queue_families = {
        makeDeviceQueueFamily(0, 4, true, true, true)
    };
    return info;
}

DeviceSurfaceDiagnostics makeSurfaceDiagnostics(std::uintptr_t handleId = 1) {
    DeviceSurfaceDiagnostics diag;
    diag.physical_device = fakeHandle(handleId);
    diag.device_name = "Synthetic GPU";
    diag.any_queue_supports_present = true;
    diag.queue_families = {
        makeSurfaceQueueFamily(0, 4, true, true, true, true)
    };
    return diag;
}

QueueFamilySelectionResult makeValidCombinedSelection() {
    QueueFamilySelectionResult sel;
    sel.succeeded = true;
    sel.graphics_family = 0;
    sel.present_family = 0;
    sel.compute_family = 0;
    sel.transfer_family = 0;
    sel.graphics_and_present_shared = true;
    sel.unique_family_indices = {0};
    return sel;
}

bool areAllFeaturesFalse(const VkPhysicalDeviceFeatures& features) {
    const VkPhysicalDeviceFeatures zeroed{};
    return std::memcmp(&features, &zeroed, sizeof(VkPhysicalDeviceFeatures)) == 0;
}

void testValidCombinedPlan() {
    const auto dev = makeDevice();
    const auto surf = makeSurfaceDiagnostics();
    const auto sel = makeValidCombinedSelection();

    const auto plan = buildVulkanDevicePlan(dev, surf, sel);
    CHECK(plan.succeeded);
    CHECK(!plan.inconclusive);
    CHECK(plan.physical_device == fakeHandle(1));
    CHECK(plan.graphics_family == 0);
    CHECK(plan.present_family == 0);
    CHECK(plan.compute_family == 0);
    CHECK(plan.transfer_family == 0);
    CHECK(plan.graphics_and_present_shared);
    CHECK(plan.queue_requests.size() == 1);
    CHECK(plan.queue_requests[0].queue_family_index == 0);
    CHECK(plan.queue_requests[0].queue_count == 1);
    CHECK(plan.queue_requests[0].queue_priorities == std::vector<float>{1.0f});
    CHECK(plan.enabled_extensions == std::vector<std::string>{VK_KHR_SWAPCHAIN_EXTENSION_NAME});
    CHECK(areAllFeaturesFalse(plan.enabled_features));
}

void testValidSeparateAndDedicatedFamilies() {
    auto dev = makeDevice();
    dev.queue_families = {
        makeDeviceQueueFamily(0, 4, true, false, true),
        makeDeviceQueueFamily(1, 2, false, false, true),
        makeDeviceQueueFamily(2, 8, false, true, true),
        makeDeviceQueueFamily(3, 2, false, false, true)
    };

    auto surf = makeSurfaceDiagnostics();
    surf.queue_families = {
        makeSurfaceQueueFamily(0, 4, true, false, true, false),
        makeSurfaceQueueFamily(1, 2, false, false, true, true),
        makeSurfaceQueueFamily(2, 8, false, true, true, false),
        makeSurfaceQueueFamily(3, 2, false, false, true, false)
    };

    QueueFamilySelectionResult sel;
    sel.succeeded = true;
    sel.graphics_family = 0;
    sel.present_family = 1;
    sel.compute_family = 2;
    sel.transfer_family = 3;
    sel.graphics_and_present_shared = false;
    sel.unique_family_indices = {3, 1, 0, 2}; // intentionally unsorted

    const auto plan = buildVulkanDevicePlan(dev, surf, sel);
    CHECK(plan.succeeded);
    CHECK(!plan.graphics_and_present_shared);
    CHECK(plan.graphics_family == 0);
    CHECK(plan.present_family == 1);
    CHECK(plan.compute_family == 2);
    CHECK(plan.transfer_family == 3);
    CHECK(plan.queue_requests.size() == 4);
    for (std::uint32_t i = 0; i < 4; ++i) {
        CHECK(plan.queue_requests[i].queue_family_index == i);
        CHECK(plan.queue_requests[i].queue_count == 1);
        CHECK(plan.queue_requests[i].queue_priorities == std::vector<float>{1.0f});
    }
    CHECK(plan.enabled_extensions.size() == 1);
    CHECK(plan.enabled_extensions[0] == VK_KHR_SWAPCHAIN_EXTENSION_NAME);
}

void testNoOptionalRolesRemainsValid() {
    auto dev = makeDevice();
    dev.queue_families = {
        makeDeviceQueueFamily(0, 1, true, false, false)
    };
    auto surf = makeSurfaceDiagnostics();
    surf.queue_families = {
        makeSurfaceQueueFamily(0, 1, true, false, false, true)
    };

    QueueFamilySelectionResult sel;
    sel.succeeded = true;
    sel.graphics_family = 0;
    sel.present_family = 0;
    sel.graphics_and_present_shared = true;
    sel.unique_family_indices = {0};

    const auto plan = buildVulkanDevicePlan(dev, surf, sel);
    CHECK(plan.succeeded);
    CHECK(!plan.compute_family.has_value());
    CHECK(!plan.transfer_family.has_value());
    CHECK(plan.queue_requests.size() == 1);
    CHECK(plan.queue_requests[0].queue_count == 1);
    CHECK(plan.queue_requests[0].queue_priorities == std::vector<float>{1.0f});
}

void testExtensionFailures() {
    const auto surf = makeSurfaceDiagnostics();
    const auto sel = makeValidCombinedSelection();

    const auto unsupported = buildVulkanDevicePlan(
        makeDevice(1, DeviceExtensionSupport::Unsupported), surf, sel
    );
    CHECK(!unsupported.succeeded);
    CHECK(!unsupported.inconclusive);
    CHECK(unsupported.error_message.find(VK_KHR_SWAPCHAIN_EXTENSION_NAME) != std::string::npos);

    auto unknownDev = makeDevice(1, DeviceExtensionSupport::Unknown);
    unknownDev.swapchain_extension_query_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    const auto unknown = buildVulkanDevicePlan(unknownDev, surf, sel);
    CHECK(!unknown.succeeded);
    CHECK(unknown.inconclusive);
    CHECK(unknown.error_message.find("unknown") != std::string::npos);
}

void testNullHandleAndFailedGpuSelectionRejected() {
    auto dev = makeDevice(0); // VK_NULL_HANDLE
    const auto surf = makeSurfaceDiagnostics();
    const auto sel = makeValidCombinedSelection();
    const auto nullPlan = buildVulkanDevicePlan(dev, surf, sel);
    CHECK(!nullPlan.succeeded);
    CHECK(!nullPlan.error_message.empty());

    GpuSelectionResult failedGpu;
    failedGpu.succeeded = false;
    failedGpu.error_message = "no suitable GPU";
    const auto failedGpuPlan = buildVulkanDevicePlan(failedGpu, makeDevice(1), surf, sel);
    CHECK(!failedGpuPlan.succeeded);
    CHECK(failedGpuPlan.error_message.find("GPU selection failed") != std::string::npos);
}

void testMissingMandatoryFamiliesRejected() {
    const auto dev = makeDevice();
    const auto surf = makeSurfaceDiagnostics();

    auto missingGraphics = makeValidCombinedSelection();
    missingGraphics.graphics_family.reset();
    CHECK(!buildVulkanDevicePlan(dev, surf, missingGraphics).succeeded);

    auto missingPresent = makeValidCombinedSelection();
    missingPresent.present_family.reset();
    CHECK(!buildVulkanDevicePlan(dev, surf, missingPresent).succeeded);

    QueueFamilySelectionResult failedQueueSel;
    failedQueueSel.succeeded = false;
    failedQueueSel.inconclusive = true;
    failedQueueSel.error_message = "inconclusive query";
    const auto inconclusivePlan = buildVulkanDevicePlan(dev, surf, failedQueueSel);
    CHECK(!inconclusivePlan.succeeded);
    CHECK(inconclusivePlan.inconclusive);
}

void testDuplicateMissingZeroAndInconsistentFamiliesRejected() {
    const auto dev = makeDevice();
    const auto surf = makeSurfaceDiagnostics();

    // Duplicate in unique_family_indices
    auto dupSel = makeValidCombinedSelection();
    dupSel.unique_family_indices = {0, 0};
    CHECK(!buildVulkanDevicePlan(dev, surf, dupSel).succeeded);

    // Selected family missing from physical device diagnostics
    auto missingInDevSel = makeValidCombinedSelection();
    missingInDevSel.compute_family = 5;
    missingInDevSel.unique_family_indices = {0, 5};
    CHECK(!buildVulkanDevicePlan(dev, surf, missingInDevSel).succeeded);

    // Selected family with zero queues
    auto zeroQueueDev = makeDevice();
    zeroQueueDev.queue_families[0].queue_count = 0;
    CHECK(!buildVulkanDevicePlan(zeroQueueDev, surf, makeValidCombinedSelection()).succeeded);

    // Inconsistent shared flag
    auto badShared = makeValidCombinedSelection();
    badShared.graphics_and_present_shared = false;
    CHECK(!buildVulkanDevicePlan(dev, surf, badShared).succeeded);

    // Role missing from unique_family_indices
    auto missingFromUnique = makeValidCombinedSelection();
    missingFromUnique.unique_family_indices = {};
    CHECK(!buildVulkanDevicePlan(dev, surf, missingFromUnique).succeeded);

    // Unused index in unique_family_indices
    auto devTwo = makeDevice();
    devTwo.queue_families.push_back(makeDeviceQueueFamily(1, 2, false, true, true));
    auto orphanUnique = makeValidCombinedSelection();
    orphanUnique.unique_family_indices = {0, 1};
    CHECK(!buildVulkanDevicePlan(devTwo, surf, orphanUnique).succeeded);

    // Role lacks capability on physical device
    auto noGraphicsDev = makeDevice();
    noGraphicsDev.queue_families[0].supports_graphics = false;
    CHECK(!buildVulkanDevicePlan(noGraphicsDev, surf, makeValidCombinedSelection()).succeeded);
}

void testPresentationValidationInSurfaceDiagnostics() {
    const auto dev = makeDevice();
    const auto sel = makeValidCombinedSelection();

    // 1. Presentation family exists in surface diagnostics but supports_present == false
    {
        auto surf = makeSurfaceDiagnostics();
        surf.queue_families[0].supports_present = false;
        const auto plan = buildVulkanDevicePlan(dev, surf, sel);
        CHECK(!plan.succeeded);
        CHECK(!plan.inconclusive);
        CHECK(plan.error_message.find("does not support presentation") != std::string::npos);
    }

    // 2. Presentation query failed -> inconclusive == true with VkResult
    {
        auto surf = makeSurfaceDiagnostics();
        surf.queue_families[0].query_succeeded = false;
        surf.queue_families[0].supports_present = false;
        surf.queue_families[0].query_result = VK_ERROR_SURFACE_LOST_KHR;
        const auto plan = buildVulkanDevicePlan(dev, surf, sel);
        CHECK(!plan.succeeded);
        CHECK(plan.inconclusive);
        CHECK(plan.error_message.find("query failed") != std::string::npos);
        CHECK(plan.error_message.find("VkResult") != std::string::npos);
    }

    // 3. Presentation family missing from surface diagnostics
    {
        auto surf = makeSurfaceDiagnostics();
        surf.queue_families.clear();
        const auto plan = buildVulkanDevicePlan(dev, surf, sel);
        CHECK(!plan.succeeded);
        CHECK(!plan.inconclusive);
        CHECK(plan.error_message.find("missing from surface diagnostics") != std::string::npos);
    }

    // 4. Queue count mismatch between physical device and surface diagnostics
    {
        auto surf = makeSurfaceDiagnostics();
        surf.queue_families[0].queue_count = 2; // dev has 4
        const auto plan = buildVulkanDevicePlan(dev, surf, sel);
        CHECK(!plan.succeeded);
        CHECK(plan.error_message.find("queue count mismatch") != std::string::npos);
    }

    // 5. Duplicate surface queue-family indices rejected
    {
        auto surf = makeSurfaceDiagnostics();
        surf.queue_families.push_back(makeSurfaceQueueFamily(0, 4, true, true, true, true));
        const auto plan = buildVulkanDevicePlan(dev, surf, sel);
        CHECK(!plan.succeeded);
        CHECK(plan.error_message.find("duplicate") != std::string::npos);
    }
}

void testSurfacePhysicalDeviceIdentityValidation() {
    const auto dev = makeDevice(1);
    const auto sel = makeValidCombinedSelection();

    // Matching handle succeeds
    {
        const auto surf = makeSurfaceDiagnostics(1);
        const auto plan = buildVulkanDevicePlan(dev, surf, sel);
        CHECK(plan.succeeded);
    }

    // Null handle in surface diagnostics rejected
    {
        const auto surf = makeSurfaceDiagnostics(0);
        const auto plan = buildVulkanDevicePlan(dev, surf, sel);
        CHECK(!plan.succeeded);
        CHECK(plan.error_message.find("null surface diagnostics") != std::string::npos);
    }

    // Mismatched handle in surface diagnostics rejected
    {
        const auto surf = makeSurfaceDiagnostics(2);
        const auto plan = buildVulkanDevicePlan(dev, surf, sel);
        CHECK(!plan.succeeded);
        CHECK(plan.error_message.find("does not match PhysicalDeviceInfo handle") != std::string::npos);
    }
}

void testDynamicRenderingUnsupportedRejected() {
    auto dev = makeDevice(1, DeviceExtensionSupport::Supported);
    dev.supports_dynamic_rendering = false;
    const auto surf = makeSurfaceDiagnostics(1);
    const auto sel = selectQueueFamilies(surf);
    CHECK(sel.succeeded);

    const auto plan = buildVulkanDevicePlan(dev, surf, sel);
    CHECK(!plan.succeeded);
    CHECK(plan.error_message.find("dynamicRendering") != std::string::npos);
}

} // namespace

int main() {
    testValidCombinedPlan();
    testValidSeparateAndDedicatedFamilies();
    testNoOptionalRolesRemainsValid();
    testExtensionFailures();
    testNullHandleAndFailedGpuSelectionRejected();
    testMissingMandatoryFamiliesRejected();
    testDuplicateMissingZeroAndInconsistentFamiliesRejected();
    testPresentationValidationInSurfaceDiagnostics();
    testSurfacePhysicalDeviceIdentityValidation();
    testDynamicRenderingUnsupportedRejected();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan device plan tests passed.\n";
    return 0;
}
