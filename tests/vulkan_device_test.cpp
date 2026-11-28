#include "renderer/VulkanDevice.hpp"

#include <cstring>
#include <iostream>
#include <string>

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

VulkanDevicePlanResult makeCombinedPlan() {
    VulkanDevicePlanResult plan;
    plan.succeeded = true;
    plan.physical_device = fakeHandle(1);
    plan.device_name = "Synthetic GPU";
    plan.graphics_family = 0;
    plan.present_family = 0;
    plan.compute_family = 0;
    plan.transfer_family = 0;
    plan.graphics_and_present_shared = true;
    plan.queue_requests = {{0, 1, {1.0f}}};
    plan.enabled_extensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    plan.enabled_features = VkPhysicalDeviceFeatures{};
    plan.enable_dynamic_rendering = true;
    return plan;
}

void testPrepareCombinedDeviceCreateInfo() {
    const auto plan = makeCombinedPlan();
    PreparedDeviceCreateInfo prepared;
    std::string error;

    CHECK(prepareVulkanDeviceCreateInfo(plan, prepared, error));
    CHECK(error.empty());
    CHECK(prepared.create_info.sType == VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    CHECK(prepared.create_info.queueCreateInfoCount == 1);
    CHECK(prepared.create_info.pQueueCreateInfos == prepared.queue_create_infos.data());
    CHECK(prepared.queue_create_infos[0].sType == VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    CHECK(prepared.queue_create_infos[0].queueFamilyIndex == 0);
    CHECK(prepared.queue_create_infos[0].queueCount == 1);
    CHECK(prepared.queue_create_infos[0].pQueuePriorities == prepared.queue_priorities[0].data());
    CHECK(prepared.queue_priorities[0][0] == 1.0f);
    CHECK(prepared.create_info.enabledExtensionCount == 1);
    CHECK(prepared.create_info.ppEnabledExtensionNames == prepared.extension_names.data());
    CHECK(std::strcmp(prepared.create_info.ppEnabledExtensionNames[0], VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0);
    CHECK(prepared.create_info.pEnabledFeatures == &prepared.enabled_features);

    const VkPhysicalDeviceFeatures zeroed{};
    CHECK(std::memcmp(prepared.create_info.pEnabledFeatures, &zeroed, sizeof(zeroed)) == 0);

    CHECK(prepared.create_info.pNext == &prepared.vulkan13_features);
    CHECK(prepared.vulkan13_features.sType ==
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    CHECK(prepared.vulkan13_features.dynamicRendering == VK_TRUE);
    CHECK(prepared.vulkan13_features.synchronization2 == VK_FALSE);
}

void testPrepareMultiQueueDeviceCreateInfo() {
    auto plan = makeCombinedPlan();
    plan.present_family = 1;
    plan.compute_family = 2;
    plan.transfer_family = 3;
    plan.graphics_and_present_shared = false;
    plan.queue_requests = {
        {0, 1, {1.0f}},
        {1, 1, {1.0f}},
        {2, 1, {1.0f}},
        {3, 1, {1.0f}}
    };

    PreparedDeviceCreateInfo prepared;
    std::string error;
    CHECK(prepareVulkanDeviceCreateInfo(plan, prepared, error));
    CHECK(prepared.create_info.queueCreateInfoCount == 4);
    for (std::uint32_t i = 0; i < 4; ++i) {
        CHECK(prepared.queue_create_infos[i].queueFamilyIndex == i);
        CHECK(prepared.queue_create_infos[i].queueCount == 1);
        CHECK(prepared.queue_create_infos[i].pQueuePriorities == prepared.queue_priorities[i].data());
        CHECK(prepared.queue_priorities[i][0] == 1.0f);
    }
}

void testInvalidPlansRejected() {
    PreparedDeviceCreateInfo prepared;
    std::string error;

    auto failedPlan = makeCombinedPlan();
    failedPlan.succeeded = false;
    failedPlan.error_message = "bad plan";
    CHECK(!prepareVulkanDeviceCreateInfo(failedPlan, prepared, error));
    CHECK(!error.empty());

    auto nullDevPlan = makeCombinedPlan();
    nullDevPlan.physical_device = VK_NULL_HANDLE;
    CHECK(!prepareVulkanDeviceCreateInfo(nullDevPlan, prepared, error));

    auto zeroQueueCount = makeCombinedPlan();
    zeroQueueCount.queue_requests[0].queue_count = 0;
    CHECK(!prepareVulkanDeviceCreateInfo(zeroQueueCount, prepared, error));

    auto mismatchedPriority = makeCombinedPlan();
    mismatchedPriority.queue_requests[0].queue_priorities.clear();
    CHECK(!prepareVulkanDeviceCreateInfo(mismatchedPriority, prepared, error));

    auto emptyReqs = makeCombinedPlan();
    emptyReqs.queue_requests.clear();
    CHECK(!prepareVulkanDeviceCreateInfo(emptyReqs, prepared, error));
}

} // namespace

int main() {
    testPrepareCombinedDeviceCreateInfo();
    testPrepareMultiQueueDeviceCreateInfo();
    testInvalidPlansRejected();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Vulkan device tests passed.\n";
    return 0;
}
