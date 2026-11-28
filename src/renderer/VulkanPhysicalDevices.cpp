#include "renderer/VulkanPhysicalDevices.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>

namespace offroad::renderer {

namespace {

constexpr int kMaxEnumerationAttempts = 8;

bool enumerateDeviceHandles(
    VkInstance instance,
    std::vector<VkPhysicalDevice>& outHandles,
    std::string& error
) {
    for (int attempt = 0; attempt < kMaxEnumerationAttempts; ++attempt) {
        std::uint32_t count = 0;
        VkResult res = vkEnumeratePhysicalDevices(instance, &count, nullptr);
        if (res != VK_SUCCESS) {
            error = "vkEnumeratePhysicalDevices(count) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }

        outHandles.resize(count);
        if (count == 0) {
            return true;
        }

        res = vkEnumeratePhysicalDevices(instance, &count, outHandles.data());
        if (res == VK_SUCCESS) {
            outHandles.resize(count);
            return true;
        }
        if (res != VK_INCOMPLETE) {
            error = "vkEnumeratePhysicalDevices(list) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }
    }

    error = "vkEnumeratePhysicalDevices repeatedly returned VK_INCOMPLETE.";
    return false;
}

bool checkDeviceSwapchainExtension(
    VkPhysicalDevice device,
    DeviceExtensionSupport& outSupport,
    VkResult& outResult,
    std::string& error
) {
    outSupport = DeviceExtensionSupport::Unknown;
    outResult = VK_SUCCESS;
    for (int attempt = 0; attempt < kMaxEnumerationAttempts; ++attempt) {
        std::uint32_t count = 0;
        VkResult res = vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
        if (res != VK_SUCCESS) {
            outResult = res;
            error = "vkEnumerateDeviceExtensionProperties(count) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }

        if (count == 0) {
            outSupport = DeviceExtensionSupport::Unsupported;
            outResult = VK_SUCCESS;
            return true;
        }

        std::vector<VkExtensionProperties> extensions(count);
        res = vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data());
        if (res == VK_SUCCESS) {
            extensions.resize(count);
            const bool found = std::any_of(
                extensions.begin(),
                extensions.end(),
                [](const VkExtensionProperties& ext) {
                    return std::strcmp(ext.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0;
                }
            );
            outSupport = found
                ? DeviceExtensionSupport::Supported
                : DeviceExtensionSupport::Unsupported;
            outResult = VK_SUCCESS;
            return true;
        }
        if (res != VK_INCOMPLETE) {
            outResult = res;
            error = "vkEnumerateDeviceExtensionProperties(list) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }
    }

    outResult = VK_INCOMPLETE;
    error = "vkEnumerateDeviceExtensionProperties repeatedly returned VK_INCOMPLETE.";
    return false;
}

} // namespace

bool isZeroUuid(const std::array<std::uint8_t, VK_UUID_SIZE>& uuid) noexcept {
    return std::all_of(uuid.begin(), uuid.end(), [](std::uint8_t byte) {
        return byte == 0;
    });
}

bool hasTransferCapability(VkQueueFlags flags) noexcept {
    return (flags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
}

std::string formatUuid(const std::array<std::uint8_t, VK_UUID_SIZE>& uuid) {
    char buffer[37]{};
    std::snprintf(
        buffer,
        sizeof(buffer),
        "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        uuid[0], uuid[1], uuid[2], uuid[3],
        uuid[4], uuid[5],
        uuid[6], uuid[7],
        uuid[8], uuid[9],
        uuid[10], uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]
    );
    return std::string(buffer);
}

const char* toString(VkPhysicalDeviceType type) noexcept {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_OTHER: return "Other";
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "Integrated GPU";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "Discrete GPU";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "Virtual GPU";
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU";
        default: return "Unknown";
    }
}

std::string formatQueueFlags(VkQueueFlags flags) {
    std::string out;
    auto append = [&out](const char* label) {
        if (!out.empty()) {
            out += " | ";
        }
        out += label;
    };

    if (flags & VK_QUEUE_GRAPHICS_BIT) append("Graphics");
    if (flags & VK_QUEUE_COMPUTE_BIT) append("Compute");
    if (flags & VK_QUEUE_TRANSFER_BIT) append("Transfer");
    if (flags & VK_QUEUE_SPARSE_BINDING_BIT) append("SparseBinding");
    if (flags & VK_QUEUE_PROTECTED_BIT) append("Protected");

    if (out.empty()) {
        out = "None";
    }
    return out;
}

std::optional<VulkanPhysicalDevices> VulkanPhysicalDevices::enumerate(
    VkInstance instance,
    std::string& error,
    std::vector<std::string>& warnings
) {
    if (instance == VK_NULL_HANDLE) {
        error = "Cannot enumerate physical devices with a null VkInstance.";
        return std::nullopt;
    }

    std::vector<VkPhysicalDevice> handles;
    if (!enumerateDeviceHandles(instance, handles, error)) {
        return std::nullopt;
    }

    if (handles.empty()) {
        warnings.emplace_back("No Vulkan physical devices were found.");
        return VulkanPhysicalDevices({});
    }

    std::vector<PhysicalDeviceInfo> devices;
    devices.reserve(handles.size());

    for (VkPhysicalDevice handle : handles) {
        VkPhysicalDeviceIDProperties idProps{};
        idProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;

        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &idProps;

        vkGetPhysicalDeviceProperties2(handle, &props2);

        PhysicalDeviceInfo info;
        info.handle = handle;
        info.device_name = props2.properties.deviceName;
        info.vendor_id = props2.properties.vendorID;
        info.device_id = props2.properties.deviceID;
        info.device_type = props2.properties.deviceType;
        info.api_version = props2.properties.apiVersion;
        info.driver_version = props2.properties.driverVersion;

        std::copy_n(idProps.deviceUUID, VK_UUID_SIZE, info.device_uuid.begin());
        std::copy_n(idProps.driverUUID, VK_UUID_SIZE, info.driver_uuid.begin());
        info.device_uuid_str = formatUuid(info.device_uuid);
        info.driver_uuid_str = formatUuid(info.driver_uuid);
        info.has_valid_device_uuid = !isZeroUuid(info.device_uuid);

        if (info.api_version >= VK_API_VERSION_1_3) {
            VkPhysicalDeviceVulkan13Features vulkan13Features{};
            vulkan13Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

            VkPhysicalDeviceFeatures2 features2{};
            features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            features2.pNext = &vulkan13Features;

            vkGetPhysicalDeviceFeatures2(handle, &features2);
            info.supports_dynamic_rendering = (vulkan13Features.dynamicRendering == VK_TRUE);
        }

        std::string extError;
        if (!checkDeviceSwapchainExtension(
                handle,
                info.swapchain_extension_support,
                info.swapchain_extension_query_result,
                extError)) {
            warnings.emplace_back(
                "Failed to query device extensions for '" + info.device_name +
                "': " + extError
            );
        }

        std::uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(handle, &queueFamilyCount, nullptr);

        std::vector<VkQueueFamilyProperties> rawFamilies(queueFamilyCount);
        if (queueFamilyCount > 0) {
            vkGetPhysicalDeviceQueueFamilyProperties(
                handle, &queueFamilyCount, rawFamilies.data()
            );
            rawFamilies.resize(queueFamilyCount);
        }

        info.queue_families.reserve(rawFamilies.size());
        for (std::uint32_t qfIndex = 0; qfIndex < rawFamilies.size(); ++qfIndex) {
            const VkQueueFamilyProperties& raw = rawFamilies[qfIndex];
            QueueFamilyInfo qf;
            qf.index = qfIndex;
            qf.queue_count = raw.queueCount;
            qf.flags = raw.queueFlags;
            qf.timestamp_valid_bits = raw.timestampValidBits;
            qf.min_image_transfer_granularity = raw.minImageTransferGranularity;
            qf.supports_graphics = (raw.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
            qf.supports_compute = (raw.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
            qf.supports_transfer = hasTransferCapability(raw.queueFlags);
            info.queue_families.push_back(qf);
        }

        devices.push_back(std::move(info));
    }

    return VulkanPhysicalDevices(std::move(devices));
}

VulkanPhysicalDevices::VulkanPhysicalDevices(
    std::vector<PhysicalDeviceInfo> devices
) noexcept
    : devices_(std::move(devices)) {}

const std::vector<PhysicalDeviceInfo>& VulkanPhysicalDevices::devices() const noexcept {
    return devices_;
}

bool VulkanPhysicalDevices::empty() const noexcept {
    return devices_.empty();
}

std::size_t VulkanPhysicalDevices::size() const noexcept {
    return devices_.size();
}

} // namespace offroad::renderer
