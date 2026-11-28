#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

struct QueueFamilyInfo {
    std::uint32_t index = 0;
    std::uint32_t queue_count = 0;
    VkQueueFlags flags = 0;
    std::uint32_t timestamp_valid_bits = 0;
    VkExtent3D min_image_transfer_granularity{0, 0, 0};
    bool supports_graphics = false;
    bool supports_compute = false;
    bool supports_transfer = false;
};

enum class DeviceExtensionSupport {
    Unknown,
    Unsupported,
    Supported
};

struct PhysicalDeviceInfo {
    VkPhysicalDevice handle = VK_NULL_HANDLE;
    std::string device_name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    std::uint32_t api_version = 0;
    std::uint32_t driver_version = 0;
    std::array<std::uint8_t, VK_UUID_SIZE> device_uuid{};
    std::array<std::uint8_t, VK_UUID_SIZE> driver_uuid{};
    std::string device_uuid_str;
    std::string driver_uuid_str;
    bool has_valid_device_uuid = false;
    DeviceExtensionSupport swapchain_extension_support = DeviceExtensionSupport::Unknown;
    VkResult swapchain_extension_query_result = VK_SUCCESS;
    bool supports_dynamic_rendering = false;
    std::vector<QueueFamilyInfo> queue_families;
};

[[nodiscard]]
bool isZeroUuid(const std::array<std::uint8_t, VK_UUID_SIZE>& uuid) noexcept;

[[nodiscard]]
bool hasTransferCapability(VkQueueFlags flags) noexcept;

[[nodiscard]]
std::string formatUuid(const std::array<std::uint8_t, VK_UUID_SIZE>& uuid);

[[nodiscard]]
const char* toString(VkPhysicalDeviceType type) noexcept;

[[nodiscard]]
std::string formatQueueFlags(VkQueueFlags flags);

class VulkanPhysicalDevices {
public:
    [[nodiscard]]
    static std::optional<VulkanPhysicalDevices> enumerate(
        VkInstance instance,
        std::string& error,
        std::vector<std::string>& warnings
    );

    [[nodiscard]]
    const std::vector<PhysicalDeviceInfo>& devices() const noexcept;

    [[nodiscard]]
    bool empty() const noexcept;

    [[nodiscard]]
    std::size_t size() const noexcept;

private:
    explicit VulkanPhysicalDevices(std::vector<PhysicalDeviceInfo> devices) noexcept;

    std::vector<PhysicalDeviceInfo> devices_;
};

} // namespace offroad::renderer
