#pragma once

#include "renderer/VulkanInstance.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

struct SDL_Window;

namespace offroad::renderer {

struct QueueFamilyPresentInfo {
    std::uint32_t queue_family_index = 0;
    std::uint32_t queue_count = 0;
    VkQueueFlags raw_flags = 0;
    bool supports_graphics = false;
    bool supports_compute = false;
    bool supports_transfer = false;
    bool query_succeeded = false;
    bool supports_present = false;
    VkResult query_result = VK_SUCCESS;
};

struct DeviceSurfaceDiagnostics {
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    std::string device_name;
    std::vector<QueueFamilyPresentInfo> queue_families;
    bool any_queue_supports_present = false;
    bool any_present_query_failed = false;

    bool capabilities_queried = false;
    VkResult capabilities_result = VK_SUCCESS;
    VkSurfaceCapabilitiesKHR capabilities{};

    bool formats_queried = false;
    VkResult formats_result = VK_SUCCESS;
    std::vector<VkSurfaceFormatKHR> formats;

    bool present_modes_queried = false;
    VkResult present_modes_result = VK_SUCCESS;
    std::vector<VkPresentModeKHR> present_modes;
};

[[nodiscard]]
std::string formatExtent2D(VkExtent2D extent);

[[nodiscard]]
std::string formatCurrentExtent(VkExtent2D extent);

[[nodiscard]]
std::string formatMaxImageCount(std::uint32_t maxImageCount);

[[nodiscard]]
std::string formatSurfaceTransform(VkSurfaceTransformFlagBitsKHR transform);

[[nodiscard]]
std::string formatSurfaceTransforms(VkSurfaceTransformFlagsKHR flags);

[[nodiscard]]
std::string formatCompositeAlphaFlags(VkCompositeAlphaFlagsKHR flags);

[[nodiscard]]
std::string formatImageUsageFlags(VkImageUsageFlags flags);

[[nodiscard]]
std::string formatVkFormat(VkFormat format);

[[nodiscard]]
std::string formatColorSpace(VkColorSpaceKHR colorSpace);

[[nodiscard]]
std::string formatPresentMode(VkPresentModeKHR mode);

class VulkanSurface {
public:
    [[nodiscard]]
    static std::optional<VulkanSurface> create(
        const VulkanInstance& instance,
        SDL_Window* window,
        std::string& error,
        std::vector<std::string>& warnings
    );

    ~VulkanSurface();

    VulkanSurface(const VulkanSurface&) = delete;
    VulkanSurface& operator=(const VulkanSurface&) = delete;

    VulkanSurface(VulkanSurface&& other) noexcept;
    VulkanSurface& operator=(VulkanSurface&& other) noexcept;

    [[nodiscard]]
    VkSurfaceKHR handle() const noexcept;

    [[nodiscard]]
    std::vector<DeviceSurfaceDiagnostics> queryDeviceDiagnostics(
        const VulkanPhysicalDevices& inventory,
        std::vector<std::string>& warnings
    ) const;

private:
    VulkanSurface(VkInstance instance, VkSurfaceKHR surface) noexcept;

    void release() noexcept;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
};

} // namespace offroad::renderer
