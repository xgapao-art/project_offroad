#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

struct SwapchainConfigRequest {
    VkSurfaceCapabilitiesKHR capabilities{};
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR> present_modes;
    std::uint32_t graphics_queue_family = 0;
    std::uint32_t present_queue_family = 0;
    int drawable_width = 0;
    int drawable_height = 0;
    bool vsync = true;
    bool prefer_immediate_present = false;
};

struct SwapchainSettings {
    VkSurfaceFormatKHR surface_format{VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    std::uint32_t image_count = 0;
    VkExtent2D extent{0, 0};
    VkImageUsageFlags image_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkSurfaceTransformFlagBitsKHR pre_transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    VkCompositeAlphaFlagBitsKHR composite_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    VkSharingMode sharing_mode = VK_SHARING_MODE_EXCLUSIVE;
    std::vector<std::uint32_t> queue_family_indices;
    std::uint32_t graphics_queue_family = 0;
    std::uint32_t present_queue_family = 0;
};

[[nodiscard]]
bool selectSwapchainSettings(
    const SwapchainConfigRequest& request,
    SwapchainSettings& outSettings,
    std::string& error,
    std::vector<std::string>& warnings
);

[[nodiscard]]
const char* formatSharingMode(VkSharingMode mode) noexcept;

class VulkanSwapchain {
public:
    [[nodiscard]]
    static std::optional<VulkanSwapchain> create(
        VkDevice device,
        VkSurfaceKHR surface,
        const SwapchainConfigRequest& request,
        std::string& error,
        std::vector<std::string>& warnings
    );

    ~VulkanSwapchain();

    VulkanSwapchain(const VulkanSwapchain&) = delete;
    VulkanSwapchain& operator=(const VulkanSwapchain&) = delete;

    VulkanSwapchain(VulkanSwapchain&& other) noexcept;
    VulkanSwapchain& operator=(VulkanSwapchain&& other) noexcept;

    [[nodiscard]]
    VkSwapchainKHR handle() const noexcept;

    [[nodiscard]]
    const SwapchainSettings& settings() const noexcept;

    [[nodiscard]]
    const std::vector<VkImage>& images() const noexcept;

    [[nodiscard]]
    VkFormat imageFormat() const noexcept;

    [[nodiscard]]
    VkColorSpaceKHR colorSpace() const noexcept;

    [[nodiscard]]
    VkExtent2D extent() const noexcept;

    [[nodiscard]]
    VkPresentModeKHR presentMode() const noexcept;

private:
    VulkanSwapchain(
        VkDevice device,
        VkSwapchainKHR swapchain,
        SwapchainSettings settings
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    SwapchainSettings settings_;
    std::vector<VkImage> images_;
};

} // namespace offroad::renderer
