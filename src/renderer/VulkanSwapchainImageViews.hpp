#pragma once

#include "renderer/VulkanSwapchain.hpp"

#include <vulkan/vulkan.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace offroad::renderer {

[[nodiscard]]
VkImageViewCreateInfo makeSwapchainImageViewCreateInfo(
    VkImage image,
    VkFormat format
) noexcept;

struct ImageViewOps {
    using CreateFn = VkResult (*)(
        VkDevice,
        const VkImageViewCreateInfo*,
        const VkAllocationCallbacks*,
        VkImageView*
    );
    using DestroyFn = void (*)(
        VkDevice,
        VkImageView,
        const VkAllocationCallbacks*
    );

    CreateFn create = vkCreateImageView;
    DestroyFn destroy = vkDestroyImageView;
};

class VulkanSwapchainImageViews {
public:
    [[nodiscard]]
    static std::optional<VulkanSwapchainImageViews> create(
        VkDevice device,
        const VulkanSwapchain& swapchain,
        std::string& error
    );

    [[nodiscard]]
    static std::optional<VulkanSwapchainImageViews> create(
        VkDevice device,
        const std::vector<VkImage>& images,
        VkFormat format,
        std::string& error,
        ImageViewOps ops = {}
    );

    ~VulkanSwapchainImageViews();

    VulkanSwapchainImageViews(const VulkanSwapchainImageViews&) = delete;
    VulkanSwapchainImageViews& operator=(const VulkanSwapchainImageViews&) = delete;

    VulkanSwapchainImageViews(VulkanSwapchainImageViews&& other) noexcept;
    VulkanSwapchainImageViews& operator=(VulkanSwapchainImageViews&& other) noexcept;

    [[nodiscard]]
    const std::vector<VkImageView>& views() const noexcept;

    [[nodiscard]]
    std::size_t count() const noexcept;

    [[nodiscard]]
    bool empty() const noexcept;

    [[nodiscard]]
    VkFormat format() const noexcept;

private:
    VulkanSwapchainImageViews(
        VkDevice device,
        VkFormat format,
        ImageViewOps ops
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    ImageViewOps ops_{};
    std::vector<VkImageView> views_;
};

} // namespace offroad::renderer
