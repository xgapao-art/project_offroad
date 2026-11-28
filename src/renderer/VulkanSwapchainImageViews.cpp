#include "renderer/VulkanSwapchainImageViews.hpp"

#include <utility>

namespace offroad::renderer {

VkImageViewCreateInfo makeSwapchainImageViewCreateInfo(
    VkImage image,
    VkFormat format
) noexcept {
    VkImageViewCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.image = image;
    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    info.format = format;
    info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    info.subresourceRange.baseMipLevel = 0;
    info.subresourceRange.levelCount = 1;
    info.subresourceRange.baseArrayLayer = 0;
    info.subresourceRange.layerCount = 1;
    return info;
}

std::optional<VulkanSwapchainImageViews> VulkanSwapchainImageViews::create(
    VkDevice device,
    const VulkanSwapchain& swapchain,
    std::string& error
) {
    if (swapchain.handle() == VK_NULL_HANDLE) {
        error = "Cannot create swapchain image views for a null VkSwapchainKHR.";
        return std::nullopt;
    }

    return create(device, swapchain.images(), swapchain.imageFormat(), error);
}

std::optional<VulkanSwapchainImageViews> VulkanSwapchainImageViews::create(
    VkDevice device,
    const std::vector<VkImage>& images,
    VkFormat format,
    std::string& error,
    ImageViewOps ops
) {
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create swapchain image views with a null VkDevice.";
        return std::nullopt;
    }

    if (images.empty()) {
        error = "Cannot create swapchain image views: swapchain has no images.";
        return std::nullopt;
    }

    if (format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create swapchain image views with VK_FORMAT_UNDEFINED.";
        return std::nullopt;
    }

    if (!ops.create || !ops.destroy) {
        error = "Cannot create swapchain image views: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    for (std::size_t i = 0; i < images.size(); ++i) {
        if (images[i] == VK_NULL_HANDLE) {
            error = "Cannot create swapchain image view: swapchain image at index " +
                    std::to_string(i) + " is VK_NULL_HANDLE.";
            return std::nullopt;
        }
    }

    VulkanSwapchainImageViews result(device, format, ops);
    result.views_.reserve(images.size());

    for (std::size_t i = 0; i < images.size(); ++i) {
        const VkImageViewCreateInfo createInfo =
            makeSwapchainImageViewCreateInfo(images[i], format);

        VkImageView rawView = VK_NULL_HANDLE;
        const VkResult res = ops.create(device, &createInfo, nullptr, &rawView);
        if (res != VK_SUCCESS || rawView == VK_NULL_HANDLE) {
            error = "vkCreateImageView failed for swapchain image " +
                    std::to_string(i) + " (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return std::nullopt;
        }

        result.views_.push_back(rawView);
    }

    return result;
}

VulkanSwapchainImageViews::VulkanSwapchainImageViews(
    VkDevice device,
    VkFormat format,
    ImageViewOps ops
) noexcept
    : device_(device)
    , format_(format)
    , ops_(ops) {}

VulkanSwapchainImageViews::~VulkanSwapchainImageViews() {
    release();
}

VulkanSwapchainImageViews::VulkanSwapchainImageViews(
    VulkanSwapchainImageViews&& other
) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , format_(std::exchange(other.format_, VK_FORMAT_UNDEFINED))
    , ops_(other.ops_)
    , views_(std::move(other.views_)) {}

VulkanSwapchainImageViews& VulkanSwapchainImageViews::operator=(
    VulkanSwapchainImageViews&& other
) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        format_ = std::exchange(other.format_, VK_FORMAT_UNDEFINED);
        ops_ = other.ops_;
        views_ = std::move(other.views_);
    }
    return *this;
}

void VulkanSwapchainImageViews::release() noexcept {
    if (device_ != VK_NULL_HANDLE && ops_.destroy) {
        for (VkImageView view : views_) {
            if (view != VK_NULL_HANDLE) {
                ops_.destroy(device_, view, nullptr);
            }
        }
    }
    views_.clear();
    device_ = VK_NULL_HANDLE;
    format_ = VK_FORMAT_UNDEFINED;
}

const std::vector<VkImageView>& VulkanSwapchainImageViews::views() const noexcept {
    return views_;
}

std::size_t VulkanSwapchainImageViews::count() const noexcept {
    return views_.size();
}

bool VulkanSwapchainImageViews::empty() const noexcept {
    return views_.empty();
}

VkFormat VulkanSwapchainImageViews::format() const noexcept {
    return format_;
}

} // namespace offroad::renderer
