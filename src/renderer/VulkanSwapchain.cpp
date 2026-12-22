#include "renderer/VulkanSwapchain.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <tuple>
#include <utility>

namespace offroad::renderer {

namespace {

constexpr int kMaxEnumerationAttempts = 8;

bool selectSurfaceFormat(
    const std::vector<VkSurfaceFormatKHR>& formats,
    VkSurfaceFormatKHR& outFormat,
    std::string& error
) {
    if (formats.empty()) {
        error = "No surface formats available for swapchain creation.";
        return false;
    }

    if (formats.size() == 1 && formats[0].format == VK_FORMAT_UNDEFINED) {
        outFormat = {VK_FORMAT_B8G8R8A8_SRGB, formats[0].colorSpace};
        return true;
    }

    constexpr std::array<VkSurfaceFormatKHR, 4> kPreferredOrder{{
        {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}
    }};

    for (const auto& preferred : kPreferredOrder) {
        const auto it = std::find_if(
            formats.begin(),
            formats.end(),
            [&preferred](const VkSurfaceFormatKHR& candidate) {
                return candidate.format == preferred.format &&
                       candidate.colorSpace == preferred.colorSpace;
            }
        );
        if (it != formats.end()) {
            outFormat = *it;
            return true;
        }
    }

    // Deterministic fallback: prefer SRGB_NONLINEAR_KHR with lowest VkFormat, then lowest overall.
    const auto bestIt = std::min_element(
        formats.begin(),
        formats.end(),
        [](const VkSurfaceFormatKHR& a, const VkSurfaceFormatKHR& b) {
            const bool aSrgb = (a.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
            const bool bSrgb = (b.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
            if (aSrgb != bSrgb) {
                return aSrgb;
            }
            return std::tie(a.format, a.colorSpace) < std::tie(b.format, b.colorSpace);
        }
    );

    outFormat = *bestIt;
    return true;
}

bool selectPresentMode(
    const std::vector<VkPresentModeKHR>& modes,
    bool vsync,
    bool preferImmediate,
    VkPresentModeKHR& outMode,
    std::string& error,
    std::vector<std::string>& warnings
) {
    if (modes.empty()) {
        error = "No present modes available for swapchain creation.";
        return false;
    }

    auto hasMode = [&modes](VkPresentModeKHR target) {
        return std::find(modes.begin(), modes.end(), target) != modes.end();
    };

    if (vsync) {
        if (hasMode(VK_PRESENT_MODE_FIFO_RELAXED_KHR)) {
            outMode = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
            return true;
        }
        if (hasMode(VK_PRESENT_MODE_FIFO_KHR)) {
            outMode = VK_PRESENT_MODE_FIFO_KHR;
            return true;
        }
        warnings.emplace_back(
            "Neither FIFO_RELAXED nor FIFO present mode was reported despite Vulkan guarantee; "
            "using fallback present mode."
        );
        outMode = modes[0];
        return true;
    }

    if (preferImmediate) {
        if (hasMode(VK_PRESENT_MODE_IMMEDIATE_KHR)) {
            outMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
            return true;
        }
        if (hasMode(VK_PRESENT_MODE_MAILBOX_KHR)) {
            outMode = VK_PRESENT_MODE_MAILBOX_KHR;
            return true;
        }
        if (hasMode(VK_PRESENT_MODE_FIFO_KHR)) {
            outMode = VK_PRESENT_MODE_FIFO_KHR;
            return true;
        }
    }

    if (hasMode(VK_PRESENT_MODE_MAILBOX_KHR)) {
        outMode = VK_PRESENT_MODE_MAILBOX_KHR;
        return true;
    }
    if (hasMode(VK_PRESENT_MODE_IMMEDIATE_KHR)) {
        outMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
        return true;
    }
    if (hasMode(VK_PRESENT_MODE_FIFO_KHR)) {
        outMode = VK_PRESENT_MODE_FIFO_KHR;
        return true;
    }

    warnings.emplace_back(
        "Neither MAILBOX, IMMEDIATE, nor FIFO present mode was reported; "
        "using first reported present mode."
    );
    outMode = modes[0];
    return true;
}

bool selectImageCount(
    const VkSurfaceCapabilitiesKHR& capabilities,
    std::uint32_t& outCount,
    std::string& error
) {
    if (capabilities.minImageCount == 0) {
        error = "Invalid surface capabilities: minImageCount is 0.";
        return false;
    }
    if (capabilities.maxImageCount != 0 &&
        capabilities.maxImageCount < capabilities.minImageCount) {
        error = "Invalid surface capabilities: maxImageCount is less than minImageCount.";
        return false;
    }

    std::uint32_t desired = capabilities.minImageCount;
    if (desired < std::numeric_limits<std::uint32_t>::max()) {
        desired += 1;
    }
    if (desired < 3u) {
        desired = 3u;
    }

    if (capabilities.maxImageCount != 0 && desired > capabilities.maxImageCount) {
        desired = capabilities.maxImageCount;
    }

    outCount = desired;
    return true;
}

bool selectExtent(
    const VkSurfaceCapabilitiesKHR& capabilities,
    int drawableWidth,
    int drawableHeight,
    VkExtent2D& outExtent,
    std::string& error
) {
    constexpr std::uint32_t kSentinel = std::numeric_limits<std::uint32_t>::max();

    if (capabilities.currentExtent.width != kSentinel &&
        capabilities.currentExtent.height != kSentinel) {
        if (capabilities.currentExtent.width == 0 || capabilities.currentExtent.height == 0) {
            error = "Cannot create swapchain with zero-sized surface extent (window may be minimized).";
            return false;
        }
        outExtent = capabilities.currentExtent;
        return true;
    }

    if (drawableWidth <= 0 || drawableHeight <= 0) {
        error = "Cannot create swapchain with zero-sized drawable dimensions (window may be minimized).";
        return false;
    }

    if (capabilities.minImageExtent.width > capabilities.maxImageExtent.width ||
        capabilities.minImageExtent.height > capabilities.maxImageExtent.height) {
        error = "Invalid surface capabilities: minImageExtent exceeds maxImageExtent.";
        return false;
    }

    const std::uint32_t requestedW = static_cast<std::uint32_t>(drawableWidth);
    const std::uint32_t requestedH = static_cast<std::uint32_t>(drawableHeight);

    outExtent.width = std::clamp(
        requestedW, capabilities.minImageExtent.width, capabilities.maxImageExtent.width
    );
    outExtent.height = std::clamp(
        requestedH, capabilities.minImageExtent.height, capabilities.maxImageExtent.height
    );

    if (outExtent.width == 0 || outExtent.height == 0) {
        error = "Clamped swapchain extent has zero width or height.";
        return false;
    }

    return true;
}

bool selectCompositeAlpha(
    VkCompositeAlphaFlagsKHR supported,
    VkCompositeAlphaFlagBitsKHR& outAlpha,
    std::string& error
) {
    constexpr std::array<VkCompositeAlphaFlagBitsKHR, 4> kOrder{{
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
    }};

    for (VkCompositeAlphaFlagBitsKHR candidate : kOrder) {
        if ((supported & candidate) != 0) {
            outAlpha = candidate;
            return true;
        }
    }

    error = "No supported composite alpha mode is available for the surface.";
    return false;
}

bool retrieveSwapchainImages(
    VkDevice device,
    VkSwapchainKHR swapchain,
    std::vector<VkImage>& outImages,
    std::string& error
) {
    for (int attempt = 0; attempt < kMaxEnumerationAttempts; ++attempt) {
        std::uint32_t count = 0;
        VkResult res = vkGetSwapchainImagesKHR(device, swapchain, &count, nullptr);
        if (res != VK_SUCCESS) {
            error = "vkGetSwapchainImagesKHR(count) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }

        if (count == 0) {
            error = "vkGetSwapchainImagesKHR returned 0 swapchain images.";
            return false;
        }

        outImages.resize(count);
        res = vkGetSwapchainImagesKHR(device, swapchain, &count, outImages.data());
        if (res == VK_SUCCESS) {
            outImages.resize(count);
            if (outImages.empty()) {
                error = "vkGetSwapchainImagesKHR returned an empty image list.";
                return false;
            }
            return true;
        }
        if (res != VK_INCOMPLETE) {
            error = "vkGetSwapchainImagesKHR(list) failed (VkResult " +
                    std::to_string(static_cast<int>(res)) + ").";
            return false;
        }
    }

    error = "vkGetSwapchainImagesKHR repeatedly returned VK_INCOMPLETE.";
    return false;
}

} // namespace

const char* formatSharingMode(VkSharingMode mode) noexcept {
    switch (mode) {
        case VK_SHARING_MODE_EXCLUSIVE: return "EXCLUSIVE";
        case VK_SHARING_MODE_CONCURRENT: return "CONCURRENT";
        default: return "UNKNOWN";
    }
}

bool selectSwapchainSettings(
    const SwapchainConfigRequest& request,
    SwapchainSettings& outSettings,
    std::string& error,
    std::vector<std::string>& warnings
) {
    if ((request.capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) {
        error = "Surface does not support VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT.";
        return false;
    }

    SwapchainSettings settings;
    settings.image_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if ((request.capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0) {
        settings.image_usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    settings.pre_transform = request.capabilities.currentTransform;
    settings.graphics_queue_family = request.graphics_queue_family;
    settings.present_queue_family = request.present_queue_family;

    if (!selectSurfaceFormat(request.formats, settings.surface_format, error)) {
        return false;
    }
    if (!selectPresentMode(request.present_modes, request.vsync, request.prefer_immediate_present, settings.present_mode, error, warnings)) {
        return false;
    }
    if (!selectImageCount(request.capabilities, settings.image_count, error)) {
        return false;
    }
    if (!selectExtent(
            request.capabilities,
            request.drawable_width,
            request.drawable_height,
            settings.extent,
            error)) {
        return false;
    }
    if (!selectCompositeAlpha(
            request.capabilities.supportedCompositeAlpha,
            settings.composite_alpha,
            error)) {
        return false;
    }

    if (request.graphics_queue_family == request.present_queue_family) {
        settings.sharing_mode = VK_SHARING_MODE_EXCLUSIVE;
        settings.queue_family_indices.clear();
    } else {
        settings.sharing_mode = VK_SHARING_MODE_CONCURRENT;
        settings.queue_family_indices = {
            request.graphics_queue_family,
            request.present_queue_family
        };
    }

    outSettings = std::move(settings);
    return true;
}

std::optional<VulkanSwapchain> VulkanSwapchain::create(
    VkDevice device,
    VkSurfaceKHR surface,
    const SwapchainConfigRequest& request,
    std::string& error,
    std::vector<std::string>& warnings
) {
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create swapchain with a null VkDevice.";
        return std::nullopt;
    }
    if (surface == VK_NULL_HANDLE) {
        error = "Cannot create swapchain with a null VkSurfaceKHR.";
        return std::nullopt;
    }

    SwapchainSettings settings;
    if (!selectSwapchainSettings(request, settings, error, warnings)) {
        return std::nullopt;
    }

    VkSwapchainCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    createInfo.surface = surface;
    createInfo.minImageCount = settings.image_count;
    createInfo.imageFormat = settings.surface_format.format;
    createInfo.imageColorSpace = settings.surface_format.colorSpace;
    createInfo.imageExtent = settings.extent;
    createInfo.imageArrayLayers = 1;
    createInfo.imageUsage = settings.image_usage;
    createInfo.imageSharingMode = settings.sharing_mode;
    if (settings.sharing_mode == VK_SHARING_MODE_CONCURRENT) {
        createInfo.queueFamilyIndexCount =
            static_cast<std::uint32_t>(settings.queue_family_indices.size());
        createInfo.pQueueFamilyIndices = settings.queue_family_indices.data();
    }
    createInfo.preTransform = settings.pre_transform;
    createInfo.compositeAlpha = settings.composite_alpha;
    createInfo.presentMode = settings.present_mode;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = VK_NULL_HANDLE;

    VkSwapchainKHR rawSwapchain = VK_NULL_HANDLE;
    const VkResult res = vkCreateSwapchainKHR(device, &createInfo, nullptr, &rawSwapchain);
    if (res != VK_SUCCESS || rawSwapchain == VK_NULL_HANDLE) {
        error = "vkCreateSwapchainKHR failed (VkResult " +
                std::to_string(static_cast<int>(res)) + ").";
        return std::nullopt;
    }

    VulkanSwapchain swapchain(device, rawSwapchain, std::move(settings));
    if (!retrieveSwapchainImages(device, rawSwapchain, swapchain.images_, error)) {
        return std::nullopt;
    }

    return swapchain;
}

VulkanSwapchain::VulkanSwapchain(
    VkDevice device,
    VkSwapchainKHR swapchain,
    SwapchainSettings settings
) noexcept
    : device_(device)
    , swapchain_(swapchain)
    , settings_(std::move(settings)) {}

VulkanSwapchain::~VulkanSwapchain() {
    release();
}

VulkanSwapchain::VulkanSwapchain(VulkanSwapchain&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , swapchain_(std::exchange(other.swapchain_, VK_NULL_HANDLE))
    , settings_(std::move(other.settings_))
    , images_(std::move(other.images_)) {}

VulkanSwapchain& VulkanSwapchain::operator=(VulkanSwapchain&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        swapchain_ = std::exchange(other.swapchain_, VK_NULL_HANDLE);
        settings_ = std::move(other.settings_);
        images_ = std::move(other.images_);
    }
    return *this;
}

void VulkanSwapchain::release() noexcept {
    if (device_ != VK_NULL_HANDLE && swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    }
    swapchain_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    images_.clear();
}

VkSwapchainKHR VulkanSwapchain::handle() const noexcept {
    return swapchain_;
}

const SwapchainSettings& VulkanSwapchain::settings() const noexcept {
    return settings_;
}

const std::vector<VkImage>& VulkanSwapchain::images() const noexcept {
    return images_;
}

VkFormat VulkanSwapchain::imageFormat() const noexcept {
    return settings_.surface_format.format;
}

VkColorSpaceKHR VulkanSwapchain::colorSpace() const noexcept {
    return settings_.surface_format.colorSpace;
}

VkExtent2D VulkanSwapchain::extent() const noexcept {
    return settings_.extent;
}

VkPresentModeKHR VulkanSwapchain::presentMode() const noexcept {
    return settings_.present_mode;
}

} // namespace offroad::renderer
