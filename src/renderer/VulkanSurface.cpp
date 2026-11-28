#include "renderer/VulkanSurface.hpp"

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace offroad::renderer {

namespace {

constexpr int kMaxEnumerationAttempts = 8;

bool hasEnabledExtension(
    const std::vector<std::string>& enabled,
    const char* name
) noexcept {
    if (!name) return false;
    return std::any_of(
        enabled.begin(),
        enabled.end(),
        [name](const std::string& ext) { return ext == name; }
    );
}

bool querySurfaceFormats(
    VkPhysicalDevice device,
    VkSurfaceKHR surface,
    std::vector<VkSurfaceFormatKHR>& outFormats,
    VkResult& outResult
) {
    for (int attempt = 0; attempt < kMaxEnumerationAttempts; ++attempt) {
        std::uint32_t count = 0;
        VkResult res = vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, nullptr);
        if (res != VK_SUCCESS) {
            outResult = res;
            return false;
        }

        outFormats.resize(count);
        if (count == 0) {
            outResult = VK_SUCCESS;
            return true;
        }

        res = vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, outFormats.data());
        if (res == VK_SUCCESS) {
            outFormats.resize(count);
            outResult = VK_SUCCESS;
            return true;
        }
        if (res != VK_INCOMPLETE) {
            outResult = res;
            return false;
        }
    }

    outResult = VK_INCOMPLETE;
    return false;
}

bool querySurfacePresentModes(
    VkPhysicalDevice device,
    VkSurfaceKHR surface,
    std::vector<VkPresentModeKHR>& outModes,
    VkResult& outResult
) {
    for (int attempt = 0; attempt < kMaxEnumerationAttempts; ++attempt) {
        std::uint32_t count = 0;
        VkResult res = vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, nullptr);
        if (res != VK_SUCCESS) {
            outResult = res;
            return false;
        }

        outModes.resize(count);
        if (count == 0) {
            outResult = VK_SUCCESS;
            return true;
        }

        res = vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, outModes.data());
        if (res == VK_SUCCESS) {
            outModes.resize(count);
            outResult = VK_SUCCESS;
            return true;
        }
        if (res != VK_INCOMPLETE) {
            outResult = res;
            return false;
        }
    }

    outResult = VK_INCOMPLETE;
    return false;
}

} // namespace

std::string formatExtent2D(VkExtent2D extent) {
    return std::to_string(extent.width) + "x" + std::to_string(extent.height);
}

std::string formatCurrentExtent(VkExtent2D extent) {
    if (extent.width == std::numeric_limits<std::uint32_t>::max() &&
        extent.height == std::numeric_limits<std::uint32_t>::max()) {
        return "undefined (0xffffffff)";
    }
    return formatExtent2D(extent);
}

std::string formatMaxImageCount(std::uint32_t maxImageCount) {
    if (maxImageCount == 0) {
        return "unlimited";
    }
    return std::to_string(maxImageCount);
}

std::string formatSurfaceTransform(VkSurfaceTransformFlagBitsKHR transform) {
    switch (transform) {
        case VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR: return "Identity";
        case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR: return "Rotate90";
        case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR: return "Rotate180";
        case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR: return "Rotate270";
        case VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_BIT_KHR: return "HorizontalMirror";
        case VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_90_BIT_KHR: return "HorizontalMirrorRotate90";
        case VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_180_BIT_KHR: return "HorizontalMirrorRotate180";
        case VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_270_BIT_KHR: return "HorizontalMirrorRotate270";
        case VK_SURFACE_TRANSFORM_INHERIT_BIT_KHR: return "Inherit";
        default:
            return "VkSurfaceTransformFlagBitsKHR(" +
                   std::to_string(static_cast<std::uint32_t>(transform)) + ")";
    }
}

std::string formatSurfaceTransforms(VkSurfaceTransformFlagsKHR flags) {
    std::string out;
    auto append = [&out](const char* label) {
        if (!out.empty()) out += " | ";
        out += label;
    };

    if (flags & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) append("Identity");
    if (flags & VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR) append("Rotate90");
    if (flags & VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR) append("Rotate180");
    if (flags & VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR) append("Rotate270");
    if (flags & VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_BIT_KHR) append("HorizontalMirror");
    if (flags & VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_90_BIT_KHR) append("HorizontalMirrorRotate90");
    if (flags & VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_180_BIT_KHR) append("HorizontalMirrorRotate180");
    if (flags & VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_270_BIT_KHR) append("HorizontalMirrorRotate270");
    if (flags & VK_SURFACE_TRANSFORM_INHERIT_BIT_KHR) append("Inherit");

    if (out.empty()) {
        out = "None";
    }
    return out;
}

std::string formatCompositeAlphaFlags(VkCompositeAlphaFlagsKHR flags) {
    std::string out;
    auto append = [&out](const char* label) {
        if (!out.empty()) out += " | ";
        out += label;
    };

    if (flags & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) append("Opaque");
    if (flags & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR) append("PreMultiplied");
    if (flags & VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR) append("PostMultiplied");
    if (flags & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) append("Inherit");

    if (out.empty()) {
        out = "None";
    }
    return out;
}

std::string formatImageUsageFlags(VkImageUsageFlags flags) {
    std::string out;
    auto append = [&out](const char* label) {
        if (!out.empty()) out += " | ";
        out += label;
    };

    if (flags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) append("TransferSrc");
    if (flags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) append("TransferDst");
    if (flags & VK_IMAGE_USAGE_SAMPLED_BIT) append("Sampled");
    if (flags & VK_IMAGE_USAGE_STORAGE_BIT) append("Storage");
    if (flags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) append("ColorAttachment");
    if (flags & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) append("DepthStencilAttachment");
    if (flags & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) append("TransientAttachment");
    if (flags & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) append("InputAttachment");

    if (out.empty()) {
        out = "None";
    }
    return out;
}

std::string formatVkFormat(VkFormat format) {
    switch (format) {
        case VK_FORMAT_UNDEFINED: return "VK_FORMAT_UNDEFINED";
        case VK_FORMAT_R8G8B8A8_UNORM: return "VK_FORMAT_R8G8B8A8_UNORM";
        case VK_FORMAT_R8G8B8A8_SRGB: return "VK_FORMAT_R8G8B8A8_SRGB";
        case VK_FORMAT_B8G8R8A8_UNORM: return "VK_FORMAT_B8G8R8A8_UNORM";
        case VK_FORMAT_B8G8R8A8_SRGB: return "VK_FORMAT_B8G8R8A8_SRGB";
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return "VK_FORMAT_A2R10G10B10_UNORM_PACK32";
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return "VK_FORMAT_A2B10G10R10_UNORM_PACK32";
        case VK_FORMAT_R16G16B16A16_SFLOAT: return "VK_FORMAT_R16G16B16A16_SFLOAT";
        default:
            return "VkFormat(" + std::to_string(static_cast<int>(format)) + ")";
    }
}

std::string formatColorSpace(VkColorSpaceKHR colorSpace) {
    switch (colorSpace) {
        case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR: return "VK_COLOR_SPACE_SRGB_NONLINEAR_KHR";
        case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT: return "VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT";
        case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT: return "VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT";
        case VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT: return "VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT";
        case VK_COLOR_SPACE_BT709_NONLINEAR_EXT: return "VK_COLOR_SPACE_BT709_NONLINEAR_EXT";
        case VK_COLOR_SPACE_HDR10_ST2084_EXT: return "VK_COLOR_SPACE_HDR10_ST2084_EXT";
        case VK_COLOR_SPACE_PASS_THROUGH_EXT: return "VK_COLOR_SPACE_PASS_THROUGH_EXT";
        default:
            return "VkColorSpaceKHR(" + std::to_string(static_cast<int>(colorSpace)) + ")";
    }
}

std::string formatPresentMode(VkPresentModeKHR mode) {
    switch (mode) {
        case VK_PRESENT_MODE_IMMEDIATE_KHR: return "VK_PRESENT_MODE_IMMEDIATE_KHR";
        case VK_PRESENT_MODE_MAILBOX_KHR: return "VK_PRESENT_MODE_MAILBOX_KHR";
        case VK_PRESENT_MODE_FIFO_KHR: return "VK_PRESENT_MODE_FIFO_KHR";
        case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "VK_PRESENT_MODE_FIFO_RELAXED_KHR";
        case VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR: return "VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR";
        case VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR: return "VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR";
        default:
            return "VkPresentModeKHR(" + std::to_string(static_cast<int>(mode)) + ")";
    }
}

std::optional<VulkanSurface> VulkanSurface::create(
    const VulkanInstance& instance,
    SDL_Window* window,
    std::string& error,
    std::vector<std::string>& warnings
) {
    if (instance.handle() == VK_NULL_HANDLE) {
        error = "Cannot create Vulkan surface with a null VkInstance.";
        return std::nullopt;
    }
    if (!window) {
        error = "Cannot create Vulkan surface with a null SDL_Window.";
        return std::nullopt;
    }

    const auto& enabledExtensions = instance.diagnostics().enabled_extensions;
    if (!hasEnabledExtension(enabledExtensions, VK_KHR_SURFACE_EXTENSION_NAME)) {
        error = "Vulkan instance does not have required extension '" +
                std::string(VK_KHR_SURFACE_EXTENSION_NAME) + "' enabled.";
        return std::nullopt;
    }

    Uint32 sdlExtCount = 0;
    char const* const* sdlExtensions = SDL_Vulkan_GetInstanceExtensions(&sdlExtCount);
    if (!sdlExtensions || sdlExtCount == 0) {
        error = std::string("SDL_Vulkan_GetInstanceExtensions failed: ") + SDL_GetError();
        return std::nullopt;
    }

    for (Uint32 i = 0; i < sdlExtCount; ++i) {
        if (!hasEnabledExtension(enabledExtensions, sdlExtensions[i])) {
            error = std::string("Vulkan instance is missing required SDL surface extension '") +
                    sdlExtensions[i] + "'.";
            return std::nullopt;
        }
    }

    VkSurfaceKHR rawSurface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(window, instance.handle(), nullptr, &rawSurface) ||
        rawSurface == VK_NULL_HANDLE) {
        error = std::string("SDL_Vulkan_CreateSurface failed: ") + SDL_GetError();
        return std::nullopt;
    }

    (void)warnings;
    return VulkanSurface(instance.handle(), rawSurface);
}

VulkanSurface::VulkanSurface(VkInstance instance, VkSurfaceKHR surface) noexcept
    : instance_(instance)
    , surface_(surface) {}

VulkanSurface::~VulkanSurface() {
    release();
}

VulkanSurface::VulkanSurface(VulkanSurface&& other) noexcept
    : instance_(std::exchange(other.instance_, VK_NULL_HANDLE))
    , surface_(std::exchange(other.surface_, VK_NULL_HANDLE)) {}

VulkanSurface& VulkanSurface::operator=(VulkanSurface&& other) noexcept {
    if (this != &other) {
        release();
        instance_ = std::exchange(other.instance_, VK_NULL_HANDLE);
        surface_ = std::exchange(other.surface_, VK_NULL_HANDLE);
    }
    return *this;
}

void VulkanSurface::release() noexcept {
    if (instance_ != VK_NULL_HANDLE && surface_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
    }
    surface_ = VK_NULL_HANDLE;
    instance_ = VK_NULL_HANDLE;
}

VkSurfaceKHR VulkanSurface::handle() const noexcept {
    return surface_;
}

std::vector<DeviceSurfaceDiagnostics> VulkanSurface::queryDeviceDiagnostics(
    const VulkanPhysicalDevices& inventory,
    std::vector<std::string>& warnings
) const {
    std::vector<DeviceSurfaceDiagnostics> results;
    if (surface_ == VK_NULL_HANDLE) {
        warnings.emplace_back("Cannot query surface diagnostics with a null VkSurfaceKHR.");
        return results;
    }

    const auto& devices = inventory.devices();
    results.reserve(devices.size());

    for (const auto& dev : devices) {
        DeviceSurfaceDiagnostics diag;
        diag.physical_device = dev.handle;
        diag.device_name = dev.device_name;
        diag.queue_families.reserve(dev.queue_families.size());

        for (const auto& qf : dev.queue_families) {
            QueueFamilyPresentInfo qfInfo;
            qfInfo.queue_family_index = qf.index;
            qfInfo.queue_count = qf.queue_count;
            qfInfo.raw_flags = qf.flags;
            qfInfo.supports_graphics = qf.supports_graphics;
            qfInfo.supports_compute = qf.supports_compute;
            qfInfo.supports_transfer = qf.supports_transfer;

            VkBool32 supported = VK_FALSE;
            const VkResult res = vkGetPhysicalDeviceSurfaceSupportKHR(
                dev.handle, qf.index, surface_, &supported
            );
            qfInfo.query_result = res;
            if (res == VK_SUCCESS) {
                qfInfo.query_succeeded = true;
                qfInfo.supports_present = (supported == VK_TRUE);
                if (qfInfo.supports_present) {
                    diag.any_queue_supports_present = true;
                }
            } else {
                qfInfo.query_succeeded = false;
                diag.any_present_query_failed = true;
                warnings.emplace_back(
                    "vkGetPhysicalDeviceSurfaceSupportKHR failed for '" + dev.device_name +
                    "' queue family " + std::to_string(qf.index) +
                    " (VkResult " + std::to_string(static_cast<int>(res)) + ")."
                );
            }

            diag.queue_families.push_back(qfInfo);
        }

        if (diag.any_queue_supports_present) {
            const VkResult capRes = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
                dev.handle, surface_, &diag.capabilities
            );
            diag.capabilities_result = capRes;
            if (capRes == VK_SUCCESS) {
                diag.capabilities_queried = true;
            } else {
                warnings.emplace_back(
                    "vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed for '" + dev.device_name +
                    "' (VkResult " + std::to_string(static_cast<int>(capRes)) + ")."
                );
            }

            if (querySurfaceFormats(dev.handle, surface_, diag.formats, diag.formats_result)) {
                diag.formats_queried = true;
            } else {
                warnings.emplace_back(
                    "vkGetPhysicalDeviceSurfaceFormatsKHR failed for '" + dev.device_name +
                    "' (VkResult " + std::to_string(static_cast<int>(diag.formats_result)) + ")."
                );
            }

            if (querySurfacePresentModes(
                    dev.handle, surface_, diag.present_modes, diag.present_modes_result)) {
                diag.present_modes_queried = true;
            } else {
                warnings.emplace_back(
                    "vkGetPhysicalDeviceSurfacePresentModesKHR failed for '" + dev.device_name +
                    "' (VkResult " + std::to_string(static_cast<int>(diag.present_modes_result)) + ")."
                );
            }
        }

        results.push_back(std::move(diag));
    }

    return results;
}

} // namespace offroad::renderer
