#include "renderer/VulkanDepthImage.hpp"

#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanSwapchain.hpp"

#include <array>
#include <cstdint>
#include <utility>

namespace offroad::renderer {

namespace {

bool hasRequiredDepthOps(const DepthImageOps& ops) noexcept {
    return ops.get_physical_device_format_properties &&
           ops.get_physical_device_memory_properties &&
           ops.create_image &&
           ops.destroy_image &&
           ops.get_image_memory_requirements &&
           ops.allocate_memory &&
           ops.free_memory &&
           ops.bind_image_memory &&
           ops.create_image_view &&
           ops.destroy_image_view;
}

std::optional<std::uint32_t> findDeviceLocalMemoryType(
    const VkPhysicalDeviceMemoryProperties& props,
    std::uint32_t typeFilter
) noexcept {
    for (std::uint32_t i = 0; i < props.memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        const bool supported = (typeFilter & (1u << i)) != 0;
        const bool deviceLocal =
            (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ==
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if (supported && deviceLocal) {
            return i;
        }
    }
    return std::nullopt;
}

} // namespace

std::optional<VkFormat> selectDepthFormat(
    VkPhysicalDevice physicalDevice,
    DepthImageOps::GetPhysicalDeviceFormatPropertiesFn getFormatProperties
) noexcept {
    if (physicalDevice == VK_NULL_HANDLE || !getFormatProperties) {
        return std::nullopt;
    }

    static constexpr std::array<VkFormat, 4> kCandidates = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D16_UNORM
    };

    for (VkFormat candidate : kCandidates) {
        VkFormatProperties props{};
        getFormatProperties(physicalDevice, candidate, &props);
        if ((props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) ==
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            return candidate;
        }
    }
    return std::nullopt;
}

VkImageAspectFlags depthImageAspectMask(VkFormat format) noexcept {
    switch (format) {
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D16_UNORM:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return 0;
    }
}

std::optional<VulkanDepthImage> VulkanDepthImage::create(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    VkExtent2D extent,
    std::string& error,
    DepthImageOps ops
) {
    if (physicalDevice == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanDepthImage with a null VkPhysicalDevice or VkDevice.";
        return std::nullopt;
    }

    if (extent.width == 0 || extent.height == 0) {
        error = "Cannot create VulkanDepthImage with zero extent.";
        return std::nullopt;
    }

    if (!hasRequiredDepthOps(ops)) {
        error = "Cannot create VulkanDepthImage: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    const auto format = selectDepthFormat(physicalDevice, ops.get_physical_device_format_properties);
    if (!format.has_value()) {
        error = "No supported depth attachment format found on the selected physical device.";
        return std::nullopt;
    }

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = *format;
    imageInfo.extent = VkExtent3D{extent.width, extent.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage rawImage = VK_NULL_HANDLE;
    const VkResult createRes = ops.create_image(device, &imageInfo, nullptr, &rawImage);
    if (createRes != VK_SUCCESS || rawImage == VK_NULL_HANDLE) {
        error = "vkCreateImage failed for depth attachment (VkResult " +
                std::to_string(static_cast<int>(createRes)) + ").";
        return std::nullopt;
    }

    VulkanDepthImage result(device, rawImage, VK_NULL_HANDLE, VK_NULL_HANDLE, *format, extent, ops);

    VkMemoryRequirements memReqs{};
    ops.get_image_memory_requirements(device, rawImage, &memReqs);
    if (memReqs.size == 0) {
        error = "vkGetImageMemoryRequirements returned zero size for depth attachment.";
        return std::nullopt;
    }

    VkPhysicalDeviceMemoryProperties memProps{};
    ops.get_physical_device_memory_properties(physicalDevice, &memProps);
    const auto memTypeIndex = findDeviceLocalMemoryType(memProps, memReqs.memoryTypeBits);
    if (!memTypeIndex.has_value()) {
        error = "Failed to find DEVICE_LOCAL memory type for depth attachment.";
        return std::nullopt;
    }

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReqs.size;
    allocInfo.memoryTypeIndex = *memTypeIndex;

    VkDeviceMemory rawMemory = VK_NULL_HANDLE;
    const VkResult allocRes = ops.allocate_memory(device, &allocInfo, nullptr, &rawMemory);
    if (allocRes != VK_SUCCESS || rawMemory == VK_NULL_HANDLE) {
        error = "vkAllocateMemory failed for depth attachment (VkResult " +
                std::to_string(static_cast<int>(allocRes)) + ").";
        return std::nullopt;
    }
    result.memory_ = rawMemory;

    const VkResult bindRes = ops.bind_image_memory(device, rawImage, rawMemory, 0);
    if (bindRes != VK_SUCCESS) {
        error = "vkBindImageMemory failed for depth attachment (VkResult " +
                std::to_string(static_cast<int>(bindRes)) + ").";
        return std::nullopt;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = rawImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = *format;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    VkImageView rawView = VK_NULL_HANDLE;
    const VkResult viewRes = ops.create_image_view(device, &viewInfo, nullptr, &rawView);
    if (viewRes != VK_SUCCESS || rawView == VK_NULL_HANDLE) {
        error = "vkCreateImageView failed for depth attachment (VkResult " +
                std::to_string(static_cast<int>(viewRes)) + ").";
        return std::nullopt;
    }
    result.image_view_ = rawView;

    error.clear();
    return result;
}

std::optional<VulkanDepthImage> VulkanDepthImage::create(
    const VulkanDevice& device,
    const VulkanSwapchain& swapchain,
    std::string& error
) {
    return create(
        device.physicalDevice(),
        device.handle(),
        swapchain.extent(),
        error
    );
}

VulkanDepthImage::VulkanDepthImage(
    VkDevice device,
    VkImage image,
    VkDeviceMemory memory,
    VkImageView imageView,
    VkFormat format,
    VkExtent2D extent,
    DepthImageOps ops
) noexcept
    : device_(device)
    , image_(image)
    , memory_(memory)
    , image_view_(imageView)
    , format_(format)
    , extent_(extent)
    , ops_(ops) {}

VulkanDepthImage::~VulkanDepthImage() {
    release();
}

VulkanDepthImage::VulkanDepthImage(VulkanDepthImage&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , image_(std::exchange(other.image_, VK_NULL_HANDLE))
    , memory_(std::exchange(other.memory_, VK_NULL_HANDLE))
    , image_view_(std::exchange(other.image_view_, VK_NULL_HANDLE))
    , format_(std::exchange(other.format_, VK_FORMAT_UNDEFINED))
    , extent_(std::exchange(other.extent_, VkExtent2D{0, 0}))
    , ops_(other.ops_) {}

VulkanDepthImage& VulkanDepthImage::operator=(VulkanDepthImage&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        image_ = std::exchange(other.image_, VK_NULL_HANDLE);
        memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
        image_view_ = std::exchange(other.image_view_, VK_NULL_HANDLE);
        format_ = std::exchange(other.format_, VK_FORMAT_UNDEFINED);
        extent_ = std::exchange(other.extent_, VkExtent2D{0, 0});
        ops_ = other.ops_;
    }
    return *this;
}

VkImage VulkanDepthImage::image() const noexcept {
    return image_;
}

VkImageView VulkanDepthImage::imageView() const noexcept {
    return image_view_;
}

VkDeviceMemory VulkanDepthImage::memory() const noexcept {
    return memory_;
}

VkDevice VulkanDepthImage::device() const noexcept {
    return device_;
}

VkFormat VulkanDepthImage::format() const noexcept {
    return format_;
}

VkImageAspectFlags VulkanDepthImage::aspectMask() const noexcept {
    return depthImageAspectMask(format_);
}

VkExtent2D VulkanDepthImage::extent() const noexcept {
    return extent_;
}

void VulkanDepthImage::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (image_view_ != VK_NULL_HANDLE && ops_.destroy_image_view) {
            ops_.destroy_image_view(device_, image_view_, nullptr);
        }
        if (image_ != VK_NULL_HANDLE && ops_.destroy_image) {
            ops_.destroy_image(device_, image_, nullptr);
        }
        if (memory_ != VK_NULL_HANDLE && ops_.free_memory) {
            ops_.free_memory(device_, memory_, nullptr);
        }
    }
    image_view_ = VK_NULL_HANDLE;
    image_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    format_ = VK_FORMAT_UNDEFINED;
    extent_ = VkExtent2D{0, 0};
}

} // namespace offroad::renderer
