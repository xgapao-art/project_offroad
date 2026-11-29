#include "renderer/VulkanShadowMap.hpp"

#include "renderer/VulkanDevice.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace offroad::renderer {
namespace {

bool hasRequiredShadowMapOps(const ShadowMapOps& ops) noexcept {
    const auto& d = ops.depth_ops;
    return d.get_physical_device_format_properties &&
           d.get_physical_device_memory_properties &&
           d.create_image &&
           d.destroy_image &&
           d.get_image_memory_requirements &&
           d.allocate_memory &&
           d.free_memory &&
           d.bind_image_memory &&
           d.create_image_view &&
           d.destroy_image_view &&
           ops.get_physical_device_properties &&
           ops.create_sampler &&
           ops.destroy_sampler;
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

std::optional<ShadowDepthFormatSelection> selectShadowDepthFormat(
    VkPhysicalDevice physicalDevice,
    DepthImageOps::GetPhysicalDeviceFormatPropertiesFn getFormatProperties
) noexcept {
    if (physicalDevice == VK_NULL_HANDLE || !getFormatProperties) {
        return std::nullopt;
    }

    static constexpr std::array<VkFormat, 4> kCandidates = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D16_UNORM,
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT
    };

    constexpr VkFormatFeatureFlags kRequiredFeatures =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;

    for (VkFormat candidate : kCandidates) {
        VkFormatProperties props{};
        getFormatProperties(physicalDevice, candidate, &props);
        if ((props.optimalTilingFeatures & kRequiredFeatures) == kRequiredFeatures) {
            const bool linearSupported =
                (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ==
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            return ShadowDepthFormatSelection{candidate, linearSupported};
        }
    }

    return std::nullopt;
}

std::optional<VulkanShadowMap> VulkanShadowMap::create(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    std::uint32_t resolution,
    std::string& error,
    ShadowMapOps ops
) {
    error.clear();

    if (physicalDevice == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanShadowMap: physicalDevice or device handle is null.";
        return std::nullopt;
    }

    if (resolution == 0) {
        error = "Cannot create VulkanShadowMap: resolution must be > 0.";
        return std::nullopt;
    }

    if (!hasRequiredShadowMapOps(ops)) {
        error = "Cannot create VulkanShadowMap: required Vulkan function pointer is null.";
        return std::nullopt;
    }

    VkPhysicalDeviceProperties devProps{};
    ops.get_physical_device_properties(physicalDevice, &devProps);
    const std::uint32_t maxDim = devProps.limits.maxImageDimension2D;
    const std::uint32_t clampedResolution = (maxDim > 0) ? std::min(resolution, maxDim) : resolution;

    const auto formatSel = selectShadowDepthFormat(
        physicalDevice,
        ops.depth_ops.get_physical_device_format_properties
    );
    if (!formatSel) {
        error = "Failed to find a supported depth+sampled format for shadow map.";
        return std::nullopt;
    }

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = formatSel->format;
    imageInfo.extent = VkExtent3D{clampedResolution, clampedResolution, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage rawImage = VK_NULL_HANDLE;
    const VkResult imgRes = ops.depth_ops.create_image(device, &imageInfo, nullptr, &rawImage);
    if (imgRes != VK_SUCCESS || rawImage == VK_NULL_HANDLE) {
        error = "vkCreateImage failed for shadow map (VkResult " +
                std::to_string(static_cast<int>(imgRes)) + ").";
        return std::nullopt;
    }

    VulkanShadowMap result(
        device,
        rawImage,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        formatSel->format,
        VkExtent2D{clampedResolution, clampedResolution},
        0,
        formatSel->supports_linear_filtering,
        ops
    );

    VkMemoryRequirements memReqs{};
    ops.depth_ops.get_image_memory_requirements(device, rawImage, &memReqs);

    VkPhysicalDeviceMemoryProperties memProps{};
    ops.depth_ops.get_physical_device_memory_properties(physicalDevice, &memProps);

    const auto memTypeIndex = findDeviceLocalMemoryType(memProps, memReqs.memoryTypeBits);
    if (!memTypeIndex) {
        error = "Failed to find device-local memory type for shadow map.";
        return std::nullopt;
    }

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReqs.size;
    allocInfo.memoryTypeIndex = *memTypeIndex;

    VkDeviceMemory rawMemory = VK_NULL_HANDLE;
    const VkResult allocRes = ops.depth_ops.allocate_memory(device, &allocInfo, nullptr, &rawMemory);
    if (allocRes != VK_SUCCESS || rawMemory == VK_NULL_HANDLE) {
        error = "vkAllocateMemory failed for shadow map (VkResult " +
                std::to_string(static_cast<int>(allocRes)) + ").";
        return std::nullopt;
    }
    result.memory_ = rawMemory;
    result.memory_size_ = memReqs.size;

    const VkResult bindRes = ops.depth_ops.bind_image_memory(device, rawImage, rawMemory, 0);
    if (bindRes != VK_SUCCESS) {
        error = "vkBindImageMemory failed for shadow map (VkResult " +
                std::to_string(static_cast<int>(bindRes)) + ").";
        return std::nullopt;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = rawImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = formatSel->format;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    VkImageView rawView = VK_NULL_HANDLE;
    const VkResult viewRes = ops.depth_ops.create_image_view(device, &viewInfo, nullptr, &rawView);
    if (viewRes != VK_SUCCESS || rawView == VK_NULL_HANDLE) {
        error = "vkCreateImageView failed for shadow map (VkResult " +
                std::to_string(static_cast<int>(viewRes)) + ").";
        return std::nullopt;
    }
    result.image_view_ = rawView;

    const VkFilter filter = formatSel->supports_linear_filtering
        ? VK_FILTER_LINEAR
        : VK_FILTER_NEAREST;

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = filter;
    samplerInfo.minFilter = filter;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;

    VkSampler rawSampler = VK_NULL_HANDLE;
    const VkResult sampRes = ops.create_sampler(device, &samplerInfo, nullptr, &rawSampler);
    if (sampRes != VK_SUCCESS || rawSampler == VK_NULL_HANDLE) {
        error = "vkCreateSampler failed for shadow map (VkResult " +
                std::to_string(static_cast<int>(sampRes)) + ").";
        return std::nullopt;
    }
    result.sampler_ = rawSampler;

    return result;
}

std::optional<VulkanShadowMap> VulkanShadowMap::create(
    const VulkanDevice& device,
    std::uint32_t resolution,
    std::string& error
) {
    return create(device.physicalDevice(), device.handle(), resolution, error);
}

VulkanShadowMap::VulkanShadowMap(
    VkDevice device,
    VkImage image,
    VkDeviceMemory memory,
    VkImageView imageView,
    VkSampler sampler,
    VkFormat format,
    VkExtent2D extent,
    VkDeviceSize memorySize,
    bool linearFiltering,
    ShadowMapOps ops
) noexcept
    : device_(device)
    , image_(image)
    , memory_(memory)
    , image_view_(imageView)
    , sampler_(sampler)
    , format_(format)
    , extent_(extent)
    , memory_size_(memorySize)
    , linear_filtering_(linearFiltering)
    , ops_(ops) {}

VulkanShadowMap::~VulkanShadowMap() {
    release();
}

VulkanShadowMap::VulkanShadowMap(VulkanShadowMap&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , image_(std::exchange(other.image_, VK_NULL_HANDLE))
    , memory_(std::exchange(other.memory_, VK_NULL_HANDLE))
    , image_view_(std::exchange(other.image_view_, VK_NULL_HANDLE))
    , sampler_(std::exchange(other.sampler_, VK_NULL_HANDLE))
    , format_(std::exchange(other.format_, VK_FORMAT_UNDEFINED))
    , extent_(std::exchange(other.extent_, VkExtent2D{}))
    , memory_size_(std::exchange(other.memory_size_, 0))
    , linear_filtering_(std::exchange(other.linear_filtering_, false))
    , ops_(other.ops_) {}

VulkanShadowMap& VulkanShadowMap::operator=(VulkanShadowMap&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        image_ = std::exchange(other.image_, VK_NULL_HANDLE);
        memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
        image_view_ = std::exchange(other.image_view_, VK_NULL_HANDLE);
        sampler_ = std::exchange(other.sampler_, VK_NULL_HANDLE);
        format_ = std::exchange(other.format_, VK_FORMAT_UNDEFINED);
        extent_ = std::exchange(other.extent_, VkExtent2D{});
        memory_size_ = std::exchange(other.memory_size_, 0);
        linear_filtering_ = std::exchange(other.linear_filtering_, false);
        ops_ = other.ops_;
    }
    return *this;
}

VkImage VulkanShadowMap::image() const noexcept {
    return image_;
}

VkImageView VulkanShadowMap::imageView() const noexcept {
    return image_view_;
}

VkSampler VulkanShadowMap::sampler() const noexcept {
    return sampler_;
}

VkFormat VulkanShadowMap::format() const noexcept {
    return format_;
}

VkExtent2D VulkanShadowMap::extent() const noexcept {
    return extent_;
}

VkDeviceSize VulkanShadowMap::memorySize() const noexcept {
    return memory_size_;
}

bool VulkanShadowMap::supportsLinearFiltering() const noexcept {
    return linear_filtering_;
}

void VulkanShadowMap::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (sampler_ != VK_NULL_HANDLE && ops_.destroy_sampler) {
            ops_.destroy_sampler(device_, sampler_, nullptr);
        }
        if (image_view_ != VK_NULL_HANDLE && ops_.depth_ops.destroy_image_view) {
            ops_.depth_ops.destroy_image_view(device_, image_view_, nullptr);
        }
        if (image_ != VK_NULL_HANDLE && ops_.depth_ops.destroy_image) {
            ops_.depth_ops.destroy_image(device_, image_, nullptr);
        }
        if (memory_ != VK_NULL_HANDLE && ops_.depth_ops.free_memory) {
            ops_.depth_ops.free_memory(device_, memory_, nullptr);
        }
    }
    device_ = VK_NULL_HANDLE;
    image_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    image_view_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
    format_ = VK_FORMAT_UNDEFINED;
    extent_ = VkExtent2D{};
    memory_size_ = 0;
    linear_filtering_ = false;
}

} // namespace offroad::renderer
