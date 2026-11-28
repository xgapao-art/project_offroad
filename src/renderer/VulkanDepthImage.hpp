#pragma once

#include <vulkan/vulkan.h>

#include <optional>
#include <string>

namespace offroad::renderer {

class VulkanDevice;
class VulkanSwapchain;

struct DepthImageOps {
    using GetPhysicalDeviceFormatPropertiesFn = void (*)(
        VkPhysicalDevice,
        VkFormat,
        VkFormatProperties*
    );
    using GetPhysicalDeviceMemoryPropertiesFn = void (*)(
        VkPhysicalDevice,
        VkPhysicalDeviceMemoryProperties*
    );
    using CreateImageFn = VkResult (*)(
        VkDevice,
        const VkImageCreateInfo*,
        const VkAllocationCallbacks*,
        VkImage*
    );
    using DestroyImageFn = void (*)(
        VkDevice,
        VkImage,
        const VkAllocationCallbacks*
    );
    using GetImageMemoryRequirementsFn = void (*)(
        VkDevice,
        VkImage,
        VkMemoryRequirements*
    );
    using AllocateMemoryFn = VkResult (*)(
        VkDevice,
        const VkMemoryAllocateInfo*,
        const VkAllocationCallbacks*,
        VkDeviceMemory*
    );
    using FreeMemoryFn = void (*)(
        VkDevice,
        VkDeviceMemory,
        const VkAllocationCallbacks*
    );
    using BindImageMemoryFn = VkResult (*)(
        VkDevice,
        VkImage,
        VkDeviceMemory,
        VkDeviceSize
    );
    using CreateImageViewFn = VkResult (*)(
        VkDevice,
        const VkImageViewCreateInfo*,
        const VkAllocationCallbacks*,
        VkImageView*
    );
    using DestroyImageViewFn = void (*)(
        VkDevice,
        VkImageView,
        const VkAllocationCallbacks*
    );

    GetPhysicalDeviceFormatPropertiesFn get_physical_device_format_properties =
        vkGetPhysicalDeviceFormatProperties;
    GetPhysicalDeviceMemoryPropertiesFn get_physical_device_memory_properties =
        vkGetPhysicalDeviceMemoryProperties;
    CreateImageFn create_image = vkCreateImage;
    DestroyImageFn destroy_image = vkDestroyImage;
    GetImageMemoryRequirementsFn get_image_memory_requirements =
        vkGetImageMemoryRequirements;
    AllocateMemoryFn allocate_memory = vkAllocateMemory;
    FreeMemoryFn free_memory = vkFreeMemory;
    BindImageMemoryFn bind_image_memory = vkBindImageMemory;
    CreateImageViewFn create_image_view = vkCreateImageView;
    DestroyImageViewFn destroy_image_view = vkDestroyImageView;
};

[[nodiscard]]
std::optional<VkFormat> selectDepthFormat(
    VkPhysicalDevice physicalDevice,
    DepthImageOps::GetPhysicalDeviceFormatPropertiesFn getFormatProperties =
        vkGetPhysicalDeviceFormatProperties
) noexcept;

[[nodiscard]]
VkImageAspectFlags depthImageAspectMask(VkFormat format) noexcept;

class VulkanDepthImage {
public:
    [[nodiscard]]
    static std::optional<VulkanDepthImage> create(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkExtent2D extent,
        std::string& error,
        DepthImageOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanDepthImage> create(
        const VulkanDevice& device,
        const VulkanSwapchain& swapchain,
        std::string& error
    );

    ~VulkanDepthImage();

    VulkanDepthImage(const VulkanDepthImage&) = delete;
    VulkanDepthImage& operator=(const VulkanDepthImage&) = delete;

    VulkanDepthImage(VulkanDepthImage&& other) noexcept;
    VulkanDepthImage& operator=(VulkanDepthImage&& other) noexcept;

    [[nodiscard]]
    VkImage image() const noexcept;

    [[nodiscard]]
    VkImageView imageView() const noexcept;

    [[nodiscard]]
    VkDeviceMemory memory() const noexcept;

    [[nodiscard]]
    VkDevice device() const noexcept;

    [[nodiscard]]
    VkFormat format() const noexcept;

    [[nodiscard]]
    VkImageAspectFlags aspectMask() const noexcept;

    [[nodiscard]]
    VkExtent2D extent() const noexcept;

private:
    VulkanDepthImage(
        VkDevice device,
        VkImage image,
        VkDeviceMemory memory,
        VkImageView imageView,
        VkFormat format,
        VkExtent2D extent,
        DepthImageOps ops
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkImageView image_view_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{0, 0};
    DepthImageOps ops_{};
};

} // namespace offroad::renderer
