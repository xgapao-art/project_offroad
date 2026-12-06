#pragma once

#include "renderer/VulkanDepthImage.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>

namespace offroad::renderer {

class VulkanDevice;

struct ShadowMapOps {
    DepthImageOps depth_ops{};
    using GetPhysicalDevicePropertiesFn = void (*)(
        VkPhysicalDevice,
        VkPhysicalDeviceProperties*
    );
    using CreateSamplerFn = VkResult (*)(
        VkDevice,
        const VkSamplerCreateInfo*,
        const VkAllocationCallbacks*,
        VkSampler*
    );
    using DestroySamplerFn = void (*)(
        VkDevice,
        VkSampler,
        const VkAllocationCallbacks*
    );

    GetPhysicalDevicePropertiesFn get_physical_device_properties =
        vkGetPhysicalDeviceProperties;
    CreateSamplerFn create_sampler = vkCreateSampler;
    DestroySamplerFn destroy_sampler = vkDestroySampler;
};

struct ShadowDepthFormatSelection {
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool supports_linear_filtering = false;
};

[[nodiscard]]
std::optional<ShadowDepthFormatSelection> selectShadowDepthFormat(
    VkPhysicalDevice physicalDevice,
    DepthImageOps::GetPhysicalDeviceFormatPropertiesFn getFormatProperties =
        vkGetPhysicalDeviceFormatProperties
) noexcept;

class VulkanShadowMap {
public:
    static constexpr std::uint32_t kDefaultResolution = 4096;

    [[nodiscard]]
    static std::optional<VulkanShadowMap> create(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        std::uint32_t resolution,
        std::string& error,
        ShadowMapOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanShadowMap> create(
        const VulkanDevice& device,
        std::uint32_t resolution,
        std::string& error
    );

    ~VulkanShadowMap();

    VulkanShadowMap(const VulkanShadowMap&) = delete;
    VulkanShadowMap& operator=(const VulkanShadowMap&) = delete;

    VulkanShadowMap(VulkanShadowMap&& other) noexcept;
    VulkanShadowMap& operator=(VulkanShadowMap&& other) noexcept;

    [[nodiscard]]
    VkImage image() const noexcept;

    [[nodiscard]]
    VkImageView imageView() const noexcept;

    [[nodiscard]]
    VkSampler sampler() const noexcept;

    [[nodiscard]]
    VkFormat format() const noexcept;

    [[nodiscard]]
    VkExtent2D extent() const noexcept;

    [[nodiscard]]
    VkDeviceSize memorySize() const noexcept;

    [[nodiscard]]
    bool supportsLinearFiltering() const noexcept;

private:
    VulkanShadowMap(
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
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkImageView image_view_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    VkDeviceSize memory_size_ = 0;
    bool linear_filtering_ = false;
    ShadowMapOps ops_{};
};

} // namespace offroad::renderer
