#pragma once

#include "renderer/VulkanDepthImage.hpp"
#include "renderer/VulkanFrameExecutor.hpp"
#include "renderer/VulkanShadowMap.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace offroad::renderer {

class VulkanCommandPool;
class VulkanDevice;
class VulkanSwapchain;

struct SceneColorTarget {
    VkDevice device = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct SsrTargets {
    VkDevice device = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkImage color_image = VK_NULL_HANDLE;
    VkDeviceMemory color_memory = VK_NULL_HANDLE;
    VkImageView color_view = VK_NULL_HANDLE;
    VkSampler color_sampler = VK_NULL_HANDLE;
    VkImage depth_image = VK_NULL_HANDLE;
    VkDeviceMemory depth_memory = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkSampler depth_sampler = VK_NULL_HANDLE;
};

struct EnvCubemapTargets {
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t size = 0;
    std::uint32_t mip_levels = 0;
    VkImage color_image = VK_NULL_HANDLE;
    VkDeviceMemory color_memory = VK_NULL_HANDLE;
    VkImageView cube_view = VK_NULL_HANDLE;
    std::array<VkImageView, 6> face_views{};
    VkSampler sampler = VK_NULL_HANDLE;
    VkImage depth_image = VK_NULL_HANDLE;
    VkDeviceMemory depth_memory = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkImage dummy_cube_image = VK_NULL_HANDLE;
    VkDeviceMemory dummy_cube_memory = VK_NULL_HANDLE;
    VkImageView dummy_cube_view = VK_NULL_HANDLE;
    VkSampler dummy_cube_sampler = VK_NULL_HANDLE;
    bool initialized = false;
};

class SceneRenderTargets {
public:
    static constexpr std::uint32_t kEnvCubemapSize = 128;
    static constexpr std::uint32_t kEnvCubemapMipLevels = 8; // log2(128) + 1

    SceneRenderTargets() = default;
    ~SceneRenderTargets() noexcept;

    SceneRenderTargets(const SceneRenderTargets&) = delete;
    SceneRenderTargets& operator=(const SceneRenderTargets&) = delete;

    SceneRenderTargets(SceneRenderTargets&& other) noexcept;
    SceneRenderTargets& operator=(SceneRenderTargets&& other) noexcept;

    [[nodiscard]]
    static std::uint32_t computeEnvCubemapMipLevels(std::uint32_t size) noexcept;

    [[nodiscard]]
    static bool isValidTargetExtent(VkExtent2D extent) noexcept;

    [[nodiscard]]
    bool createDepthImage(
        const VulkanDevice& device,
        VkExtent2D extent,
        std::string& error
    );

    [[nodiscard]]
    bool createDepthImage(
        const VulkanDevice& device,
        const VulkanSwapchain& swapchain,
        std::string& error
    );

    void destroyDepthImage() noexcept;

    [[nodiscard]]
    bool recreateSceneColorTarget(
        const VulkanDevice& device,
        VkExtent2D extent,
        VkFormat format,
        std::string& error
    );

    void destroySceneColorTarget() noexcept;

    [[nodiscard]]
    bool createShadowMap(
        const VulkanDevice& device,
        std::uint32_t resolution,
        std::string& error
    );

    void destroyShadowMap() noexcept;

    [[nodiscard]]
    bool recreateSsrTargets(
        const VulkanDevice& device,
        const VulkanCommandPool& commandPool,
        VkExtent2D extent,
        VkFormat colorFormat,
        VkFormat depthFormat,
        std::span<const VkDescriptorSet> sceneDescriptorSets,
        std::span<const VkDescriptorSet> envCubemapDescriptorSets,
        std::string& error
    );

    void destroySsrTargets() noexcept;

    [[nodiscard]]
    bool recreateEnvCubemapTargets(
        const VulkanDevice& device,
        const VulkanCommandPool& commandPool,
        VkFormat colorFormat,
        VkFormat depthFormat,
        std::span<const VkDescriptorSet> sceneDescriptorSets,
        std::span<const VkDescriptorSet> envCubemapDescriptorSets,
        std::string& error
    );

    void destroyEnvCubemapTargets() noexcept;

    void destroySwapchainDependent() noexcept;

    void destroy() noexcept;

    [[nodiscard]]
    bool hasDepthImage() const noexcept { return depth_image_.has_value(); }

    [[nodiscard]]
    bool hasSceneColorTarget() const noexcept { return scene_color_.image != VK_NULL_HANDLE; }

    [[nodiscard]]
    const SceneColorTarget& sceneColor() const noexcept { return scene_color_; }

    [[nodiscard]]
    bool hasShadowMap() const noexcept { return shadow_map_.has_value(); }

    [[nodiscard]]
    bool hasSsrTargets() const noexcept { return ssr_.color_image != VK_NULL_HANDLE; }

    [[nodiscard]]
    bool hasEnvCubemapTargets() const noexcept { return env_cubemap_.color_image != VK_NULL_HANDLE; }

    [[nodiscard]]
    const VulkanDepthImage* depthImage() const noexcept {
        return depth_image_.has_value() ? &(*depth_image_) : nullptr;
    }

    [[nodiscard]]
    const VulkanShadowMap* shadowMap() const noexcept {
        return shadow_map_.has_value() ? &(*shadow_map_) : nullptr;
    }

    [[nodiscard]]
    const SsrTargets& ssr() const noexcept { return ssr_; }

    [[nodiscard]]
    const EnvCubemapTargets& envCubemap() const noexcept { return env_cubemap_; }

    [[nodiscard]]
    bool isEnvCubemapInitialized() const noexcept { return env_cubemap_.initialized; }

    void setEnvCubemapInitialized(bool initialized) noexcept {
        env_cubemap_.initialized = initialized;
    }

    void invalidateEnvCubemap() noexcept {
        env_cubemap_.initialized = false;
    }

    [[nodiscard]]
    SsrSceneCopyData makeSsrSceneCopyData(const StaticMeshDrawBatch* vehicleBatch) const noexcept;

    [[nodiscard]]
    ShadowPassData makeShadowPassData(VkPipeline pipeline, VkPipelineLayout layout) const noexcept;

private:
    std::optional<VulkanDepthImage> depth_image_;
    std::optional<VulkanShadowMap> shadow_map_;
    SceneColorTarget scene_color_{};
    SsrTargets ssr_{};
    EnvCubemapTargets env_cubemap_{};
};

} // namespace offroad::renderer
