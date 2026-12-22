#pragma once

#include "assets/AssetModel.hpp"

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace offroad::renderer {

class VulkanCommandPool;
class VulkanDevice;

/// Computes full mipmap chain level count for a 2D texture (returns 1 for <= 1x1).
[[nodiscard]] std::uint32_t computeMipLevelCount(std::uint32_t width, std::uint32_t height) noexcept;

/// Packs PBR roughness/metallic factors and texture presence bits into the shader push-constant flags word.
[[nodiscard]] std::uint32_t packPbrFlags(
    float roughnessFactor,
    float metallicFactor,
    bool hasBaseTex,
    bool hasMrTex,
    bool hasNormTex
) noexcept;

/// Decodes a PNG byte buffer into tightly packed 8-bit RGBA pixels (UB-safe libpng setjmp handling).
[[nodiscard]] bool decodePngRgba8(
    std::span<const std::uint8_t> bytes,
    std::uint32_t& outWidth,
    std::uint32_t& outHeight,
    std::vector<std::uint8_t>& outRgba,
    std::string& error
);

/// Submits a one-time command buffer transitioning image barriers from TOP_OF_PIPE to FRAGMENT_SHADER read.
[[nodiscard]] bool transitionImagesToShaderReadOneTime(
    VkDevice device,
    VkCommandPool commandPool,
    VkQueue graphicsQueue,
    std::span<const VkImageMemoryBarrier> barriers
);

/// Owns GPU material textures, mipmapped sampler, fallback/bark/vehicle PBR descriptor sets, and RAII teardown.
class MaterialTextureManager {
public:
    struct GpuImage2D {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    MaterialTextureManager() = default;
    ~MaterialTextureManager();

    MaterialTextureManager(const MaterialTextureManager&) = delete;
    MaterialTextureManager& operator=(const MaterialTextureManager&) = delete;

    MaterialTextureManager(MaterialTextureManager&& other) noexcept;
    MaterialTextureManager& operator=(MaterialTextureManager&& other) noexcept;

    [[nodiscard]] bool initialize(
        VulkanDevice& device,
        VulkanCommandPool& commandPool,
        std::uint32_t maxMaterialSets,
        std::string& error
    );

    [[nodiscard]] bool uploadRgbaTexture2D(
        VulkanDevice& device,
        VulkanCommandPool& commandPool,
        std::uint32_t width,
        std::uint32_t height,
        VkFormat format,
        std::span<const std::uint8_t> rgbaBytes,
        std::size_t& outImageIdx,
        std::string& error
    );

    [[nodiscard]] bool uploadVehicleMaterialSets(
        VulkanDevice& device,
        VulkanCommandPool& commandPool,
        const offroad::assets::Asset& asset,
        std::string& error
    );

    void destroy() noexcept;

    [[nodiscard]] bool isInitialized() const noexcept { return device_ != VK_NULL_HANDLE; }
    [[nodiscard]] VkDescriptorSetLayout layout() const noexcept { return layout_; }
    [[nodiscard]] VkSampler sampler() const noexcept { return sampler_; }
    [[nodiscard]] VkDescriptorSet defaultSet() const noexcept { return default_set_; }
    [[nodiscard]] VkDescriptorSet treeBarkSet() const noexcept { return tree_bark_set_; }
    [[nodiscard]] std::uint32_t treeBarkPbrFlags() const noexcept { return tree_bark_pbr_flags_; }
    [[nodiscard]] const std::vector<GpuImage2D>& images() const noexcept { return images_; }
    [[nodiscard]] const std::vector<VkDescriptorSet>& vehicleMaterialSets() const noexcept {
        return vehicle_material_sets_;
    }
    [[nodiscard]] const std::vector<std::uint32_t>& vehicleMaterialFlags() const noexcept {
        return vehicle_material_flags_;
    }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSet default_set_ = VK_NULL_HANDLE;
    VkDescriptorSet tree_bark_set_ = VK_NULL_HANDLE;
    std::uint32_t tree_bark_pbr_flags_ = 0u;
    std::vector<GpuImage2D> images_;
    std::vector<VkDescriptorSet> vehicle_material_sets_;
    std::vector<std::uint32_t> vehicle_material_flags_;
};

/// Owns a device-local 2D texture array (e.g. baked R8_UNORM wheel tread height maps) with RAII teardown.
class TextureArray2DGpu {
public:
    TextureArray2DGpu() = default;
    ~TextureArray2DGpu();

    TextureArray2DGpu(const TextureArray2DGpu&) = delete;
    TextureArray2DGpu& operator=(const TextureArray2DGpu&) = delete;

    TextureArray2DGpu(TextureArray2DGpu&& other) noexcept;
    TextureArray2DGpu& operator=(TextureArray2DGpu&& other) noexcept;

    [[nodiscard]] bool uploadR8UnormArray(
        VulkanDevice& device,
        VulkanCommandPool& commandPool,
        std::uint32_t width,
        std::uint32_t height,
        std::uint32_t layerCount,
        std::span<const std::uint8_t> combinedPixels,
        std::string& error
    );

    void destroy() noexcept;

    [[nodiscard]] bool isInitialized() const noexcept { return image_ != VK_NULL_HANDLE; }
    [[nodiscard]] VkImage image() const noexcept { return image_; }
    [[nodiscard]] VkImageView imageView() const noexcept { return image_view_; }
    [[nodiscard]] VkSampler sampler() const noexcept { return sampler_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkImageView image_view_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
};

} // namespace offroad::renderer
