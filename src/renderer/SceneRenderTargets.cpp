#include "renderer/SceneRenderTargets.hpp"

#include "renderer/MaterialTextureManager.hpp"
#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanSwapchain.hpp"

#include <array>
#include <utility>

namespace offroad::renderer {

namespace {

std::optional<std::uint32_t> findDeviceMemoryType(
    const VkPhysicalDeviceMemoryProperties& memProps,
    std::uint32_t typeBits,
    VkMemoryPropertyFlags requiredFlags
) noexcept {
    for (std::uint32_t mi = 0; mi < memProps.memoryTypeCount; ++mi) {
        if ((typeBits & (1u << mi)) != 0u &&
            (memProps.memoryTypes[mi].propertyFlags & requiredFlags) == requiredFlags) {
            return mi;
        }
    }
    return std::nullopt;
}

} // namespace

SceneRenderTargets::~SceneRenderTargets() noexcept {
    destroy();
}

SceneRenderTargets::SceneRenderTargets(SceneRenderTargets&& other) noexcept
    : depth_image_(std::move(other.depth_image_))
    , shadow_map_(std::move(other.shadow_map_))
    , scene_color_(std::exchange(other.scene_color_, SceneColorTarget{}))
    , ssr_(std::exchange(other.ssr_, SsrTargets{}))
    , env_cubemap_(std::exchange(other.env_cubemap_, EnvCubemapTargets{})) {}

SceneRenderTargets& SceneRenderTargets::operator=(SceneRenderTargets&& other) noexcept {
    if (this != &other) {
        destroy();
        depth_image_ = std::move(other.depth_image_);
        shadow_map_ = std::move(other.shadow_map_);
        scene_color_ = std::exchange(other.scene_color_, SceneColorTarget{});
        ssr_ = std::exchange(other.ssr_, SsrTargets{});
        env_cubemap_ = std::exchange(other.env_cubemap_, EnvCubemapTargets{});
    }
    return *this;
}

std::uint32_t SceneRenderTargets::computeEnvCubemapMipLevels(std::uint32_t size) noexcept {
    if (size == 0u) {
        return 0u;
    }
    std::uint32_t levels = 1u;
    std::uint32_t dim = size;
    while (dim > 1u) {
        dim >>= 1u;
        ++levels;
    }
    return levels;
}

bool SceneRenderTargets::isValidTargetExtent(VkExtent2D extent) noexcept {
    return extent.width > 0u && extent.height > 0u;
}

bool SceneRenderTargets::createDepthImage(
    const VulkanDevice& device,
    VkExtent2D extent,
    std::string& error
) {
    depth_image_.reset();
    auto created = VulkanDepthImage::create(device.physicalDevice(), device.handle(), extent, error);
    if (!created) {
        return false;
    }
    depth_image_ = std::move(*created);
    return true;
}

bool SceneRenderTargets::createDepthImage(
    const VulkanDevice& device,
    const VulkanSwapchain& swapchain,
    std::string& error
) {
    return createDepthImage(device, swapchain.extent(), error);
}

void SceneRenderTargets::destroyDepthImage() noexcept {
    depth_image_.reset();
}

bool SceneRenderTargets::recreateSceneColorTarget(
    const VulkanDevice& device,
    VkExtent2D extent,
    VkFormat format,
    std::string& error
) {
    destroySceneColorTarget();

    if (device.handle() == VK_NULL_HANDLE || !isValidTargetExtent(extent) || format == VK_FORMAT_UNDEFINED) {
        error = "Invalid device, extent, or format for offscreen scene color target.";
        return false;
    }

    scene_color_.device = device.handle();
    scene_color_.extent = extent;
    scene_color_.format = format;

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(device.physicalDevice(), &memProps);

    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {extent.width, extent.height, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(scene_color_.device, &ii, nullptr, &scene_color_.image) != VK_SUCCESS) {
        destroySceneColorTarget();
        error = "failed to create offscreen scene color image.";
        return false;
    }

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(scene_color_.device, scene_color_.image, &mr);
    const auto memIdx = findDeviceMemoryType(memProps, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!memIdx) {
        destroySceneColorTarget();
        error = "failed to find device memory type for offscreen scene color image.";
        return false;
    }

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = *memIdx;
    if (vkAllocateMemory(scene_color_.device, &ai, nullptr, &scene_color_.memory) != VK_SUCCESS ||
        vkBindImageMemory(scene_color_.device, scene_color_.image, scene_color_.memory, 0) != VK_SUCCESS) {
        destroySceneColorTarget();
        error = "failed to allocate/bind offscreen scene color memory.";
        return false;
    }

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = scene_color_.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(scene_color_.device, &vi, nullptr, &scene_color_.view) != VK_SUCCESS) {
        destroySceneColorTarget();
        error = "failed to create offscreen scene color image view.";
        return false;
    }

    error.clear();
    return true;
}

void SceneRenderTargets::destroySceneColorTarget() noexcept {
    if (scene_color_.device != VK_NULL_HANDLE) {
        if (scene_color_.view != VK_NULL_HANDLE) vkDestroyImageView(scene_color_.device, scene_color_.view, nullptr);
        if (scene_color_.image != VK_NULL_HANDLE) vkDestroyImage(scene_color_.device, scene_color_.image, nullptr);
        if (scene_color_.memory != VK_NULL_HANDLE) vkFreeMemory(scene_color_.device, scene_color_.memory, nullptr);
    }
    scene_color_ = SceneColorTarget{};
}

bool SceneRenderTargets::createShadowMap(
    const VulkanDevice& device,
    std::uint32_t resolution,
    std::string& error
) {
    shadow_map_.reset();
    auto created = VulkanShadowMap::create(device, resolution, error);
    if (!created) {
        return false;
    }
    shadow_map_ = std::move(*created);
    return true;
}

void SceneRenderTargets::destroyShadowMap() noexcept {
    shadow_map_.reset();
}

bool SceneRenderTargets::recreateSsrTargets(
    const VulkanDevice& device,
    const VulkanCommandPool& commandPool,
    VkExtent2D extent,
    VkFormat colorFormat,
    VkFormat depthFormat,
    std::span<const VkDescriptorSet> sceneDescriptorSets,
    std::span<const VkDescriptorSet> envCubemapDescriptorSets,
    std::string& error
) {
    destroySsrTargets();

    if (device.handle() == VK_NULL_HANDLE || commandPool.handle() == VK_NULL_HANDLE ||
        !isValidTargetExtent(extent) || colorFormat == VK_FORMAT_UNDEFINED ||
        depthFormat == VK_FORMAT_UNDEFINED) {
        error = "Invalid device, command pool, extent, or format for SSR scene copy targets.";
        return false;
    }

    ssr_.device = device.handle();
    ssr_.extent = extent;

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(device.physicalDevice(), &memProps);

    auto createSsrImg = [&](VkFormat fmt, VkImageAspectFlags aspect,
                            VkImage& outImg, VkDeviceMemory& outMem,
                            VkImageView& outView, VkSampler& outSampler,
                            VkFilter filter) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {ssr_.extent.width, ssr_.extent.height, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ssr_.device, &ii, nullptr, &outImg) != VK_SUCCESS) {
            return false;
        }
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(ssr_.device, outImg, &mr);
        const auto memIdx = findDeviceMemoryType(memProps, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!memIdx) {
            return false;
        }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = *memIdx;
        if (vkAllocateMemory(ssr_.device, &ai, nullptr, &outMem) != VK_SUCCESS ||
            vkBindImageMemory(ssr_.device, outImg, outMem, 0) != VK_SUCCESS) {
            return false;
        }
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = outImg;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, 1, 0, 1};
        if (vkCreateImageView(ssr_.device, &vi, nullptr, &outView) != VK_SUCCESS) {
            return false;
        }
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = filter;
        si.minFilter = filter;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        return vkCreateSampler(ssr_.device, &si, nullptr, &outSampler) == VK_SUCCESS;
    };

    if (!createSsrImg(colorFormat, VK_IMAGE_ASPECT_COLOR_BIT,
                      ssr_.color_image, ssr_.color_memory,
                      ssr_.color_view, ssr_.color_sampler, VK_FILTER_LINEAR) ||
        !createSsrImg(depthFormat, VK_IMAGE_ASPECT_DEPTH_BIT,
                      ssr_.depth_image, ssr_.depth_memory,
                      ssr_.depth_view, ssr_.depth_sampler, VK_FILTER_NEAREST)) {
        destroySsrTargets();
        error = "failed to create SSR scene copy targets.";
        return false;
    }

    std::array<VkImageMemoryBarrier, 2> ssrInitBarriers{};
    ssrInitBarriers[0] = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        0, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        ssr_.color_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
    };
    ssrInitBarriers[1] = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        0, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        ssr_.depth_image, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}
    };
    if (!transitionImagesToShaderReadOneTime(
            device.handle(),
            commandPool.handle(),
            device.graphicsQueue(),
            ssrInitBarriers)) {
        destroySsrTargets();
        error = "failed to transition SSR scene copy targets to shader-read layout.";
        return false;
    }

    for (VkDescriptorSet ds : sceneDescriptorSets) {
        if (ds == VK_NULL_HANDLE) {
            continue;
        }
        VkDescriptorImageInfo cInfo{ssr_.color_sampler, ssr_.color_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dInfo{ssr_.depth_sampler, ssr_.depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        std::array<VkWriteDescriptorSet, 2> ssrWrites{};
        ssrWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cInfo, nullptr, nullptr};
        ssrWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dInfo, nullptr, nullptr};
        vkUpdateDescriptorSets(ssr_.device, static_cast<std::uint32_t>(ssrWrites.size()), ssrWrites.data(), 0, nullptr);
    }
    for (VkDescriptorSet ds : envCubemapDescriptorSets) {
        if (ds == VK_NULL_HANDLE) {
            continue;
        }
        VkDescriptorImageInfo cInfo{ssr_.color_sampler, ssr_.color_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dInfo{ssr_.depth_sampler, ssr_.depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        std::array<VkWriteDescriptorSet, 2> ssrWrites{};
        ssrWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cInfo, nullptr, nullptr};
        ssrWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dInfo, nullptr, nullptr};
        vkUpdateDescriptorSets(ssr_.device, static_cast<std::uint32_t>(ssrWrites.size()), ssrWrites.data(), 0, nullptr);
    }

    error.clear();
    return true;
}

void SceneRenderTargets::destroySsrTargets() noexcept {
    if (ssr_.device != VK_NULL_HANDLE) {
        if (ssr_.color_sampler != VK_NULL_HANDLE) vkDestroySampler(ssr_.device, ssr_.color_sampler, nullptr);
        if (ssr_.color_view != VK_NULL_HANDLE) vkDestroyImageView(ssr_.device, ssr_.color_view, nullptr);
        if (ssr_.color_image != VK_NULL_HANDLE) vkDestroyImage(ssr_.device, ssr_.color_image, nullptr);
        if (ssr_.color_memory != VK_NULL_HANDLE) vkFreeMemory(ssr_.device, ssr_.color_memory, nullptr);
        if (ssr_.depth_sampler != VK_NULL_HANDLE) vkDestroySampler(ssr_.device, ssr_.depth_sampler, nullptr);
        if (ssr_.depth_view != VK_NULL_HANDLE) vkDestroyImageView(ssr_.device, ssr_.depth_view, nullptr);
        if (ssr_.depth_image != VK_NULL_HANDLE) vkDestroyImage(ssr_.device, ssr_.depth_image, nullptr);
        if (ssr_.depth_memory != VK_NULL_HANDLE) vkFreeMemory(ssr_.device, ssr_.depth_memory, nullptr);
    }
    ssr_ = SsrTargets{};
}

bool SceneRenderTargets::recreateEnvCubemapTargets(
    const VulkanDevice& device,
    const VulkanCommandPool& commandPool,
    VkFormat colorFormat,
    VkFormat depthFormat,
    std::span<const VkDescriptorSet> sceneDescriptorSets,
    std::span<const VkDescriptorSet> envCubemapDescriptorSets,
    std::string& error
) {
    destroyEnvCubemapTargets();

    if (device.handle() == VK_NULL_HANDLE || commandPool.handle() == VK_NULL_HANDLE ||
        colorFormat == VK_FORMAT_UNDEFINED || depthFormat == VK_FORMAT_UNDEFINED) {
        error = "Invalid device, command pool, or format for environment cubemap targets.";
        return false;
    }

    env_cubemap_.device = device.handle();
    env_cubemap_.size = kEnvCubemapSize;
    env_cubemap_.mip_levels = kEnvCubemapMipLevels;
    env_cubemap_.initialized = false;

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(device.physicalDevice(), &memProps);

    constexpr std::uint32_t kSize = kEnvCubemapSize;
    constexpr std::uint32_t kMips = kEnvCubemapMipLevels;

    auto fail = [&](const char* msg) -> bool {
        destroyEnvCubemapTargets();
        error = msg;
        return false;
    };

    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = colorFormat;
    ci.extent = {kSize, kSize, 1};
    ci.mipLevels = kMips;
    ci.arrayLayers = 6;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(env_cubemap_.device, &ci, nullptr, &env_cubemap_.color_image) != VK_SUCCESS) {
        return fail("failed to create dynamic environment cubemap color image.");
    }
    VkMemoryRequirements cmr{};
    vkGetImageMemoryRequirements(env_cubemap_.device, env_cubemap_.color_image, &cmr);
    const auto cMemIdx = findDeviceMemoryType(memProps, cmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!cMemIdx) {
        return fail("failed to find device memory type for environment cubemap color image.");
    }
    VkMemoryAllocateInfo cai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cmr.size, *cMemIdx};
    if (vkAllocateMemory(env_cubemap_.device, &cai, nullptr, &env_cubemap_.color_memory) != VK_SUCCESS ||
        vkBindImageMemory(env_cubemap_.device, env_cubemap_.color_image, env_cubemap_.color_memory, 0) != VK_SUCCESS) {
        return fail("failed to allocate/bind environment cubemap color memory.");
    }

    VkImageViewCreateInfo cvi{};
    cvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    cvi.image = env_cubemap_.color_image;
    cvi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    cvi.format = colorFormat;
    cvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0, 6};
    if (vkCreateImageView(env_cubemap_.device, &cvi, nullptr, &env_cubemap_.cube_view) != VK_SUCCESS) {
        return fail("failed to create environment cubemap view.");
    }

    for (std::uint32_t face = 0; face < 6; ++face) {
        VkImageViewCreateInfo fvi{};
        fvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        fvi.image = env_cubemap_.color_image;
        fvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        fvi.format = colorFormat;
        fvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, face, 1};
        if (vkCreateImageView(env_cubemap_.device, &fvi, nullptr, &env_cubemap_.face_views[face]) != VK_SUCCESS) {
            return fail("failed to create environment cubemap face view.");
        }
    }

    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_LINEAR;
    si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.minLod = 0.0f;
    si.maxLod = static_cast<float>(kMips - 1u);
    if (vkCreateSampler(env_cubemap_.device, &si, nullptr, &env_cubemap_.sampler) != VK_SUCCESS) {
        return fail("failed to create environment cubemap sampler.");
    }

    VkImageCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    di.imageType = VK_IMAGE_TYPE_2D;
    di.format = depthFormat;
    di.extent = {kSize, kSize, 1};
    di.mipLevels = 1;
    di.arrayLayers = 1;
    di.samples = VK_SAMPLE_COUNT_1_BIT;
    di.tiling = VK_IMAGE_TILING_OPTIMAL;
    di.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    di.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    di.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(env_cubemap_.device, &di, nullptr, &env_cubemap_.depth_image) != VK_SUCCESS) {
        return fail("failed to create environment cubemap depth image.");
    }
    VkMemoryRequirements dmr{};
    vkGetImageMemoryRequirements(env_cubemap_.device, env_cubemap_.depth_image, &dmr);
    const auto dMemIdx = findDeviceMemoryType(memProps, dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dMemIdx) {
        return fail("failed to find device memory type for environment cubemap depth image.");
    }
    VkMemoryAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dmr.size, *dMemIdx};
    if (vkAllocateMemory(env_cubemap_.device, &dai, nullptr, &env_cubemap_.depth_memory) != VK_SUCCESS ||
        vkBindImageMemory(env_cubemap_.device, env_cubemap_.depth_image, env_cubemap_.depth_memory, 0) != VK_SUCCESS) {
        return fail("failed to allocate/bind environment cubemap depth memory.");
    }
    VkImageViewCreateInfo dvi{};
    dvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    dvi.image = env_cubemap_.depth_image;
    dvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    dvi.format = depthFormat;
    dvi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(env_cubemap_.device, &dvi, nullptr, &env_cubemap_.depth_view) != VK_SUCCESS) {
        return fail("failed to create environment cubemap depth view.");
    }

    // 1x1 dummy cubemap bound during the cubemap render pass to avoid reading the render target itself
    VkImageCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    dci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    dci.imageType = VK_IMAGE_TYPE_2D;
    dci.format = colorFormat;
    dci.extent = {1, 1, 1};
    dci.mipLevels = 1;
    dci.arrayLayers = 6;
    dci.samples = VK_SAMPLE_COUNT_1_BIT;
    dci.tiling = VK_IMAGE_TILING_OPTIMAL;
    dci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    dci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    dci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(env_cubemap_.device, &dci, nullptr, &env_cubemap_.dummy_cube_image) != VK_SUCCESS) {
        return fail("failed to create environment dummy cubemap image.");
    }
    VkMemoryRequirements dcmr{};
    vkGetImageMemoryRequirements(env_cubemap_.device, env_cubemap_.dummy_cube_image, &dcmr);
    const auto dcMemIdx = findDeviceMemoryType(memProps, dcmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dcMemIdx) {
        return fail("failed to find device memory type for environment dummy cubemap image.");
    }
    VkMemoryAllocateInfo dcai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dcmr.size, *dcMemIdx};
    if (vkAllocateMemory(env_cubemap_.device, &dcai, nullptr, &env_cubemap_.dummy_cube_memory) != VK_SUCCESS ||
        vkBindImageMemory(env_cubemap_.device, env_cubemap_.dummy_cube_image, env_cubemap_.dummy_cube_memory, 0) != VK_SUCCESS) {
        return fail("failed to allocate/bind environment dummy cubemap memory.");
    }
    VkImageViewCreateInfo dcvi{};
    dcvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    dcvi.image = env_cubemap_.dummy_cube_image;
    dcvi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    dcvi.format = colorFormat;
    dcvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6};
    if (vkCreateImageView(env_cubemap_.device, &dcvi, nullptr, &env_cubemap_.dummy_cube_view) != VK_SUCCESS) {
        return fail("failed to create environment dummy cubemap view.");
    }
    VkSamplerCreateInfo dcsi{};
    dcsi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    dcsi.magFilter = VK_FILTER_LINEAR;
    dcsi.minFilter = VK_FILTER_LINEAR;
    dcsi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    dcsi.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    dcsi.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    dcsi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(env_cubemap_.device, &dcsi, nullptr, &env_cubemap_.dummy_cube_sampler) != VK_SUCCESS) {
        return fail("failed to create environment dummy cubemap sampler.");
    }

    std::array<VkImageMemoryBarrier, 2> cubeInitBarriers{};
    cubeInitBarriers[0] = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        0, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        env_cubemap_.color_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0, 6}
    };
    cubeInitBarriers[1] = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        0, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        env_cubemap_.dummy_cube_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6}
    };
    if (!transitionImagesToShaderReadOneTime(
            device.handle(),
            commandPool.handle(),
            device.graphicsQueue(),
            cubeInitBarriers)) {
        return fail("failed to transition environment cubemap targets to shader-read layout.");
    }

    VkDescriptorImageInfo cubeImgInfo{env_cubemap_.sampler, env_cubemap_.cube_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (VkDescriptorSet ds : sceneDescriptorSets) {
        if (ds == VK_NULL_HANDLE) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cubeImgInfo, nullptr, nullptr};
        vkUpdateDescriptorSets(env_cubemap_.device, 1, &w, 0, nullptr);
    }
    VkDescriptorImageInfo dummyCubeImgInfo{env_cubemap_.dummy_cube_sampler, env_cubemap_.dummy_cube_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (VkDescriptorSet ds : envCubemapDescriptorSets) {
        if (ds == VK_NULL_HANDLE) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dummyCubeImgInfo, nullptr, nullptr};
        vkUpdateDescriptorSets(env_cubemap_.device, 1, &w, 0, nullptr);
    }

    error.clear();
    return true;
}

void SceneRenderTargets::destroyEnvCubemapTargets() noexcept {
    if (env_cubemap_.device != VK_NULL_HANDLE) {
        if (env_cubemap_.dummy_cube_sampler != VK_NULL_HANDLE) vkDestroySampler(env_cubemap_.device, env_cubemap_.dummy_cube_sampler, nullptr);
        if (env_cubemap_.dummy_cube_view != VK_NULL_HANDLE) vkDestroyImageView(env_cubemap_.device, env_cubemap_.dummy_cube_view, nullptr);
        if (env_cubemap_.dummy_cube_image != VK_NULL_HANDLE) vkDestroyImage(env_cubemap_.device, env_cubemap_.dummy_cube_image, nullptr);
        if (env_cubemap_.dummy_cube_memory != VK_NULL_HANDLE) vkFreeMemory(env_cubemap_.device, env_cubemap_.dummy_cube_memory, nullptr);
        if (env_cubemap_.sampler != VK_NULL_HANDLE) vkDestroySampler(env_cubemap_.device, env_cubemap_.sampler, nullptr);
        if (env_cubemap_.cube_view != VK_NULL_HANDLE) vkDestroyImageView(env_cubemap_.device, env_cubemap_.cube_view, nullptr);
        for (auto& fv : env_cubemap_.face_views) {
            if (fv != VK_NULL_HANDLE) vkDestroyImageView(env_cubemap_.device, fv, nullptr);
            fv = VK_NULL_HANDLE;
        }
        if (env_cubemap_.color_image != VK_NULL_HANDLE) vkDestroyImage(env_cubemap_.device, env_cubemap_.color_image, nullptr);
        if (env_cubemap_.color_memory != VK_NULL_HANDLE) vkFreeMemory(env_cubemap_.device, env_cubemap_.color_memory, nullptr);
        if (env_cubemap_.depth_view != VK_NULL_HANDLE) vkDestroyImageView(env_cubemap_.device, env_cubemap_.depth_view, nullptr);
        if (env_cubemap_.depth_image != VK_NULL_HANDLE) vkDestroyImage(env_cubemap_.device, env_cubemap_.depth_image, nullptr);
        if (env_cubemap_.depth_memory != VK_NULL_HANDLE) vkFreeMemory(env_cubemap_.device, env_cubemap_.depth_memory, nullptr);
    }
    env_cubemap_ = EnvCubemapTargets{};
}

void SceneRenderTargets::destroySwapchainDependent() noexcept {
    destroySsrTargets();
    destroySceneColorTarget();
    destroyDepthImage();
}

void SceneRenderTargets::destroy() noexcept {
    destroyEnvCubemapTargets();
    destroySsrTargets();
    destroySceneColorTarget();
    destroyShadowMap();
    destroyDepthImage();
}

SsrSceneCopyData SceneRenderTargets::makeSsrSceneCopyData(
    const StaticMeshDrawBatch* vehicleBatch
) const noexcept {
    return SsrSceneCopyData{
        ssr_.color_image,
        ssr_.depth_image,
        ssr_.extent,
        vehicleBatch
    };
}

ShadowPassData SceneRenderTargets::makeShadowPassData(
    VkPipeline pipeline,
    VkPipelineLayout layout
) const noexcept {
    if (!shadow_map_.has_value()) {
        return ShadowPassData{};
    }
    return ShadowPassData{
        shadow_map_->image(),
        shadow_map_->imageView(),
        shadow_map_->extent(),
        pipeline,
        layout
    };
}

} // namespace offroad::renderer
