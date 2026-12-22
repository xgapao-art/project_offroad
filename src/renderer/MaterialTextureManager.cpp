#include "renderer/MaterialTextureManager.hpp"

#include "renderer/VulkanBuffer.hpp"
#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDevice.hpp"
#include "world/ProceduralTreeMesh.hpp"

#include <png.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <utility>

namespace offroad::renderer {
namespace {

struct PngMemCursor {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    std::size_t offset = 0;
};

void pngMemReadCallback(png_structp pngPtr, png_bytep dst, png_size_t len) {
    auto* c = static_cast<PngMemCursor*>(png_get_io_ptr(pngPtr));
    if (c == nullptr || c->offset + len > c->size) {
        png_error(pngPtr, "Unexpected EOF in PNG buffer");
        return;
    }
    std::memcpy(dst, c->data + c->offset, len);
    c->offset += len;
}

} // namespace

std::uint32_t computeMipLevelCount(std::uint32_t width, std::uint32_t height) noexcept {
    if (width <= 1u && height <= 1u) {
        return 1u;
    }
    const std::uint32_t maxDim = std::max(width, height);
    return static_cast<std::uint32_t>(std::floor(std::log2(static_cast<double>(maxDim)))) + 1u;
}

std::uint32_t packPbrFlags(
    float roughnessFactor,
    float metallicFactor,
    bool hasBaseTex,
    bool hasMrTex,
    bool hasNormTex
) noexcept {
    const std::uint32_t rByte = static_cast<std::uint32_t>(
        std::lround(std::clamp(roughnessFactor, 0.0f, 1.0f) * 255.0f)
    ) & 0xFFu;
    const std::uint32_t mByte = static_cast<std::uint32_t>(
        std::lround(std::clamp(metallicFactor, 0.0f, 1.0f) * 255.0f)
    ) & 0xFFu;
    return 0x20u
        | (hasBaseTex ? 0x4u : 0u)
        | (hasMrTex ? 0x8u : 0u)
        | (hasNormTex ? 0x10u : 0u)
        | (rByte << 8u)
        | (mByte << 16u);
}

bool decodePngRgba8(
    std::span<const std::uint8_t> bytes,
    std::uint32_t& outWidth,
    std::uint32_t& outHeight,
    std::vector<std::uint8_t>& outRgba,
    std::string& error
) {
    constexpr png_uint_32 kMaxPngDim = 8192u;
    outWidth = 0u;
    outHeight = 0u;
    outRgba.clear();

    if (bytes.size() < 8u || png_sig_cmp(bytes.data(), 0, 8) != 0) {
        error = "Image is not a valid PNG stream.";
        return false;
    }
    png_structp pngPtr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!pngPtr) {
        error = "png_create_read_struct failed.";
        return false;
    }
    png_infop infoPtr = png_create_info_struct(pngPtr);
    if (!infoPtr) {
        png_destroy_read_struct(&pngPtr, nullptr, nullptr);
        error = "png_create_info_struct failed.";
        return false;
    }

    // Declare all C++ objects with non-trivial destructors BEFORE setjmp so libpng longjmp never skips destruction (UB).
    std::vector<png_bytep> rowPtrs;
    PngMemCursor cursor{bytes.data(), bytes.size(), 0};

    if (setjmp(png_jmpbuf(pngPtr))) {
        png_destroy_read_struct(&pngPtr, &infoPtr, nullptr);
        outWidth = 0u;
        outHeight = 0u;
        outRgba.clear();
        error = "libpng read error while decoding embedded texture.";
        return false;
    }

    png_set_read_fn(pngPtr, &cursor, pngMemReadCallback);
    png_read_info(pngPtr, infoPtr);

    png_uint_32 w = 0;
    png_uint_32 h = 0;
    int bitDepth = 0;
    int colorType = 0;
    png_get_IHDR(pngPtr, infoPtr, &w, &h, &bitDepth, &colorType, nullptr, nullptr, nullptr);
    if (w == 0u || h == 0u || w > kMaxPngDim || h > kMaxPngDim) {
        png_destroy_read_struct(&pngPtr, &infoPtr, nullptr);
        error = "Decoded PNG has invalid dimensions.";
        return false;
    }
    if (bitDepth == 16) {
        png_set_strip_16(pngPtr);
    }
    if (colorType == PNG_COLOR_TYPE_PALETTE) {
        png_set_palette_to_rgb(pngPtr);
    }
    if (colorType == PNG_COLOR_TYPE_GRAY && bitDepth < 8) {
        png_set_expand_gray_1_2_4_to_8(pngPtr);
    }
    if (png_get_valid(pngPtr, infoPtr, PNG_INFO_tRNS)) {
        png_set_tRNS_to_alpha(pngPtr);
    }
    if (colorType == PNG_COLOR_TYPE_RGB || colorType == PNG_COLOR_TYPE_GRAY || colorType == PNG_COLOR_TYPE_PALETTE) {
        png_set_filler(pngPtr, 0xFF, PNG_FILLER_AFTER);
    }
    if (colorType == PNG_COLOR_TYPE_GRAY || colorType == PNG_COLOR_TYPE_GRAY_ALPHA) {
        png_set_gray_to_rgb(pngPtr);
    }
    png_read_update_info(pngPtr, infoPtr);

    const std::size_t rowBytes = static_cast<std::size_t>(w) * 4u;
    outRgba.resize(rowBytes * static_cast<std::size_t>(h));
    rowPtrs.resize(static_cast<std::size_t>(h));
    for (png_uint_32 y = 0; y < h; ++y) {
        rowPtrs[y] = outRgba.data() + static_cast<std::size_t>(y) * rowBytes;
    }

    // Re-arm setjmp right before png_read_image so no C++ allocations occur across the jump target.
    if (setjmp(png_jmpbuf(pngPtr))) {
        png_destroy_read_struct(&pngPtr, &infoPtr, nullptr);
        outWidth = 0u;
        outHeight = 0u;
        outRgba.clear();
        error = "libpng read error while decoding embedded texture.";
        return false;
    }

    png_read_image(pngPtr, rowPtrs.data());
    png_destroy_read_struct(&pngPtr, &infoPtr, nullptr);
    outWidth = static_cast<std::uint32_t>(w);
    outHeight = static_cast<std::uint32_t>(h);
    return true;
}

bool transitionImagesToShaderReadOneTime(
    VkDevice device,
    VkCommandPool commandPool,
    VkQueue graphicsQueue,
    std::span<const VkImageMemoryBarrier> barriers
) {
    if (barriers.empty()) {
        return true;
    }
    if (device == VK_NULL_HANDLE || commandPool == VK_NULL_HANDLE || graphicsQueue == VK_NULL_HANDLE) {
        return false;
    }
    VkCommandBufferAllocateInfo cbAi{};
    cbAi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAi.commandPool = commandPool;
    cbAi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAi.commandBufferCount = 1;
    VkCommandBuffer oneTimeCmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &cbAi, &oneTimeCmd) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool ok = (vkBeginCommandBuffer(oneTimeCmd, &bi) == VK_SUCCESS);
    if (ok) {
        vkCmdPipelineBarrier(
            oneTimeCmd,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr,
            static_cast<std::uint32_t>(barriers.size()), barriers.data()
        );
        ok = (vkEndCommandBuffer(oneTimeCmd) == VK_SUCCESS);
    }
    if (ok) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &oneTimeCmd;
        ok = (vkQueueSubmit(graphicsQueue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS) &&
             (vkQueueWaitIdle(graphicsQueue) == VK_SUCCESS);
    }
    vkFreeCommandBuffers(device, commandPool, 1, &oneTimeCmd);
    return ok;
}

MaterialTextureManager::~MaterialTextureManager() {
    destroy();
}

MaterialTextureManager::MaterialTextureManager(MaterialTextureManager&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , layout_(std::exchange(other.layout_, VK_NULL_HANDLE))
    , pool_(std::exchange(other.pool_, VK_NULL_HANDLE))
    , sampler_(std::exchange(other.sampler_, VK_NULL_HANDLE))
    , default_set_(std::exchange(other.default_set_, VK_NULL_HANDLE))
    , tree_bark_set_(std::exchange(other.tree_bark_set_, VK_NULL_HANDLE))
    , tree_bark_pbr_flags_(std::exchange(other.tree_bark_pbr_flags_, 0u))
    , images_(std::move(other.images_))
    , vehicle_material_sets_(std::move(other.vehicle_material_sets_))
    , vehicle_material_flags_(std::move(other.vehicle_material_flags_)) {}

MaterialTextureManager& MaterialTextureManager::operator=(MaterialTextureManager&& other) noexcept {
    if (this != &other) {
        destroy();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
        sampler_ = std::exchange(other.sampler_, VK_NULL_HANDLE);
        default_set_ = std::exchange(other.default_set_, VK_NULL_HANDLE);
        tree_bark_set_ = std::exchange(other.tree_bark_set_, VK_NULL_HANDLE);
        tree_bark_pbr_flags_ = std::exchange(other.tree_bark_pbr_flags_, 0u);
        images_ = std::move(other.images_);
        vehicle_material_sets_ = std::move(other.vehicle_material_sets_);
        vehicle_material_flags_ = std::move(other.vehicle_material_flags_);
    }
    return *this;
}

void MaterialTextureManager::destroy() noexcept {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    if (sampler_ != VK_NULL_HANDLE) {
        vkDestroySampler(device_, sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
    }
    for (const auto& im : images_) {
        if (im.view != VK_NULL_HANDLE) vkDestroyImageView(device_, im.view, nullptr);
        if (im.image != VK_NULL_HANDLE) vkDestroyImage(device_, im.image, nullptr);
        if (im.memory != VK_NULL_HANDLE) vkFreeMemory(device_, im.memory, nullptr);
    }
    images_.clear();
    if (pool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
    }
    if (layout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
        layout_ = VK_NULL_HANDLE;
    }
    default_set_ = VK_NULL_HANDLE;
    tree_bark_set_ = VK_NULL_HANDLE;
    tree_bark_pbr_flags_ = 0u;
    vehicle_material_sets_.clear();
    vehicle_material_flags_.clear();
    device_ = VK_NULL_HANDLE;
}

bool MaterialTextureManager::uploadRgbaTexture2D(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    std::uint32_t width,
    std::uint32_t height,
    VkFormat format,
    std::span<const std::uint8_t> rgbaBytes,
    std::size_t& outImageIdx,
    std::string& error
) {
    const std::uint32_t mipLevels = computeMipLevelCount(width, height);
    auto stagingRes = VulkanBuffer::createHostVisibleWithData(
        device,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        rgbaBytes
    );
    if (stagingRes.status != BufferUploadStatus::Succeeded || !stagingRes.buffer) {
        error = "Staging buffer failed for 2D texture: " + stagingRes.error;
        return false;
    }

    GpuImage2D img{};
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1u};
    ici.mipLevels = mipLevels;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device.handle(), &ici, nullptr, &img.image) != VK_SUCCESS) {
        error = "vkCreateImage failed for 2D material texture.";
        return false;
    }
    auto cleanupImg = [&]() {
        if (img.view != VK_NULL_HANDLE) vkDestroyImageView(device.handle(), img.view, nullptr);
        if (img.image != VK_NULL_HANDLE) vkDestroyImage(device.handle(), img.image, nullptr);
        if (img.memory != VK_NULL_HANDLE) vkFreeMemory(device.handle(), img.memory, nullptr);
    };

    VkMemoryRequirements imr{};
    vkGetImageMemoryRequirements(device.handle(), img.image, &imr);
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(device.physicalDevice(), &memProps);
    std::uint32_t memTypeIdx = UINT32_MAX;
    for (std::uint32_t mi = 0; mi < memProps.memoryTypeCount; ++mi) {
        if ((imr.memoryTypeBits & (1u << mi)) &&
            (memProps.memoryTypes[mi].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            memTypeIdx = mi;
            break;
        }
    }
    if (memTypeIdx == UINT32_MAX) {
        cleanupImg();
        error = "No device-local memory type for 2D material texture.";
        return false;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, imr.size, memTypeIdx};
    if (vkAllocateMemory(device.handle(), &mai, nullptr, &img.memory) != VK_SUCCESS ||
        vkBindImageMemory(device.handle(), img.image, img.memory, 0) != VK_SUCCESS) {
        cleanupImg();
        error = "vkAllocateMemory/vkBindImageMemory failed for 2D material texture.";
        return false;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = format;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 1};
    if (vkCreateImageView(device.handle(), &ivci, nullptr, &img.view) != VK_SUCCESS) {
        cleanupImg();
        error = "vkCreateImageView failed for 2D material texture.";
        return false;
    }

    VkCommandBufferAllocateInfo cbAi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commandPool.handle(), VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device.handle(), &cbAi, &cmd) != VK_SUCCESS) {
        cleanupImg();
        error = "vkAllocateCommandBuffers failed for 2D material texture.";
        return false;
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    bool ok = (vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
    if (ok) {
        VkImageMemoryBarrier toDst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            img.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 1}};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &toDst);

        VkBufferImageCopy copyReg{};
        copyReg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copyReg.imageExtent = {width, height, 1u};
        vkCmdCopyBufferToImage(cmd, stagingRes.buffer->handle(), img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyReg);

        std::int32_t mipW = static_cast<std::int32_t>(width);
        std::int32_t mipH = static_cast<std::int32_t>(height);
        for (std::uint32_t m = 1; m < mipLevels; ++m) {
            VkImageMemoryBarrier prevToSrc{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                img.image, {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1, 0, 1}};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &prevToSrc);

            const std::int32_t nextW = std::max(1, mipW / 2);
            const std::int32_t nextH = std::max(1, mipH / 2);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 0, 1};
            blit.srcOffsets[1] = {mipW, mipH, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            blit.dstOffsets[1] = {nextW, nextH, 1};
            vkCmdBlitImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

            VkImageMemoryBarrier prevToRead{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                img.image, {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1, 0, 1}};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &prevToRead);
            mipW = nextW;
            mipH = nextH;
        }
        VkImageMemoryBarrier lastToRead{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            img.image, {VK_IMAGE_ASPECT_COLOR_BIT, mipLevels - 1u, 1, 0, 1}};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &lastToRead);
        ok = (vkEndCommandBuffer(cmd) == VK_SUCCESS);
    }
    if (ok) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        ok = (vkQueueSubmit(device.graphicsQueue(), 1, &si, VK_NULL_HANDLE) == VK_SUCCESS) &&
             (vkQueueWaitIdle(device.graphicsQueue()) == VK_SUCCESS);
    }
    vkFreeCommandBuffers(device.handle(), commandPool.handle(), 1, &cmd);
    if (!ok) {
        cleanupImg();
        error = "GPU upload/blit failed for 2D material texture.";
        return false;
    }
    outImageIdx = images_.size();
    images_.push_back(img);
    return true;
}

bool MaterialTextureManager::initialize(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    std::uint32_t maxMaterialSets,
    std::string& error
) {
    destroy();
    device_ = device.handle();
    std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
    for (std::uint32_t b = 0; b < 3u; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0,
        static_cast<std::uint32_t>(bindings.size()), bindings.data()
    };
    if (vkCreateDescriptorSetLayout(device_, &dslInfo, nullptr, &layout_) != VK_SUCCESS) {
        error = "vkCreateDescriptorSetLayout failed for PBR material textures.";
        return false;
    }

    const std::uint32_t totalSets = std::max<std::uint32_t>(maxMaterialSets + 1u, 64u);
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, totalSets * 3u};
    VkDescriptorPoolCreateInfo poolInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0,
        totalSets, 1u, &poolSize
    };
    if (vkCreateDescriptorPool(device_, &poolInfo, nullptr, &pool_) != VK_SUCCESS) {
        error = "vkCreateDescriptorPool failed for PBR material textures.";
        return false;
    }

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.maxLod = 12.0f;
    if (vkCreateSampler(device_, &sci, nullptr, &sampler_) != VK_SUCCESS) {
        error = "vkCreateSampler failed for PBR material textures.";
        return false;
    }

    const std::array<std::uint8_t, 4> whitePx{255u, 255u, 255u, 255u};
    const std::array<std::uint8_t, 4> flatNormPx{128u, 128u, 255u, 255u};
    std::size_t whiteIdx = 0;
    std::size_t normIdx = 0;
    if (!uploadRgbaTexture2D(device, commandPool, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM, whitePx, whiteIdx, error) ||
        !uploadRgbaTexture2D(device, commandPool, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM, flatNormPx, normIdx, error)) {
        return false;
    }

    VkDescriptorSetAllocateInfo allocInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
        pool_, 1u, &layout_
    };
    if (vkAllocateDescriptorSets(device_, &allocInfo, &default_set_) != VK_SUCCESS) {
        error = "vkAllocateDescriptorSets failed for default PBR material set.";
        return false;
    }
    const std::array<VkDescriptorImageInfo, 3> defImgs{{
        {sampler_, images_[whiteIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, images_[whiteIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, images_[normIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
    }};
    std::array<VkWriteDescriptorSet, 3> writes{};
    for (std::uint32_t b = 0; b < 3u; ++b) {
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = default_set_;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1u;
        writes[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[b].pImageInfo = &defImgs[b];
    }
    vkUpdateDescriptorSets(device_, 3u, writes.data(), 0, nullptr);

    // Upload seamless procedural maple bark albedo + roughness + normal map into the existing PBR material layout.
    const auto barkTex = offroad::world::buildProceduralMapleBarkTextures(512u, 0xB4A7C13Du);
    std::size_t barkAlbedoIdx = 0u;
    std::size_t barkMrIdx = 0u;
    std::size_t barkNormIdx = 0u;
    if (uploadRgbaTexture2D(device, commandPool, barkTex.width, barkTex.height, VK_FORMAT_R8G8B8A8_SRGB, barkTex.albedo_rgba, barkAlbedoIdx, error) &&
        uploadRgbaTexture2D(device, commandPool, barkTex.width, barkTex.height, VK_FORMAT_R8G8B8A8_UNORM, barkTex.metallic_roughness_rgba, barkMrIdx, error) &&
        uploadRgbaTexture2D(device, commandPool, barkTex.width, barkTex.height, VK_FORMAT_R8G8B8A8_UNORM, barkTex.normal_rgba, barkNormIdx, error)) {
        VkDescriptorSetAllocateInfo barkAlloc{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
            pool_, 1u, &layout_
        };
        if (vkAllocateDescriptorSets(device_, &barkAlloc, &tree_bark_set_) == VK_SUCCESS) {
            const std::array<VkDescriptorImageInfo, 3> barkImgs{{
                {sampler_, images_[barkAlbedoIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {sampler_, images_[barkMrIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {sampler_, images_[barkNormIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
            }};
            std::array<VkWriteDescriptorSet, 3> barkWrites{};
            for (std::uint32_t b = 0; b < 3u; ++b) {
                barkWrites[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                barkWrites[b].dstSet = tree_bark_set_;
                barkWrites[b].dstBinding = b;
                barkWrites[b].descriptorCount = 1u;
                barkWrites[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                barkWrites[b].pImageInfo = &barkImgs[b];
            }
            vkUpdateDescriptorSets(device_, 3u, barkWrites.data(), 0, nullptr);
            // hasBaseTex (0x4) | hasMrTex (0x8) | hasNormTex (0x10) | hasPbrFactors (0x20), roughness=1.0 (scaled by MR map), metallic=0
            tree_bark_pbr_flags_ = 0x4u | 0x8u | 0x10u | 0x20u | (255u << 8u);
        }
    }
    return true;
}

bool MaterialTextureManager::uploadVehicleMaterialSets(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    std::string& error
) {
    vehicle_material_sets_.clear();
    vehicle_material_flags_.clear();
    if (asset.materials.empty()) {
        return true;
    }

    std::map<std::pair<std::size_t, bool>, std::size_t> uploadedImageCache;
    auto resolveTextureView = [&](const std::optional<offroad::assets::TextureBinding>& binding,
                                  bool srgb,
                                  VkImageView fallbackView,
                                  bool& outHasTex) -> VkImageView {
        outHasTex = false;
        if (!binding.has_value() || binding->texture_index >= asset.textures.size()) {
            return fallbackView;
        }
        const auto& texRef = asset.textures[binding->texture_index];
        if (!texRef.image_index.has_value() || *texRef.image_index >= asset.images.size()) {
            return fallbackView;
        }
        const std::size_t imgIdx = *texRef.image_index;
        const auto key = std::make_pair(imgIdx, srgb);
        if (const auto it = uploadedImageCache.find(key); it != uploadedImageCache.end()) {
            outHasTex = true;
            return images_[it->second].view;
        }
        const auto& srcImg = asset.images[imgIdx];
        if (srcImg.encoded_bytes.empty()) {
            return fallbackView;
        }
        std::uint32_t w = 0;
        std::uint32_t h = 0;
        std::vector<std::uint8_t> rgba;
        std::string decErr;
        if (!decodePngRgba8(srcImg.encoded_bytes, w, h, rgba, decErr)) {
            std::cerr << "Warning: failed to decode embedded texture '" << srcImg.name << "': " << decErr << '\n';
            return fallbackView;
        }
        std::size_t gpuIdx = 0;
        if (!uploadRgbaTexture2D(
                device,
                commandPool,
                w,
                h,
                srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM,
                rgba,
                gpuIdx,
                error)) {
            return VK_NULL_HANDLE;
        }
        uploadedImageCache.emplace(key, gpuIdx);
        outHasTex = true;
        return images_[gpuIdx].view;
    };

    const VkImageView whiteView = images_[0].view;
    const VkImageView flatNormView = images_[1].view;
    vehicle_material_sets_.resize(asset.materials.size(), VK_NULL_HANDLE);
    vehicle_material_flags_.resize(asset.materials.size(), 0u);

    std::vector<VkDescriptorSetLayout> allocLayouts(asset.materials.size(), layout_);
    VkDescriptorSetAllocateInfo allocInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
        pool_,
        static_cast<std::uint32_t>(asset.materials.size()),
        allocLayouts.data()
    };
    if (vkAllocateDescriptorSets(device_, &allocInfo, vehicle_material_sets_.data()) != VK_SUCCESS) {
        error = "vkAllocateDescriptorSets failed for vehicle PBR materials.";
        return false;
    }

    for (std::size_t mi = 0; mi < asset.materials.size(); ++mi) {
        const auto& mat = asset.materials[mi];
        bool hasBase = false;
        bool hasMr = false;
        bool hasNorm = false;
        const VkImageView baseView = resolveTextureView(mat.base_color_texture, true, whiteView, hasBase);
        if (baseView == VK_NULL_HANDLE) return false;
        const VkImageView mrView = resolveTextureView(mat.metallic_roughness_texture, false, whiteView, hasMr);
        if (mrView == VK_NULL_HANDLE) return false;
        const VkImageView normView = resolveTextureView(mat.normal_texture, false, flatNormView, hasNorm);
        if (normView == VK_NULL_HANDLE) return false;

        vehicle_material_flags_[mi] = packPbrFlags(
            mat.roughness_factor,
            mat.metallic_factor,
            hasBase,
            hasMr,
            hasNorm
        );

        std::cout << "  PBR mat[" << mi << "] '" << mat.name << "': "
                  << "base=" << (hasBase ? "embedded" : "fallback")
                  << " mr=" << (hasMr ? "embedded" : "fallback")
                  << " norm=" << (hasNorm ? "embedded" : "fallback")
                  << " flags=0x" << std::hex << vehicle_material_flags_[mi] << std::dec << '\n';

        const std::array<VkDescriptorImageInfo, 3> imgs{{
            {sampler_, baseView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler_, mrView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler_, normView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
        }};
        std::array<VkWriteDescriptorSet, 3> writes{};
        for (std::uint32_t b = 0; b < 3u; ++b) {
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = vehicle_material_sets_[mi];
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1u;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[b].pImageInfo = &imgs[b];
        }
        vkUpdateDescriptorSets(device_, 3u, writes.data(), 0, nullptr);
    }
    return true;
}

TextureArray2DGpu::~TextureArray2DGpu() {
    destroy();
}

TextureArray2DGpu::TextureArray2DGpu(TextureArray2DGpu&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , image_(std::exchange(other.image_, VK_NULL_HANDLE))
    , memory_(std::exchange(other.memory_, VK_NULL_HANDLE))
    , image_view_(std::exchange(other.image_view_, VK_NULL_HANDLE))
    , sampler_(std::exchange(other.sampler_, VK_NULL_HANDLE)) {}

TextureArray2DGpu& TextureArray2DGpu::operator=(TextureArray2DGpu&& other) noexcept {
    if (this != &other) {
        destroy();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        image_ = std::exchange(other.image_, VK_NULL_HANDLE);
        memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
        image_view_ = std::exchange(other.image_view_, VK_NULL_HANDLE);
        sampler_ = std::exchange(other.sampler_, VK_NULL_HANDLE);
    }
    return *this;
}

void TextureArray2DGpu::destroy() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (sampler_ != VK_NULL_HANDLE) vkDestroySampler(device_, sampler_, nullptr);
        if (image_view_ != VK_NULL_HANDLE) vkDestroyImageView(device_, image_view_, nullptr);
        if (memory_ != VK_NULL_HANDLE) vkFreeMemory(device_, memory_, nullptr);
        if (image_ != VK_NULL_HANDLE) vkDestroyImage(device_, image_, nullptr);
    }
    device_ = VK_NULL_HANDLE;
    image_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    image_view_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
}

bool TextureArray2DGpu::uploadR8UnormArray(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t layerCount,
    std::span<const std::uint8_t> combinedPixels,
    std::string& error
) {
    destroy();
    if (width == 0u || height == 0u || layerCount == 0u) {
        error = "Invalid dimensions for R8_UNORM 2D texture array.";
        return false;
    }
    const VkDeviceSize layerBytes = static_cast<VkDeviceSize>(width) * height;
    if (combinedPixels.size() != static_cast<std::size_t>(layerBytes) * layerCount) {
        error = "Pixel buffer size mismatch for R8_UNORM 2D texture array.";
        return false;
    }

    device_ = device.handle();

    VkImageCreateInfo imgInfo{};
    imgInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imgInfo.imageType = VK_IMAGE_TYPE_2D;
    imgInfo.format = VK_FORMAT_R8_UNORM;
    imgInfo.extent = {width, height, 1u};
    imgInfo.mipLevels = 1u;
    imgInfo.arrayLayers = layerCount;
    imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &imgInfo, nullptr, &image_) != VK_SUCCESS) {
        destroy();
        error = "Error creating treadHeightArrayGpu image.";
        return false;
    }

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(device_, image_, &memReq);
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(device.physicalDevice(), &memProps);
    std::optional<std::uint32_t> memType;
    for (std::uint32_t mi = 0; mi < memProps.memoryTypeCount; ++mi) {
        if ((memReq.memoryTypeBits & (1u << mi)) != 0u &&
            (memProps.memoryTypes[mi].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            memType = mi;
            break;
        }
    }
    if (!memType.has_value()) {
        destroy();
        error = "Error finding memory type for treadHeightArrayGpu.";
        return false;
    }
    VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, memReq.size, *memType};
    if (vkAllocateMemory(device_, &allocInfo, nullptr, &memory_) != VK_SUCCESS ||
        vkBindImageMemory(device_, image_, memory_, 0) != VK_SUCCESS) {
        destroy();
        error = "Error allocating/binding treadHeightArrayGpu memory.";
        return false;
    }

    auto stgRes = VulkanBuffer::createHostVisibleWithData(
        device,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        combinedPixels
    );
    if (stgRes.status != BufferUploadStatus::Succeeded || !stgRes.buffer) {
        destroy();
        error = "Error creating treadHeightArrayGpu staging buffer: " + stgRes.error;
        return false;
    }

    VkCommandBufferAllocateInfo cbAi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commandPool.handle(), VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer upCmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &cbAi, &upCmd) != VK_SUCCESS) {
        destroy();
        error = "Error allocating command buffer for treadHeightArrayGpu.";
        return false;
    }

    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    bool upOk = (vkBeginCommandBuffer(upCmd, &cbi) == VK_SUCCESS);
    if (upOk) {
        VkImageMemoryBarrier toDst{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            image_,
            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layerCount}
        };
        vkCmdPipelineBarrier(upCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &toDst);
        std::vector<VkBufferImageCopy> copies(layerCount);
        for (std::uint32_t li = 0; li < layerCount; ++li) {
            copies[li].bufferOffset = static_cast<VkDeviceSize>(li) * layerBytes;
            copies[li].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, li, 1u};
            copies[li].imageExtent = {width, height, 1u};
        }
        vkCmdCopyBufferToImage(upCmd, stgRes.buffer->handle(), image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<std::uint32_t>(copies.size()), copies.data());
        VkImageMemoryBarrier toRead{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            image_,
            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layerCount}
        };
        vkCmdPipelineBarrier(upCmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &toRead);
        upOk = (vkEndCommandBuffer(upCmd) == VK_SUCCESS);
    }
    if (upOk) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &upCmd, 0, nullptr};
        upOk = (vkQueueSubmit(device.graphicsQueue(), 1, &si, VK_NULL_HANDLE) == VK_SUCCESS) &&
               (vkQueueWaitIdle(device.graphicsQueue()) == VK_SUCCESS);
    }
    vkFreeCommandBuffers(device_, commandPool.handle(), 1, &upCmd);
    if (!upOk) {
        destroy();
        error = "Error uploading treadHeightArrayGpu.";
        return false;
    }

    VkImageViewCreateInfo ivInfo{
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
        image_, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8_UNORM,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layerCount}
    };
    if (vkCreateImageView(device_, &ivInfo, nullptr, &image_view_) != VK_SUCCESS) {
        destroy();
        error = "Error creating treadHeightArrayGpu image view.";
        return false;
    }

    VkSamplerCreateInfo sInfo{};
    sInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sInfo.magFilter = VK_FILTER_LINEAR;
    sInfo.minFilter = VK_FILTER_LINEAR;
    sInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(device_, &sInfo, nullptr, &sampler_) != VK_SUCCESS) {
        destroy();
        error = "Error creating treadHeightArrayGpu sampler.";
        return false;
    }
    return true;
}

} // namespace offroad::renderer
