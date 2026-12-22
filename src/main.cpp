#include "app/BenchmarkRunner.hpp"
#include "assets/AssetModel.hpp"
#include "assets/GlbLoader.hpp"
#include "audio/AudioSystem.hpp"
#include "core/CliOptions.hpp"
#include "core/Config.hpp"
#include "physics/PhysicsWorld.hpp"
#include "platform/Window.hpp"
#include "renderer/FpsCounter.hpp"
#include "renderer/FreeFlyCamera.hpp"
#include "renderer/StaticMeshMath.hpp"
#include "renderer/VulkanBuffer.hpp"
#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDepthImage.hpp"
#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanDevicePlan.hpp"
#include "renderer/VulkanFrameExecutor.hpp"
#include "renderer/VulkanFrameSync.hpp"
#include "renderer/VulkanGpuSelector.hpp"
#include "renderer/VulkanInstance.hpp"
#include "renderer/VulkanGrassDeformMask.hpp"
#include "renderer/VulkanGrassPipeline.hpp"
#include "renderer/VulkanMeshPipeline.hpp"
#include "renderer/VulkanOverlayPipeline.hpp"
#include "renderer/VulkanShadowMap.hpp"
#include "renderer/VulkanShadowPipeline.hpp"
#include "renderer/VulkanMudPipeline.hpp"
#include "renderer/VulkanPrecipitationPipeline.hpp"
#include "renderer/VulkanSmokePipeline.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"
#include "renderer/VulkanQueueSelector.hpp"
#include "renderer/VulkanSurface.hpp"
#include "renderer/VulkanSwapchain.hpp"
#include "renderer/VulkanSwapchainImageViews.hpp"
#include "renderer/VulkanTrackMask.hpp"
#include "renderer/VulkanWaterPipeline.hpp"
#include "renderer/VulkanWaterSim.hpp"
#include "vehicle/VehicleHierarchy.hpp"
#include "vehicle/VehicleSpec.hpp"
#include "vehicle/WheelTreadBaker.hpp"
#include "world/DirtClodSystem.hpp"
#include "world/ProceduralBoulder.hpp"
#include "world/ProceduralTreeMesh.hpp"
#include "world/TreeFractureSystem.hpp"
#include "world/ExhaustSmokeSystem.hpp"
#include "world/TireMudSystem.hpp"
#include "world/GrassSystem.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/PrecipitationSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/TerrainGenerator.hpp"
#include "world/TerrainMeshBuilder.hpp"
#include "world/WaterMeshBuilder.hpp"
#include "world/TireTrackSystem.hpp"
#include "world/WindSystem.hpp"

#include <SDL3/SDL.h>
#include <png.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::filesystem::path resolveBaseRelativePath(const std::filesystem::path& relative) {
    if (const char* basePath = SDL_GetBasePath()) {
        return std::filesystem::path(basePath) / relative;
    }
    return relative;
}

std::filesystem::path resolveDefaultConfigPath() {
    return resolveBaseRelativePath(std::filesystem::path("config") / "default_settings.json");
}

std::filesystem::path resolveDefaultAssetPath() {
    return resolveBaseRelativePath(
        std::filesystem::path("assets") / "vegetation" / "tree_conifer_lowpoly.glb"
    );
}

std::filesystem::path resolveShaderPath(const char* filename) {
    return resolveBaseRelativePath(std::filesystem::path("shaders") / filename);
}

struct FramePacingTracker {
    static constexpr std::size_t kMaxSamples = 256;
    static constexpr double kWindowSeconds = 1.0;

    std::array<double, kMaxSamples> delta_ms_samples{};
    std::size_t sample_count = 0;
    double window_elapsed_sec = 0.0;
    double delta_min_ms = 0.0;
    double delta_max_ms = 0.0;
    double delta_sum_ms = 0.0;
    std::uint32_t out_of_band_frames = 0;

    std::array<std::uint32_t, 4> substep_hist{}; // 0, 1, 2, >=3
    std::uint32_t sim_frames = 0;
    float alpha_min = 1.0f;
    float alpha_max = 0.0f;
    float prev_alpha = 0.0f;
    float max_alpha_jump = 0.0f;
    bool has_prev_alpha = false;

    std::uint32_t timed_render_frames = 0;
    double wait_fence_sum = 0.0, wait_fence_max = 0.0;
    double acquire_sum = 0.0, acquire_max = 0.0;
    double wait_image_sum = 0.0, wait_image_max = 0.0;
    double record_sum = 0.0, record_max = 0.0;
    double submit_sum = 0.0, submit_max = 0.0;
    double present_sum = 0.0, present_max = 0.0;

    void reset() noexcept {
        sample_count = 0;
        window_elapsed_sec = 0.0;
        delta_min_ms = 0.0;
        delta_max_ms = 0.0;
        delta_sum_ms = 0.0;
        out_of_band_frames = 0;
        substep_hist.fill(0);
        sim_frames = 0;
        alpha_min = 1.0f;
        alpha_max = 0.0f;
        prev_alpha = 0.0f;
        max_alpha_jump = 0.0f;
        has_prev_alpha = false;
        timed_render_frames = 0;
        wait_fence_sum = 0.0; wait_fence_max = 0.0;
        acquire_sum = 0.0; acquire_max = 0.0;
        wait_image_sum = 0.0; wait_image_max = 0.0;
        record_sum = 0.0; record_max = 0.0;
        submit_sum = 0.0; submit_max = 0.0;
        present_sum = 0.0; present_max = 0.0;
    }

    void recordLoopSample(
        double deltaSeconds,
        bool simActive,
        std::uint32_t substepsExecuted,
        float interpAlpha
    ) noexcept {
        const double deltaMs = deltaSeconds * 1000.0;
        if (sample_count == 0) {
            delta_min_ms = deltaMs;
            delta_max_ms = deltaMs;
        } else {
            delta_min_ms = std::min(delta_min_ms, deltaMs);
            delta_max_ms = std::max(delta_max_ms, deltaMs);
        }
        delta_sum_ms += deltaMs;
        window_elapsed_sec += deltaSeconds;
        if (deltaMs < 14.0 || deltaMs > 19.0) {
            ++out_of_band_frames;
        }
        if (sample_count < kMaxSamples) {
            delta_ms_samples[sample_count++] = deltaMs;
        }

        if (simActive) {
            const std::size_t bin = std::min<std::size_t>(substepsExecuted, 3);
            ++substep_hist[bin];
            if (sim_frames == 0) {
                alpha_min = interpAlpha;
                alpha_max = interpAlpha;
            } else {
                alpha_min = std::min(alpha_min, interpAlpha);
                alpha_max = std::max(alpha_max, interpAlpha);
            }
            if (has_prev_alpha) {
                max_alpha_jump = std::max(max_alpha_jump, std::abs(interpAlpha - prev_alpha));
            }
            prev_alpha = interpAlpha;
            has_prev_alpha = true;
            ++sim_frames;
        }
    }

    void recordRenderTimings(const offroad::renderer::FramePhaseTimingsMs& t) noexcept {
        if (!t.valid) {
            return;
        }
        ++timed_render_frames;
        wait_fence_sum += t.wait_fence_ms;
        wait_fence_max = std::max(wait_fence_max, t.wait_fence_ms);
        acquire_sum += t.acquire_image_ms;
        acquire_max = std::max(acquire_max, t.acquire_image_ms);
        wait_image_sum += t.wait_image_ms;
        wait_image_max = std::max(wait_image_max, t.wait_image_ms);
        record_sum += t.record_commands_ms;
        record_max = std::max(record_max, t.record_commands_ms);
        submit_sum += t.queue_submit_ms;
        submit_max = std::max(submit_max, t.queue_submit_ms);
        present_sum += t.queue_present_ms;
        present_max = std::max(present_max, t.queue_present_ms);
    }

    void maybeFlushAndPrint(std::uint32_t fpsDisplayed, const char* camLabel) {
        if (sample_count == 0 || (window_elapsed_sec < kWindowSeconds && sample_count < kMaxSamples)) {
            return;
        }

        std::sort(delta_ms_samples.begin(), delta_ms_samples.begin() + static_cast<std::ptrdiff_t>(sample_count));
        const std::size_t p95Idx = std::min(
            sample_count - 1,
            static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(sample_count))) - 1
        );
        const double p95Ms = delta_ms_samples[p95Idx];
        const double avgMs = delta_sum_ms / static_cast<double>(sample_count);

        std::cout << std::fixed << std::setprecision(2)
                  << "[FramePacing] n=" << sample_count
                  << " fps=" << fpsDisplayed
                  << " cam=" << (camLabel ? camLabel : "?")
                  << " dt_ms(min/avg/p95/max)=" << delta_min_ms << "/" << avgMs << "/" << p95Ms << "/" << delta_max_ms
                  << " out_[14,19]=" << out_of_band_frames
                  << " substeps(0/1/2/3+)=" << substep_hist[0] << "/" << substep_hist[1] << "/" << substep_hist[2] << "/" << substep_hist[3];

        if (sim_frames > 0) {
            std::cout << std::setprecision(3)
                      << " alpha(min/max/maxJump)=" << alpha_min << "/" << alpha_max << "/" << max_alpha_jump;
        } else {
            std::cout << " alpha=paused";
        }

        if (timed_render_frames > 0) {
            const double invN = 1.0 / static_cast<double>(timed_render_frames);
            std::cout << std::setprecision(2)
                      << " | vk_ms(avg/max) waitFence=" << (wait_fence_sum * invN) << "/" << wait_fence_max
                      << " acq=" << (acquire_sum * invN) << "/" << acquire_max
                      << " waitImg=" << (wait_image_sum * invN) << "/" << wait_image_max
                      << " rec=" << (record_sum * invN) << "/" << record_max
                      << " sub=" << (submit_sum * invN) << "/" << submit_max
                      << " pres=" << (present_sum * invN) << "/" << present_max;
        }
        std::cout << '\n';
        reset();
    }
};

enum class VehicleLightRole {
    None,
    BodyPaint,
    Glass,
    ChromeRim,
    TireRubber,
    BrakeTail,
    Reverse,
    AmberTurn,
    Headlight
};

VehicleLightRole classifyVehicleLightMaterial(std::string_view materialName) noexcept {
    if (materialName == "Mat_Headlights") {
        return VehicleLightRole::Headlight;
    }
    if (materialName == "Mat_Body_Olive") {
        return VehicleLightRole::BodyPaint;
    }
    if (materialName == "Mat_Glass_Dark") {
        return VehicleLightRole::Glass;
    }
    if (materialName == "Mat_Wheel_Rim") {
        return VehicleLightRole::ChromeRim;
    }
    if (materialName == "Mat_Tire_Rubber") {
        return VehicleLightRole::TireRubber;
    }
    if (materialName == "Mat_TailLights") {
        return VehicleLightRole::BrakeTail;
    }
    if (materialName == "Mat_Reverse_Light") {
        return VehicleLightRole::Reverse;
    }
    if (materialName == "Mat_Amber_Lights") {
        return VehicleLightRole::AmberTurn;
    }
    return VehicleLightRole::None;
}

struct UploadedPrimitive {
    offroad::renderer::VulkanBuffer vertex_buffer;
    offroad::renderer::VulkanBuffer index_buffer;
    std::uint32_t index_count = 0;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::optional<std::size_t> vehicle_node_index;
    bool double_sided = false;
    bool host_visible_direct = false;
    bool batched_device_local = false;
    std::uint64_t vertex_hash = 0;
    std::uint64_t index_hash = 0;
    bool is_terrain = false;
    VehicleLightRole light_role = VehicleLightRole::None;
    std::uint32_t wheel_axis_mode = 0;
    VkDescriptorSet material_descriptor_set = VK_NULL_HANDLE;
    std::uint32_t pbr_flags = 0;
    bool is_tree_template = false;
};

struct MaterialGpuBundle {
    struct GpuImage2D {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    VkDevice device = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSet default_set = VK_NULL_HANDLE;
    VkDescriptorSet tree_bark_set = VK_NULL_HANDLE;
    std::uint32_t tree_bark_pbr_flags = 0u;
    std::vector<GpuImage2D> images;
    std::vector<VkDescriptorSet> vehicle_material_sets;
    std::vector<std::uint32_t> vehicle_material_flags;

    void reset() noexcept {
        if (device == VK_NULL_HANDLE) {
            return;
        }
        if (sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device, sampler, nullptr);
            sampler = VK_NULL_HANDLE;
        }
        for (const auto& im : images) {
            if (im.view != VK_NULL_HANDLE) vkDestroyImageView(device, im.view, nullptr);
            if (im.image != VK_NULL_HANDLE) vkDestroyImage(device, im.image, nullptr);
            if (im.memory != VK_NULL_HANDLE) vkFreeMemory(device, im.memory, nullptr);
        }
        images.clear();
        if (pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, pool, nullptr);
            pool = VK_NULL_HANDLE;
        }
        if (layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, layout, nullptr);
            layout = VK_NULL_HANDLE;
        }
        default_set = VK_NULL_HANDLE;
        tree_bark_set = VK_NULL_HANDLE;
        tree_bark_pbr_flags = 0u;
        vehicle_material_sets.clear();
        vehicle_material_flags.clear();
        device = VK_NULL_HANDLE;
    }

    ~MaterialGpuBundle() { reset(); }
};

struct PngMemCursor {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    std::size_t offset = 0;
};

void pngMemReadCallback(png_structp pngPtr, png_bytep dst, png_size_t len) {
    auto* c = static_cast<PngMemCursor*>(png_get_io_ptr(pngPtr));
    if (c == nullptr || c->offset + len > c->size) {
        png_error(pngPtr, "Unexpected EOF in PNG buffer");
    }
    std::memcpy(dst, c->data + c->offset, len);
    c->offset += len;
}

bool decodePngWithHandles(
    png_structp pngPtr,
    png_infop infoPtr,
    PngMemCursor& cursor,
    std::uint32_t& outWidth,
    std::uint32_t& outHeight,
    std::vector<std::uint8_t>& outRgba,
    std::string& error
) {
    if (setjmp(png_jmpbuf(pngPtr))) {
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
    if (w == 0 || h == 0) {
        error = "Decoded PNG has zero dimensions.";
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
    std::vector<png_bytep> rowPtrs(static_cast<std::size_t>(h));
    for (png_uint_32 y = 0; y < h; ++y) {
        rowPtrs[y] = outRgba.data() + static_cast<std::size_t>(y) * rowBytes;
    }
    png_read_image(pngPtr, rowPtrs.data());
    outWidth = static_cast<std::uint32_t>(w);
    outHeight = static_cast<std::uint32_t>(h);
    return true;
}

bool decodePngRgba8(
    std::span<const std::uint8_t> bytes,
    std::uint32_t& outWidth,
    std::uint32_t& outHeight,
    std::vector<std::uint8_t>& outRgba,
    std::string& error
) {
    if (bytes.size() < 8 || png_sig_cmp(bytes.data(), 0, 8) != 0) {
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
    PngMemCursor cursor{bytes.data(), bytes.size(), 0};
    const bool ok = decodePngWithHandles(pngPtr, infoPtr, cursor, outWidth, outHeight, outRgba, error);
    png_destroy_read_struct(&pngPtr, &infoPtr, nullptr);
    return ok;
}

bool uploadRgbaTexture2D(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    std::uint32_t width,
    std::uint32_t height,
    VkFormat format,
    std::span<const std::uint8_t> rgbaBytes,
    MaterialGpuBundle& bundle,
    std::size_t& outImageIdx,
    std::string& error
) {
    const std::uint32_t mipLevels = (width > 1u || height > 1u)
        ? (static_cast<std::uint32_t>(std::floor(std::log2(static_cast<double>(std::max(width, height))))) + 1u)
        : 1u;
    auto stagingRes = offroad::renderer::VulkanBuffer::createHostVisibleWithData(
        device,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        rgbaBytes
    );
    if (stagingRes.status != offroad::renderer::BufferUploadStatus::Succeeded || !stagingRes.buffer) {
        error = "Staging buffer failed for 2D texture: " + stagingRes.error;
        return false;
    }

    MaterialGpuBundle::GpuImage2D img{};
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
    outImageIdx = bundle.images.size();
    bundle.images.push_back(img);
    return true;
}

std::uint32_t packPbrFlags(
    float roughnessFactor,
    float metallicFactor,
    bool hasBaseTex,
    bool hasMrTex,
    bool hasNormTex
) noexcept {
    const std::uint32_t rByte = static_cast<std::uint32_t>(std::lround(std::clamp(roughnessFactor, 0.0f, 1.0f) * 255.0f)) & 0xFFu;
    const std::uint32_t mByte = static_cast<std::uint32_t>(std::lround(std::clamp(metallicFactor, 0.0f, 1.0f) * 255.0f)) & 0xFFu;
    return 0x20u
        | (hasBaseTex ? 0x4u : 0u)
        | (hasMrTex ? 0x8u : 0u)
        | (hasNormTex ? 0x10u : 0u)
        | (rByte << 8u)
        | (mByte << 16u);
}

bool initMaterialDescriptorLayoutAndDefaults(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    std::uint32_t maxMaterialSets,
    MaterialGpuBundle& bundle,
    std::string& error
) {
    bundle.device = device.handle();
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
    if (vkCreateDescriptorSetLayout(bundle.device, &dslInfo, nullptr, &bundle.layout) != VK_SUCCESS) {
        error = "vkCreateDescriptorSetLayout failed for PBR material textures.";
        return false;
    }

    const std::uint32_t totalSets = std::max<std::uint32_t>(maxMaterialSets + 1u, 64u);
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, totalSets * 3u};
    VkDescriptorPoolCreateInfo poolInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0,
        totalSets, 1u, &poolSize
    };
    if (vkCreateDescriptorPool(bundle.device, &poolInfo, nullptr, &bundle.pool) != VK_SUCCESS) {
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
    if (vkCreateSampler(bundle.device, &sci, nullptr, &bundle.sampler) != VK_SUCCESS) {
        error = "vkCreateSampler failed for PBR material textures.";
        return false;
    }

    const std::array<std::uint8_t, 4> whitePx{255u, 255u, 255u, 255u};
    const std::array<std::uint8_t, 4> flatNormPx{128u, 128u, 255u, 255u};
    std::size_t whiteIdx = 0;
    std::size_t normIdx = 0;
    if (!uploadRgbaTexture2D(device, commandPool, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM, whitePx, bundle, whiteIdx, error) ||
        !uploadRgbaTexture2D(device, commandPool, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM, flatNormPx, bundle, normIdx, error)) {
        return false;
    }

    VkDescriptorSetAllocateInfo allocInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
        bundle.pool, 1u, &bundle.layout
    };
    if (vkAllocateDescriptorSets(bundle.device, &allocInfo, &bundle.default_set) != VK_SUCCESS) {
        error = "vkAllocateDescriptorSets failed for default PBR material set.";
        return false;
    }
    const std::array<VkDescriptorImageInfo, 3> defImgs{{
        {bundle.sampler, bundle.images[whiteIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {bundle.sampler, bundle.images[whiteIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {bundle.sampler, bundle.images[normIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
    }};
    std::array<VkWriteDescriptorSet, 3> writes{};
    for (std::uint32_t b = 0; b < 3u; ++b) {
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = bundle.default_set;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1u;
        writes[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[b].pImageInfo = &defImgs[b];
    }
    vkUpdateDescriptorSets(bundle.device, 3u, writes.data(), 0, nullptr);

    // Upload seamless procedural maple bark albedo + roughness + normal map into the existing PBR material layout.
    const auto barkTex = offroad::world::buildProceduralMapleBarkTextures(512u, 0xB4A7C13Du);
    std::size_t barkAlbedoIdx = 0u;
    std::size_t barkMrIdx = 0u;
    std::size_t barkNormIdx = 0u;
    if (uploadRgbaTexture2D(device, commandPool, barkTex.width, barkTex.height, VK_FORMAT_R8G8B8A8_SRGB, barkTex.albedo_rgba, bundle, barkAlbedoIdx, error) &&
        uploadRgbaTexture2D(device, commandPool, barkTex.width, barkTex.height, VK_FORMAT_R8G8B8A8_UNORM, barkTex.metallic_roughness_rgba, bundle, barkMrIdx, error) &&
        uploadRgbaTexture2D(device, commandPool, barkTex.width, barkTex.height, VK_FORMAT_R8G8B8A8_UNORM, barkTex.normal_rgba, bundle, barkNormIdx, error)) {
        VkDescriptorSetAllocateInfo barkAlloc{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
            bundle.pool, 1u, &bundle.layout
        };
        if (vkAllocateDescriptorSets(bundle.device, &barkAlloc, &bundle.tree_bark_set) == VK_SUCCESS) {
            const std::array<VkDescriptorImageInfo, 3> barkImgs{{
                {bundle.sampler, bundle.images[barkAlbedoIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {bundle.sampler, bundle.images[barkMrIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {bundle.sampler, bundle.images[barkNormIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
            }};
            std::array<VkWriteDescriptorSet, 3> barkWrites{};
            for (std::uint32_t b = 0; b < 3u; ++b) {
                barkWrites[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                barkWrites[b].dstSet = bundle.tree_bark_set;
                barkWrites[b].dstBinding = b;
                barkWrites[b].descriptorCount = 1u;
                barkWrites[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                barkWrites[b].pImageInfo = &barkImgs[b];
            }
            vkUpdateDescriptorSets(bundle.device, 3u, barkWrites.data(), 0, nullptr);
            // hasBaseTex (0x4) | hasMrTex (0x8) | hasNormTex (0x10) | hasPbrFactors (0x20), roughness=1.0 (scaled by MR map), metallic=0
            bundle.tree_bark_pbr_flags = 0x4u | 0x8u | 0x10u | 0x20u | (255u << 8u);
        }
    }
    return true;
}

bool uploadVehicleMaterialSets(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    MaterialGpuBundle& bundle,
    std::string& error
) {
    bundle.vehicle_material_sets.clear();
    bundle.vehicle_material_flags.clear();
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
            return bundle.images[it->second].view;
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
                bundle,
                gpuIdx,
                error)) {
            return VK_NULL_HANDLE;
        }
        uploadedImageCache.emplace(key, gpuIdx);
        outHasTex = true;
        return bundle.images[gpuIdx].view;
    };

    const VkImageView whiteView = bundle.images[0].view;
    const VkImageView flatNormView = bundle.images[1].view;
    bundle.vehicle_material_sets.resize(asset.materials.size(), VK_NULL_HANDLE);
    bundle.vehicle_material_flags.resize(asset.materials.size(), 0u);

    std::vector<VkDescriptorSetLayout> allocLayouts(asset.materials.size(), bundle.layout);
    VkDescriptorSetAllocateInfo allocInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
        bundle.pool,
        static_cast<std::uint32_t>(asset.materials.size()),
        allocLayouts.data()
    };
    if (vkAllocateDescriptorSets(bundle.device, &allocInfo, bundle.vehicle_material_sets.data()) != VK_SUCCESS) {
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

        bundle.vehicle_material_flags[mi] = packPbrFlags(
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
                  << " flags=0x" << std::hex << bundle.vehicle_material_flags[mi] << std::dec << '\n';

        const std::array<VkDescriptorImageInfo, 3> imgs{{
            {bundle.sampler, baseView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {bundle.sampler, mrView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {bundle.sampler, normView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
        }};
        std::array<VkWriteDescriptorSet, 3> writes{};
        for (std::uint32_t b = 0; b < 3u; ++b) {
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = bundle.vehicle_material_sets[mi];
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1u;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[b].pImageInfo = &imgs[b];
        }
        vkUpdateDescriptorSets(bundle.device, 3u, writes.data(), 0, nullptr);
    }
    return true;
}

std::string formatMemoryPropertyFlags(VkMemoryPropertyFlags flags) {
    std::string out;
    auto append = [&out](const char* name) {
        if (!out.empty()) {
            out += '|';
        }
        out += name;
    };
    if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) append("DEVICE_LOCAL");
    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) append("HOST_VISIBLE");
    if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) append("HOST_COHERENT");
    if (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) append("HOST_CACHED");
    if (flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) append("LAZILY_ALLOCATED");
    if (out.empty()) {
        out = "NONE";
    }
    return out;
}

std::uint64_t fnv1a64(std::span<const std::byte> bytes) noexcept {
    std::uint64_t hash = 14695981039346656037ull;
    for (std::byte b : bytes) {
        hash ^= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(b));
        hash *= 1099511628211ull;
    }
    return hash;
}

[[noreturn]] void terminateFatalInFlight(const std::string& message) {
    std::cerr << "Fatal Vulkan in-flight synchronization failure: " << message << '\n' << std::flush;
    std::cout << std::flush;
    std::_Exit(EXIT_FAILURE);
}

bool uploadIndexedMeshToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    std::span<const offroad::assets::AssetVertex> vertices,
    std::span<const std::uint32_t> indices,
    const std::array<float, 4>& baseColor,
    const std::array<float, 16>& modelMatrix,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    std::optional<std::size_t> vehicleNodeIndex = std::nullopt,
    bool doubleSided = false,
    bool hostVisibleDirect = false,
    bool allowReadback = false,
    VehicleLightRole lightRole = VehicleLightRole::None,
    std::uint32_t wheelAxisMode = 0
) {
    if (vertices.empty() || indices.empty()) {
        return true;
    }

    const VkBufferUsageFlags extraUsage = allowReadback
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
        : 0u;
    const auto vertexBytes = std::as_bytes(vertices);
    const auto vertexSpan = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(vertexBytes.data()),
        vertexBytes.size()
    );
    auto vertexUpload = hostVisibleDirect
        ? offroad::renderer::VulkanBuffer::createHostVisibleWithData(
              device,
              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
              vertexSpan
          )
        : offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
              device,
              commandPool,
              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
              vertexSpan
          );
    if (vertexUpload.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(vertexUpload.error);
    }
    if (vertexUpload.status != offroad::renderer::BufferUploadStatus::Succeeded || !vertexUpload.buffer) {
        error = "Vertex buffer upload failed: " + vertexUpload.error;
        return false;
    }

    const auto indexBytes = std::as_bytes(indices);
    const auto indexSpan = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(indexBytes.data()),
        indexBytes.size()
    );
    auto indexUpload = hostVisibleDirect
        ? offroad::renderer::VulkanBuffer::createHostVisibleWithData(
              device,
              VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
              indexSpan
          )
        : offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
              device,
              commandPool,
              VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
              indexSpan
          );
    if (indexUpload.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(indexUpload.error);
    }
    if (indexUpload.status != offroad::renderer::BufferUploadStatus::Succeeded || !indexUpload.buffer) {
        error = "Index buffer upload failed: " + indexUpload.error;
        return false;
    }

    outPrimitives.push_back(UploadedPrimitive{
        std::move(*vertexUpload.buffer),
        std::move(*indexUpload.buffer),
        static_cast<std::uint32_t>(indices.size()),
        baseColor,
        modelMatrix,
        vehicleNodeIndex,
        doubleSided,
        hostVisibleDirect,
        false,
        fnv1a64(vertexBytes),
        fnv1a64(indexBytes),
        false,
        lightRole,
        wheelAxisMode
    });
    return true;
}

bool uploadPrimitive(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    const offroad::assets::AssetPrimitive& primitive,
    const std::array<float, 16>& modelMatrix,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    std::optional<std::size_t> vehicleNodeIndex = std::nullopt,
    bool hostVisibleDirect = false,
    bool allowReadback = false
) {
    if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
        primitive.vertices.empty() || primitive.indices.empty()) {
        return true;
    }

    std::array<float, 4> baseColor{1.0f, 1.0f, 1.0f, 1.0f};
    bool doubleSided = false;
    VehicleLightRole lightRole = VehicleLightRole::None;
    if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
        const auto& mat = asset.materials[*primitive.material_index];
        std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), baseColor.begin());
        doubleSided = mat.double_sided;
        lightRole = classifyVehicleLightMaterial(mat.name);
    }

    return uploadIndexedMeshToGpu(
        device,
        commandPool,
        primitive.vertices,
        primitive.indices,
        baseColor,
        modelMatrix,
        outPrimitives,
        error,
        vehicleNodeIndex,
        doubleSided,
        hostVisibleDirect,
        allowReadback,
        lightRole
    );
}

struct PendingMeshUpload {
    std::span<const offroad::assets::AssetVertex> vertices;
    std::span<const std::uint32_t> indices;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::optional<std::size_t> vehicle_node_index;
    bool double_sided = false;
    VehicleLightRole light_role = VehicleLightRole::None;
    std::uint32_t wheel_axis_mode = 0;
};

bool uploadPendingMeshesBatched(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    std::span<const PendingMeshUpload> pending,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback = false
) {
    if (pending.empty()) {
        return true;
    }

    const VkBufferUsageFlags extraUsage = allowReadback
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
        : 0u;
    std::vector<offroad::renderer::BatchedBufferUploadRequest> requests;
    requests.reserve(pending.size() * 2);
    for (const auto& item : pending) {
        if (item.vertices.empty() || item.indices.empty()) {
            continue;
        }
        const auto vBytes = std::as_bytes(item.vertices);
        const auto iBytes = std::as_bytes(item.indices);
        requests.push_back(offroad::renderer::BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(vBytes.data()), vBytes.size())
        });
        requests.push_back(offroad::renderer::BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(iBytes.data()), iBytes.size())
        });
    }

    if (requests.empty()) {
        return true;
    }

    auto batchResult = offroad::renderer::VulkanBuffer::createBatchedDeviceLocalWithData(
        device,
        commandPool,
        requests
    );
    if (batchResult.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(batchResult.error);
    }
    if (batchResult.status != offroad::renderer::BufferUploadStatus::Succeeded ||
        batchResult.buffers.size() != requests.size()) {
        error = "Batched static mesh buffer upload failed: " + batchResult.error;
        return false;
    }

    std::size_t bufPairIndex = 0;
    for (const auto& item : pending) {
        if (item.vertices.empty() || item.indices.empty()) {
            continue;
        }
        const auto vBytes = std::as_bytes(item.vertices);
        const auto iBytes = std::as_bytes(item.indices);
        outPrimitives.push_back(UploadedPrimitive{
            std::move(batchResult.buffers[bufPairIndex * 2]),
            std::move(batchResult.buffers[bufPairIndex * 2 + 1]),
            static_cast<std::uint32_t>(item.indices.size()),
            item.base_color,
            item.model_matrix,
            item.vehicle_node_index,
            item.double_sided,
            false,
            true,
            fnv1a64(vBytes),
            fnv1a64(iBytes),
            false,
            item.light_role,
            item.wheel_axis_mode
        });
        ++bufPairIndex;
    }
    return true;
}

bool isSocketNodeName(std::string_view name) noexcept {
    constexpr std::string_view kPrefix = "SOCKET_";
    if (name.size() < kPrefix.size()) {
        return false;
    }
    for (std::size_t i = 0; i < kPrefix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(name[i]);
        const char la = (a >= 'a' && a <= 'z') ? static_cast<char>(a - 'a' + 'A') : static_cast<char>(a);
        if (la != kPrefix[i]) {
            return false;
        }
    }
    return true;
}

void collectAssetPrimitivesRecursive(
    const offroad::assets::Asset& asset,
    std::size_t nodeIndex,
    const std::array<float, 16>& parentModel,
    std::vector<PendingMeshUpload>& outPending
) {
    if (nodeIndex >= asset.nodes.size()) {
        return;
    }
    const auto& node = asset.nodes[nodeIndex];
    if (node.isCollisionOnly() || isSocketNodeName(node.name)) {
        return;
    }
    const auto worldModel = offroad::renderer::mulMat4(
        parentModel,
        offroad::assets::toLocalMatrix(node.transform)
    );

    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        for (const auto& primitive : mesh.primitives) {
            if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
                primitive.vertices.empty() || primitive.indices.empty()) {
                continue;
            }
            PendingMeshUpload item;
            item.vertices = primitive.vertices;
            item.indices = primitive.indices;
            item.model_matrix = worldModel;
            if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                const auto& mat = asset.materials[*primitive.material_index];
                std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), item.base_color.begin());
                item.double_sided = mat.double_sided;
                item.light_role = classifyVehicleLightMaterial(mat.name);
            }
            outPending.push_back(item);
        }
    }

    for (std::size_t childIdx : node.children) {
        collectAssetPrimitivesRecursive(asset, childIdx, worldModel, outPending);
    }
}

bool uploadAssetToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback = false
) {
    const std::array<float, 16> identity{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    std::vector<PendingMeshUpload> pending;
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            collectAssetPrimitivesRecursive(asset, rootIdx, identity, pending);
        }
    } else if (!asset.nodes.empty()) {
        collectAssetPrimitivesRecursive(asset, 0, identity, pending);
    } else {
        for (const auto& mesh : asset.meshes) {
            for (const auto& primitive : mesh.primitives) {
                if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
                    primitive.vertices.empty() || primitive.indices.empty()) {
                    continue;
                }
                PendingMeshUpload item;
                item.vertices = primitive.vertices;
                item.indices = primitive.indices;
                item.model_matrix = identity;
                if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                    const auto& mat = asset.materials[*primitive.material_index];
                    std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), item.base_color.begin());
                    item.double_sided = mat.double_sided;
                }
                pending.push_back(item);
            }
        }
    }

    if (pending.empty()) {
        error = "Asset contains no renderable triangle primitives.";
        return false;
    }
    return uploadPendingMeshesBatched(device, commandPool, pending, outPrimitives, error, allowReadback);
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

std::uint32_t deriveWheelAxisMode(const offroad::assets::AssetNode& node) noexcept {
    const auto localMat = offroad::assets::toLocalMatrix(node.transform);
    if (std::abs(localMat[12]) > 0.1f) {
        return (localMat[12] < 0.0f) ? 1u : 0u;
    }
    return 2u;
}

bool uploadVehicleNodeRecursive(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::size_t nodeIndex,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool hostVisibleDirect,
    bool allowReadback
) {
    const auto& asset = vehicle.asset();
    if (nodeIndex >= asset.nodes.size()) {
        return true;
    }
    const auto& node = asset.nodes[nodeIndex];
    if (node.isCollisionOnly() || isSocketNodeName(node.name)) {
        return true;
    }
    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        const std::uint32_t wheelAxisMode = deriveWheelAxisMode(node);
        for (const auto& primitive : mesh.primitives) {
            const std::size_t beforeCount = outPrimitives.size();
            VehicleLightRole matRole = VehicleLightRole::None;
            if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                matRole = classifyVehicleLightMaterial(asset.materials[*primitive.material_index].name);
            }
            const std::uint32_t axisMode =
                (matRole == VehicleLightRole::TireRubber || matRole == VehicleLightRole::ChromeRim)
                ? wheelAxisMode : 0u;
            if (!uploadPrimitive(
                    device,
                    commandPool,
                    asset,
                    primitive,
                    vehicle.nodeWorldMatrix(nodeIndex),
                    outPrimitives,
                    error,
                    nodeIndex,
                    hostVisibleDirect,
                    allowReadback)) {
                return false;
            }
            if (axisMode != 0u && !outPrimitives.empty()) {
                outPrimitives.back().wheel_axis_mode = axisMode;
            }
            outUploadedCount += (outPrimitives.size() - beforeCount);
        }
    }
    for (std::size_t childIdx : node.children) {
        if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, childIdx, outPrimitives, outUploadedCount, error, hostVisibleDirect, allowReadback)) {
            return false;
        }
    }
    return true;
}

struct PendingVehiclePrimitive {
    const offroad::assets::AssetPrimitive* primitive = nullptr;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::size_t node_index = 0;
    bool double_sided = false;
    VehicleLightRole light_role = VehicleLightRole::None;
    std::uint32_t wheel_axis_mode = 0;
    VkDescriptorSet material_descriptor_set = VK_NULL_HANDLE;
    std::uint32_t pbr_flags = 0;
};

void collectVehiclePrimitivesRecursive(
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::size_t nodeIndex,
    std::vector<PendingVehiclePrimitive>& outPending,
    const MaterialGpuBundle* materialBundle = nullptr
) {
    const auto& asset = vehicle.asset();
    if (nodeIndex >= asset.nodes.size()) {
        return;
    }
    const auto& node = asset.nodes[nodeIndex];
    if (node.isCollisionOnly() || isSocketNodeName(node.name)) {
        return;
    }
    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        const std::uint32_t wheelAxisMode = deriveWheelAxisMode(node);
        for (const auto& primitive : mesh.primitives) {
            if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
                primitive.vertices.empty() || primitive.indices.empty()) {
                continue;
            }
            PendingVehiclePrimitive item;
            item.primitive = &primitive;
            item.model_matrix = vehicle.nodeWorldMatrix(nodeIndex);
            item.node_index = nodeIndex;
            if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                const std::size_t matIdx = *primitive.material_index;
                const auto& mat = asset.materials[matIdx];
                std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), item.base_color.begin());
                item.double_sided = mat.double_sided;
                item.light_role = classifyVehicleLightMaterial(mat.name);
                if (materialBundle != nullptr && matIdx < materialBundle->vehicle_material_sets.size()) {
                    item.material_descriptor_set = materialBundle->vehicle_material_sets[matIdx];
                    item.pbr_flags = materialBundle->vehicle_material_flags[matIdx];
                }
            }
            if (item.light_role == VehicleLightRole::TireRubber || item.light_role == VehicleLightRole::ChromeRim) {
                item.wheel_axis_mode = wheelAxisMode;
            }
            outPending.push_back(item);
        }
    }
    for (std::size_t childIdx : node.children) {
        collectVehiclePrimitivesRecursive(vehicle, childIdx, outPending, materialBundle);
    }
}

bool uploadVehicleBatchedToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool allowReadback,
    const MaterialGpuBundle* materialBundle = nullptr
) {
    outUploadedCount = 0;
    std::vector<PendingVehiclePrimitive> pending;
    const auto& asset = vehicle.asset();
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            collectVehiclePrimitivesRecursive(vehicle, rootIdx, pending, materialBundle);
        }
    } else if (!asset.nodes.empty()) {
        collectVehiclePrimitivesRecursive(vehicle, 0, pending, materialBundle);
    }
    if (pending.empty()) {
        error = "Vehicle asset contains no renderable triangle primitives.";
        return false;
    }

    const VkBufferUsageFlags extraUsage = allowReadback
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
        : 0u;
    std::vector<offroad::renderer::BatchedBufferUploadRequest> requests;
    requests.reserve(pending.size() * 2);
    for (const auto& item : pending) {
        const auto vBytes = std::as_bytes(std::span<const offroad::assets::AssetVertex>(item.primitive->vertices));
        const auto iBytes = std::as_bytes(std::span<const std::uint32_t>(item.primitive->indices));
        requests.push_back(offroad::renderer::BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(vBytes.data()), vBytes.size())
        });
        requests.push_back(offroad::renderer::BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(iBytes.data()), iBytes.size())
        });
    }

    auto batchResult = offroad::renderer::VulkanBuffer::createBatchedDeviceLocalWithData(
        device,
        commandPool,
        requests
    );
    if (batchResult.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(batchResult.error);
    }
    if (batchResult.status != offroad::renderer::BufferUploadStatus::Succeeded ||
        batchResult.buffers.size() != requests.size()) {
        error = "Batched vehicle buffer upload failed: " + batchResult.error;
        return false;
    }

    for (std::size_t i = 0; i < pending.size(); ++i) {
        const auto& item = pending[i];
        const auto vBytes = std::as_bytes(std::span<const offroad::assets::AssetVertex>(item.primitive->vertices));
        const auto iBytes = std::as_bytes(std::span<const std::uint32_t>(item.primitive->indices));
        outPrimitives.push_back(UploadedPrimitive{
            std::move(batchResult.buffers[i * 2]),
            std::move(batchResult.buffers[i * 2 + 1]),
            static_cast<std::uint32_t>(item.primitive->indices.size()),
            item.base_color,
            item.model_matrix,
            item.node_index,
            item.double_sided,
            false,
            true,
            fnv1a64(vBytes),
            fnv1a64(iBytes),
            false,
            item.light_role,
            item.wheel_axis_mode,
            item.material_descriptor_set,
            item.pbr_flags
        });
    }
    outUploadedCount = pending.size();
    return true;
}

bool uploadVehicleToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool hostVisibleDirect,
    bool allowReadback,
    const MaterialGpuBundle* materialBundle = nullptr
) {
    if (!hostVisibleDirect) {
        return uploadVehicleBatchedToGpu(
            device,
            commandPool,
            vehicle,
            outPrimitives,
            outUploadedCount,
            error,
            allowReadback,
            materialBundle
        );
    }

    outUploadedCount = 0;
    const auto& asset = vehicle.asset();
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, rootIdx, outPrimitives, outUploadedCount, error, true, allowReadback)) {
                return false;
            }
        }
    } else if (!asset.nodes.empty()) {
        if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, 0, outPrimitives, outUploadedCount, error, true, allowReadback)) {
            return false;
        }
    }
    if (outUploadedCount == 0) {
        error = "Vehicle asset contains no renderable triangle primitives.";
        return false;
    }
    return true;
}

bool verifyBufferReadback(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const char* label,
    const offroad::renderer::VulkanBuffer& gpuBuffer,
    std::span<const std::byte> expectedBytes
) {
    auto readback = offroad::renderer::VulkanBuffer::readbackBufferData(device, commandPool, gpuBuffer);
    if (readback.status != offroad::renderer::BufferUploadStatus::Succeeded) {
        std::cout << "  [READBACK ERROR] " << label << ": " << readback.error << '\n';
        return false;
    }
    const std::uint64_t expectedHash = fnv1a64(expectedBytes);
    const std::uint64_t actualHash = fnv1a64(std::as_bytes(std::span<const std::uint8_t>(readback.data)));
    if (readback.data.size() != expectedBytes.size()) {
        std::cout << "  [MISMATCH] " << label << " size expected=" << expectedBytes.size()
                  << " actual=" << readback.data.size() << '\n';
        return false;
    }
    for (std::size_t i = 0; i < expectedBytes.size(); ++i) {
        const auto expByte = std::to_integer<std::uint8_t>(expectedBytes[i]);
        if (readback.data[i] != expByte) {
            std::cout << "  [MISMATCH] " << label << " bytes=" << expectedBytes.size()
                      << " first_diff_offset=" << i
                      << " expected=0x" << std::hex << static_cast<unsigned>(expByte)
                      << " actual=0x" << static_cast<unsigned>(readback.data[i])
                      << " expected_hash=0x" << expectedHash
                      << " actual_hash=0x" << actualHash << std::dec << '\n';
            return false;
        }
    }
    std::cout << "  [MATCH] " << label << " bytes=" << expectedBytes.size()
              << " hash=0x" << std::hex << actualHash << std::dec
              << " mem=[" << formatMemoryPropertyFlags(gpuBuffer.memoryProperties()) << "]\n";
    return true;
}

std::filesystem::path resolveUserConfigPath(std::string& error) {
    const auto dir = offroad::core::getUserConfigDirectory(&error);
    if (dir.empty()) {
        return {};
    }
    return dir / "settings.json";
}

void printConfig(const offroad::core::AppConfig& config) {
    std::cout << "Project Offroad Configuration:\n"
              << "  schema_version: " << config.schema_version << '\n'
              << "  graphics.gpu_selection: " << offroad::core::toString(config.graphics.gpu_selection) << '\n'
              << "  graphics.preferred_gpu_uuid: "
              << (config.graphics.preferred_gpu_uuid.empty() ? "<none>" : config.graphics.preferred_gpu_uuid) << '\n'
              << "  graphics.vsync: " << (config.graphics.vsync ? "true" : "false") << '\n'
              << "  graphics.validation_layers: " << (config.graphics.validation_layers ? "true" : "false") << '\n'
              << "  display.width: " << config.display.width << '\n'
              << "  display.height: " << config.display.height << '\n'
              << "  display.fullscreen: " << (config.display.fullscreen ? "true" : "false") << '\n'
              << "  display.borderless: " << (config.display.borderless ? "true" : "false") << '\n'
              << "  display.monitor: " << config.display.monitor << '\n'
              << "  performance.max_fps: " << config.performance.max_fps << '\n'
              << "  audio.master_volume: " << config.audio.master_volume << '\n'
              << "  audio.music_volume: " << config.audio.music_volume << '\n'
              << "  audio.effects_volume: " << config.audio.effects_volume << '\n';
}

void printWindowDiagnostics(const offroad::platform::WindowDiagnostics& diag) {
    std::cout << "Window Diagnostics:\n"
              << "  title: " << diag.title << '\n'
              << "  video_driver: " << (diag.video_driver.empty() ? "<unknown>" : diag.video_driver) << '\n'
              << "  mode: " << offroad::platform::toString(diag.mode) << '\n'
              << "  requested_resolution: " << diag.requested_width << "x" << diag.requested_height << '\n'
              << "  actual_size: " << diag.actual_width << "x" << diag.actual_height << '\n'
              << "  pixel_size: " << diag.pixel_width << "x" << diag.pixel_height << '\n'
              << "  requested_monitor: " << diag.requested_monitor << '\n'
              << "  selected_display: " << diag.display_id;
    if (!diag.display_name.empty()) {
        std::cout << " (" << diag.display_name << ")";
    }
    std::cout << '\n';
}

void printVulkanDiagnostics(const offroad::renderer::VulkanInstanceDiagnostics& diag) {
    std::cout << "Vulkan Instance Diagnostics:\n"
              << "  loader_version: " << offroad::renderer::formatVulkanVersion(diag.loader_version) << '\n'
              << "  requested_api_version: " << offroad::renderer::formatVulkanVersion(diag.requested_api_version) << '\n'
              << "  selected_api_version: " << offroad::renderer::formatVulkanVersion(diag.selected_api_version) << '\n'
              << "  validation_requested: " << (diag.validation_requested ? "true" : "false") << '\n'
              << "  validation_enabled: " << (diag.validation_enabled ? "true" : "false") << '\n'
              << "  sync_validation_enabled: " << (diag.sync_validation_enabled ? "true" : "false") << '\n'
              << "  debug_messenger_created: " << (diag.debug_messenger_created ? "true" : "false") << '\n'
              << "  enabled_extensions (" << diag.enabled_extensions.size() << "):";
    for (const auto& ext : diag.enabled_extensions) {
        std::cout << ' ' << ext;
    }
    std::cout << "\n  enabled_layers (" << diag.enabled_layers.size() << "):";
    if (diag.enabled_layers.empty()) {
        std::cout << " <none>";
    } else {
        for (const auto& layer : diag.enabled_layers) {
            std::cout << ' ' << layer;
        }
    }
    std::cout << '\n';
}

void printPhysicalDeviceDiagnostics(const offroad::renderer::VulkanPhysicalDevices& inventory) {
    std::cout << "Vulkan Physical Devices (" << inventory.size() << "):\n";
    if (inventory.empty()) {
        std::cout << "  <none>\n";
        return;
    }

    const auto& devices = inventory.devices();
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& dev = devices[i];
        std::cout << "  [" << i << "] " << dev.device_name
                  << " (" << offroad::renderer::toString(dev.device_type) << ")\n"
                  << "      vendor_id: 0x" << std::hex << std::setw(4) << std::setfill('0')
                  << dev.vendor_id
                  << "  device_id: 0x" << std::setw(4) << std::setfill('0')
                  << dev.device_id << std::dec << '\n'
                  << "      api_version: " << offroad::renderer::formatVulkanVersion(dev.api_version)
                  << "  driver_version: 0x" << std::hex << dev.driver_version << std::dec << '\n'
                  << "      device_uuid: " << dev.device_uuid_str
                  << (dev.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
                  << "      driver_uuid: " << dev.driver_uuid_str << '\n'
                  << "      queue_families (" << dev.queue_families.size() << "):\n";

        for (const auto& qf : dev.queue_families) {
            std::cout << "        [" << qf.index << "] count=" << qf.queue_count
                      << " flags=[" << offroad::renderer::formatQueueFlags(qf.flags) << "]"
                      << " timestamp_bits=" << qf.timestamp_valid_bits
                      << " min_transfer=("
                      << qf.min_image_transfer_granularity.width << ", "
                      << qf.min_image_transfer_granularity.height << ", "
                      << qf.min_image_transfer_granularity.depth << ")\n";
        }
    }
}

void printSurfaceDiagnostics(const std::vector<offroad::renderer::DeviceSurfaceDiagnostics>& surfaceDiags) {
    std::cout << "Vulkan Surface Diagnostics:\n"
              << "  surface_created: true\n\n"
              << "Presentation Support:\n";

    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        for (const auto& qf : dev.queue_families) {
            std::cout << "    queue_family[" << qf.queue_family_index << "]:"
                      << " graphics=" << (qf.supports_graphics ? "true" : "false")
                      << " compute=" << (qf.supports_compute ? "true" : "false")
                      << " transfer=" << (qf.supports_transfer ? "true" : "false")
                      << " present=";
            if (!qf.query_succeeded) {
                std::cout << "error(VkResult " << static_cast<int>(qf.query_result) << ")";
            } else {
                std::cout << (qf.supports_present ? "true" : "false");
            }
            std::cout << '\n';
        }
    }

    std::cout << "\nSurface Capabilities:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            if (dev.any_present_query_failed) {
                std::cout << "    unknown (presentation support query failed)\n";
            } else {
                std::cout << "    not supported (no queue family supports presentation to this surface)\n";
            }
            continue;
        }
        if (!dev.capabilities_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.capabilities_result) << ")\n";
            continue;
        }
        const auto& cap = dev.capabilities;
        std::cout << "    min_image_count: " << cap.minImageCount << '\n'
                  << "    max_image_count: " << offroad::renderer::formatMaxImageCount(cap.maxImageCount) << '\n'
                  << "    current_extent: " << offroad::renderer::formatCurrentExtent(cap.currentExtent) << '\n'
                  << "    min_image_extent: " << offroad::renderer::formatExtent2D(cap.minImageExtent) << '\n'
                  << "    max_image_extent: " << offroad::renderer::formatExtent2D(cap.maxImageExtent) << '\n'
                  << "    current_transform: " << offroad::renderer::formatSurfaceTransform(cap.currentTransform) << '\n'
                  << "    supported_transforms: " << offroad::renderer::formatSurfaceTransforms(cap.supportedTransforms) << '\n'
                  << "    supported_composite_alpha: " << offroad::renderer::formatCompositeAlphaFlags(cap.supportedCompositeAlpha) << '\n'
                  << "    supported_usage_flags: " << offroad::renderer::formatImageUsageFlags(cap.supportedUsageFlags) << '\n';
    }

    std::cout << "\nSurface Formats:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            std::cout << (dev.any_present_query_failed
                              ? "    unknown (presentation support query failed)\n"
                              : "    not supported\n");
            continue;
        }
        if (!dev.formats_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.formats_result) << ")\n";
            continue;
        }
        if (dev.formats.empty()) {
            std::cout << "    <none>\n";
            continue;
        }
        if (dev.formats.size() == 1 && dev.formats[0].format == VK_FORMAT_UNDEFINED) {
            std::cout << "    any format (VK_FORMAT_UNDEFINED), color_space="
                      << offroad::renderer::formatColorSpace(dev.formats[0].colorSpace) << '\n';
            continue;
        }
        for (const auto& fmt : dev.formats) {
            std::cout << "    " << offroad::renderer::formatVkFormat(fmt.format)
                      << " (" << offroad::renderer::formatColorSpace(fmt.colorSpace) << ")\n";
        }
    }

    std::cout << "\nPresent Modes:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            std::cout << (dev.any_present_query_failed
                              ? "    unknown (presentation support query failed)\n"
                              : "    not supported\n");
            continue;
        }
        if (!dev.present_modes_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.present_modes_result) << ")\n";
            continue;
        }
        if (dev.present_modes.empty()) {
            std::cout << "    <none>\n";
            continue;
        }
        for (VkPresentModeKHR mode : dev.present_modes) {
            std::cout << "    " << offroad::renderer::formatPresentMode(mode) << '\n';
        }
    }
}

void printGpuSelectionDiagnostics(const offroad::renderer::GpuSelectionResult& sel) {
    std::cout << "\nGPU Selection:\n"
              << "  selection_source: " << offroad::renderer::toString(sel.selection_source) << '\n'
              << "  requested_mode: " << offroad::core::toString(sel.requested_mode) << '\n';
    if (!sel.requested_uuid.empty()) {
        std::cout << "  requested_uuid: " << sel.requested_uuid << '\n';
    }
    std::cout << "  fallback_occurred: " << (sel.fallback_occurred ? "true" : "false") << '\n';
    if (sel.fallback_occurred && !sel.fallback_reason.empty()) {
        std::cout << "  fallback_reason: " << sel.fallback_reason << '\n';
    }
    std::cout << "  selected_gpu: " << sel.device_name
              << " (" << offroad::renderer::toString(sel.device_type) << ")\n"
              << "  selected_uuid: " << sel.device_uuid
              << (sel.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
              << "  swapchain_extension: " << (sel.supports_swapchain_extension ? "supported" : "unsupported") << '\n'
              << "  graphics_queue_family: " << sel.graphics_queue_family << '\n'
              << "  present_queue_family: " << sel.present_queue_family << '\n'
              << "  reason: " << sel.selection_reason << '\n';
}

void printLogicalDeviceDiagnostics(const offroad::renderer::VulkanDevice& device) {
    std::cout << "\nVulkan Logical Device:\n"
              << "  device_created: true\n"
              << "  graphics_queue_family: " << device.graphicsQueueFamily()
              << " (valid=" << (device.graphicsQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n"
              << "  present_queue_family: " << device.presentQueueFamily()
              << " (valid=" << (device.presentQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n"
              << "  graphics_and_present_shared: "
              << (device.graphicsAndPresentShared() ? "true" : "false") << '\n';
    if (device.computeQueueFamily().has_value()) {
        std::cout << "  compute_queue_family: " << *device.computeQueueFamily()
                  << " (valid=" << (device.computeQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n";
    }
    if (device.transferQueueFamily().has_value()) {
        std::cout << "  transfer_queue_family: " << *device.transferQueueFamily()
                  << " (valid=" << (device.transferQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n";
    }
}

void printSwapchainDiagnostics(const offroad::renderer::VulkanSwapchain& swapchain) {
    const auto& s = swapchain.settings();
    std::cout << "\nVulkan Swapchain:\n"
              << "  created: true\n"
              << "  image_count: " << swapchain.images().size() << '\n'
              << "  image_format: " << offroad::renderer::formatVkFormat(s.surface_format.format) << '\n'
              << "  color_space: " << offroad::renderer::formatColorSpace(s.surface_format.colorSpace) << '\n'
              << "  extent: " << offroad::renderer::formatExtent2D(s.extent) << '\n'
              << "  present_mode: " << offroad::renderer::formatPresentMode(s.present_mode) << '\n'
              << "  image_usage: " << offroad::renderer::formatImageUsageFlags(s.image_usage) << '\n'
              << "  sharing_mode: " << offroad::renderer::formatSharingMode(s.sharing_mode) << '\n'
              << "  graphics_queue_family: " << s.graphics_queue_family << '\n'
              << "  present_queue_family: " << s.present_queue_family << '\n'
              << "  composite_alpha: " << offroad::renderer::formatCompositeAlphaFlags(s.composite_alpha) << '\n';
}

void printSwapchainImageViewsDiagnostics(const offroad::renderer::VulkanSwapchainImageViews& imageViews) {
    std::cout << "\nVulkan Swapchain Image Views:\n"
              << "  created: true\n"
              << "  count: " << imageViews.count() << '\n'
              << "  format: " << offroad::renderer::formatVkFormat(imageViews.format()) << '\n';
}

void printFrameSyncDiagnostics(const offroad::renderer::VulkanFrameSync& frameSync) {
    std::cout << "\nVulkan Frame Sync:\n"
              << "  created: true\n"
              << "  frames_in_flight: " << frameSync.framesInFlight() << '\n'
              << "  image_available_semaphores: " << frameSync.imageAvailableSemaphores().size() << '\n'
              << "  in_flight_fences: " << frameSync.inFlightFences().size() << '\n'
              << "  render_finished_semaphores: " << frameSync.renderFinishedSemaphores().size() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    const auto cli = offroad::core::parseCliOptions(argc, argv);
    if (!cli.succeeded) {
        std::cerr << "Argument error: " << cli.error_message << '\n';
        return 1;
    }
    if (cli.help_requested) {
        std::cout << offroad::core::formatCliUsage(argc > 0 ? argv[0] : "project_offroad");
        return 0;
    }
    const bool configOnly = cli.config_only;

    const auto defaultConfigPath = resolveDefaultConfigPath();
    std::string userConfigDirError;
    const auto userConfigPath = resolveUserConfigPath(userConfigDirError);
    if (userConfigPath.empty()) {
        std::cerr << "Error: " << userConfigDirError << '\n';
        return 1;
    }

    std::cout << "Default config path: " << defaultConfigPath << '\n'
              << "User config path:    " << userConfigPath << '\n';

    auto result = offroad::core::Config::load(defaultConfigPath, userConfigPath);

    if (result.user_config_created) {
        std::cout << "Created new user configuration at: " << userConfigPath << '\n';
    }

    for (const auto& warning : result.warnings) {
        std::cerr << "Config warning: " << warning << '\n';
    }

    if (cli.benchmark_mode) {
        if (cli.benchmark_resolution_specified) {
            result.config.display.fullscreen = false;
            result.config.display.borderless = false;
            result.config.display.width = cli.benchmark_width;
            result.config.display.height = cli.benchmark_height;
        } else {
            result.config.display.fullscreen = true;
            result.config.display.borderless = false;
        }
        result.config.graphics.vsync = false;
    }

    printConfig(result.config);

    if (configOnly) {
        return 0;
    }

#if defined(__linux__)
    // Prefer X11/XWayland by default on Linux so hybrid NVIDIA/Wayland setups
    // can present Vulkan surfaces, falling back to Wayland when X11 is unavailable.
    // An explicit SDL_VIDEO_DRIVER environment variable still takes precedence.
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "x11,wayland");
#endif

    std::string windowError;
    std::vector<std::string> windowWarnings;
    auto window = offroad::platform::Window::create(
        result.config.display,
        windowError,
        windowWarnings
    );

    for (const auto& warning : windowWarnings) {
        std::cerr << "Window warning: " << warning << '\n';
    }

    if (!window) {
        std::cerr << "Error: " << windowError << '\n';
        return 1;
    }

    printWindowDiagnostics(window->diagnostics());

    std::string vkError;
    std::vector<std::string> vkWarnings;
    auto vulkanInstance = offroad::renderer::VulkanInstance::create(
        window->nativeHandle(),
        result.config.graphics,
        vkError,
        vkWarnings
    );

    for (const auto& warning : vkWarnings) {
        std::cerr << "Vulkan warning: " << warning << '\n';
    }

    if (!vulkanInstance) {
        std::cerr << "Error: " << vkError << '\n';
        return 1;
    }

    printVulkanDiagnostics(vulkanInstance->diagnostics());

    std::string pdError;
    std::vector<std::string> pdWarnings;
    auto physicalDevices = offroad::renderer::VulkanPhysicalDevices::enumerate(
        vulkanInstance->handle(),
        pdError,
        pdWarnings
    );

    for (const auto& warning : pdWarnings) {
        std::cerr << "Vulkan physical device warning: " << warning << '\n';
    }

    if (!physicalDevices) {
        std::cerr << "Error: " << pdError << '\n';
        return 1;
    }

    printPhysicalDeviceDiagnostics(*physicalDevices);

    std::string surfaceError;
    std::vector<std::string> surfaceWarnings;
    auto surface = offroad::renderer::VulkanSurface::create(
        *vulkanInstance,
        window->nativeHandle(),
        surfaceError,
        surfaceWarnings
    );

    for (const auto& warning : surfaceWarnings) {
        std::cerr << "Vulkan surface warning: " << warning << '\n';
    }

    if (!surface) {
        std::cerr << "Error: " << surfaceError << '\n';
        return 1;
    }

    struct ScopedSceneDescriptors {
        VkDevice device = VK_NULL_HANDLE;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;

        ~ScopedSceneDescriptors() {
            if (device != VK_NULL_HANDLE) {
                if (pool != VK_NULL_HANDLE) {
                    vkDestroyDescriptorPool(device, pool, nullptr);
                }
                if (layout != VK_NULL_HANDLE) {
                    vkDestroyDescriptorSetLayout(device, layout, nullptr);
                }
            }
        }
    };

    std::optional<offroad::renderer::VulkanDevice> logicalDevice;
    ScopedSceneDescriptors sceneDescriptors;
    ScopedSceneDescriptors waterDescriptors;
    std::optional<offroad::renderer::VulkanSwapchain> swapchain;
    std::optional<offroad::renderer::VulkanSwapchainImageViews> swapchainImageViews;
    std::optional<offroad::renderer::VulkanFrameSync> frameSync;
    std::optional<offroad::renderer::VulkanCommandPool> commandPool;
    std::optional<offroad::renderer::VulkanFrameExecutor> frameExecutor;
    std::optional<offroad::renderer::VulkanDepthImage> depthImage;
    std::optional<offroad::renderer::VulkanShadowMap> shadowMap;
    std::optional<offroad::renderer::VulkanShadowPipeline> shadowPipeline;
    std::optional<offroad::renderer::VulkanShadowPipeline> doubleSidedShadowPipeline;
    std::vector<offroad::renderer::VulkanBuffer> sceneUniformBuffers;
    std::vector<VkDescriptorSet> sceneDescriptorSets;
    std::vector<offroad::renderer::VulkanBuffer> envCubemapUniformBuffers;
    std::vector<VkDescriptorSet> envCubemapDescriptorSets;
    std::optional<offroad::renderer::VulkanMeshPipeline> meshPipeline;
    std::optional<offroad::renderer::VulkanMeshPipeline> doubleSidedMeshPipeline;
    std::optional<offroad::renderer::VulkanMeshPipeline> cubemapMeshPipeline;
    struct StaticMeshVariantPipelines {
        std::optional<offroad::renderer::VulkanMeshPipeline> terrain;
        std::optional<offroad::renderer::VulkanMeshPipeline> vehicle_refl;
        std::optional<offroad::renderer::VulkanMeshPipeline> vehicle_refl_ds;
        std::optional<offroad::renderer::VulkanMeshPipeline> vehicle_std;
        std::optional<offroad::renderer::VulkanMeshPipeline> vehicle_std_ds;
        std::optional<offroad::renderer::VulkanMeshPipeline> prop_opaque;
        std::optional<offroad::renderer::VulkanMeshPipeline> prop_opaque_ds;
        std::optional<offroad::renderer::VulkanMeshPipeline> prop_fade;
        std::optional<offroad::renderer::VulkanMeshPipeline> prop_fade_ds;
        std::optional<offroad::renderer::VulkanMeshPipeline> cubemap_terrain;
        std::optional<offroad::renderer::VulkanMeshPipeline> cubemap_prop;

        void reset() noexcept {
            terrain.reset();
            vehicle_refl.reset();
            vehicle_refl_ds.reset();
            vehicle_std.reset();
            vehicle_std_ds.reset();
            prop_opaque.reset();
            prop_opaque_ds.reset();
            prop_fade.reset();
            prop_fade_ds.reset();
            cubemap_terrain.reset();
            cubemap_prop.reset();
        }
    } meshVariants;
    std::optional<offroad::renderer::VulkanOverlayPipeline> overlayPipeline;
    std::vector<offroad::renderer::VulkanBuffer> overlayVertexBuffers;
    std::optional<offroad::renderer::VulkanSmokePipeline> smokePipeline;
    std::vector<offroad::renderer::VulkanBuffer> smokeVertexBuffers;
    std::optional<offroad::renderer::VulkanMudPipeline> mudPipeline;
    std::vector<offroad::renderer::VulkanBuffer> mudVertexBuffers;
    std::optional<offroad::renderer::VulkanPrecipitationPipeline> precipitationPipeline;
    std::vector<offroad::renderer::VulkanBuffer> precipitationVertexBuffers;
    std::optional<offroad::renderer::VulkanGrassPipeline> grassPipeline;
    std::optional<offroad::renderer::VulkanGrassDeformMask> grassDeformMask;
    std::optional<offroad::renderer::VulkanWaterSim> waterSim;
    std::optional<offroad::renderer::VulkanWaterPipeline> waterPipeline;
    std::vector<VkDescriptorSet> waterDescriptorSets;
    std::vector<VkDescriptorSet> envCubemapWaterDescriptorSets;
    std::vector<offroad::renderer::VulkanBuffer> waterBubbleUniformBuffers;

    struct ScopedSsrTargets {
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

        ScopedSsrTargets() = default;
        ScopedSsrTargets(const ScopedSsrTargets&) = delete;
        ScopedSsrTargets& operator=(const ScopedSsrTargets&) = delete;
        ScopedSsrTargets(ScopedSsrTargets&&) = delete;
        ScopedSsrTargets& operator=(ScopedSsrTargets&&) = delete;

        void reset() noexcept {
            if (device != VK_NULL_HANDLE) {
                if (color_sampler != VK_NULL_HANDLE) vkDestroySampler(device, color_sampler, nullptr);
                if (color_view != VK_NULL_HANDLE) vkDestroyImageView(device, color_view, nullptr);
                if (color_image != VK_NULL_HANDLE) vkDestroyImage(device, color_image, nullptr);
                if (color_memory != VK_NULL_HANDLE) vkFreeMemory(device, color_memory, nullptr);
                if (depth_sampler != VK_NULL_HANDLE) vkDestroySampler(device, depth_sampler, nullptr);
                if (depth_view != VK_NULL_HANDLE) vkDestroyImageView(device, depth_view, nullptr);
                if (depth_image != VK_NULL_HANDLE) vkDestroyImage(device, depth_image, nullptr);
                if (depth_memory != VK_NULL_HANDLE) vkFreeMemory(device, depth_memory, nullptr);
            }
            device = VK_NULL_HANDLE;
            extent = {};
            color_image = VK_NULL_HANDLE;
            color_memory = VK_NULL_HANDLE;
            color_view = VK_NULL_HANDLE;
            color_sampler = VK_NULL_HANDLE;
            depth_image = VK_NULL_HANDLE;
            depth_memory = VK_NULL_HANDLE;
            depth_view = VK_NULL_HANDLE;
            depth_sampler = VK_NULL_HANDLE;
        }
        ~ScopedSsrTargets() { reset(); }
    } ssrTargets;
    std::function<bool()> recreateSsrTargets;

    constexpr std::uint32_t kEnvCubemapSize = 128;
    constexpr std::uint32_t kEnvCubemapMipLevels = 8; // log2(128) + 1
    struct ScopedEnvCubemapTargets {
        VkDevice device = VK_NULL_HANDLE;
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

        ScopedEnvCubemapTargets() = default;
        ScopedEnvCubemapTargets(const ScopedEnvCubemapTargets&) = delete;
        ScopedEnvCubemapTargets& operator=(const ScopedEnvCubemapTargets&) = delete;
        ScopedEnvCubemapTargets(ScopedEnvCubemapTargets&&) = delete;
        ScopedEnvCubemapTargets& operator=(ScopedEnvCubemapTargets&&) = delete;

        void reset() noexcept {
            if (device != VK_NULL_HANDLE) {
                if (dummy_cube_sampler != VK_NULL_HANDLE) vkDestroySampler(device, dummy_cube_sampler, nullptr);
                if (dummy_cube_view != VK_NULL_HANDLE) vkDestroyImageView(device, dummy_cube_view, nullptr);
                if (dummy_cube_image != VK_NULL_HANDLE) vkDestroyImage(device, dummy_cube_image, nullptr);
                if (dummy_cube_memory != VK_NULL_HANDLE) vkFreeMemory(device, dummy_cube_memory, nullptr);
                if (sampler != VK_NULL_HANDLE) vkDestroySampler(device, sampler, nullptr);
                if (cube_view != VK_NULL_HANDLE) vkDestroyImageView(device, cube_view, nullptr);
                for (auto& fv : face_views) {
                    if (fv != VK_NULL_HANDLE) vkDestroyImageView(device, fv, nullptr);
                    fv = VK_NULL_HANDLE;
                }
                if (color_image != VK_NULL_HANDLE) vkDestroyImage(device, color_image, nullptr);
                if (color_memory != VK_NULL_HANDLE) vkFreeMemory(device, color_memory, nullptr);
                if (depth_view != VK_NULL_HANDLE) vkDestroyImageView(device, depth_view, nullptr);
                if (depth_image != VK_NULL_HANDLE) vkDestroyImage(device, depth_image, nullptr);
                if (depth_memory != VK_NULL_HANDLE) vkFreeMemory(device, depth_memory, nullptr);
            }
            device = VK_NULL_HANDLE;
            color_image = VK_NULL_HANDLE;
            color_memory = VK_NULL_HANDLE;
            cube_view = VK_NULL_HANDLE;
            sampler = VK_NULL_HANDLE;
            depth_image = VK_NULL_HANDLE;
            depth_memory = VK_NULL_HANDLE;
            depth_view = VK_NULL_HANDLE;
            dummy_cube_image = VK_NULL_HANDLE;
            dummy_cube_memory = VK_NULL_HANDLE;
            dummy_cube_view = VK_NULL_HANDLE;
            dummy_cube_sampler = VK_NULL_HANDLE;
        }
        ~ScopedEnvCubemapTargets() { reset(); }
    } envCubemapTargets;
    std::function<bool()> recreateEnvCubemapTargets;
    bool envCubemapInitialized = false;
    std::uint64_t envCubemapFaceCounter = 0;

    constexpr std::uint32_t kVehicleWetnessW = 12;
    constexpr std::uint32_t kVehicleWetnessH = 40;
    constexpr std::uint32_t kVehicleWetnessD = 24;
    std::array<float, 3> vehicleWetnessMin{-0.96f, -0.03f, -2.05f};
    std::array<float, 3> vehicleWetnessMax{ 0.96f,  2.02f,  2.12f};
    std::array<float, 2> chassisBodyHalfExtentsXZ{0.935f, 2.020f};
    std::array<float, 3> chassisColliderCenterLocal{0.0f, 1.15f, 0.0f};
    std::array<float, 3> chassisColliderHalfExtents{0.935f, 0.85f, 2.020f};
    float envProbeHeightOffset = 2.15f;
    std::array<float, 4> wheelRadiiFromAsset{0.389f, 0.389f, 0.389f, 0.389f};
    std::array<float, 4> wheelWidthsFromAsset{0.260f, 0.260f, 0.260f, 0.260f};
    struct ScopedVehicleWetness {
        VkDevice device = VK_NULL_HANDLE;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView image_view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        std::vector<offroad::renderer::VulkanBuffer> staging_buffers;
        std::vector<float> grid;
        std::vector<float> mud_grid;
        std::vector<std::uint8_t> upload_bytes;
        std::array<float, 4> wheel_inner_mud{};
        std::array<float, 4> wheel_outer_mud{};
        std::array<float, 4> wheel_wetness{};
        std::array<float, 4> wheel_clean_inner_r{1.0f, 1.0f, 1.0f, 1.0f};
        std::array<float, 4> wheel_sand_dust{};
        std::array<float, 4> wheel_snow_coat{};
        bool has_active = false;
        bool mud_has_active = false;
        bool gpu_initialized = false;

        ScopedVehicleWetness() = default;
        ScopedVehicleWetness(const ScopedVehicleWetness&) = delete;
        ScopedVehicleWetness& operator=(const ScopedVehicleWetness&) = delete;
        ScopedVehicleWetness(ScopedVehicleWetness&&) = delete;
        ScopedVehicleWetness& operator=(ScopedVehicleWetness&&) = delete;

        void reset() noexcept {
            staging_buffers.clear();
            if (device != VK_NULL_HANDLE) {
                if (sampler != VK_NULL_HANDLE) vkDestroySampler(device, sampler, nullptr);
                if (image_view != VK_NULL_HANDLE) vkDestroyImageView(device, image_view, nullptr);
                if (image != VK_NULL_HANDLE) vkDestroyImage(device, image, nullptr);
                if (memory != VK_NULL_HANDLE) vkFreeMemory(device, memory, nullptr);
            }
            device = VK_NULL_HANDLE;
            image = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
            image_view = VK_NULL_HANDLE;
            sampler = VK_NULL_HANDLE;
        }
        ~ScopedVehicleWetness() { reset(); }
    } vehicleWetness;

    struct ScopedLagoonIceGpu {
        VkDevice device = VK_NULL_HANDLE;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView image_view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        std::vector<offroad::renderer::VulkanBuffer> staging_buffers;
        bool gpu_initialized = false;
        std::uint32_t resolution = 128;

        void reset() noexcept {
            staging_buffers.clear();
            if (device != VK_NULL_HANDLE) {
                if (sampler != VK_NULL_HANDLE) vkDestroySampler(device, sampler, nullptr);
                if (image_view != VK_NULL_HANDLE) vkDestroyImageView(device, image_view, nullptr);
                if (image != VK_NULL_HANDLE) vkDestroyImage(device, image, nullptr);
                if (memory != VK_NULL_HANDLE) vkFreeMemory(device, memory, nullptr);
            }
            device = VK_NULL_HANDLE;
            image = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
            image_view = VK_NULL_HANDLE;
            sampler = VK_NULL_HANDLE;
            gpu_initialized = false;
        }
        ~ScopedLagoonIceGpu() { reset(); }
    } lagoonIceGpu, snowMaskGpu;
    std::optional<offroad::renderer::VulkanBuffer> waterVertexBuffer;
    std::optional<offroad::renderer::VulkanBuffer> waterIndexBuffer;
    std::uint32_t waterIndexCount = 0;
    offroad::world::WaterLagoonConfig waterLagoonConfig{};
    double waterVisualTimeSec = 0.0;
    std::optional<offroad::world::TerrainData> loadedTerrainData;
    std::optional<offroad::renderer::VulkanBuffer> grassVertexBuffer;
    std::optional<offroad::renderer::VulkanBuffer> grassIndexBuffer;
    std::optional<offroad::renderer::VulkanBuffer> grassInstanceBuffer;
    offroad::world::GrassTuftMeshData grassTuftMesh = offroad::world::buildGrassTuftMeshes();
    offroad::world::GrassField grassField{};
    std::vector<offroad::world::GrassChunkDraw> grassChunkDraws;
    offroad::world::GrassCullStats grassCullStats{};
    std::optional<offroad::renderer::VulkanTrackMask> trackMask;
    std::optional<offroad::renderer::VulkanTrackMask> trackProfileMask;
    struct TreadHeightArrayGpu {
        VkDevice device = VK_NULL_HANDLE;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView image_view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;

        void reset() noexcept {
            if (device != VK_NULL_HANDLE) {
                if (sampler != VK_NULL_HANDLE) vkDestroySampler(device, sampler, nullptr);
                if (image_view != VK_NULL_HANDLE) vkDestroyImageView(device, image_view, nullptr);
                if (memory != VK_NULL_HANDLE) vkFreeMemory(device, memory, nullptr);
                if (image != VK_NULL_HANDLE) vkDestroyImage(device, image, nullptr);
            }
            device = VK_NULL_HANDLE;
            image = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
            image_view = VK_NULL_HANDLE;
            sampler = VK_NULL_HANDLE;
        }
        ~TreadHeightArrayGpu() { reset(); }
    } treadHeightArrayGpu;
    offroad::world::TireTrackSystem tireTrackSystem;
    offroad::world::LagoonIceSystem lagoonIceSystem;
    offroad::world::SnowAccumulationSystem snowAccumulationSystem;
    offroad::world::PrecipitationSystem precipitationSystem;
    offroad::world::ExhaustSmokeSystem exhaustSmokeSystem;
    offroad::world::TireMudSystem tireMudSystem;
    offroad::world::DirtClodSystem dirtClodSystem;
    offroad::world::TreeFractureSystem treeFractureSystem;
    offroad::world::FallingLeavesSystem fallingLeavesSystem;
    offroad::world::WindSystem windSystem;
    float treeWindPhase = 0.0f;
    float smoothedTreeWindSpeed = 0.0f;
    std::vector<offroad::renderer::VulkanBuffer> fallingLeavesVbs;
    struct ScopedFallingLeavesMapGuard {
        VkDevice device = VK_NULL_HANDLE;
        std::vector<VkDeviceMemory> memories;
        std::vector<void*> mapped;
        void reset() noexcept {
            if (device != VK_NULL_HANDLE) {
                for (std::size_t i = 0; i < memories.size(); ++i) {
                    if (i < mapped.size() && mapped[i] != nullptr && memories[i] != VK_NULL_HANDLE) {
                        vkUnmapMemory(device, memories[i]);
                    }
                }
            }
            memories.clear();
            mapped.clear();
            device = VK_NULL_HANDLE;
        }
        ~ScopedFallingLeavesMapGuard() { reset(); }
    } fallingLeavesVbMap;
    std::optional<offroad::renderer::VulkanBuffer> fallingLeavesStaticIb;
    std::vector<offroad::assets::AssetVertex> fallingLeafVerts;
    std::vector<std::uint32_t> fallingLeafScratchIndices;
    std::uint32_t fallingLeafIndexCount = 0u;
    std::uint32_t fallingLeavesDirtyMask = 0u;
    struct TreeFractureGpuSlot {
        std::vector<offroad::renderer::VulkanBuffer> vertex_buffers;
        std::vector<offroad::renderer::VulkanBuffer> index_buffers;
        std::uint32_t dirty_frame_mask = 0u;
        const offroad::world::TreeFractureMeshOutput* cached_mesh = nullptr;
    };
    std::vector<TreeFractureGpuSlot> treeFractureSlots;
    bool anyTreeFractureDirty = false;
    struct TreePlacement {
        float x;
        float z;
        float yaw_rad;
    };
    struct ProceduralTreeRenderable {
        std::size_t bark_prim_idx = 0;
        std::size_t foliage_prim_idx = 0;
    };
    std::vector<TreePlacement> treePlacements;
    std::vector<ProceduralTreeRenderable> proceduralTreeRenderables;
    std::uint64_t treeBreakCounter = 0;
    std::vector<UploadedPrimitive> uploadedPrimitives;
    std::vector<UploadedPrimitive> dirtClodPrimitives;
    std::vector<UploadedPrimitive> iceSlabPrimitives;
    MaterialGpuBundle materialBundle;
    struct VehicleSlot {
        offroad::vehicle::VehicleSpec spec{};
        std::optional<offroad::vehicle::VehicleHierarchy> hierarchy;
        std::vector<UploadedPrimitive> primitives;
        std::array<std::optional<std::size_t>, 4> wheel_node_indices{};
        std::optional<std::size_t> rear_frame_node_index{};
        std::optional<std::size_t> track_left_node{};
        std::optional<std::size_t> track_right_node{};
        std::array<std::optional<std::size_t>, 2> sprocket_nodes{};
        std::array<std::array<float, 3>, 2> sprocket_local_pos{};
        std::array<std::optional<std::size_t>, 2> idler_nodes{};
        std::array<std::array<float, 3>, 2> idler_local_pos{};
        std::array<std::optional<std::size_t>, 12> track_road_wheel_nodes{};
        std::array<std::array<float, 3>, 12> track_road_wheel_local_pos{};
        std::array<std::array<float, 3>, 4> wheel_local_bbox_centers{};
        std::array<float, 4> wheel_radii{0.389f, 0.389f, 0.389f, 0.389f};
        std::array<float, 4> wheel_widths{0.260f, 0.260f, 0.260f, 0.260f};
        offroad::physics::VehicleSuspensionConfig phys_config{};
        std::array<float, 3> wetness_min{-0.96f, -0.03f, -2.10f};
        std::array<float, 3> wetness_max{0.96f, 2.02f, 2.10f};
        std::array<float, 3> collider_center_local{0.0f, 1.15f, 0.0f};
        std::array<float, 3> collider_half_extents{0.935f, 0.85f, 2.020f};
        std::array<float, 2> chassis_half_extents_xz{0.935f, 2.020f};
        std::array<float, 3> exhaust_local_pos{-0.62f, 0.31f, 1.96f};
        std::array<float, 3> exhaust_local_dir{-0.12f, -0.18f, 0.976f};
        float env_probe_height_offset = 2.15f;
        float wheel_min_local_y = 0.0f;
        offroad::vehicle::BakedWheelTreadMap tread_map{};
        std::filesystem::path asset_path;
        std::size_t node_count = 0;
        std::size_t mesh_count = 0;
        std::size_t material_count = 0;
    };
    std::array<VehicleSlot, 3> vehicleSlots{};
    std::size_t activeVehicleSlotIdx = 0;
    if (cli.vehicle_id.has_value()) {
        if (const auto parsedKind = offroad::vehicle::parseVehicleKind(*cli.vehicle_id)) {
            activeVehicleSlotIdx = static_cast<std::size_t>(*parsedKind);
        } else {
            std::cerr << "Warning: unknown --vehicle value '" << *cli.vehicle_id
                      << "'; defaulting to Defender 90.\n";
        }
    }
    auto activeSlot = [&]() -> VehicleSlot& { return vehicleSlots[activeVehicleSlotIdx]; };
    auto activeVehicle = [&]() -> offroad::vehicle::VehicleHierarchy* {
        return vehicleSlots[activeVehicleSlotIdx].hierarchy
            ? &(*vehicleSlots[activeVehicleSlotIdx].hierarchy)
            : nullptr;
    };
    std::optional<offroad::physics::PhysicsWorld> physicsWorld;
    float frontBumperBottomYM = 0.360f;
    std::optional<offroad::audio::AudioSystem> audioSystem;
    std::array<std::optional<std::size_t>, 4> vehicleWheelNodeIndices{};
    std::optional<std::size_t> vehicleRearFrameNodeIndex{};
    std::optional<std::size_t> vehicleTrackLeftNode{};
    std::optional<std::size_t> vehicleTrackRightNode{};
    std::array<std::optional<std::size_t>, 2> vehicleSprocketNodes{};
    std::array<std::array<float, 3>, 2> vehicleSprocketLocalPos{};
    std::array<std::optional<std::size_t>, 2> vehicleIdlerNodes{};
    std::array<std::array<float, 3>, 2> vehicleIdlerLocalPos{};
    std::array<std::optional<std::size_t>, 12> vehicleTrackRoadWheelNodes{};
    std::array<std::array<float, 3>, 12> vehicleTrackRoadWheelLocalPos{};
    std::array<std::array<float, 3>, 4> vehicleWheelLocalBboxCenter{};
    auto syncActiveSlotVisuals = [&]() {
        const VehicleSlot& slot = activeSlot();
        frontBumperBottomYM = slot.spec.front_bumper_bottom_y;
        chassisBodyHalfExtentsXZ = slot.chassis_half_extents_xz;
        chassisColliderCenterLocal = slot.collider_center_local;
        chassisColliderHalfExtents = slot.collider_half_extents;
        vehicleWetnessMin = slot.wetness_min;
        vehicleWetnessMax = slot.wetness_max;
        envProbeHeightOffset = slot.env_probe_height_offset;
        vehicleWheelNodeIndices = slot.wheel_node_indices;
        vehicleRearFrameNodeIndex = slot.rear_frame_node_index;
        vehicleTrackLeftNode = slot.track_left_node;
        vehicleTrackRightNode = slot.track_right_node;
        vehicleSprocketNodes = slot.sprocket_nodes;
        vehicleSprocketLocalPos = slot.sprocket_local_pos;
        vehicleIdlerNodes = slot.idler_nodes;
        vehicleIdlerLocalPos = slot.idler_local_pos;
        vehicleTrackRoadWheelNodes = slot.track_road_wheel_nodes;
        vehicleTrackRoadWheelLocalPos = slot.track_road_wheel_local_pos;
        vehicleWheelLocalBboxCenter = slot.wheel_local_bbox_centers;
        wheelRadiiFromAsset = slot.wheel_radii;
        wheelWidthsFromAsset = slot.wheel_widths;

        offroad::world::ExhaustSmokeConfig smokeCfg = exhaustSmokeSystem.config();
        smokeCfg.exhaust_local_pos = slot.exhaust_local_pos;
        smokeCfg.exhaust_local_dir = slot.exhaust_local_dir;
        smokeCfg.min_rpm = slot.spec.engine_min_rpm * 0.75f;
        smokeCfg.idle_rpm = slot.spec.engine_min_rpm;
        smokeCfg.max_rpm = slot.spec.engine_max_rpm;
        exhaustSmokeSystem = offroad::world::ExhaustSmokeSystem(smokeCfg);
    };
    // Declared AFTER all Vulkan resources so reverse-order destruction always waits for GPU idle
    // before any pipeline, swapchain, buffer, image, or descriptor pool is destroyed (even on early return 1).
    struct DeviceIdleGuard {
        VkDevice device = VK_NULL_HANDLE;
        ~DeviceIdleGuard() {
            if (device != VK_NULL_HANDLE) {
                vkDeviceWaitIdle(device);
            }
        }
    } deviceIdleGuard;
    std::string selectedGpuName;
    const auto vertShaderPath = resolveShaderPath("static_mesh.vert.spv");
    const auto fragShaderPath = resolveShaderPath("static_mesh.frag.spv");
    const auto shadowVertShaderPath = resolveShaderPath("shadow_depth.vert.spv");
    const auto overlayVertShaderPath = resolveShaderPath("overlay.vert.spv");
    const auto overlayFragShaderPath = resolveShaderPath("overlay.frag.spv");
    const auto smokeVertShaderPath = resolveShaderPath("smoke.vert.spv");
    const auto smokeFragShaderPath = resolveShaderPath("smoke.frag.spv");
    const auto mudVertShaderPath = resolveShaderPath("mud.vert.spv");
    const auto mudFragShaderPath = resolveShaderPath("mud.frag.spv");
    const auto precipitationVertShaderPath = resolveShaderPath("precipitation.vert.spv");
    const auto precipitationFragShaderPath = resolveShaderPath("precipitation.frag.spv");
    const auto grassVertShaderPath = resolveShaderPath("grass.vert.spv");
    const auto grassFragShaderPath = resolveShaderPath("grass.frag.spv");
    const auto grassWheelVertShaderPath = resolveShaderPath("grass_wheel_dir.vert.spv");
    const auto grassWheelFragShaderPath = resolveShaderPath("grass_wheel_dir.frag.spv");
    const auto grassBodyVertShaderPath = resolveShaderPath("grass_body_deform.vert.spv");
    const auto grassBodyFragShaderPath = resolveShaderPath("grass_body_deform.frag.spv");
    const auto waterSimVertShaderPath = resolveShaderPath("water_sim.vert.spv");
    const auto waterSimFragShaderPath = resolveShaderPath("water_sim.frag.spv");
    const auto waterVertShaderPath = resolveShaderPath("water.vert.spv");
    const auto waterFragShaderPath = resolveShaderPath("water.frag.spv");
    const auto trackMaskVertShaderPath = resolveShaderPath("track_mask.vert.spv");
    const auto trackMaskFragShaderPath = resolveShaderPath("track_mask.frag.spv");
    const auto trackProfileFragShaderPath = resolveShaderPath("track_profile.frag.spv");
    std::size_t selectedDeviceIndex = 0;
    {
        std::vector<std::string> presentWarnings;
        const auto surfaceDiags = surface->queryDeviceDiagnostics(*physicalDevices, presentWarnings);
        for (const auto& warning : presentWarnings) {
            std::cerr << "Vulkan presentation warning: " << warning << '\n';
        }
        printSurfaceDiagnostics(surfaceDiags);

        const auto configSource = result.user_config_created
            ? offroad::renderer::GpuSelectionSource::DefaultConfig
            : offroad::renderer::GpuSelectionSource::UserConfig;

        const auto gpuSelection = offroad::renderer::selectPhysicalGpu(
            physicalDevices->devices(),
            surfaceDiags,
            result.config.graphics,
            cli.gpu_override,
            configSource
        );
        if (!gpuSelection.succeeded) {
            std::cerr << "Error: " << gpuSelection.error_message << '\n';
            return 1;
        }
        if (gpuSelection.manual_recovery_triggered) {
            const auto recovery = offroad::renderer::applyManualGpuRecovery(
                gpuSelection,
                result.config,
                userConfigPath
            );
            std::cerr << "GPU Selection Warning:\n"
                      << "  configured_mode: manual\n"
                      << "  configured_uuid: "
                      << (gpuSelection.requested_uuid.empty() ? "<none>" : gpuSelection.requested_uuid) << '\n'
                      << "  result: " << gpuSelection.manual_recovery_reason << '\n'
                      << "  recovery: switched to automatic\n"
                      << "  selected_gpu: " << gpuSelection.device_name << '\n'
                      << "  selected_uuid: " << gpuSelection.device_uuid
                      << (gpuSelection.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
                      << "  configuration_updated: " << (recovery.config_saved ? "true" : "false") << '\n';
            if (!recovery.config_saved && !recovery.save_error.empty()) {
                std::cerr << "  configuration_error: " << recovery.save_error << '\n';
            }
            for (const auto& warning : recovery.warnings) {
                std::cerr << "Config warning: " << warning << '\n';
            }
        }
        printGpuSelectionDiagnostics(gpuSelection);

        selectedGpuName = gpuSelection.device_name;
        selectedDeviceIndex = gpuSelection.selected_device_index;
        const auto& selectedPhysicalDevice =
            physicalDevices->devices()[selectedDeviceIndex];
        const auto& selectedSurfaceDiag =
            surfaceDiags[selectedDeviceIndex];

        const auto queueSelection = offroad::renderer::selectQueueFamilies(selectedSurfaceDiag);
        if (!queueSelection.succeeded) {
            std::cerr << "Error: " << queueSelection.error_message << '\n';
            return 1;
        }

        const auto devicePlan = offroad::renderer::buildVulkanDevicePlan(
            gpuSelection,
            selectedPhysicalDevice,
            selectedSurfaceDiag,
            queueSelection
        );
        if (!devicePlan.succeeded) {
            std::cerr << "Error: " << devicePlan.error_message << '\n';
            return 1;
        }

        std::string deviceError;
        logicalDevice = offroad::renderer::VulkanDevice::create(devicePlan, deviceError);
        if (!logicalDevice) {
            std::cerr << "Error: " << deviceError << '\n';
            return 1;
        }
        deviceIdleGuard.device = logicalDevice->handle();
        printLogicalDeviceDiagnostics(*logicalDevice);

        const auto windowDiag = window->diagnostics();
        offroad::renderer::SwapchainConfigRequest swapRequest;
        swapRequest.capabilities = selectedSurfaceDiag.capabilities;
        swapRequest.formats = selectedSurfaceDiag.formats;
        swapRequest.present_modes = selectedSurfaceDiag.present_modes;
        swapRequest.graphics_queue_family = logicalDevice->graphicsQueueFamily();
        swapRequest.present_queue_family = logicalDevice->presentQueueFamily();
        swapRequest.drawable_width = windowDiag.pixel_width;
        swapRequest.drawable_height = windowDiag.pixel_height;
        swapRequest.vsync = result.config.graphics.vsync;
        swapRequest.prefer_immediate_present = cli.benchmark_mode;

        std::string swapError;
        std::vector<std::string> swapWarnings;
        swapchain = offroad::renderer::VulkanSwapchain::create(
            logicalDevice->handle(),
            surface->handle(),
            swapRequest,
            swapError,
            swapWarnings
        );

        for (const auto& warning : swapWarnings) {
            std::cerr << "Vulkan swapchain warning: " << warning << '\n';
        }

        if (!swapchain) {
            std::cerr << "Error: " << swapError << '\n';
            return 1;
        }
        printSwapchainDiagnostics(*swapchain);

        std::string viewsError;
        swapchainImageViews = offroad::renderer::VulkanSwapchainImageViews::create(
            logicalDevice->handle(),
            *swapchain,
            viewsError
        );
        if (!swapchainImageViews) {
            std::cerr << "Error: " << viewsError << '\n';
            return 1;
        }
        printSwapchainImageViewsDiagnostics(*swapchainImageViews);

        std::string syncError;
        frameSync = offroad::renderer::VulkanFrameSync::create(
            logicalDevice->handle(),
            offroad::renderer::kDefaultFramesInFlight,
            swapchain->images().size(),
            syncError
        );
        if (!frameSync) {
            std::cerr << "Error: " << syncError << '\n';
            return 1;
        }
        printFrameSyncDiagnostics(*frameSync);

        std::string cmdError;
        commandPool = offroad::renderer::VulkanCommandPool::create(
            *logicalDevice,
            *frameSync,
            cmdError
        );
        if (!commandPool) {
            std::cerr << "Error: " << cmdError << '\n';
            return 1;
        }
        std::cout << "Vulkan Command Pool:\n"
                  << "  queue_family:    " << commandPool->queueFamilyIndex() << '\n'
                  << "  command_buffers: " << commandPool->commandBufferCount() << '\n';

        std::string execError;
        frameExecutor = offroad::renderer::VulkanFrameExecutor::create(
            *logicalDevice,
            execError
        );
        if (!frameExecutor) {
            std::cerr << "Error: " << execError << '\n';
            return 1;
        }

        std::string depthError;
        depthImage = offroad::renderer::VulkanDepthImage::create(
            *logicalDevice,
            *swapchain,
            depthError
        );
        if (!depthImage) {
            std::cerr << "Error: " << depthError << '\n';
            return 1;
        }

        std::string shadowError;
        shadowMap = offroad::renderer::VulkanShadowMap::create(
            *logicalDevice,
            offroad::renderer::VulkanShadowMap::kDefaultResolution,
            shadowError
        );
        if (!shadowMap) {
            std::cerr << "Error: " << shadowError << '\n';
            return 1;
        }
        std::cout << "Shadow Map: " << shadowMap->extent().width << "x"
                  << shadowMap->extent().height << " format=" << shadowMap->format()
                  << " linear_filter=" << (shadowMap->supportsLinearFiltering() ? "true" : "false")
                  << " mem=" << (shadowMap->memorySize() / 1024) << "KiB\n";

        {
            offroad::renderer::TrackMaskConfig trackMaskConfig;
            trackMaskConfig.frames_in_flight = frameSync->framesInFlight();
            std::string trackMaskError;
            trackMask = offroad::renderer::VulkanTrackMask::createFromFiles(
                *logicalDevice,
                trackMaskVertShaderPath,
                trackMaskFragShaderPath,
                trackMaskConfig,
                trackMaskError
            );
            if (!trackMask) {
                std::cerr << "Error creating track mask: " << trackMaskError << '\n';
                return 1;
            }
            std::cout << "Track Mask: " << trackMask->extent().width << "x"
                      << trackMask->extent().height << " "
                      << trackMask->capabilityReport() << '\n';

            offroad::renderer::TrackMaskConfig profCfg = trackMaskConfig;
            profCfg.resolution = 2048;
            profCfg.use_overwrite_blend = true;
            profCfg.use_rgba8_format = true;
            std::string profErr;
            trackProfileMask = offroad::renderer::VulkanTrackMask::createFromFiles(
                *logicalDevice,
                trackMaskVertShaderPath,
                trackProfileFragShaderPath,
                profCfg,
                profErr
            );
            if (!trackProfileMask) {
                std::cerr << "Error creating track profile mask: " << profErr << '\n';
                return 1;
            }
        }

        {
            offroad::renderer::GrassDeformMaskConfig deformCfg;
            deformCfg.frames_in_flight = frameSync->framesInFlight();
            std::string deformError;
            grassDeformMask = offroad::renderer::VulkanGrassDeformMask::createFromFiles(
                *logicalDevice,
                grassWheelVertShaderPath,
                grassWheelFragShaderPath,
                grassBodyVertShaderPath,
                grassBodyFragShaderPath,
                deformCfg,
                deformError
            );
            if (!grassDeformMask) {
                std::cerr << "Error creating grass deformation mask: " << deformError << '\n';
                return 1;
            }
        }

        offroad::renderer::ShadowPipelineConfig shadowConfig;
        shadowConfig.depth_format = shadowMap->format();
        shadowConfig.cull_mode = VK_CULL_MODE_BACK_BIT;
        shadowPipeline = offroad::renderer::VulkanShadowPipeline::createFromFile(
            logicalDevice->handle(),
            shadowVertShaderPath,
            shadowConfig,
            shadowError
        );
        if (!shadowPipeline) {
            std::cerr << "Error: " << shadowError << '\n';
            return 1;
        }

        shadowConfig.cull_mode = VK_CULL_MODE_NONE;
        doubleSidedShadowPipeline = offroad::renderer::VulkanShadowPipeline::createFromFile(
            logicalDevice->handle(),
            shadowVertShaderPath,
            shadowConfig,
            shadowError
        );
        if (!doubleSidedShadowPipeline) {
            std::cerr << "Error: " << shadowError << '\n';
            return 1;
        }

        sceneDescriptors.device = logicalDevice->handle();
        std::array<VkDescriptorSetLayoutBinding, 13> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        bindings[4].binding = 4;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        bindings[5].binding = 5;
        bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[5].descriptorCount = 1;
        bindings[5].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[6].binding = 6;
        bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[6].descriptorCount = 1;
        bindings[6].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[7].binding = 7;
        bindings[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[7].descriptorCount = 1;
        bindings[7].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[8].binding = 8;
        bindings[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[8].descriptorCount = 1;
        bindings[8].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[9].binding = 9;
        bindings[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[9].descriptorCount = 1;
        bindings[9].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[10].binding = 10;
        bindings[10].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[10].descriptorCount = 1;
        bindings[10].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[11].binding = 11;
        bindings[11].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[11].descriptorCount = 1;
        bindings[11].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[12].binding = 12;
        bindings[12].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[12].descriptorCount = 1;
        bindings[12].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo dslInfo{};
        dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslInfo.bindingCount = static_cast<std::uint32_t>(bindings.size());
        dslInfo.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(logicalDevice->handle(), &dslInfo, nullptr, &sceneDescriptors.layout) != VK_SUCCESS) {
            std::cerr << "Error: vkCreateDescriptorSetLayout failed.\n";
            return 1;
        }

        const std::uint32_t framesInFlight = frameSync->framesInFlight();
        const std::uint32_t totalSceneSets = framesInFlight * 7u;
        std::array<VkDescriptorPoolSize, 2> poolSizes{};
        poolSizes[0] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, totalSceneSets * 12u};
        poolSizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, totalSceneSets};

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = totalSceneSets;
        poolInfo.poolSizeCount = static_cast<std::uint32_t>(poolSizes.size());
        poolInfo.pPoolSizes = poolSizes.data();
        if (vkCreateDescriptorPool(logicalDevice->handle(), &poolInfo, nullptr, &sceneDescriptors.pool) != VK_SUCCESS) {
            std::cerr << "Error: vkCreateDescriptorPool failed.\n";
            return 1;
        }

        std::vector<VkDescriptorSetLayout> setLayouts(framesInFlight, sceneDescriptors.layout);
        VkDescriptorSetAllocateInfo allocSetInfo{};
        allocSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocSetInfo.descriptorPool = sceneDescriptors.pool;
        allocSetInfo.descriptorSetCount = framesInFlight;
        allocSetInfo.pSetLayouts = setLayouts.data();
        sceneDescriptorSets.resize(framesInFlight, VK_NULL_HANDLE);
        if (vkAllocateDescriptorSets(logicalDevice->handle(), &allocSetInfo, sceneDescriptorSets.data()) != VK_SUCCESS) {
            std::cerr << "Error: vkAllocateDescriptorSets failed.\n";
            return 1;
        }

        std::vector<VkDescriptorSetLayout> cubeSetLayouts(framesInFlight * 6u, sceneDescriptors.layout);
        VkDescriptorSetAllocateInfo allocCubeSetInfo{};
        allocCubeSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocCubeSetInfo.descriptorPool = sceneDescriptors.pool;
        allocCubeSetInfo.descriptorSetCount = framesInFlight * 6u;
        allocCubeSetInfo.pSetLayouts = cubeSetLayouts.data();
        envCubemapDescriptorSets.resize(framesInFlight * 6u, VK_NULL_HANDLE);
        if (vkAllocateDescriptorSets(logicalDevice->handle(), &allocCubeSetInfo, envCubemapDescriptorSets.data()) != VK_SUCCESS) {
            std::cerr << "Error: vkAllocateDescriptorSets failed for cubemap.\n";
            return 1;
        }

        sceneUniformBuffers.reserve(framesInFlight);
        for (std::uint32_t i = 0; i < framesInFlight; ++i) {
            std::string uboError;
            auto ubo = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                sizeof(offroad::renderer::SceneUniforms),
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                uboError
            );
            if (!ubo) {
                std::cerr << "Error creating scene uniform buffer: " << uboError << '\n';
                return 1;
            }
            sceneUniformBuffers.push_back(std::move(*ubo));

            VkDescriptorImageInfo shadowImgInfo{};
            shadowImgInfo.sampler = shadowMap->sampler();
            shadowImgInfo.imageView = shadowMap->imageView();
            shadowImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo trackMaskImgInfo{};
            trackMaskImgInfo.sampler = trackMask->sampler();
            trackMaskImgInfo.imageView = trackMask->imageView();
            trackMaskImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo wheelDirImgInfo{};
            wheelDirImgInfo.sampler = grassDeformMask->wheelDirSampler();
            wheelDirImgInfo.imageView = grassDeformMask->wheelDirImageView();
            wheelDirImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo bodyDeformImgInfo{};
            bodyDeformImgInfo.sampler = grassDeformMask->bodySampler();
            bodyDeformImgInfo.imageView = grassDeformMask->bodyImageView();
            bodyDeformImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = sceneUniformBuffers.back().handle();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(offroad::renderer::SceneUniforms);

            VkDescriptorImageInfo trackProfileImgInfo{
                trackProfileMask->sampler(),
                trackProfileMask->imageView(),
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };

            std::array<VkWriteDescriptorSet, 6> writes{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = sceneDescriptorSets[i];
            writes[0].dstBinding = 0;
            writes[0].descriptorCount = 1;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[0].pImageInfo = &shadowImgInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = sceneDescriptorSets[i];
            writes[1].dstBinding = 1;
            writes[1].descriptorCount = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[1].pBufferInfo = &uboInfo;

            writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[2].dstSet = sceneDescriptorSets[i];
            writes[2].dstBinding = 2;
            writes[2].descriptorCount = 1;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[2].pImageInfo = &trackMaskImgInfo;

            writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3].dstSet = sceneDescriptorSets[i];
            writes[3].dstBinding = 3;
            writes[3].descriptorCount = 1;
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[3].pImageInfo = &wheelDirImgInfo;

            writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[4].dstSet = sceneDescriptorSets[i];
            writes[4].dstBinding = 4;
            writes[4].descriptorCount = 1;
            writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[4].pImageInfo = &bodyDeformImgInfo;

            writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[5].dstSet = sceneDescriptorSets[i];
            writes[5].dstBinding = 10;
            writes[5].descriptorCount = 1;
            writes[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[5].pImageInfo = &trackProfileImgInfo;

            vkUpdateDescriptorSets(
                logicalDevice->handle(),
                static_cast<std::uint32_t>(writes.size()),
                writes.data(),
                0,
                nullptr
            );
        }

        envCubemapUniformBuffers.reserve(framesInFlight * 6u);
        for (std::uint32_t i = 0; i < framesInFlight * 6u; ++i) {
            std::string cubeUboErr;
            auto cubeUbo = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                sizeof(offroad::renderer::SceneUniforms),
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                cubeUboErr
            );
            if (!cubeUbo) {
                std::cerr << "Error creating env cubemap uniform buffer: " << cubeUboErr << '\n';
                return 1;
            }
            envCubemapUniformBuffers.push_back(std::move(*cubeUbo));

            VkDescriptorImageInfo shadowImgInfo{shadowMap->sampler(), shadowMap->imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo trackMaskImgInfo{trackMask->sampler(), trackMask->imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo wheelDirImgInfo{grassDeformMask->wheelDirSampler(), grassDeformMask->wheelDirImageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo bodyDeformImgInfo{grassDeformMask->bodySampler(), grassDeformMask->bodyImageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo trackProfileImgInfo{trackProfileMask->sampler(), trackProfileMask->imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo cubeUboInfo{envCubemapUniformBuffers.back().handle(), 0, sizeof(offroad::renderer::SceneUniforms)};

            std::array<VkWriteDescriptorSet, 6> cWrites{};
            cWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapDescriptorSets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shadowImgInfo, nullptr, nullptr};
            cWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapDescriptorSets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &cubeUboInfo, nullptr};
            cWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapDescriptorSets[i], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &trackMaskImgInfo, nullptr, nullptr};
            cWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapDescriptorSets[i], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &wheelDirImgInfo, nullptr, nullptr};
            cWrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapDescriptorSets[i], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bodyDeformImgInfo, nullptr, nullptr};
            cWrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapDescriptorSets[i], 10, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &trackProfileImgInfo, nullptr, nullptr};
            vkUpdateDescriptorSets(logicalDevice->handle(), static_cast<std::uint32_t>(cWrites.size()), cWrites.data(), 0, nullptr);
        }

        recreateSsrTargets = [&ssrTargets, &logicalDevice, &commandPool, &swapchain, &depthImage, &sceneDescriptorSets, &envCubemapDescriptorSets]() -> bool {
            ssrTargets.reset();
            ssrTargets.device = logicalDevice->handle();
            ssrTargets.extent = swapchain->extent();

            VkPhysicalDeviceMemoryProperties memProps{};
            vkGetPhysicalDeviceMemoryProperties(logicalDevice->physicalDevice(), &memProps);
            auto findMem = [&](std::uint32_t typeBits, VkMemoryPropertyFlags req) -> std::optional<std::uint32_t> {
                for (std::uint32_t mi = 0; mi < memProps.memoryTypeCount; ++mi) {
                    if ((typeBits & (1u << mi)) != 0u &&
                        (memProps.memoryTypes[mi].propertyFlags & req) == req) {
                        return mi;
                    }
                }
                return std::nullopt;
            };

            auto createSsrImg = [&](VkFormat fmt, VkImageAspectFlags aspect,
                                    VkImage& outImg, VkDeviceMemory& outMem,
                                    VkImageView& outView, VkSampler& outSampler,
                                    VkFilter filter) -> bool {
                VkImageCreateInfo ii{};
                ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ii.imageType = VK_IMAGE_TYPE_2D;
                ii.format = fmt;
                ii.extent = {ssrTargets.extent.width, ssrTargets.extent.height, 1};
                ii.mipLevels = 1;
                ii.arrayLayers = 1;
                ii.samples = VK_SAMPLE_COUNT_1_BIT;
                ii.tiling = VK_IMAGE_TILING_OPTIMAL;
                ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                if (vkCreateImage(ssrTargets.device, &ii, nullptr, &outImg) != VK_SUCCESS) {
                    return false;
                }
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(ssrTargets.device, outImg, &mr);
                const auto memIdx = findMem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (!memIdx) {
                    return false;
                }
                VkMemoryAllocateInfo ai{};
                ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                ai.allocationSize = mr.size;
                ai.memoryTypeIndex = *memIdx;
                if (vkAllocateMemory(ssrTargets.device, &ai, nullptr, &outMem) != VK_SUCCESS ||
                    vkBindImageMemory(ssrTargets.device, outImg, outMem, 0) != VK_SUCCESS) {
                    return false;
                }
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = outImg;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = fmt;
                vi.subresourceRange = {aspect, 0, 1, 0, 1};
                if (vkCreateImageView(ssrTargets.device, &vi, nullptr, &outView) != VK_SUCCESS) {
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
                return vkCreateSampler(ssrTargets.device, &si, nullptr, &outSampler) == VK_SUCCESS;
            };

            if (!createSsrImg(swapchain->imageFormat(), VK_IMAGE_ASPECT_COLOR_BIT,
                              ssrTargets.color_image, ssrTargets.color_memory,
                              ssrTargets.color_view, ssrTargets.color_sampler, VK_FILTER_LINEAR) ||
                !createSsrImg(depthImage->format(), VK_IMAGE_ASPECT_DEPTH_BIT,
                              ssrTargets.depth_image, ssrTargets.depth_memory,
                              ssrTargets.depth_view, ssrTargets.depth_sampler, VK_FILTER_NEAREST)) {
                return false;
            }

            std::array<VkImageMemoryBarrier, 2> ssrInitBarriers{};
            ssrInitBarriers[0] = {
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                0, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                ssrTargets.color_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
            };
            ssrInitBarriers[1] = {
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                0, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                ssrTargets.depth_image, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}
            };
            if (!logicalDevice.has_value() || !commandPool.has_value() ||
                !transitionImagesToShaderReadOneTime(
                    logicalDevice->handle(),
                    commandPool->handle(),
                    logicalDevice->graphicsQueue(),
                    ssrInitBarriers)) {
                return false;
            }

            for (std::size_t i = 0; i < sceneDescriptorSets.size(); ++i) {
                if (sceneDescriptorSets[i] == VK_NULL_HANDLE) {
                    continue;
                }
                VkDescriptorImageInfo cInfo{ssrTargets.color_sampler, ssrTargets.color_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkDescriptorImageInfo dInfo{ssrTargets.depth_sampler, ssrTargets.depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                std::array<VkWriteDescriptorSet, 2> ssrWrites{};
                ssrWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sceneDescriptorSets[i], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cInfo, nullptr, nullptr};
                ssrWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sceneDescriptorSets[i], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(ssrTargets.device, static_cast<std::uint32_t>(ssrWrites.size()), ssrWrites.data(), 0, nullptr);
            }
            for (std::size_t i = 0; i < envCubemapDescriptorSets.size(); ++i) {
                if (envCubemapDescriptorSets[i] == VK_NULL_HANDLE) {
                    continue;
                }
                VkDescriptorImageInfo cInfo{ssrTargets.color_sampler, ssrTargets.color_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkDescriptorImageInfo dInfo{ssrTargets.depth_sampler, ssrTargets.depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                std::array<VkWriteDescriptorSet, 2> ssrWrites{};
                ssrWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapDescriptorSets[i], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cInfo, nullptr, nullptr};
                ssrWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapDescriptorSets[i], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(ssrTargets.device, static_cast<std::uint32_t>(ssrWrites.size()), ssrWrites.data(), 0, nullptr);
            }
            return true;
        };

        if (!recreateSsrTargets()) {
            std::cerr << "Error: failed to create SSR scene copy targets.\n";
            return 1;
        }

        recreateEnvCubemapTargets = [&envCubemapTargets, &envCubemapInitialized, &logicalDevice, &commandPool, &swapchain, &depthImage, &sceneDescriptorSets, &envCubemapDescriptorSets]() -> bool {
            envCubemapTargets.reset();
            envCubemapInitialized = false;
            envCubemapTargets.device = logicalDevice->handle();

            VkPhysicalDeviceMemoryProperties memProps{};
            vkGetPhysicalDeviceMemoryProperties(logicalDevice->physicalDevice(), &memProps);
            auto findMem = [&](std::uint32_t typeBits, VkMemoryPropertyFlags req) -> std::optional<std::uint32_t> {
                for (std::uint32_t mi = 0; mi < memProps.memoryTypeCount; ++mi) {
                    if ((typeBits & (1u << mi)) != 0u &&
                        (memProps.memoryTypes[mi].propertyFlags & req) == req) {
                        return mi;
                    }
                }
                return std::nullopt;
            };

            constexpr std::uint32_t kSize = kEnvCubemapSize;
            constexpr std::uint32_t kMips = kEnvCubemapMipLevels;

            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = swapchain->imageFormat();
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
            if (vkCreateImage(envCubemapTargets.device, &ci, nullptr, &envCubemapTargets.color_image) != VK_SUCCESS) {
                return false;
            }
            VkMemoryRequirements cmr{};
            vkGetImageMemoryRequirements(envCubemapTargets.device, envCubemapTargets.color_image, &cmr);
            const auto cMemIdx = findMem(cmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!cMemIdx) {
                return false;
            }
            VkMemoryAllocateInfo cai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cmr.size, *cMemIdx};
            if (vkAllocateMemory(envCubemapTargets.device, &cai, nullptr, &envCubemapTargets.color_memory) != VK_SUCCESS ||
                vkBindImageMemory(envCubemapTargets.device, envCubemapTargets.color_image, envCubemapTargets.color_memory, 0) != VK_SUCCESS) {
                return false;
            }

            VkImageViewCreateInfo cvi{};
            cvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            cvi.image = envCubemapTargets.color_image;
            cvi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
            cvi.format = swapchain->imageFormat();
            cvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0, 6};
            if (vkCreateImageView(envCubemapTargets.device, &cvi, nullptr, &envCubemapTargets.cube_view) != VK_SUCCESS) {
                return false;
            }

            for (std::uint32_t face = 0; face < 6; ++face) {
                VkImageViewCreateInfo fvi{};
                fvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                fvi.image = envCubemapTargets.color_image;
                fvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                fvi.format = swapchain->imageFormat();
                fvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, face, 1};
                if (vkCreateImageView(envCubemapTargets.device, &fvi, nullptr, &envCubemapTargets.face_views[face]) != VK_SUCCESS) {
                    return false;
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
            if (vkCreateSampler(envCubemapTargets.device, &si, nullptr, &envCubemapTargets.sampler) != VK_SUCCESS) {
                return false;
            }

            VkImageCreateInfo di{};
            di.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            di.imageType = VK_IMAGE_TYPE_2D;
            di.format = depthImage->format();
            di.extent = {kSize, kSize, 1};
            di.mipLevels = 1;
            di.arrayLayers = 1;
            di.samples = VK_SAMPLE_COUNT_1_BIT;
            di.tiling = VK_IMAGE_TILING_OPTIMAL;
            di.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            di.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            di.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(envCubemapTargets.device, &di, nullptr, &envCubemapTargets.depth_image) != VK_SUCCESS) {
                return false;
            }
            VkMemoryRequirements dmr{};
            vkGetImageMemoryRequirements(envCubemapTargets.device, envCubemapTargets.depth_image, &dmr);
            const auto dMemIdx = findMem(dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!dMemIdx) {
                return false;
            }
            VkMemoryAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dmr.size, *dMemIdx};
            if (vkAllocateMemory(envCubemapTargets.device, &dai, nullptr, &envCubemapTargets.depth_memory) != VK_SUCCESS ||
                vkBindImageMemory(envCubemapTargets.device, envCubemapTargets.depth_image, envCubemapTargets.depth_memory, 0) != VK_SUCCESS) {
                return false;
            }
            VkImageViewCreateInfo dvi{};
            dvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            dvi.image = envCubemapTargets.depth_image;
            dvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            dvi.format = depthImage->format();
            dvi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(envCubemapTargets.device, &dvi, nullptr, &envCubemapTargets.depth_view) != VK_SUCCESS) {
                return false;
            }

            // 1x1 dummy cubemap bound during the cubemap render pass to avoid reading the render target itself
            VkImageCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            dci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            dci.imageType = VK_IMAGE_TYPE_2D;
            dci.format = swapchain->imageFormat();
            dci.extent = {1, 1, 1};
            dci.mipLevels = 1;
            dci.arrayLayers = 6;
            dci.samples = VK_SAMPLE_COUNT_1_BIT;
            dci.tiling = VK_IMAGE_TILING_OPTIMAL;
            dci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            dci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            dci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(envCubemapTargets.device, &dci, nullptr, &envCubemapTargets.dummy_cube_image) != VK_SUCCESS) {
                return false;
            }
            VkMemoryRequirements dcmr{};
            vkGetImageMemoryRequirements(envCubemapTargets.device, envCubemapTargets.dummy_cube_image, &dcmr);
            const auto dcMemIdx = findMem(dcmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!dcMemIdx) {
                return false;
            }
            VkMemoryAllocateInfo dcai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dcmr.size, *dcMemIdx};
            if (vkAllocateMemory(envCubemapTargets.device, &dcai, nullptr, &envCubemapTargets.dummy_cube_memory) != VK_SUCCESS ||
                vkBindImageMemory(envCubemapTargets.device, envCubemapTargets.dummy_cube_image, envCubemapTargets.dummy_cube_memory, 0) != VK_SUCCESS) {
                return false;
            }
            VkImageViewCreateInfo dcvi{};
            dcvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            dcvi.image = envCubemapTargets.dummy_cube_image;
            dcvi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
            dcvi.format = swapchain->imageFormat();
            dcvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6};
            if (vkCreateImageView(envCubemapTargets.device, &dcvi, nullptr, &envCubemapTargets.dummy_cube_view) != VK_SUCCESS) {
                return false;
            }
            VkSamplerCreateInfo dcsi{};
            dcsi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            dcsi.magFilter = VK_FILTER_LINEAR;
            dcsi.minFilter = VK_FILTER_LINEAR;
            dcsi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            dcsi.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            dcsi.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            dcsi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (vkCreateSampler(envCubemapTargets.device, &dcsi, nullptr, &envCubemapTargets.dummy_cube_sampler) != VK_SUCCESS) {
                return false;
            }

            std::array<VkImageMemoryBarrier, 2> cubeInitBarriers{};
            cubeInitBarriers[0] = {
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                0, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                envCubemapTargets.color_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0, 6}
            };
            cubeInitBarriers[1] = {
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                0, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                envCubemapTargets.dummy_cube_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6}
            };
            if (!logicalDevice.has_value() || !commandPool.has_value() ||
                !transitionImagesToShaderReadOneTime(
                    logicalDevice->handle(),
                    commandPool->handle(),
                    logicalDevice->graphicsQueue(),
                    cubeInitBarriers)) {
                return false;
            }

            VkDescriptorImageInfo cubeImgInfo{envCubemapTargets.sampler, envCubemapTargets.cube_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            for (VkDescriptorSet ds : sceneDescriptorSets) {
                if (ds == VK_NULL_HANDLE) continue;
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cubeImgInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(envCubemapTargets.device, 1, &w, 0, nullptr);
            }
            VkDescriptorImageInfo dummyCubeImgInfo{envCubemapTargets.dummy_cube_sampler, envCubemapTargets.dummy_cube_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            for (VkDescriptorSet ds : envCubemapDescriptorSets) {
                if (ds == VK_NULL_HANDLE) continue;
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dummyCubeImgInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(envCubemapTargets.device, 1, &w, 0, nullptr);
            }
            return true;
        };

        if (!recreateEnvCubemapTargets()) {
            std::cerr << "Error: failed to create dynamic environment cubemap targets.\n";
            return 1;
        }

        {
            vehicleWetness.device = logicalDevice->handle();
            constexpr std::size_t kVoxelCount =
                static_cast<std::size_t>(kVehicleWetnessW) * kVehicleWetnessH * kVehicleWetnessD;
            vehicleWetness.grid.assign(kVoxelCount, 0.0f);
            vehicleWetness.mud_grid.assign(kVoxelCount, 0.0f);
            vehicleWetness.upload_bytes.assign(kVoxelCount * 2u, 0u);

            VkImageCreateInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            wi.imageType = VK_IMAGE_TYPE_3D;
            wi.format = VK_FORMAT_R8G8_UNORM;
            wi.extent = {kVehicleWetnessW, kVehicleWetnessH, kVehicleWetnessD};
            wi.mipLevels = 1;
            wi.arrayLayers = 1;
            wi.samples = VK_SAMPLE_COUNT_1_BIT;
            wi.tiling = VK_IMAGE_TILING_OPTIMAL;
            wi.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            wi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            wi.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(vehicleWetness.device, &wi, nullptr, &vehicleWetness.image) != VK_SUCCESS) {
                std::cerr << "Error: failed to create 3D vehicle wetness image.\n";
                return 1;
            }

            VkMemoryRequirements wmr{};
            vkGetImageMemoryRequirements(vehicleWetness.device, vehicleWetness.image, &wmr);
            VkPhysicalDeviceMemoryProperties wMemProps{};
            vkGetPhysicalDeviceMemoryProperties(logicalDevice->physicalDevice(), &wMemProps);
            std::optional<std::uint32_t> wMemIdx;
            for (std::uint32_t mi = 0; mi < wMemProps.memoryTypeCount; ++mi) {
                if ((wmr.memoryTypeBits & (1u << mi)) != 0u &&
                    (wMemProps.memoryTypes[mi].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                    wMemIdx = mi;
                    break;
                }
            }
            if (!wMemIdx) {
                std::cerr << "Error: no device-local memory for 3D wetness image.\n";
                return 1;
            }
            VkMemoryAllocateInfo wai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, wmr.size, *wMemIdx};
            if (vkAllocateMemory(vehicleWetness.device, &wai, nullptr, &vehicleWetness.memory) != VK_SUCCESS ||
                vkBindImageMemory(vehicleWetness.device, vehicleWetness.image, vehicleWetness.memory, 0) != VK_SUCCESS) {
                std::cerr << "Error: failed to bind 3D wetness image memory.\n";
                return 1;
            }

            VkImageViewCreateInfo wvi{};
            wvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            wvi.image = vehicleWetness.image;
            wvi.viewType = VK_IMAGE_VIEW_TYPE_3D;
            wvi.format = VK_FORMAT_R8G8_UNORM;
            wvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(vehicleWetness.device, &wvi, nullptr, &vehicleWetness.image_view) != VK_SUCCESS) {
                std::cerr << "Error: failed to create 3D wetness image view.\n";
                return 1;
            }

            VkSamplerCreateInfo wsi{};
            wsi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            wsi.magFilter = VK_FILTER_LINEAR;
            wsi.minFilter = VK_FILTER_LINEAR;
            wsi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            wsi.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            wsi.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            wsi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (vkCreateSampler(vehicleWetness.device, &wsi, nullptr, &vehicleWetness.sampler) != VK_SUCCESS) {
                std::cerr << "Error: failed to create 3D wetness sampler.\n";
                return 1;
            }

            vehicleWetness.staging_buffers.reserve(framesInFlight);
            for (std::uint32_t i = 0; i < framesInFlight; ++i) {
                std::string wetBufErr;
                auto wb = offroad::renderer::VulkanBuffer::create(
                    *logicalDevice,
                    static_cast<VkDeviceSize>(kVoxelCount * 2u),
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    wetBufErr
                );
                if (!wb) {
                    std::cerr << "Error creating 3D wetness staging buffer: " << wetBufErr << '\n';
                    return 1;
                }
                vehicleWetness.staging_buffers.push_back(std::move(*wb));
            }

            VkDescriptorImageInfo wetImgInfo{vehicleWetness.sampler, vehicleWetness.image_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            for (VkDescriptorSet ds : sceneDescriptorSets) {
                if (ds == VK_NULL_HANDLE) continue;
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &wetImgInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(vehicleWetness.device, 1, &w, 0, nullptr);
            }
            for (VkDescriptorSet ds : envCubemapDescriptorSets) {
                if (ds == VK_NULL_HANDLE) continue;
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &wetImgInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(vehicleWetness.device, 1, &w, 0, nullptr);
            }
        }

        {
            std::string matInitErr;
            if (!initMaterialDescriptorLayoutAndDefaults(*logicalDevice, *commandPool, 64u, materialBundle, matInitErr)) {
                std::cerr << "Error initializing PBR material descriptors: " << matInitErr << '\n';
                return 1;
            }
        }

        offroad::renderer::StaticMeshPipelineConfig pipelineConfig;
        pipelineConfig.color_format = swapchain->imageFormat();
        pipelineConfig.depth_format = depthImage->format();
        pipelineConfig.enable_depth_test = true;
        pipelineConfig.descriptor_set_layout = sceneDescriptors.layout;
        pipelineConfig.material_descriptor_set_layout = materialBundle.layout;

        auto createStaticMeshVariantPipelines = [&](
            const offroad::renderer::StaticMeshPipelineConfig& baseCfg,
            std::string& err
        ) -> bool {
            const auto shaderDir = fragShaderPath.parent_path();
            const auto terrainFrag = shaderDir / "static_mesh_terrain.frag.spv";
            const auto vehReflFrag = shaderDir / "static_mesh_vehicle_refl.frag.spv";
            const auto vehStdFrag = shaderDir / "static_mesh_vehicle_std.frag.spv";
            const auto propOpaqueFrag = shaderDir / "static_mesh_prop_opaque.frag.spv";
            const auto propFadeFrag = shaderDir / "static_mesh_prop_fade.frag.spv";

            auto makePipe = [&](
                std::optional<offroad::renderer::VulkanMeshPipeline>& dst,
                const std::filesystem::path& fragPath,
                VkCullModeFlags cullMode
            ) -> bool {
                auto cfg = baseCfg;
                cfg.cull_mode = cullMode;
                dst = offroad::renderer::VulkanMeshPipeline::createFromFiles(
                    logicalDevice->handle(), vertShaderPath, fragPath, cfg, err
                );
                return dst.has_value();
            };

            return makePipe(meshVariants.terrain,         terrainFrag,    VK_CULL_MODE_BACK_BIT) &&
                   makePipe(meshVariants.vehicle_refl,    vehReflFrag,    VK_CULL_MODE_BACK_BIT) &&
                   makePipe(meshVariants.vehicle_refl_ds, vehReflFrag,    VK_CULL_MODE_NONE) &&
                   makePipe(meshVariants.vehicle_std,     vehStdFrag,     VK_CULL_MODE_BACK_BIT) &&
                   makePipe(meshVariants.vehicle_std_ds,  vehStdFrag,     VK_CULL_MODE_NONE) &&
                   makePipe(meshVariants.prop_opaque,     propOpaqueFrag, VK_CULL_MODE_BACK_BIT) &&
                   makePipe(meshVariants.prop_opaque_ds,  propOpaqueFrag, VK_CULL_MODE_NONE) &&
                   makePipe(meshVariants.prop_fade,       propFadeFrag,   VK_CULL_MODE_BACK_BIT) &&
                   makePipe(meshVariants.prop_fade_ds,    propFadeFrag,   VK_CULL_MODE_NONE) &&
                   makePipe(meshVariants.cubemap_terrain, terrainFrag,    VK_CULL_MODE_FRONT_BIT) &&
                   makePipe(meshVariants.cubemap_prop,    propOpaqueFrag, VK_CULL_MODE_FRONT_BIT);
        };

        std::string pipelineError;
        if (!createStaticMeshVariantPipelines(pipelineConfig, pipelineError)) {
            std::cerr << "Error: " << pipelineError << '\n';
            return 1;
        }
        meshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
            logicalDevice->handle(),
            vertShaderPath,
            fragShaderPath,
            pipelineConfig,
            pipelineError
        );
        if (!meshPipeline) {
            std::cerr << "Error: " << pipelineError << '\n';
            return 1;
        }

        pipelineConfig.cull_mode = VK_CULL_MODE_NONE;
        doubleSidedMeshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
            logicalDevice->handle(),
            vertShaderPath,
            fragShaderPath,
            pipelineConfig,
            pipelineError
        );
        if (!doubleSidedMeshPipeline) {
            std::cerr << "Error: " << pipelineError << '\n';
            return 1;
        }

        pipelineConfig.cull_mode = VK_CULL_MODE_FRONT_BIT;
        cubemapMeshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
            logicalDevice->handle(),
            vertShaderPath,
            fragShaderPath,
            pipelineConfig,
            pipelineError
        );
        if (!cubemapMeshPipeline) {
            std::cerr << "Error: " << pipelineError << '\n';
            return 1;
        }

        offroad::renderer::OverlayPipelineConfig overlayConfig;
        overlayConfig.color_format = swapchain->imageFormat();
        overlayConfig.depth_format = depthImage->format();
        overlayPipeline = offroad::renderer::VulkanOverlayPipeline::createFromFiles(
            logicalDevice->handle(),
            overlayVertShaderPath,
            overlayFragShaderPath,
            overlayConfig,
            pipelineError
        );
        if (!overlayPipeline) {
            std::cerr << "Error: " << pipelineError << '\n';
            return 1;
        }

        constexpr std::size_t kMaxOverlayVertices = 262144;
        const VkDeviceSize overlayBufferBytes =
            static_cast<VkDeviceSize>(kMaxOverlayVertices * sizeof(offroad::renderer::OverlayVertex));
        overlayVertexBuffers.reserve(frameSync->framesInFlight());
        for (std::uint32_t i = 0; i < frameSync->framesInFlight(); ++i) {
            std::string overlayBufError;
            auto vb = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                overlayBufferBytes,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                overlayBufError
            );
            if (!vb) {
                std::cerr << "Error creating overlay vertex buffer: " << overlayBufError << '\n';
                return 1;
            }
            overlayVertexBuffers.push_back(std::move(*vb));
        }

        offroad::renderer::SmokePipelineConfig smokeConfig;
        smokeConfig.color_format = swapchain->imageFormat();
        smokeConfig.depth_format = depthImage->format();
        smokePipeline = offroad::renderer::VulkanSmokePipeline::createFromFiles(
            logicalDevice->handle(),
            smokeVertShaderPath,
            smokeFragShaderPath,
            smokeConfig,
            pipelineError
        );
        if (!smokePipeline) {
            std::cerr << "Error creating smoke pipeline: " << pipelineError << '\n';
            return 1;
        }

        offroad::renderer::MudPipelineConfig mudConfig;
        mudConfig.color_format = swapchain->imageFormat();
        mudConfig.depth_format = depthImage->format();
        mudPipeline = offroad::renderer::VulkanMudPipeline::createFromFiles(
            logicalDevice->handle(),
            mudVertShaderPath,
            mudFragShaderPath,
            mudConfig,
            pipelineError
        );
        if (!mudPipeline) {
            std::cerr << "Error creating mud pipeline: " << pipelineError << '\n';
            return 1;
        }

        offroad::renderer::PrecipitationPipelineConfig precipConfig;
        precipConfig.color_format = swapchain->imageFormat();
        precipConfig.depth_format = depthImage->format();
        precipitationPipeline = offroad::renderer::VulkanPrecipitationPipeline::createFromFiles(
            logicalDevice->handle(),
            precipitationVertShaderPath,
            precipitationFragShaderPath,
            precipConfig,
            pipelineError
        );
        if (!precipitationPipeline) {
            std::cerr << "Error creating precipitation pipeline: " << pipelineError << '\n';
            return 1;
        }

        offroad::renderer::GrassPipelineConfig grassConfig;
        grassConfig.color_format = swapchain->imageFormat();
        grassConfig.depth_format = depthImage->format();
        grassConfig.descriptor_set_layout = sceneDescriptors.layout;
        grassPipeline = offroad::renderer::VulkanGrassPipeline::createFromFiles(
            logicalDevice->handle(),
            grassVertShaderPath,
            grassFragShaderPath,
            grassConfig,
            pipelineError
        );
        if (!grassPipeline) {
            std::cerr << "Error creating grass pipeline: " << pipelineError << '\n';
            return 1;
        }

        std::string waterSimError;
        waterSim = offroad::renderer::VulkanWaterSim::createFromFiles(
            *logicalDevice,
            waterSimVertShaderPath,
            waterSimFragShaderPath,
            offroad::renderer::makeWaterSimConfig(waterLagoonConfig),
            waterSimError
        );
        if (!waterSim) {
            std::cerr << "Error creating water sim: " << waterSimError << '\n';
            return 1;
        }

        waterDescriptors.device = logicalDevice->handle();
        std::array<VkDescriptorSetLayoutBinding, 9> waterBindings{};
        waterBindings[0].binding = 0;
        waterBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[0].descriptorCount = 1;
        waterBindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        waterBindings[1].binding = 1;
        waterBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        waterBindings[1].descriptorCount = 1;
        waterBindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        waterBindings[2].binding = 2;
        waterBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[2].descriptorCount = 1;
        waterBindings[2].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        waterBindings[3].binding = 3;
        waterBindings[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        waterBindings[3].descriptorCount = 1;
        waterBindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        waterBindings[4].binding = 4;
        waterBindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[4].descriptorCount = 1;
        waterBindings[4].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        waterBindings[5].binding = 5;
        waterBindings[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[5].descriptorCount = 1;
        waterBindings[5].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        waterBindings[6].binding = 6;
        waterBindings[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[6].descriptorCount = 1;
        waterBindings[6].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        waterBindings[7].binding = 7;
        waterBindings[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[7].descriptorCount = 1;
        waterBindings[7].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        waterBindings[8].binding = 8;
        waterBindings[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[8].descriptorCount = 1;
        waterBindings[8].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo waterDslInfo{};
        waterDslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        waterDslInfo.bindingCount = static_cast<std::uint32_t>(waterBindings.size());
        waterDslInfo.pBindings = waterBindings.data();
        if (vkCreateDescriptorSetLayout(logicalDevice->handle(), &waterDslInfo, nullptr, &waterDescriptors.layout) != VK_SUCCESS) {
            std::cerr << "Error: vkCreateDescriptorSetLayout failed for water.\n";
            return 1;
        }

        const std::uint32_t totalWaterSets = framesInFlight * 7u;
        std::array<VkDescriptorPoolSize, 2> waterPoolSizes{};
        waterPoolSizes[0] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, totalWaterSets * 7u};
        waterPoolSizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, totalWaterSets * 2u};

        VkDescriptorPoolCreateInfo waterPoolInfo{};
        waterPoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        waterPoolInfo.maxSets = totalWaterSets;
        waterPoolInfo.poolSizeCount = static_cast<std::uint32_t>(waterPoolSizes.size());
        waterPoolInfo.pPoolSizes = waterPoolSizes.data();
        if (vkCreateDescriptorPool(logicalDevice->handle(), &waterPoolInfo, nullptr, &waterDescriptors.pool) != VK_SUCCESS) {
            std::cerr << "Error: vkCreateDescriptorPool failed for water.\n";
            return 1;
        }

        std::vector<VkDescriptorSetLayout> waterSetLayouts(framesInFlight, waterDescriptors.layout);
        VkDescriptorSetAllocateInfo waterAllocInfo{};
        waterAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        waterAllocInfo.descriptorPool = waterDescriptors.pool;
        waterAllocInfo.descriptorSetCount = framesInFlight;
        waterAllocInfo.pSetLayouts = waterSetLayouts.data();
        waterDescriptorSets.resize(framesInFlight, VK_NULL_HANDLE);
        if (vkAllocateDescriptorSets(logicalDevice->handle(), &waterAllocInfo, waterDescriptorSets.data()) != VK_SUCCESS) {
            std::cerr << "Error: vkAllocateDescriptorSets failed for water.\n";
            return 1;
        }

        std::vector<VkDescriptorSetLayout> cubeWaterSetLayouts(framesInFlight * 6u, waterDescriptors.layout);
        VkDescriptorSetAllocateInfo cubeWaterAllocInfo{};
        cubeWaterAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        cubeWaterAllocInfo.descriptorPool = waterDescriptors.pool;
        cubeWaterAllocInfo.descriptorSetCount = framesInFlight * 6u;
        cubeWaterAllocInfo.pSetLayouts = cubeWaterSetLayouts.data();
        envCubemapWaterDescriptorSets.resize(framesInFlight * 6u, VK_NULL_HANDLE);
        if (vkAllocateDescriptorSets(logicalDevice->handle(), &cubeWaterAllocInfo, envCubemapWaterDescriptorSets.data()) != VK_SUCCESS) {
            std::cerr << "Error: vkAllocateDescriptorSets failed for cubemap water.\n";
            return 1;
        }

        auto initGridMaskGpu = [&](ScopedLagoonIceGpu& gpu,
                                   std::uint32_t res,
                                   VkFormat format,
                                   std::uint32_t bytesPerPixel,
                                   const char* label) -> bool {
            gpu.device = logicalDevice->handle();
            gpu.resolution = res;
            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = format;
            ici.extent = {gpu.resolution, gpu.resolution, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(gpu.device, &ici, nullptr, &gpu.image) != VK_SUCCESS) {
                std::cerr << "Error: vkCreateImage failed for " << label << ".\n";
                return false;
            }
            VkMemoryRequirements imr{};
            vkGetImageMemoryRequirements(gpu.device, gpu.image, &imr);
            VkPhysicalDeviceMemoryProperties memProps{};
            vkGetPhysicalDeviceMemoryProperties(logicalDevice->physicalDevice(), &memProps);
            std::uint32_t memTypeIdx = UINT32_MAX;
            for (std::uint32_t mi = 0; mi < memProps.memoryTypeCount; ++mi) {
                if ((imr.memoryTypeBits & (1u << mi)) &&
                    (memProps.memoryTypes[mi].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                    memTypeIdx = mi;
                    break;
                }
            }
            if (memTypeIdx == UINT32_MAX) {
                std::cerr << "Error: no suitable device-local memory type for " << label << ".\n";
                return false;
            }
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, imr.size, memTypeIdx};
            if (vkAllocateMemory(gpu.device, &mai, nullptr, &gpu.memory) != VK_SUCCESS ||
                vkBindImageMemory(gpu.device, gpu.image, gpu.memory, 0) != VK_SUCCESS) {
                std::cerr << "Error: vkAllocateMemory/vkBindImageMemory failed for " << label << ".\n";
                return false;
            }
            VkImageViewCreateInfo ivi{};
            ivi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivi.image = gpu.image;
            ivi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivi.format = format;
            ivi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(gpu.device, &ivi, nullptr, &gpu.image_view) != VK_SUCCESS) {
                std::cerr << "Error: vkCreateImageView failed for " << label << ".\n";
                return false;
            }
            VkSamplerCreateInfo isi{};
            isi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            isi.magFilter = VK_FILTER_LINEAR;
            isi.minFilter = VK_FILTER_LINEAR;
            isi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            isi.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            isi.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            isi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (vkCreateSampler(gpu.device, &isi, nullptr, &gpu.sampler) != VK_SUCCESS) {
                std::cerr << "Error: vkCreateSampler failed for " << label << ".\n";
                return false;
            }
            const VkDeviceSize gridBytes =
                static_cast<VkDeviceSize>(gpu.resolution) * gpu.resolution * bytesPerPixel;
            gpu.staging_buffers.reserve(framesInFlight);
            for (std::uint32_t i = 0; i < framesInFlight; ++i) {
                std::string stErr;
                auto sb = offroad::renderer::VulkanBuffer::create(
                    *logicalDevice,
                    gridBytes,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    stErr
                );
                if (!sb) {
                    std::cerr << "Error creating " << label << " staging buffer: " << stErr << '\n';
                    return false;
                }
                gpu.staging_buffers.push_back(std::move(*sb));
            }
            return true;
        };
        if (!initGridMaskGpu(lagoonIceGpu, lagoonIceSystem.config().resolution, VK_FORMAT_R8G8_UNORM, 2u, "lagoonIceGpu") ||
            !initGridMaskGpu(snowMaskGpu, snowAccumulationSystem.config().resolution, VK_FORMAT_R8G8B8A8_UNORM, 4u, "snowMaskGpu")) {
            return 1;
        }
        {
            VkDescriptorImageInfo snowImgInfo{snowMaskGpu.sampler, snowMaskGpu.image_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iceSceneImgInfo{lagoonIceGpu.sampler, lagoonIceGpu.image_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            for (VkDescriptorSet ds : sceneDescriptorSets) {
                if (ds == VK_NULL_HANDLE) continue;
                std::array<VkWriteDescriptorSet, 2> ws{};
                ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &snowImgInfo, nullptr, nullptr};
                ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 12, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iceSceneImgInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(logicalDevice->handle(), static_cast<std::uint32_t>(ws.size()), ws.data(), 0, nullptr);
            }
            for (VkDescriptorSet ds : envCubemapDescriptorSets) {
                if (ds == VK_NULL_HANDLE) continue;
                std::array<VkWriteDescriptorSet, 2> ws{};
                ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &snowImgInfo, nullptr, nullptr};
                ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 12, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iceSceneImgInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(logicalDevice->handle(), static_cast<std::uint32_t>(ws.size()), ws.data(), 0, nullptr);
            }
        }

        waterBubbleUniformBuffers.reserve(framesInFlight);
        for (std::uint32_t i = 0; i < framesInFlight; ++i) {
            std::string bUboErr;
            auto bUbo = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                sizeof(offroad::renderer::WaterBubbleRingUniforms),
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                bUboErr
            );
            if (!bUbo) {
                std::cerr << "Error creating water bubble uniform buffer: " << bUboErr << '\n';
                return 1;
            }
            offroad::renderer::WaterBubbleRingUniforms emptyRings{};
            (void)bUbo->uploadHostData(
                std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t*>(&emptyRings),
                    sizeof(emptyRings)
                ),
                bUboErr
            );
            waterBubbleUniformBuffers.push_back(std::move(*bUbo));

            VkDescriptorImageInfo shadowImgInfo{shadowMap->sampler(), shadowMap->imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo uboInfo{sceneUniformBuffers[i].handle(), 0, sizeof(offroad::renderer::SceneUniforms)};
            VkDescriptorImageInfo waveImgInfo{waterSim->waveSampler(), waterSim->waveImageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo bubbleUboInfo{waterBubbleUniformBuffers.back().handle(), 0, sizeof(offroad::renderer::WaterBubbleRingUniforms)};
            VkDescriptorImageInfo iceImgInfo{lagoonIceGpu.sampler, lagoonIceGpu.image_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo snowWaterImgInfo{snowMaskGpu.sampler, snowMaskGpu.image_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo trackWaterImgInfo{trackMask->sampler(), trackMask->imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo trackProfileWaterImgInfo{trackProfileMask->sampler(), trackProfileMask->imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

            std::array<VkWriteDescriptorSet, 8> wWrites{};
            wWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shadowImgInfo, nullptr, nullptr};
            wWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
            wWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &waveImgInfo, nullptr, nullptr};
            wWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 3, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bubbleUboInfo, nullptr};
            wWrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iceImgInfo, nullptr, nullptr};
            wWrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &snowWaterImgInfo, nullptr, nullptr};
            wWrites[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &trackWaterImgInfo, nullptr, nullptr};
            wWrites[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &trackProfileWaterImgInfo, nullptr, nullptr};
            vkUpdateDescriptorSets(logicalDevice->handle(), static_cast<std::uint32_t>(wWrites.size()), wWrites.data(), 0, nullptr);

            for (std::uint32_t f = 0; f < 6u; ++f) {
                const std::size_t idx = static_cast<std::size_t>(i) * 6u + f;
                VkDescriptorBufferInfo cubeUboInfo{envCubemapUniformBuffers[idx].handle(), 0, sizeof(offroad::renderer::SceneUniforms)};
                std::array<VkWriteDescriptorSet, 8> cwWrites{};
                cwWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapWaterDescriptorSets[idx], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shadowImgInfo, nullptr, nullptr};
                cwWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapWaterDescriptorSets[idx], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &cubeUboInfo, nullptr};
                cwWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapWaterDescriptorSets[idx], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &waveImgInfo, nullptr, nullptr};
                cwWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapWaterDescriptorSets[idx], 3, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bubbleUboInfo, nullptr};
                cwWrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapWaterDescriptorSets[idx], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iceImgInfo, nullptr, nullptr};
                cwWrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapWaterDescriptorSets[idx], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &snowWaterImgInfo, nullptr, nullptr};
                cwWrites[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapWaterDescriptorSets[idx], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &trackWaterImgInfo, nullptr, nullptr};
                cwWrites[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, envCubemapWaterDescriptorSets[idx], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &trackProfileWaterImgInfo, nullptr, nullptr};
                vkUpdateDescriptorSets(logicalDevice->handle(), static_cast<std::uint32_t>(cwWrites.size()), cwWrites.data(), 0, nullptr);
            }
        }

        offroad::renderer::WaterPipelineConfig waterConfig;
        waterConfig.color_format = swapchain->imageFormat();
        waterConfig.depth_format = depthImage->format();
        waterConfig.descriptor_set_layout = waterDescriptors.layout;
        waterPipeline = offroad::renderer::VulkanWaterPipeline::createFromFiles(
            logicalDevice->handle(),
            waterVertShaderPath,
            waterFragShaderPath,
            waterConfig,
            pipelineError
        );
        if (!waterPipeline) {
            std::cerr << "Error creating water pipeline: " << pipelineError << '\n';
            return 1;
        }

        const VkDeviceSize smokeBufferBytes = static_cast<VkDeviceSize>(
            offroad::renderer::VulkanSmokePipeline::kMaxSmokeVertices *
            sizeof(offroad::renderer::SmokeVertex)
        );
        smokeVertexBuffers.reserve(frameSync->framesInFlight());
        for (std::uint32_t i = 0; i < frameSync->framesInFlight(); ++i) {
            std::string smokeBufError;
            auto vb = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                smokeBufferBytes,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                smokeBufError
            );
            if (!vb) {
                std::cerr << "Error creating smoke vertex buffer: " << smokeBufError << '\n';
                return 1;
            }
            smokeVertexBuffers.push_back(std::move(*vb));
        }

        const VkDeviceSize mudBufferBytes = static_cast<VkDeviceSize>(
            offroad::renderer::VulkanMudPipeline::kMaxMudVertices *
            sizeof(offroad::renderer::MudVertex)
        );
        mudVertexBuffers.reserve(frameSync->framesInFlight());
        for (std::uint32_t i = 0; i < frameSync->framesInFlight(); ++i) {
            std::string mudBufError;
            auto vb = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                mudBufferBytes,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                mudBufError
            );
            if (!vb) {
                std::cerr << "Error creating mud vertex buffer: " << mudBufError << '\n';
                return 1;
            }
            mudVertexBuffers.push_back(std::move(*vb));
        }

        const VkDeviceSize precipBufferBytes = static_cast<VkDeviceSize>(
            offroad::renderer::VulkanPrecipitationPipeline::kMaxPrecipitationVertices *
            sizeof(offroad::renderer::PrecipitationVertex)
        );
        precipitationVertexBuffers.reserve(frameSync->framesInFlight());
        for (std::uint32_t i = 0; i < frameSync->framesInFlight(); ++i) {
            std::string precipBufError;
            auto vb = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                precipBufferBytes,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                precipBufError
            );
            if (!vb) {
                std::cerr << "Error creating precipitation vertex buffer: " << precipBufError << '\n';
                return 1;
            }
            precipitationVertexBuffers.push_back(std::move(*vb));
        }

        const auto assetPath = cli.asset_path.has_value()
            ? *cli.asset_path
            : resolveDefaultAssetPath();
        std::cout << "Loading asset: " << assetPath << '\n';

        std::string assetError;
        const auto loadedAsset = offroad::assets::loadAssetFromFile(assetPath, assetError);
        if (!loadedAsset) {
            std::cerr << "Error loading asset '" << assetPath << "': " << assetError << '\n';
            return 1;
        }

        std::string uploadError;
        const std::size_t assetFirstPrimIdx = uploadedPrimitives.size();
        if (!uploadAssetToGpu(
                *logicalDevice,
                *commandPool,
                *loadedAsset,
                uploadedPrimitives,
                uploadError,
                cli.verify_buffer_readback)) {
            std::cerr << "Error uploading asset '" << assetPath << "': " << uploadError << '\n';
            return 1;
        }
        const std::size_t assetEndPrimIdx = uploadedPrimitives.size();
        std::cout << "Uploaded " << uploadedPrimitives.size() << " asset primitive(s) to GPU.\n";

        offroad::world::TerrainConfig terrainConfig{};
        terrainConfig.seed = 1337;
        std::string terrainError;
        const auto terrainData = offroad::world::generateTestTerrain(terrainConfig, terrainError);
        if (!terrainData) {
            std::cerr << "Error generating procedural terrain: " << terrainError << '\n';
            return 1;
        }
        loadedTerrainData = terrainData;
        const auto propColliders = offroad::assets::extractAssetColliders(*loadedAsset);
        const bool hasMeshPropCollider = std::any_of(
            propColliders.begin(),
            propColliders.end(),
            [](const offroad::assets::AssetColliderPart& part) {
                return part.kind == offroad::assets::ColliderShapeKind::Mesh;
            }
        );
        const bool useDestructibleTrees = !propColliders.empty() && !hasMeshPropCollider;
        if (useDestructibleTrees) {
            for (std::size_t pi = assetFirstPrimIdx; pi < assetEndPrimIdx; ++pi) {
                uploadedPrimitives[pi].is_tree_template = true;
            }
            const std::array<float, 16> identityM{
                1.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f
            };
            treePlacements = cli.asset_path.has_value()
                ? std::vector<TreePlacement>{{0.0f, 0.0f, 0.0f}}
                : std::vector<TreePlacement>{
                    {  0.0f,   0.0f, 0.00f},
                    { -7.0f,  -6.5f, 0.85f},
                    { 14.0f,  -4.0f, 1.95f},
                    { 16.5f,   7.5f, 3.10f},
                    { -3.5f, -15.5f, 4.25f},
                    { 11.0f, -18.0f, 5.40f},
                    { 22.0f,  16.0f, 2.35f}
                };
            proceduralTreeRenderables.clear();
            proceduralTreeRenderables.reserve(treePlacements.size());
            std::vector<offroad::world::TreeTemplateSubmesh> templateSubmeshes;
            std::vector<offroad::world::TreeLeafSource> leafSources;
            leafSources.reserve(treePlacements.size());
            const std::array<float, 4> whiteVertexTint{1.0f, 1.0f, 1.0f, 1.0f};
            for (std::size_t ti = 0; ti < treePlacements.size(); ++ti) {
                const auto& tp = treePlacements[ti];
                offroad::world::DeciduousTreeConfig decCfg{};
                decCfg.seed = offroad::world::makeTreeSeedFromPlacement(ti, tp.x, tp.z);
                const auto decMesh = offroad::world::buildProceduralDeciduousTreeMesh(decCfg);

                const std::size_t barkIdx = uploadedPrimitives.size();
                std::string treeUpErr;
                if (!uploadIndexedMeshToGpu(
                        *logicalDevice,
                        *commandPool,
                        decMesh.bark_vertices,
                        decMesh.bark_indices,
                        whiteVertexTint,
                        identityM,
                        uploadedPrimitives,
                        treeUpErr,
                        std::nullopt,
                        false,
                        false,
                        cli.verify_buffer_readback)) {
                    std::cerr << "Error uploading procedural tree bark " << ti << ": " << treeUpErr << '\n';
                    return 1;
                }
                uploadedPrimitives[barkIdx].is_tree_template = true;
                if (materialBundle.tree_bark_set != VK_NULL_HANDLE) {
                    uploadedPrimitives[barkIdx].material_descriptor_set = materialBundle.tree_bark_set;
                    uploadedPrimitives[barkIdx].pbr_flags = materialBundle.tree_bark_pbr_flags;
                }

                const std::size_t foliageIdx = uploadedPrimitives.size();
                if (!uploadIndexedMeshToGpu(
                        *logicalDevice,
                        *commandPool,
                        decMesh.foliage_vertices,
                        decMesh.foliage_indices,
                        whiteVertexTint,
                        identityM,
                        uploadedPrimitives,
                        treeUpErr,
                        std::nullopt,
                        false,
                        true,
                        cli.verify_buffer_readback)) {
                    std::cerr << "Error uploading procedural tree foliage " << ti << ": " << treeUpErr << '\n';
                    return 1;
                }
                uploadedPrimitives[foliageIdx].is_tree_template = true;

                proceduralTreeRenderables.push_back(ProceduralTreeRenderable{barkIdx, foliageIdx});

                offroad::world::TreeLeafSource leafSrc{};
                leafSrc.world_position = {tp.x, terrainData->sampleHeight(tp.x, tp.z), tp.z};
                leafSrc.yaw_rad = tp.yaw_rad;
                leafSrc.local_anchors = decMesh.leaf_spawn_anchors;
                leafSrc.palette_linear = decMesh.leaf_palette_linear;
                leafSources.push_back(std::move(leafSrc));

                if (ti == 0u) {
                    offroad::world::TreeTemplateSubmesh barkSub{};
                    barkSub.vertices = decMesh.bark_vertices;
                    barkSub.indices = decMesh.bark_indices;
                    barkSub.base_color = whiteVertexTint;
                    barkSub.double_sided = false;
                    barkSub.is_trunk = true;
                    barkSub.template_prim_index = barkIdx;
                    templateSubmeshes.push_back(std::move(barkSub));

                    // Subsample whole 5-lobed maple leaves for dynamic TreeFractureSystem slots
                    // so dense standing trees never overflow kMaxVerticesPerSlot / kMaxIndicesPerSlot.
                    constexpr std::size_t kLeafV = offroad::world::FallingLeavesSystem::kVertsPerLeaf;
                    constexpr std::size_t kLeafI = offroad::world::FallingLeavesSystem::kIndicesPerLeaf;
                    const std::size_t maxFoliageVerts =
                        (offroad::world::TreeFractureSystem::kMaxVerticesPerSlot > decMesh.bark_vertices.size() + 512u)
                            ? (offroad::world::TreeFractureSystem::kMaxVerticesPerSlot - decMesh.bark_vertices.size() - 512u)
                            : 0u;
                    const std::size_t maxFoliageLeavesByV = maxFoliageVerts / kLeafV;
                    const std::size_t maxFoliageIndices =
                        (offroad::world::TreeFractureSystem::kMaxIndicesPerSlot > decMesh.bark_indices.size() + 1536u)
                            ? (offroad::world::TreeFractureSystem::kMaxIndicesPerSlot - decMesh.bark_indices.size() - 1536u)
                            : 0u;
                    const std::size_t maxFoliageLeavesByI = maxFoliageIndices / kLeafI;
                    const std::size_t maxLeaves = std::min(maxFoliageLeavesByV, maxFoliageLeavesByI);
                    const std::size_t totalLeaves = decMesh.foliage_vertices.size() / kLeafV;

                    offroad::world::TreeTemplateSubmesh foliageSub{};
                    foliageSub.base_color = whiteVertexTint;
                    foliageSub.double_sided = true;
                    foliageSub.is_trunk = false;
                    foliageSub.template_prim_index = foliageIdx;
                    if (totalLeaves <= maxLeaves) {
                        foliageSub.vertices = decMesh.foliage_vertices;
                        foliageSub.indices = decMesh.foliage_indices;
                    } else if (maxLeaves > 0u) {
                        foliageSub.vertices.reserve(maxLeaves * kLeafV);
                        foliageSub.indices.reserve(maxLeaves * kLeafI);
                        for (std::size_t k = 0; k < maxLeaves; ++k) {
                            const std::size_t srcLeaf = (k * totalLeaves) / maxLeaves;
                            const std::size_t srcVBase = srcLeaf * kLeafV;
                            const std::size_t srcIBase = srcLeaf * kLeafI;
                            if (srcVBase + kLeafV > decMesh.foliage_vertices.size() ||
                                srcIBase + kLeafI > decMesh.foliage_indices.size()) {
                                break;
                            }
                            const std::uint32_t dstVBase = static_cast<std::uint32_t>(foliageSub.vertices.size());
                            for (std::size_t v = 0; v < kLeafV; ++v) {
                                foliageSub.vertices.push_back(decMesh.foliage_vertices[srcVBase + v]);
                            }
                            for (std::size_t i = 0; i < kLeafI; ++i) {
                                foliageSub.indices.push_back(
                                    dstVBase + (decMesh.foliage_indices[srcIBase + i] - static_cast<std::uint32_t>(srcVBase))
                                );
                            }
                        }
                    }
                    templateSubmeshes.push_back(std::move(foliageSub));
                }

                const std::size_t totalVerts = decMesh.bark_vertices.size() + decMesh.foliage_vertices.size();
                const std::size_t totalTris = (decMesh.bark_indices.size() + decMesh.foliage_indices.size()) / 3u;
                const std::size_t leafCount = decMesh.foliage_indices.size() / offroad::world::FallingLeavesSystem::kIndicesPerLeaf;
                std::cout << "Procedural deciduous tree[" << ti << "] at (" << tp.x << ", " << tp.z
                          << ") palette=" << decMesh.palette_name
                          << " leaves=" << leafCount
                          << " verts=" << totalVerts << " tris=" << totalTris
                          << " height=" << (decMesh.bounds.max[1] - decMesh.bounds.min[1]) << "m\n";
            }
            treeFractureSystem.setTemplateSubmeshes(std::move(templateSubmeshes));
            fallingLeavesSystem.setTreeSources(std::move(leafSources));
            const std::vector<std::uint8_t> initLeafV(
                offroad::world::FallingLeavesSystem::kMaxLeaves *
                    offroad::world::FallingLeavesSystem::kVertsPerLeaf *
                    sizeof(offroad::assets::AssetVertex),
                std::uint8_t{0}
            );
            // Index topology for maple leaves is 100% static: pre-build and upload ONE immutable IB at startup.
            std::vector<std::uint32_t> staticLeafIndices;
            staticLeafIndices.reserve(
                offroad::world::FallingLeavesSystem::kMaxLeaves *
                offroad::world::FallingLeavesSystem::kIndicesPerLeaf
            );
            for (std::size_t li = 0; li < offroad::world::FallingLeavesSystem::kMaxLeaves; ++li) {
                const std::uint32_t baseIdx = static_cast<std::uint32_t>(
                    li * offroad::world::FallingLeavesSystem::kVertsPerLeaf
                );
                for (std::uint32_t si = 0; si < 10u; ++si) {
                    staticLeafIndices.push_back(baseIdx + 0u);
                    staticLeafIndices.push_back(baseIdx + 1u + si);
                    staticLeafIndices.push_back(baseIdx + 1u + ((si + 1u) % 10u));
                }
            }
            fallingLeavesVbMap.reset();
            fallingLeavesVbs.clear();
            fallingLeavesStaticIb.reset();
            fallingLeavesVbs.reserve(offroad::renderer::kDefaultFramesInFlight);
            auto leafIRes = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t*>(staticLeafIndices.data()),
                    staticLeafIndices.size() * sizeof(std::uint32_t)
                )
            );
            bool leafBufsOk = leafIRes.buffer.has_value();
            if (leafBufsOk) {
                fallingLeavesStaticIb = std::move(*leafIRes.buffer);
                fallingLeavesVbMap.device = logicalDevice->handle();
                for (std::uint32_t fi = 0; fi < offroad::renderer::kDefaultFramesInFlight; ++fi) {
                    auto leafVRes = offroad::renderer::VulkanBuffer::createHostVisibleWithData(
                        *logicalDevice,
                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                        initLeafV
                    );
                    if (!leafVRes.buffer.has_value()) {
                        leafBufsOk = false;
                        break;
                    }
                    void* mappedPtr = nullptr;
                    if (vkMapMemory(
                            logicalDevice->handle(),
                            leafVRes.buffer->memory(),
                            0,
                            leafVRes.buffer->size(),
                            0,
                            &mappedPtr) != VK_SUCCESS || mappedPtr == nullptr) {
                        leafBufsOk = false;
                        break;
                    }
                    fallingLeavesVbMap.memories.push_back(leafVRes.buffer->memory());
                    fallingLeavesVbMap.mapped.push_back(mappedPtr);
                    fallingLeavesVbs.push_back(std::move(*leafVRes.buffer));
                }
            }
            if (!leafBufsOk) {
                fallingLeavesVbMap.reset();
                fallingLeavesVbs.clear();
                fallingLeavesStaticIb.reset();
                std::cerr << "Warning: failed to pre-allocate falling leaves GPU buffers.\n";
            }
        } else {
            const float propWorldY = terrainData->sampleHeight(0.0f, 0.0f);
            for (std::size_t pi = assetFirstPrimIdx; pi < assetEndPrimIdx; ++pi) {
                uploadedPrimitives[pi].model_matrix[13] += propWorldY;
            }
        }
        if (waterSim) {
            std::string depthMapError;
            if (!waterSim->uploadTerrainDepthMap(*logicalDevice, *commandPool, *terrainData, depthMapError)) {
                std::cerr << "Warning: Water depth map upload failed: " << depthMapError << '\n';
            }
        }

        std::string terrainMeshError;
        const auto terrainMesh = offroad::world::buildTerrainMesh(*terrainData, terrainMeshError);
        if (!terrainMesh) {
            std::cerr << "Error building procedural terrain mesh: " << terrainMeshError << '\n';
            return 1;
        }

        const std::array<float, 16> terrainIdentity{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
        const std::array<float, 4> terrainBaseColor{0.21f, 0.25f, 0.13f, 1.0f};
        std::string terrainUploadError;
        const std::size_t terrainPrimIdx = uploadedPrimitives.size();
        if (!uploadIndexedMeshToGpu(
                *logicalDevice,
                *commandPool,
                terrainMesh->vertices,
                terrainMesh->indices,
                terrainBaseColor,
                terrainIdentity,
                uploadedPrimitives,
                terrainUploadError,
                std::nullopt,
                false,
                false,
                cli.verify_buffer_readback)) {
            std::cerr << "Error uploading procedural terrain: " << terrainUploadError << '\n';
            return 1;
        }
        uploadedPrimitives[terrainPrimIdx].is_terrain = true;

        // Procedural static boulder obstacle for rigid-body crash testing (exact visual-collision match)
        constexpr float kBoulderWorldX = 6.0f;
        constexpr float kBoulderWorldZ = -15.0f;
        const auto boulderMesh = offroad::world::buildProceduralBoulderMesh();
        const float boulderWorldY =
            terrainData->sampleHeight(kBoulderWorldX, kBoulderWorldZ) - boulderMesh.bounds.min[1] - 0.28f;
        const std::array<float, 16> boulderModelMatrix{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            kBoulderWorldX, boulderWorldY, kBoulderWorldZ, 1.0f
        };
        const std::array<float, 4> boulderBaseColor{0.36f, 0.34f, 0.31f, 1.0f};
        std::string boulderUploadError;
        if (!uploadIndexedMeshToGpu(
                *logicalDevice,
                *commandPool,
                boulderMesh.vertices,
                boulderMesh.indices,
                boulderBaseColor,
                boulderModelMatrix,
                uploadedPrimitives,
                boulderUploadError,
                std::nullopt,
                false,
                false,
                cli.verify_buffer_readback)) {
            std::cerr << "Error uploading procedural boulder: " << boulderUploadError << '\n';
            return 1;
        }
        std::cout << "Static boulder placed at (" << kBoulderWorldX << ", " << boulderWorldY << ", " << kBoulderWorldZ
                  << "), size=(" << (boulderMesh.bounds.max[0] - boulderMesh.bounds.min[0]) << " x "
                  << (boulderMesh.bounds.max[1] - boulderMesh.bounds.min[1]) << " x "
                  << (boulderMesh.bounds.max[2] - boulderMesh.bounds.min[2]) << " m)\n";

        {
            const auto clodMeshes = offroad::world::buildProceduralDirtClodMeshes(dirtClodSystem.config().seed);
            const std::array<float, 4> clodDefaultColor{0.18f, 0.13f, 0.09f, 0.92f};
            for (const auto& cm : clodMeshes) {
                std::string clodUploadErr;
                if (!uploadIndexedMeshToGpu(
                        *logicalDevice,
                        *commandPool,
                        cm.vertices,
                        cm.indices,
                        clodDefaultColor,
                        terrainIdentity,
                        dirtClodPrimitives,
                        clodUploadErr,
                        std::nullopt,
                        false,
                        false,
                        cli.verify_buffer_readback)) {
                    std::cerr << "Error uploading procedural dirt clod mesh: " << clodUploadErr << '\n';
                    return 1;
                }
            }
            const auto iceSlabMesh = offroad::world::buildProceduralIceSlabMesh();
            const std::array<float, 4> iceSlabDefaultColor{0.80f, 0.88f, 0.94f, 0.92f};
            std::string iceSlabUploadErr;
            if (!uploadIndexedMeshToGpu(
                    *logicalDevice,
                    *commandPool,
                    iceSlabMesh.vertices,
                    iceSlabMesh.indices,
                    iceSlabDefaultColor,
                    terrainIdentity,
                    iceSlabPrimitives,
                    iceSlabUploadErr,
                    std::nullopt,
                    false,
                    false,
                    cli.verify_buffer_readback)) {
                std::cerr << "Error uploading procedural ice slab mesh: " << iceSlabUploadErr << '\n';
                return 1;
            }
        }

        grassField = offroad::world::generateGrassField(*terrainData);
        if (!grassField.instances.empty() &&
            !grassTuftMesh.vertices.empty() &&
            !grassTuftMesh.indices.empty()) {
            auto toBytes = [](auto spanData) {
                const auto raw = std::as_bytes(spanData);
                return std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t*>(raw.data()),
                    raw.size()
                );
            };
            auto vbUpload = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                toBytes(std::span<const offroad::world::GrassVertex>(grassTuftMesh.vertices))
            );
            auto ibUpload = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                toBytes(std::span<const std::uint32_t>(grassTuftMesh.indices))
            );
            auto instUpload = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                toBytes(std::span<const offroad::world::GrassInstance>(grassField.instances))
            );
            if (vbUpload.status == offroad::renderer::BufferUploadStatus::Succeeded &&
                ibUpload.status == offroad::renderer::BufferUploadStatus::Succeeded &&
                instUpload.status == offroad::renderer::BufferUploadStatus::Succeeded &&
                vbUpload.buffer && ibUpload.buffer && instUpload.buffer) {
                grassVertexBuffer = std::move(*vbUpload.buffer);
                grassIndexBuffer = std::move(*ibUpload.buffer);
                grassInstanceBuffer = std::move(*instUpload.buffer);
                std::cout << "Grass Field: " << grassField.instances.size()
                          << " tufts across " << grassField.chunks.size() << " chunks\n";
            } else {
                std::cerr << "Warning: Grass GPU buffer upload failed; continuing without 3D grass.\n";
            }
        }
        std::cout << "Uploaded procedural terrain ("
                  << terrainMesh->vertices.size() << " vertices, "
                  << terrainMesh->indices.size() << " indices) as 1 mesh.\n";

        waterLagoonConfig = terrainData->config.lagoon;
        if (waterLagoonConfig.enabled) {
            lagoonIceSystem.configure(waterLagoonConfig, &(*terrainData));
        }
        snowAccumulationSystem.configure(&(*terrainData), waterLagoonConfig.enabled ? &lagoonIceSystem : nullptr);
        if (waterLagoonConfig.enabled) {
            std::string waterMeshError;
            const auto waterMesh = offroad::world::buildWaterMesh(*terrainData, waterLagoonConfig, 128, waterMeshError);
            if (!waterMesh) {
                std::cerr << "Error building water mesh: " << waterMeshError << '\n';
                return 1;
            }
            const auto wVbBytes = std::as_bytes(std::span<const offroad::world::WaterVertex>(waterMesh->vertices));
            auto wVbRes = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(wVbBytes.data()), wVbBytes.size())
            );
            if (wVbRes.status != offroad::renderer::BufferUploadStatus::Succeeded || !wVbRes.buffer) {
                std::cerr << "Error uploading water vertex buffer: " << wVbRes.error << '\n';
                return 1;
            }
            const auto wIbBytes = std::as_bytes(std::span<const std::uint32_t>(waterMesh->indices));
            auto wIbRes = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(wIbBytes.data()), wIbBytes.size())
            );
            if (wIbRes.status != offroad::renderer::BufferUploadStatus::Succeeded || !wIbRes.buffer) {
                std::cerr << "Error uploading water index buffer: " << wIbRes.error << '\n';
                return 1;
            }
            waterVertexBuffer = std::move(*wVbRes.buffer);
            waterIndexBuffer = std::move(*wIbRes.buffer);
            waterIndexCount = static_cast<std::uint32_t>(waterMesh->indices.size());
        }

        for (std::size_t slotIdx = 0; slotIdx < vehicleSlots.size(); ++slotIdx) {
            VehicleSlot& slot = vehicleSlots[slotIdx];
            slot.spec = offroad::vehicle::vehicleSpecForKind(
                static_cast<offroad::vehicle::VehicleKind>(slotIdx)
            );
            slot.asset_path = resolveBaseRelativePath(std::filesystem::path(slot.spec.asset_relative_path));
            std::string vehicleAssetError;
            auto loadedVehicleAsset = offroad::assets::loadAssetFromFile(
                slot.asset_path,
                vehicleAssetError
            );
            if (!loadedVehicleAsset) {
                std::cerr << "Error loading vehicle asset '" << slot.asset_path << "': "
                          << vehicleAssetError << '\n';
                return 1;
            }
            slot.node_count = loadedVehicleAsset->nodes.size();
            slot.mesh_count = loadedVehicleAsset->meshes.size();
            slot.material_count = loadedVehicleAsset->materials.size();
            slot.hierarchy.emplace(std::move(*loadedVehicleAsset));
            slot.hierarchy->setRootPosition({0.0f, 0.0f, 0.0f});
            slot.hierarchy->updateWorldTransforms();

            slot.chassis_half_extents_xz = {
                slot.spec.snow_footprint_half_x_m,
                slot.spec.snow_footprint_half_z_m
            };
            slot.exhaust_local_pos = slot.spec.exhaust_local_pos;
            slot.exhaust_local_dir = slot.spec.exhaust_local_dir;
            slot.wheel_radii.fill(slot.spec.wheel_radius_m);
            slot.wheel_widths.fill(slot.spec.wheel_width_m);

            offroad::assets::BoundingBox chassisVisBounds{};
            offroad::assets::BoundingBox fullBodyBounds{};
            const auto& vAsset = slot.hierarchy->asset();
            for (std::size_t ni = 0; ni < vAsset.nodes.size(); ++ni) {
                const auto& node = vAsset.nodes[ni];
                if (node.isCollisionOnly() || isSocketNodeName(node.name) ||
                    !node.mesh_index.has_value() || *node.mesh_index >= vAsset.meshes.size()) {
                    continue;
                }
                const bool isMainWheel = (node.name.rfind("Wheel_", 0) == 0);
                const bool isSpareWheel = (node.name == "Spare_Wheel");
                if (isMainWheel) {
                    continue;
                }
                const auto& worldMat = slot.hierarchy->nodeWorldMatrix(ni);
                const auto& mesh = vAsset.meshes[*node.mesh_index];
                for (const auto& prim : mesh.primitives) {
                    if (!prim.bounds.valid) {
                        continue;
                    }
                    const float pMin[3]{
                        prim.bounds.min[0] + worldMat[12],
                        prim.bounds.min[1] + worldMat[13],
                        prim.bounds.min[2] + worldMat[14]
                    };
                    const float pMax[3]{
                        prim.bounds.max[0] + worldMat[12],
                        prim.bounds.max[1] + worldMat[13],
                        prim.bounds.max[2] + worldMat[14]
                    };
                    auto expandBox = [&](offroad::assets::BoundingBox& b) {
                        if (!b.valid) {
                            b.valid = true;
                            for (int a = 0; a < 3; ++a) {
                                b.min[a] = pMin[a];
                                b.max[a] = pMax[a];
                            }
                        } else {
                            for (int a = 0; a < 3; ++a) {
                                b.min[a] = std::min(b.min[a], pMin[a]);
                                b.max[a] = std::max(b.max[a], pMax[a]);
                            }
                        }
                    };
                    expandBox(fullBodyBounds);
                    if (!isSpareWheel) {
                        expandBox(chassisVisBounds);
                    }
                }
            }
            if (chassisVisBounds.valid) {
                const float colMinY = std::max(chassisVisBounds.min[1], slot.spec.underbody_clearance_m);
                const float colMaxY = std::max(colMinY + 0.40f, chassisVisBounds.max[1]);
                slot.collider_center_local = {
                    0.5f * (chassisVisBounds.min[0] + chassisVisBounds.max[0]),
                    0.5f * (colMinY + colMaxY),
                    0.5f * (chassisVisBounds.min[2] + chassisVisBounds.max[2])
                };
                slot.collider_half_extents = {
                    std::max(0.25f, 0.5f * (chassisVisBounds.max[0] - chassisVisBounds.min[0])),
                    std::max(0.25f, 0.5f * (colMaxY - colMinY)),
                    std::max(0.50f, 0.5f * (chassisVisBounds.max[2] - chassisVisBounds.min[2]))
                };
                slot.env_probe_height_offset = chassisVisBounds.max[1] + 0.15f;
            }
            if (fullBodyBounds.valid) {
                slot.wetness_min = {
                    fullBodyBounds.min[0] - 0.03f,
                    -0.03f,
                    fullBodyBounds.min[2] - 0.03f
                };
                slot.wetness_max = {
                    fullBodyBounds.max[0] + 0.03f,
                    fullBodyBounds.max[1] + 0.02f,
                    fullBodyBounds.max[2] + 0.03f
                };
            }
            if (const auto sockOpt = slot.hierarchy->findNodeIndex("SOCKET_Exhaust"); sockOpt.has_value()) {
                const auto& sockMat = slot.hierarchy->nodeWorldMatrix(*sockOpt);
                slot.exhaust_local_pos = {sockMat[12], sockMat[13], sockMat[14]};
                const float dl = std::sqrt(
                    sockMat[8] * sockMat[8] + sockMat[9] * sockMat[9] + sockMat[10] * sockMat[10]
                );
                if (dl > 1.0e-5f) {
                    slot.exhaust_local_dir = {sockMat[8] / dl, sockMat[9] / dl, sockMat[10] / dl};
                }
            }
            slot.wheel_min_local_y = slot.hierarchy->computeMainWheelsMinY().value_or(0.0f);
            slot.wheel_node_indices = {
                slot.hierarchy->findNodeIndex("Wheel_FL"),
                slot.hierarchy->findNodeIndex("Wheel_FR"),
                slot.hierarchy->findNodeIndex("Wheel_RL"),
                slot.hierarchy->findNodeIndex("Wheel_RR")
            };
            slot.rear_frame_node_index = slot.hierarchy->findNodeIndex("Frame_Rear");
            if (slot.spec.is_tracked) {
                slot.track_left_node = slot.hierarchy->findNodeIndex("Track_L");
                slot.track_right_node = slot.hierarchy->findNodeIndex("Track_R");
                const char* sprocketNames[2]{"Sprocket_L", "Sprocket_R"};
                const char* idlerNames[2]{"Idler_L", "Idler_R"};
                for (std::size_t s = 0; s < 2; ++s) {
                    slot.sprocket_nodes[s] = slot.hierarchy->findNodeIndex(sprocketNames[s]);
                    if (slot.sprocket_nodes[s].has_value()) {
                        const auto& wm = slot.hierarchy->nodeWorldMatrix(*slot.sprocket_nodes[s]);
                        slot.sprocket_local_pos[s] = {wm[12], wm[13], wm[14]};
                    }
                    slot.idler_nodes[s] = slot.hierarchy->findNodeIndex(idlerNames[s]);
                    if (slot.idler_nodes[s].has_value()) {
                        const auto& wm = slot.hierarchy->nodeWorldMatrix(*slot.idler_nodes[s]);
                        slot.idler_local_pos[s] = {wm[12], wm[13], wm[14]};
                    }
                }
                const char* roadWheelNames[12]{
                    "Wheel_L0", "Wheel_L1", "Wheel_L2", "Wheel_L3", "Wheel_L4", "Wheel_L5",
                    "Wheel_R0", "Wheel_R1", "Wheel_R2", "Wheel_R3", "Wheel_R4", "Wheel_R5"
                };
                for (std::size_t rw = 0; rw < 12; ++rw) {
                    slot.track_road_wheel_nodes[rw] = slot.hierarchy->findNodeIndex(roadWheelNames[rw]);
                    if (slot.track_road_wheel_nodes[rw].has_value()) {
                        const auto& wm = slot.hierarchy->nodeWorldMatrix(*slot.track_road_wheel_nodes[rw]);
                        slot.track_road_wheel_local_pos[rw] = {wm[12], wm[13], wm[14]};
                    }
                }
            }
            for (std::size_t w = 0; w < slot.wheel_node_indices.size(); ++w) {
                if (slot.wheel_node_indices[w].has_value()) {
                    const auto& node = vAsset.nodes[*slot.wheel_node_indices[w]];
                    if (node.mesh_index.has_value() && *node.mesh_index < vAsset.meshes.size()) {
                        const auto& mesh = vAsset.meshes[*node.mesh_index];
                        bool hasBounds = false;
                        float mn[3]{0.0f, 0.0f, 0.0f};
                        float mx[3]{0.0f, 0.0f, 0.0f};
                        for (const auto& prim : mesh.primitives) {
                            if (!prim.bounds.valid) continue;
                            if (!hasBounds) {
                                for (int a = 0; a < 3; ++a) {
                                    mn[a] = prim.bounds.min[a];
                                    mx[a] = prim.bounds.max[a];
                                }
                                hasBounds = true;
                            } else {
                                for (int a = 0; a < 3; ++a) {
                                    mn[a] = std::min(mn[a], prim.bounds.min[a]);
                                    mx[a] = std::max(mx[a], prim.bounds.max[a]);
                                }
                            }
                        }
                        if (hasBounds) {
                            slot.wheel_local_bbox_centers[w] = {
                                (mn[0] + mx[0]) * 0.5f,
                                (mn[1] + mx[1]) * 0.5f,
                                (mn[2] + mx[2]) * 0.5f
                            };
                            const float derivedWidth = mx[0] - mn[0];
                            const float derivedRadius = 0.5f * std::max(mx[1] - mn[1], mx[2] - mn[2]);
                            if (derivedWidth > 0.05f) {
                                slot.wheel_widths[w] = derivedWidth;
                            }
                            if (derivedRadius > 0.05f) {
                                slot.wheel_radii[w] = derivedRadius;
                            }
                        }
                    }
                }
            }
            slot.phys_config = offroad::vehicle::buildVehicleSuspensionConfig(
                slot.spec,
                vAsset,
                {0.0f, 0.0f, 0.0f}
            );
            if (slot.spec.is_tracked) {
                slot.tread_map = offroad::vehicle::bakeTrackedTreadHeightMap(vAsset, "Track_L");
                std::cout << "Baked Tracked Tread [" << slot.spec.display_name << "]: "
                          << offroad::vehicle::BakedWheelTreadMap::kWidth << "x"
                          << offroad::vehicle::BakedWheelTreadMap::kHeight
                          << " tile=" << slot.tread_map.circumference_m << "m"
                          << " loop=" << slot.tread_map.loop_perimeter_m << "m"
                          << " uvRep=" << slot.tread_map.uv_repeats_per_m << "/m"
                          << " width=" << slot.tread_map.tread_width_m << "m"
                          << " source=" << (slot.tread_map.used_texture_fallback ? "albedo_luma" : "normal_integrated")
                          << '\n';
            } else {
                slot.tread_map = offroad::vehicle::bakeWheelTreadHeightMap(vAsset, "Wheel_FL");
                std::cout << "Baked Wheel Tread [" << slot.spec.display_name << "]: "
                          << offroad::vehicle::BakedWheelTreadMap::kWidth << "x"
                          << offroad::vehicle::BakedWheelTreadMap::kHeight
                          << " circ=" << slot.tread_map.circumference_m << "m"
                          << " width=" << slot.tread_map.tread_width_m << "m"
                          << " fallback=" << (slot.tread_map.used_texture_fallback ? "texture" : "3d_geometry")
                          << '\n';
            }
        }

        {
            treadHeightArrayGpu.reset();
            treadHeightArrayGpu.device = logicalDevice->handle();
            constexpr std::uint32_t kTW = offroad::vehicle::BakedWheelTreadMap::kWidth;
            constexpr std::uint32_t kTH = offroad::vehicle::BakedWheelTreadMap::kHeight;
            constexpr std::uint32_t kLayers = 3u;
            const VkDeviceSize layerBytes = static_cast<VkDeviceSize>(kTW) * kTH;
            std::vector<std::uint8_t> combinedPixels(static_cast<std::size_t>(layerBytes) * kLayers, 0u);
            for (std::uint32_t li = 0; li < kLayers; ++li) {
                const auto& px = vehicleSlots[li].tread_map.pixels;
                if (px.size() == layerBytes) {
                    std::copy(px.begin(), px.end(), combinedPixels.begin() + static_cast<std::ptrdiff_t>(li * layerBytes));
                }
            }

            VkImageCreateInfo imgInfo{};
            imgInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            imgInfo.imageType = VK_IMAGE_TYPE_2D;
            imgInfo.format = VK_FORMAT_R8_UNORM;
            imgInfo.extent = {kTW, kTH, 1u};
            imgInfo.mipLevels = 1u;
            imgInfo.arrayLayers = kLayers;
            imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
            imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
            imgInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(treadHeightArrayGpu.device, &imgInfo, nullptr, &treadHeightArrayGpu.image) != VK_SUCCESS) {
                std::cerr << "Error creating treadHeightArrayGpu image.\n";
                return 1;
            }
            VkMemoryRequirements memReq{};
            vkGetImageMemoryRequirements(treadHeightArrayGpu.device, treadHeightArrayGpu.image, &memReq);
            VkPhysicalDeviceMemoryProperties memProps{};
            vkGetPhysicalDeviceMemoryProperties(logicalDevice->physicalDevice(), &memProps);
            std::optional<std::uint32_t> memType;
            for (std::uint32_t mi = 0; mi < memProps.memoryTypeCount; ++mi) {
                if ((memReq.memoryTypeBits & (1u << mi)) != 0u &&
                    (memProps.memoryTypes[mi].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                    memType = mi;
                    break;
                }
            }
            if (!memType.has_value()) {
                std::cerr << "Error finding memory type for treadHeightArrayGpu.\n";
                return 1;
            }
            VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, memReq.size, *memType};
            if (vkAllocateMemory(treadHeightArrayGpu.device, &allocInfo, nullptr, &treadHeightArrayGpu.memory) != VK_SUCCESS ||
                vkBindImageMemory(treadHeightArrayGpu.device, treadHeightArrayGpu.image, treadHeightArrayGpu.memory, 0) != VK_SUCCESS) {
                std::cerr << "Error allocating/binding treadHeightArrayGpu memory.\n";
                return 1;
            }

            auto stgRes = offroad::renderer::VulkanBuffer::createHostVisibleWithData(
                *logicalDevice,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                combinedPixels
            );
            if (stgRes.status != offroad::renderer::BufferUploadStatus::Succeeded || !stgRes.buffer) {
                std::cerr << "Error creating treadHeightArrayGpu staging buffer: " << stgRes.error << '\n';
                return 1;
            }
            VkCommandBufferAllocateInfo cbAi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commandPool->handle(), VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            VkCommandBuffer upCmd = VK_NULL_HANDLE;
            if (vkAllocateCommandBuffers(logicalDevice->handle(), &cbAi, &upCmd) != VK_SUCCESS) {
                std::cerr << "Error allocating command buffer for treadHeightArrayGpu.\n";
                return 1;
            }
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            bool upOk = (vkBeginCommandBuffer(upCmd, &cbi) == VK_SUCCESS);
            if (upOk) {
                VkImageMemoryBarrier toDst{
                    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    0, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    treadHeightArrayGpu.image,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, kLayers}
                };
                vkCmdPipelineBarrier(upCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &toDst);
                std::array<VkBufferImageCopy, kLayers> copies{};
                for (std::uint32_t li = 0; li < kLayers; ++li) {
                    copies[li].bufferOffset = static_cast<VkDeviceSize>(li) * layerBytes;
                    copies[li].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, li, 1u};
                    copies[li].imageExtent = {kTW, kTH, 1u};
                }
                vkCmdCopyBufferToImage(upCmd, stgRes.buffer->handle(), treadHeightArrayGpu.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<std::uint32_t>(copies.size()), copies.data());
                VkImageMemoryBarrier toRead{
                    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    treadHeightArrayGpu.image,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, kLayers}
                };
                vkCmdPipelineBarrier(upCmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &toRead);
                upOk = (vkEndCommandBuffer(upCmd) == VK_SUCCESS);
            }
            if (upOk) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &upCmd, 0, nullptr};
                upOk = (vkQueueSubmit(logicalDevice->graphicsQueue(), 1, &si, VK_NULL_HANDLE) == VK_SUCCESS) &&
                       (vkQueueWaitIdle(logicalDevice->graphicsQueue()) == VK_SUCCESS);
            }
            vkFreeCommandBuffers(logicalDevice->handle(), commandPool->handle(), 1, &upCmd);
            if (!upOk) {
                std::cerr << "Error uploading treadHeightArrayGpu.\n";
                return 1;
            }

            VkImageViewCreateInfo ivInfo{
                VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                treadHeightArrayGpu.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8_UNORM,
                {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, kLayers}
            };
            if (vkCreateImageView(treadHeightArrayGpu.device, &ivInfo, nullptr, &treadHeightArrayGpu.image_view) != VK_SUCCESS) {
                std::cerr << "Error creating treadHeightArrayGpu image view.\n";
                return 1;
            }
            VkSamplerCreateInfo sInfo{};
            sInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sInfo.magFilter = VK_FILTER_LINEAR;
            sInfo.minFilter = VK_FILTER_LINEAR;
            sInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (vkCreateSampler(treadHeightArrayGpu.device, &sInfo, nullptr, &treadHeightArrayGpu.sampler) != VK_SUCCESS) {
                std::cerr << "Error creating treadHeightArrayGpu sampler.\n";
                return 1;
            }

            VkDescriptorImageInfo treadArrImgInfo{
                treadHeightArrayGpu.sampler,
                treadHeightArrayGpu.image_view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            std::vector<VkWriteDescriptorSet> tWrites;
            tWrites.reserve(sceneDescriptorSets.size() + envCubemapDescriptorSets.size() + waterDescriptorSets.size() + envCubemapWaterDescriptorSets.size());
            for (VkDescriptorSet ds : sceneDescriptorSets) {
                tWrites.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &treadArrImgInfo, nullptr, nullptr});
            }
            for (VkDescriptorSet ds : envCubemapDescriptorSets) {
                tWrites.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &treadArrImgInfo, nullptr, nullptr});
            }
            for (VkDescriptorSet ds : waterDescriptorSets) {
                tWrites.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &treadArrImgInfo, nullptr, nullptr});
            }
            for (VkDescriptorSet ds : envCubemapWaterDescriptorSets) {
                tWrites.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &treadArrImgInfo, nullptr, nullptr});
            }
            vkUpdateDescriptorSets(logicalDevice->handle(), static_cast<std::uint32_t>(tWrites.size()), tWrites.data(), 0, nullptr);
        }

        constexpr float kVehicleStartX = 6.0f;
        constexpr float kVehicleStartZ = 4.0f;
        constexpr float kInitialDropHeight = 1.5f;
        const float terrainHeightAtVehicle = terrainData->sampleHeight(kVehicleStartX, kVehicleStartZ);
        for (auto& slot : vehicleSlots) {
            slot.phys_config.chassis.initial_position = {
                kVehicleStartX,
                terrainHeightAtVehicle - slot.wheel_min_local_y + kInitialDropHeight,
                kVehicleStartZ
            };
        }
        const std::array<float, 3> vehicleRootPos = activeSlot().phys_config.chassis.initial_position;
        activeVehicle()->setRootPosition(vehicleRootPos);
        activeVehicle()->updateWorldTransforms();
        dirtClodSystem.populate(*terrainData, {kVehicleStartX, kVehicleStartZ});

        std::string physicsError;
        offroad::physics::PhysicsConfig physicsConfig{};
        physicsWorld = offroad::physics::PhysicsWorld::create(physicsConfig, physicsError);
        if (!physicsWorld) {
            std::cerr << "Error initializing physics world: " << physicsError << '\n';
            return 1;
        }
        if (!physicsWorld->createTerrainCollider(*terrainData, physicsError)) {
            std::cerr << "Error creating physics terrain collider: " << physicsError << '\n';
            return 1;
        }
        if (!propColliders.empty()) {
            if (useDestructibleTrees) {
                for (const auto& tp : treePlacements) {
                    offroad::physics::DestructibleTreeConfig treeCfg{};
                    treeCfg.colliders = propColliders;
                    treeCfg.world_position = {
                        tp.x,
                        terrainData->sampleHeight(tp.x, tp.z),
                        tp.z
                    };
                    treeCfg.yaw_rad = tp.yaw_rad;
                    std::string treePhysError;
                    if (!physicsWorld->createDestructibleTree(treeCfg, treePhysError).has_value()) {
                        std::cerr << "Warning: failed to create destructible tree for '"
                                  << assetPath << "': " << treePhysError << '\n';
                    }
                }
                const std::size_t treeCount = physicsWorld->destructibleTreeCount();
                treeFractureSystem.ensureTreeCapacity(treeCount);
                treeFractureSlots.clear();
                treeFractureSlots.reserve(treeCount);
                const std::vector<std::uint8_t> initTreeV(
                    offroad::world::TreeFractureSystem::kMaxVerticesPerSlot * sizeof(offroad::assets::AssetVertex),
                    std::uint8_t{0}
                );
                const std::vector<std::uint8_t> initTreeI(
                    offroad::world::TreeFractureSystem::kMaxIndicesPerSlot * sizeof(std::uint32_t),
                    std::uint8_t{0}
                );
                for (std::size_t ti = 0; ti < treeCount; ++ti) {
                    TreeFractureGpuSlot slot{};
                    slot.vertex_buffers.reserve(offroad::renderer::kDefaultFramesInFlight);
                    slot.index_buffers.reserve(offroad::renderer::kDefaultFramesInFlight);
                    bool slotOk = true;
                    for (std::uint32_t fi = 0; fi < offroad::renderer::kDefaultFramesInFlight; ++fi) {
                        auto vRes = offroad::renderer::VulkanBuffer::createHostVisibleWithData(
                            *logicalDevice,
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                            initTreeV
                        );
                        auto iRes = offroad::renderer::VulkanBuffer::createHostVisibleWithData(
                            *logicalDevice,
                            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                            initTreeI
                        );
                        if (vRes.buffer.has_value() && iRes.buffer.has_value()) {
                            slot.vertex_buffers.push_back(std::move(*vRes.buffer));
                            slot.index_buffers.push_back(std::move(*iRes.buffer));
                        } else {
                            slotOk = false;
                            break;
                        }
                    }
                    if (slotOk) {
                        treeFractureSlots.push_back(std::move(slot));
                    } else {
                        std::cerr << "Warning: failed to pre-allocate tree fracture GPU slot " << ti << '\n';
                    }
                }
            } else {
                std::string propPhysError;
                const float propWorldY = terrainData->sampleHeight(0.0f, 0.0f);
                if (!physicsWorld->createStaticPropCollider(
                        propColliders,
                        {0.0f, propWorldY, 0.0f},
                        {0.0f, 0.0f, 0.0f, 1.0f},
                        propPhysError)) {
                    std::cerr << "Warning: failed to create static collider for '"
                              << assetPath << "': " << propPhysError << '\n';
                }
            }
        }
        {
            offroad::assets::AssetColliderPart boulderCol{};
            boulderCol.node_name = "StaticBoulder";
            boulderCol.kind = offroad::assets::ColliderShapeKind::ConvexHull;
            boulderCol.vertices = boulderMesh.collision_vertices;
            boulderCol.bounds = boulderMesh.bounds;
            std::string boulderPhysError;
            if (!physicsWorld->createStaticPropCollider(
                    {boulderCol},
                    {kBoulderWorldX, boulderWorldY, kBoulderWorldZ},
                    {0.0f, 0.0f, 0.0f, 1.0f},
                    boulderPhysError,
                    0.85f,
                    0.05f)) {
                std::cerr << "Warning: failed to create static boulder collider: "
                          << boulderPhysError << '\n';
            }
        }
        const auto& vehiclePhysConfig = activeSlot().phys_config;
        if (!physicsWorld->createSuspendedVehicle(vehiclePhysConfig, physicsError)) {
            std::cerr << "Error creating physics suspended vehicle: " << physicsError << '\n';
            return 1;
        }
        syncActiveSlotVisuals();
        activeVehicle()->setRootMatrix(physicsWorld->chassisWorldMatrix());
        for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
            if (vehicleWheelNodeIndices[w].has_value()) {
                activeVehicle()->setNodeWorldMatrixOverride(
                    *vehicleWheelNodeIndices[w],
                    physicsWorld->wheelWorldMatrix(w)
                );
            }
        }
        activeVehicle()->updateWorldTransforms();
        physicsWorld->setTireTrackSystem(&tireTrackSystem);
        if (waterLagoonConfig.enabled) {
            offroad::physics::WaterPhysicsConfig wpCfg{};
            wpCfg.enabled = true;
            wpCfg.water_level_y = waterLagoonConfig.water_level_y;
            wpCfg.world_min_x = waterLagoonConfig.world_min_x;
            wpCfg.world_min_z = waterLagoonConfig.world_min_z;
            wpCfg.world_size_x = waterLagoonConfig.world_size_x;
            wpCfg.world_size_z = waterLagoonConfig.world_size_z;
            physicsWorld->setWaterPhysicsConfig(wpCfg);
            physicsWorld->setLagoonIceSystem(&lagoonIceSystem);
        }
        physicsWorld->setSnowAccumulationSystem(&snowAccumulationSystem);

        {
            offroad::audio::AudioSystemConfig audioConfig{};
            audioConfig.mode = offroad::audio::EngineAudioMode::SampledWithSynthFallback;
            audioConfig.clip_paths.idle_main_wav = resolveBaseRelativePath(
                std::filesystem::path("assets") / "audio" / "diesel_candidate03_loop_81p5-87s.wav"
            );
            audioConfig.clip_paths.idle_alt_wav = resolveBaseRelativePath(
                std::filesystem::path("assets") / "audio" / "drive2_01_idle_0-6s.wav"
            );
            audioConfig.clip_paths.accel_wav = resolveBaseRelativePath(
                std::filesystem::path("assets") / "audio" / "drive2_acceleration_candidate_09-16s.wav"
            );
            audioConfig.clip_paths.sustained_load_wav = resolveBaseRelativePath(
                std::filesystem::path("assets") / "audio" / "diesel_sustained_load_loop.wav"
            );

            std::string audioError;
            audioSystem = offroad::audio::AudioSystem::create(audioConfig, audioError);
            if (!audioSystem) {
                std::cerr << "Warning: audio initialization failed (" << audioError
                          << "); continuing without audio.\n";
            } else {
                std::cout << "Audio: source="
                          << (audioSystem->isUsingSampledEngine() ? "Sampled" : "SynthFallback")
                          << " backend=" << audioSystem->backendName()
                          << " rate=" << audioSystem->sampleRate() << " Hz"
                          << " channels=" << audioSystem->channels()
                          << " detail=[" << audioSystem->audioSourceSummary() << "]\n";
            }
        }

        std::size_t vehiclePrimitiveCount = 0;
        for (std::size_t slotIdx = 0; slotIdx < vehicleSlots.size(); ++slotIdx) {
            VehicleSlot& slot = vehicleSlots[slotIdx];
            std::string matUploadErr;
            if (!uploadVehicleMaterialSets(*logicalDevice, *commandPool, slot.hierarchy->asset(), materialBundle, matUploadErr)) {
                std::cerr << "Error uploading vehicle PBR textures for '" << slot.spec.display_name
                          << "': " << matUploadErr << '\n';
                return 1;
            }
            std::size_t slotPrimCount = 0;
            std::string vehicleUploadError;
            if (!uploadVehicleToGpu(
                    *logicalDevice,
                    *commandPool,
                    *slot.hierarchy,
                    slot.primitives,
                    slotPrimCount,
                    vehicleUploadError,
                    cli.vehicle_host_visible,
                    cli.verify_buffer_readback,
                    &materialBundle)) {
                std::cerr << "Error uploading vehicle asset '" << slot.asset_path << "': "
                          << vehicleUploadError << '\n';
                return 1;
            }
            if (slotIdx == activeVehicleSlotIdx) {
                vehiclePrimitiveCount = slotPrimCount;
            }
        }

        const char* uploadModeLabel = cli.vehicle_host_visible
            ? "host_visible_direct (--vehicle-host-visible)"
            : "device_local_batched (default)";

        std::cout << "Vehicle Diagnostics:\n"
                  << "  active_vehicle: " << activeSlot().spec.display_name << " (switch with V)\n"
                  << "  asset_path:     " << activeSlot().asset_path << '\n'
                  << "  nodes:          " << activeSlot().node_count << '\n'
                  << "  meshes:         " << activeSlot().mesh_count << '\n'
                  << "  materials:      " << activeSlot().material_count << '\n'
                  << "  primitives:     " << vehiclePrimitiveCount << '\n'
                  << "  upload_mode:    " << uploadModeLabel << '\n'
                  << "  world_position: [" << vehicleRootPos[0] << ", "
                  << vehicleRootPos[1] << ", " << vehicleRootPos[2] << "]\n"
                  << "  forward:        [0, 0, -1] (engine -Z)\n"
                  << "Physics Diagnostics:\n"
                  << "  fixed_dt:       " << physicsConfig.fixed_timestep_seconds << " s\n"
                  << "  max_substeps:   " << physicsConfig.max_substeps_per_frame << '\n'
                  << "  chassis_mass:   " << vehiclePhysConfig.chassis.mass_kg << " kg\n"
                  << "  chassis_box:    [" << (vehiclePhysConfig.chassis.half_extents[0] * 2.0f) << ", "
                  << (vehiclePhysConfig.chassis.half_extents[1] * 2.0f) << ", "
                  << (vehiclePhysConfig.chassis.half_extents[2] * 2.0f) << "] m\n"
                  << "  wheels:         " << physicsWorld->wheelCount()
                  << " (r=" << vehiclePhysConfig.wheels[0].radius
                  << " m, w=" << vehiclePhysConfig.wheels[0].width
                  << " m, travel=[" << vehiclePhysConfig.wheels[0].suspension_min_length
                  << ", " << vehiclePhysConfig.wheels[0].suspension_max_length << "] m)\n"
                  << "Render State Diagnostics:\n"
                  << "  depth_format:   " << offroad::renderer::formatVkFormat(depthImage->format()) << '\n'
                  << "  depth_extent:   " << offroad::renderer::formatExtent2D(depthImage->extent()) << '\n'
                  << "  depth_aspect:   0x" << std::hex << depthImage->aspectMask() << std::dec << '\n'
                  << "  color_format:   " << offroad::renderer::formatVkFormat(swapchain->imageFormat()) << '\n'
                  << "  cull_mode:      VK_CULL_MODE_BACK_BIT\n"
                  << "  front_face:     VK_FRONT_FACE_COUNTER_CLOCKWISE\n";

        if (cli.verify_buffer_readback) {
            std::cout << "Buffer Readback Verification:\n";
            bool allMatched = true;
            allMatched &= verifyBufferReadback(
                *logicalDevice,
                *commandPool,
                "Terrain.VB",
                uploadedPrimitives[terrainPrimIdx].vertex_buffer,
                std::as_bytes(std::span<const offroad::assets::AssetVertex>(terrainMesh->vertices))
            );
            allMatched &= verifyBufferReadback(
                *logicalDevice,
                *commandPool,
                "Terrain.IB",
                uploadedPrimitives[terrainPrimIdx].index_buffer,
                std::as_bytes(std::span<const std::uint32_t>(terrainMesh->indices))
            );

            std::vector<PendingVehiclePrimitive> expectedVehiclePrims;
            const auto* vHier = activeVehicle();
            if (vHier && !vHier->asset().root_nodes.empty()) {
                for (std::size_t rootIdx : vHier->asset().root_nodes) {
                    collectVehiclePrimitivesRecursive(*vHier, rootIdx, expectedVehiclePrims);
                }
            } else if (vHier && !vHier->asset().nodes.empty()) {
                collectVehiclePrimitivesRecursive(*vHier, 0, expectedVehiclePrims);
            }

            std::size_t smallIdx = 0;
            std::size_t largeIdx = 0;
            std::optional<std::size_t> wheelFlIdx;
            for (std::size_t i = 0; i < expectedVehiclePrims.size(); ++i) {
                const auto vSize = expectedVehiclePrims[i].primitive->vertices.size();
                if (vSize < expectedVehiclePrims[smallIdx].primitive->vertices.size()) {
                    smallIdx = i;
                }
                if (vSize > expectedVehiclePrims[largeIdx].primitive->vertices.size()) {
                    largeIdx = i;
                }
                const auto ni = expectedVehiclePrims[i].node_index;
                if (!wheelFlIdx.has_value() && vHier && ni < vHier->asset().nodes.size() &&
                    vHier->asset().nodes[ni].name == "Wheel_FL") {
                    wheelFlIdx = i;
                }
            }

            auto checkVehiclePrim = [&](const char* tag, std::size_t idx) {
                const auto& slotPrims = activeSlot().primitives;
                if (idx >= expectedVehiclePrims.size() || idx >= slotPrims.size() || !vHier) {
                    return;
                }
                const auto& exp = expectedVehiclePrims[idx];
                const auto& gpu = slotPrims[idx];
                const std::string nodeName = (exp.node_index < vHier->asset().nodes.size())
                    ? vHier->asset().nodes[exp.node_index].name
                    : std::string("<unknown>");
                const std::string vbLabel = std::string(tag) + "(" + nodeName + ").VB";
                const std::string ibLabel = std::string(tag) + "(" + nodeName + ").IB";
                allMatched &= verifyBufferReadback(
                    *logicalDevice,
                    *commandPool,
                    vbLabel.c_str(),
                    gpu.vertex_buffer,
                    std::as_bytes(std::span<const offroad::assets::AssetVertex>(exp.primitive->vertices))
                );
                allMatched &= verifyBufferReadback(
                    *logicalDevice,
                    *commandPool,
                    ibLabel.c_str(),
                    gpu.index_buffer,
                    std::as_bytes(std::span<const std::uint32_t>(exp.primitive->indices))
                );
            };

            checkVehiclePrim("DefenderSmall", smallIdx);
            checkVehiclePrim("DefenderLarge", largeIdx);
            if (wheelFlIdx.has_value()) {
                checkVehiclePrim("DefenderWheel", *wheelFlIdx);
            }
            std::cout << "  readback_summary: " << (allMatched ? "ALL_MATCH" : "MISMATCH_DETECTED") << '\n';
        }
    }

    auto recreateSwapchain = [&]() -> bool {
        auto [drawableWidth, drawableHeight] = window->drawableSize();
        while (!window->shouldClose() &&
               (window->isMinimized() || drawableWidth <= 0 || drawableHeight <= 0)) {
            window->waitAndProcessEvents();
            std::tie(drawableWidth, drawableHeight) = window->drawableSize();
        }
        if (window->shouldClose()) {
            return true;
        }

        const VkFormat oldColorFormat = swapchain->imageFormat();
        const VkFormat oldDepthFormat = depthImage->format();

        const VkResult idleRes = vkDeviceWaitIdle(logicalDevice->handle());
        if (idleRes != VK_SUCCESS) {
            std::cerr << "Error: vkDeviceWaitIdle failed during swapchain recreation (VkResult "
                      << static_cast<int>(idleRes) << ").\n";
            return false;
        }

        depthImage.reset();
        swapchainImageViews.reset();
        swapchain.reset();

        std::vector<std::string> presentWarnings;
        const auto surfaceDiags = surface->queryDeviceDiagnostics(*physicalDevices, presentWarnings);
        for (const auto& warning : presentWarnings) {
            std::cerr << "Vulkan presentation warning: " << warning << '\n';
        }
        if (selectedDeviceIndex >= surfaceDiags.size()) {
            std::cerr << "Error: selected GPU index out of range during swapchain recreation.\n";
            return false;
        }
        const auto& surfDiag = surfaceDiags[selectedDeviceIndex];

        offroad::renderer::SwapchainConfigRequest swapRequest;
        swapRequest.capabilities = surfDiag.capabilities;
        swapRequest.formats = surfDiag.formats;
        swapRequest.present_modes = surfDiag.present_modes;
        swapRequest.graphics_queue_family = logicalDevice->graphicsQueueFamily();
        swapRequest.present_queue_family = logicalDevice->presentQueueFamily();
        swapRequest.drawable_width = drawableWidth;
        swapRequest.drawable_height = drawableHeight;
        swapRequest.vsync = result.config.graphics.vsync;
        swapRequest.prefer_immediate_present = cli.benchmark_mode;

        std::string swapError;
        std::vector<std::string> swapWarnings;
        swapchain = offroad::renderer::VulkanSwapchain::create(
            logicalDevice->handle(),
            surface->handle(),
            swapRequest,
            swapError,
            swapWarnings
        );
        for (const auto& warning : swapWarnings) {
            std::cerr << "Vulkan swapchain warning: " << warning << '\n';
        }
        if (!swapchain) {
            std::cerr << "Error: " << swapError << '\n';
            return false;
        }

        std::string viewsError;
        swapchainImageViews = offroad::renderer::VulkanSwapchainImageViews::create(
            logicalDevice->handle(),
            *swapchain,
            viewsError
        );
        if (!swapchainImageViews) {
            std::cerr << "Error: " << viewsError << '\n';
            return false;
        }

        std::string depthError;
        depthImage = offroad::renderer::VulkanDepthImage::create(
            *logicalDevice,
            *swapchain,
            depthError
        );
        if (!depthImage) {
            std::cerr << "Error: " << depthError << '\n';
            return false;
        }
        if (!recreateSsrTargets()) {
            std::cerr << "Error: failed to recreate SSR scene copy targets.\n";
            return false;
        }

        if (swapchain->imageFormat() != oldColorFormat || depthImage->format() != oldDepthFormat) {
            if (!recreateEnvCubemapTargets()) {
                std::cerr << "Error: failed to recreate env cubemap targets.\n";
                return false;
            }
            meshPipeline.reset();
            doubleSidedMeshPipeline.reset();
            cubemapMeshPipeline.reset();
            meshVariants.reset();
            overlayPipeline.reset();
            grassPipeline.reset();
            waterPipeline.reset();

            offroad::renderer::StaticMeshPipelineConfig pipelineConfig;
            pipelineConfig.color_format = swapchain->imageFormat();
            pipelineConfig.depth_format = depthImage->format();
            pipelineConfig.enable_depth_test = true;
            pipelineConfig.descriptor_set_layout = sceneDescriptors.layout;
            pipelineConfig.material_descriptor_set_layout = materialBundle.layout;

            std::string pipelineError;
            {
                const auto shaderDir = fragShaderPath.parent_path();
                const auto terrainFrag = shaderDir / "static_mesh_terrain.frag.spv";
                const auto vehReflFrag = shaderDir / "static_mesh_vehicle_refl.frag.spv";
                const auto vehStdFrag = shaderDir / "static_mesh_vehicle_std.frag.spv";
                const auto propOpaqueFrag = shaderDir / "static_mesh_prop_opaque.frag.spv";
                const auto propFadeFrag = shaderDir / "static_mesh_prop_fade.frag.spv";
                auto makePipe = [&](
                    std::optional<offroad::renderer::VulkanMeshPipeline>& dst,
                    const std::filesystem::path& fragPath,
                    VkCullModeFlags cullMode
                ) -> bool {
                    auto cfg = pipelineConfig;
                    cfg.cull_mode = cullMode;
                    dst = offroad::renderer::VulkanMeshPipeline::createFromFiles(
                        logicalDevice->handle(), vertShaderPath, fragPath, cfg, pipelineError
                    );
                    return dst.has_value();
                };
                if (!(makePipe(meshVariants.terrain,         terrainFrag,    VK_CULL_MODE_BACK_BIT) &&
                      makePipe(meshVariants.vehicle_refl,    vehReflFrag,    VK_CULL_MODE_BACK_BIT) &&
                      makePipe(meshVariants.vehicle_refl_ds, vehReflFrag,    VK_CULL_MODE_NONE) &&
                      makePipe(meshVariants.vehicle_std,     vehStdFrag,     VK_CULL_MODE_BACK_BIT) &&
                      makePipe(meshVariants.vehicle_std_ds,  vehStdFrag,     VK_CULL_MODE_NONE) &&
                      makePipe(meshVariants.prop_opaque,     propOpaqueFrag, VK_CULL_MODE_BACK_BIT) &&
                      makePipe(meshVariants.prop_opaque_ds,  propOpaqueFrag, VK_CULL_MODE_NONE) &&
                      makePipe(meshVariants.prop_fade,       propFadeFrag,   VK_CULL_MODE_BACK_BIT) &&
                      makePipe(meshVariants.prop_fade_ds,    propFadeFrag,   VK_CULL_MODE_NONE) &&
                      makePipe(meshVariants.cubemap_terrain, terrainFrag,    VK_CULL_MODE_FRONT_BIT) &&
                      makePipe(meshVariants.cubemap_prop,    propOpaqueFrag, VK_CULL_MODE_FRONT_BIT))) {
                    std::cerr << "Error: " << pipelineError << '\n';
                    return false;
                }
            }
            meshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
                logicalDevice->handle(),
                vertShaderPath,
                fragShaderPath,
                pipelineConfig,
                pipelineError
            );
            if (!meshPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            pipelineConfig.cull_mode = VK_CULL_MODE_NONE;
            doubleSidedMeshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
                logicalDevice->handle(),
                vertShaderPath,
                fragShaderPath,
                pipelineConfig,
                pipelineError
            );
            if (!doubleSidedMeshPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            pipelineConfig.cull_mode = VK_CULL_MODE_FRONT_BIT;
            cubemapMeshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
                logicalDevice->handle(),
                vertShaderPath,
                fragShaderPath,
                pipelineConfig,
                pipelineError
            );
            if (!cubemapMeshPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            offroad::renderer::OverlayPipelineConfig overlayConfig;
            overlayConfig.color_format = swapchain->imageFormat();
            overlayConfig.depth_format = depthImage->format();
            overlayPipeline = offroad::renderer::VulkanOverlayPipeline::createFromFiles(
                logicalDevice->handle(),
                overlayVertShaderPath,
                overlayFragShaderPath,
                overlayConfig,
                pipelineError
            );
            if (!overlayPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            offroad::renderer::GrassPipelineConfig grassConfig;
            grassConfig.color_format = swapchain->imageFormat();
            grassConfig.depth_format = depthImage->format();
            grassConfig.descriptor_set_layout = sceneDescriptors.layout;
            grassPipeline = offroad::renderer::VulkanGrassPipeline::createFromFiles(
                logicalDevice->handle(),
                grassVertShaderPath,
                grassFragShaderPath,
                grassConfig,
                pipelineError
            );
            if (!grassPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            offroad::renderer::WaterPipelineConfig waterConfig;
            waterConfig.color_format = swapchain->imageFormat();
            waterConfig.depth_format = depthImage->format();
            waterConfig.descriptor_set_layout = waterDescriptors.layout;
            waterPipeline = offroad::renderer::VulkanWaterPipeline::createFromFiles(
                logicalDevice->handle(),
                waterVertShaderPath,
                waterFragShaderPath,
                waterConfig,
                pipelineError
            );
            if (!waterPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            offroad::renderer::SmokePipelineConfig smokeConfig;
            smokeConfig.color_format = swapchain->imageFormat();
            smokeConfig.depth_format = depthImage->format();
            smokePipeline = offroad::renderer::VulkanSmokePipeline::createFromFiles(
                logicalDevice->handle(),
                smokeVertShaderPath,
                smokeFragShaderPath,
                smokeConfig,
                pipelineError
            );
            if (!smokePipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            offroad::renderer::MudPipelineConfig mudConfig;
            mudConfig.color_format = swapchain->imageFormat();
            mudConfig.depth_format = depthImage->format();
            mudPipeline = offroad::renderer::VulkanMudPipeline::createFromFiles(
                logicalDevice->handle(),
                mudVertShaderPath,
                mudFragShaderPath,
                mudConfig,
                pipelineError
            );
            if (!mudPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            offroad::renderer::PrecipitationPipelineConfig precipConfig;
            precipConfig.color_format = swapchain->imageFormat();
            precipConfig.depth_format = depthImage->format();
            precipitationPipeline = offroad::renderer::VulkanPrecipitationPipeline::createFromFiles(
                logicalDevice->handle(),
                precipitationVertShaderPath,
                precipitationFragShaderPath,
                precipConfig,
                pipelineError
            );
            if (!precipitationPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }
        }

        if (swapchain->images().size() == frameSync->swapchainImageCount()) {
            frameSync->clearImageTracking();
        } else {
            std::string syncError;
            auto replacementSync = offroad::renderer::VulkanFrameSync::create(
                logicalDevice->handle(),
                offroad::renderer::kDefaultFramesInFlight,
                swapchain->images().size(),
                syncError
            );
            if (!replacementSync) {
                std::cerr << "Error: " << syncError << '\n';
                return false;
            }
            *frameSync = std::move(*replacementSync);
        }

        std::cout << "Swapchain recreated: "
                  << swapchain->extent().width << "x" << swapchain->extent().height
                  << ", images=" << swapchain->images().size() << '\n';
        return true;
    };

    constexpr auto kResizeDebounceDelay = std::chrono::milliseconds(150);
    constexpr int kDebounceWaitTimeoutMs = 16;
    bool recreatePending = false;
    bool swapchainUsable = true;
    auto lastObservedSize = window->drawableSize();
    auto lastResizeEventTime = std::chrono::steady_clock::now() - kResizeDebounceDelay;

    // Drain any initial window-creation events that match the initial swapchain extent.
    window->pollEvents();
    if (window->consumeFramebufferResized()) {
        const auto currentSize = window->drawableSize();
        if (currentSize != lastObservedSize) {
            lastObservedSize = currentSize;
            lastResizeEventTime = std::chrono::steady_clock::now();
            recreatePending = true;
        }
    }

    const auto initialFreeFlyCamera = offroad::renderer::FreeFlyCamera::fromLookAt(
        {4.44f, 2.898f, 8.94f},
        {6.0f, 1.0f, 4.0f},
        {0.0f, 1.0f, 0.0f}
    );
    offroad::renderer::SceneCameraController camera(initialFreeFlyCamera);
    auto applyCameraConfigForSpec = [&](const offroad::vehicle::VehicleSpec& spec) {
        offroad::renderer::ThirdPersonCameraConfig tpCfg = camera.thirdPersonConfig();
        const float halfW = spec.chassis_half_extents[0];
        const float halfH = spec.chassis_half_extents[1];
        const float halfL = spec.chassis_half_extents[2];
        tpCfg.follow_distance = spec.camera_follow_distance;
        tpCfg.follow_height = spec.camera_follow_height;
        tpCfg.target_height_offset = spec.camera_target_height_offset;
        tpCfg.far_distance_mult = 1.85f;
        tpCfg.far_height_mult = 2.15f;
        tpCfg.side_distance = std::max(7.5f, halfL * 3.1f + halfW * 1.2f);
        tpCfg.side_height = std::max(1.8f, spec.camera_target_height_offset * 1.25f + halfH * 0.45f);
        tpCfg.top_down_height = std::max(30.0f, halfL * 10.5f + halfW * 4.5f);
        tpCfg.min_ground_clearance = 1.15f;
        tpCfg.min_vehicle_clearance_m = std::hypot(halfW, halfL) + 1.5f;
        tpCfg.min_side_clearance_m = halfW + 2.2f;
        tpCfg.min_zoom_scale = 0.40f;
        tpCfg.max_zoom_scale = 2.60f;
        camera.setThirdPersonConfig(tpCfg);
    };
    applyCameraConfigForSpec(activeSlot().spec);
    auto lastFrameTime = std::chrono::steady_clock::now();
    offroad::renderer::FpsCounter fpsCounter;
    constexpr std::size_t kMaxOverlayVertices = 262144;
    std::vector<offroad::renderer::OverlayVertex> overlayVertices(kMaxOverlayVertices);
    std::array<char, 4096> overlayTextBuf{};
    std::size_t overlayVertexCount = 0;
    std::uint64_t overlayRevision = 1u;
    std::array<std::uint64_t, offroad::renderer::kDefaultFramesInFlight> uploadedOverlayRevision{0u, 0u};
    std::array<VkImageView, offroad::renderer::kDefaultFramesInFlight> lastBoundGrassBodyViews{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkImageView, offroad::renderer::kDefaultFramesInFlight> lastBoundWaterWaveViews{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkImageView, offroad::renderer::kDefaultFramesInFlight * 6u> lastBoundCubemapWaterWaveViews{};
    lastBoundCubemapWaterWaveViews.fill(VK_NULL_HANDLE);
    std::uint32_t lastOverlayFps = std::numeric_limits<std::uint32_t>::max();
    bool lastOverlayHasSample = false;
    bool lastOverlayPaused = true;
    constexpr bool kDefaultShowSuspensionDiagnostics = true;
    bool showSuspensionDiagnostics = cli.benchmark_mode ? false : kDefaultShowSuspensionDiagnostics;
    bool lastOverlayDiag = showSuspensionDiagnostics;
    bool lastOverlayPlacement = physicsWorld ? physicsWorld->isPlacementModeActive() : false;
    auto lastOverlayCamMode = camera.mode();
    auto lastDiagRefreshTime = std::chrono::steady_clock::now();
    constexpr auto kDiagRefreshInterval = std::chrono::milliseconds(125);
    int lastHudGear = 0;
    std::uint32_t lastHudSpeedKmh = 0;
    bool lastHudParkingBrake = false;
    bool lastHudLowRange = false;
    bool lastHudFourWheelDrive = false;
    bool lastHudDiffLocks = false;
    long lastHudTempTenths = 100;
    offroad::world::PrecipitationMode lastHudPrecipMode = offroad::world::PrecipitationMode::Auto;
    int lastHudPrecipLevel = 0;
    int lastHudPrecipKindTag = 0;
    bool prevShiftDown = false;
    std::uint32_t lastHudViewportW = 0;
    std::uint32_t lastHudViewportH = 0;

    auto rebuildOverlayVertices = [&](bool hasSample, std::uint32_t fpsValue, bool isPaused, bool showDiag, bool showPlacement) {
        const char* simStatus = isPaused ? "SIMULATION PAUSED" : "SIMULATION RUNNING";
        int written = hasSample
            ? std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "GPU: %s\nFPS: %u\n%s | CAM: %s (C)",
                selectedGpuName.c_str(),
                fpsValue,
                simStatus,
                camera.modeLabel()
            )
            : std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "GPU: %s\nFPS: --\n%s | CAM: %s (C)",
                selectedGpuName.c_str(),
                simStatus,
                camera.modeLabel()
            );
        std::size_t textLen = (written > 0)
            ? std::min(static_cast<std::size_t>(written), overlayTextBuf.size() - 1)
            : 0;

        if (showPlacement && physicsWorld && textLen + 1 < overlayTextBuf.size()) {
            const auto pos = physicsWorld->chassisPosition();
            const int placeWritten = std::snprintf(
                overlayTextBuf.data() + textLen,
                overlayTextBuf.size() - textLen,
                "\n\nVEHICLE PLACEMENT MODE (F4)\n"
                "KP4/KP6: X | KP8/KP2: Z | KP7/KP9: Y | KP1/KP3: Yaw\n"
                "POS X=%.2fm Y=%.2fm Z=%.2fm",
                pos[0], pos[1], pos[2]
            );
            if (placeWritten > 0) {
                textLen = std::min(
                    textLen + static_cast<std::size_t>(placeWritten),
                    overlayTextBuf.size() - 1
                );
            }
        }

        if (showDiag && physicsWorld) {
            const auto t = physicsWorld->vehicleTelemetry();
            if (t.valid && textLen + 1 < overlayTextBuf.size()) {
                std::array<char, 24> longSlopeBuf{};
                std::array<char, 24> latSlopeBuf{};
                if (t.terrain_slope.longitudinal_valid) {
                    std::snprintf(longSlopeBuf.data(), longSlopeBuf.size(), "%+.1fdeg", t.terrain_slope.longitudinal_deg);
                } else {
                    std::snprintf(longSlopeBuf.data(), longSlopeBuf.size(), "N/A");
                }
                if (t.terrain_slope.lateral_valid) {
                    std::snprintf(latSlopeBuf.data(), latSlopeBuf.size(), "%+.1fdeg", t.terrain_slope.lateral_deg);
                } else {
                    std::snprintf(latSlopeBuf.data(), latSlopeBuf.size(), "N/A");
                }
                std::array<char, 8> gearBuf{};
                if (t.current_gear < 0) {
                    std::snprintf(gearBuf.data(), gearBuf.size(), t.low_range_enabled ? "LR" : "R");
                } else if (t.current_gear == 0) {
                    std::snprintf(gearBuf.data(), gearBuf.size(), "N");
                } else if (t.low_range_enabled) {
                    std::snprintf(gearBuf.data(), gearBuf.size(), "L1");
                } else {
                    std::snprintf(gearBuf.data(), gearBuf.size(), "D%d", t.current_gear);
                }
                std::array<char, 16> comHeightBuf{};
                if (t.com_height_valid) {
                    std::snprintf(comHeightBuf.data(), comHeightBuf.size(), "%.2fm", t.com_height_above_ground_m);
                } else {
                    std::snprintf(comHeightBuf.data(), comHeightBuf.size(), "N/A");
                }

                std::array<char, 32> iceStateBuf{};
                if (lagoonIceSystem.diagnostics().ice_entrapment > 0.05f) {
                    const int pct = static_cast<int>(std::lround(lagoonIceSystem.diagnostics().ice_entrapment * 100.0f));
                    std::snprintf(iceStateBuf.data(), iceStateBuf.size(), "FROZEN IN ICE (%d%%)", pct);
                } else {
                    const char* st =
                        (lagoonIceSystem.diagnostics().state == offroad::world::LagoonIceState::Breaking) ? "BREAKING" :
                        (lagoonIceSystem.diagnostics().state == offroad::world::LagoonIceState::SafeIce) ? "SAFE ICE" :
                        (lagoonIceSystem.diagnostics().state == offroad::world::LagoonIceState::ThinIce) ? "THIN ICE" :
                        "OPEN WATER";
                    std::snprintf(iceStateBuf.data(), iceStateBuf.size(), "%s", st);
                }

                const auto& precipDiag = precipitationSystem.diagnostics();
                const char* precipModeStr =
                    (precipDiag.mode == offroad::world::PrecipitationMode::Hail) ? "HAIL" : "AUTO";
                const auto& snowDiag = snowAccumulationSystem.diagnostics();
                const char* snowStateStr =
                    (snowDiag.state == offroad::world::SnowSurfaceState::Melting) ? "MELTING" :
                    (snowDiag.state == offroad::world::SnowSurfaceState::Wet) ? "WET" :
                    (snowDiag.state == offroad::world::SnowSurfaceState::Dry) ? "DRY" : "CLEAR";

                const auto dtState = physicsWorld->drivetrainState();
                auto formatSlip = [](float s, std::span<char> buf) -> const char* {
                    if (s > 1.0e6f) {
                        std::snprintf(buf.data(), buf.size(), "INF");
                    } else {
                        std::snprintf(buf.data(), buf.size(), "%.2f", s);
                    }
                    return buf.data();
                };
                std::array<char, 16> slipCenterBuf{};
                std::array<char, 16> slipFrontBuf{};
                std::array<char, 16> slipRearBuf{};

                std::array<char, 48> artBuf{};
                if (t.is_articulated) {
                    std::snprintf(
                        artBuf.data(),
                        artBuf.size(),
                        " | ART yaw=%+.1fd roll=%+.1fd",
                        t.articulation_yaw_deg,
                        t.articulation_roll_deg
                    );
                }
                std::array<char, 96> trackBuf{};
                if (t.is_tracked) {
                    unsigned groundedTrackWheels = 0u;
                    for (std::size_t tw = 0; tw < t.track_wheel_count && tw < 12; ++tw) {
                        if (t.track_wheel_contact[tw]) ++groundedTrackWheels;
                    }
                    std::snprintf(
                        trackBuf.data(),
                        trackBuf.size(),
                        "\nTRACK: L v=%+.2fm/s r=%+.2f d=%+.1fm | R v=%+.2fm/s r=%+.2f d=%+.1fm | %u/12",
                        t.track_linear_vel_mps[0], t.track_ratio[0], t.track_scroll_dist_m[0],
                        t.track_linear_vel_mps[1], t.track_ratio[1], t.track_scroll_dist_m[1],
                        groundedTrackWheels
                    );
                }
                const int diagWritten = std::snprintf(
                    overlayTextBuf.data() + textLen,
                    overlayTextBuf.size() - textLen,
                    "\n\nDIAGNOSTICS (F3)\n"
                    "%s len=%.3fm comp=%3.0f%% F=%6.0fN w=%+5.1fr/s sink=%.2fm %s\n"
                    "%s len=%.3fm comp=%3.0f%% F=%6.0fN w=%+5.1fr/s sink=%.2fm %s\n"
                    "%s len=%.3fm comp=%3.0f%% F=%6.0fN w=%+5.1fr/s sink=%.2fm %s\n"
                    "%s len=%.3fm comp=%3.0f%% F=%6.0fN w=%+5.1fr/s sink=%.2fm %s\n"
                    "SLIP FL(%.2f,%.1fd) FR(%.2f,%.1fd) RL(%.2f,%.1fd) RR(%.2f,%.1fd)\n"
                    "CHASSIS v=%.2fm/s vy=%+.2fm/s | pitch=%+.1fd roll=%+.1fd rRate=%+.1fd/s%s\n"
                    "DYN: comH=%s latA=%+.2fm/s2 (%+.2fg) | SLOPE long=%s lat=%s\n"
                    "DRIVE thr=%.2f brk=%.2f hb=%.0f gear=%s rpm=%.0f | %s DIFF=%s\n"
                    "FORCES: drv=%+.1fkN grav=%+.1fkN sandRR=%.1fkN rut=%.1fkN belly=%.1fkN plow=%.1fkN\n"
                    "TORQUE: %.1f/%.1f slip(C=%s F=%s R=%s) | STEER in=%+.2f FL=%+.1fd FR=%+.1fd\n"
                    "GRASS chunks=%u tufts=%u tris=%u LOD(%u/%u/%u)\n"
                    "WIND dir=(%+.2f,%+.2f) base=%.2fm/s gust=%.2fm/s eff=%.2fm/s\n"
                    "ICE: max=%.1fcm under=%.1fcm cap=%.0fkg %s\n"
                    "PRECIP: mode=%s lvl=%d rain=%.2f snow=%.2f hail=%.2f n=%u drift=(%+.2f,%+.2f)m/s\n"
                    "SNOW: depth=%.1fcm cap=%.1fcm pile=%.2fm3 wet=%.0f%% under=%.1fcm wheels=%u/4 %s%s%s%s",
                    t.wheels[0].label, t.wheels[0].suspension_length_m, t.wheels[0].compression_norm * 100.0f,
                    t.wheels[0].spring_force_n, t.wheels[0].angular_velocity_rad_s, t.wheels[0].wheel_sinkage_m, t.wheels[0].has_contact ? "HIT" : "AIR",
                    t.wheels[1].label, t.wheels[1].suspension_length_m, t.wheels[1].compression_norm * 100.0f,
                    t.wheels[1].spring_force_n, t.wheels[1].angular_velocity_rad_s, t.wheels[1].wheel_sinkage_m, t.wheels[1].has_contact ? "HIT" : "AIR",
                    t.wheels[2].label, t.wheels[2].suspension_length_m, t.wheels[2].compression_norm * 100.0f,
                    t.wheels[2].spring_force_n, t.wheels[2].angular_velocity_rad_s, t.wheels[2].wheel_sinkage_m, t.wheels[2].has_contact ? "HIT" : "AIR",
                    t.wheels[3].label, t.wheels[3].suspension_length_m, t.wheels[3].compression_norm * 100.0f,
                    t.wheels[3].spring_force_n, t.wheels[3].angular_velocity_rad_s, t.wheels[3].wheel_sinkage_m, t.wheels[3].has_contact ? "HIT" : "AIR",
                    t.wheels[0].longitudinal_slip, t.wheels[0].lateral_slip_deg,
                    t.wheels[1].longitudinal_slip, t.wheels[1].lateral_slip_deg,
                    t.wheels[2].longitudinal_slip, t.wheels[2].lateral_slip_deg,
                    t.wheels[3].longitudinal_slip, t.wheels[3].lateral_slip_deg,
                    t.chassis_speed_mps, t.chassis_vertical_velocity_mps,
                    t.chassis_pitch_deg, t.chassis_roll_deg, t.roll_angular_velocity_deg_s,
                    artBuf.data(),
                    comHeightBuf.data(), t.lateral_acceleration_mps2, t.lateral_acceleration_g,
                    longSlopeBuf.data(), latSlopeBuf.data(),
                    t.throttle_input, t.brake_input, t.hand_brake_input, gearBuf.data(), t.engine_rpm,
                    t.low_range_enabled ? "4L" : (dtState.four_wheel_drive ? "4H" : "2H"),
                    dtState.diff_locks_enabled ? "LOCKED" : "OPEN",
                    t.force_budget.tire_drive_force_n * 0.001f,
                    t.force_budget.gravity_parallel_n * 0.001f,
                    t.force_budget.sand_rolling_drag_n * 0.001f,
                    t.force_budget.rut_wall_drag_n * 0.001f,
                    t.force_budget.belly_drag_n * 0.001f,
                    t.force_budget.plow_drag_n * 0.001f,
                    dtState.front_torque_ratio,
                    dtState.rear_torque_ratio,
                    formatSlip(dtState.center_limited_slip_ratio, slipCenterBuf),
                    formatSlip(dtState.front_limited_slip_ratio, slipFrontBuf),
                    formatSlip(dtState.rear_limited_slip_ratio, slipRearBuf),
                    t.steering_input, t.wheels[0].steer_angle_deg, t.wheels[1].steer_angle_deg,
                    grassCullStats.visible_chunks, grassCullStats.visible_tufts, grassCullStats.visible_triangles,
                    grassCullStats.lod0_chunks, grassCullStats.lod1_chunks, grassCullStats.lod2_chunks,
                    windSystem.state().direction_xz[0], windSystem.state().direction_xz[1],
                    windSystem.state().base_speed_mps, windSystem.state().gust_strength_mps,
                    windSystem.state().effective_speed_mps,
                    lagoonIceSystem.diagnostics().max_thickness_m * 100.0f,
                    lagoonIceSystem.diagnostics().under_vehicle_thickness_m * 100.0f,
                    lagoonIceSystem.diagnostics().under_vehicle_capacity_kg,
                    iceStateBuf.data(),
                    precipModeStr, precipDiag.intensity_level,
                    precipDiag.rain_weight, precipDiag.snow_weight, precipDiag.hail_weight,
                    precipDiag.active_particles,
                    precipDiag.wind_drift_xz_mps[0], precipDiag.wind_drift_xz_mps[1],
                    snowDiag.snow_depth_m * 100.0f,
                    snowDiag.accum_cap_m * 100.0f,
                    snowDiag.bumper_pile_m3,
                    snowDiag.snow_wetness * 100.0f,
                    snowDiag.snow_under_vehicle_m * 100.0f,
                    snowDiag.under_wheel_count,
                    snowStateStr,
                    snowDiag.actively_plowing ? " PLOW" : "",
                    snowDiag.underbody_stuck ? " STUCK/BELLY" : "",
                    trackBuf.data()
                );
                if (diagWritten > 0) {
                    textLen = std::min(
                        textLen + static_cast<std::size_t>(diagWritten),
                        overlayTextBuf.size() - 1
                    );
                }
                if (physicsWorld->destructibleTreeCount() > 0 && textLen + 64 < overlayTextBuf.size()) {
                    const auto treePoses = physicsWorld->destructibleTreePoses();
                    std::size_t standingCount = 0;
                    std::size_t activeDisturbed = 0;
                    float minIntegrity = 1.0f;
                    for (const auto& tp : treePoses) {
                        if (tp.state == offroad::physics::DestructibleTreeState::Standing) {
                            ++standingCount;
                        }
                        if (tp.state != offroad::physics::DestructibleTreeState::Standing ||
                            tp.root_integrity < 0.999f) {
                            ++activeDisturbed;
                        }
                        minIntegrity = std::min(minIntegrity, tp.root_integrity);
                    }
                    if (activeDisturbed > 0) {
                        const int treeWritten = std::snprintf(
                            overlayTextBuf.data() + textLen,
                            overlayTextBuf.size() - textLen,
                            "\nTREE: standing=%zu/%zu minRoot=%.0f%%",
                            standingCount,
                            treePoses.size(),
                            minIntegrity * 100.0f
                        );
                        if (treeWritten > 0) {
                            textLen = std::min(
                                textLen + static_cast<std::size_t>(treeWritten),
                                overlayTextBuf.size() - 1
                            );
                        }
                    }
                }
                if (physicsWorld) {
                    const auto dmg = physicsWorld->vehicleDamageState();
                    int flatCount = 0;
                    int bentCount = 0;
                    if (!activeSlot().spec.is_tracked) {
                        for (const auto& wd : dmg.wheels) {
                            if (wd.tire_deflation > 0.15f) {
                                ++flatCount;
                            }
                            if (std::abs(wd.bent_camber_rad) > 0.02f || std::abs(wd.bent_toe_rad) > 0.02f) {
                                ++bentCount;
                            }
                        }
                    }
                    const char* wreckTag = dmg.front_wheels_jammed
                        ? " | WRECKED (ENGINE DEAD)"
                        : (dmg.engine_disabled ? " | ENGINE DEAD" : "");
                    const int dmgWritten = activeSlot().spec.is_tracked
                        ? std::snprintf(
                            overlayTextBuf.data() + textLen,
                            overlayTextBuf.size() - textLen,
                            "\nDMG: hits=%u dent=%.0f%% F=%.0f%% R=%.0f%% L=%.0f%% Rg=%.0f%% | TRK L=%.0f%% R=%.0f%%%s",
                            dmg.impact_count,
                            dmg.maxImpactStrength() * 100.0f,
                            dmg.zone_front * 100.0f,
                            dmg.zone_rear * 100.0f,
                            dmg.zone_left * 100.0f,
                            dmg.zone_right * 100.0f,
                            dmg.track_damage[0] * 100.0f,
                            dmg.track_damage[1] * 100.0f,
                            wreckTag
                        )
                        : std::snprintf(
                            overlayTextBuf.data() + textLen,
                            overlayTextBuf.size() - textLen,
                            "\nDMG: hits=%u dent=%.0f%% F=%.0f%% R=%.0f%% L=%.0f%% Rg=%.0f%% | WHL flat=%d bent=%d%s",
                            dmg.impact_count,
                            dmg.maxImpactStrength() * 100.0f,
                            dmg.zone_front * 100.0f,
                            dmg.zone_rear * 100.0f,
                            dmg.zone_left * 100.0f,
                            dmg.zone_right * 100.0f,
                            flatCount,
                            bentCount,
                            wreckTag
                        );
                    if (dmgWritten > 0) {
                        textLen = std::min(
                            textLen + static_cast<std::size_t>(dmgWritten),
                            overlayTextBuf.size() - 1
                        );
                    }
                }
            }
        }

        const auto hudExtent = swapchain->extent();
        offroad::renderer::OverlayTextStyle overlayStyle{};
        if (showDiag) {
            overlayStyle.pixel_scale = std::clamp(static_cast<float>(hudExtent.height) / 300.0f, 3.2f, 5.0f);
            overlayStyle.shadow_offset_px = 2.0f;
            overlayStyle.text_color = {0.96f, 0.98f, 1.00f, 1.0f};
            overlayStyle.backdrop_color = {0.04f, 0.05f, 0.07f, 0.76f};
            overlayStyle.backdrop_padding_px = 14.0f;
        }
        overlayVertexCount = offroad::renderer::buildOverlayTextVertices(
            std::string_view(overlayTextBuf.data(), textLen),
            overlayStyle,
            overlayVertices
        );
        int hudGear = 0;
        float hudSpeedMps = 0.0f;
        bool hudParkingBrake = false;
        bool hudLowRange = false;
        bool hudFourWheelDrive = false;
        bool hudDiffLocks = false;
        if (physicsWorld) {
            hudParkingBrake = physicsWorld->handBrakeInput() >= 0.5f;
            hudLowRange = physicsWorld->isLowRange();
            hudFourWheelDrive = physicsWorld->isFourWheelDrive();
            hudDiffLocks = physicsWorld->isDiffLocksEnabled();
            const auto vtHud = physicsWorld->vehicleTelemetry();
            if (vtHud.valid) {
                hudGear = vtHud.current_gear;
                hudSpeedMps = vtHud.chassis_speed_mps;
            }
        }
        offroad::renderer::appendVehicleInstrumentHudVertices(
            hudGear,
            hudSpeedMps,
            static_cast<float>(hudExtent.width),
            static_cast<float>(hudExtent.height),
            overlayVertices,
            overlayVertexCount,
            hudParkingBrake,
            hudLowRange,
            hudFourWheelDrive,
            hudDiffLocks
        );
        if (physicsWorld) {
            const auto dmg = physicsWorld->vehicleDamageState();
            offroad::renderer::VehicleDamageHudState dmgHud{};
            dmgHud.is_tracked = activeSlot().spec.is_tracked;
            dmgHud.zone_front = dmg.zone_front;
            dmgHud.zone_rear = dmg.zone_rear;
            dmgHud.zone_left = dmg.zone_left;
            dmgHud.zone_right = dmg.zone_right;
            dmgHud.track_damage = dmg.track_damage;
            dmgHud.engine_health = dmg.engine_health;
            dmgHud.engine_disabled = dmg.engine_disabled;
            for (std::size_t wi = 0; wi < 4; ++wi) {
                dmgHud.wheel_health[wi] = dmg.wheels[wi].health;
                dmgHud.wheel_deflation[wi] = dmg.wheels[wi].tire_deflation;
                dmgHud.wheel_bent[wi] = std::abs(dmg.wheels[wi].bent_camber_rad) > 0.03f ||
                                        std::abs(dmg.wheels[wi].bent_toe_rad) > 0.03f;
            }
            offroad::renderer::appendVehicleDamageHudVertices(
                dmgHud,
                static_cast<float>(hudExtent.width),
                static_cast<float>(hudExtent.height),
                overlayVertices,
                overlayVertexCount
            );
        }
        const float curAirTempC = windSystem.state().air_temperature_c;
        offroad::renderer::appendAmbientTemperatureHudVertices(
            curAirTempC,
            static_cast<float>(hudExtent.width),
            static_cast<float>(hudExtent.height),
            overlayVertices,
            overlayVertexCount
        );
        const auto& hudPrecip = precipitationSystem.diagnostics();
        offroad::renderer::appendPrecipitationHudVertices(
            hudPrecip.mode,
            hudPrecip.intensity,
            hudPrecip.rain_weight,
            hudPrecip.snow_weight,
            hudPrecip.hail_weight,
            static_cast<float>(hudExtent.width),
            static_cast<float>(hudExtent.height),
            overlayVertices,
            overlayVertexCount
        );
        lastHudGear = hudGear;
        lastHudSpeedKmh = offroad::renderer::speedMpsToKmhRounded(hudSpeedMps);
        lastHudParkingBrake = hudParkingBrake;
        lastHudLowRange = hudLowRange;
        lastHudFourWheelDrive = hudFourWheelDrive;
        lastHudDiffLocks = hudDiffLocks;
        lastHudTempTenths = std::lround(curAirTempC * 10.0f);
        lastHudPrecipMode = hudPrecip.mode;
        lastHudPrecipLevel = hudPrecip.intensity_level;
        lastHudPrecipKindTag = (hudPrecip.intensity <= 1.0e-4f) ? 0
            : (hudPrecip.mode == offroad::world::PrecipitationMode::Hail || hudPrecip.hail_weight >= 0.5f) ? 4
            : (hudPrecip.rain_weight > 0.15f && hudPrecip.snow_weight > 0.15f) ? 2
            : (hudPrecip.snow_weight >= hudPrecip.rain_weight) ? 3
            : 1;
        lastHudViewportW = hudExtent.width;
        lastHudViewportH = hudExtent.height;
        lastOverlayHasSample = hasSample;
        lastOverlayFps = fpsValue;
        lastOverlayPaused = isPaused;
        lastOverlayDiag = showDiag;
        lastOverlayPlacement = showPlacement;
        lastOverlayCamMode = camera.mode();
        ++overlayRevision;
    };
    std::size_t lastBenchOverlayPhase = std::numeric_limits<std::size_t>::max();
    auto rebuildBenchmarkOverlayVertices = [&](
        const offroad::app::BenchmarkFrameAction* action,
        bool hasSample,
        std::uint32_t fpsValue
    ) {
        std::array<char, 16> fpsBuf{};
        if (hasSample) {
            std::snprintf(fpsBuf.data(), fpsBuf.size(), "%u", fpsValue);
        } else {
            std::snprintf(fpsBuf.data(), fpsBuf.size(), "--");
        }
        int written = 0;
        if (!action) {
            written = std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "BENCHMARK [INIT] | %s FPS | ESC to abort",
                fpsBuf.data()
            );
        } else if (!action->is_measured) {
            const std::uint32_t wFrame = std::min(
                action->phase_frame + 1u,
                offroad::app::BenchmarkRunner::kWarmupFrames
            );
            written = std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "BENCHMARK [WARMUP] %u/%u | %s FPS | ESC to abort",
                wFrame,
                offroad::app::BenchmarkRunner::kWarmupFrames,
                fpsBuf.data()
            );
        } else {
            const std::uint32_t mFrame = (action->global_frame >= offroad::app::BenchmarkRunner::kWarmupFrames)
                ? std::min(
                    action->global_frame - offroad::app::BenchmarkRunner::kWarmupFrames + 1u,
                    offroad::app::BenchmarkRunner::kMeasuredFrames
                )
                : 0u;
            written = std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "BENCHMARK [%zu/%zu] %s | %u/%u | %s FPS | ESC to abort",
                action->phase_index,
                offroad::app::BenchmarkRunner::kMeasuredPhaseCount,
                action->phase_name,
                mFrame,
                offroad::app::BenchmarkRunner::kMeasuredFrames,
                fpsBuf.data()
            );
        }
        const std::size_t textLen = (written > 0)
            ? std::min(static_cast<std::size_t>(written), overlayTextBuf.size() - 1)
            : 0;
        const auto hudExtent = swapchain->extent();
        offroad::renderer::OverlayTextStyle benchStyle{};
        benchStyle.origin_x = 14.0f;
        benchStyle.origin_y = 14.0f;
        benchStyle.pixel_scale = std::clamp(static_cast<float>(hudExtent.height) / 540.0f, 1.8f, 2.6f);
        benchStyle.shadow_offset_px = 1.0f;
        benchStyle.text_color = {0.95f, 0.97f, 1.00f, 0.94f};
        benchStyle.shadow_color = {0.0f, 0.0f, 0.0f, 0.70f};
        benchStyle.backdrop_color = {0.03f, 0.04f, 0.06f, 0.62f};
        benchStyle.backdrop_padding_px = 8.0f;
        overlayVertexCount = offroad::renderer::buildOverlayTextVertices(
            std::string_view(overlayTextBuf.data(), textLen),
            benchStyle,
            overlayVertices
        );
        lastHudViewportW = hudExtent.width;
        lastHudViewportH = hudExtent.height;
        lastOverlayHasSample = hasSample;
        lastOverlayFps = fpsValue;
        lastBenchOverlayPhase = action ? action->phase_index : std::numeric_limits<std::size_t>::max();
        ++overlayRevision;
    };
    if (cli.benchmark_mode) {
        rebuildBenchmarkOverlayVertices(nullptr, false, 0);
    } else {
        rebuildOverlayVertices(
            false,
            0,
            physicsWorld ? physicsWorld->isPaused() : true,
            showSuspensionDiagnostics,
            lastOverlayPlacement
        );
    }
    bool loggedInitialVehicleDraws = false;
    std::uint32_t tracedFrames = 0;
    bool framePacingDiagEnabled = cli.frame_pacing_diag;
    FramePacingTracker framePacingTracker{};
    frameExecutor->setTimingEnabled(framePacingDiagEnabled);
    if (framePacingDiagEnabled) {
        std::cout << "[FramePacing] diagnostics ENABLED (press F8 to toggle)\n";
    }
    std::vector<offroad::renderer::StaticMeshDrawCommand> drawCommands;
    std::vector<offroad::renderer::StaticMeshDrawCommand> vehicleDrawCommands;
    drawCommands.reserve(uploadedPrimitives.size());
    float vehicleSnowCover = 0.0f;
    std::array<float, 2> trackFrostCover{0.0f, 0.0f};
    offroad::world::VehicleFrontSnowState frontSnowState{};
    float lmbDragAccumPx = 0.0f;
    bool wasLmbMouseLookDown = false;
    bool wasRmbZoomDown = false;
    float lagoonWakeWaveTimerSec = 0.0f;
    float brakeLightIntensity = 0.0f;
    float reverseLightIntensity = 0.0f;

    struct BenchmarkGpuTimestampProfiler {
        VkDevice device = VK_NULL_HANDLE;
        double ns_per_tick = 0.0;
        bool supported = false;
        std::vector<VkQueryPool> pools;
        std::vector<std::optional<std::uint32_t>> slot_global_frame;

        void init(VkPhysicalDevice physDev, VkDevice dev, std::uint32_t graphicsQueueFamily, std::size_t frameSlots) {
            device = dev;
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(physDev, &props);
            if (props.limits.timestampPeriod <= 0.0f) {
                return;
            }
            std::uint32_t qCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qCount, nullptr);
            if (graphicsQueueFamily >= qCount) {
                return;
            }
            std::vector<VkQueueFamilyProperties> qProps(qCount);
            vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qCount, qProps.data());
            if (qProps[graphicsQueueFamily].timestampValidBits == 0u) {
                return;
            }
            ns_per_tick = static_cast<double>(props.limits.timestampPeriod);
            pools.resize(frameSlots, VK_NULL_HANDLE);
            slot_global_frame.resize(frameSlots, std::nullopt);
            VkQueryPoolCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            ci.queryCount = offroad::renderer::GpuTimestampPassConfig::kQueryCount;
            for (std::size_t i = 0; i < frameSlots; ++i) {
                if (vkCreateQueryPool(device, &ci, nullptr, &pools[i]) != VK_SUCCESS) {
                    cleanup();
                    return;
                }
            }
            supported = true;
        }

        void readbackSlot(std::uint32_t slotIdx, offroad::app::BenchmarkRunner& runner) {
            if (!supported || slotIdx >= pools.size() || !slot_global_frame[slotIdx].has_value()) {
                return;
            }
            std::array<std::uint64_t, offroad::renderer::GpuTimestampPassConfig::kQueryCount> ticks{};
            const VkResult res = vkGetQueryPoolResults(
                device,
                pools[slotIdx],
                0,
                offroad::renderer::GpuTimestampPassConfig::kQueryCount,
                sizeof(ticks),
                ticks.data(),
                sizeof(std::uint64_t),
                VK_QUERY_RESULT_64_BIT
            );
            if (res == VK_SUCCESS) {
                auto deltaMs = [&](std::size_t a, std::size_t b) noexcept -> double {
                    return (ticks[b] >= ticks[a])
                        ? (static_cast<double>(ticks[b] - ticks[a]) * ns_per_tick * 1.0e-6)
                        : 0.0;
                };
                offroad::app::BenchmarkGpuSample gpu{};
                gpu.total_ms = deltaMs(0, 7);
                gpu.masks_and_transfers_ms = deltaMs(0, 1) + deltaMs(2, 3);
                gpu.shadow_ms = deltaMs(1, 2);
                gpu.env_cubemap_ms = deltaMs(3, 4);
                gpu.main_env_ms = deltaMs(4, 5);
                gpu.ssr_copy_ms = deltaMs(5, 6);
                gpu.vehicle_fx_ui_ms = deltaMs(6, 7);
                runner.recordGpuSampleForFrame(*slot_global_frame[slotIdx], gpu);
            }
            slot_global_frame[slotIdx].reset();
        }

        void drainAll(offroad::app::BenchmarkRunner& runner) {
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(pools.size()); ++i) {
                readbackSlot(i, runner);
            }
        }

        void cleanup() noexcept {
            if (device != VK_NULL_HANDLE) {
                for (VkQueryPool& p : pools) {
                    if (p != VK_NULL_HANDLE) {
                        vkDestroyQueryPool(device, p, nullptr);
                        p = VK_NULL_HANDLE;
                    }
                }
            }
            pools.clear();
            slot_global_frame.clear();
            supported = false;
        }

        ~BenchmarkGpuTimestampProfiler() {
            cleanup();
        }
    };

    std::optional<offroad::app::BenchmarkRunner> benchmarkRunner;
    BenchmarkGpuTimestampProfiler benchmarkGpuProfiler{};
    bool benchmarkAborted = false;
    std::uint32_t lastBenchTransitionFrame = std::numeric_limits<std::uint32_t>::max();
    if (cli.benchmark_mode) {
        offroad::app::BenchmarkSceneGeometry benchScene{};
        if (loadedTerrainData) {
            benchScene.sample_terrain_height = [&loadedTerrainData](float x, float z) {
                return loadedTerrainData->sampleHeight(x, z);
            };
        }
        benchScene.trees.reserve(treePlacements.size());
        for (const auto& tp : treePlacements) {
            const float ty = loadedTerrainData ? loadedTerrainData->sampleHeight(tp.x, tp.z) : 0.0f;
            benchScene.trees.push_back({tp.x, ty, tp.z});
        }
        benchScene.obstacles.push_back({6.0f, -15.0f, 2.5f}); // static procedural boulder
        benchScene.lagoon_enabled = waterLagoonConfig.enabled;
        benchScene.lagoon_center_x = waterLagoonConfig.center_x;
        benchScene.lagoon_center_z = waterLagoonConfig.center_z;
        benchScene.lagoon_radius_m = waterLagoonConfig.radius_m;
        benchScene.lagoon_water_level_y = waterLagoonConfig.water_level_y;

        offroad::app::BenchmarkMetadata benchMeta{};
#ifdef OFFROAD_BUILD_TYPE
        benchMeta.build_type = OFFROAD_BUILD_TYPE;
#else
        benchMeta.build_type = "Unknown";
#endif
        benchMeta.gpu_name = selectedGpuName;
        benchMeta.width = static_cast<int>(swapchain->extent().width);
        benchMeta.height = static_cast<int>(swapchain->extent().height);
        benchMeta.present_mode = offroad::renderer::formatPresentMode(swapchain->presentMode());
        benchMeta.vehicle = activeSlot().spec.id;

        benchmarkRunner.emplace();
        benchmarkRunner->initialize(benchScene, benchMeta);
        benchmarkGpuProfiler.init(
            logicalDevice->physicalDevice(),
            logicalDevice->handle(),
            logicalDevice->graphicsQueueFamily(),
            offroad::renderer::kDefaultFramesInFlight
        );
        benchmarkRunner->setGpuTimestampsSupported(benchmarkGpuProfiler.supported);
        frameExecutor->setTimingEnabled(true);
        if (physicsWorld) {
            physicsWorld->setPaused(false);
        }
        const auto& rt = benchmarkRunner->resolvedTargets();
        std::cout << "[Benchmark] Mode ACTIVE: " << offroad::app::BenchmarkRunner::kTotalFrames
                  << " frames (" << offroad::app::BenchmarkRunner::kWarmupFrames << " warmup + "
                  << offroad::app::BenchmarkRunner::kMeasuredFrames << " measured)"
                  << " | build=" << benchMeta.build_type
                  << " | mode=" << (cli.benchmark_resolution_specified ? "windowed" : "fullscreen")
                  << " | res=" << benchMeta.width << "x" << benchMeta.height
                  << " | present=" << benchMeta.present_mode
                  << " | vehicle=" << benchMeta.vehicle << '\n'
                  << "[Benchmark] Targets: tree1=(" << rt.tree1_pos[0] << "," << rt.tree1_pos[2]
                  << ") tree2=(" << rt.tree2_pos[0] << "," << rt.tree2_pos[2]
                  << ") frostTree=(" << rt.frost_tree_pos[0] << "," << rt.frost_tree_pos[2]
                  << ") lagoonEntry=(" << rt.lagoon_entry_pos[0] << "," << rt.lagoon_entry_pos[2] << ")\n";
    }

    const VkClearColorValue clearColor{{0.08f, 0.12f, 0.18f, 1.0f}};
    while (!window->shouldClose()) {
        const auto benchFrameStart = std::chrono::steady_clock::now();
        offroad::app::BenchmarkCpuSample benchCpuSample{};
        if (window->isMinimized()) {
            window->waitAndProcessEvents();
            continue;
        }

        if (!swapchainUsable) {
            window->waitEventsTimeout(kDebounceWaitTimeoutMs);
        } else {
            window->pollEvents();
        }
        if (window->shouldClose()) {
            if (benchmarkRunner.has_value() && !benchmarkRunner->isFinished()) {
                benchmarkAborted = true;
            }
            break;
        }
        if (benchmarkRunner.has_value()) {
            if (window->consumeEscapeKeyRequested()) {
                benchmarkAborted = true;
                break;
            }
            // Suppress manual gameplay toggles/inputs during benchmark runs.
            (void)window->consumePauseToggleRequested();
            (void)window->consumeDiagnosticOverlayToggleRequested();
            (void)window->consumePlacementModeToggleRequested();
            (void)window->consumeCameraModeToggleRequested();
            (void)window->consumeFramePacingDiagToggleRequested();
            (void)window->consumeHandbrakeToggleRequested();
            (void)window->consumeFourWheelDriveToggleRequested();
            (void)window->consumeDiffLockToggleRequested();
            (void)window->consumeVehicleRecoverRequested();
            (void)window->consumeVehicleSwitchRequested();
            (void)window->consumeSceneResetRequested();
            (void)window->consumePrecipitationKeyRequested();
        } else {
            (void)window->consumeEscapeKeyRequested();
        }

        if (window->consumePauseToggleRequested() && physicsWorld) {
            physicsWorld->togglePaused();
        }
        if (window->consumeDiagnosticOverlayToggleRequested()) {
            showSuspensionDiagnostics = !showSuspensionDiagnostics;
        }
        if (window->consumePlacementModeToggleRequested() && physicsWorld) {
            physicsWorld->togglePlacementMode();
        }
        if (window->consumeCameraModeToggleRequested()) {
            camera.toggleMode();
        }
        if (window->consumeFramePacingDiagToggleRequested()) {
            framePacingDiagEnabled = !framePacingDiagEnabled;
            framePacingTracker.reset();
            frameExecutor->setTimingEnabled(framePacingDiagEnabled);
            std::cout << "[FramePacing] diagnostics "
                      << (framePacingDiagEnabled ? "ENABLED" : "DISABLED")
                      << " (press F8 to toggle)\n";
        }
        if (window->consumeHandbrakeToggleRequested() && physicsWorld) {
            if (!physicsWorld->hasStartedSimulation()) {
                physicsWorld->setPaused(false);
            } else if (!physicsWorld->isPaused()) {
                physicsWorld->toggleHandBrake();
            }
        }
        if (window->consumeFourWheelDriveToggleRequested() && physicsWorld) {
            if (!activeSlot().spec.is_tracked) {
                physicsWorld->toggleFourWheelDrive();
            }
        }
        if (window->consumeDiffLockToggleRequested() && physicsWorld) {
            if (!activeSlot().spec.is_tracked) {
                physicsWorld->toggleDiffLocks();
            }
        }
        if (window->consumeVehicleRecoverRequested() && physicsWorld && physicsWorld->hasChassisBody()) {
            physicsWorld->recoverVehicleInPlace();
            if (auto* vHier = activeVehicle()) {
                vHier->setRootMatrix(physicsWorld->chassisWorldMatrix());
                if (physicsWorld->hasVehicleConstraint()) {
                    for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
                        if (vehicleWheelNodeIndices[w].has_value() && w < physicsWorld->wheelCount()) {
                            vHier->setNodeWorldMatrixOverride(
                                *vehicleWheelNodeIndices[w],
                                physicsWorld->wheelWorldMatrix(w)
                            );
                        }
                    }
                }
                vHier->updateWorldTransforms();
            }
        }
        static bool savedWheeled4wd = false;
        static bool savedWheeledDiffLock = false;
        static bool savedWheeledLowRange = false;
        if (window->consumeVehicleSwitchRequested() && physicsWorld) {
            const std::size_t nextIdx = (activeVehicleSlotIdx + 1) % vehicleSlots.size();
            const bool prevWasTracked = activeSlot().spec.is_tracked;
            const bool wasPaused = physicsWorld->isPaused();
            if (!prevWasTracked) {
                savedWheeled4wd = physicsWorld->isFourWheelDrive();
                savedWheeledDiffLock = physicsWorld->isDiffLocksEnabled();
                savedWheeledLowRange = physicsWorld->isLowRange();
            }
            float spawnX = 6.0f;
            float spawnZ = 4.0f;
            float yawRad = 0.0f;
            if (physicsWorld->hasChassisBody()) {
                const auto curPos = physicsWorld->chassisPosition();
                const auto curMat = physicsWorld->chassisWorldMatrix();
                spawnX = curPos[0];
                spawnZ = curPos[2];
                const float fwdX = -curMat[8];
                const float fwdZ = -curMat[10];
                if (fwdX * fwdX + fwdZ * fwdZ > 1.0e-6f) {
                    yawRad = std::atan2(-fwdX, -fwdZ);
                }
            }
            activeVehicleSlotIdx = nextIdx;
            const VehicleSlot& nextSlot = activeSlot();
            float groundY = loadedTerrainData ? loadedTerrainData->sampleHeight(spawnX, spawnZ) : 0.0f;
            if (waterLagoonConfig.enabled) {
                const auto iceS = lagoonIceSystem.sampleAt(spawnX, spawnZ);
                if (iceS.in_domain && iceS.supportsLoadKg(nextSlot.spec.mass_kg)) {
                    groundY = std::max(groundY, waterLagoonConfig.water_level_y);
                }
            }
            const float safeSpawnY = groundY - nextSlot.wheel_min_local_y + 0.45f;
            std::string switchErr;
            if (!physicsWorld->createSuspendedVehicle(nextSlot.phys_config, switchErr)) {
                std::cerr << "Vehicle switch failed: " << switchErr << '\n';
                return 1;
            }
            physicsWorld->teleportVehicleTo({spawnX, safeSpawnY, spawnZ}, yawRad);
            physicsWorld->setPaused(wasPaused);
            if (nextSlot.spec.is_tracked) {
                physicsWorld->setFourWheelDrive(true);
                physicsWorld->setDiffLocks(true);
                physicsWorld->setLowRange(false);
            } else {
                physicsWorld->setFourWheelDrive(savedWheeled4wd);
                physicsWorld->setDiffLocks(savedWheeledDiffLock);
                physicsWorld->setLowRange(savedWheeledLowRange);
            }
            syncActiveSlotVisuals();
            applyCameraConfigForSpec(nextSlot.spec);
            vehicleSnowCover = 0.0f;
            trackFrostCover.fill(0.0f);
            frontSnowState = {};
            envCubemapInitialized = false;
            exhaustSmokeSystem.reset();
            std::fill(vehicleWetness.grid.begin(), vehicleWetness.grid.end(), 0.0f);
            std::fill(vehicleWetness.mud_grid.begin(), vehicleWetness.mud_grid.end(), 0.0f);
            std::fill(vehicleWetness.upload_bytes.begin(), vehicleWetness.upload_bytes.end(), std::uint8_t{0});
            vehicleWetness.wheel_inner_mud.fill(0.0f);
            vehicleWetness.wheel_outer_mud.fill(0.0f);
            vehicleWetness.wheel_wetness.fill(0.0f);
            vehicleWetness.wheel_clean_inner_r.fill(1.0f);
            vehicleWetness.wheel_sand_dust.fill(0.0f);
            vehicleWetness.wheel_snow_coat.fill(0.0f);
            vehicleWetness.has_active = false;
            vehicleWetness.mud_has_active = false;
            vehicleWetness.gpu_initialized = false;
            if (auto* vHier = activeVehicle()) {
                vHier->clearNodeWorldMatrixOverrides();
                vHier->setRootMatrix(physicsWorld->chassisWorldMatrix());
                if (physicsWorld->hasVehicleConstraint()) {
                    for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
                        if (vehicleWheelNodeIndices[w].has_value() && w < physicsWorld->wheelCount()) {
                            vHier->setNodeWorldMatrixOverride(
                                *vehicleWheelNodeIndices[w],
                                physicsWorld->wheelWorldMatrix(w)
                            );
                        }
                    }
                }
                vHier->updateWorldTransforms();
            }
            std::cout << "Switched active vehicle to: " << nextSlot.spec.display_name << '\n';
        }
        bool sceneReset = false;
        if (window->consumeSceneResetRequested() && physicsWorld) {
            std::string resetError;
            if (!physicsWorld->resetScene(resetError)) {
                std::cerr << "Scene reset failed: " << resetError << '\n';
                return 1;
            }
            if (trackMask) {
                trackMask->requestClear();
            }
            if (trackProfileMask) {
                trackProfileMask->requestClear();
            }
            if (grassDeformMask) {
                grassDeformMask->requestClear();
            }
            if (waterSim) {
                waterSim->requestClear();
            }
            waterVisualTimeSec = 0.0;
            windSystem.reset();
            treeWindPhase = 0.0f;
            smoothedTreeWindSpeed = 0.0f;
            lagoonIceSystem.reset();
            lagoonIceGpu.gpu_initialized = false;
            snowAccumulationSystem.reset();
            snowMaskGpu.gpu_initialized = false;
            envCubemapInitialized = false;
            vehicleSnowCover = 0.0f;
            trackFrostCover.fill(0.0f);
            frontSnowState = {};
            precipitationSystem.reset();
            exhaustSmokeSystem.reset();
            tireMudSystem.reset();
            dirtClodSystem.reset();
            treeFractureSystem.reset();
            for (auto& slot : treeFractureSlots) {
                slot.dirty_frame_mask = 0u;
                slot.cached_mesh = nullptr;
            }
            anyTreeFractureDirty = false;
            fallingLeavesSystem.reset();
            fallingLeafVerts.clear();
            fallingLeafScratchIndices.clear();
            fallingLeafIndexCount = 0u;
            fallingLeavesDirtyMask = 0u;
            lagoonWakeWaveTimerSec = 0.0f;
            brakeLightIntensity = 0.0f;
            reverseLightIntensity = 0.0f;
            std::fill(vehicleWetness.grid.begin(), vehicleWetness.grid.end(), 0.0f);
            std::fill(vehicleWetness.mud_grid.begin(), vehicleWetness.mud_grid.end(), 0.0f);
            std::fill(vehicleWetness.upload_bytes.begin(), vehicleWetness.upload_bytes.end(), std::uint8_t{0});
            vehicleWetness.wheel_inner_mud.fill(0.0f);
            vehicleWetness.wheel_outer_mud.fill(0.0f);
            vehicleWetness.wheel_wetness.fill(0.0f);
            vehicleWetness.wheel_clean_inner_r.fill(1.0f);
            vehicleWetness.wheel_sand_dust.fill(0.0f);
            vehicleWetness.wheel_snow_coat.fill(0.0f);
            vehicleWetness.has_active = false;
            vehicleWetness.mud_has_active = false;
            vehicleWetness.gpu_initialized = false;
            camera.reset();
            prevShiftDown = false;
            showSuspensionDiagnostics = kDefaultShowSuspensionDiagnostics;
            if (auto* vHier = activeVehicle(); vHier && physicsWorld->hasChassisBody()) {
                vHier->clearNodeWorldMatrixOverrides();
                vHier->setRootMatrix(physicsWorld->chassisWorldMatrix());
                if (physicsWorld->hasVehicleConstraint()) {
                    for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
                        if (vehicleWheelNodeIndices[w].has_value() && w < physicsWorld->wheelCount()) {
                            vHier->setNodeWorldMatrixOverride(
                                *vehicleWheelNodeIndices[w],
                                physicsWorld->wheelWorldMatrix(w)
                            );
                        }
                    }
                }
                vHier->updateWorldTransforms();
            }
            physicsWorld->setTireTrackSystem(&tireTrackSystem);
            if (waterLagoonConfig.enabled) {
                offroad::physics::WaterPhysicsConfig wpCfg{};
                wpCfg.enabled = true;
                wpCfg.water_level_y = waterLagoonConfig.water_level_y;
                wpCfg.world_min_x = waterLagoonConfig.world_min_x;
                wpCfg.world_min_z = waterLagoonConfig.world_min_z;
                wpCfg.world_size_x = waterLagoonConfig.world_size_x;
                wpCfg.world_size_z = waterLagoonConfig.world_size_z;
                physicsWorld->setWaterPhysicsConfig(wpCfg);
                physicsWorld->setLagoonIceSystem(&lagoonIceSystem);
            }
            physicsWorld->setSnowAccumulationSystem(&snowAccumulationSystem);
            sceneReset = true;
        }
        if (const auto precipKey = window->consumePrecipitationKeyRequested()) {
            if (*precipKey >= 0 && *precipKey <= 4) {
                precipitationSystem.setAutoLevel(*precipKey);
            } else if (*precipKey == 5) {
                precipitationSystem.activateHailMode();
            }
        }

        const bool resizeEvent = window->consumeFramebufferResized();
        const auto currentSize = window->drawableSize();
        if (currentSize.first <= 0 || currentSize.second <= 0) {
            continue;
        }

        if (resizeEvent || currentSize != lastObservedSize) {
            lastObservedSize = currentSize;
            lastResizeEventTime = std::chrono::steady_clock::now();
            recreatePending = true;
        }

        const auto now = std::chrono::steady_clock::now();
        const bool debounceSettled = (now - lastResizeEventTime) >= kResizeDebounceDelay;
        if (recreatePending && debounceSettled) {
            recreatePending = false;
            if (!recreateSwapchain()) {
                return 1;
            }
            swapchainUsable = true;
            lastObservedSize = window->drawableSize();
            if (benchmarkRunner.has_value()) {
                auto bm = benchmarkRunner->metadata();
                bm.width = static_cast<int>(swapchain->extent().width);
                bm.height = static_cast<int>(swapchain->extent().height);
                bm.present_mode = offroad::renderer::formatPresentMode(swapchain->presentMode());
                benchmarkRunner->setMetadata(bm);
                std::cout << "[Benchmark] Updated swapchain metadata: res="
                          << bm.width << "x" << bm.height
                          << " present=" << bm.present_mode << '\n';
            }
            if (window->shouldClose()) {
                break;
            }
        }

        if (!swapchainUsable) {
            continue;
        }

        const auto frameNow = std::chrono::steady_clock::now();
        const float realDeltaSeconds = std::chrono::duration<float>(frameNow - lastFrameTime).count();
        lastFrameTime = frameNow;
        const float deltaSeconds = benchmarkRunner.has_value()
            ? offroad::app::BenchmarkRunner::kFixedStepSeconds
            : realDeltaSeconds;

        std::optional<offroad::app::BenchmarkFrameAction> benchAction;
        if (benchmarkRunner.has_value()) {
            const std::array<float, 3> curVehPos = (physicsWorld && physicsWorld->hasChassisBody())
                ? physicsWorld->chassisPosition()
                : std::array<float, 3>{6.0f, 1.0f, 4.0f};
            const std::array<float, 3> curVehFwd = (physicsWorld && physicsWorld->hasChassisBody())
                ? physicsWorld->interpolatedChassisForward()
                : std::array<float, 3>{0.0f, 0.0f, -1.0f};
            benchAction = benchmarkRunner->prepareCurrentFrame(curVehPos, curVehFwd);
            if (benchAction->global_frame != lastBenchTransitionFrame) {
                lastBenchTransitionFrame = benchAction->global_frame;
                if (benchAction->phase_frame == 0u) {
                    std::cout << "[Benchmark] Entering phase " << benchAction->phase_index
                              << ": " << benchAction->phase_name
                              << " (frame " << benchAction->global_frame << ")\n";
                }
                if (benchAction->repair_and_teleport && physicsWorld && physicsWorld->hasChassisBody()) {
                    auto tpPos = benchAction->teleport_pos;
                    if (loadedTerrainData) {
                        const float gY = loadedTerrainData->sampleHeight(tpPos[0], tpPos[2]);
                        tpPos[1] = std::max(tpPos[1], gY - activeSlot().wheel_min_local_y + 0.45f);
                    }
                    physicsWorld->recoverVehicleInPlace();
                    physicsWorld->teleportVehicleTo(tpPos, benchAction->teleport_yaw_rad);
                    envCubemapInitialized = false;
                }
                if (benchAction->set_temperature_c.has_value()) {
                    windSystem.setAirTemperatureC(*benchAction->set_temperature_c);
                    envCubemapInitialized = false;
                }
                if (benchAction->set_precip_level.has_value()) {
                    precipitationSystem.setAutoLevel(*benchAction->set_precip_level);
                }
                if (benchAction->set_wind_gust_override_mps.has_value()) {
                    const float g = *benchAction->set_wind_gust_override_mps;
                    windSystem.setGustOverrideMps((g > 0.0f) ? std::optional<float>{g} : std::nullopt);
                }
                if (benchAction->set_ice_thickness_m.has_value() && waterLagoonConfig.enabled) {
                    lagoonIceSystem.reset();
                    if (*benchAction->set_ice_thickness_m > 0.0f) {
                        lagoonIceSystem.setUniformThickness(*benchAction->set_ice_thickness_m);
                    }
                    lagoonIceGpu.gpu_initialized = false;
                    envCubemapInitialized = false;
                }
                if (benchAction->set_snow_depth_m.has_value()) {
                    snowAccumulationSystem.reset();
                    if (*benchAction->set_snow_depth_m > 0.0f) {
                        snowAccumulationSystem.setUniformDepthForTest(*benchAction->set_snow_depth_m, 0.0f);
                    } else {
                        vehicleSnowCover = 0.0f;
                        frontSnowState = {};
                    }
                    snowMaskGpu.gpu_initialized = false;
                    envCubemapInitialized = false;
                }
                if (benchAction->clear_tracks) {
                    tireTrackSystem.reset();
                    if (trackMask) trackMask->requestClear();
                    if (trackProfileMask) trackProfileMask->requestClear();
                }
            }
            if (physicsWorld) {
                physicsWorld->setFourWheelDrive(benchAction->four_wheel_drive);
                physicsWorld->setDiffLocks(benchAction->diff_locks);
                physicsWorld->setLowRange(benchAction->low_range);
                physicsWorld->setHandBrakeTarget(benchAction->handbrake_target);
            }
        }
        if (!physicsWorld || !physicsWorld->isPaused()) {
            windSystem.update(deltaSeconds);
            if (waterLagoonConfig.enabled) {
                lagoonWakeWaveTimerSec += std::clamp(deltaSeconds, 0.0f, 0.10f);
                if (physicsWorld && physicsWorld->hasChassisBody() && lagoonWakeWaveTimerSec >= 0.18f) {
                    const auto wsWake = physicsWorld->waterInteractionSample();
                    const bool allWheelsOnIceWake =
                        physicsWorld->isWheelOnIce(0) && physicsWorld->isWheelOnIce(1) &&
                        physicsWorld->isWheelOnIce(2) && physicsWorld->isWheelOnIce(3);
                    if (wsWake.valid && !allWheelsOnIceWake &&
                        wsWake.chassis_submersion > 0.02f && wsWake.chassis_speed_mps > 0.40f) {
                        const float wakeAmp = std::clamp(0.015f + 0.005f * wsWake.chassis_speed_mps, 0.015f, 0.055f);
                        lagoonIceSystem.recordWaveImpulse(
                            wsWake.chassis_center_xz[0],
                            wsWake.chassis_center_xz[1],
                            wakeAmp,
                            1.95f,
                            3.2f
                        );
                        lagoonWakeWaveTimerSec = 0.0f;
                    }
                }
                lagoonIceSystem.update(
                    windSystem.state().air_temperature_c,
                    deltaSeconds,
                    windSystem.state(),
                    static_cast<float>(waterVisualTimeSec)
                );
            }
            const auto& pdSnow = precipitationSystem.diagnostics();
            offroad::world::SnowVehicleFootprint snowFootprint{};
            if (physicsWorld && physicsWorld->hasChassisBody()) {
                const auto cp = physicsWorld->chassisPosition();
                const auto cMat = physicsWorld->chassisWorldMatrix();
                const float fx = -cMat[8];
                const float fz = -cMat[10];
                const float fLen = std::hypot(fx, fz);
                snowFootprint.valid = true;
                snowFootprint.center_xz = {cp[0], cp[2]};
                snowFootprint.forward_xz = (fLen > 1.0e-4f)
                    ? std::array<float, 2>{fx / fLen, fz / fLen}
                    : std::array<float, 2>{0.0f, -1.0f};
                snowFootprint.right_xz = {-snowFootprint.forward_xz[1], snowFootprint.forward_xz[0]};
                snowFootprint.half_width_m = chassisBodyHalfExtentsXZ[0];
                snowFootprint.half_length_m = chassisBodyHalfExtentsXZ[1];
            }
            snowAccumulationSystem.update(
                windSystem.state().air_temperature_c,
                pdSnow.intensity * pdSnow.snow_weight,
                pdSnow.intensity * pdSnow.rain_weight,
                deltaSeconds,
                snowFootprint.valid ? &snowFootprint : nullptr
            );
            const float appliedSnowDeltaM = snowAccumulationSystem.lastStepAppliedSnowDeltaMeters();
            if (appliedSnowDeltaM > 0.0f) {
                tireTrackSystem.applySnowfallDecay(appliedSnowDeltaM);
                if (trackMask) {
                    offroad::renderer::TrackDecayExcludeBox shelterBox{};
                    if (snowFootprint.valid) {
                        shelterBox.valid = true;
                        shelterBox.center_xz = snowFootprint.center_xz;
                        shelterBox.forward_xz = snowFootprint.forward_xz;
                        shelterBox.right_xz = snowFootprint.right_xz;
                        shelterBox.half_width_m = std::max(0.25f, snowFootprint.half_width_m * 1.02f);
                        shelterBox.half_length_m = std::max(0.45f, snowFootprint.half_length_m * 0.96f);
                    }
                    trackMask->enqueueSnowDecay(
                        appliedSnowDeltaM,
                        shelterBox.valid ? &shelterBox : nullptr
                    );
                }
            }

            const float snowDt = std::clamp(deltaSeconds, 0.0f, 0.10f);
            const float airTempC = windSystem.state().air_temperature_c;
            const float snowFallRate = pdSnow.intensity * pdSnow.snow_weight;
            const float rainFallRate = pdSnow.intensity * pdSnow.rain_weight;
            const float globalSnowDepth = snowAccumulationSystem.depthMeters();
            const auto vtSnowState =
                (physicsWorld && physicsWorld->hasChassisBody())
                    ? physicsWorld->vehicleTelemetry()
                    : offroad::physics::VehicleTelemetry{};
            const float vehSpeedMps = vtSnowState.valid ? vtSnowState.chassis_speed_mps : 0.0f;

            if (airTempC <= 0.5f && snowFallRate > 1.0e-4f) {
                const float speedAccumFactor = 1.0f - std::clamp((vehSpeedMps - 1.5f) / 10.0f, 0.0f, 0.92f);
                vehicleSnowCover = std::min(1.0f, vehicleSnowCover + 0.085f * snowFallRate * speedAccumFactor * snowDt);
            }
            if (vehSpeedMps > 1.5f) {
                const float shedFactor = std::clamp((vehSpeedMps - 1.5f) / 14.0f, 0.0f, 1.0f);
                vehicleSnowCover = std::max(0.0f, vehicleSnowCover - shedFactor * 0.22f * snowDt);
            }
            if (airTempC > 0.0f || rainFallRate > 1.0e-4f) {
                const float meltRate = 0.035f + 0.015f * std::max(0.0f, airTempC) + 0.08f * rainFallRate;
                vehicleSnowCover = std::max(0.0f, vehicleSnowCover - meltRate * snowDt);
            }
            vehicleSnowCover = std::min(vehicleSnowCover, std::clamp(globalSnowDepth / 0.02f, 0.0f, 1.0f));
            if (activeSlot().spec.is_tracked && vtSnowState.valid) {
                for (std::size_t s = 0; s < 2; ++s) {
                    const float beltSpeed = std::abs(vtSnowState.track_linear_vel_mps[s]);
                    if (beltSpeed > 0.05f) {
                        trackFrostCover[s] = std::max(0.0f, trackFrostCover[s] - beltSpeed * snowDt * 1.85f);
                    } else if (airTempC <= 0.5f && snowFallRate > 1.0e-4f) {
                        trackFrostCover[s] = std::min(1.0f, trackFrostCover[s] + 0.10f * snowFallRate * snowDt);
                    }
                    if (airTempC > 0.0f || rainFallRate > 1.0e-4f) {
                        const float meltRate = 0.035f + 0.015f * std::max(0.0f, airTempC) + 0.08f * rainFallRate;
                        trackFrostCover[s] = std::max(0.0f, trackFrostCover[s] - meltRate * snowDt);
                    }
                    trackFrostCover[s] = std::min(trackFrostCover[s], std::clamp(globalSnowDepth / 0.02f, 0.0f, 1.0f));
                }
            } else {
                trackFrostCover.fill(0.0f);
            }

            // Front bumper/grille packing, hood/wing bow wave & lower windshield snow dusting (persistent when parked)
            float frontEffectiveSnowDepthM = globalSnowDepth;
            if (vtSnowState.valid) {
                const auto frontLeftS = snowAccumulationSystem.sampleAt(
                    vtSnowState.bumper_corner_left_world[0],
                    vtSnowState.bumper_corner_left_world[2],
                    waterLagoonConfig.enabled ? &lagoonIceSystem : nullptr
                );
                const auto frontRightS = snowAccumulationSystem.sampleAt(
                    vtSnowState.bumper_corner_right_world[0],
                    vtSnowState.bumper_corner_right_world[2],
                    waterLagoonConfig.enabled ? &lagoonIceSystem : nullptr
                );
                if (frontLeftS.on_open_water && frontRightS.on_open_water) {
                    frontEffectiveSnowDepthM = 0.0f;
                } else {
                    frontEffectiveSnowDepthM = 0.5f * (frontLeftS.effective_depth_m + frontRightS.effective_depth_m);
                }
            }
            offroad::world::stepVehicleFrontSnow(
                frontSnowState,
                frontEffectiveSnowDepthM,
                frontBumperBottomYM,
                snowAccumulationSystem.wetness(),
                vehSpeedMps,
                vtSnowState.valid && vtSnowState.actively_plowing_snow && !vtSnowState.reverse_plowing_snow,
                vtSnowState.bumper_cutting_depth_m,
                vtSnowState.bumper_snow_pile_m3,
                airTempC,
                rainFallRate,
                globalSnowDepth,
                snowDt
            );
        }
        if (physicsWorld && physicsWorld->hasChassisBody()) {
            const auto vtSnow = physicsWorld->vehicleTelemetry();
            std::array<offroad::world::SnowSample, 4> wheelSnowSamples{};
            std::array<bool, 4> wheelHasContact{};
            if (vtSnow.valid) {
                for (std::size_t wi = 0; wi < 4; ++wi) {
                    wheelHasContact[wi] = vtSnow.wheels[wi].has_contact;
                    if (wheelHasContact[wi]) {
                        wheelSnowSamples[wi] = snowAccumulationSystem.sampleAt(
                            vtSnow.wheels[wi].contact_point_world[0],
                            vtSnow.wheels[wi].contact_point_world[2],
                            waterLagoonConfig.enabled ? &lagoonIceSystem : nullptr
                        );
                    }
                }
            }
            snowAccumulationSystem.updateDiagnostics(
                wheelSnowSamples,
                wheelHasContact,
                windSystem.state().air_temperature_c,
                vtSnow.actively_plowing_snow,
                vtSnow.underbody_stuck_in_snow,
                vtSnow.bumper_snow_pile_m3
            );
        }
        if (waterLagoonConfig.enabled && physicsWorld && physicsWorld->hasChassisBody()) {
            const auto cp = physicsWorld->chassisPosition();
            lagoonIceSystem.updateDiagnostics(
                cp[0], cp[2], physicsWorld->chassisMassKg(), physicsWorld->iceEntrapment()
            );
        }

        offroad::renderer::FreeFlyCameraInput cameraInput;
        float steeringTarget = 0.0f;
        float driveTarget = 0.0f;
        bool placementMoved = false;
        const auto [mouseDeltaX, mouseDeltaY] = window->consumeMouseDelta();
        const float mouseZoomDeltaY = window->consumeMouseZoomDeltaY();
        if (benchAction.has_value()) {
            steeringTarget = benchAction->steering_target;
            driveTarget = benchAction->drive_target;
        } else if (window->isFocused()) {
            const bool* keys = SDL_GetKeyboardState(nullptr);
            if (keys) {
                windSystem.updateTemperatureInput(
                    keys[SDL_SCANCODE_KP_PLUS],
                    keys[SDL_SCANCODE_KP_MINUS],
                    deltaSeconds
                );
                const bool freeFlyActive = (camera.mode() == offroad::renderer::CameraMode::FreeFly);
                if (freeFlyActive) {
                    cameraInput.move_forward = keys[SDL_SCANCODE_UP];
                    cameraInput.move_backward = keys[SDL_SCANCODE_DOWN];
                    cameraInput.strafe_left = keys[SDL_SCANCODE_LEFT];
                    cameraInput.strafe_right = keys[SDL_SCANCODE_RIGHT];
                    cameraInput.speed_boost = keys[SDL_SCANCODE_LSHIFT];
                }
                const bool freeFlyCameraMoving = freeFlyActive &&
                    (cameraInput.move_forward || cameraInput.move_backward ||
                     cameraInput.strafe_left || cameraInput.strafe_right);
                const bool shiftDown = (keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT]) ||
                                       ((SDL_GetModState() & SDL_KMOD_SHIFT) != 0);
                if (shiftDown && !prevShiftDown && !freeFlyCameraMoving && physicsWorld) {
                    physicsWorld->toggleLowRange();
                }
                prevShiftDown = shiftDown;

                const bool steerLeft = keys[SDL_SCANCODE_A];
                const bool steerRight = keys[SDL_SCANCODE_D];
                steeringTarget = (steerRight ? 1.0f : 0.0f) - (steerLeft ? 1.0f : 0.0f);

                const bool driveForward = keys[SDL_SCANCODE_W];
                const bool driveReverseOrBrake = keys[SDL_SCANCODE_S];
                driveTarget = (driveForward ? 1.0f : 0.0f) - (driveReverseOrBrake ? 1.0f : 0.0f);

                if (physicsWorld && physicsWorld->isPlacementModeActive() && deltaSeconds > 0.0f) {
                    const float moveX =
                        (keys[SDL_SCANCODE_KP_6] ? 1.0f : 0.0f) -
                        (keys[SDL_SCANCODE_KP_4] ? 1.0f : 0.0f);
                    const float moveY =
                        (keys[SDL_SCANCODE_KP_7] ? 1.0f : 0.0f) -
                        (keys[SDL_SCANCODE_KP_9] ? 1.0f : 0.0f);
                    const float moveZ =
                        (keys[SDL_SCANCODE_KP_2] ? 1.0f : 0.0f) -
                        (keys[SDL_SCANCODE_KP_8] ? 1.0f : 0.0f);
                    const float lenSq = moveX * moveX + moveY * moveY + moveZ * moveZ;
                    if (lenSq > 0.0f) {
                        const float scale =
                            (physicsWorld->preSimulationMoveSpeedMps() * deltaSeconds) /
                            std::sqrt(lenSq);
                        placementMoved = physicsWorld->translateVehiclePreSimulation({
                            moveX * scale,
                            moveY * scale,
                            moveZ * scale
                        });
                    }
                    const float yawDir =
                        (keys[SDL_SCANCODE_KP_1] ? 1.0f : 0.0f) -
                        (keys[SDL_SCANCODE_KP_3] ? 1.0f : 0.0f);
                    if (yawDir != 0.0f) {
                        constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
                        const float deltaYawRad =
                            yawDir * physicsWorld->preSimulationYawSpeedDegPerSec() * kDegToRad * deltaSeconds;
                        placementMoved = physicsWorld->rotateVehicleYawPreSimulation(deltaYawRad) || placementMoved;
                    }
                }
            }
            const bool lmbDown = window->isMouseLookActive();
            if (lmbDown) {
                if (!wasLmbMouseLookDown) {
                    lmbDragAccumPx = 0.0f;
                }
                if (camera.mode() != offroad::renderer::CameraMode::FreeFly) {
                    // Detach from follow/side/top-down modes only after a deliberate drag (>= 4 px),
                    // leaving stationary clicks on the current camera mode.
                    lmbDragAccumPx += std::hypot(mouseDeltaX, mouseDeltaY);
                    if (lmbDragAccumPx >= 4.0f) {
                        camera.setMode(offroad::renderer::CameraMode::FreeFly);
                        lmbDragAccumPx = 0.0f;
                        // Avoid a first-frame look spike on the handoff frame; subsequent frames drag smoothly.
                        cameraInput.look_delta_x = 0.0f;
                        cameraInput.look_delta_y = 0.0f;
                    }
                } else {
                    cameraInput.look_delta_x = mouseDeltaX;
                    cameraInput.look_delta_y = mouseDeltaY;
                }
            } else {
                lmbDragAccumPx = 0.0f;
            }
            wasLmbMouseLookDown = lmbDown;
            const bool rmbDown = window->isMouseZoomActive();
            if (rmbDown) {
                // Skip first-frame dy on button-down to avoid an initial jump.
                if (wasRmbZoomDown) {
                    cameraInput.zoom_delta_y = mouseZoomDeltaY;
                }
            }
            wasRmbZoomDown = rmbDown;
        } else {
            lmbDragAccumPx = 0.0f;
            wasLmbMouseLookDown = false;
            wasRmbZoomDown = false;
            windSystem.updateTemperatureInput(false, false, 0.0f);
        }

        bool simSteppedThisFrame = false;
        std::uint32_t substepsThisFrame = 0;
        float interpAlphaThisFrame = 1.0f;
        if (physicsWorld && !physicsWorld->isPaused()) {
            physicsWorld->setSteeringTarget(steeringTarget);
            physicsWorld->setDriveTarget(driveTarget);
            if (benchmarkRunner.has_value()) {
                const auto tPhysStart = std::chrono::steady_clock::now();
                if (!physicsWorld->stepFixed(offroad::app::BenchmarkRunner::kFixedStepSeconds)) {
                    std::cerr << "Physics fixed simulation step failed.\n";
                    return 1;
                }
                benchCpuSample.physics_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tPhysStart
                ).count();
                simSteppedThisFrame = true;
                substepsThisFrame = 1u;
                interpAlphaThisFrame = 1.0f;
            } else {
                const auto stepRes = physicsWorld->stepFrame(deltaSeconds);
                if (!stepRes.step_succeeded) {
                    std::cerr << "Physics simulation step failed.\n";
                    return 1;
                }
                simSteppedThisFrame = true;
                substepsThisFrame = stepRes.substeps_executed;
                interpAlphaThisFrame = physicsWorld->interpolationAlpha();
            }
        }

        // Cache post-step physics snapshots ONCE per frame to avoid 9x vehicleTelemetry(),
        // 4x heap-allocating destructibleTreePoses(), and 4x waterInteractionSample() queries.
        const offroad::physics::VehicleTelemetry cachedTelemetry =
            physicsWorld ? physicsWorld->vehicleTelemetry() : offroad::physics::VehicleTelemetry{};
        const offroad::physics::WaterInteractionSample cachedWaterSample =
            physicsWorld ? physicsWorld->waterInteractionSample() : offroad::physics::WaterInteractionSample{};
        const std::vector<offroad::physics::DestructibleTreePose> cachedTreePoses =
            (physicsWorld && physicsWorld->destructibleTreeCount() > 0)
                ? physicsWorld->destructibleTreePoses()
                : std::vector<offroad::physics::DestructibleTreePose>{};

        if (physicsWorld) {
            const auto& vt = cachedTelemetry;
            const float rpmMin = activeSlot().spec.engine_min_rpm;
            const float rpmMax = std::max(rpmMin + 100.0f, activeSlot().spec.engine_max_rpm);
            const float rpmNorm = std::clamp((vt.engine_rpm - rpmMin) / (rpmMax - rpmMin), 0.0f, 1.0f);
            const float inGearFactor = (vt.current_gear != 0) ? 1.0f : 0.35f;
            float acousticLoad = std::clamp(
                vt.throttle_input * (0.65f + 0.35f * inGearFactor) + rpmNorm * 0.20f,
                0.0f,
                1.0f
            );
            const bool anyWheelFrozen = vt.valid && (
                vt.wheels[0].frozen_in_ice || vt.wheels[1].frozen_in_ice ||
                vt.wheels[2].frozen_in_ice || vt.wheels[3].frozen_in_ice);
            if (anyWheelFrozen && vt.current_gear != 0 && vt.throttle_input > 0.01f) {
                // Locked drivetrain straining under ice resistance loads the diesel even at bogged RPM.
                acousticLoad = std::max(
                    acousticLoad,
                    std::clamp(0.55f + 0.45f * vt.throttle_input, 0.0f, 1.0f)
                );
            }

            if (audioSystem) {
                offroad::audio::AudioTelemetry at{};
                at.valid = vt.valid;
                at.paused = physicsWorld->isPaused();
                at.engine_running = vt.valid && !vt.damage.engine_disabled;
                at.engine_rpm = vt.damage.engine_disabled ? 0.0f : vt.engine_rpm;
                at.throttle = vt.damage.engine_disabled ? 0.0f : vt.throttle_input;
                at.gear = vt.current_gear;
                // Initial acoustic-load approximation from throttle, gear engagement,
                // and normalized RPM (not actual Jolt engine torque).
                at.acoustic_load = vt.damage.engine_disabled ? 0.0f : acousticLoad;
                at.master_gain = vt.damage.engine_disabled ? 0.0f : 1.0f;
                (void)audioSystem->publishTelemetry(at);
            }

            offroad::world::ExhaustSmokeInput smokeIn{};
            smokeIn.throttle = vt.damage.engine_disabled ? 0.0f : vt.throttle_input;
            smokeIn.engine_rpm = vt.damage.engine_disabled ? 0.0f : vt.engine_rpm;
            smokeIn.acoustic_load = vt.damage.engine_disabled ? 0.0f : acousticLoad;
            smokeIn.engine_running = vt.valid && !vt.damage.engine_disabled;
            smokeIn.paused = physicsWorld->isPaused();
            smokeIn.valid = vt.valid;
            smokeIn.chassis_world_matrix = physicsWorld->interpolatedChassisWorldMatrix();
            smokeIn.vehicle_velocity_mps = physicsWorld->chassisLinearVelocity();
            smokeIn.wind = windSystem.state();
            smokeIn.air_temperature_c = windSystem.state().air_temperature_c;
            smokeIn.water_enabled = waterLagoonConfig.enabled;
            smokeIn.water_level_y = waterLagoonConfig.water_level_y;
            smokeIn.water_min_x = waterLagoonConfig.world_min_x;
            smokeIn.water_min_z = waterLagoonConfig.world_min_z;
            smokeIn.water_size_x = waterLagoonConfig.world_size_x;
            smokeIn.water_size_z = waterLagoonConfig.world_size_z;
            smokeIn.ice_system = &lagoonIceSystem;
            smokeIn.snow_system = &snowAccumulationSystem;
            smokeIn.terrain = loadedTerrainData ? &(*loadedTerrainData) : nullptr;
            exhaustSmokeSystem.update(smokeIn, deltaSeconds);
            if (vt.valid && (vt.damage.engine_disabled || vt.damage.engine_health < 0.40f)) {
                const auto& cm = smokeIn.chassis_world_matrix;
                const float lx = 0.0f;
                const float ly = 1.18f;
                const float lz = -1.45f;
                const std::array<float, 3> hoodWorld{
                    cm[0] * lx + cm[4] * ly + cm[8]  * lz + cm[12],
                    cm[1] * lx + cm[5] * ly + cm[9]  * lz + cm[13],
                    cm[2] * lx + cm[6] * ly + cm[10] * lz + cm[14]
                };
                const float steamInt = vt.damage.engine_disabled
                    ? 1.0f
                    : std::clamp((0.40f - vt.damage.engine_health) / 0.40f, 0.0f, 1.0f);
                exhaustSmokeSystem.emitRadiatorSteam(hoodWorld, smokeIn.vehicle_velocity_mps, steamInt, deltaSeconds);
            }

            offroad::world::TireMudInput mudIn{};
            mudIn.valid = vt.valid;
            mudIn.paused = physicsWorld->isPaused();
            mudIn.chassis_world_matrix = smokeIn.chassis_world_matrix;
            mudIn.terrain = loadedTerrainData ? &*loadedTerrainData : nullptr;
            const auto& waterSample = cachedWaterSample;
            for (std::size_t wi = 0; wi < 4; ++wi) {
                const auto& wt = vt.wheels[wi];
                auto& mw = mudIn.wheels[wi];
                const auto iceAtWheel = lagoonIceSystem.sampleAt(wt.contact_point_world[0], wt.contact_point_world[2]);
                const bool wheelOnIntactIce = physicsWorld->isWheelOnIce(wi) ||
                    (iceAtWheel.in_domain && iceAtWheel.thickness_m > 0.015f && iceAtWheel.intact_mask > 0.5f);
                const auto snowAtWheelMud = snowAccumulationSystem.sampleAt(
                    wt.contact_point_world[0],
                    wt.contact_point_world[2],
                    waterLagoonConfig.enabled ? &lagoonIceSystem : nullptr
                );
                const bool wheelOnSnowCover = !snowAtWheelMud.on_open_water && snowAtWheelMud.effective_depth_m > 0.015f;
                mw.has_contact = wt.has_contact && !wheelOnIntactIce && !wheelOnSnowCover;
                const bool inLagoon = waterLagoonConfig.enabled &&
                    wt.contact_point_world[0] >= waterLagoonConfig.world_min_x &&
                    wt.contact_point_world[0] <= waterLagoonConfig.world_min_x + waterLagoonConfig.world_size_x &&
                    wt.contact_point_world[2] >= waterLagoonConfig.world_min_z &&
                    wt.contact_point_world[2] <= waterLagoonConfig.world_min_z + waterLagoonConfig.world_size_z;
                mw.submerged_in_water = (waterSample.valid && waterSample.wheels[wi].submersion > 0.0f) ||
                    (inLagoon && wt.contact_point_world[1] < waterLagoonConfig.water_level_y);
                mw.radius_m = wheelRadiiFromAsset[wi];
                mw.width_m = wheelWidthsFromAsset[wi];
                mw.angular_velocity_rad_s = wt.angular_velocity_rad_s;
                mw.longitudinal_slip = wt.longitudinal_slip;
                mw.sand_factor = wt.sand_factor;
                mw.dig_intensity = std::clamp(wt.wheel_dig_rate_mps / 0.10f, 0.0f, 1.5f);
                mw.contact_point_world = wt.contact_point_world;
                mw.contact_normal_world = wt.contact_normal_world;
                mw.contact_longitudinal_world = wt.contact_longitudinal_world;
                mw.contact_lateral_world = wt.contact_lateral_world;
                mw.wheel_world_velocity_mps = smokeIn.vehicle_velocity_mps;
            }
            mudIn.wind = windSystem.state();
            tireMudSystem.update(mudIn, deltaSeconds);

            offroad::world::DirtClodUpdateInput clodIn{};
            clodIn.valid = true;
            clodIn.paused = physicsWorld->isPaused();
            clodIn.terrain = loadedTerrainData ? &(*loadedTerrainData) : nullptr;
            clodIn.wind = windSystem.state();
            {
                const auto& cm = smokeIn.chassis_world_matrix;
                auto normAxis = [](float x, float y, float z, std::array<float, 3> fallback) {
                    const float len = std::sqrt(x * x + y * y + z * z);
                    return (len > 1.0e-5f) ? std::array<float, 3>{x / len, y / len, z / len} : fallback;
                };
                clodIn.vehicle_obb.valid = true;
                clodIn.vehicle_obb.axis_x = normAxis(cm[0], cm[1], cm[2], {1.0f, 0.0f, 0.0f});
                clodIn.vehicle_obb.axis_y = normAxis(cm[4], cm[5], cm[6], {0.0f, 1.0f, 0.0f});
                clodIn.vehicle_obb.axis_z = normAxis(cm[8], cm[9], cm[10], {0.0f, 0.0f, 1.0f});
                clodIn.vehicle_obb.center = {
                    cm[12] + clodIn.vehicle_obb.axis_x[0] * chassisColliderCenterLocal[0] +
                        clodIn.vehicle_obb.axis_y[0] * chassisColliderCenterLocal[1] +
                        clodIn.vehicle_obb.axis_z[0] * chassisColliderCenterLocal[2],
                    cm[13] + clodIn.vehicle_obb.axis_x[1] * chassisColliderCenterLocal[0] +
                        clodIn.vehicle_obb.axis_y[1] * chassisColliderCenterLocal[1] +
                        clodIn.vehicle_obb.axis_z[1] * chassisColliderCenterLocal[2],
                    cm[14] + clodIn.vehicle_obb.axis_x[2] * chassisColliderCenterLocal[0] +
                        clodIn.vehicle_obb.axis_y[2] * chassisColliderCenterLocal[1] +
                        clodIn.vehicle_obb.axis_z[2] * chassisColliderCenterLocal[2]
                };
                clodIn.vehicle_obb.half_extents = chassisColliderHalfExtents;
                clodIn.vehicle_obb.linear_velocity = smokeIn.vehicle_velocity_mps;
            }
            for (std::size_t wi = 0; wi < 4; ++wi) {
                const auto& wt = vt.wheels[wi];
                auto& cw = clodIn.wheels[wi];
                cw.has_contact = wt.has_contact;
                cw.frozen_in_ice = wt.frozen_in_ice;
                cw.world_pos = wt.contact_point_world;
                cw.angular_velocity_rad_s = wt.angular_velocity_rad_s;
                cw.wheel_radius_m = activeSlot().spec.wheel_radius_m;
                cw.longitudinal_world = wt.contact_longitudinal_world;
                cw.wheel_velocity_mps = smokeIn.vehicle_velocity_mps;
                cw.surface = offroad::world::sampleGroundSurfaceAt(
                    wt.contact_point_world[0],
                    wt.contact_point_world[2],
                    clodIn.terrain,
                    physicsWorld->isWheelOnIce(wi),
                    &lagoonIceSystem,
                    &snowAccumulationSystem
                );
            }
            if (vt.actively_plowing_snow && vt.bumper_spray_speed_mps > 0.25f) {
                const float wet = snowAccumulationSystem.wetness();
                const offroad::world::SurfaceMaterialSample plowSnowMat{
                    {0.93f - 0.19f * wet, 0.96f - 0.19f * wet, 0.99f - 0.17f * wet},
                    0.04f,
                    0.68f,
                    0.68f,
                    2.10f - 0.85f * wet,
                    0.0f,
                    1.0f,
                    0.88f - 0.28f * wet,
                    1.0f,
                    wet
                };
                clodIn.bumper_sprays[0] = {
                    true,
                    vt.bumper_corner_left_world,
                    vt.bumper_spray_dir_left_xz,
                    vt.bumper_spray_speed_mps,
                    vt.bumper_snow_pile_m3,
                    plowSnowMat,
                    vt.bumper_cutting_depth_m
                };
                clodIn.bumper_sprays[1] = {
                    true,
                    vt.bumper_corner_right_world,
                    vt.bumper_spray_dir_right_xz,
                    vt.bumper_spray_speed_mps,
                    vt.bumper_snow_pile_m3,
                    plowSnowMat,
                    vt.bumper_cutting_depth_m
                };
            }
            if (physicsWorld) {
                for (const auto& burstEv : physicsWorld->consumeTreeImpactLeafBurstEvents()) {
                    fallingLeavesSystem.emitImpactBurst(
                        burstEv.tree_index,
                        burstEv.push_dir_xz,
                        burstEv.impact_speed_mps,
                        windSystem.state()
                    );
                }
                for (const auto& ev : physicsWorld->consumeTreeUprootEvents()) {
                    const auto baseSurface = offroad::world::sampleGroundSurfaceAt(
                        ev.base_position[0],
                        ev.base_position[2],
                        clodIn.terrain,
                        false,
                        &lagoonIceSystem,
                        &snowAccumulationSystem
                    );
                    dirtClodSystem.emitTreeRootBurst(
                        ev.base_position,
                        ev.push_dir_xz,
                        ev.crown_position,
                        baseSurface,
                        snowAccumulationSystem.depthMeters(),
                        snowAccumulationSystem.wetness()
                    );
                    ++treeBreakCounter;
                    const std::uint64_t posMix =
                        static_cast<std::uint64_t>(std::llround(ev.base_position[0] * 1000.0f)) * 0x85EBCA6BULL ^
                        static_cast<std::uint64_t>(std::llround(ev.base_position[2] * 1000.0f)) * 0xC2B2AE35ULL;
                    const std::uint64_t breakSeed =
                        (static_cast<std::uint64_t>(ev.tree_index) + 1ULL) * 0x9E3779B97F4A7C15ULL ^
                        (treeBreakCounter * 0xBF58476D1CE4E5B9ULL) ^
                        static_cast<std::uint64_t>(now.time_since_epoch().count()) ^
                        posMix;
                    treeFractureSystem.queueUproot(
                        ev.tree_index,
                        breakSeed,
                        ev.push_dir_xz,
                        ev.yaw_rad,
                        ev.impact_height_local_m,
                        ev.impact_speed_mps,
                        ev.impact_impulse_ns,
                        ev.uproot_impulse_ns,
                        ev.initial_bend_angle_rad,
                        ev.initial_tip_angular_vel_rad_s
                    );
                }

                if (!cachedTreePoses.empty() && !physicsWorld->isPaused()) {
                    const auto& poses = cachedTreePoses;
                    static thread_local std::vector<offroad::world::TreePoseInput> treePoseInputs;
                    treePoseInputs.resize(poses.size());
                    for (std::size_t ti = 0; ti < poses.size(); ++ti) {
                        auto& dst = treePoseInputs[ti];
                        const auto& src = poses[ti];
                        dst.is_falling = (src.state == offroad::physics::DestructibleTreeState::Falling);
                        dst.is_downed = (src.state == offroad::physics::DestructibleTreeState::Downed);
                        dst.is_despawning = (src.state == offroad::physics::DestructibleTreeState::Despawning);
                        dst.is_removed = (src.state == offroad::physics::DestructibleTreeState::Removed);
                        dst.bend_angle_rad = src.bend_angle_rad;
                        dst.fade_alpha = src.fade_alpha;
                        dst.sink_offset_m = src.sink_offset_m;
                        dst.world_position = src.world_position;
                        dst.model_matrix = src.model_matrix;
                    }
                    static thread_local std::vector<offroad::world::TreeCutBurstRequest> cutBursts;
                    treeFractureSystem.update(
                        deltaSeconds,
                        treePoseInputs,
                        clodIn.terrain,
                        waterLagoonConfig.enabled ? &lagoonIceSystem : nullptr,
                        cutBursts
                    );
                    std::size_t lastBurstTree = std::numeric_limits<std::size_t>::max();
                    for (const auto& req : cutBursts) {
                        const bool firstCutForTree = (req.tree_index != lastBurstTree);
                        lastBurstTree = req.tree_index;
                        dirtClodSystem.emitTreeFractureSplinters(
                            req.world_pos,
                            req.push_dir_xz,
                            req.impact_speed_mps,
                            req.seed,
                            snowAccumulationSystem.depthMeters(),
                            snowAccumulationSystem.wetness(),
                            firstCutForTree ? &req.crown_pos : nullptr
                        );
                    }
                    for (std::size_t ti = 0; ti < poses.size() && ti < treeFractureSlots.size(); ++ti) {
                        const offroad::world::TreeFractureMeshOutput* meshOut = nullptr;
                        if (treeFractureSystem.consumeNeedsGpuUpload(ti, meshOut) && meshOut != nullptr) {
                            if (!meshOut->vertices.empty() && !meshOut->indices.empty()) {
                                treeFractureSlots[ti].cached_mesh = meshOut;
                                treeFractureSlots[ti].dirty_frame_mask =
                                    (1u << static_cast<std::uint32_t>(treeFractureSlots[ti].vertex_buffers.size())) - 1u;
                                anyTreeFractureDirty = true;
                            }
                        }
                    }
                }
            }
            dirtClodSystem.update(clodIn, deltaSeconds);
            if (!proceduralTreeRenderables.empty() && !fallingLeavesVbs.empty() && fallingLeavesStaticIb.has_value()) {
                if (!physicsWorld || !physicsWorld->isPaused()) {
                    static thread_local std::vector<std::uint8_t> treeStandingMask;
                    if (!cachedTreePoses.empty()) {
                        const auto& poses = cachedTreePoses;
                        treeStandingMask.resize(poses.size());
                        for (std::size_t ti = 0; ti < poses.size(); ++ti) {
                            treeStandingMask[ti] =
                                (poses[ti].state == offroad::physics::DestructibleTreeState::Standing ||
                                 poses[ti].state == offroad::physics::DestructibleTreeState::Bending) ? 1u : 0u;
                            if (poses[ti].state == offroad::physics::DestructibleTreeState::Bending) {
                                fallingLeavesSystem.emitMotionShed(
                                    ti,
                                    poses[ti].bend_angular_vel_rad_s,
                                    poses[ti].last_push_dir_xz,
                                    deltaSeconds,
                                    windSystem.state()
                                );
                            }
                        }
                    } else {
                        treeStandingMask.assign(proceduralTreeRenderables.size(), 1u);
                    }
                    fallingLeavesSystem.update(
                        deltaSeconds,
                        windSystem.state(),
                        treeStandingMask,
                        clodIn.terrain,
                        &snowAccumulationSystem,
                        waterLagoonConfig.enabled ? &lagoonIceSystem : nullptr
                    );
                    if (fallingLeavesSystem.activeCount() > 0u) {
                        fallingLeavesSystem.buildBatchedMesh(fallingLeafVerts, fallingLeafScratchIndices);
                        fallingLeafIndexCount = static_cast<std::uint32_t>(fallingLeafScratchIndices.size());
                        fallingLeavesDirtyMask = !fallingLeafVerts.empty()
                            ? ((1u << static_cast<std::uint32_t>(fallingLeavesVbs.size())) - 1u)
                            : 0u;
                    } else {
                        fallingLeafIndexCount = 0u;
                        fallingLeavesDirtyMask = 0u;
                    }
                }
            }
        }

        if ((placementMoved || (physicsWorld && !physicsWorld->isPaused())) &&
            activeVehicle() && physicsWorld && physicsWorld->hasChassisBody()) {
            auto* vHier = activeVehicle();
            vHier->setRootMatrix(physicsWorld->interpolatedChassisWorldMatrix());
            if (physicsWorld->hasVehicleConstraint()) {
                const auto& vtRender = cachedTelemetry;
                if (vtRender.is_articulated && vehicleRearFrameNodeIndex.has_value()) {
                    vHier->setNodeWorldMatrixOverride(
                        *vehicleRearFrameNodeIndex,
                        physicsWorld->interpolatedRearChassisWorldMatrix()
                    );
                }
                if (vtRender.is_tracked) {
                    const auto rootMat = physicsWorld->interpolatedChassisWorldMatrix();
                    const auto& spec = activeSlot().spec;
                    auto makeLocalRotX = [](const std::array<float, 3>& pos, float angleRad) {
                        const float c = std::cos(angleRad);
                        const float s = std::sin(angleRad);
                        return std::array<float, 16>{
                            1.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, c,    s,    0.0f,
                            0.0f, -s,   c,    0.0f,
                            pos[0], pos[1], pos[2], 1.0f
                        };
                    };
                    const float wheelR = std::max(0.05f, spec.wheel_radius_m);
                    const float sprocketR = std::max(0.05f, spec.track_sprocket_radius_m);
                    const float idlerR = std::max(0.05f, spec.track_idler_radius_m);
                    for (std::size_t rw = 0; rw < 12; ++rw) {
                        if (!vehicleTrackRoadWheelNodes[rw].has_value()) continue;
                        const std::size_t side = (rw < 6) ? 0u : 1u;
                        const float angle = -vtRender.track_scroll_dist_m[side] / wheelR;
                        vHier->setNodeWorldMatrixOverride(
                            *vehicleTrackRoadWheelNodes[rw],
                            offroad::renderer::mulMat4(
                                rootMat,
                                makeLocalRotX(vehicleTrackRoadWheelLocalPos[rw], angle)
                            )
                        );
                    }
                    for (std::size_t s = 0; s < 2; ++s) {
                        if (vehicleSprocketNodes[s].has_value()) {
                            const float angle = -vtRender.track_scroll_dist_m[s] / sprocketR;
                            vHier->setNodeWorldMatrixOverride(
                                *vehicleSprocketNodes[s],
                                offroad::renderer::mulMat4(
                                    rootMat,
                                    makeLocalRotX(vehicleSprocketLocalPos[s], angle)
                                )
                            );
                        }
                        if (vehicleIdlerNodes[s].has_value()) {
                            const float angle = -vtRender.track_scroll_dist_m[s] / idlerR;
                            vHier->setNodeWorldMatrixOverride(
                                *vehicleIdlerNodes[s],
                                offroad::renderer::mulMat4(
                                    rootMat,
                                    makeLocalRotX(vehicleIdlerLocalPos[s], angle)
                                )
                            );
                        }
                    }
                } else {
                    for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
                        if (vehicleWheelNodeIndices[w].has_value() && w < physicsWorld->wheelCount()) {
                            auto wMat = physicsWorld->interpolatedWheelWorldMatrix(w);
                            if (vtRender.valid) {
                                wMat[13] -= vtRender.wheels[w].wheel_sinkage_m;
                            }
                            vHier->setNodeWorldMatrixOverride(
                                *vehicleWheelNodeIndices[w],
                                wMat
                            );
                        }
                    }
                }
            }
            vHier->updateWorldTransforms();
        }

        {
            std::array<float, 3> vehPos{6.0f, 1.0f, 4.0f};
            std::array<float, 3> vehFwd{0.0f, 0.0f, -1.0f};
            offroad::renderer::CameraVehicleMotion camMotion{};
            if (loadedTerrainData) {
                camMotion.sample_terrain_height = [](float x, float z, void* ud) -> float {
                    return static_cast<const offroad::world::TerrainData*>(ud)->sampleHeight(x, z);
                };
                camMotion.terrain_user_data = const_cast<offroad::world::TerrainData*>(&(*loadedTerrainData));
            }
            if (physicsWorld && physicsWorld->hasChassisBody()) {
                vehPos = physicsWorld->interpolatedChassisPosition();
                vehFwd = physicsWorld->interpolatedChassisForward();
                const auto& vtCam = cachedTelemetry;
                if (vtCam.valid) {
                    camMotion.reverse_gear_active = (vtCam.current_gear < 0);
                    camMotion.forward_gear_active = (vtCam.current_gear > 0);
                    const auto cVel = physicsWorld->chassisLinearVelocity();
                    const float hLen = std::hypot(vehFwd[0], vehFwd[2]);
                    if (hLen > 1.0e-4f) {
                        camMotion.signed_forward_speed_mps =
                            (cVel[0] * vehFwd[0] + cVel[2] * vehFwd[2]) / hLen;
                    }
                }
            }
            if (benchmarkRunner.has_value()) {
                const auto camAct = benchmarkRunner->prepareCurrentFrame(vehPos, vehFwd);
                if (camAct.use_custom_look_at) {
                    camera.setFreeFlyLookAt(camAct.cam_pos, camAct.cam_target);
                } else {
                    camera.setMode(camAct.camera_mode);
                    camera.update(cameraInput, vehPos, vehFwd, deltaSeconds, camMotion);
                }
            } else {
                camera.update(cameraInput, vehPos, vehFwd, deltaSeconds, camMotion);
            }
        }
        {
            offroad::world::PrecipitationUpdateInput precipIn{};
            precipIn.camera_pos = camera.position();
            precipIn.wind = windSystem.state();
            precipIn.terrain = loadedTerrainData ? &(*loadedTerrainData) : nullptr;
            precipIn.water_enabled = waterLagoonConfig.enabled;
            precipIn.water_level_y = waterLagoonConfig.water_level_y;
            precipIn.water_min_x = waterLagoonConfig.world_min_x;
            precipIn.water_min_z = waterLagoonConfig.world_min_z;
            precipIn.water_size_x = waterLagoonConfig.world_size_x;
            precipIn.water_size_z = waterLagoonConfig.world_size_z;
            precipIn.paused = !physicsWorld || physicsWorld->isPaused();
            if (physicsWorld && physicsWorld->hasChassisBody()) {
                const auto bMinMax = physicsWorld->chassisWorldBoundsMinMax();
                precipIn.has_vehicle_aabb = true;
                precipIn.vehicle_aabb_min = {bMinMax[0], bMinMax[1], bMinMax[2]};
                precipIn.vehicle_aabb_max = {bMinMax[3], bMinMax[4], bMinMax[5]};
            }
            precipitationSystem.update(precipIn, deltaSeconds);
        }

        const auto extent = swapchain->extent();
        const float aspect = (extent.height > 0)
            ? (static_cast<float>(extent.width) / static_cast<float>(extent.height))
            : 1.0f;
        constexpr float kFov45Radians = 45.0f * (3.14159265358979323846f / 180.0f);
        const auto view = camera.viewMatrix();
        const auto proj = offroad::renderer::perspectiveVulkan(kFov45Radians, aspect, 0.5f, 400.0f);
        const auto viewProj = offroad::renderer::mulMat4(proj, view);

        // Directional sun shadow frustum follows the Defender 90 so both the vehicle and its
        // cast shadow stay within the 2048x2048 shadow map across placement and driving.
        constexpr float kLightDirLen = 0.99644368f; // length of (-0.75, 0.40, 0.52)
        const std::array<float, 3> sunDir{
            -0.75f / kLightDirLen,
            0.40f / kLightDirLen,
            0.52f / kLightDirLen
        };
        const std::array<float, 3> shadowTarget = (physicsWorld && physicsWorld->hasChassisBody())
            ? physicsWorld->interpolatedChassisPosition()
            : std::array<float, 3>{3.0f, 0.0f, 2.0f};
        const auto lightViewProj = offroad::renderer::computeDirectionalShadowViewProj(
            shadowTarget,
            sunDir,
            28.0f,
            100.0f,
            1.0f,
            240.0f,
            offroad::renderer::VulkanShadowMap::kDefaultResolution
        );

        const std::uint32_t frameIdx = frameSync->currentFrameIndex();
        bool wetnessUploadNeeded = !vehicleWetness.gpu_initialized;
        std::chrono::steady_clock::time_point benchUploadsStart{};
        {
            const auto tBenchWaitStart = benchmarkRunner.has_value()
                ? std::chrono::steady_clock::now()
                : std::chrono::steady_clock::time_point{};
            if (benchmarkRunner.has_value()) {
                const double preWaitMs = std::chrono::duration<double, std::milli>(
                    tBenchWaitStart - benchFrameStart
                ).count();
                benchCpuSample.world_sim_ms = std::max(0.0, preWaitMs - benchCpuSample.physics_ms);
            }
            std::string waitError;
            if (frameSync->waitForFrame(frameIdx, waitError) != offroad::renderer::FenceWaitStatus::Signaled) {
                std::cerr << "Frame sync wait error: " << waitError << '\n';
                return 1;
            }
            if (benchmarkRunner.has_value()) {
                const auto tBenchWaitEnd = std::chrono::steady_clock::now();
                benchCpuSample.acquire_wait_ms = std::chrono::duration<double, std::milli>(
                    tBenchWaitEnd - tBenchWaitStart
                ).count();
                if (benchmarkGpuProfiler.supported) {
                    benchmarkGpuProfiler.readbackSlot(frameIdx, *benchmarkRunner);
                }
                benchUploadsStart = std::chrono::steady_clock::now();
            }
            // Upload per-frame-in-flight dynamic tree fracture & falling-leaf buffers strictly AFTER waitForFrame(frameIdx)
            if (anyTreeFractureDirty) {
                bool stillDirty = false;
                for (auto& slot : treeFractureSlots) {
                    if (frameIdx < slot.vertex_buffers.size() &&
                        frameIdx < slot.index_buffers.size() &&
                        (slot.dirty_frame_mask & (1u << frameIdx)) != 0u &&
                        slot.cached_mesh != nullptr &&
                        !slot.cached_mesh->vertices.empty() &&
                        !slot.cached_mesh->indices.empty()) {
                        std::string vUpErr, iUpErr;
                        (void)slot.vertex_buffers[frameIdx].uploadHostDataPersistent(
                            std::span<const std::uint8_t>(
                                reinterpret_cast<const std::uint8_t*>(slot.cached_mesh->vertices.data()),
                                slot.cached_mesh->vertices.size() * sizeof(offroad::assets::AssetVertex)
                            ),
                            vUpErr
                        );
                        (void)slot.index_buffers[frameIdx].uploadHostDataPersistent(
                            std::span<const std::uint8_t>(
                                reinterpret_cast<const std::uint8_t*>(slot.cached_mesh->indices.data()),
                                slot.cached_mesh->indices.size() * sizeof(std::uint32_t)
                            ),
                            iUpErr
                        );
                        slot.dirty_frame_mask &= ~(1u << frameIdx);
                    }
                    if (slot.dirty_frame_mask != 0u) {
                        stillDirty = true;
                    }
                }
                anyTreeFractureDirty = stillDirty;
            }
            if ((fallingLeavesDirtyMask & (1u << frameIdx)) != 0u &&
                !fallingLeafVerts.empty() &&
                frameIdx < fallingLeavesVbMap.mapped.size() &&
                fallingLeavesVbMap.mapped[frameIdx] != nullptr) {
                const std::size_t bytes = fallingLeafVerts.size() * sizeof(offroad::assets::AssetVertex);
                if (bytes <= fallingLeavesVbs[frameIdx].size()) {
                    std::memcpy(fallingLeavesVbMap.mapped[frameIdx], fallingLeafVerts.data(), bytes);
                }
                fallingLeavesDirtyMask &= ~(1u << frameIdx);
            }
            offroad::renderer::SceneUniforms sceneUniforms{};
            std::memcpy(sceneUniforms.view_proj, viewProj.data(), sizeof(sceneUniforms.view_proj));
            std::memcpy(sceneUniforms.light_view_proj, lightViewProj.data(), sizeof(sceneUniforms.light_view_proj));
            const auto sceneCamPos = camera.position();
            sceneUniforms.camera_pos[0] = sceneCamPos[0];
            sceneUniforms.camera_pos[1] = sceneCamPos[1];
            sceneUniforms.camera_pos[2] = sceneCamPos[2];
            sceneUniforms.camera_pos[3] = 1.0f;
            std::memcpy(sceneUniforms.view, view.data(), sizeof(sceneUniforms.view));
            std::memcpy(sceneUniforms.proj, proj.data(), sizeof(sceneUniforms.proj));
            // Analytical inverse of Vulkan perspective matrix (column-major):
            // proj = [ p00 0 0 0; 0 p11 0 0; 0 0 p22 -1; 0 0 p32 0 ]
            std::array<float, 16> invProj{};
            const float p00 = proj[0];
            const float p11 = proj[5];
            const float p22 = proj[10];
            const float p23 = proj[11];
            const float p32 = proj[14];
            invProj[0] = (std::abs(p00) > 1.0e-6f) ? (1.0f / p00) : 0.0f;
            invProj[5] = (std::abs(p11) > 1.0e-6f) ? (1.0f / p11) : 0.0f;
            invProj[11] = (std::abs(p32) > 1.0e-6f) ? (1.0f / p32) : 0.0f;
            invProj[14] = (std::abs(p23) > 1.0e-6f) ? (1.0f / p23) : 0.0f;
            invProj[15] = (std::abs(p23 * p32) > 1.0e-6f) ? (-p22 / (p23 * p32)) : 0.0f;
            std::memcpy(sceneUniforms.inv_proj, invProj.data(), sizeof(sceneUniforms.inv_proj));

            const std::array<float, 16> chassisWorld = activeVehicle()
                ? activeVehicle()->nodeWorldMatrix(0)
                : std::array<float, 16>{
                    1.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 1.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 1.0f, 0.0f,
                    0.0f, 0.0f, 0.0f, 1.0f
                };
            std::array<float, 16> chassisInvWorld{};
            // Rigid-body inverse of column-major 4x4 matrix
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    chassisInvWorld[static_cast<std::size_t>(c * 4 + r)] =
                        chassisWorld[static_cast<std::size_t>(r * 4 + c)];
                }
            }
            const float tx = chassisWorld[12];
            const float ty = chassisWorld[13];
            const float tz = chassisWorld[14];
            chassisInvWorld[12] = -(chassisInvWorld[0] * tx + chassisInvWorld[4] * ty + chassisInvWorld[8]  * tz);
            chassisInvWorld[13] = -(chassisInvWorld[1] * tx + chassisInvWorld[5] * ty + chassisInvWorld[9]  * tz);
            chassisInvWorld[14] = -(chassisInvWorld[2] * tx + chassisInvWorld[6] * ty + chassisInvWorld[10] * tz);
            chassisInvWorld[15] = 1.0f;

            std::memcpy(sceneUniforms.vehicle_inv_world, chassisInvWorld.data(), sizeof(sceneUniforms.vehicle_inv_world));
            sceneUniforms.vehicle_bounds_min[0] = vehicleWetnessMin[0];
            sceneUniforms.vehicle_bounds_min[1] = vehicleWetnessMin[1];
            sceneUniforms.vehicle_bounds_min[2] = vehicleWetnessMin[2];
            sceneUniforms.vehicle_bounds_min[3] = 0.0f;
            sceneUniforms.vehicle_bounds_max[0] = vehicleWetnessMax[0];
            sceneUniforms.vehicle_bounds_max[1] = vehicleWetnessMax[1];
            sceneUniforms.vehicle_bounds_max[2] = vehicleWetnessMax[2];
            sceneUniforms.vehicle_bounds_max[3] = (activeVehicle() && vehicleWetness.image != VK_NULL_HANDLE) ? 1.0f : 0.0f;

            if (activeVehicle() && !vehicleWetness.grid.empty() &&
                frameIdx < vehicleWetness.staging_buffers.size()) {
                const float airTempC = windSystem.state().air_temperature_c;
                const float tempDryScale = std::clamp(
                    0.25f + 0.75f * ((airTempC + 10.0f) / 20.0f) + std::max(0.0f, airTempC - 10.0f) * 0.045f,
                    0.15f,
                    3.0f
                );
                const float dryRate = 0.04f * tempDryScale; // 0.04/s baseline at 10 C
                const float washRate = 0.65f; // ~1.5 seconds submerged to wash mud off
                const bool wetSimPaused = !physicsWorld || physicsWorld->isPaused();
                const float clampedDt = wetSimPaused ? 0.0f : std::clamp(deltaSeconds, 0.0f, 0.10f);
                const auto& precipDiagWet = precipitationSystem.diagnostics();
                const float rainWetIntensity = (precipDiagWet.intensity > 0.0f && precipDiagWet.rain_weight > 0.0f)
                    ? (precipDiagWet.intensity * precipDiagWet.rain_weight)
                    : 0.0f;
                const bool rainWettingActive = (rainWetIntensity > 0.001f) && (clampedDt > 0.0f);
                const float dryStep = dryRate * clampedDt * std::max(0.15f, 1.0f - rainWetIntensity * 0.85f);
                const float rainAddRate = 0.22f * rainWetIntensity;
                const float washStep = washRate * clampedDt;
                const float splashWashStep = 0.35f * clampedDt;

                const auto& vtWet = cachedTelemetry;
                const auto& waterIntWet = cachedWaterSample;
                bool anyWheelInWater = false;
                if (waterIntWet.valid) {
                    for (std::size_t w = 0; w < 4; ++w) {
                        if (waterIntWet.wheels[w].submersion > 0.02f) {
                            anyWheelInWater = true;
                            break;
                        }
                    }
                }
                const float vehSpeedMps = vtWet.valid ? std::abs(vtWet.chassis_speed_mps) : 0.0f;
                const float waveSplashOffset = 0.02f + std::clamp(vehSpeedMps * 0.004f, 0.0f, 0.03f);
                const float waterY = waterLagoonConfig.water_level_y + waveSplashOffset;
                const float splashZone = 0.05f;
                const bool waterActive = waterLagoonConfig.enabled && loadedTerrainData.has_value();
                constexpr float kVehicleBoundRadius = 2.5f;
                const bool vehicleNearLagoon = waterActive &&
                    (tx + kVehicleBoundRadius >= waterLagoonConfig.world_min_x) &&
                    (tx - kVehicleBoundRadius <= waterLagoonConfig.world_min_x + waterLagoonConfig.world_size_x) &&
                    (tz + kVehicleBoundRadius >= waterLagoonConfig.world_min_z) &&
                    (tz - kVehicleBoundRadius <= waterLagoonConfig.world_min_z + waterLagoonConfig.world_size_z);

                bool mudUpdated = false;
                if (clampedDt > 0.0f) {
                    const float spanX = vehicleWetnessMax[0] - vehicleWetnessMin[0];
                    const float spanY = vehicleWetnessMax[1] - vehicleWetnessMin[1];
                    const float spanZ = vehicleWetnessMax[2] - vehicleWetnessMin[2];
                    const float invSpanX = 1.0f / spanX;
                    const float invSpanY = 1.0f / spanY;
                    const float invSpanZ = 1.0f / spanZ;

                    // Source 1: Mud clod particle impacts against vehicle OBB / sides (disabled while in water)
                    if (!anyWheelInWater) {
                        for (const auto& mp : tireMudSystem.particles()) {
                        if (!mp.active || mp.settled) {
                            continue;
                        }
                        const float lx = chassisInvWorld[0] * mp.pos[0] + chassisInvWorld[4] * mp.pos[1] + chassisInvWorld[8]  * mp.pos[2] + chassisInvWorld[12];
                        const float ly = chassisInvWorld[1] * mp.pos[0] + chassisInvWorld[5] * mp.pos[1] + chassisInvWorld[9]  * mp.pos[2] + chassisInvWorld[13];
                        const float lz = chassisInvWorld[2] * mp.pos[0] + chassisInvWorld[6] * mp.pos[1] + chassisInvWorld[10] * mp.pos[2] + chassisInvWorld[14];
                        if (lx < vehicleWetnessMin[0] - 0.08f || lx > vehicleWetnessMax[0] + 0.08f ||
                            ly < vehicleWetnessMin[1] || ly > 1.98f ||
                            lz < vehicleWetnessMin[2] - 0.08f || lz > vehicleWetnessMax[2] + 0.08f) {
                            continue;
                        }
                        if (std::abs(lx) < 0.55f && ly > 0.72f && ly < 1.82f && lz > -1.65f && lz < 1.70f) {
                            continue;
                        }
                        const float lyFade = std::max(0.12f, 1.0f - std::max(0.0f, ly - 0.50f) * 0.60f);
                        const int cx = std::clamp(static_cast<int>(((lx - vehicleWetnessMin[0]) * invSpanX) * static_cast<float>(kVehicleWetnessW)), 0, static_cast<int>(kVehicleWetnessW) - 1);
                        const int cy = std::clamp(static_cast<int>(((ly - vehicleWetnessMin[1]) * invSpanY) * static_cast<float>(kVehicleWetnessH)), 0, static_cast<int>(kVehicleWetnessH) - 1);
                        const int cz = std::clamp(static_cast<int>(((lz - vehicleWetnessMin[2]) * invSpanZ) * static_cast<float>(kVehicleWetnessD)), 0, static_cast<int>(kVehicleWetnessD) - 1);
                        for (int dzOff = -1; dzOff <= 1; ++dzOff) {
                            const int nz = cz + dzOff;
                            if (nz < 0 || nz >= static_cast<int>(kVehicleWetnessD)) continue;
                            for (int dyOff = -1; dyOff <= 1; ++dyOff) {
                                const int ny = cy + dyOff;
                                if (ny < 0 || ny >= static_cast<int>(kVehicleWetnessH)) continue;
                                for (int dxOff = -1; dxOff <= 1; ++dxOff) {
                                    const int nx = cx + dxOff;
                                    if (nx < 0 || nx >= static_cast<int>(kVehicleWetnessW)) continue;
                                    const float addMud = ((dxOff == 0 && dyOff == 0 && dzOff == 0) ? 0.012f : 0.005f) * lyFade;
                                    const std::size_t mIdx =
                                        (static_cast<std::size_t>(nz) * kVehicleWetnessH + static_cast<std::size_t>(ny)) * kVehicleWetnessW +
                                        static_cast<std::size_t>(nx);
                                    vehicleWetness.mud_grid[mIdx] = std::min(1.0f, vehicleWetness.mud_grid[mIdx] + addMud);
                                }
                            }
                        }
                        mudUpdated = true;
                        vehicleWetness.mud_has_active = true;
                        }
                    }

                    // Source 3: Shattered dirt clods add local mud to the hitting wheel & adjacent arch
                    if (!anyWheelInWater && !dirtClodSystem.lastShatterEvents().empty()) {
                        for (const auto& ev : dirtClodSystem.lastShatterEvents()) {
                            const std::size_t w = ev.wheel_index;
                            if (w >= 4) {
                                continue;
                            }
                            vehicleWetness.wheel_outer_mud[w] = std::min(
                                1.0f,
                                vehicleWetness.wheel_outer_mud[w] + ev.clod_radius_m * 0.22f
                            );
                            const bool isLeft = (w == 0 || w == 2);
                            const bool isFront = (w == 0 || w == 1);
                            const int xMin = isLeft ? 0 : 9;
                            const int xMax = isLeft ? 2 : 11;
                            const int zMin = isFront ? 2 : 14;
                            const int zMax = isFront ? 9 : 22;
                            const float splashAdd = ev.clod_radius_m * 0.08f;
                            for (int iz = zMin; iz <= zMax; ++iz) {
                                for (int iy = 0; iy < 12; ++iy) {
                                    for (int ix = xMin; ix <= xMax; ++ix) {
                                        const std::size_t mIdx =
                                            (static_cast<std::size_t>(iz) * kVehicleWetnessH + static_cast<std::size_t>(iy)) * kVehicleWetnessW +
                                            static_cast<std::size_t>(ix);
                                        vehicleWetness.mud_grid[mIdx] = std::min(1.0f, vehicleWetness.mud_grid[mIdx] + splashAdd);
                                    }
                                }
                            }
                            mudUpdated = true;
                            vehicleWetness.mud_has_active = true;
                        }
                    }

                    // Melt residual wheel/arch/bumper snow coating when air temperature > 0 C or raining
                    const bool terrainSnowGone = (snowAccumulationSystem.depthMeters() <= 0.001f);
                    if (airTempC > 0.0f || rainWetIntensity > 0.001f) {
                        const float tempMelt = std::max(0.0f, airTempC) * 0.032f
                                             + ((airTempC > 0.0f && terrainSnowGone) ? 0.045f : 0.0f);
                        const float rainMeltMult = 1.0f + 1.8f * rainWetIntensity;
                        const float snowCoatMeltStep = (tempMelt + 0.06f * rainWetIntensity) * rainMeltMult * clampedDt;
                        for (std::size_t w = 0; w < 4; ++w) {
                            const float prevCoat = vehicleWetness.wheel_snow_coat[w];
                            if (prevCoat <= 0.0f) {
                                continue;
                            }
                            const float nextCoat = std::max(0.0f, prevCoat - snowCoatMeltStep);
                            const float meltedDelta = prevCoat - nextCoat;
                            vehicleWetness.wheel_snow_coat[w] = nextCoat;
                            if (meltedDelta > 0.0f) {
                                vehicleWetness.wheel_wetness[w] = std::min(
                                    0.45f,
                                    vehicleWetness.wheel_wetness[w] + meltedDelta * 0.35f
                                );
                                const bool isLeft = (w == 0 || w == 2);
                                const bool isFront = (w == 0 || w == 1);
                                const int xMin = isLeft ? 0 : 9;
                                const int xMax = isLeft ? 2 : 11;
                                const int zMin = isFront ? 1 : 13;
                                const int zMax = isFront ? 11 : 23;
                                const float archDamp = meltedDelta * 0.18f;
                                for (int iz = zMin; iz <= zMax; ++iz) {
                                    for (int iy = 0; iy <= 10; ++iy) {
                                        for (int ix = xMin; ix <= xMax; ++ix) {
                                            const std::size_t wIdx =
                                                (static_cast<std::size_t>(iz) * kVehicleWetnessH + static_cast<std::size_t>(iy)) * kVehicleWetnessW +
                                                static_cast<std::size_t>(ix);
                                            vehicleWetness.grid[wIdx] = std::min(0.35f, vehicleWetness.grid[wIdx] + archDamp);
                                        }
                                    }
                                }
                                vehicleWetness.has_active = true;
                                mudUpdated = true;
                            }
                        }
                    }

                    // Source 2: Continuous wheel-arch / sill / lower-door / bumper spray + radial wheel washing
                    if (vtWet.valid) {
                        for (std::size_t w = 0; w < 4; ++w) {
                            const float kWheelRadius = std::max(0.10f, wheelRadiiFromAsset[w]);
                            const float kWheelDiameter = 2.0f * kWheelRadius;
                            const auto& wt = vtWet.wheels[w];
                            const bool hasWaterSub = waterIntWet.valid && (waterIntWet.wheels[w].submersion > 0.0f);
                            const float wheelBottomY = waterIntWet.wheels[w].world_pos[1] - kWheelRadius;
                            const float waterDepth = hasWaterSub
                                ? std::clamp(waterLagoonConfig.water_level_y - wheelBottomY, 0.0f, kWheelDiameter)
                                : 0.0f;
                            const float angSpeed = std::abs(wt.angular_velocity_rad_s);
                            if (waterDepth > 0.005f) {
                                const float subRatio = std::clamp(waterDepth / kWheelDiameter, 0.0f, 1.0f);
                                const float submergedInnerR = std::clamp(1.0f - (waterDepth / kWheelRadius), 0.0f, 1.0f);
                                if (angSpeed > 0.10f || subRatio > 0.35f) {
                                    const float speedFactor = std::clamp(
                                        (angSpeed > 0.10f) ? (angSpeed * 0.25f) : 0.70f,
                                        0.55f,
                                        1.35f
                                    );
                                    // Smoothly expand clean outer annulus down to submergedInnerR so deep puddle
                                    // crossings soak and wash the painted rim/hub instead of stopping at the tire bead.
                                    if (submergedInnerR < vehicleWetness.wheel_clean_inner_r[w]) {
                                        vehicleWetness.wheel_clean_inner_r[w] = std::max(
                                            submergedInnerR,
                                            vehicleWetness.wheel_clean_inner_r[w] - 1.25f * speedFactor * clampedDt
                                        );
                                    }
                                    // Gradual wetting across the submerged annulus
                                    vehicleWetness.wheel_wetness[w] = std::min(
                                        1.0f,
                                        vehicleWetness.wheel_wetness[w] + (0.55f + 1.90f * subRatio) * speedFactor * clampedDt
                                    );
                                    // Wash the submerged outer tire (wheel_outer_mud) and painted rim/hub (wheel_inner_mud)
                                    // cleanly once water reaches past the bead/hub.
                                    vehicleWetness.wheel_outer_mud[w] = std::max(
                                        0.0f,
                                        vehicleWetness.wheel_outer_mud[w] - 0.85f * speedFactor * clampedDt
                                    );
                                    if (submergedInnerR < 0.60f) {
                                        const float hubSub = (0.60f - submergedInnerR) / 0.60f;
                                        vehicleWetness.wheel_inner_mud[w] = std::max(
                                            0.0f,
                                            vehicleWetness.wheel_inner_mud[w] - 0.95f * hubSub * speedFactor * clampedDt
                                        );
                                    }
                                    vehicleWetness.wheel_sand_dust[w] = std::max(
                                        0.0f,
                                        vehicleWetness.wheel_sand_dust[w] - 1.20f * speedFactor * clampedDt
                                    );
                                    vehicleWetness.wheel_snow_coat[w] = std::max(
                                        0.0f,
                                        vehicleWetness.wheel_snow_coat[w] - 1.40f * speedFactor * clampedDt
                                    );
                                }
                                continue;
                            }
                            const float rollingDry = (!anyWheelInWater && wt.has_contact && angSpeed > 0.10f)
                                ? (angSpeed * 0.12f * clampedDt)
                                : 0.0f;
                            vehicleWetness.wheel_wetness[w] = std::max(0.0f, vehicleWetness.wheel_wetness[w] - dryStep - rollingDry);
                            if (rainWettingActive) {
                                vehicleWetness.wheel_wetness[w] = std::min(
                                    0.75f * rainWetIntensity,
                                    vehicleWetness.wheel_wetness[w] + rainAddRate * 0.55f * clampedDt
                                );
                            }
                            if (anyWheelInWater || !wt.has_contact) {
                                continue;
                            }
                            const float rimSpeed = angSpeed * kWheelRadius;
                            const float slip = std::abs(wt.longitudinal_slip);
                            const float minRimSpeed = activeSlot().spec.is_tracked ? 0.25f : 0.6f;
                            if (rimSpeed <= minRimSpeed && slip <= 0.12f) {
                                continue;
                            }
                            const float surfaceGripFactor = vehicleWetness.has_active ? 1.0f : 0.70f;
                            const float sprayAmount = std::clamp((rimSpeed * 0.010f + slip * 0.055f) * surfaceGripFactor * clampedDt, 0.0f, 0.035f);
                            const auto snowAtWheel = snowAccumulationSystem.sampleAt(
                                wt.contact_point_world[0],
                                wt.contact_point_world[2],
                                waterLagoonConfig.enabled ? &lagoonIceSystem : nullptr
                            );
                            const bool onSnow = !snowAtWheel.on_open_water && snowAtWheel.effective_depth_m > 0.010f;
                            const bool onSand = !onSnow && wt.sand_factor > 0.35f;
                            if (onSnow) {
                                // Snow-covered ground/ice coats tire tread & sidewalls in white snow instead of brown mud.
                                // Heavy steel-tracked belts pack snow much faster in deep snow than wheeled rubber tires.
                                const float snowBoost = 0.75f + std::min(slip, 1.2f) * 1.15f;
                                const bool isTrackedSnow = activeSlot().spec.is_tracked;
                                const float snowDepthBoost = isTrackedSnow
                                    ? std::clamp(snowAtWheel.effective_depth_m / 0.16f, 0.70f, 2.20f)
                                    : 1.0f;
                                const float trackedMinDelta = (isTrackedSnow && snowAtWheel.effective_depth_m > 0.04f)
                                    ? (0.14f * snowDepthBoost * clampedDt)
                                    : 0.0f;
                                const float coatDelta = isTrackedSnow
                                    ? std::max(trackedMinDelta, sprayAmount * snowBoost * 3.80f)
                                    : (sprayAmount * snowBoost * 1.45f);
                                const float coatCap = isTrackedSnow ? 0.96f : 0.88f;
                                vehicleWetness.wheel_snow_coat[w] = std::min(
                                    coatCap,
                                    vehicleWetness.wheel_snow_coat[w] + coatDelta
                                );
                                vehicleWetness.wheel_sand_dust[w] = std::max(0.0f, vehicleWetness.wheel_sand_dust[w] - sprayAmount * 1.2f);
                                vehicleWetness.wheel_outer_mud[w] = std::max(0.0f, vehicleWetness.wheel_outer_mud[w] - sprayAmount * 0.9f);
                                vehicleWetness.wheel_inner_mud[w] = std::max(0.0f, vehicleWetness.wheel_inner_mud[w] - sprayAmount * 0.4f);
                                mudUpdated = true;
                                continue;
                            }
                            vehicleWetness.wheel_snow_coat[w] = std::max(0.0f, vehicleWetness.wheel_snow_coat[w] - sprayAmount * 1.3f);
                            if (onSand) {
                                // Sand dust grows faster when wheel actually spins/slips on sand (capped at 0.45)
                                const float slipBoost = 0.35f + std::min(slip, 1.5f) * 1.40f + std::clamp((rimSpeed - 1.5f) * 0.08f, 0.0f, 0.6f);
                                vehicleWetness.wheel_sand_dust[w] = std::min(
                                    0.45f,
                                    vehicleWetness.wheel_sand_dust[w] + sprayAmount * slipBoost * 0.85f
                                );
                                if (vehicleWetness.wheel_outer_mud[w] > 0.32f) {
                                    vehicleWetness.wheel_outer_mud[w] = std::max(0.32f, vehicleWetness.wheel_outer_mud[w] - sprayAmount * 1.8f);
                                } else {
                                    vehicleWetness.wheel_outer_mud[w] = std::min(0.32f, vehicleWetness.wheel_outer_mud[w] + sprayAmount * 0.45f);
                                }
                                if (vehicleWetness.wheel_inner_mud[w] > 0.18f) {
                                    vehicleWetness.wheel_inner_mud[w] = std::max(0.18f, vehicleWetness.wheel_inner_mud[w] - sprayAmount * 1.2f);
                                } else {
                                    vehicleWetness.wheel_inner_mud[w] = std::min(0.18f, vehicleWetness.wheel_inner_mud[w] + sprayAmount * 0.15f);
                                }
                            } else {
                                // Calm driving on solid dirt gradually sheds sand dust
                                vehicleWetness.wheel_sand_dust[w] = std::max(0.0f, vehicleWetness.wheel_sand_dust[w] - sprayAmount * 1.1f);
                                const float outerMudAdd = sprayAmount * 1.5f;
                                vehicleWetness.wheel_outer_mud[w] = std::min(1.0f, vehicleWetness.wheel_outer_mud[w] + outerMudAdd);
                                if (vehicleWetness.wheel_outer_mud[w] > 0.45f) {
                                    vehicleWetness.wheel_inner_mud[w] = std::min(
                                        vehicleWetness.wheel_outer_mud[w],
                                        vehicleWetness.wheel_inner_mud[w] + outerMudAdd * 0.30f
                                    );
                                }
                                if (vehicleWetness.wheel_outer_mud[w] > vehicleWetness.wheel_inner_mud[w] &&
                                    vehicleWetness.wheel_wetness[w] < 0.05f) {
                                    vehicleWetness.wheel_clean_inner_r[w] = std::min(1.0f, vehicleWetness.wheel_clean_inner_r[w] + sprayAmount * 1.6f);
                                }
                            }
                            const bool isLeft = (w == 0 || w == 2);
                            const bool isFront = (w == 0 || w == 1);
                            const int xMin = isLeft ? 0 : 9;
                            const int xMax = isLeft ? 2 : 11;
                            const int zMin = isFront ? 1 : 11;
                            const int zMax = isFront ? 15 : 23;
                            const int yMax = static_cast<int>(kVehicleWetnessH) - 1;
                            const float wheelCenterZ = isFront ? 5.0f : 18.5f;
                            for (int iz = zMin; iz <= zMax; ++iz) {
                                const float zDist = std::abs(static_cast<float>(iz) - wheelCenterZ) / 9.5f;
                                const float zFade = std::max(0.18f, 1.0f - zDist * 0.72f);
                                for (int iy = 0; iy <= yMax; ++iy) {
                                    // Smooth continuous bottom-to-top curve (no horizontal step at beltline)
                                    const float yNorm = static_cast<float>(iy) / static_cast<float>(yMax);
                                    const float yFade = std::pow(1.0f - yNorm, 2.2f);
                                    const float addMud = sprayAmount * yFade * zFade;
                                    if (addMud <= 1.0e-5f) {
                                        continue;
                                    }
                                    for (int ix = xMin; ix <= xMax; ++ix) {
                                        const std::size_t mIdx =
                                            (static_cast<std::size_t>(iz) * kVehicleWetnessH + static_cast<std::size_t>(iy)) * kVehicleWetnessW +
                                            static_cast<std::size_t>(ix);
                                        vehicleWetness.mud_grid[mIdx] = std::min(1.0f, vehicleWetness.mud_grid[mIdx] + addMud);
                                    }
                                    const float dustAdd = addMud * 0.25f;
                                    for (int ix = 3; ix <= 8; ++ix) {
                                        const std::size_t mIdx =
                                            (static_cast<std::size_t>(iz) * kVehicleWetnessH + static_cast<std::size_t>(iy)) * kVehicleWetnessW +
                                            static_cast<std::size_t>(ix);
                                        vehicleWetness.mud_grid[mIdx] = std::min(1.0f, vehicleWetness.mud_grid[mIdx] + dustAdd);
                                    }
                                }
                            }
                            // Front or rear bumper lower edge spatter
                            const int bzMin = isFront ? 0 : 21;
                            const int bzMax = isFront ? 2 : 23;
                            for (int iz = bzMin; iz <= bzMax; ++iz) {
                                for (int iy = 5; iy <= 11; ++iy) {
                                    const float bAdd = sprayAmount * 0.45f * (1.0f - static_cast<float>(iy - 5) / 7.0f);
                                    for (int ix = 1; ix <= 10; ++ix) {
                                        const std::size_t mIdx =
                                            (static_cast<std::size_t>(iz) * kVehicleWetnessH + static_cast<std::size_t>(iy)) * kVehicleWetnessW +
                                            static_cast<std::size_t>(ix);
                                        vehicleWetness.mud_grid[mIdx] = std::min(1.0f, vehicleWetness.mud_grid[mIdx] + bAdd);
                                    }
                                }
                            }
                            mudUpdated = true;
                            vehicleWetness.mud_has_active = true;
                        }
                    }
                }

                if (!vehicleNearLagoon && !vehicleWetness.has_active && !mudUpdated && !rainWettingActive) {
                    // Completely dry, outside lagoon, and no new mud/rain: skip 3D loop and GPU upload
                    if (wetnessUploadNeeded) {
                        std::string wetUploadErr;
                        (void)vehicleWetness.staging_buffers[frameIdx].uploadHostDataPersistent(
                            vehicleWetness.upload_bytes,
                            wetUploadErr
                        );
                        vehicleWetness.gpu_initialized = true;
                    }
                } else if (!vehicleNearLagoon) {
                    // Outside lagoon while drying, accumulating rain, or accumulating mud
                    bool anyWet = false;
                    bool anyMud = false;
                    if (!rainWettingActive) {
                        const std::size_t n = vehicleWetness.grid.size();
                        for (std::size_t idx = 0; idx < n; ++idx) {
                            float w = std::max(0.0f, vehicleWetness.grid[idx] - dryStep);
                            const float m = vehicleWetness.mud_grid[idx];
                            vehicleWetness.grid[idx] = w;
                            vehicleWetness.upload_bytes[idx * 2u + 0u] = static_cast<std::uint8_t>(std::lround(w * 255.0f));
                            vehicleWetness.upload_bytes[idx * 2u + 1u] = static_cast<std::uint8_t>(std::lround(m * 255.0f));
                            if (w > 0.0f) anyWet = true;
                            if (m > 0.0f) anyMud = true;
                        }
                    } else {
                        std::size_t idx = 0;
                        for (std::uint32_t iz = 0; iz < kVehicleWetnessD; ++iz) {
                            const bool endCap = (iz == 0u || iz + 1u == kVehicleWetnessD);
                            for (std::uint32_t iy = 0; iy < kVehicleWetnessH; ++iy) {
                                const float yNorm = (static_cast<float>(iy) + 0.5f) / static_cast<float>(kVehicleWetnessH);
                                const float upExpo = 0.25f + 0.75f * std::clamp((yNorm - 0.35f) / 0.65f, 0.0f, 1.0f);
                                for (std::uint32_t ix = 0; ix < kVehicleWetnessW; ++ix) {
                                    const bool sideShell = (ix == 0u || ix + 1u == kVehicleWetnessW);
                                    const float exposure = (yNorm >= 0.40f) ? upExpo : ((sideShell || endCap) ? 0.14f : 0.0f);
                                    float w = std::max(0.0f, vehicleWetness.grid[idx] - dryStep);
                                    const float rainTarget = std::clamp(0.40f + 0.55f * rainWetIntensity, 0.0f, 0.95f) * upExpo;
                                    if (exposure > 0.0f && w < rainTarget) {
                                        w = std::min(rainTarget, w + rainAddRate * exposure * clampedDt);
                                    }
                                    const float m = vehicleWetness.mud_grid[idx];
                                    vehicleWetness.grid[idx] = w;
                                    vehicleWetness.upload_bytes[idx * 2u + 0u] = static_cast<std::uint8_t>(std::lround(w * 255.0f));
                                    vehicleWetness.upload_bytes[idx * 2u + 1u] = static_cast<std::uint8_t>(std::lround(m * 255.0f));
                                    if (w > 0.0f) anyWet = true;
                                    if (m > 0.0f) anyMud = true;
                                    ++idx;
                                }
                            }
                        }
                    }
                    vehicleWetness.has_active = anyWet;
                    vehicleWetness.mud_has_active = anyMud;
                    wetnessUploadNeeded = true;
                    std::string wetUploadErr;
                    (void)vehicleWetness.staging_buffers[frameIdx].uploadHostDataPersistent(
                        vehicleWetness.upload_bytes,
                        wetUploadErr
                    );
                    vehicleWetness.gpu_initialized = true;
                } else {
                    // Inside lagoon bounds: incremental world-space vector addition (no matrix multiplies in loop)
                    const float forwardSpeed = (vtWet.valid && !vtWet.reverse_lights_on && vtWet.current_gear >= 0)
                        ? std::max(0.0f, vtWet.chassis_speed_mps)
                        : 0.0f;
                    // Front bumper / lower grille world height (-Z is vehicle forward)
                    const float frontRefY =
                        chassisWorld[1] * 0.0f + chassisWorld[5] * 0.28f + chassisWorld[9] * (-1.92f) + ty;
                    const float frontSubmersion = std::max(0.0f, waterLagoonConfig.water_level_y - frontRefY);
                    const float bowWaveBase = (frontSubmersion > 0.02f && forwardSpeed > 0.15f)
                        ? std::clamp(forwardSpeed * 0.14f * std::clamp(frontSubmersion * 3.0f, 0.25f, 1.2f), 0.0f, 0.55f)
                        : 0.0f;

                    const float dx = (vehicleWetnessMax[0] - vehicleWetnessMin[0]) / static_cast<float>(kVehicleWetnessW);
                    const float dy = (vehicleWetnessMax[1] - vehicleWetnessMin[1]) / static_cast<float>(kVehicleWetnessH);
                    const float dz = (vehicleWetnessMax[2] - vehicleWetnessMin[2]) / static_cast<float>(kVehicleWetnessD);

                    const float waveTime = static_cast<float>(waterVisualTimeSec);
                    std::array<float, kVehicleWetnessD> bowWaveZ{};
                    std::array<float, kVehicleWetnessD> lagoonWaveZ{};
                    for (std::uint32_t iz = 0; iz < kVehicleWetnessD; ++iz) {
                        const float lz = vehicleWetnessMin[2] + (static_cast<float>(iz) + 0.5f) * dz;
                        const float frontMask = std::clamp((-0.35f - lz) / (-0.35f - vehicleWetnessMin[2]), 0.0f, 1.0f);
                        const float frontCurve = frontMask * frontMask * (3.0f - 2.0f * frontMask);
                        bowWaveZ[iz] = bowWaveBase * frontCurve;
                        lagoonWaveZ[iz] = 0.015f * std::sin(waveTime * 2.8f + lz * 1.6f);
                    }
                    std::array<float, kVehicleWetnessW> bowWaveXFactor{};
                    for (std::uint32_t ix = 0; ix < kVehicleWetnessW; ++ix) {
                        const float lx = vehicleWetnessMin[0] + (static_cast<float>(ix) + 0.5f) * dx;
                        const float normX = lx / 0.96f;
                        const float arch = 1.0f - 0.28f * normX * normX;
                        const float asym = 1.0f + 0.14f * std::sin(waveTime * 4.2f + lx * 3.6f);
                        bowWaveXFactor[ix] = arch * asym;
                    }

                    const float lx0 = vehicleWetnessMin[0] + 0.5f * dx;
                    const float ly0 = vehicleWetnessMin[1] + 0.5f * dy;
                    const float lz0 = vehicleWetnessMin[2] + 0.5f * dz;

                    const float origX = chassisWorld[0] * lx0 + chassisWorld[4] * ly0 + chassisWorld[8]  * lz0 + tx;
                    const float origY = chassisWorld[1] * lx0 + chassisWorld[5] * ly0 + chassisWorld[9]  * lz0 + ty;
                    const float origZ = chassisWorld[2] * lx0 + chassisWorld[6] * ly0 + chassisWorld[10] * lz0 + tz;

                    const float stepXx = chassisWorld[0] * dx, stepXy = chassisWorld[1] * dx, stepXz = chassisWorld[2] * dx;
                    const float stepYx = chassisWorld[4] * dy, stepYy = chassisWorld[5] * dy, stepYz = chassisWorld[6] * dy;
                    const float stepZx = chassisWorld[8] * dz, stepZy = chassisWorld[9] * dz, stepZz = chassisWorld[10] * dz;

                    bool anyWet = false;
                    bool anyMud = false;
                    std::size_t idx = 0;
                    float rowZx = origX, rowZy = origY, rowZz = origZ;
                    for (std::uint32_t iz = 0; iz < kVehicleWetnessD; ++iz) {
                        const float sliceBowZ = bowWaveZ[iz];
                        const float sliceLagoonWave = lagoonWaveZ[iz];
                        float rowYx = rowZx, rowYy = rowZy, rowYz = rowZz;
                        for (std::uint32_t iy = 0; iy < kVehicleWetnessH; ++iy) {
                            const float yNormRain = (static_cast<float>(iy) + 0.5f) / static_cast<float>(kVehicleWetnessH);
                            const float upExpoRain = 0.25f + 0.75f * std::clamp((yNormRain - 0.35f) / 0.65f, 0.0f, 1.0f);
                            const bool endCapRain = (iz == 0u || iz + 1u == kVehicleWetnessD);
                            float wx = rowYx, wy = rowYy, wz = rowYz;
                            for (std::uint32_t ix = 0; ix < kVehicleWetnessW; ++ix) {
                                const float effectiveWaterY = waterY + sliceLagoonWave + sliceBowZ * bowWaveXFactor[ix];
                                float w = std::max(0.0f, vehicleWetness.grid[idx] - dryStep);
                                if (rainWettingActive) {
                                    const bool sideShellRain = (ix == 0u || ix + 1u == kVehicleWetnessW);
                                    const float exposure = (yNormRain >= 0.40f) ? upExpoRain : ((sideShellRain || endCapRain) ? 0.14f : 0.0f);
                                    const float rainTarget = std::clamp(0.40f + 0.55f * rainWetIntensity, 0.0f, 0.95f) * upExpoRain;
                                    if (exposure > 0.0f && w < rainTarget) {
                                        w = std::min(rainTarget, w + rainAddRate * exposure * clampedDt);
                                    }
                                }
                                float m = vehicleWetness.mud_grid[idx];
                                if (wy <= effectiveWaterY + 0.35f &&
                                    wx >= waterLagoonConfig.world_min_x &&
                                    wx <= waterLagoonConfig.world_min_x + waterLagoonConfig.world_size_x &&
                                    wz >= waterLagoonConfig.world_min_z &&
                                    wz <= waterLagoonConfig.world_min_z + waterLagoonConfig.world_size_z &&
                                    loadedTerrainData->sampleHeight(wx, wz) <= waterY + 0.05f) {
                                    if (wy <= effectiveWaterY) {
                                        w = 1.0f;
                                        m = std::max(0.0f, m - washStep);
                                    } else {
                                        if (wy <= effectiveWaterY + splashZone) {
                                            const float splash = 1.0f - (wy - effectiveWaterY) / splashZone;
                                            w = std::max(w, splash);
                                        }
                                        m = std::max(0.0f, m - splashWashStep);
                                    }
                                }
                                w = std::clamp(w, 0.0f, 1.0f);
                                m = std::clamp(m, 0.0f, 1.0f);
                                vehicleWetness.grid[idx] = w;
                                vehicleWetness.mud_grid[idx] = m;
                                vehicleWetness.upload_bytes[idx * 2u + 0u] = static_cast<std::uint8_t>(std::lround(w * 255.0f));
                                vehicleWetness.upload_bytes[idx * 2u + 1u] = static_cast<std::uint8_t>(std::lround(m * 255.0f));
                                if (w > 0.0f) anyWet = true;
                                if (m > 0.0f) anyMud = true;
                                ++idx;
                                wx += stepXx; wy += stepXy; wz += stepXz;
                            }
                            rowYx += stepYx; rowYy += stepYy; rowYz += stepYz;
                        }
                        rowZx += stepZx; rowZy += stepZy; rowZz += stepZz;
                    }
                    vehicleWetness.has_active = anyWet;
                    vehicleWetness.mud_has_active = anyMud;
                    if (anyWet || anyMud || mudUpdated || !vehicleWetness.gpu_initialized) {
                        wetnessUploadNeeded = true;
                        std::string wetUploadErr;
                        (void)vehicleWetness.staging_buffers[frameIdx].uploadHostDataPersistent(
                            vehicleWetness.upload_bytes,
                            wetUploadErr
                        );
                        vehicleWetness.gpu_initialized = true;
                    }
                }
            }
            bool anyWheelMud = false;
            if (physicsWorld && cachedTelemetry.valid) {
                std::array<float, 16> rearChassisInvWorld = chassisInvWorld;
            if (activeSlot().spec.is_articulated && physicsWorld && physicsWorld->hasChassisBody()) {
                const std::array<float, 16> rearWorld = physicsWorld->interpolatedRearChassisWorldMatrix();
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        rearChassisInvWorld[static_cast<std::size_t>(c * 4 + r)] =
                            rearWorld[static_cast<std::size_t>(r * 4 + c)];
                    }
                }
                const float rtx = rearWorld[12];
                const float rty = rearWorld[13];
                const float rtz = rearWorld[14];
                rearChassisInvWorld[12] = -(rearChassisInvWorld[0] * rtx + rearChassisInvWorld[4] * rty + rearChassisInvWorld[8]  * rtz);
                rearChassisInvWorld[13] = -(rearChassisInvWorld[1] * rtx + rearChassisInvWorld[5] * rty + rearChassisInvWorld[9]  * rtz);
                rearChassisInvWorld[14] = -(rearChassisInvWorld[2] * rtx + rearChassisInvWorld[6] * rty + rearChassisInvWorld[10] * rtz);
                rearChassisInvWorld[15] = 1.0f;
            }
            for (std::size_t w = 0; w < 4; ++w) {
                    if (vehicleWetness.wheel_inner_mud[w] > 0.001f ||
                        vehicleWetness.wheel_outer_mud[w] > 0.001f ||
                        vehicleWetness.wheel_wetness[w] > 0.001f ||
                        vehicleWetness.wheel_sand_dust[w] > 0.001f ||
                        vehicleWetness.wheel_snow_coat[w] > 0.001f) {
                        anyWheelMud = true;
                    }
                    sceneUniforms.wheel_inner_mud[w] = vehicleWetness.wheel_inner_mud[w];
                    sceneUniforms.wheel_outer_mud[w] = vehicleWetness.wheel_outer_mud[w];
                    sceneUniforms.wheel_wetness[w] = vehicleWetness.wheel_wetness[w];
                    sceneUniforms.wheel_clean_inner_r[w] = vehicleWetness.wheel_clean_inner_r[w];
                    sceneUniforms.sand_dust[w] = vehicleWetness.wheel_sand_dust[w];
                    sceneUniforms.snow_coat[w] = vehicleWetness.wheel_snow_coat[w];
                    if (auto* vHier = activeVehicle(); vHier && vehicleWheelNodeIndices[w].has_value()) {
                        const auto& wMat = vHier->nodeWorldMatrix(*vehicleWheelNodeIndices[w]);
                        const auto& lc = vehicleWheelLocalBboxCenter[w];
                        const float wx = wMat[0] * lc[0] + wMat[4] * lc[1] + wMat[8]  * lc[2] + wMat[12];
                        const float wy = wMat[1] * lc[0] + wMat[5] * lc[1] + wMat[9]  * lc[2] + wMat[13];
                        const float wz = wMat[2] * lc[0] + wMat[6] * lc[1] + wMat[10] * lc[2] + wMat[14];
                        const auto& invMat = (activeSlot().spec.is_articulated && w >= 2)
                            ? rearChassisInvWorld
                            : chassisInvWorld;
                        sceneUniforms.wheel_center_local[w][0] = invMat[0] * wx + invMat[4] * wy + invMat[8]  * wz + invMat[12];
                        sceneUniforms.wheel_center_local[w][1] = invMat[1] * wx + invMat[5] * wy + invMat[9]  * wz + invMat[13];
                        sceneUniforms.wheel_center_local[w][2] = invMat[2] * wx + invMat[6] * wy + invMat[10] * wz + invMat[14];
                        sceneUniforms.wheel_center_local[w][3] = 1.0f;
                    } else if (activeSlot().spec.is_tracked) {
                        // Populate MT-LB corner road-wheel positions so hull side snow/sand coating
                        // tracks the full 6.45 m flank instead of collapsing to origin (0, 0, 0).
                        constexpr std::size_t kCornerRoadWheelIdx[4]{0u, 6u, 5u, 11u};
                        const auto& lc = vehicleTrackRoadWheelLocalPos[kCornerRoadWheelIdx[w]];
                        sceneUniforms.wheel_center_local[w][0] = lc[0];
                        sceneUniforms.wheel_center_local[w][1] = lc[1];
                        sceneUniforms.wheel_center_local[w][2] = lc[2];
                    }
                }
            }
            sceneUniforms.wheel_center_local[0][3] = frontSnowState.hood_snow_wave;
            sceneUniforms.wheel_center_local[1][3] = frontSnowState.windshield_snow_dust;
            sceneUniforms.wheel_center_local[2][3] = activeSlot().spec.is_tracked ? trackFrostCover[0] : 0.0f;
            sceneUniforms.wheel_center_local[3][3] = activeSlot().spec.is_tracked ? trackFrostCover[1] : 0.0f;
            sceneUniforms.vehicle_bounds_min[3] = frontSnowState.grille_snow_pack;
            sceneUniforms.vehicle_bounds_max[3] =
                (activeVehicle() && vehicleWetness.image != VK_NULL_HANDLE &&
                 (vehicleWetness.has_active || vehicleWetness.mud_has_active || anyWheelMud ||
                  frontSnowState.grille_snow_pack > 0.001f ||
                  frontSnowState.hood_snow_wave > 0.001f ||
                  frontSnowState.windshield_snow_dust > 0.001f)) ? 1.0f : 0.0f;
            sceneUniforms.snow_params[0] = snowAccumulationSystem.depthMeters();
            sceneUniforms.snow_params[1] = snowAccumulationSystem.wetness();
            sceneUniforms.snow_params[2] = vehicleSnowCover;
            sceneUniforms.snow_params[3] = waterLagoonConfig.enabled ? waterLagoonConfig.water_level_y : -100.0f;
            {
                const auto& ws = windSystem.state();
                const float windDt = (!physicsWorld || !physicsWorld->isPaused())
                    ? std::clamp(deltaSeconds, 0.0f, 0.10f)
                    : 0.0f;
                const float windAlpha = 1.0f - std::exp(-windDt / 0.55f);
                smoothedTreeWindSpeed += (ws.effective_speed_mps - smoothedTreeWindSpeed) * windAlpha;
                treeWindPhase += windDt * (1.0f + std::min(smoothedTreeWindSpeed, 6.0f) * 0.18f);
                constexpr float kPhaseWrap = 6283.18530718f; // 1000 * 2*pi
                if (treeWindPhase >= kPhaseWrap || !std::isfinite(treeWindPhase)) {
                    treeWindPhase = std::isfinite(treeWindPhase) ? std::fmod(treeWindPhase, kPhaseWrap) : 0.0f;
                }
                sceneUniforms.tree_wind_params[0] = ws.direction_xz[0];
                sceneUniforms.tree_wind_params[1] = ws.direction_xz[1];
                sceneUniforms.tree_wind_params[2] = smoothedTreeWindSpeed;
                sceneUniforms.tree_wind_params[3] = treeWindPhase;
                sceneUniforms.tree_frost_params[0] = std::clamp((1.0f - ws.air_temperature_c) / 9.0f, 0.0f, 1.0f);
            }
            for (std::size_t li = 0; li < 3; ++li) {
                const auto& tm = vehicleSlots[li].tread_map;
                sceneUniforms.tread_params[li][0] = 1.0f / std::max(0.25f, tm.circumference_m);
                sceneUniforms.tread_params[li][1] = std::max(0.10f, tm.tread_width_m);
                sceneUniforms.tread_params[li][2] = std::max(0.10f, tm.outer_radius_m);
                sceneUniforms.tread_params[li][3] = 0.0f;
            }
            // Store active vehicle's actual wheel outer radius in tread_params[0].w for wheel-local radial wetness/mud
            sceneUniforms.tread_params[0][3] = std::max(0.10f, wheelRadiiFromAsset[0]);
            if (physicsWorld && activeSlot().spec.is_tracked) {
                const auto& vtScroll = cachedTelemetry;
                const float bakedUvRep = activeSlot().tread_map.uv_repeats_per_m;
                const float uvRep = (bakedUvRep > 0.05f) ? bakedUvRep : activeSlot().spec.track_uv_repeats_per_m;
                sceneUniforms.track_uv_scroll[0] = vtScroll.track_scroll_dist_m[0] * uvRep;
                sceneUniforms.track_uv_scroll[1] = vtScroll.track_scroll_dist_m[1] * uvRep;
                sceneUniforms.track_uv_scroll[2] = activeSlot().spec.track_sprocket_radius_m;
                sceneUniforms.track_uv_scroll[3] = activeSlot().spec.track_idler_radius_m;
            } else {
                sceneUniforms.track_uv_scroll[0] = 0.0f;
                sceneUniforms.track_uv_scroll[1] = 0.0f;
                sceneUniforms.track_uv_scroll[2] = 0.0f;
                sceneUniforms.track_uv_scroll[3] = 0.0f;
            }
            if (physicsWorld) {
                const auto dmgState = physicsWorld->vehicleDamageState();
                for (std::size_t di = 0; di < offroad::physics::kMaxDamageImpacts; ++di) {
                    const auto& imp = dmgState.impacts[di];
                    sceneUniforms.damage_impact_pos_rad[di][0] = imp.local_pos[0];
                    sceneUniforms.damage_impact_pos_rad[di][1] = imp.local_pos[1];
                    sceneUniforms.damage_impact_pos_rad[di][2] = imp.local_pos[2];
                    sceneUniforms.damage_impact_pos_rad[di][3] = imp.radius_m;
                    sceneUniforms.damage_impact_dir_str[di][0] = imp.local_inward_dir[0];
                    sceneUniforms.damage_impact_dir_str[di][1] = imp.local_inward_dir[1];
                    sceneUniforms.damage_impact_dir_str[di][2] = imp.local_inward_dir[2];
                    sceneUniforms.damage_impact_dir_str[di][3] = imp.strength;
                }
                for (std::size_t wi = 0; wi < 4; ++wi) {
                    sceneUniforms.damage_wheel_deflation[wi] = dmgState.wheels[wi].tire_deflation;
                }
            }
            if (waterLagoonConfig.enabled) {
                sceneUniforms.lagoon_bounds[0] = waterLagoonConfig.world_min_x;
                sceneUniforms.lagoon_bounds[1] = waterLagoonConfig.world_min_z;
                sceneUniforms.lagoon_bounds[2] = waterLagoonConfig.world_min_x + waterLagoonConfig.world_size_x;
                sceneUniforms.lagoon_bounds[3] = waterLagoonConfig.world_min_z + waterLagoonConfig.world_size_z;
            } else {
                sceneUniforms.lagoon_bounds[0] = 1.0f;
                sceneUniforms.lagoon_bounds[1] = 1.0f;
                sceneUniforms.lagoon_bounds[2] = -1.0f;
                sceneUniforms.lagoon_bounds[3] = -1.0f;
            }

            const auto uboBytes = std::as_bytes(std::span<const offroad::renderer::SceneUniforms>(&sceneUniforms, 1));
            std::string uboErr;
            if (!sceneUniformBuffers[frameIdx].uploadHostDataPersistent(
                    std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(uboBytes.data()), uboBytes.size()),
                    uboErr)) {
                std::cerr << "Scene UBO upload error: " << uboErr << '\n';
                return 1;
            }
        }

        drawCommands.clear();
        vehicleDrawCommands.clear();
        bool headlightsBroken = false;
        {
            const auto& vtLights = cachedTelemetry;
            headlightsBroken = vtLights.valid && vtLights.damage.zone_front >= 0.45f;
            const float targetBrake = (vtLights.valid && vtLights.brake_lights_on) ? 1.0f : 0.0f;
            const float targetReverse = (vtLights.valid && vtLights.reverse_lights_on) ? 1.0f : 0.0f;
            const float lightAlpha = 1.0f - std::exp(-std::max(0.0f, deltaSeconds) / 0.05f);
            brakeLightIntensity += (targetBrake - brakeLightIntensity) * lightAlpha;
            reverseLightIntensity += (targetReverse - reverseLightIntensity) * lightAlpha;
        }

        const auto mainFrustum = offroad::renderer::extractFrustumPlanes(viewProj);
        const auto shadowFrustum = offroad::renderer::extractFrustumPlanes(lightViewProj);

        auto appendPrimitiveDraw = [&](const UploadedPrimitive& prim, const offroad::vehicle::VehicleHierarchy* vHier, bool isVehicle) {
            const auto& modelMatrix = (prim.vehicle_node_index.has_value() && vHier)
                ? vHier->nodeWorldMatrix(*prim.vehicle_node_index)
                : prim.model_matrix;
            const auto lightMvp = offroad::renderer::mulMat4(lightViewProj, modelMatrix);
            offroad::renderer::StaticMeshDrawCommand cmd;
            cmd.vertex_buffer = prim.vertex_buffer.handle();
            cmd.index_buffer = prim.index_buffer.handle();
            cmd.index_count = prim.index_count;
            if (prim.is_terrain) {
                cmd.pipeline = meshVariants.terrain->handle();
            } else if (isVehicle) {
                const bool isReflective =
                    (prim.light_role == VehicleLightRole::BodyPaint ||
                     prim.light_role == VehicleLightRole::Glass ||
                     prim.light_role == VehicleLightRole::ChromeRim);
                if (isReflective) {
                    cmd.pipeline = prim.double_sided
                        ? meshVariants.vehicle_refl_ds->handle()
                        : meshVariants.vehicle_refl->handle();
                } else {
                    cmd.pipeline = prim.double_sided
                        ? meshVariants.vehicle_std_ds->handle()
                        : meshVariants.vehicle_std->handle();
                }
            } else {
                cmd.pipeline = prim.double_sided
                    ? meshVariants.prop_opaque_ds->handle()
                    : meshVariants.prop_opaque->handle();
            }
            std::memcpy(cmd.push_constants.model, modelMatrix.data(), sizeof(cmd.push_constants.model));
            std::memcpy(cmd.push_constants.base_color, prim.base_color.data(), sizeof(cmd.push_constants.base_color));
            if (prim.light_role == VehicleLightRole::BrakeTail) {
                cmd.push_constants.base_color[0] *= 0.55f;
                cmd.push_constants.base_color[1] *= 0.55f;
                cmd.push_constants.base_color[2] *= 0.55f;
                cmd.push_constants.emissive_color[0] = 2.4f * brakeLightIntensity;
                cmd.push_constants.emissive_color[1] = 0.08f * brakeLightIntensity;
                cmd.push_constants.emissive_color[2] = 0.05f * brakeLightIntensity;
            } else if (prim.light_role == VehicleLightRole::Reverse) {
                cmd.push_constants.base_color[0] *= 0.65f;
                cmd.push_constants.base_color[1] *= 0.65f;
                cmd.push_constants.base_color[2] *= 0.65f;
                cmd.push_constants.emissive_color[0] = 2.1f * reverseLightIntensity;
                cmd.push_constants.emissive_color[1] = 2.0f * reverseLightIntensity;
                cmd.push_constants.emissive_color[2] = 1.85f * reverseLightIntensity;
            } else if (prim.light_role == VehicleLightRole::Headlight && headlightsBroken) {
                cmd.push_constants.base_color[0] *= 0.14f;
                cmd.push_constants.base_color[1] *= 0.14f;
                cmd.push_constants.base_color[2] *= 0.16f;
                cmd.push_constants.emissive_color[0] = 0.0f;
                cmd.push_constants.emissive_color[1] = 0.0f;
                cmd.push_constants.emissive_color[2] = 0.0f;
            }
            cmd.push_constants.flags[0] = prim.double_sided ? 1u : 0u;
            cmd.push_constants.flags[1] = prim.is_terrain ? 1u : 0u;
            cmd.push_constants.flags[2] =
                (prim.light_role == VehicleLightRole::BodyPaint) ? 1u :
                ((prim.light_role == VehicleLightRole::Glass) ? 2u :
                ((prim.light_role == VehicleLightRole::ChromeRim) ? 3u :
                ((prim.light_role == VehicleLightRole::TireRubber) ? 4u : 0u)));
            cmd.push_constants.flags[3] = prim.wheel_axis_mode | prim.pbr_flags;
            if (isVehicle) {
                if (activeSlot().spec.is_articulated &&
                    vehicleRearFrameNodeIndex.has_value() &&
                    prim.vehicle_node_index == vehicleRearFrameNodeIndex) {
                    cmd.push_constants.flags[3] |= 0x80u;
                }
                if (activeSlot().spec.is_tracked && prim.vehicle_node_index.has_value()) {
                    if (vehicleTrackLeftNode.has_value() && prim.vehicle_node_index == vehicleTrackLeftNode) {
                        cmd.push_constants.flags[3] |= 0x10000000u;
                    } else if (vehicleTrackRightNode.has_value() && prim.vehicle_node_index == vehicleTrackRightNode) {
                        cmd.push_constants.flags[3] |= 0x20000000u;
                    } else if ((cmd.push_constants.flags[3] & 0x40u) == 0u) {
                        bool matchedTrackedRot = false;
                        for (std::size_t rw = 0; rw < vehicleTrackRoadWheelNodes.size(); ++rw) {
                            if (vehicleTrackRoadWheelNodes[rw] == prim.vehicle_node_index) {
                                const bool isRight = (rw >= 6u);
                                const bool isRear = ((rw % 6u) >= 3u);
                                const std::uint32_t wheelSlot = (isRear ? 2u : 0u) + (isRight ? 1u : 0u) + 1u;
                                cmd.push_constants.flags[3] |= (wheelSlot << 24u);
                                matchedTrackedRot = true;
                                break;
                            }
                        }
                        if (!matchedTrackedRot) {
                            for (std::size_t s = 0; s < 2; ++s) {
                                if (vehicleSprocketNodes[s] == prim.vehicle_node_index) {
                                    const std::uint32_t wheelSlot = (s == 0u) ? 1u : 2u;
                                    cmd.push_constants.flags[3] |= (wheelSlot << 24u) | 0x40000000u;
                                    matchedTrackedRot = true;
                                    break;
                                }
                                if (vehicleIdlerNodes[s] == prim.vehicle_node_index) {
                                    const std::uint32_t wheelSlot = (s == 0u) ? 3u : 4u;
                                    cmd.push_constants.flags[3] |= (wheelSlot << 24u) | 0x80000000u;
                                    break;
                                }
                            }
                        }
                    }
                }
                // Pack exact wheel index (1..4) in unused upper bits 24..27 when dither fade (0x40) is off
                if (!activeSlot().spec.is_tracked &&
                    (cmd.push_constants.flags[3] & 0x40u) == 0u && prim.vehicle_node_index.has_value()) {
                    for (std::size_t wi = 0; wi < vehicleWheelNodeIndices.size(); ++wi) {
                        if (vehicleWheelNodeIndices[wi] == prim.vehicle_node_index) {
                            cmd.push_constants.flags[3] |= (static_cast<std::uint32_t>(wi + 1u) << 24u);
                            break;
                        }
                    }
                }
            }
            cmd.push_constants.emissive_color[3] = isVehicle ? 1.0f : 0.0f;
            cmd.material_descriptor_set = prim.material_descriptor_set;
            std::memcpy(cmd.shadow_push_constants.light_mvp, lightMvp.data(), sizeof(cmd.shadow_push_constants.light_mvp));
            cmd.shadow_pipeline = prim.double_sided
                ? doubleSidedShadowPipeline->handle()
                : shadowPipeline->handle();
            if (!isVehicle && !prim.is_terrain) {
                const std::array<float, 3> propCenter{
                    modelMatrix[12],
                    modelMatrix[13] + 1.2f,
                    modelMatrix[14]
                };
                cmd.skip_main = !offroad::renderer::isSphereInFrustum(mainFrustum, propCenter, 4.5f);
                cmd.skip_shadow = !offroad::renderer::isSphereInFrustum(shadowFrustum, propCenter, 6.0f);
            }
            if (isVehicle) {
                vehicleDrawCommands.push_back(cmd);
            } else {
                drawCommands.push_back(cmd);
            }
        };

        for (const auto& prim : uploadedPrimitives) {
            if (prim.is_tree_template || prim.vehicle_node_index.has_value()) {
                continue;
            }
            appendPrimitiveDraw(prim, nullptr, false);
        }
        if (const auto* vHier = activeVehicle()) {
            for (const auto& prim : activeSlot().primitives) {
                if (prim.vehicle_node_index.has_value()) {
                    appendPrimitiveDraw(prim, vHier, true);
                }
            }
        }

        if (!cachedTreePoses.empty()) {
            const auto& treePoses = cachedTreePoses;
            for (std::size_t ti = 0; ti < treePoses.size(); ++ti) {
                const auto& pose = treePoses[ti];
                if (pose.state == offroad::physics::DestructibleTreeState::Removed ||
                    pose.fade_alpha <= 0.001f) {
                    continue;
                }
                const std::array<float, 3> treeCullCenter{
                    pose.world_position[0],
                    pose.world_position[1] + 4.5f,
                    pose.world_position[2]
                };
                const bool treeInMain = offroad::renderer::isSphereInFrustum(mainFrustum, treeCullCenter, 8.5f);
                const bool treeInShadow = offroad::renderer::isSphereInFrustum(shadowFrustum, treeCullCenter, 11.0f);
                std::uint32_t fadeFlags = 0u;
                if (pose.fade_alpha < 0.999f) {
                    const std::uint32_t fadeByte = static_cast<std::uint32_t>(
                        std::clamp(std::lround(pose.fade_alpha * 255.0f), 0L, 255L)
                    );
                    fadeFlags = 0x40u | (fadeByte << 24u);
                }
                const bool skipTreeShadow = (pose.fade_alpha < 0.45f);
                const auto* fracturedPieces = treeFractureSystem.treePieces(ti);
                if (fracturedPieces != nullptr && ti < treeFractureSlots.size() &&
                    frameIdx < treeFractureSlots[ti].vertex_buffers.size() &&
                    frameIdx < treeFractureSlots[ti].index_buffers.size()) {
                    const auto& slot = treeFractureSlots[ti];
                    for (const auto& piece : *fracturedPieces) {
                        const auto modelMatrix = offroad::world::TreeFractureSystem::composePieceMatrix(
                            piece,
                            pose.sink_offset_m
                        );
                        const auto lightMvp = offroad::renderer::mulMat4(lightViewProj, modelMatrix);
                        for (const auto& sd : piece.subdraws) {
                            if (sd.index_count == 0 || sd.template_prim_index >= uploadedPrimitives.size()) {
                                continue;
                            }
                            const auto& tpl = uploadedPrimitives[sd.template_prim_index];
                            offroad::renderer::StaticMeshDrawCommand cmd;
                            cmd.vertex_buffer = slot.vertex_buffers[frameIdx].handle();
                            cmd.index_buffer = slot.index_buffers[frameIdx].handle();
                            cmd.index_count = sd.index_count;
                            cmd.first_index = sd.index_offset;
                            cmd.pipeline = (fadeFlags != 0u)
                                ? (sd.double_sided ? meshVariants.prop_fade_ds->handle() : meshVariants.prop_fade->handle())
                                : (sd.double_sided ? meshVariants.prop_opaque_ds->handle() : meshVariants.prop_opaque->handle());
                            std::memcpy(cmd.push_constants.model, modelMatrix.data(), sizeof(cmd.push_constants.model));
                            std::memcpy(cmd.push_constants.base_color, sd.base_color.data(), sizeof(cmd.push_constants.base_color));
                            cmd.push_constants.flags[0] = sd.double_sided ? 1u : 0u;
                            cmd.push_constants.flags[1] = 0u;
                            cmd.push_constants.flags[2] = sd.double_sided ? 9u : 8u;
                            cmd.push_constants.flags[3] = tpl.wheel_axis_mode | tpl.pbr_flags | fadeFlags;
                            cmd.push_constants.emissive_color[3] = 0.0f;
                            cmd.material_descriptor_set = tpl.material_descriptor_set;
                            std::memcpy(cmd.shadow_push_constants.light_mvp, lightMvp.data(), sizeof(cmd.shadow_push_constants.light_mvp));
                            cmd.shadow_pipeline = sd.double_sided
                                ? doubleSidedShadowPipeline->handle()
                                : shadowPipeline->handle();
                            cmd.skip_shadow = skipTreeShadow || !treeInShadow;
                            cmd.skip_main = !treeInMain;
                            drawCommands.push_back(cmd);
                        }
                    }
                    continue;
                }
                auto emitTreePrim = [&](const UploadedPrimitive& prim, std::uint32_t treeRoleFlag) {
                    const auto modelMatrix = offroad::renderer::mulMat4(pose.model_matrix, prim.model_matrix);
                    const auto lightMvp = offroad::renderer::mulMat4(lightViewProj, modelMatrix);
                    offroad::renderer::StaticMeshDrawCommand cmd;
                    cmd.vertex_buffer = prim.vertex_buffer.handle();
                    cmd.index_buffer = prim.index_buffer.handle();
                    cmd.index_count = prim.index_count;
                    cmd.pipeline = (fadeFlags != 0u)
                        ? (prim.double_sided ? meshVariants.prop_fade_ds->handle() : meshVariants.prop_fade->handle())
                        : (prim.double_sided ? meshVariants.prop_opaque_ds->handle() : meshVariants.prop_opaque->handle());
                    std::memcpy(cmd.push_constants.model, modelMatrix.data(), sizeof(cmd.push_constants.model));
                    std::memcpy(cmd.push_constants.base_color, prim.base_color.data(), sizeof(cmd.push_constants.base_color));
                    cmd.push_constants.flags[0] = prim.double_sided ? 1u : 0u;
                    cmd.push_constants.flags[1] = 0u;
                    cmd.push_constants.flags[2] = treeRoleFlag;
                    cmd.push_constants.flags[3] = prim.wheel_axis_mode | prim.pbr_flags | fadeFlags;
                    cmd.push_constants.emissive_color[3] = 0.0f;
                    cmd.material_descriptor_set = prim.material_descriptor_set;
                    std::memcpy(cmd.shadow_push_constants.light_mvp, lightMvp.data(), sizeof(cmd.shadow_push_constants.light_mvp));
                    cmd.shadow_pipeline = prim.double_sided
                        ? doubleSidedShadowPipeline->handle()
                        : shadowPipeline->handle();
                    cmd.skip_shadow = skipTreeShadow || !treeInShadow;
                    cmd.skip_main = !treeInMain;
                    drawCommands.push_back(cmd);
                };
                if (ti < proceduralTreeRenderables.size()) {
                    const auto& tr = proceduralTreeRenderables[ti];
                    const bool isStanding =
                        (pose.state == offroad::physics::DestructibleTreeState::Standing ||
                         pose.state == offroad::physics::DestructibleTreeState::Bending);
                    emitTreePrim(uploadedPrimitives[tr.bark_prim_idx], isStanding ? 6u : 8u);
                    emitTreePrim(uploadedPrimitives[tr.foliage_prim_idx], isStanding ? 7u : 9u);
                } else {
                    for (const auto& prim : uploadedPrimitives) {
                        if (!prim.is_tree_template) {
                            continue;
                        }
                        emitTreePrim(prim, prim.double_sided ? 9u : 8u);
                    }
                }
            }
        }
        if (fallingLeafIndexCount > 0u && frameIdx < fallingLeavesVbs.size() && fallingLeavesStaticIb.has_value()) {
            static constexpr std::array<float, 16> kLeafIdentity{
                1.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f
            };
            const auto lightMvp = offroad::renderer::mulMat4(lightViewProj, kLeafIdentity);
            offroad::renderer::StaticMeshDrawCommand cmd;
            cmd.vertex_buffer = fallingLeavesVbs[frameIdx].handle();
            cmd.index_buffer = fallingLeavesStaticIb->handle();
            cmd.index_count = fallingLeafIndexCount;
            cmd.pipeline = meshVariants.prop_opaque_ds->handle();
            std::memcpy(cmd.push_constants.model, kLeafIdentity.data(), sizeof(cmd.push_constants.model));
            cmd.push_constants.base_color[0] = 1.0f;
            cmd.push_constants.base_color[1] = 1.0f;
            cmd.push_constants.base_color[2] = 1.0f;
            cmd.push_constants.base_color[3] = 1.0f;
            cmd.push_constants.flags[0] = 1u;
            cmd.push_constants.flags[1] = 0u;
            cmd.push_constants.flags[2] = 9u;
            cmd.push_constants.flags[3] = 0u;
            cmd.push_constants.emissive_color[3] = 0.0f;
            cmd.material_descriptor_set = materialBundle.default_set;
            std::memcpy(cmd.shadow_push_constants.light_mvp, lightMvp.data(), sizeof(cmd.shadow_push_constants.light_mvp));
            cmd.shadow_pipeline = doubleSidedShadowPipeline->handle();
            cmd.skip_shadow = false;
            cmd.skip_cubemap = true;
            drawCommands.push_back(cmd);
        }

        if (dirtClodPrimitives.size() == offroad::world::DirtClodSystem::kMeshVariantCount) {
            const auto camPos = camera.position();
            constexpr float kMaxClodViewDistSq = 85.0f * 85.0f;

            auto isClodVisible = [&](const std::array<float, 3>& p, float boundR) noexcept -> bool {
                const float dx = p[0] - camPos[0];
                const float dy = p[1] - camPos[1];
                const float dz = p[2] - camPos[2];
                if (dx * dx + dy * dy + dz * dz > kMaxClodViewDistSq) {
                    return false;
                }
                const float cx = viewProj[0] * p[0] + viewProj[4] * p[1] + viewProj[8]  * p[2] + viewProj[12];
                const float cy = viewProj[1] * p[0] + viewProj[5] * p[1] + viewProj[9]  * p[2] + viewProj[13];
                const float cw = viewProj[3] * p[0] + viewProj[7] * p[1] + viewProj[11] * p[2] + viewProj[15];
                if (cw <= -boundR * 2.0f) {
                    return false;
                }
                const float limit = std::max(0.5f, cw) + boundR * 2.5f + 0.5f;
                return std::abs(cx) <= limit && std::abs(cy) <= limit;
            };

            auto buildTrs = [](
                const std::array<float, 3>& p,
                const std::array<float, 3>& rot,
                const std::array<float, 3>& s
            ) noexcept -> std::array<float, 16> {
                const float cx = std::cos(rot[0]);
                const float sx = std::sin(rot[0]);
                const float cy = std::cos(rot[1]);
                const float sy = std::sin(rot[1]);
                const float cz = std::cos(rot[2]);
                const float sz = std::sin(rot[2]);
                // R = Ry * Rx * Rz (column-major) * S
                const float m00 = (cy * cz + sy * sx * sz) * s[0];
                const float m10 = (cx * sz) * s[0];
                const float m20 = (-sy * cz + cy * sx * sz) * s[0];
                const float m01 = (-cy * sz + sy * sx * cz) * s[1];
                const float m11 = (cx * cz) * s[1];
                const float m21 = (sy * sz + cy * sx * cz) * s[1];
                const float m02 = (sy * cx) * s[2];
                const float m12 = (-sx) * s[2];
                const float m22 = (cy * cx) * s[2];
                return {
                    m00, m10, m20, 0.0f,
                    m01, m11, m21, 0.0f,
                    m02, m12, m22, 0.0f,
                    p[0], p[1], p[2], 1.0f
                };
            };

            auto buildAlignedTrs = [](
                const std::array<float, 3>& p,
                const std::array<float, 3>& upN,
                float yaw,
                const std::array<float, 3>& s
            ) noexcept -> std::array<float, 16> {
                const float refX = (std::abs(upN[2]) < 0.9f) ? 0.0f : 1.0f;
                const float refZ = (std::abs(upN[2]) < 0.9f) ? 1.0f : 0.0f;
                // tangent X = normalize(cross(ref, upN))
                float tx = 0.0f * upN[2] - refZ * upN[1];
                float ty = refZ * upN[0] - refX * upN[2];
                float tz = refX * upN[1] - 0.0f * upN[0];
                const float tLen = std::sqrt(tx * tx + ty * ty + tz * tz);
                if (tLen > 1.0e-6f) {
                    tx /= tLen; ty /= tLen; tz /= tLen;
                } else {
                    tx = 1.0f; ty = 0.0f; tz = 0.0f;
                }
                // bitangent Z = cross(X, upN)
                const float bx = ty * upN[2] - tz * upN[1];
                const float by = tz * upN[0] - tx * upN[2];
                const float bz = tx * upN[1] - ty * upN[0];
                const float cy = std::cos(yaw);
                const float sy = std::sin(yaw);
                // Rotate X and Z around upN by yaw, then scale
                const float ax0 = (tx * cy - bx * sy) * s[0];
                const float ax1 = (ty * cy - by * sy) * s[0];
                const float ax2 = (tz * cy - bz * sy) * s[0];
                const float az0 = (tx * sy + bx * cy) * s[2];
                const float az1 = (ty * sy + by * cy) * s[2];
                const float az2 = (tz * sy + bz * cy) * s[2];
                return {
                    ax0, ax1, ax2, 0.0f,
                    upN[0] * s[1], upN[1] * s[1], upN[2] * s[1], 0.0f,
                    az0, az1, az2, 0.0f,
                    p[0], p[1], p[2], 1.0f
                };
            };

            auto emitClodDraw = [&](
                std::uint8_t variant,
                const std::array<float, 16>& modelMat,
                const std::array<float, 3>& col,
                float roughness,
                bool skipCubemap = false,
                std::uint32_t extraFlags = 0u,
                float shadowRadius = 0.65f
            ) {
                const std::array<float, 3> clodPos{modelMat[12], modelMat[13], modelMat[14]};
                const bool inMain = offroad::renderer::isSphereInFrustum(mainFrustum, clodPos, shadowRadius);
                const bool inShadow = offroad::renderer::isSphereInFrustum(shadowFrustum, clodPos, shadowRadius + 0.5f);
                if (!inMain && !inShadow && skipCubemap) {
                    return;
                }
                const auto& meshPrim = dirtClodPrimitives[variant % offroad::world::DirtClodSystem::kMeshVariantCount];
                const auto lightMvp = offroad::renderer::mulMat4(lightViewProj, modelMat);
                offroad::renderer::StaticMeshDrawCommand cmd;
                cmd.vertex_buffer = meshPrim.vertex_buffer.handle();
                cmd.index_buffer = meshPrim.index_buffer.handle();
                cmd.index_count = meshPrim.index_count;
                cmd.pipeline = meshVariants.prop_opaque->handle();
                cmd.shadow_pipeline = shadowPipeline->handle();
                cmd.skip_cubemap = skipCubemap;
                cmd.skip_main = !inMain;
                cmd.skip_shadow = !inShadow;
                std::memcpy(cmd.push_constants.model, modelMat.data(), sizeof(cmd.push_constants.model));
                cmd.push_constants.base_color[0] = col[0];
                cmd.push_constants.base_color[1] = col[1];
                cmd.push_constants.base_color[2] = col[2];
                cmd.push_constants.base_color[3] = roughness;
                cmd.push_constants.flags[2] = 5u;
                cmd.push_constants.flags[3] = extraFlags;
                std::memcpy(cmd.shadow_push_constants.light_mvp, lightMvp.data(), sizeof(cmd.shadow_push_constants.light_mvp));
                drawCommands.push_back(cmd);
            };

            for (const auto& clod : dirtClodSystem.clods()) {
                if (clod.shattered || !isClodVisible(clod.pos, clod.radius_m * 1.8f)) {
                    continue;
                }
                emitClodDraw(
                    clod.mesh_variant,
                    buildAlignedTrs(clod.pos, clod.up_normal, clod.rotation_rad[1], clod.scale),
                    clod.color,
                    clod.roughness
                );
            }

            if (dirtClodSystem.activeFragmentCount() > 0) {
                for (const auto& frag : dirtClodSystem.fragments()) {
                    if (!frag.active || frag.current_scale_factor <= 0.01f) {
                        continue;
                    }
                    const std::array<float, 3> s{
                        frag.base_scale[0] * frag.current_scale_factor,
                        frag.base_scale[1] * frag.current_scale_factor,
                        frag.base_scale[2] * frag.current_scale_factor
                    };
                    if (!isClodVisible(frag.pos, 0.12f)) {
                        continue;
                    }
                    emitClodDraw(
                        frag.mesh_variant,
                        buildTrs(frag.pos, frag.rotation_rad, s),
                        frag.color,
                        frag.roughness,
                        true,
                        1u
                    );
                }
            }

            if (lagoonIceSystem.activeChunkCount() > 0 && !iceSlabPrimitives.empty()) {
                const auto& slabPrim = iceSlabPrimitives[0];
                for (const auto& chunk : lagoonIceSystem.chunks()) {
                    if (!chunk.active || chunk.current_scale_factor <= 0.01f) {
                        continue;
                    }
                    const std::array<float, 3> s{
                        chunk.base_scale[0] * chunk.current_scale_factor,
                        chunk.base_scale[1] * chunk.current_scale_factor,
                        chunk.base_scale[2] * chunk.current_scale_factor
                    };
                    if (!isClodVisible(chunk.pos, 0.50f)) {
                        continue;
                    }
                    const auto slabMat = buildTrs(chunk.pos, chunk.rotation_rad, s);
                    const auto lightMvp = offroad::renderer::mulMat4(lightViewProj, slabMat);
                    offroad::renderer::StaticMeshDrawCommand cmd;
                    cmd.vertex_buffer = slabPrim.vertex_buffer.handle();
                    cmd.index_buffer = slabPrim.index_buffer.handle();
                    cmd.index_count = slabPrim.index_count;
                    cmd.pipeline = meshVariants.prop_opaque->handle();
                    cmd.shadow_pipeline = shadowPipeline->handle();
                    cmd.skip_cubemap = true;
                    cmd.skip_main = !offroad::renderer::isSphereInFrustum(mainFrustum, chunk.pos, 0.75f);
                    cmd.skip_shadow = !offroad::renderer::isSphereInFrustum(shadowFrustum, chunk.pos, 1.0f);
                    std::memcpy(cmd.push_constants.model, slabMat.data(), sizeof(cmd.push_constants.model));
                    cmd.push_constants.base_color[0] = 0.80f;
                    cmd.push_constants.base_color[1] = 0.88f;
                    cmd.push_constants.base_color[2] = 0.94f;
                    cmd.push_constants.base_color[3] = 0.22f;
                    cmd.push_constants.flags[2] = 5u;
                    cmd.push_constants.flags[3] = 1u;
                    std::memcpy(cmd.shadow_push_constants.light_mvp, lightMvp.data(), sizeof(cmd.shadow_push_constants.light_mvp));
                    drawCommands.push_back(cmd);
                }
            }
        }

        // Group opaque environment draws with terrain FIRST (maximizing Early-Z occlusion
        // in both MainEnv and EnvCube), then by (pipeline, material, VB, IB) to eliminate
        // tree bark/foliage pipeline ping-pong and redundant clod VB/IB binds.
        std::stable_sort(
            drawCommands.begin(),
            drawCommands.end(),
            [](const offroad::renderer::StaticMeshDrawCommand& a,
               const offroad::renderer::StaticMeshDrawCommand& b) noexcept {
                const bool aTerrain = (a.push_constants.flags[1] != 0u);
                const bool bTerrain = (b.push_constants.flags[1] != 0u);
                if (aTerrain != bTerrain) return aTerrain && !bTerrain;
                if (a.pipeline != b.pipeline) return a.pipeline < b.pipeline;
                if (a.material_descriptor_set != b.material_descriptor_set) {
                    return a.material_descriptor_set < b.material_descriptor_set;
                }
                if (a.vertex_buffer != b.vertex_buffer) return a.vertex_buffer < b.vertex_buffer;
                return a.index_buffer < b.index_buffer;
            }
        );
        // Group vehicle draws by (glass-after-opaque, pipeline, material, VB, IB)
        std::stable_sort(
            vehicleDrawCommands.begin(),
            vehicleDrawCommands.end(),
            [](const offroad::renderer::StaticMeshDrawCommand& a,
               const offroad::renderer::StaticMeshDrawCommand& b) noexcept {
                const bool aGlass = (a.push_constants.flags[2] == 2u);
                const bool bGlass = (b.push_constants.flags[2] == 2u);
                if (aGlass != bGlass) return !aGlass && bGlass;
                if (a.pipeline != b.pipeline) return a.pipeline < b.pipeline;
                if (a.material_descriptor_set != b.material_descriptor_set) {
                    return a.material_descriptor_set < b.material_descriptor_set;
                }
                if (a.vertex_buffer != b.vertex_buffer) return a.vertex_buffer < b.vertex_buffer;
                return a.index_buffer < b.index_buffer;
            }
        );

        const offroad::renderer::StaticMeshDrawBatch drawBatch{
            meshPipeline->handle(),
            meshPipeline->layout(),
            drawCommands,
            sceneDescriptorSets[frameIdx],
            materialBundle.default_set
        };

        const offroad::renderer::StaticMeshDrawBatch vehicleDrawBatch{
            meshPipeline->handle(),
            meshPipeline->layout(),
            vehicleDrawCommands,
            sceneDescriptorSets[frameIdx],
            materialBundle.default_set
        };

        const offroad::renderer::SsrSceneCopyData ssrCopyData{
            ssrTargets.color_image,
            ssrTargets.depth_image,
            ssrTargets.extent,
            &vehicleDrawBatch
        };

        const offroad::renderer::ShadowPassData shadowPassData{
            shadowMap->image(),
            shadowMap->imageView(),
            shadowMap->extent(),
            shadowPipeline->handle(),
            shadowPipeline->layout()
        };

        if (!loggedInitialVehicleDraws && activeVehicle()) {
            loggedInitialVehicleDraws = true;
            const auto* vHier = activeVehicle();
            const auto& slotPrims = activeSlot().primitives;
            std::cout << "Initial Vehicle Draw Commands (pipeline="
                      << reinterpret_cast<std::uintptr_t>(drawBatch.pipeline) << "):\n";
            std::size_t drawOrdinal = 0;
            std::size_t currentNode = std::numeric_limits<std::size_t>::max();
            std::size_t primInNode = 0;
            std::size_t vehCmdIdx = 0;
            for (std::size_t i = 0; i < slotPrims.size(); ++i) {
                const auto& prim = slotPrims[i];
                if (!prim.vehicle_node_index.has_value()) {
                    continue;
                }
                if (vehCmdIdx >= vehicleDrawCommands.size()) {
                    break;
                }
                const std::size_t ni = *prim.vehicle_node_index;
                if (ni != currentNode) {
                    currentNode = ni;
                    primInNode = 0;
                } else {
                    ++primInNode;
                }
                const auto& cmd = vehicleDrawCommands[vehCmdIdx++];
                const auto& model = vHier->nodeWorldMatrix(ni);
                const std::string& nodeName = (ni < vHier->asset().nodes.size())
                    ? vHier->asset().nodes[ni].name
                    : std::string("<invalid>");
                std::cout << "  [" << drawOrdinal++ << "] node='" << nodeName
                          << "' ni=" << ni
                          << " pi=" << primInNode
                          << " vb=0x" << std::hex << reinterpret_cast<std::uintptr_t>(cmd.vertex_buffer)
                          << " (" << std::dec << prim.vertex_buffer.size() << "B, h=0x"
                          << std::hex << prim.vertex_hash << ", mem=["
                          << formatMemoryPropertyFlags(prim.vertex_buffer.memoryProperties()) << "])"
                          << " ib=0x" << reinterpret_cast<std::uintptr_t>(cmd.index_buffer)
                          << " (" << std::dec << prim.index_buffer.size() << "B, h=0x"
                          << std::hex << prim.index_hash << ", mem=["
                          << formatMemoryPropertyFlags(prim.index_buffer.memoryProperties()) << "])"
                          << std::dec
                          << " mode=" << (prim.host_visible_direct
                                            ? "host_visible_direct"
                                            : (prim.batched_device_local
                                                   ? "device_local_batched"
                                                   : "device_local_staging"))
                          << " idx=" << cmd.index_count
                          << " color=[" << cmd.push_constants.base_color[0] << ","
                          << cmd.push_constants.base_color[1] << ","
                          << cmd.push_constants.base_color[2] << ","
                          << cmd.push_constants.base_color[3] << "]"
                          << " modelT=[" << model[12] << "," << model[13] << "," << model[14] << "]\n";
            }
        }

        if (benchmarkRunner.has_value()) {
            const auto curHudExtent = swapchain->extent();
            const std::size_t curBenchPhase = benchAction
                ? benchAction->phase_index
                : std::numeric_limits<std::size_t>::max();
            const bool benchIntervalElapsed = (now - lastDiagRefreshTime) >= kDiagRefreshInterval;
            if (curBenchPhase != lastBenchOverlayPhase ||
                fpsCounter.hasSample() != lastOverlayHasSample ||
                (fpsCounter.hasSample() && fpsCounter.fps() != lastOverlayFps) ||
                curHudExtent.width != lastHudViewportW ||
                curHudExtent.height != lastHudViewportH ||
                benchIntervalElapsed) {
                rebuildBenchmarkOverlayVertices(
                    benchAction ? &*benchAction : nullptr,
                    fpsCounter.hasSample(),
                    fpsCounter.fps()
                );
                lastDiagRefreshTime = now;
            }
        } else {
            const bool physicsPaused = physicsWorld ? physicsWorld->isPaused() : true;
            const bool placementModeActive = physicsWorld ? physicsWorld->isPlacementModeActive() : false;
            const bool diagIntervalElapsed = showSuspensionDiagnostics &&
                ((now - lastDiagRefreshTime) >= kDiagRefreshInterval);
            int curHudGear = 0;
            std::uint32_t curHudSpeedKmh = 0;
            bool curHudParkingBrake = false;
            bool curHudLowRange = false;
            bool curHudFourWheelDrive = false;
            bool curHudDiffLocks = false;
            if (physicsWorld) {
                curHudParkingBrake = physicsWorld->handBrakeInput() >= 0.5f;
                curHudLowRange = physicsWorld->isLowRange();
                curHudFourWheelDrive = physicsWorld->isFourWheelDrive();
                curHudDiffLocks = physicsWorld->isDiffLocksEnabled();
                const auto& vtHud = cachedTelemetry;
                if (vtHud.valid) {
                    curHudGear = vtHud.current_gear;
                    curHudSpeedKmh = offroad::renderer::speedMpsToKmhRounded(vtHud.chassis_speed_mps);
                }
            }
            const auto curHudExtent = swapchain->extent();
            const long curHudTempTenths = std::lround(windSystem.state().air_temperature_c * 10.0f);
            const auto& curHudPrecip = precipitationSystem.diagnostics();
            const int curHudPrecipKindTag = (curHudPrecip.intensity <= 1.0e-4f) ? 0
                : (curHudPrecip.mode == offroad::world::PrecipitationMode::Hail || curHudPrecip.hail_weight >= 0.5f) ? 4
                : (curHudPrecip.rain_weight > 0.15f && curHudPrecip.snow_weight > 0.15f) ? 2
                : (curHudPrecip.snow_weight >= curHudPrecip.rain_weight) ? 3
                : 1;
            const bool hudChanged =
                curHudGear != lastHudGear ||
                curHudSpeedKmh != lastHudSpeedKmh ||
                curHudParkingBrake != lastHudParkingBrake ||
                curHudLowRange != lastHudLowRange ||
                curHudFourWheelDrive != lastHudFourWheelDrive ||
                curHudDiffLocks != lastHudDiffLocks ||
                curHudTempTenths != lastHudTempTenths ||
                curHudPrecip.mode != lastHudPrecipMode ||
                curHudPrecip.intensity_level != lastHudPrecipLevel ||
                curHudPrecipKindTag != lastHudPrecipKindTag ||
                curHudExtent.width != lastHudViewportW ||
                curHudExtent.height != lastHudViewportH;
            if (fpsCounter.hasSample() != lastOverlayHasSample ||
                (fpsCounter.hasSample() && fpsCounter.fps() != lastOverlayFps) ||
                physicsPaused != lastOverlayPaused ||
                showSuspensionDiagnostics != lastOverlayDiag ||
                placementModeActive != lastOverlayPlacement ||
                camera.mode() != lastOverlayCamMode ||
                placementMoved ||
                sceneReset ||
                hudChanged ||
                diagIntervalElapsed) {
                rebuildOverlayVertices(
                    fpsCounter.hasSample(),
                    fpsCounter.fps(),
                    physicsPaused,
                    showSuspensionDiagnostics,
                    placementModeActive
                );
                lastDiagRefreshTime = now;
            }
        }

        const bool skipOverlayUpload =
            (frameIdx < uploadedOverlayRevision.size() &&
             uploadedOverlayRevision[frameIdx] == overlayRevision);
        if (frameIdx < uploadedOverlayRevision.size()) {
            uploadedOverlayRevision[frameIdx] = overlayRevision;
        }
        const offroad::renderer::OverlayDrawData overlayDrawData{
            overlayPipeline->handle(),
            overlayPipeline->layout(),
            overlayVertexBuffers,
            std::span<const offroad::renderer::OverlayVertex>(
                overlayVertices.data(),
                overlayVertexCount
            ),
            skipOverlayUpload
        };

        if (trackMask) {
            const auto newTrackSegments = tireTrackSystem.consumePendingSegments();
            if (!newTrackSegments.empty()) {
                trackMask->enqueueSegments(newTrackSegments);
                if (trackProfileMask) {
                    static int lastLoggedProfId = -1;
                    std::vector<offroad::world::TireTrackSegment> profileSegs = newTrackSegments;
                    for (auto& ps : profileSegs) {
                        ps.compaction_intensity = static_cast<float>(ps.tread_profile_id) / 255.0f;
                        ps.slip_intensity = std::clamp(ps.base_wheel_width_m, 0.05f, 1.0f);
                    }
                    if (!profileSegs.empty() && static_cast<int>(profileSegs[0].tread_profile_id) != lastLoggedProfId) {
                        lastLoggedProfId = static_cast<int>(profileSegs[0].tread_profile_id);
                        std::cout << "TrackProfile stamp: id=" << lastLoggedProfId
                                  << " enc=" << profileSegs[0].compaction_intensity
                                  << " width=" << profileSegs[0].slip_intensity << "m\n";
                    }
                    trackProfileMask->enqueueSegments(profileSegs);
                }
                if (grassDeformMask) {
                    grassDeformMask->enqueueWheelSegments(newTrackSegments);
                }
            }
        }
        if (grassDeformMask && physicsWorld && physicsWorld->hasChassisBody()) {
            const auto m = physicsWorld->interpolatedChassisWorldMatrix();
            const auto vel = physicsWorld->chassisLinearVelocity();
            const float speed = std::sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
            offroad::renderer::GrassBodyDeformInput bodyIn{};
            bodyIn.chassis_center_xz = {m[12], m[14]};
            bodyIn.chassis_forward_xz = {-m[8], -m[10]};
            bodyIn.chassis_right_xz = {m[0], m[2]};
            bodyIn.chassis_half_extents = chassisBodyHalfExtentsXZ;
            bodyIn.vehicle_speed_mps = speed;
            bodyIn.delta_seconds = deltaSeconds;
            bodyIn.paused = physicsWorld->isPaused();
            bodyIn.valid = true;
            grassDeformMask->setBodyDeformInput(bodyIn);

            const VkImageView nextBodyView = grassDeformMask->nextBodyImageView();
            if (frameIdx >= lastBoundGrassBodyViews.size() || lastBoundGrassBodyViews[frameIdx] != nextBodyView) {
                VkDescriptorImageInfo bodyImgInfo{
                    grassDeformMask->bodySampler(),
                    nextBodyView,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                };
                VkWriteDescriptorSet bodyWrite{
                    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                    sceneDescriptorSets[frameIdx], 4, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bodyImgInfo, nullptr, nullptr
                };
                vkUpdateDescriptorSets(logicalDevice->handle(), 1, &bodyWrite, 0, nullptr);
                if (frameIdx < lastBoundGrassBodyViews.size()) {
                    lastBoundGrassBodyViews[frameIdx] = nextBodyView;
                }
            }
        }

        static thread_local std::vector<std::pair<float, std::size_t>> smokeSortScratch;
        static thread_local std::vector<offroad::renderer::SmokeVertex> smokeVertices;
        constexpr std::size_t kTotalBillboardSlots =
            offroad::world::ExhaustSmokeSystem::kMaxParticles +
            offroad::world::TireMudSystem::kMaxDustClouds +
            offroad::world::DirtClodSystem::kMaxSnowPlumes;
        if (smokeSortScratch.capacity() < kTotalBillboardSlots) {
            smokeSortScratch.reserve(kTotalBillboardSlots);
        }
        if (smokeVertices.capacity() < offroad::renderer::VulkanSmokePipeline::kMaxSmokeVertices) {
            smokeVertices.reserve(offroad::renderer::VulkanSmokePipeline::kMaxSmokeVertices);
        }
        offroad::renderer::buildSortedSmokeBillboardVertices(
            exhaustSmokeSystem.particles(),
            tireMudSystem.dustClouds(),
            dirtClodSystem.snowPlumes(),
            camera.position(),
            smokeSortScratch,
            smokeVertices
        );
        offroad::renderer::SmokePushConstants smokePc{};
        std::copy(viewProj.begin(), viewProj.end(), smokePc.view_proj);
        smokePc.camera_right[0] = view[0];
        smokePc.camera_right[1] = view[4];
        smokePc.camera_right[2] = view[8];
        smokePc.camera_up[0] = view[1];
        smokePc.camera_up[1] = view[5];
        smokePc.camera_up[2] = view[9];

        const offroad::renderer::SmokeDrawData smokeDrawData{
            smokePipeline->handle(),
            smokePipeline->layout(),
            smokeVertexBuffers,
            smokeVertices,
            smokePc
        };

        static thread_local std::vector<offroad::renderer::MudVertex> mudVertices;
        if (mudVertices.capacity() < offroad::renderer::VulkanMudPipeline::kMaxMudVertices) {
            mudVertices.reserve(offroad::renderer::VulkanMudPipeline::kMaxMudVertices);
        }
        offroad::renderer::buildMudClodVertices(tireMudSystem.particles(), mudVertices);
        offroad::renderer::MudPushConstants mudPc{};
        std::copy(viewProj.begin(), viewProj.end(), mudPc.view_proj);
        std::copy(std::begin(smokePc.camera_right), std::end(smokePc.camera_right), std::begin(mudPc.camera_right));
        std::copy(std::begin(smokePc.camera_up), std::end(smokePc.camera_up), std::begin(mudPc.camera_up));
        mudPc.sun_dir[0] = sunDir[0];
        mudPc.sun_dir[1] = sunDir[1];
        mudPc.sun_dir[2] = sunDir[2];
        const offroad::renderer::MudDrawData mudDrawData{
            mudPipeline->handle(),
            mudPipeline->layout(),
            mudVertexBuffers,
            mudVertices,
            mudPc
        };

        static thread_local std::vector<offroad::renderer::PrecipitationVertex> precipVertices;
        if (precipVertices.capacity() < offroad::renderer::VulkanPrecipitationPipeline::kMaxPrecipitationVertices) {
            precipVertices.reserve(offroad::renderer::VulkanPrecipitationPipeline::kMaxPrecipitationVertices);
        }
        offroad::renderer::buildPrecipitationBillboardVertices(
            precipitationSystem.particles(),
            precipVertices
        );
        offroad::renderer::PrecipitationPushConstants precipPc{};
        std::copy(viewProj.begin(), viewProj.end(), precipPc.view_proj);
        const auto precipCamPos = camera.position();
        precipPc.camera_pos[0] = precipCamPos[0];
        precipPc.camera_pos[1] = precipCamPos[1];
        precipPc.camera_pos[2] = precipCamPos[2];
        precipPc.camera_pos[3] = 1.0f;
        std::copy(std::begin(smokePc.camera_right), std::end(smokePc.camera_right), std::begin(precipPc.camera_right));
        std::copy(std::begin(smokePc.camera_up), std::end(smokePc.camera_up), std::begin(precipPc.camera_up));
        const offroad::renderer::PrecipitationDrawData precipDrawData{
            precipitationPipeline->handle(),
            precipitationPipeline->layout(),
            precipitationVertexBuffers,
            precipVertices,
            precipPc
        };

        offroad::renderer::GrassDrawData grassDrawData{};
        if (grassPipeline && grassVertexBuffer && grassIndexBuffer && grassInstanceBuffer &&
            !grassField.instances.empty()) {
            const auto camPos = camera.position();
            offroad::world::cullAndSelectGrassChunks(
                grassField,
                grassTuftMesh,
                viewProj,
                camPos,
                grassChunkDraws,
                grassCullStats
            );
            grassDrawData.pipeline = grassPipeline->handle();
            grassDrawData.pipeline_layout = grassPipeline->layout();
            grassDrawData.descriptor_set = sceneDescriptorSets[frameIdx];
            grassDrawData.vertex_buffer = grassVertexBuffer->handle();
            grassDrawData.index_buffer = grassIndexBuffer->handle();
            grassDrawData.instance_buffer = grassInstanceBuffer->handle();
            grassDrawData.archetype_lods = grassTuftMesh.archetype_lods;
            grassDrawData.chunk_draws = grassChunkDraws;
            grassDrawData.push_constants.camera_pos[0] = camPos[0];
            grassDrawData.push_constants.camera_pos[1] = camPos[1];
            grassDrawData.push_constants.camera_pos[2] = camPos[2];
            grassDrawData.push_constants.camera_pos[3] = grassField.config.lod2_max_dist_m;
            const auto& ws = windSystem.state();
            grassDrawData.push_constants.wind_vel_time[0] = ws.plant_velocity_xz[0];
            grassDrawData.push_constants.wind_vel_time[1] = ws.plant_velocity_xz[1];
            grassDrawData.push_constants.wind_vel_time[2] = ws.accumulated_time_sec;
            grassDrawData.push_constants.wind_vel_time[3] = ws.turbulence;
            grassDrawData.push_constants.wind_params[0] = ws.base_speed_mps;
            grassDrawData.push_constants.wind_params[1] = ws.gust_strength_mps;
            grassDrawData.push_constants.wind_params[2] = std::clamp((1.0f - ws.air_temperature_c) / 9.0f, 0.0f, 1.0f);
        }

        offroad::renderer::WaterDrawData waterDrawData{};
        if (waterLagoonConfig.enabled && waterSim && waterPipeline && waterVertexBuffer && waterIndexBuffer && waterIndexCount > 0) {
            const bool simPaused = !physicsWorld || physicsWorld->isPaused();
            if (!simPaused) {
                waterVisualTimeSec += static_cast<double>(std::clamp(deltaSeconds, 0.0f, 0.10f));
            }
            offroad::renderer::WaterSimInput waterIn{};
            if (physicsWorld) {
                const auto& wsSample = cachedWaterSample;
                waterIn.valid = wsSample.valid;
                if (wsSample.valid) {
                    const auto interpChassis = physicsWorld->interpolatedChassisPosition();
                    waterIn.chassis_center_xz = {interpChassis[0], interpChassis[2]};
                    bool anyWheelOnIce = false;
                    bool allWheelsOnIce = true;
                    for (std::size_t wi = 0; wi < 4; ++wi) {
                        const bool onIce = physicsWorld->isWheelOnIce(wi);
                        anyWheelOnIce = anyWheelOnIce || onIce;
                        allWheelsOnIce = allWheelsOnIce && onIce;
                        const auto wMat = physicsWorld->interpolatedWheelWorldMatrix(wi);
                        waterIn.wheels[wi].pos_xz = {wMat[12], wMat[14]};
                        waterIn.wheels[wi].submersion = onIce ? 0.0f : wsSample.wheels[wi].submersion;
                        waterIn.wheels[wi].speed_mps = onIce ? 0.0f : wsSample.wheels[wi].speed_mps;
                    }
                    waterIn.chassis_submersion = allWheelsOnIce ? 0.0f : wsSample.chassis_submersion;
                    waterIn.chassis_speed_mps = allWheelsOnIce ? 0.0f : wsSample.chassis_speed_mps;
                    (void)anyWheelOnIce;
                }
            }
            waterIn.bubble_surface_xz = exhaustSmokeSystem.bubbleSurfaceXZ();
            waterIn.bubble_surface_intensity = exhaustSmokeSystem.bubbleSurfaceIntensity();
            std::array<float, 2> iceBreakXZ{0.0f, 0.0f};
            if (physicsWorld && physicsWorld->consumeIceBreakImpulseXZ(iceBreakXZ)) {
                waterIn.bubble_surface_xz = iceBreakXZ;
                waterIn.bubble_surface_intensity = 1.0f;
            }
            waterSim->setInteractionInput(waterIn);

            const VkImageView nextWaveView = waterSim->previewNextWaveImageView(deltaSeconds, simPaused);
            VkDescriptorImageInfo waveImgInfo{
                waterSim->waveSampler(),
                nextWaveView,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            std::array<VkWriteDescriptorSet, 7> waveWrites{};
            std::uint32_t waveWriteCount = 0u;
            if (frameIdx >= lastBoundWaterWaveViews.size() || lastBoundWaterWaveViews[frameIdx] != nextWaveView) {
                waveWrites[waveWriteCount++] = VkWriteDescriptorSet{
                    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                    waterDescriptorSets[frameIdx], 2, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &waveImgInfo, nullptr, nullptr
                };
                if (frameIdx < lastBoundWaterWaveViews.size()) {
                    lastBoundWaterWaveViews[frameIdx] = nextWaveView;
                }
            }
            for (std::uint32_t f = 0; f < 6u; ++f) {
                const std::size_t cwIdx = static_cast<std::size_t>(frameIdx) * 6u + f;
                if (cwIdx < envCubemapWaterDescriptorSets.size() &&
                    envCubemapWaterDescriptorSets[cwIdx] != VK_NULL_HANDLE &&
                    (cwIdx >= lastBoundCubemapWaterWaveViews.size() ||
                     lastBoundCubemapWaterWaveViews[cwIdx] != nextWaveView)) {
                    waveWrites[waveWriteCount++] = VkWriteDescriptorSet{
                        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                        envCubemapWaterDescriptorSets[cwIdx], 2, 0, 1,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &waveImgInfo, nullptr, nullptr
                    };
                    if (cwIdx < lastBoundCubemapWaterWaveViews.size()) {
                        lastBoundCubemapWaterWaveViews[cwIdx] = nextWaveView;
                    }
                }
            }
            if (waveWriteCount > 0u) {
                vkUpdateDescriptorSets(logicalDevice->handle(), waveWriteCount, waveWrites.data(), 0, nullptr);
            }

            waterDrawData.pipeline = waterPipeline->handle();
            waterDrawData.pipeline_layout = waterPipeline->layout();
            waterDrawData.descriptor_set = waterDescriptorSets[frameIdx];
            waterDrawData.vertex_buffer = waterVertexBuffer->handle();
            waterDrawData.index_buffer = waterIndexBuffer->handle();
            waterDrawData.index_count = waterIndexCount;
            waterDrawData.sim_delta_seconds = deltaSeconds;
            waterDrawData.sim_paused = simPaused;
            waterDrawData.push_constants.water_params[0] = waterLagoonConfig.water_level_y;
            waterDrawData.push_constants.water_params[1] = waterLagoonConfig.world_min_x;
            waterDrawData.push_constants.water_params[2] = waterLagoonConfig.world_min_z;
            waterDrawData.push_constants.water_params[3] = 1.0f / std::max(1.0e-3f, waterLagoonConfig.world_size_x);
            if (frameIdx < waterBubbleUniformBuffers.size()) {
                offroad::renderer::WaterBubbleRingUniforms ringUbo{};
                const auto& popEvents = exhaustSmokeSystem.bubblePopEvents();
                for (std::size_t ri = 0; ri < offroad::renderer::WaterBubbleRingUniforms::kMaxRings && ri < popEvents.size(); ++ri) {
                    ringUbo.rings[ri][0] = popEvents[ri].pos_x;
                    ringUbo.rings[ri][1] = popEvents[ri].pos_z;
                    ringUbo.rings[ri][2] = popEvents[ri].spawn_time_sec;
                    ringUbo.rings[ri][3] = popEvents[ri].bubble_radius_m;
                }
                std::string bUploadErr;
                (void)waterBubbleUniformBuffers[frameIdx].uploadHostDataPersistent(
                    std::span<const std::uint8_t>(
                        reinterpret_cast<const std::uint8_t*>(&ringUbo),
                        sizeof(ringUbo)
                    ),
                    bUploadErr
                );
            }
            waterDrawData.push_constants.domain_and_time[0] = 1.0f / std::max(1.0e-3f, waterLagoonConfig.world_size_z);
            waterDrawData.push_constants.domain_and_time[1] = static_cast<float>(waterVisualTimeSec);
            waterDrawData.push_constants.domain_and_time[2] = 1.0f;
            waterDrawData.push_constants.domain_and_time[3] = exhaustSmokeSystem.bubbleClockSec();
            const auto camPos = camera.position();
            waterDrawData.push_constants.camera_pos[0] = camPos[0];
            waterDrawData.push_constants.camera_pos[1] = camPos[1];
            waterDrawData.push_constants.camera_pos[2] = camPos[2];
            waterDrawData.push_constants.sun_dir[0] = sunDir[0];
            waterDrawData.push_constants.sun_dir[1] = sunDir[1];
            waterDrawData.push_constants.sun_dir[2] = sunDir[2];
            const auto& windSt = windSystem.state();
            waterDrawData.push_constants.wind_params[0] = windSt.direction_xz[0];
            waterDrawData.push_constants.wind_params[1] = windSt.direction_xz[1];
            waterDrawData.push_constants.wind_params[2] = windSt.effective_speed_mps;
            waterDrawData.push_constants.wind_params[3] =
                (vehicleSlots[2].tread_map.uv_repeats_per_m > 0.05f)
                    ? vehicleSlots[2].tread_map.uv_repeats_per_m
                    : (1.0f / std::max(0.25f, vehicleSlots[2].tread_map.circumference_m));
            waterDrawData.push_constants.wind_ripple_offset[0] = windSt.water_ripple_offset_xz[0];
            waterDrawData.push_constants.wind_ripple_offset[1] = windSt.water_ripple_offset_xz[1];
            waterDrawData.push_constants.wind_ripple_offset[2] = snowAccumulationSystem.depthMeters();
            waterDrawData.push_constants.wind_ripple_offset[3] = snowAccumulationSystem.wetness();
        }

        offroad::renderer::EnvCubemapPassData envCubemapPassData{};
        if (envCubemapTargets.color_image != VK_NULL_HANDLE && cubemapMeshPipeline) {
            const std::uint32_t faceCount = envCubemapInitialized ? 1u : 6u;
            const std::uint32_t faceStart = envCubemapInitialized
                ? static_cast<std::uint32_t>(envCubemapFaceCounter % 6u)
                : 0u;
            envCubemapInitialized = true;
            ++envCubemapFaceCounter;

            const std::array<float, 3> probePos{
                shadowTarget[0],
                shadowTarget[1] + envProbeHeightOffset,
                shadowTarget[2]
            };
            constexpr float kPiHalf = 1.57079632679f;
            auto cubeProj = offroad::renderer::perspectiveVulkan(kPiHalf, 1.0f, 0.25f, 320.0f);
            cubeProj[5] = -cubeProj[5]; // Positive Y scale for Vulkan cubemap face orientation (paired with FRONT_BIT cull)
            const float cp00 = cubeProj[0];
            const float cp11 = cubeProj[5];
            const float cp22 = cubeProj[10];
            const float cp23 = cubeProj[11];
            const float cp32 = cubeProj[14];
            std::array<float, 16> cubeInvProj{};
            cubeInvProj[0] = (std::abs(cp00) > 1.0e-6f) ? (1.0f / cp00) : 0.0f;
            cubeInvProj[5] = (std::abs(cp11) > 1.0e-6f) ? (1.0f / cp11) : 0.0f;
            cubeInvProj[11] = (std::abs(cp32) > 1.0e-6f) ? (1.0f / cp32) : 0.0f;
            cubeInvProj[14] = (std::abs(cp23) > 1.0e-6f) ? (1.0f / cp23) : 0.0f;
            cubeInvProj[15] = (std::abs(cp23 * cp32) > 1.0e-6f) ? (-cp22 / (cp23 * cp32)) : 0.0f;

            constexpr std::array<std::array<float, 3>, 6> kCubeDirs{{
                { 1.0f,  0.0f,  0.0f}, // +X
                {-1.0f,  0.0f,  0.0f}, // -X
                { 0.0f,  1.0f,  0.0f}, // +Y
                { 0.0f, -1.0f,  0.0f}, // -Y
                { 0.0f,  0.0f,  1.0f}, // +Z
                { 0.0f,  0.0f, -1.0f}  // -Z
            }};
            constexpr std::array<std::array<float, 3>, 6> kCubeUps{{
                {0.0f, -1.0f,  0.0f}, // +X
                {0.0f, -1.0f,  0.0f}, // -X
                {0.0f,  0.0f,  1.0f}, // +Y
                {0.0f,  0.0f, -1.0f}, // -Y
                {0.0f, -1.0f,  0.0f}, // +Z
                {0.0f, -1.0f,  0.0f}  // -Z
            }};

            envCubemapPassData.color_image = envCubemapTargets.color_image;
            envCubemapPassData.face_views = envCubemapTargets.face_views;
            envCubemapPassData.depth_image = envCubemapTargets.depth_image;
            envCubemapPassData.depth_view = envCubemapTargets.depth_view;
            envCubemapPassData.size = kEnvCubemapSize;
            envCubemapPassData.mip_levels = kEnvCubemapMipLevels;
            envCubemapPassData.face_start = faceStart;
            envCubemapPassData.face_count = faceCount;
            envCubemapPassData.front_cull_mesh_pipeline = meshVariants.cubemap_prop->handle();
            envCubemapPassData.front_cull_terrain_pipeline = meshVariants.cubemap_terrain->handle();
            envCubemapPassData.double_sided_mesh_pipeline = meshVariants.prop_opaque_ds->handle();

            for (std::uint32_t fi = 0; fi < faceCount; ++fi) {
                const std::uint32_t face = (faceStart + fi) % 6u;
                const std::size_t idx = static_cast<std::size_t>(frameIdx) * 6u + face;
                const std::array<float, 3> target{
                    probePos[0] + kCubeDirs[face][0],
                    probePos[1] + kCubeDirs[face][1],
                    probePos[2] + kCubeDirs[face][2]
                };
                const auto cubeView = offroad::renderer::lookAt(probePos, target, kCubeUps[face]);
                const auto cubeViewProj = offroad::renderer::mulMat4(cubeProj, cubeView);

                offroad::renderer::SceneUniforms cubeUniforms{};
                std::memcpy(cubeUniforms.view_proj, cubeViewProj.data(), sizeof(cubeUniforms.view_proj));
                std::memcpy(cubeUniforms.light_view_proj, lightViewProj.data(), sizeof(cubeUniforms.light_view_proj));
                cubeUniforms.camera_pos[0] = probePos[0];
                cubeUniforms.camera_pos[1] = probePos[1];
                cubeUniforms.camera_pos[2] = probePos[2];
                cubeUniforms.camera_pos[3] = 1.0f;
                std::memcpy(cubeUniforms.view, cubeView.data(), sizeof(cubeUniforms.view));
                std::memcpy(cubeUniforms.proj, cubeProj.data(), sizeof(cubeUniforms.proj));
                std::memcpy(cubeUniforms.inv_proj, cubeInvProj.data(), sizeof(cubeUniforms.inv_proj));
                cubeUniforms.snow_params[0] = snowAccumulationSystem.depthMeters();
                cubeUniforms.snow_params[1] = snowAccumulationSystem.wetness();
                cubeUniforms.snow_params[2] = vehicleSnowCover;
                cubeUniforms.snow_params[3] = waterLagoonConfig.enabled ? waterLagoonConfig.water_level_y : -100.0f;
                {
                    const auto& ws = windSystem.state();
                    cubeUniforms.tree_wind_params[0] = ws.direction_xz[0];
                    cubeUniforms.tree_wind_params[1] = ws.direction_xz[1];
                    cubeUniforms.tree_wind_params[2] = smoothedTreeWindSpeed;
                    cubeUniforms.tree_wind_params[3] = treeWindPhase;
                    cubeUniforms.tree_frost_params[0] = std::clamp((1.0f - ws.air_temperature_c) / 9.0f, 0.0f, 1.0f);
                }
                if (waterLagoonConfig.enabled) {
                    cubeUniforms.lagoon_bounds[0] = waterLagoonConfig.world_min_x;
                    cubeUniforms.lagoon_bounds[1] = waterLagoonConfig.world_min_z;
                    cubeUniforms.lagoon_bounds[2] = waterLagoonConfig.world_min_x + waterLagoonConfig.world_size_x;
                    cubeUniforms.lagoon_bounds[3] = waterLagoonConfig.world_min_z + waterLagoonConfig.world_size_z;
                } else {
                    cubeUniforms.lagoon_bounds[0] = 1.0f;
                    cubeUniforms.lagoon_bounds[1] = 1.0f;
                    cubeUniforms.lagoon_bounds[2] = -1.0f;
                    cubeUniforms.lagoon_bounds[3] = -1.0f;
                }

                std::string cubeUboErr;
                const auto cubeBytes = std::as_bytes(std::span<const offroad::renderer::SceneUniforms>(&cubeUniforms, 1));
                (void)envCubemapUniformBuffers[idx].uploadHostDataPersistent(
                    std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(cubeBytes.data()), cubeBytes.size()),
                    cubeUboErr
                );
                envCubemapPassData.scene_descriptor_sets[face] = envCubemapDescriptorSets[idx];
                envCubemapPassData.water_descriptor_sets[face] = envCubemapWaterDescriptorSets[idx];
            }
        }

        bool iceUploadNeeded = false;
        if (lagoonIceGpu.image != VK_NULL_HANDLE &&
            frameIdx < lagoonIceGpu.staging_buffers.size() &&
            (lagoonIceSystem.gpuDirty() || !lagoonIceGpu.gpu_initialized)) {
            std::string iceUpErr;
            if (lagoonIceGpu.staging_buffers[frameIdx].uploadHostDataPersistent(lagoonIceSystem.gpuBytes(), iceUpErr)) {
                lagoonIceGpu.gpu_initialized = true;
                lagoonIceSystem.clearGpuDirty();
                iceUploadNeeded = true;
            }
        }

        bool snowUploadNeeded = false;
        VkOffset3D snowUploadOffset{0, 0, 0};
        VkExtent3D snowUploadExtent{snowMaskGpu.resolution, snowMaskGpu.resolution, 1u};
        bool snowPreserveExisting = false;
        static thread_local std::vector<std::uint8_t> snowDirtyScratch;
        if (snowMaskGpu.image != VK_NULL_HANDLE &&
            frameIdx < snowMaskGpu.staging_buffers.size() &&
            (snowAccumulationSystem.gpuDirty() || !snowMaskGpu.gpu_initialized)) {
            std::string snowUpErr;
            if (!snowMaskGpu.gpu_initialized) {
                if (snowMaskGpu.staging_buffers[frameIdx].uploadHostDataPersistent(snowAccumulationSystem.gpuBytes(), snowUpErr)) {
                    snowMaskGpu.gpu_initialized = true;
                    snowAccumulationSystem.clearGpuDirty();
                    snowUploadNeeded = true;
                }
            } else {
                const auto rect = snowAccumulationSystem.gpuDirtyRect();
                if (!rect.empty()) {
                    snowAccumulationSystem.copyGpuDirtyRectBytes(snowDirtyScratch);
                    if (snowMaskGpu.staging_buffers[frameIdx].uploadHostDataPersistent(snowDirtyScratch, snowUpErr)) {
                        snowAccumulationSystem.clearGpuDirty();
                        snowUploadOffset = VkOffset3D{
                            static_cast<std::int32_t>(rect.x),
                            static_cast<std::int32_t>(rect.z),
                            0
                        };
                        snowUploadExtent = VkExtent3D{rect.width, rect.height, 1u};
                        snowPreserveExisting = true;
                        snowUploadNeeded = true;
                    }
                } else {
                    snowAccumulationSystem.clearGpuDirty();
                }
            }
        }

        const offroad::renderer::VehicleWetnessUploadData vehicleWetnessUpload{
            vehicleWetness.image,
            vehicleWetness.staging_buffers,
            VkExtent3D{kVehicleWetnessW, kVehicleWetnessH, kVehicleWetnessD}
        };
        const offroad::renderer::VehicleWetnessUploadData lagoonIceUpload{
            lagoonIceGpu.image,
            lagoonIceGpu.staging_buffers,
            VkExtent3D{lagoonIceGpu.resolution, lagoonIceGpu.resolution, 1u}
        };
        const offroad::renderer::VehicleWetnessUploadData snowMaskUpload{
            snowMaskGpu.image,
            snowMaskGpu.staging_buffers,
            snowUploadExtent,
            snowUploadOffset,
            snowPreserveExisting
        };

        std::string frameError;
        const std::uint32_t frameIdxBefore = frameSync->currentFrameIndex();
        if (benchmarkRunner.has_value()) {
            benchCpuSample.uploads_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - benchUploadsStart
            ).count();
        }
        offroad::renderer::GpuTimestampPassConfig gpuTimestampCfg{};
        const offroad::renderer::GpuTimestampPassConfig* gpuTimestampPtr = nullptr;
        if (benchmarkRunner.has_value() &&
            benchmarkGpuProfiler.supported &&
            frameIdxBefore < benchmarkGpuProfiler.pools.size()) {
            gpuTimestampCfg.query_pool = benchmarkGpuProfiler.pools[frameIdxBefore];
            gpuTimestampPtr = &gpuTimestampCfg;
        }
        const auto status = frameExecutor->renderFrame(
            *swapchain,
            *swapchainImageViews,
            &*depthImage,
            &drawBatch,
            *frameSync,
            *commandPool,
            clearColor,
            frameError,
            &overlayDrawData,
            &shadowPassData,
            trackMask ? &*trackMask : nullptr,
            &smokeDrawData,
            grassDrawData.pipeline != VK_NULL_HANDLE ? &grassDrawData : nullptr,
            grassDeformMask ? &*grassDeformMask : nullptr,
            waterDrawData.pipeline != VK_NULL_HANDLE ? &waterDrawData : nullptr,
            waterSim ? &*waterSim : nullptr,
            &mudDrawData,
            !vehicleDrawCommands.empty() ? &ssrCopyData : nullptr,
            envCubemapPassData.color_image != VK_NULL_HANDLE ? &envCubemapPassData : nullptr,
            (vehicleWetness.image != VK_NULL_HANDLE && wetnessUploadNeeded) ? &vehicleWetnessUpload : nullptr,
            (lagoonIceGpu.image != VK_NULL_HANDLE && iceUploadNeeded) ? &lagoonIceUpload : nullptr,
            &precipDrawData,
            (snowMaskGpu.image != VK_NULL_HANDLE && snowUploadNeeded) ? &snowMaskUpload : nullptr,
            trackProfileMask ? &*trackProfileMask : nullptr,
            gpuTimestampPtr,
            true // main.cpp already waited on frameSync->waitForFrame(frameIdx) above
        );
        if (tracedFrames < 3) {
            std::cout << "Frame[" << tracedFrames << "] sync_slot=" << frameIdxBefore
                      << " status=" << static_cast<int>(status)
                      << " draws=" << drawBatch.commands.size() << '\n';
            ++tracedFrames;
        }

        auto recordBenchmarkFrame = [&]() {
            if (!benchmarkRunner.has_value()) {
                return;
            }
            const double benchMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - benchFrameStart
            ).count();
            const auto& ft = frameExecutor->lastFrameTimings();
            benchCpuSample.uploads_ms += ft.host_uploads_ms;
            benchCpuSample.acquire_wait_ms += ft.wait_fence_ms + ft.acquire_image_ms + ft.wait_image_ms;
            benchCpuSample.record_ms = ft.record_commands_ms;
            benchCpuSample.submit_present_ms = ft.queue_submit_ms + ft.queue_present_ms;
            const std::uint32_t recordedGlobalFrame = benchmarkRunner->currentFrame();
            if (benchmarkGpuProfiler.supported && frameIdxBefore < benchmarkGpuProfiler.slot_global_frame.size()) {
                benchmarkGpuProfiler.slot_global_frame[frameIdxBefore] = recordedGlobalFrame;
            }
            benchmarkRunner->recordFrameTimeMs(benchMs, benchCpuSample);
        };

        switch (status) {
            case offroad::renderer::FrameStatus::Rendered:
                fpsCounter.recordFrame(std::chrono::steady_clock::now());
                recordBenchmarkFrame();
                if (framePacingDiagEnabled) {
                    framePacingTracker.recordLoopSample(
                        static_cast<double>(deltaSeconds),
                        simSteppedThisFrame,
                        substepsThisFrame,
                        interpAlphaThisFrame
                    );
                    framePacingTracker.recordRenderTimings(frameExecutor->lastFrameTimings());
                    framePacingTracker.maybeFlushAndPrint(fpsCounter.fps(), camera.modeLabel());
                }
                break;
            case offroad::renderer::FrameStatus::SwapchainSuboptimal:
                fpsCounter.recordFrame(std::chrono::steady_clock::now());
                recordBenchmarkFrame();
                if (framePacingDiagEnabled) {
                    framePacingTracker.recordLoopSample(
                        static_cast<double>(deltaSeconds),
                        simSteppedThisFrame,
                        substepsThisFrame,
                        interpAlphaThisFrame
                    );
                    framePacingTracker.recordRenderTimings(frameExecutor->lastFrameTimings());
                    framePacingTracker.maybeFlushAndPrint(fpsCounter.fps(), camera.modeLabel());
                }
                recreatePending = true;
                break;
            case offroad::renderer::FrameStatus::SwapchainOutOfDate:
                swapchainUsable = false;
                recreatePending = true;
                if (currentSize.first != static_cast<int>(swapchain->extent().width) ||
                    currentSize.second != static_cast<int>(swapchain->extent().height)) {
                    lastObservedSize = currentSize;
                    lastResizeEventTime = std::chrono::steady_clock::now();
                }
                break;
            case offroad::renderer::FrameStatus::DeviceLost:
            case offroad::renderer::FrameStatus::Error:
                std::cerr << "Frame render error: " << frameError << '\n';
                return 1;
        }

        if (benchmarkRunner.has_value() && benchmarkRunner->isFinished()) {
            break;
        }
    }

    const VkResult shutdownIdleRes = vkDeviceWaitIdle(logicalDevice->handle());
    if (shutdownIdleRes != VK_SUCCESS) {
        std::cerr << "Warning: vkDeviceWaitIdle on shutdown failed (VkResult "
                  << static_cast<int>(shutdownIdleRes) << ").\n";
    }

    if (benchmarkRunner.has_value()) {
        benchmarkGpuProfiler.drainAll(*benchmarkRunner);
        if (benchmarkAborted || !benchmarkRunner->isFinished()) {
            std::cerr << "[Benchmark] Aborted early at frame "
                      << benchmarkRunner->currentFrame() << "/"
                      << offroad::app::BenchmarkRunner::kTotalFrames << ".\n";
            return 1;
        }
        std::cout << benchmarkRunner->formatSummaryTable();
        if (cli.benchmark_out_path.has_value()) {
            std::string jsonErr;
            if (!benchmarkRunner->writeJsonReport(*cli.benchmark_out_path, jsonErr)) {
                std::cerr << "[Benchmark] Error: " << jsonErr << '\n';
                return 1;
            }
            std::cout << "[Benchmark] JSON report written to: "
                      << cli.benchmark_out_path->string() << '\n';
        }
    }

    if (audioSystem) {
        const std::size_t droppedAudio = audioSystem->droppedTelemetryCount();
        if (droppedAudio > 0) {
            std::cout << "Audio: dropped_telemetry_snapshots=" << droppedAudio << '\n';
        }
        audioSystem.reset();
    }

    if (!window->lastError().empty()) {
        std::cerr << "Window event loop error: " << window->lastError() << '\n';
        return 1;
    }

    return 0;
}
