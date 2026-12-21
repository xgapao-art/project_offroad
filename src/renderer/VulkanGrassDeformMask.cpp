#include "renderer/VulkanGrassDeformMask.hpp"

#include "renderer/VulkanDevice.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <utility>

namespace offroad::renderer {
namespace {

std::optional<std::vector<std::uint8_t>> readBinaryFile(
    const std::filesystem::path& path,
    std::string& error
) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        error = "Failed to open SPIR-V shader file: " + path.string();
        return std::nullopt;
    }
    const auto sz = file.tellg();
    if (sz <= 0 || (static_cast<std::size_t>(sz) % 4) != 0) {
        error = "Invalid SPIR-V shader file size: " + path.string();
        return std::nullopt;
    }
    std::vector<std::uint8_t> data(static_cast<std::size_t>(sz));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(data.data()), sz)) {
        error = "Failed to read SPIR-V shader file: " + path.string();
        return std::nullopt;
    }
    return data;
}

std::optional<std::uint32_t> findMemoryType(
    VkPhysicalDevice physicalDevice,
    std::uint32_t typeFilter,
    VkMemoryPropertyFlags properties
) noexcept {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    for (std::uint32_t i = 0; i < memProps.memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        if ((typeFilter & (1u << i)) != 0 &&
            (memProps.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return std::nullopt;
}

std::array<float, 2> normalizeXZOr(float x, float z, std::array<float, 2> fallback) noexcept {
    const float len = std::sqrt(x * x + z * z);
    if (len <= 1.0e-5f || !std::isfinite(len)) {
        return fallback;
    }
    return {x / len, z / len};
}

bool create2DAttachmentImage(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    std::uint32_t resolution,
    VkFormat format,
    VkImage& outImage,
    VkDeviceMemory& outMemory,
    VkImageView& outView,
    std::string& error
) {
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent = VkExtent3D{resolution, resolution, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(device, &imageInfo, nullptr, &outImage) != VK_SUCCESS) {
        error = "vkCreateImage failed for VulkanGrassDeformMask.";
        return false;
    }

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(device, outImage, &memReq);
    const auto memType = findMemoryType(
        physicalDevice,
        memReq.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );
    if (!memType.has_value()) {
        error = "Failed to find device-local memory for VulkanGrassDeformMask.";
        return false;
    }

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = *memType;
    if (vkAllocateMemory(device, &allocInfo, nullptr, &outMemory) != VK_SUCCESS ||
        vkBindImageMemory(device, outImage, outMemory, 0) != VK_SUCCESS) {
        error = "Failed to allocate/bind image memory for VulkanGrassDeformMask.";
        return false;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = outImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;
    if (vkCreateImageView(device, &viewInfo, nullptr, &outView) != VK_SUCCESS) {
        error = "vkCreateImageView failed for VulkanGrassDeformMask.";
        return false;
    }
    return true;
}

bool createClampBorderSampler(VkDevice device, VkSampler& outSampler, std::string& error) {
    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    samplerInfo.maxLod = 0.0f;
    if (vkCreateSampler(device, &samplerInfo, nullptr, &outSampler) != VK_SUCCESS) {
        error = "vkCreateSampler failed for VulkanGrassDeformMask.";
        return false;
    }
    return true;
}

void transitionImage(
    VkCommandBuffer cmd,
    VkImage image,
    VkPipelineStageFlags srcStage,
    VkPipelineStageFlags dstStage,
    VkAccessFlags srcAccess,
    VkAccessFlags dstAccess,
    VkImageLayout oldLayout,
    VkImageLayout newLayout
) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace

void appendGrassWheelDirQuadVertices(
    const offroad::world::TireTrackSegment& segment,
    std::vector<GrassWheelDirVertex>& outVertices
) {
    const float dx = segment.end_pos[0] - segment.start_pos[0];
    const float dz = segment.end_pos[2] - segment.start_pos[2];
    const float dist = std::sqrt(dx * dx + dz * dz);
    if (dist <= 1.0e-4f || !std::isfinite(dist)) {
        return;
    }
    const std::array<float, 2> dir{dx / dist, dz / dist};
    const std::array<float, 2> perpFallback{-dir[1], dir[0]};

    std::array<float, 2> latStart =
        normalizeXZOr(segment.start_lateral[0], segment.start_lateral[2], perpFallback);
    std::array<float, 2> latEnd =
        normalizeXZOr(segment.end_lateral[0], segment.end_lateral[2], perpFallback);
    if (latStart[0] * perpFallback[0] + latStart[1] * perpFallback[1] < 0.0f) {
        latStart = {-latStart[0], -latStart[1]};
    }
    if (latEnd[0] * perpFallback[0] + latEnd[1] * perpFallback[1] < 0.0f) {
        latEnd = {-latEnd[0], -latEnd[1]};
    }

    constexpr float kOverlap = 0.02f;
    const float startX = segment.start_pos[0] - dir[0] * kOverlap;
    const float startZ = segment.start_pos[2] - dir[1] * kOverlap;
    const float endX = segment.end_pos[0] + dir[0] * kOverlap;
    const float endZ = segment.end_pos[2] + dir[1] * kOverlap;
    const float halfW = std::max(0.05f, segment.width_m * 0.65f);

    const GrassWheelDirVertex sL{startX - latStart[0] * halfW, startZ - latStart[1] * halfW, dir[0], dir[1], -1.0f};
    const GrassWheelDirVertex sR{startX + latStart[0] * halfW, startZ + latStart[1] * halfW, dir[0], dir[1], 1.0f};
    const GrassWheelDirVertex eL{endX - latEnd[0] * halfW, endZ - latEnd[1] * halfW, dir[0], dir[1], -1.0f};
    const GrassWheelDirVertex eR{endX + latEnd[0] * halfW, endZ + latEnd[1] * halfW, dir[0], dir[1], 1.0f};

    outVertices.push_back(sL);
    outVertices.push_back(sR);
    outVertices.push_back(eR);
    outVertices.push_back(sL);
    outVertices.push_back(eR);
    outVertices.push_back(eL);
}

std::optional<VulkanGrassDeformMask> VulkanGrassDeformMask::createFromFiles(
    const VulkanDevice& device,
    const std::filesystem::path& wheelVertSpirvPath,
    const std::filesystem::path& wheelFragSpirvPath,
    const std::filesystem::path& bodyVertSpirvPath,
    const std::filesystem::path& bodyFragSpirvPath,
    const GrassDeformMaskConfig& config,
    std::string& error
) {
    const auto wv = readBinaryFile(wheelVertSpirvPath, error);
    if (!wv) return std::nullopt;
    const auto wf = readBinaryFile(wheelFragSpirvPath, error);
    if (!wf) return std::nullopt;
    const auto bv = readBinaryFile(bodyVertSpirvPath, error);
    if (!bv) return std::nullopt;
    const auto bf = readBinaryFile(bodyFragSpirvPath, error);
    if (!bf) return std::nullopt;

    return create(device.physicalDevice(), device.handle(), *wv, *wf, *bv, *bf, config, error);
}

std::optional<VulkanGrassDeformMask> VulkanGrassDeformMask::create(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    std::span<const std::uint8_t> wheelVertSpirv,
    std::span<const std::uint8_t> wheelFragSpirv,
    std::span<const std::uint8_t> bodyVertSpirv,
    std::span<const std::uint8_t> bodyFragSpirv,
    const GrassDeformMaskConfig& config,
    std::string& error
) {
    error.clear();
    if (physicalDevice == VK_NULL_HANDLE || device == VK_NULL_HANDLE ||
        config.wheel_dir_resolution == 0 || config.body_resolution == 0 ||
        config.frames_in_flight == 0 || config.max_wheel_segments_per_frame == 0) {
        error = "Invalid VulkanGrassDeformMask configuration or handles.";
        return std::nullopt;
    }

    VulkanGrassDeformMask mask;
    mask.device_ = device;
    mask.config_ = config;

    constexpr VkFormat kWheelFmt = VK_FORMAT_R8G8B8A8_UNORM;
    constexpr VkFormat kBodyFmt = VK_FORMAT_R16G16B16A16_SFLOAT;

    if (!create2DAttachmentImage(physicalDevice, device, config.wheel_dir_resolution, kWheelFmt,
                                 mask.wheel_image_, mask.wheel_memory_, mask.wheel_view_, error) ||
        !createClampBorderSampler(device, mask.wheel_sampler_, error) ||
        !create2DAttachmentImage(physicalDevice, device, config.body_resolution, kBodyFmt,
                                 mask.body_images_[0], mask.body_memories_[0], mask.body_views_[0], error) ||
        !create2DAttachmentImage(physicalDevice, device, config.body_resolution, kBodyFmt,
                                 mask.body_images_[1], mask.body_memories_[1], mask.body_views_[1], error) ||
        !createClampBorderSampler(device, mask.body_sampler_, error)) {
        return std::nullopt;
    }

    auto makeShader = [&](std::span<const std::uint8_t> bytes) -> VkShaderModule {
        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = bytes.size();
        info.pCode = reinterpret_cast<const std::uint32_t*>(bytes.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &info, nullptr, &mod) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
        return mod;
    };

    VkShaderModule wvMod = makeShader(wheelVertSpirv);
    VkShaderModule wfMod = makeShader(wheelFragSpirv);
    VkShaderModule bvMod = makeShader(bodyVertSpirv);
    VkShaderModule bfMod = makeShader(bodyFragSpirv);
    auto destroyMods = [&]() {
        if (bfMod != VK_NULL_HANDLE) vkDestroyShaderModule(device, bfMod, nullptr);
        if (bvMod != VK_NULL_HANDLE) vkDestroyShaderModule(device, bvMod, nullptr);
        if (wfMod != VK_NULL_HANDLE) vkDestroyShaderModule(device, wfMod, nullptr);
        if (wvMod != VK_NULL_HANDLE) vkDestroyShaderModule(device, wvMod, nullptr);
    };
    if (wvMod == VK_NULL_HANDLE || wfMod == VK_NULL_HANDLE ||
        bvMod == VK_NULL_HANDLE || bfMod == VK_NULL_HANDLE) {
        destroyMods();
        error = "Failed to create shader modules for VulkanGrassDeformMask.";
        return std::nullopt;
    }

    // 1. Wheel direction pipeline
    {
        VkPushConstantRange pushRange{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(GrassWheelDirPushConstants)};
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushRange;
        if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &mask.wheel_pipeline_layout_) != VK_SUCCESS) {
            destroyMods();
            error = "Failed to create wheel direction pipeline layout.";
            return std::nullopt;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, wvMod, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, wfMod, "main", nullptr};

        VkVertexInputBindingDescription binding{0, sizeof(GrassWheelDirVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        std::array<VkVertexInputAttributeDescription, 3> attrs{{
            {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(GrassWheelDirVertex, world_x)},
            {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(GrassWheelDirVertex, dir_x)},
            {2, 0, VK_FORMAT_R32_SFLOAT, offsetof(GrassWheelDirVertex, edge)}
        }};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &binding, 3, attrs.data()};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 0, nullptr, VK_FALSE, VK_FALSE};

        VkPipelineColorBlendAttachmentState cbAtt{};
        cbAtt.blendEnable = VK_TRUE;
        cbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
        cbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
        cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cbAtt, {}};
        static constexpr std::array<VkDynamicState, 2> dynStates{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dynStates.data()};
        VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &kWheelFmt, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};

        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = &rend;
        gp.stageCount = 2;
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dyn;
        gp.layout = mask.wheel_pipeline_layout_;
        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &mask.wheel_pipeline_) != VK_SUCCESS) {
            destroyMods();
            error = "Failed to create wheel direction graphics pipeline.";
            return std::nullopt;
        }
    }

    // 2. Body deformation ping-pong descriptor set & pipeline
    {
        VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &binding};
        if (vkCreateDescriptorSetLayout(device, &dslInfo, nullptr, &mask.body_desc_layout_) != VK_SUCCESS) {
            destroyMods();
            error = "Failed to create body deform descriptor set layout.";
            return std::nullopt;
        }

        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &poolSize};
        if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &mask.body_desc_pool_) != VK_SUCCESS) {
            destroyMods();
            error = "Failed to create body deform descriptor pool.";
            return std::nullopt;
        }

        std::array<VkDescriptorSetLayout, 2> layouts{mask.body_desc_layout_, mask.body_desc_layout_};
        VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mask.body_desc_pool_, 2, layouts.data()};
        if (vkAllocateDescriptorSets(device, &allocInfo, mask.body_desc_sets_.data()) != VK_SUCCESS) {
            destroyMods();
            error = "Failed to allocate body deform descriptor sets.";
            return std::nullopt;
        }

        for (std::size_t i = 0; i < 2; ++i) {
            VkDescriptorImageInfo imgInfo{mask.body_sampler_, mask.body_views_[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mask.body_desc_sets_[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imgInfo, nullptr, nullptr};
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }

        VkPushConstantRange pushRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(GrassBodyDeformPushConstants)};
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &mask.body_desc_layout_, 1, &pushRange};
        if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &mask.body_pipeline_layout_) != VK_SUCCESS) {
            destroyMods();
            error = "Failed to create body deform pipeline layout.";
            return std::nullopt;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, bvMod, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, bfMod, "main", nullptr};

        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 0, nullptr, 0, nullptr};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 0, nullptr, VK_FALSE, VK_FALSE};
        VkPipelineColorBlendAttachmentState cbAtt{};
        cbAtt.blendEnable = VK_FALSE;
        cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cbAtt, {}};
        static constexpr std::array<VkDynamicState, 2> dynStates{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dynStates.data()};
        VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &kBodyFmt, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};

        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = &rend;
        gp.stageCount = 2;
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dyn;
        gp.layout = mask.body_pipeline_layout_;
        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &mask.body_pipeline_) != VK_SUCCESS) {
            destroyMods();
            error = "Failed to create body deform graphics pipeline.";
            return std::nullopt;
        }
    }

    destroyMods();

    const VkDeviceSize vbSize =
        static_cast<VkDeviceSize>(config.max_wheel_segments_per_frame) * 6 * sizeof(GrassWheelDirVertex);
    mask.wheel_vertex_buffers_.reserve(config.frames_in_flight);
    for (std::uint32_t i = 0; i < config.frames_in_flight; ++i) {
        auto vb = VulkanBuffer::create(
            physicalDevice,
            device,
            vbSize,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            error
        );
        if (!vb) {
            return std::nullopt;
        }
        mask.wheel_vertex_buffers_.push_back(std::move(*vb));
    }

    return mask;
}

VulkanGrassDeformMask::~VulkanGrassDeformMask() { release(); }

VulkanGrassDeformMask::VulkanGrassDeformMask(VulkanGrassDeformMask&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , config_(other.config_)
    , wheel_image_(std::exchange(other.wheel_image_, VK_NULL_HANDLE))
    , wheel_memory_(std::exchange(other.wheel_memory_, VK_NULL_HANDLE))
    , wheel_view_(std::exchange(other.wheel_view_, VK_NULL_HANDLE))
    , wheel_sampler_(std::exchange(other.wheel_sampler_, VK_NULL_HANDLE))
    , wheel_pipeline_layout_(std::exchange(other.wheel_pipeline_layout_, VK_NULL_HANDLE))
    , wheel_pipeline_(std::exchange(other.wheel_pipeline_, VK_NULL_HANDLE))
    , wheel_vertex_buffers_(std::move(other.wheel_vertex_buffers_))
    , body_images_(std::exchange(other.body_images_, {VK_NULL_HANDLE, VK_NULL_HANDLE}))
    , body_memories_(std::exchange(other.body_memories_, {VK_NULL_HANDLE, VK_NULL_HANDLE}))
    , body_views_(std::exchange(other.body_views_, {VK_NULL_HANDLE, VK_NULL_HANDLE}))
    , body_sampler_(std::exchange(other.body_sampler_, VK_NULL_HANDLE))
    , body_desc_pool_(std::exchange(other.body_desc_pool_, VK_NULL_HANDLE))
    , body_desc_layout_(std::exchange(other.body_desc_layout_, VK_NULL_HANDLE))
    , body_desc_sets_(std::exchange(other.body_desc_sets_, {VK_NULL_HANDLE, VK_NULL_HANDLE}))
    , body_pipeline_layout_(std::exchange(other.body_pipeline_layout_, VK_NULL_HANDLE))
    , body_pipeline_(std::exchange(other.body_pipeline_, VK_NULL_HANDLE))
    , body_read_index_(std::exchange(other.body_read_index_, 0))
    , initialized_(std::exchange(other.initialized_, false))
    , pending_clear_(std::exchange(other.pending_clear_, true))
    , body_input_(other.body_input_)
    , pending_wheel_segments_(std::move(other.pending_wheel_segments_))
    , scratch_wheel_vertices_(std::move(other.scratch_wheel_vertices_)) {}

VulkanGrassDeformMask& VulkanGrassDeformMask::operator=(VulkanGrassDeformMask&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        config_ = other.config_;
        wheel_image_ = std::exchange(other.wheel_image_, VK_NULL_HANDLE);
        wheel_memory_ = std::exchange(other.wheel_memory_, VK_NULL_HANDLE);
        wheel_view_ = std::exchange(other.wheel_view_, VK_NULL_HANDLE);
        wheel_sampler_ = std::exchange(other.wheel_sampler_, VK_NULL_HANDLE);
        wheel_pipeline_layout_ = std::exchange(other.wheel_pipeline_layout_, VK_NULL_HANDLE);
        wheel_pipeline_ = std::exchange(other.wheel_pipeline_, VK_NULL_HANDLE);
        wheel_vertex_buffers_ = std::move(other.wheel_vertex_buffers_);
        body_images_ = std::exchange(other.body_images_, {VK_NULL_HANDLE, VK_NULL_HANDLE});
        body_memories_ = std::exchange(other.body_memories_, {VK_NULL_HANDLE, VK_NULL_HANDLE});
        body_views_ = std::exchange(other.body_views_, {VK_NULL_HANDLE, VK_NULL_HANDLE});
        body_sampler_ = std::exchange(other.body_sampler_, VK_NULL_HANDLE);
        body_desc_pool_ = std::exchange(other.body_desc_pool_, VK_NULL_HANDLE);
        body_desc_layout_ = std::exchange(other.body_desc_layout_, VK_NULL_HANDLE);
        body_desc_sets_ = std::exchange(other.body_desc_sets_, {VK_NULL_HANDLE, VK_NULL_HANDLE});
        body_pipeline_layout_ = std::exchange(other.body_pipeline_layout_, VK_NULL_HANDLE);
        body_pipeline_ = std::exchange(other.body_pipeline_, VK_NULL_HANDLE);
        body_read_index_ = std::exchange(other.body_read_index_, 0);
        initialized_ = std::exchange(other.initialized_, false);
        pending_clear_ = std::exchange(other.pending_clear_, true);
        body_input_ = other.body_input_;
        pending_wheel_segments_ = std::move(other.pending_wheel_segments_);
        scratch_wheel_vertices_ = std::move(other.scratch_wheel_vertices_);
    }
    return *this;
}

void VulkanGrassDeformMask::release() noexcept {
    wheel_vertex_buffers_.clear();
    if (device_ != VK_NULL_HANDLE) {
        if (body_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device_, body_pipeline_, nullptr);
        if (body_pipeline_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, body_pipeline_layout_, nullptr);
        if (body_desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, body_desc_pool_, nullptr);
        if (body_desc_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, body_desc_layout_, nullptr);
        if (body_sampler_ != VK_NULL_HANDLE) vkDestroySampler(device_, body_sampler_, nullptr);
        for (std::size_t i = 0; i < 2; ++i) {
            if (body_views_[i] != VK_NULL_HANDLE) vkDestroyImageView(device_, body_views_[i], nullptr);
            if (body_memories_[i] != VK_NULL_HANDLE) vkFreeMemory(device_, body_memories_[i], nullptr);
            if (body_images_[i] != VK_NULL_HANDLE) vkDestroyImage(device_, body_images_[i], nullptr);
        }

        if (wheel_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device_, wheel_pipeline_, nullptr);
        if (wheel_pipeline_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, wheel_pipeline_layout_, nullptr);
        if (wheel_sampler_ != VK_NULL_HANDLE) vkDestroySampler(device_, wheel_sampler_, nullptr);
        if (wheel_view_ != VK_NULL_HANDLE) vkDestroyImageView(device_, wheel_view_, nullptr);
        if (wheel_memory_ != VK_NULL_HANDLE) vkFreeMemory(device_, wheel_memory_, nullptr);
        if (wheel_image_ != VK_NULL_HANDLE) vkDestroyImage(device_, wheel_image_, nullptr);
    }
    device_ = VK_NULL_HANDLE;
    initialized_ = false;
}

void VulkanGrassDeformMask::enqueueWheelSegments(std::span<const offroad::world::TireTrackSegment> segments) {
    if (!segments.empty()) {
        pending_wheel_segments_.insert(pending_wheel_segments_.end(), segments.begin(), segments.end());
    }
}

void VulkanGrassDeformMask::setBodyDeformInput(const GrassBodyDeformInput& input) noexcept {
    body_input_ = input;
}

void VulkanGrassDeformMask::requestClear() noexcept {
    pending_clear_ = true;
    pending_wheel_segments_.clear();
}

bool VulkanGrassDeformMask::recordUpdate(
    VkCommandBuffer cmd,
    std::uint32_t frameIndex,
    std::string& error
) {
    error.clear();
    if (cmd == VK_NULL_HANDLE || frameIndex >= wheel_vertex_buffers_.size()) {
        error = "Invalid command buffer or frameIndex for VulkanGrassDeformMask.";
        return false;
    }

    const bool needClear = !initialized_ || pending_clear_;

    // 1. Update persistent wheel direction mask
    if (needClear || !pending_wheel_segments_.empty()) {
        transitionImage(
            cmd,
            wheel_image_,
            initialized_ ? (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
                         : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            initialized_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );

        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = wheel_view_;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = needClear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.clearValue.color.float32[0] = 0.0f;
        att.clearValue.color.float32[1] = 0.0f;
        att.clearValue.color.float32[2] = 0.0f;
        att.clearValue.color.float32[3] = 0.0f;

        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = VkRect2D{{0, 0}, {config_.wheel_dir_resolution, config_.wheel_dir_resolution}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;
        vkCmdBeginRendering(cmd, &ri);

        if (!pending_wheel_segments_.empty()) {
            const std::size_t count = std::min(pending_wheel_segments_.size(), config_.max_wheel_segments_per_frame);
            scratch_wheel_vertices_.clear();
            scratch_wheel_vertices_.reserve(count * 6);
            for (std::size_t i = 0; i < count; ++i) {
                appendGrassWheelDirQuadVertices(pending_wheel_segments_[i], scratch_wheel_vertices_);
            }
            if (!scratch_wheel_vertices_.empty()) {
                const std::span<const std::uint8_t> bytes(
                    reinterpret_cast<const std::uint8_t*>(scratch_wheel_vertices_.data()),
                    scratch_wheel_vertices_.size() * sizeof(GrassWheelDirVertex)
                );
                if (!wheel_vertex_buffers_[frameIndex].uploadHostDataPersistent(bytes, error)) {
                    vkCmdEndRendering(cmd);
                    return false;
                }
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wheel_pipeline_);
                VkViewport vp{0.0f, 0.0f, static_cast<float>(config_.wheel_dir_resolution), static_cast<float>(config_.wheel_dir_resolution), 0.0f, 1.0f};
                vkCmdSetViewport(cmd, 0, 1, &vp);
                VkRect2D sc{{0, 0}, {config_.wheel_dir_resolution, config_.wheel_dir_resolution}};
                vkCmdSetScissor(cmd, 0, 1, &sc);
                const GrassWheelDirPushConstants pc{
                    config_.world_min_x, config_.world_min_z,
                    1.0f / std::max(1.0e-3f, config_.world_size_x),
                    1.0f / std::max(1.0e-3f, config_.world_size_z)
                };
                vkCmdPushConstants(cmd, wheel_pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                const VkBuffer vb = wheel_vertex_buffers_[frameIndex].handle();
                const VkDeviceSize zero = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &zero);
                vkCmdDraw(cmd, static_cast<std::uint32_t>(scratch_wheel_vertices_.size()), 1, 0, 0);
            }
            pending_wheel_segments_.erase(
                pending_wheel_segments_.begin(),
                pending_wheel_segments_.begin() + static_cast<std::ptrdiff_t>(count)
            );
        }
        vkCmdEndRendering(cmd);

        transitionImage(
            cmd,
            wheel_image_,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    // 2. Update temporary body deformation ping-pong mask
    if (needClear) {
        for (std::size_t i = 0; i < 2; ++i) {
            transitionImage(
                cmd,
                body_images_[i],
                initialized_ ? VK_PIPELINE_STAGE_VERTEX_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                0,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                initialized_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            );

            VkRenderingAttachmentInfo att{};
            att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            att.imageView = body_views_[i];
            att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = VkRect2D{{0, 0}, {config_.body_resolution, config_.body_resolution}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &att;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdEndRendering(cmd);

            transitionImage(
                cmd,
                body_images_[i],
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
        }
        body_read_index_ = 0;
    } else if (!body_input_.paused && body_input_.valid && body_input_.delta_seconds > 0.0f) {
        const std::size_t srcIdx = body_read_index_;
        const std::size_t dstIdx = 1 - srcIdx;

        transitionImage(
            cmd,
            body_images_[dstIdx],
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );

        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = body_views_[dstIdx];
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = VkRect2D{{0, 0}, {config_.body_resolution, config_.body_resolution}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;
        vkCmdBeginRendering(cmd, &ri);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, body_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, body_pipeline_layout_, 0, 1, &body_desc_sets_[srcIdx], 0, nullptr);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(config_.body_resolution), static_cast<float>(config_.body_resolution), 0.0f, 1.0f};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        VkRect2D sc{{0, 0}, {config_.body_resolution, config_.body_resolution}};
        vkCmdSetScissor(cmd, 0, 1, &sc);

        const GrassBodyDeformPushConstants pc{
            {config_.world_min_x, config_.world_min_z, config_.world_size_x, config_.world_size_z},
            {body_input_.chassis_center_xz[0], body_input_.chassis_center_xz[1], body_input_.chassis_forward_xz[0], body_input_.chassis_forward_xz[1]},
            {body_input_.chassis_right_xz[0], body_input_.chassis_right_xz[1], body_input_.chassis_half_extents[0], body_input_.chassis_half_extents[1]},
            {std::min(body_input_.delta_seconds, 0.1f), config_.body_attack_tau_sec, config_.body_recovery_tau_sec, body_input_.vehicle_speed_mps}
        };
        vkCmdPushConstants(cmd, body_pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        transitionImage(
            cmd,
            body_images_[dstIdx],
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );

        body_read_index_ = dstIdx;
    }

    initialized_ = true;
    pending_clear_ = false;
    return true;
}

VkImageView VulkanGrassDeformMask::wheelDirImageView() const noexcept { return wheel_view_; }
VkSampler VulkanGrassDeformMask::wheelDirSampler() const noexcept { return wheel_sampler_; }
VkImageView VulkanGrassDeformMask::bodyImageView() const noexcept { return body_views_[body_read_index_]; }
VkImageView VulkanGrassDeformMask::nextBodyImageView() const noexcept {
    const bool willStep = initialized_ && !pending_clear_ &&
                          !body_input_.paused && body_input_.valid && body_input_.delta_seconds > 0.0f;
    return body_views_[willStep ? (1 - body_read_index_) : body_read_index_];
}
VkSampler VulkanGrassDeformMask::bodySampler() const noexcept { return body_sampler_; }
const GrassDeformMaskConfig& VulkanGrassDeformMask::config() const noexcept { return config_; }
bool VulkanGrassDeformMask::isInitialized() const noexcept { return initialized_; }

} // namespace offroad::renderer
