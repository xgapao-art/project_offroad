#include "renderer/VulkanTrackMask.hpp"

#include "renderer/VulkanDevice.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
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
    const std::ifstream::pos_type size = file.tellg();
    if (size <= 0 || (static_cast<std::size_t>(size) % 4) != 0) {
        error = "Invalid SPIR-V shader file size: " + path.string();
        return std::nullopt;
    }
    std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(data.data()), size)) {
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

std::array<float, 2> normalizeXZOr(
    float x,
    float z,
    std::array<float, 2> fallback
) noexcept {
    const float len = std::sqrt(x * x + z * z);
    if (len <= 1.0e-5f || !std::isfinite(len)) {
        return fallback;
    }
    const float inv = 1.0f / len;
    return {x * inv, z * inv};
}

} // namespace

std::optional<TrackMaskFormatSelection> selectTrackMaskFormat(
    VkPhysicalDevice physicalDevice,
    std::string& capabilityReport,
    bool preferRgba8 = false
) noexcept {
    capabilityReport.clear();
    if (physicalDevice == VK_NULL_HANDLE) {
        capabilityReport = "Cannot query track mask format capabilities: null VkPhysicalDevice.";
        return std::nullopt;
    }

    static constexpr std::array<VkFormat, 4> kDefaultCandidates = {
        VK_FORMAT_R8G8_UNORM,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R16G16_UNORM,
        VK_FORMAT_R16G16_SFLOAT
    };
    static constexpr std::array<VkFormat, 4> kRgba8Candidates = {
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8_UNORM,
        VK_FORMAT_R16G16_UNORM,
        VK_FORMAT_R16G16_SFLOAT
    };
    const auto& kCandidates = preferRgba8 ? kRgba8Candidates : kDefaultCandidates;

    constexpr VkFormatFeatureFlags kRequired =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;

    std::ostringstream oss;
    for (VkFormat fmt : kCandidates) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(physicalDevice, fmt, &props);
        const VkFormatFeatureFlags f = props.optimalTilingFeatures;
        const bool colorAtt = (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
        const bool sampled = (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        const bool linear = (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        const bool transferSrc = (f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0;

        if ((f & kRequired) == kRequired) {
            oss << "format=" << fmt
                << " (color_attachment=" << (colorAtt ? "true" : "false")
                << ", sampled=" << (sampled ? "true" : "false")
                << ", linear_filter=" << (linear ? "true" : "false")
                << ", transfer_src=" << (transferSrc ? "true" : "false") << ")";
            capabilityReport = oss.str();
            return TrackMaskFormatSelection{
                fmt,
                fmt == VK_FORMAT_R8G8_UNORM,
                colorAtt,
                sampled,
                linear,
                transferSrc
            };
        }
        oss << "format=" << fmt << " unsupported (color_attachment=" << colorAtt
            << ", sampled=" << sampled << ", linear=" << linear << "); ";
    }

    capabilityReport = oss.str();
    return std::nullopt;
}

void appendTrackMaskQuadVertices(
    const offroad::world::TireTrackSegment& segment,
    std::vector<TrackMaskVertex>& outVertices
) {
    const float dx = segment.end_pos[0] - segment.start_pos[0];
    const float dz = segment.end_pos[2] - segment.start_pos[2];
    const std::array<float, 2> dir = normalizeXZOr(dx, dz, {0.0f, -1.0f});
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

    // Small longitudinal overlap (1.5 cm per end) seals sub-texel rasterization
    // seams between consecutive quads without bulging under VK_BLEND_OP_MAX.
    constexpr float kEndpointOverlapMeters = 0.015f;
    const float startX = segment.start_pos[0] - dir[0] * kEndpointOverlapMeters;
    const float startZ = segment.start_pos[2] - dir[1] * kEndpointOverlapMeters;
    const float endX = segment.end_pos[0] + dir[0] * kEndpointOverlapMeters;
    const float endZ = segment.end_pos[2] + dir[1] * kEndpointOverlapMeters;

    const float halfWidth = std::max(0.025f, segment.width_m * 0.5f);
    const float comp = std::clamp(segment.compaction_intensity, 0.0f, 1.0f);
    const float slip = std::clamp(segment.slip_intensity, 0.0f, 1.0f);
    const float encDirX = std::clamp(dir[0] * 0.5f + 0.5f, 0.0f, 1.0f);
    const float encDirZ = std::clamp(dir[1] * 0.5f + 0.5f, 0.0f, 1.0f);

    const TrackMaskVertex sL{
        startX - latStart[0] * halfWidth,
        startZ - latStart[1] * halfWidth,
        comp, slip, -1.0f, 0.0f, encDirX, encDirZ
    };
    const TrackMaskVertex sR{
        startX + latStart[0] * halfWidth,
        startZ + latStart[1] * halfWidth,
        comp, slip, 1.0f, 0.0f, encDirX, encDirZ
    };
    const TrackMaskVertex eL{
        endX - latEnd[0] * halfWidth,
        endZ - latEnd[1] * halfWidth,
        comp, slip, -1.0f, 1.0f, encDirX, encDirZ
    };
    const TrackMaskVertex eR{
        endX + latEnd[0] * halfWidth,
        endZ + latEnd[1] * halfWidth,
        comp, slip, 1.0f, 1.0f, encDirX, encDirZ
    };

    outVertices.push_back(sL);
    outVertices.push_back(sR);
    outVertices.push_back(eR);
    outVertices.push_back(sL);
    outVertices.push_back(eR);
    outVertices.push_back(eL);
}

std::array<float, 2> worldXZToTrackMaskUV(
    float worldX,
    float worldZ,
    const TrackMaskConfig& config
) noexcept {
    const float u = (worldX - config.world_min_x) / std::max(1.0e-3f, config.world_size_x);
    const float v = (worldZ - config.world_min_z) / std::max(1.0e-3f, config.world_size_z);
    return {u, v};
}

std::optional<VulkanTrackMask> VulkanTrackMask::create(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    std::span<const std::uint8_t> vertexSpirv,
    std::span<const std::uint8_t> fragmentSpirv,
    const TrackMaskConfig& config,
    std::string& error
) {
    error.clear();
    if (physicalDevice == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanTrackMask: physicalDevice or device handle is null.";
        return std::nullopt;
    }
    if (config.resolution == 0 || config.frames_in_flight == 0 || config.max_segments_per_frame == 0) {
        error = "Cannot create VulkanTrackMask: invalid config dimensions or frame count.";
        return std::nullopt;
    }
    if (vertexSpirv.empty() || fragmentSpirv.empty() ||
        (vertexSpirv.size() % 4) != 0 || (fragmentSpirv.size() % 4) != 0) {
        error = "Cannot create VulkanTrackMask: invalid SPIR-V bytecode.";
        return std::nullopt;
    }

    std::string capReport;
    const auto formatSel = selectTrackMaskFormat(physicalDevice, capReport, config.use_rgba8_format);
    if (!formatSel.has_value()) {
        error = "No suitable format for VulkanTrackMask: " + capReport;
        return std::nullopt;
    }

    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView imageView = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkShaderModule vertModule = VK_NULL_HANDLE;
    VkShaderModule fragModule = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline decayPipeline = VK_NULL_HANDLE;

    auto cleanup = [&]() {
        if (decayPipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, decayPipeline, nullptr);
        if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
        if (pipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        if (fragModule != VK_NULL_HANDLE) vkDestroyShaderModule(device, fragModule, nullptr);
        if (vertModule != VK_NULL_HANDLE) vkDestroyShaderModule(device, vertModule, nullptr);
        if (sampler != VK_NULL_HANDLE) vkDestroySampler(device, sampler, nullptr);
        if (imageView != VK_NULL_HANDLE) vkDestroyImageView(device, imageView, nullptr);
        if (memory != VK_NULL_HANDLE) vkFreeMemory(device, memory, nullptr);
        if (image != VK_NULL_HANDLE) vkDestroyImage(device, image, nullptr);
    };

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = formatSel->format;
    imageInfo.extent = VkExtent3D{config.resolution, config.resolution, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(device, &imageInfo, nullptr, &image) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateImage failed for VulkanTrackMask.";
        return std::nullopt;
    }

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(device, image, &memReq);
    const auto memType = findMemoryType(
        physicalDevice,
        memReq.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );
    if (!memType.has_value()) {
        cleanup();
        error = "Failed to find device-local memory type for VulkanTrackMask.";
        return std::nullopt;
    }

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = *memType;
    if (vkAllocateMemory(device, &allocInfo, nullptr, &memory) != VK_SUCCESS) {
        cleanup();
        error = "vkAllocateMemory failed for VulkanTrackMask.";
        return std::nullopt;
    }
    if (vkBindImageMemory(device, image, memory, 0) != VK_SUCCESS) {
        cleanup();
        error = "vkBindImageMemory failed for VulkanTrackMask.";
        return std::nullopt;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = formatSel->format;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;
    if (vkCreateImageView(device, &viewInfo, nullptr, &imageView) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateImageView failed for VulkanTrackMask.";
        return std::nullopt;
    }

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = config.use_overwrite_blend ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    samplerInfo.minFilter = config.use_overwrite_blend ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    samplerInfo.maxLod = 0.0f;
    if (vkCreateSampler(device, &samplerInfo, nullptr, &sampler) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateSampler failed for VulkanTrackMask.";
        return std::nullopt;
    }

    VkShaderModuleCreateInfo vertInfo{};
    vertInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vertInfo.codeSize = vertexSpirv.size();
    vertInfo.pCode = reinterpret_cast<const std::uint32_t*>(vertexSpirv.data());
    if (vkCreateShaderModule(device, &vertInfo, nullptr, &vertModule) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateShaderModule failed for track_mask.vert.";
        return std::nullopt;
    }

    VkShaderModuleCreateInfo fragInfo{};
    fragInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fragInfo.codeSize = fragmentSpirv.size();
    fragInfo.pCode = reinterpret_cast<const std::uint32_t*>(fragmentSpirv.data());
    if (vkCreateShaderModule(device, &fragInfo, nullptr, &fragModule) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateShaderModule failed for track_mask.frag.";
        return std::nullopt;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(TrackMaskPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
        cleanup();
        error = "vkCreatePipelineLayout failed for VulkanTrackMask.";
        return std::nullopt;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(TrackMaskVertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 4> attrs{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TrackMaskVertex, world_x)};
    attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TrackMaskVertex, compaction)};
    attrs[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TrackMaskVertex, local_u)};
    attrs[3] = {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TrackMaskVertex, dir_x)};

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attrs.size());
    vertexInput.pVertexAttributeDescriptions = attrs.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // Deliberate blending strategy: VK_BLEND_OP_MAX preserves existing marks
    // and prevents unbounded alpha accumulation when stationary/slow, though
    // repeated passes over the exact same texel will not grow stronger than
    // the maximum intensity of any single pass.
    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.blendEnable = config.use_overwrite_blend ? VK_FALSE : VK_TRUE;
    colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    colorBlendAttachment.colorBlendOp = VK_BLEND_OP_MAX;
    colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_MAX;
    colorBlendAttachment.colorWriteMask = config.use_rgba8_format
        ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT)
        : (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT);

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    static constexpr std::array<VkDynamicState, 2> kDynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = static_cast<std::uint32_t>(kDynamicStates.size());
    dynamicState.pDynamicStates = kDynamicStates.data();

    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachmentFormats = &formatSel->format;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.pNext = &renderingInfo;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = stages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;

    if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateGraphicsPipelines failed for VulkanTrackMask.";
        return std::nullopt;
    }

    if (!config.use_overwrite_blend) {
        VkPipelineColorBlendAttachmentState decayBlend = colorBlendAttachment;
        decayBlend.blendEnable = VK_TRUE;
        decayBlend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        decayBlend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        decayBlend.colorBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT;
        decayBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        decayBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        decayBlend.alphaBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT;
        VkPipelineColorBlendStateCreateInfo decayBlendState = colorBlending;
        decayBlendState.pAttachments = &decayBlend;
        VkGraphicsPipelineCreateInfo decayInfo = pipelineInfo;
        decayInfo.pColorBlendState = &decayBlendState;
        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &decayInfo, nullptr, &decayPipeline) != VK_SUCCESS) {
            cleanup();
            error = "vkCreateGraphicsPipelines (decay) failed for VulkanTrackMask.";
            return std::nullopt;
        }
    }

    // Shader modules are no longer needed once pipeline is created.
    vkDestroyShaderModule(device, fragModule, nullptr);
    fragModule = VK_NULL_HANDLE;
    vkDestroyShaderModule(device, vertModule, nullptr);
    vertModule = VK_NULL_HANDLE;

    const VkDeviceSize vbSize =
        static_cast<VkDeviceSize>(config.max_segments_per_frame) * 6 * sizeof(TrackMaskVertex);
    std::vector<VulkanBuffer> frameVbs;
    frameVbs.reserve(config.frames_in_flight);
    for (std::uint32_t i = 0; i < config.frames_in_flight; ++i) {
        auto vb = VulkanBuffer::create(
            physicalDevice,
            device,
            vbSize,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            error
        );
        if (!vb.has_value()) {
            cleanup();
            return std::nullopt;
        }
        frameVbs.push_back(std::move(*vb));
    }

    return VulkanTrackMask(
        device,
        image,
        memory,
        imageView,
        sampler,
        pipelineLayout,
        pipeline,
        decayPipeline,
        std::move(frameVbs),
        formatSel->format,
        config,
        std::move(capReport)
    );
}

std::optional<VulkanTrackMask> VulkanTrackMask::createFromFiles(
    const VulkanDevice& device,
    const std::filesystem::path& vertexSpirvPath,
    const std::filesystem::path& fragmentSpirvPath,
    const TrackMaskConfig& config,
    std::string& error
) {
    const auto vert = readBinaryFile(vertexSpirvPath, error);
    if (!vert.has_value()) {
        return std::nullopt;
    }
    const auto frag = readBinaryFile(fragmentSpirvPath, error);
    if (!frag.has_value()) {
        return std::nullopt;
    }
    return create(
        device.physicalDevice(),
        device.handle(),
        *vert,
        *frag,
        config,
        error
    );
}

VulkanTrackMask::VulkanTrackMask(
    VkDevice device,
    VkImage image,
    VkDeviceMemory memory,
    VkImageView imageView,
    VkSampler sampler,
    VkPipelineLayout pipelineLayout,
    VkPipeline pipeline,
    VkPipeline decayPipeline,
    std::vector<VulkanBuffer> frameVertexBuffers,
    VkFormat format,
    TrackMaskConfig config,
    std::string capabilityReport
) noexcept
    : device_(device)
    , image_(image)
    , memory_(memory)
    , image_view_(imageView)
    , sampler_(sampler)
    , pipeline_layout_(pipelineLayout)
    , pipeline_(pipeline)
    , decay_pipeline_(decayPipeline)
    , frame_vertex_buffers_(std::move(frameVertexBuffers))
    , format_(format)
    , config_(config)
    , capability_report_(std::move(capabilityReport)) {}

VulkanTrackMask::~VulkanTrackMask() {
    release();
}

VulkanTrackMask::VulkanTrackMask(VulkanTrackMask&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , image_(std::exchange(other.image_, VK_NULL_HANDLE))
    , memory_(std::exchange(other.memory_, VK_NULL_HANDLE))
    , image_view_(std::exchange(other.image_view_, VK_NULL_HANDLE))
    , sampler_(std::exchange(other.sampler_, VK_NULL_HANDLE))
    , pipeline_layout_(std::exchange(other.pipeline_layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , decay_pipeline_(std::exchange(other.decay_pipeline_, VK_NULL_HANDLE))
    , frame_vertex_buffers_(std::move(other.frame_vertex_buffers_))
    , format_(std::exchange(other.format_, VK_FORMAT_UNDEFINED))
    , config_(other.config_)
    , capability_report_(std::move(other.capability_report_))
    , current_layout_(std::exchange(other.current_layout_, VK_IMAGE_LAYOUT_UNDEFINED))
    , initialized_(std::exchange(other.initialized_, false))
    , pending_clear_(std::exchange(other.pending_clear_, true))
    , pending_snow_decay_m_(std::exchange(other.pending_snow_decay_m_, 0.0f))
    , pending_decay_norm_(std::exchange(other.pending_decay_norm_, 0.0f))
    , decay_exclude_box_(other.decay_exclude_box_)
    , pending_segments_(std::move(other.pending_segments_))
    , scratch_vertices_(std::move(other.scratch_vertices_))
    , total_segments_rasterized_(std::exchange(other.total_segments_rasterized_, 0))
    , update_pass_count_(std::exchange(other.update_pass_count_, 0)) {}

VulkanTrackMask& VulkanTrackMask::operator=(VulkanTrackMask&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        image_ = std::exchange(other.image_, VK_NULL_HANDLE);
        memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
        image_view_ = std::exchange(other.image_view_, VK_NULL_HANDLE);
        sampler_ = std::exchange(other.sampler_, VK_NULL_HANDLE);
        pipeline_layout_ = std::exchange(other.pipeline_layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        decay_pipeline_ = std::exchange(other.decay_pipeline_, VK_NULL_HANDLE);
        frame_vertex_buffers_ = std::move(other.frame_vertex_buffers_);
        format_ = std::exchange(other.format_, VK_FORMAT_UNDEFINED);
        config_ = other.config_;
        capability_report_ = std::move(other.capability_report_);
        current_layout_ = std::exchange(other.current_layout_, VK_IMAGE_LAYOUT_UNDEFINED);
        initialized_ = std::exchange(other.initialized_, false);
        pending_clear_ = std::exchange(other.pending_clear_, true);
        pending_snow_decay_m_ = std::exchange(other.pending_snow_decay_m_, 0.0f);
        pending_decay_norm_ = std::exchange(other.pending_decay_norm_, 0.0f);
        decay_exclude_box_ = other.decay_exclude_box_;
        pending_segments_ = std::move(other.pending_segments_);
        scratch_vertices_ = std::move(other.scratch_vertices_);
        total_segments_rasterized_ = std::exchange(other.total_segments_rasterized_, 0);
        update_pass_count_ = std::exchange(other.update_pass_count_, 0);
    }
    return *this;
}

void VulkanTrackMask::release() noexcept {
    frame_vertex_buffers_.clear();
    if (device_ != VK_NULL_HANDLE) {
        if (decay_pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, decay_pipeline_, nullptr);
        }
        if (pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, pipeline_, nullptr);
        }
        if (pipeline_layout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        }
        if (sampler_ != VK_NULL_HANDLE) {
            vkDestroySampler(device_, sampler_, nullptr);
        }
        if (image_view_ != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, image_view_, nullptr);
        }
        if (memory_ != VK_NULL_HANDLE) {
            vkFreeMemory(device_, memory_, nullptr);
        }
        if (image_ != VK_NULL_HANDLE) {
            vkDestroyImage(device_, image_, nullptr);
        }
    }
    device_ = VK_NULL_HANDLE;
    image_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    image_view_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
    pipeline_layout_ = VK_NULL_HANDLE;
    pipeline_ = VK_NULL_HANDLE;
    decay_pipeline_ = VK_NULL_HANDLE;
    current_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    initialized_ = false;
    pending_snow_decay_m_ = 0.0f;
    pending_decay_norm_ = 0.0f;
}

void VulkanTrackMask::enqueueSegments(std::span<const offroad::world::TireTrackSegment> segments) {
    if (segments.empty()) {
        return;
    }
    pending_segments_.insert(pending_segments_.end(), segments.begin(), segments.end());
}

void VulkanTrackMask::enqueueSnowDecay(
    float freshSnowMeters,
    const TrackDecayExcludeBox* shelterBox
) noexcept {
    if (config_.use_overwrite_blend || decay_pipeline_ == VK_NULL_HANDLE ||
        !std::isfinite(freshSnowMeters) || freshSnowMeters <= 0.0f) {
        return;
    }
    constexpr float kBuryDepthM = 0.16f;
    constexpr float kMinStepM = kBuryDepthM / 255.0f;
    pending_snow_decay_m_ += freshSnowMeters;
    if (shelterBox != nullptr && shelterBox->valid) {
        decay_exclude_box_ = *shelterBox;
    } else {
        decay_exclude_box_.valid = false;
    }
    if (pending_snow_decay_m_ >= kMinStepM) {
        const float steps = std::floor(pending_snow_decay_m_ / kMinStepM);
        const float consumedM = steps * kMinStepM;
        pending_snow_decay_m_ = std::max(0.0f, pending_snow_decay_m_ - consumedM);
        pending_decay_norm_ = std::clamp(pending_decay_norm_ + (steps / 255.0f), 0.0f, 1.0f);
    }
}

void VulkanTrackMask::requestClear() noexcept {
    pending_clear_ = true;
    pending_snow_decay_m_ = 0.0f;
    pending_decay_norm_ = 0.0f;
    pending_segments_.clear();
}

bool VulkanTrackMask::recordUpdate(
    VkCommandBuffer cmd,
    std::uint32_t frameIndex,
    std::string& error
) {
    error.clear();
    if (cmd == VK_NULL_HANDLE || image_ == VK_NULL_HANDLE || image_view_ == VK_NULL_HANDLE) {
        error = "Cannot record VulkanTrackMask update: invalid handle.";
        return false;
    }
    if (frameIndex >= frame_vertex_buffers_.size()) {
        error = "Cannot record VulkanTrackMask update: frameIndex out of range.";
        return false;
    }

    const bool needClear = !initialized_ || pending_clear_;
    const bool hasDecay = (decay_pipeline_ != VK_NULL_HANDLE && pending_decay_norm_ > 0.0f && !needClear);
    const bool hasSegments = !pending_segments_.empty();
    if (!needClear && !hasDecay && !hasSegments) {
        return true;
    }

    const VkImageLayout oldLayout = initialized_
        ? current_layout_
        : VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageMemoryBarrier toColorBarrier{};
    toColorBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toColorBarrier.srcAccessMask = 0;
    toColorBarrier.dstAccessMask =
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toColorBarrier.oldLayout = oldLayout;
    toColorBarrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toColorBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColorBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColorBarrier.image = image_;
    toColorBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toColorBarrier.subresourceRange.baseMipLevel = 0;
    toColorBarrier.subresourceRange.levelCount = 1;
    toColorBarrier.subresourceRange.baseArrayLayer = 0;
    toColorBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        cmd,
        initialized_
            ? (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
            : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toColorBarrier
    );

    VkRenderingAttachmentInfo colorAttachment{};
    colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAttachment.imageView = image_view_;
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = needClear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.clearValue.color.float32[0] = 0.0f;
    colorAttachment.clearValue.color.float32[1] = 0.0f;
    colorAttachment.clearValue.color.float32[2] = 0.0f;
    colorAttachment.clearValue.color.float32[3] = 0.0f;

    VkRenderingInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderingInfo.renderArea = VkRect2D{{0, 0}, {config_.resolution, config_.resolution}};
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachments = &colorAttachment;

    vkCmdBeginRendering(cmd, &renderingInfo);

    if (hasDecay || hasSegments) {
        const std::size_t decayReserveSegs = hasDecay ? 4u : 0u;
        const std::size_t maxSegCap = (config_.max_segments_per_frame > decayReserveSegs)
            ? (config_.max_segments_per_frame - decayReserveSegs)
            : 0u;
        const std::size_t count = hasSegments ? std::min(pending_segments_.size(), maxSegCap) : 0u;
        scratch_vertices_.clear();
        scratch_vertices_.reserve(decayReserveSegs * 6u + count * 6u);

        std::uint32_t decayVertCount = 0u;
        if (hasDecay) {
            const float decayVal = std::clamp(pending_decay_norm_, 0.0f, 1.0f);
            auto pushDecayQuadXZ = [&](float x0, float z0, float x1, float z1,
                                       float x2, float z2, float x3, float z3) {
                const TrackMaskVertex v0{x0, z0, decayVal, decayVal, 0.0f, 0.0f, 0.5f, 0.0f};
                const TrackMaskVertex v1{x1, z1, decayVal, decayVal, 0.0f, 0.0f, 0.5f, 0.0f};
                const TrackMaskVertex v2{x2, z2, decayVal, decayVal, 0.0f, 0.0f, 0.5f, 0.0f};
                const TrackMaskVertex v3{x3, z3, decayVal, decayVal, 0.0f, 0.0f, 0.5f, 0.0f};
                scratch_vertices_.push_back(v0);
                scratch_vertices_.push_back(v1);
                scratch_vertices_.push_back(v2);
                scratch_vertices_.push_back(v0);
                scratch_vertices_.push_back(v2);
                scratch_vertices_.push_back(v3);
            };

            if (decay_exclude_box_.valid &&
                decay_exclude_box_.half_width_m > 0.05f &&
                decay_exclude_box_.half_length_m > 0.05f) {
                const float S = std::max(config_.world_size_x, config_.world_size_z) * 1.5f;
                const float hw = decay_exclude_box_.half_width_m;
                const float hl = decay_exclude_box_.half_length_m;
                const float cx = decay_exclude_box_.center_xz[0];
                const float cz = decay_exclude_box_.center_xz[1];
                const auto rx = decay_exclude_box_.right_xz[0];
                const auto rz = decay_exclude_box_.right_xz[1];
                const auto fx = decay_exclude_box_.forward_xz[0];
                const auto fz = decay_exclude_box_.forward_xz[1];
                auto pt = [&](float u, float v, float& ox, float& oz) {
                    ox = cx + rx * u + fx * v;
                    oz = cz + rz * u + fz * v;
                };
                auto pushUVQuad = [&](float u0, float u1, float v0, float v1) {
                    float x0, z0, x1, z1, x2, z2, x3, z3;
                    pt(u0, v0, x0, z0);
                    pt(u1, v0, x1, z1);
                    pt(u1, v1, x2, z2);
                    pt(u0, v1, x3, z3);
                    pushDecayQuadXZ(x0, z0, x1, z1, x2, z2, x3, z3);
                };
                pushUVQuad(-S, -hw, -S, S);
                pushUVQuad(hw, S, -S, S);
                pushUVQuad(-hw, hw, hl, S);
                pushUVQuad(-hw, hw, -S, -hl);
            } else {
                const float x0 = config_.world_min_x;
                const float z0 = config_.world_min_z;
                const float x1 = x0 + config_.world_size_x;
                const float z1 = z0 + config_.world_size_z;
                pushDecayQuadXZ(x0, z0, x1, z0, x1, z1, x0, z1);
            }
            decayVertCount = static_cast<std::uint32_t>(scratch_vertices_.size());
            pending_decay_norm_ = 0.0f;
        }

        for (std::size_t i = 0; i < count; ++i) {
            appendTrackMaskQuadVertices(pending_segments_[i], scratch_vertices_);
        }
        const std::uint32_t segVertCount =
            static_cast<std::uint32_t>(scratch_vertices_.size()) - decayVertCount;

        const std::span<const std::uint8_t> byteSpan(
            reinterpret_cast<const std::uint8_t*>(scratch_vertices_.data()),
            scratch_vertices_.size() * sizeof(TrackMaskVertex)
        );
        if (!frame_vertex_buffers_[frameIndex].uploadHostDataPersistent(byteSpan, error)) {
            vkCmdEndRendering(cmd);
            return false;
        }

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(config_.resolution);
        viewport.height = static_cast<float>(config_.resolution);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(cmd, 0, 1, &viewport);

        VkRect2D scissor{{0, 0}, {config_.resolution, config_.resolution}};
        vkCmdSetScissor(cmd, 0, 1, &scissor);

        const TrackMaskPushConstants pc{
            config_.world_min_x,
            config_.world_min_z,
            1.0f / std::max(1.0e-3f, config_.world_size_x),
            1.0f / std::max(1.0e-3f, config_.world_size_z)
        };
        vkCmdPushConstants(
            cmd,
            pipeline_layout_,
            VK_SHADER_STAGE_VERTEX_BIT,
            0,
            sizeof(TrackMaskPushConstants),
            &pc
        );

        const VkBuffer vb = frame_vertex_buffers_[frameIndex].handle();
        const VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);

        if (decayVertCount > 0u) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, decay_pipeline_);
            vkCmdDraw(cmd, decayVertCount, 1, 0, 0);
        }
        if (segVertCount > 0u) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
            vkCmdDraw(cmd, segVertCount, 1, decayVertCount, 0);
        }

        if (count > 0u) {
            pending_segments_.erase(
                pending_segments_.begin(),
                pending_segments_.begin() + static_cast<std::ptrdiff_t>(count)
            );
            total_segments_rasterized_ += count;
        }
    }

    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier toShaderReadBarrier{};
    toShaderReadBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toShaderReadBarrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toShaderReadBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toShaderReadBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toShaderReadBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShaderReadBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderReadBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderReadBarrier.image = image_;
    toShaderReadBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toShaderReadBarrier.subresourceRange.baseMipLevel = 0;
    toShaderReadBarrier.subresourceRange.levelCount = 1;
    toShaderReadBarrier.subresourceRange.baseArrayLayer = 0;
    toShaderReadBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toShaderReadBarrier
    );

    current_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    initialized_ = true;
    pending_clear_ = false;
    ++update_pass_count_;
    return true;
}

std::optional<TrackMaskDebugStats> VulkanTrackMask::debugReadbackStats(
    VkPhysicalDevice physicalDevice,
    VkQueue queue,
    VkCommandPool commandPool,
    std::string& error
) const {
    error.clear();
    if (!initialized_ || current_layout_ != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        error = "Cannot read back VulkanTrackMask before initialization.";
        return std::nullopt;
    }

    std::size_t bytesPerPixel = 2;
    if (format_ == VK_FORMAT_R8G8B8A8_UNORM || format_ == VK_FORMAT_R16G16_UNORM ||
        format_ == VK_FORMAT_R16G16_SFLOAT) {
        bytesPerPixel = 4;
    }
    const VkDeviceSize bufferSize =
        static_cast<VkDeviceSize>(config_.resolution) *
        static_cast<VkDeviceSize>(config_.resolution) *
        static_cast<VkDeviceSize>(bytesPerPixel);

    auto staging = VulkanBuffer::create(
        physicalDevice,
        device_,
        bufferSize,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        error
    );
    if (!staging.has_value()) {
        return std::nullopt;
    }

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &allocInfo, &cmd) != VK_SUCCESS) {
        error = "vkAllocateCommandBuffers failed in debugReadbackStats.";
        return std::nullopt;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    VkImageMemoryBarrier toTransferSrc{};
    toTransferSrc.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toTransferSrc.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toTransferSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    toTransferSrc.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toTransferSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toTransferSrc.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransferSrc.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransferSrc.image = image_;
    toTransferSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toTransferSrc
    );

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {config_.resolution, config_.resolution, 1};
    vkCmdCopyImageToBuffer(
        cmd,
        image_,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        staging->handle(),
        1,
        &region
    );

    VkImageMemoryBarrier toShaderRead{};
    toShaderRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toShaderRead.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    toShaderRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toShaderRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toShaderRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShaderRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.image = image_;
    toShaderRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toShaderRead
    );

    vkEndCommandBuffer(cmd);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    if (vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS ||
        vkQueueWaitIdle(queue) != VK_SUCCESS) {
        vkFreeCommandBuffers(device_, commandPool, 1, &cmd);
        error = "Queue submit/wait failed in debugReadbackStats.";
        return std::nullopt;
    }
    vkFreeCommandBuffers(device_, commandPool, 1, &cmd);

    void* mapped = nullptr;
    if (vkMapMemory(device_, staging->memory(), 0, bufferSize, 0, &mapped) != VK_SUCCESS || !mapped) {
        error = "vkMapMemory failed in debugReadbackStats.";
        return std::nullopt;
    }

    TrackMaskDebugStats stats{};
    stats.width = config_.resolution;
    stats.height = config_.resolution;
    stats.format = format_;

    const std::size_t texelCount =
        static_cast<std::size_t>(config_.resolution) * config_.resolution;
    const auto* bytes = static_cast<const std::uint8_t*>(mapped);
    if (format_ == VK_FORMAT_R8G8_UNORM || format_ == VK_FORMAT_R8G8B8A8_UNORM) {
        for (std::size_t i = 0; i < texelCount; ++i) {
            const std::uint8_t r = bytes[i * bytesPerPixel + 0];
            const std::uint8_t g = bytes[i * bytesPerPixel + 1];
            if (r > 0 || g > 0) {
                ++stats.non_zero_texels;
            }
            if (r > 0) {
                ++stats.r_non_zero_texels;
                stats.max_r = std::max(stats.max_r, static_cast<float>(r) / 255.0f);
            }
            if (g > 0) {
                ++stats.g_non_zero_texels;
                stats.max_g = std::max(stats.max_g, static_cast<float>(g) / 255.0f);
            }
        }
    }

    vkUnmapMemory(device_, staging->memory());
    return stats;
}

VkImage VulkanTrackMask::image() const noexcept { return image_; }
VkImageView VulkanTrackMask::imageView() const noexcept { return image_view_; }
VkSampler VulkanTrackMask::sampler() const noexcept { return sampler_; }
VkFormat VulkanTrackMask::format() const noexcept { return format_; }
VkExtent2D VulkanTrackMask::extent() const noexcept { return {config_.resolution, config_.resolution}; }
VkImageLayout VulkanTrackMask::currentLayout() const noexcept { return current_layout_; }
bool VulkanTrackMask::isInitialized() const noexcept { return initialized_; }
bool VulkanTrackMask::hasPendingWork() const noexcept {
    return !initialized_ || pending_clear_ || pending_decay_norm_ > 0.0f || !pending_segments_.empty();
}
std::size_t VulkanTrackMask::pendingSegmentCount() const noexcept { return pending_segments_.size(); }
std::size_t VulkanTrackMask::totalSegmentsRasterized() const noexcept { return total_segments_rasterized_; }
std::uint64_t VulkanTrackMask::updatePassCount() const noexcept { return update_pass_count_; }
const TrackMaskConfig& VulkanTrackMask::config() const noexcept { return config_; }
const std::string& VulkanTrackMask::capabilityReport() const noexcept { return capability_report_; }

} // namespace offroad::renderer
