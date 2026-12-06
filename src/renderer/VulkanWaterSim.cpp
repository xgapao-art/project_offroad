#include "renderer/VulkanWaterSim.hpp"

#include "renderer/VulkanBuffer.hpp"
#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDevice.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>
#include <vector>

namespace offroad::renderer {
namespace {

bool readSpirvBytes(
    const std::filesystem::path& path,
    std::vector<std::uint8_t>& outBytes,
    std::string& error
) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        error = "Failed to open SPIR-V shader file '" + path.string() + "'.";
        return false;
    }
    const std::ifstream::pos_type endPos = file.tellg();
    if (endPos <= 0) {
        error = "SPIR-V shader file '" + path.string() + "' is empty.";
        return false;
    }
    outBytes.resize(static_cast<std::size_t>(endPos));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), endPos)) {
        error = "Failed to read SPIR-V shader file '" + path.string() + "'.";
        return false;
    }
    return true;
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

std::optional<VkFormat> selectWaveFormat(VkPhysicalDevice physicalDevice) noexcept {
    static constexpr std::array<VkFormat, 2> kCandidates = {
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R32G32B32A32_SFLOAT
    };
    constexpr VkFormatFeatureFlags kReq =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;

    for (VkFormat fmt : kCandidates) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(physicalDevice, fmt, &props);
        if ((props.optimalTilingFeatures & kReq) == kReq) {
            return fmt;
        }
    }
    return std::nullopt;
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

struct ScopedShaderModule {
    VkDevice device = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    ~ScopedShaderModule() {
        if (device != VK_NULL_HANDLE && module != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, module, nullptr);
        }
    }
};

float safeFinite(float v, float fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

} // namespace

std::optional<VulkanWaterSim> VulkanWaterSim::createFromFiles(
    const VulkanDevice& device,
    const std::filesystem::path& vertSpirvPath,
    const std::filesystem::path& fragSpirvPath,
    const WaterSimConfig& config,
    std::string& error
) {
    std::vector<std::uint8_t> vertBytes;
    if (!readSpirvBytes(vertSpirvPath, vertBytes, error)) {
        return std::nullopt;
    }
    std::vector<std::uint8_t> fragBytes;
    if (!readSpirvBytes(fragSpirvPath, fragBytes, error)) {
        return std::nullopt;
    }
    return create(device.physicalDevice(), device.handle(), vertBytes, fragBytes, config, error);
}

std::optional<VulkanWaterSim> VulkanWaterSim::create(
    VkPhysicalDevice physicalDevice,
    VkDevice device,
    std::span<const std::uint8_t> vertSpirv,
    std::span<const std::uint8_t> fragSpirv,
    const WaterSimConfig& config,
    std::string& error
) {
    error.clear();
    if (physicalDevice == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanWaterSim: null physicalDevice or device.";
        return std::nullopt;
    }
    if (config.resolution == 0 || config.world_size_x <= 0.0f || config.world_size_z <= 0.0f) {
        error = "Cannot create VulkanWaterSim: invalid resolution or world bounds.";
        return std::nullopt;
    }
    if (vertSpirv.empty() || (vertSpirv.size() % 4) != 0 ||
        fragSpirv.empty() || (fragSpirv.size() % 4) != 0) {
        error = "Cannot create VulkanWaterSim: invalid SPIR-V byte size.";
        return std::nullopt;
    }

    const auto fmtOpt = selectWaveFormat(physicalDevice);
    if (!fmtOpt) {
        error = "VulkanWaterSim: device does not support R16G16_SFLOAT or R16G16B16A16_SFLOAT color+sampled+linear.";
        return std::nullopt;
    }

    VulkanWaterSim sim;
    sim.device_ = device;
    sim.config_ = config;
    sim.format_ = *fmtOpt;

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);

    for (std::size_t i = 0; i < 2; ++i) {
        VkImageCreateInfo imgInfo{};
        imgInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imgInfo.imageType = VK_IMAGE_TYPE_2D;
        imgInfo.format = sim.format_;
        imgInfo.extent = VkExtent3D{config.resolution, config.resolution, 1};
        imgInfo.mipLevels = 1;
        imgInfo.arrayLayers = 1;
        imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imgInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(device, &imgInfo, nullptr, &sim.wave_images_[i]) != VK_SUCCESS) {
            error = "vkCreateImage failed for VulkanWaterSim.";
            return std::nullopt;
        }

        VkMemoryRequirements memReqs{};
        vkGetImageMemoryRequirements(device, sim.wave_images_[i], &memReqs);
        const auto memType = findDeviceLocalMemoryType(memProps, memReqs.memoryTypeBits);
        if (!memType) {
            error = "Failed to find device-local memory type for VulkanWaterSim.";
            return std::nullopt;
        }

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memReqs.size;
        allocInfo.memoryTypeIndex = *memType;
        if (vkAllocateMemory(device, &allocInfo, nullptr, &sim.wave_memories_[i]) != VK_SUCCESS ||
            vkBindImageMemory(device, sim.wave_images_[i], sim.wave_memories_[i], 0) != VK_SUCCESS) {
            error = "Memory allocation/bind failed for VulkanWaterSim.";
            return std::nullopt;
        }

        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = sim.wave_images_[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = sim.format_;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device, &viewInfo, nullptr, &sim.wave_views_[i]) != VK_SUCCESS) {
            error = "vkCreateImageView failed for VulkanWaterSim.";
            return std::nullopt;
        }
    }

    VkSamplerCreateInfo sampInfo{};
    sampInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampInfo.magFilter = VK_FILTER_LINEAR;
    sampInfo.minFilter = VK_FILTER_LINEAR;
    sampInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(device, &sampInfo, nullptr, &sim.sampler_) != VK_SUCCESS) {
        error = "vkCreateSampler failed for VulkanWaterSim.";
        return std::nullopt;
    }

    // Static water depth map (R32_SFLOAT, rest_water_level - terrain_height) for shoreline BCs
    {
        VkImageCreateInfo dImgInfo{};
        dImgInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        dImgInfo.imageType = VK_IMAGE_TYPE_2D;
        dImgInfo.format = VK_FORMAT_R32_SFLOAT;
        dImgInfo.extent = VkExtent3D{config.resolution, config.resolution, 1};
        dImgInfo.mipLevels = 1;
        dImgInfo.arrayLayers = 1;
        dImgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        dImgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        dImgInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        dImgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        dImgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(device, &dImgInfo, nullptr, &sim.depth_image_) != VK_SUCCESS) {
            error = "vkCreateImage failed for VulkanWaterSim depth map.";
            return std::nullopt;
        }

        VkMemoryRequirements dMemReqs{};
        vkGetImageMemoryRequirements(device, sim.depth_image_, &dMemReqs);
        const auto dMemType = findDeviceLocalMemoryType(memProps, dMemReqs.memoryTypeBits);
        if (!dMemType) {
            error = "Failed to find device-local memory type for VulkanWaterSim depth map.";
            return std::nullopt;
        }

        VkMemoryAllocateInfo dAllocInfo{};
        dAllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        dAllocInfo.allocationSize = dMemReqs.size;
        dAllocInfo.memoryTypeIndex = *dMemType;
        if (vkAllocateMemory(device, &dAllocInfo, nullptr, &sim.depth_memory_) != VK_SUCCESS ||
            vkBindImageMemory(device, sim.depth_image_, sim.depth_memory_, 0) != VK_SUCCESS) {
            error = "Memory allocation/bind failed for VulkanWaterSim depth map.";
            return std::nullopt;
        }

        VkImageViewCreateInfo dViewInfo{};
        dViewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        dViewInfo.image = sim.depth_image_;
        dViewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        dViewInfo.format = VK_FORMAT_R32_SFLOAT;
        dViewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device, &dViewInfo, nullptr, &sim.depth_view_) != VK_SUCCESS) {
            error = "vkCreateImageView failed for VulkanWaterSim depth map.";
            return std::nullopt;
        }

        VkSamplerCreateInfo dSampInfo{};
        dSampInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        dSampInfo.magFilter = VK_FILTER_NEAREST;
        dSampInfo.minFilter = VK_FILTER_NEAREST;
        dSampInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        dSampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        dSampInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        dSampInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(device, &dSampInfo, nullptr, &sim.depth_sampler_) != VK_SUCCESS) {
            error = "vkCreateSampler failed for VulkanWaterSim depth map.";
            return std::nullopt;
        }
    }

    std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dslInfo{};
    dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslInfo.bindingCount = static_cast<std::uint32_t>(bindings.size());
    dslInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device, &dslInfo, nullptr, &sim.desc_layout_) != VK_SUCCESS) {
        error = "vkCreateDescriptorSetLayout failed for VulkanWaterSim.";
        return std::nullopt;
    }

    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 2;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &sim.desc_pool_) != VK_SUCCESS) {
        error = "vkCreateDescriptorPool failed for VulkanWaterSim.";
        return std::nullopt;
    }

    const std::array<VkDescriptorSetLayout, 2> layouts{sim.desc_layout_, sim.desc_layout_};
    VkDescriptorSetAllocateInfo allocSetInfo{};
    allocSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocSetInfo.descriptorPool = sim.desc_pool_;
    allocSetInfo.descriptorSetCount = 2;
    allocSetInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(device, &allocSetInfo, sim.desc_sets_.data()) != VK_SUCCESS) {
        error = "vkAllocateDescriptorSets failed for VulkanWaterSim.";
        return std::nullopt;
    }

    for (std::size_t i = 0; i < 2; ++i) {
        VkDescriptorImageInfo imgDesc{sim.sampler_, sim.wave_views_[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo depthDesc{sim.depth_sampler_, sim.depth_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        std::array<VkWriteDescriptorSet, 2> writes{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = sim.desc_sets_[i];
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &imgDesc;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = sim.desc_sets_[i];
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[1].pImageInfo = &depthDesc;
        vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    auto createMod = [&](std::span<const std::uint8_t> spv, VkShaderModule& outMod) -> bool {
        std::vector<std::uint32_t> aligned(spv.size() / 4);
        std::memcpy(aligned.data(), spv.data(), spv.size());
        VkShaderModuleCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = spv.size();
        ci.pCode = aligned.data();
        return vkCreateShaderModule(device, &ci, nullptr, &outMod) == VK_SUCCESS;
    };

    VkShaderModule vertMod = VK_NULL_HANDLE;
    VkShaderModule fragMod = VK_NULL_HANDLE;
    if (!createMod(vertSpirv, vertMod) || !createMod(fragSpirv, fragMod)) {
        error = "vkCreateShaderModule failed for VulkanWaterSim.";
        return std::nullopt;
    }
    ScopedShaderModule vertGuard{device, vertMod};
    ScopedShaderModule fragGuard{device, fragMod};

    VkPushConstantRange pcRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(WaterSimPushConstants)};
    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &sim.desc_layout_;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(device, &plInfo, nullptr, &sim.pipeline_layout_) != VK_SUCCESS) {
        error = "vkCreatePipelineLayout failed for VulkanWaterSim.";
        return std::nullopt;
    }

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertMod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragMod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vpState{};
    vpState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vpState.viewportCount = 1;
    vpState.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rast{};
    rast.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rast.polygonMode = VK_POLYGON_MODE_FILL;
    rast.cullMode = VK_CULL_MODE_NONE;
    rast.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cbAtt{};
    cbAtt.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cbAtt;
    static constexpr std::array<VkDynamicState, 2> kDyn{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = kDyn.data();

    VkPipelineRenderingCreateInfo rend{};
    rend.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend.colorAttachmentCount = 1;
    rend.pColorAttachmentFormats = &sim.format_;

    VkGraphicsPipelineCreateInfo gpInfo{};
    gpInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpInfo.pNext = &rend;
    gpInfo.stageCount = 2;
    gpInfo.pStages = stages.data();
    gpInfo.pVertexInputState = &vi;
    gpInfo.pInputAssemblyState = &ia;
    gpInfo.pViewportState = &vpState;
    gpInfo.pRasterizationState = &rast;
    gpInfo.pMultisampleState = &ms;
    gpInfo.pColorBlendState = &cb;
    gpInfo.pDynamicState = &dyn;
    gpInfo.layout = sim.pipeline_layout_;
    if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpInfo, nullptr, &sim.pipeline_) != VK_SUCCESS) {
        error = "vkCreateGraphicsPipelines failed for VulkanWaterSim.";
        return std::nullopt;
    }

    return sim;
}

VulkanWaterSim::~VulkanWaterSim() {
    release();
}

VulkanWaterSim::VulkanWaterSim(VulkanWaterSim&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , config_(other.config_)
    , format_(std::exchange(other.format_, VK_FORMAT_UNDEFINED))
    , wave_images_(std::exchange(other.wave_images_, {VK_NULL_HANDLE, VK_NULL_HANDLE}))
    , wave_memories_(std::exchange(other.wave_memories_, {VK_NULL_HANDLE, VK_NULL_HANDLE}))
    , wave_views_(std::exchange(other.wave_views_, {VK_NULL_HANDLE, VK_NULL_HANDLE}))
    , depth_image_(std::exchange(other.depth_image_, VK_NULL_HANDLE))
    , depth_memory_(std::exchange(other.depth_memory_, VK_NULL_HANDLE))
    , depth_view_(std::exchange(other.depth_view_, VK_NULL_HANDLE))
    , depth_sampler_(std::exchange(other.depth_sampler_, VK_NULL_HANDLE))
    , sampler_(std::exchange(other.sampler_, VK_NULL_HANDLE))
    , desc_pool_(std::exchange(other.desc_pool_, VK_NULL_HANDLE))
    , desc_layout_(std::exchange(other.desc_layout_, VK_NULL_HANDLE))
    , desc_sets_(std::exchange(other.desc_sets_, {VK_NULL_HANDLE, VK_NULL_HANDLE}))
    , pipeline_layout_(std::exchange(other.pipeline_layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , read_index_(std::exchange(other.read_index_, 0))
    , initialized_(std::exchange(other.initialized_, false))
    , depth_initialized_(std::exchange(other.depth_initialized_, false))
    , pending_clear_(std::exchange(other.pending_clear_, true))
    , accumulator_sec_(std::exchange(other.accumulator_sec_, 0.0f))
    , input_(other.input_) {}

VulkanWaterSim& VulkanWaterSim::operator=(VulkanWaterSim&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        config_ = other.config_;
        format_ = std::exchange(other.format_, VK_FORMAT_UNDEFINED);
        wave_images_ = std::exchange(other.wave_images_, {VK_NULL_HANDLE, VK_NULL_HANDLE});
        wave_memories_ = std::exchange(other.wave_memories_, {VK_NULL_HANDLE, VK_NULL_HANDLE});
        wave_views_ = std::exchange(other.wave_views_, {VK_NULL_HANDLE, VK_NULL_HANDLE});
        depth_image_ = std::exchange(other.depth_image_, VK_NULL_HANDLE);
        depth_memory_ = std::exchange(other.depth_memory_, VK_NULL_HANDLE);
        depth_view_ = std::exchange(other.depth_view_, VK_NULL_HANDLE);
        depth_sampler_ = std::exchange(other.depth_sampler_, VK_NULL_HANDLE);
        sampler_ = std::exchange(other.sampler_, VK_NULL_HANDLE);
        desc_pool_ = std::exchange(other.desc_pool_, VK_NULL_HANDLE);
        desc_layout_ = std::exchange(other.desc_layout_, VK_NULL_HANDLE);
        desc_sets_ = std::exchange(other.desc_sets_, {VK_NULL_HANDLE, VK_NULL_HANDLE});
        pipeline_layout_ = std::exchange(other.pipeline_layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        read_index_ = std::exchange(other.read_index_, 0);
        initialized_ = std::exchange(other.initialized_, false);
        depth_initialized_ = std::exchange(other.depth_initialized_, false);
        pending_clear_ = std::exchange(other.pending_clear_, true);
        accumulator_sec_ = std::exchange(other.accumulator_sec_, 0.0f);
        input_ = other.input_;
    }
    return *this;
}

void VulkanWaterSim::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device_, pipeline_, nullptr);
        if (pipeline_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
        if (desc_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, desc_layout_, nullptr);
        if (sampler_ != VK_NULL_HANDLE) vkDestroySampler(device_, sampler_, nullptr);
        if (depth_sampler_ != VK_NULL_HANDLE) vkDestroySampler(device_, depth_sampler_, nullptr);
        if (depth_view_ != VK_NULL_HANDLE) vkDestroyImageView(device_, depth_view_, nullptr);
        if (depth_memory_ != VK_NULL_HANDLE) vkFreeMemory(device_, depth_memory_, nullptr);
        if (depth_image_ != VK_NULL_HANDLE) vkDestroyImage(device_, depth_image_, nullptr);
        for (std::size_t i = 0; i < 2; ++i) {
            if (wave_views_[i] != VK_NULL_HANDLE) vkDestroyImageView(device_, wave_views_[i], nullptr);
            if (wave_memories_[i] != VK_NULL_HANDLE) vkFreeMemory(device_, wave_memories_[i], nullptr);
            if (wave_images_[i] != VK_NULL_HANDLE) vkDestroyImage(device_, wave_images_[i], nullptr);
        }
    }
    device_ = VK_NULL_HANDLE;
    initialized_ = false;
    depth_initialized_ = false;
}

bool VulkanWaterSim::uploadTerrainDepthMap(
    const VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::world::TerrainData& terrain,
    std::string& error
) {
    error.clear();
    if (device_ == VK_NULL_HANDLE || depth_image_ == VK_NULL_HANDLE || !terrain.isValid()) {
        error = "Cannot upload terrain depth map: invalid VulkanWaterSim or TerrainData.";
        return false;
    }

    const std::uint32_t res = config_.resolution;
    std::vector<float> depths(static_cast<std::size_t>(res) * static_cast<std::size_t>(res), 0.0f);
    for (std::uint32_t iz = 0; iz < res; ++iz) {
        const float v = (static_cast<float>(iz) + 0.5f) / static_cast<float>(res);
        const float wz = config_.world_min_z + v * config_.world_size_z;
        const std::size_t row = static_cast<std::size_t>(iz) * static_cast<std::size_t>(res);
        for (std::uint32_t ix = 0; ix < res; ++ix) {
            const float u = (static_cast<float>(ix) + 0.5f) / static_cast<float>(res);
            const float wx = config_.world_min_x + u * config_.world_size_x;
            const float d = config_.water_level_y - terrain.sampleHeight(wx, wz);
            depths[row + static_cast<std::size_t>(ix)] = (d > 0.0f) ? d : 0.0f;
        }
    }

    const auto byteSpan = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(depths.data()),
        depths.size() * sizeof(float)
    );
    auto staging = VulkanBuffer::createHostVisibleWithData(
        device,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        byteSpan
    );
    if (staging.status != BufferUploadStatus::Succeeded || !staging.buffer) {
        error = "Failed to create staging buffer for water depth map: " + staging.error;
        return false;
    }

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = commandPool.handle();
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &allocInfo, &cmd) != VK_SUCCESS) {
        error = "vkAllocateCommandBuffers failed for water depth map upload.";
        return false;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    transitionImage(
        cmd,
        depth_image_,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
    );

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = VkExtent3D{res, res, 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer->handle(), depth_image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    transitionImage(
        cmd,
        depth_image_,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    );

    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;
    if (vkQueueSubmit(device.graphicsQueue(), 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS ||
        vkQueueWaitIdle(device.graphicsQueue()) != VK_SUCCESS) {
        vkFreeCommandBuffers(device_, commandPool.handle(), 1, &cmd);
        error = "vkQueueSubmit/WaitIdle failed for water depth map upload.";
        return false;
    }
    vkFreeCommandBuffers(device_, commandPool.handle(), 1, &cmd);
    depth_initialized_ = true;
    return true;
}

void VulkanWaterSim::setInteractionInput(const WaterSimInput& input) noexcept {
    input_ = input;
}

void VulkanWaterSim::requestClear() noexcept {
    pending_clear_ = true;
    accumulator_sec_ = 0.0f;
    input_ = WaterSimInput{};
}

bool VulkanWaterSim::recordUpdate(
    VkCommandBuffer cmd,
    float deltaSeconds,
    bool paused,
    std::string& error
) {
    error.clear();
    if (cmd == VK_NULL_HANDLE) {
        error = "Invalid command buffer for VulkanWaterSim::recordUpdate.";
        return false;
    }

    if (!depth_initialized_ && depth_image_ != VK_NULL_HANDLE) {
        transitionImage(
            cmd,
            depth_image_,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        const VkClearColorValue defaultDepth{{1.0f, 0.0f, 0.0f, 1.0f}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, depth_image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &defaultDepth, 1, &range);
        transitionImage(
            cmd,
            depth_image_,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        depth_initialized_ = true;
    }

    const bool needClear = !initialized_ || pending_clear_;
    if (needClear) {
        for (std::size_t i = 0; i < 2; ++i) {
            transitionImage(
                cmd,
                wave_images_[i],
                initialized_ ? (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
                             : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                0,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                initialized_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            );

            VkRenderingAttachmentInfo att{};
            att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            att.imageView = wave_views_[i];
            att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = VkRect2D{{0, 0}, {config_.resolution, config_.resolution}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &att;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdEndRendering(cmd);

            transitionImage(
                cmd,
                wave_images_[i],
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
        }
        read_index_ = 0;
        initialized_ = true;
        pending_clear_ = false;
        return true;
    }

    if (paused || !std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        return true;
    }

    accumulator_sec_ += std::min(deltaSeconds, 0.10f);
    const float fixedDt = std::max(config_.fixed_timestep_sec, 1.0f / 240.0f);
    std::uint32_t substeps = 0;

    while (accumulator_sec_ >= fixedDt && substeps < config_.max_substeps_per_frame) {
        const std::size_t srcIdx = read_index_;
        const std::size_t dstIdx = 1 - srcIdx;

        transitionImage(
            cmd,
            wave_images_[dstIdx],
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );

        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = wave_views_[dstIdx];
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = VkRect2D{{0, 0}, {config_.resolution, config_.resolution}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;
        vkCmdBeginRendering(cmd, &ri);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1, &desc_sets_[srcIdx], 0, nullptr);
        const VkViewport vp{0.0f, 0.0f, static_cast<float>(config_.resolution), static_cast<float>(config_.resolution), 0.0f, 1.0f};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        const VkRect2D sc{{0, 0}, {config_.resolution, config_.resolution}};
        vkCmdSetScissor(cmd, 0, 1, &sc);

        WaterSimPushConstants pc{};
        pc.world_bounds[0] = config_.world_min_x;
        pc.world_bounds[1] = config_.world_min_z;
        pc.world_bounds[2] = config_.world_size_x;
        pc.world_bounds[3] = config_.world_size_z;
        pc.sim_params[0] = fixedDt;
        pc.sim_params[1] = config_.wave_speed_mps;
        pc.sim_params[2] = config_.damping;
        pc.sim_params[3] = config_.water_level_y;
        if (input_.valid) {
            pc.chassis_params[0] = safeFinite(input_.chassis_center_xz[0]);
            pc.chassis_params[1] = safeFinite(input_.chassis_center_xz[1]);
            pc.chassis_params[2] = std::clamp(safeFinite(input_.chassis_submersion), 0.0f, 1.0f);
            pc.chassis_params[3] = std::max(0.0f, safeFinite(input_.chassis_speed_mps));
            for (std::size_t wi = 0; wi < 4; ++wi) {
                pc.wheel_pos_sub_speed[wi][0] = safeFinite(input_.wheels[wi].pos_xz[0]);
                pc.wheel_pos_sub_speed[wi][1] = safeFinite(input_.wheels[wi].pos_xz[1]);
                pc.wheel_pos_sub_speed[wi][2] = std::clamp(safeFinite(input_.wheels[wi].submersion), 0.0f, 1.0f);
                pc.wheel_pos_sub_speed[wi][3] = std::max(0.0f, safeFinite(input_.wheels[wi].speed_mps));
            }
            pc.bubble_params[0] = safeFinite(input_.bubble_surface_xz[0]);
            pc.bubble_params[1] = safeFinite(input_.bubble_surface_xz[1]);
            pc.bubble_params[2] = std::clamp(safeFinite(input_.bubble_surface_intensity), 0.0f, 1.0f);
            pc.bubble_params[3] = 0.0f;
        }
        vkCmdPushConstants(cmd, pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        transitionImage(
            cmd,
            wave_images_[dstIdx],
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );

        read_index_ = dstIdx;
        accumulator_sec_ -= fixedDt;
        ++substeps;
    }

    if (substeps == config_.max_substeps_per_frame && accumulator_sec_ > fixedDt) {
        accumulator_sec_ = 0.0f;
    }

    return true;
}

VkImageView VulkanWaterSim::waveImageView() const noexcept { return wave_views_[read_index_]; }
VkImageView VulkanWaterSim::previewNextWaveImageView(float deltaSeconds, bool paused) const noexcept {
    if (!initialized_ || pending_clear_) {
        return wave_views_[0];
    }
    if (paused || !std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        return wave_views_[read_index_];
    }
    const float fixedDt = std::max(config_.fixed_timestep_sec, 1.0f / 240.0f);
    float acc = accumulator_sec_ + std::min(deltaSeconds, 0.10f);
    std::uint32_t substeps = 0;
    while (acc >= fixedDt && substeps < config_.max_substeps_per_frame) {
        acc -= fixedDt;
        ++substeps;
    }
    const std::size_t nextIdx = ((substeps % 2u) != 0u) ? (1u - read_index_) : read_index_;
    return wave_views_[nextIdx];
}
VkSampler VulkanWaterSim::waveSampler() const noexcept { return sampler_; }
VkFormat VulkanWaterSim::format() const noexcept { return format_; }
const WaterSimConfig& VulkanWaterSim::config() const noexcept { return config_; }
bool VulkanWaterSim::isInitialized() const noexcept { return initialized_; }

} // namespace offroad::renderer
