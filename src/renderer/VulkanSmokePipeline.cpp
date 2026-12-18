#include "renderer/VulkanSmokePipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

namespace offroad::renderer {
namespace {

bool hasRequiredSmokeOps(const MeshPipelineOps& ops) noexcept {
    return ops.create_shader_module &&
           ops.destroy_shader_module &&
           ops.create_pipeline_layout &&
           ops.destroy_pipeline_layout &&
           ops.create_graphics_pipelines &&
           ops.destroy_pipeline;
}

std::optional<std::vector<std::uint8_t>> readSpirvFile(
    const std::filesystem::path& path,
    std::string& error
) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        error = "Failed to open SPIR-V file: " + path.string();
        return std::nullopt;
    }
    const auto sz = file.tellg();
    if (sz <= 0 || (static_cast<std::size_t>(sz) % 4) != 0) {
        error = "Invalid SPIR-V file size: " + path.string();
        return std::nullopt;
    }
    std::vector<std::uint8_t> data(static_cast<std::size_t>(sz));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(data.data()), sz)) {
        error = "Failed to read SPIR-V file: " + path.string();
        return std::nullopt;
    }
    return data;
}

} // namespace

void buildSortedSmokeBillboardVertices(
    std::span<const offroad::world::SmokeParticle> particles,
    const std::array<float, 3>& cameraPos,
    std::vector<std::pair<float, std::size_t>>& scratchSort,
    std::vector<SmokeVertex>& outVertices
) {
    buildSortedSmokeBillboardVertices(particles, {}, cameraPos, scratchSort, outVertices);
}

void buildSortedSmokeBillboardVertices(
    std::span<const offroad::world::SmokeParticle> particlesA,
    std::span<const offroad::world::SmokeParticle> particlesB,
    const std::array<float, 3>& cameraPos,
    std::vector<std::pair<float, std::size_t>>& scratchSort,
    std::vector<SmokeVertex>& outVertices
) {
    buildSortedSmokeBillboardVertices(particlesA, particlesB, {}, cameraPos, scratchSort, outVertices);
}

void buildSortedSmokeBillboardVertices(
    std::span<const offroad::world::SmokeParticle> particlesA,
    std::span<const offroad::world::SmokeParticle> particlesB,
    std::span<const offroad::world::SmokeParticle> particlesC,
    const std::array<float, 3>& cameraPos,
    std::vector<std::pair<float, std::size_t>>& scratchSort,
    std::vector<SmokeVertex>& outVertices
) {
    scratchSort.clear();
    outVertices.clear();

    const std::size_t countA = particlesA.size();
    const std::size_t countAB = countA + particlesB.size();
    auto pushActive = [&](std::span<const offroad::world::SmokeParticle> span, std::size_t baseOffset) {
        for (std::size_t i = 0; i < span.size(); ++i) {
            const auto& p = span[i];
            if (!p.active || p.current_alpha <= 0.002f || p.current_size_m <= 0.002f) {
                continue;
            }
            const float dx = p.pos[0] - cameraPos[0];
            const float dy = p.pos[1] - cameraPos[1];
            const float dz = p.pos[2] - cameraPos[2];
            const float distSq = dx * dx + dy * dy + dz * dz;
            scratchSort.emplace_back(distSq, baseOffset + i);
        }
    };
    pushActive(particlesA, 0);
    pushActive(particlesB, countA);
    pushActive(particlesC, countAB);

    if (scratchSort.empty()) {
        return;
    }

    // Sort back-to-front for proper alpha blending
    std::sort(
        scratchSort.begin(),
        scratchSort.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; }
    );

    static constexpr std::array<std::array<float, 2>, 6> kQuadCorners{{
        {{-1.0f, -1.0f}},
        {{ 1.0f, -1.0f}},
        {{ 1.0f,  1.0f}},
        {{-1.0f, -1.0f}},
        {{ 1.0f,  1.0f}},
        {{-1.0f,  1.0f}}
    }};

    for (const auto& entry : scratchSort) {
        const auto& p = (entry.second < countA)
            ? particlesA[entry.second]
            : ((entry.second < countAB)
                   ? particlesB[entry.second - countA]
                   : particlesC[entry.second - countAB]);
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        float alpha = p.current_alpha;
        float encodedSeed = p.seed;
        if (p.is_bubble) {
            // Beer-Lambert depth attenuation & pond-water tinting:
            // heavily muted & tinted olive-teal deep near exhaust, bright only near surface (< 0.06 m).
            const float depth = std::max(0.0f, p.submerged_depth_m);
            const float depthVisibility = std::exp(-depth * 8.0f);
            const float ageFade = std::clamp(p.age_sec / 0.18f, 0.0f, 1.0f);
            const float tintMix = std::clamp(1.0f - std::exp(-depth * 6.5f), 0.0f, 0.94f);
            constexpr float kSurfR = 0.84f, kSurfG = 0.93f, kSurfB = 0.97f;
            constexpr float kDeepR = 0.08f, kDeepG = 0.19f, kDeepB = 0.18f;
            r = kSurfR + (kDeepR - kSurfR) * tintMix;
            g = kSurfG + (kDeepG - kSurfG) * tintMix;
            b = kSurfB + (kDeepB - kSurfB) * tintMix;
            alpha = p.current_alpha * (0.08f + 0.92f * depthVisibility) * ageFade;
            encodedSeed = -(1.0f + p.seed);
        } else if (p.is_snow_plume) {
            const float wet = std::clamp(p.snow_wetness, 0.0f, 1.0f);
            r = 0.93f - 0.17f * wet;
            g = 0.96f - 0.16f * wet;
            b = 1.00f - 0.15f * wet;
            encodedSeed = 10.0f + p.seed;
        } else if (p.is_sand_dust) {
            r = 0.82f;
            g = 0.72f;
            b = 0.54f;
        } else {
            // Non-linear linear-RGB curve for sRGB swapchain:
            // idle (d~0.24) -> ~0.15 light gray haze; hard accel (d~0.96) -> ~0.013 deep diesel soot
            const float d = std::clamp(p.darkness, 0.0f, 1.0f);
            const float shade = 0.24f * std::pow(1.0f - d, 1.85f) + 0.012f;
            r = shade;
            g = shade * 0.99f;
            b = shade * 0.97f;
        }

        for (const auto& corner : kQuadCorners) {
            outVertices.push_back(SmokeVertex{
                p.pos[0],
                p.pos[1],
                p.pos[2],
                corner[0],
                corner[1],
                r,
                g,
                b,
                alpha,
                p.current_size_m,
                p.rotation_rad,
                encodedSeed
            });
        }
    }
}

std::optional<VulkanSmokePipeline> VulkanSmokePipeline::create(
    VkDevice device,
    std::span<const std::uint8_t> vertexSpirv,
    std::span<const std::uint8_t> fragmentSpirv,
    const SmokePipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    error.clear();
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanSmokePipeline with a null VkDevice.";
        return std::nullopt;
    }
    if (vertexSpirv.empty() || (vertexSpirv.size() % 4) != 0 ||
        fragmentSpirv.empty() || (fragmentSpirv.size() % 4) != 0) {
        error = "Cannot create VulkanSmokePipeline: invalid SPIR-V bytecode.";
        return std::nullopt;
    }
    if (config.color_format == VK_FORMAT_UNDEFINED || config.depth_format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create VulkanSmokePipeline: color_format and depth_format must be specified.";
        return std::nullopt;
    }
    if (!hasRequiredSmokeOps(ops)) {
        error = "Cannot create VulkanSmokePipeline: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    auto createShader = [&](std::span<const std::uint8_t> code, const char* label,
                            VkShaderModule& outMod) -> bool {
        std::vector<std::uint32_t> aligned(code.size() / sizeof(std::uint32_t));
        std::memcpy(aligned.data(), code.data(), code.size());
        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = code.size();
        info.pCode = aligned.data();
        const VkResult res = ops.create_shader_module(device, &info, nullptr, &outMod);
        if (res != VK_SUCCESS || outMod == VK_NULL_HANDLE) {
            error = std::string("vkCreateShaderModule failed for ") + label;
            return false;
        }
        return true;
    };

    VkShaderModule vertModule = VK_NULL_HANDLE;
    VkShaderModule fragModule = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    auto cleanup = [&]() {
        if (pipeline != VK_NULL_HANDLE) ops.destroy_pipeline(device, pipeline, nullptr);
        if (layout != VK_NULL_HANDLE) ops.destroy_pipeline_layout(device, layout, nullptr);
        if (fragModule != VK_NULL_HANDLE) ops.destroy_shader_module(device, fragModule, nullptr);
        if (vertModule != VK_NULL_HANDLE) ops.destroy_shader_module(device, vertModule, nullptr);
    };

    if (!createShader(vertexSpirv, "smoke.vert", vertModule) ||
        !createShader(fragmentSpirv, "smoke.frag", fragModule)) {
        cleanup();
        return std::nullopt;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(SmokePushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    if (ops.create_pipeline_layout(device, &layoutInfo, nullptr, &layout) != VK_SUCCESS ||
        layout == VK_NULL_HANDLE) {
        cleanup();
        error = "vkCreatePipelineLayout failed for VulkanSmokePipeline.";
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
    binding.stride = sizeof(SmokeVertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 4> attrs{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(SmokeVertex, world_x)};
    attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(SmokeVertex, corner_u)};
    attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SmokeVertex, color_r)};
    attrs[3] = {3, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(SmokeVertex, size_m)};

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
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_FALSE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_TRUE;
    colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
    colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;

    VkPipelineColorBlendStateCreateInfo colorBlend{};
    colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlend.attachmentCount = 1;
    colorBlend.pAttachments = &colorBlendAttachment;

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
    renderingInfo.pColorAttachmentFormats = &config.color_format;
    renderingInfo.depthAttachmentFormat = config.depth_format;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.pNext = &renderingInfo;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = stages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisample;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlend;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = layout;

    if (ops.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) != VK_SUCCESS ||
        pipeline == VK_NULL_HANDLE) {
        cleanup();
        error = "vkCreateGraphicsPipelines failed for VulkanSmokePipeline.";
        return std::nullopt;
    }

    ops.destroy_shader_module(device, fragModule, nullptr);
    ops.destroy_shader_module(device, vertModule, nullptr);

    return VulkanSmokePipeline(device, layout, pipeline, ops);
}

std::optional<VulkanSmokePipeline> VulkanSmokePipeline::createFromFiles(
    VkDevice device,
    const std::filesystem::path& vertexSpirvPath,
    const std::filesystem::path& fragmentSpirvPath,
    const SmokePipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    const auto vert = readSpirvFile(vertexSpirvPath, error);
    if (!vert.has_value()) {
        return std::nullopt;
    }
    const auto frag = readSpirvFile(fragmentSpirvPath, error);
    if (!frag.has_value()) {
        return std::nullopt;
    }
    return create(device, *vert, *frag, config, error, ops);
}

VulkanSmokePipeline::VulkanSmokePipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkPipeline pipeline,
    MeshPipelineOps ops
) noexcept
    : device_(device)
    , layout_(layout)
    , pipeline_(pipeline)
    , ops_(ops) {}

VulkanSmokePipeline::~VulkanSmokePipeline() {
    release();
}

VulkanSmokePipeline::VulkanSmokePipeline(VulkanSmokePipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , layout_(std::exchange(other.layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , ops_(other.ops_) {}

VulkanSmokePipeline& VulkanSmokePipeline::operator=(VulkanSmokePipeline&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        ops_ = other.ops_;
    }
    return *this;
}

void VulkanSmokePipeline::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (pipeline_ != VK_NULL_HANDLE && ops_.destroy_pipeline) {
            ops_.destroy_pipeline(device_, pipeline_, nullptr);
        }
        if (layout_ != VK_NULL_HANDLE && ops_.destroy_pipeline_layout) {
            ops_.destroy_pipeline_layout(device_, layout_, nullptr);
        }
    }
    device_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    pipeline_ = VK_NULL_HANDLE;
}

VkPipeline VulkanSmokePipeline::handle() const noexcept { return pipeline_; }
VkPipelineLayout VulkanSmokePipeline::layout() const noexcept { return layout_; }
VkDevice VulkanSmokePipeline::device() const noexcept { return device_; }

} // namespace offroad::renderer
