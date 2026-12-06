#include "renderer/VulkanMudPipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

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
    const auto byteCount = static_cast<std::size_t>(endPos);
    outBytes.resize(byteCount);
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), static_cast<std::streamsize>(byteCount))) {
        error = "Failed to read SPIR-V shader file '" + path.string() + "'.";
        return false;
    }
    return true;
}

} // namespace

void buildMudClodVertices(
    std::span<const offroad::world::MudClodParticle> particles,
    std::vector<MudVertex>& outVertices
) {
    outVertices.clear();
    static constexpr std::array<std::array<float, 2>, 6> kQuadCorners{{
        {{-1.0f, -1.0f}},
        {{ 1.0f, -1.0f}},
        {{ 1.0f,  1.0f}},
        {{-1.0f, -1.0f}},
        {{ 1.0f,  1.0f}},
        {{-1.0f,  1.0f}}
    }};

    for (const auto& p : particles) {
        if (!p.active || p.size_m <= 0.002f) {
            continue;
        }
        // Rich dark earthy brown / wet mud tones on dirt; warm sand grains on sand
        const float s = std::clamp(p.shade, 0.0f, 1.0f);
        const float mudR = 0.09f + 0.14f * s;
        const float mudG = 0.06f + 0.09f * s;
        const float mudB = 0.035f + 0.055f * s;
        const float sandR = 0.72f + 0.12f * s;
        const float sandG = 0.61f + 0.11f * s;
        const float sandB = 0.43f + 0.09f * s;
        const float sandMix = (p.sand_factor > 0.4f) ? std::clamp(p.sand_factor, 0.0f, 1.0f) : 0.0f;
        const float r = mudR + (sandR - mudR) * sandMix;
        const float g = mudG + (sandG - mudG) * sandMix;
        const float b = mudB + (sandB - mudB) * sandMix;

        // Shrink smoothly when settled on terrain before disappearing
        float sizeScale = 1.0f;
        if (p.settled) {
            sizeScale = std::clamp(1.0f - (p.settled_age_sec / 0.35f), 0.15f, 1.0f);
        }
        const float sizeM = p.size_m * sizeScale;

        for (const auto& corner : kQuadCorners) {
            outVertices.push_back(MudVertex{
                p.pos[0],
                p.pos[1],
                p.pos[2],
                corner[0],
                corner[1],
                r,
                g,
                b,
                1.0f,
                sizeM,
                p.rotation_rad,
                p.seed
            });
        }
    }
}

std::optional<VulkanMudPipeline> VulkanMudPipeline::create(
    VkDevice device,
    std::span<const std::uint8_t> vertexSpirv,
    std::span<const std::uint8_t> fragmentSpirv,
    const MudPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanMudPipeline with a null VkDevice.";
        return std::nullopt;
    }
    if (vertexSpirv.empty() || fragmentSpirv.empty() ||
        (vertexSpirv.size() % 4) != 0 || (fragmentSpirv.size() % 4) != 0) {
        error = "Cannot create VulkanMudPipeline: invalid SPIR-V bytecode.";
        return std::nullopt;
    }
    if (config.color_format == VK_FORMAT_UNDEFINED || config.depth_format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create VulkanMudPipeline: color_format and depth_format must be specified.";
        return std::nullopt;
    }
    if (!ops.create_shader_module || !ops.destroy_shader_module ||
        !ops.create_pipeline_layout || !ops.destroy_pipeline_layout ||
        !ops.create_graphics_pipelines || !ops.destroy_pipeline) {
        error = "Cannot create VulkanMudPipeline: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    auto createShader = [&](std::span<const std::uint8_t> code, const char* label, VkShaderModule& outMod) -> bool {
        std::vector<std::uint32_t> aligned(code.size() / 4);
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

    if (!createShader(vertexSpirv, "mud.vert", vertModule) ||
        !createShader(fragmentSpirv, "mud.frag", fragModule)) {
        cleanup();
        return std::nullopt;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(MudPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    if (ops.create_pipeline_layout(device, &layoutInfo, nullptr, &layout) != VK_SUCCESS ||
        layout == VK_NULL_HANDLE) {
        cleanup();
        error = "vkCreatePipelineLayout failed for VulkanMudPipeline.";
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
    binding.stride = sizeof(MudVertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 4> attrs{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MudVertex, world_x)};
    attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(MudVertex, corner_u)};
    attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(MudVertex, color_r)};
    attrs[3] = {3, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MudVertex, size_m)};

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
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    std::array<VkDynamicState, 2> dynamicStates{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = static_cast<std::uint32_t>(dynamicStates.size());
    dynamicState.pDynamicStates = dynamicStates.data();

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
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = layout;

    const VkResult pipeRes = ops.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline);
    ops.destroy_shader_module(device, fragModule, nullptr);
    ops.destroy_shader_module(device, vertModule, nullptr);
    fragModule = VK_NULL_HANDLE;
    vertModule = VK_NULL_HANDLE;

    if (pipeRes != VK_SUCCESS || pipeline == VK_NULL_HANDLE) {
        cleanup();
        error = "vkCreateGraphicsPipelines failed for VulkanMudPipeline.";
        return std::nullopt;
    }

    return VulkanMudPipeline(device, layout, pipeline, ops);
}

std::optional<VulkanMudPipeline> VulkanMudPipeline::createFromFiles(
    VkDevice device,
    const std::filesystem::path& vertexSpirvPath,
    const std::filesystem::path& fragmentSpirvPath,
    const MudPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    std::vector<std::uint8_t> vertBytes;
    std::vector<std::uint8_t> fragBytes;
    if (!readSpirvBytes(vertexSpirvPath, vertBytes, error) ||
        !readSpirvBytes(fragmentSpirvPath, fragBytes, error)) {
        return std::nullopt;
    }
    return create(device, vertBytes, fragBytes, config, error, ops);
}

VulkanMudPipeline::VulkanMudPipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkPipeline pipeline,
    MeshPipelineOps ops
) noexcept
    : device_(device)
    , layout_(layout)
    , pipeline_(pipeline)
    , ops_(ops) {}

VulkanMudPipeline::~VulkanMudPipeline() {
    release();
}

VulkanMudPipeline::VulkanMudPipeline(VulkanMudPipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , layout_(std::exchange(other.layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , ops_(other.ops_) {}

VulkanMudPipeline& VulkanMudPipeline::operator=(VulkanMudPipeline&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        ops_ = other.ops_;
    }
    return *this;
}

void VulkanMudPipeline::release() noexcept {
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

VkPipeline VulkanMudPipeline::handle() const noexcept { return pipeline_; }
VkPipelineLayout VulkanMudPipeline::layout() const noexcept { return layout_; }
VkDevice VulkanMudPipeline::device() const noexcept { return device_; }

} // namespace offroad::renderer
