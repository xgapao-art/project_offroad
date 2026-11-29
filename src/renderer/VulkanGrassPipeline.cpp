#include "renderer/VulkanGrassPipeline.hpp"

#include "world/GrassSystem.hpp"

#include <array>
#include <cstddef>
#include <fstream>
#include <utility>
#include <vector>

namespace offroad::renderer {
namespace {

bool hasRequiredGrassOps(const MeshPipelineOps& ops) noexcept {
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

std::optional<VulkanGrassPipeline> VulkanGrassPipeline::create(
    VkDevice device,
    std::span<const std::uint8_t> vertexSpirv,
    std::span<const std::uint8_t> fragmentSpirv,
    const GrassPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    error.clear();
    if (device == VK_NULL_HANDLE || !hasRequiredGrassOps(ops)) {
        error = "Cannot create VulkanGrassPipeline: invalid device or ops.";
        return std::nullopt;
    }
    if (config.color_format == VK_FORMAT_UNDEFINED || config.depth_format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create VulkanGrassPipeline: color_format and depth_format must be specified.";
        return std::nullopt;
    }
    if (config.descriptor_set_layout == VK_NULL_HANDLE) {
        error = "Cannot create VulkanGrassPipeline: descriptor_set_layout must be specified.";
        return std::nullopt;
    }
    if (vertexSpirv.empty() || fragmentSpirv.empty() ||
        (vertexSpirv.size() % 4) != 0 || (fragmentSpirv.size() % 4) != 0) {
        error = "Cannot create VulkanGrassPipeline: invalid SPIR-V bytecode.";
        return std::nullopt;
    }

    VkShaderModule vertModule = VK_NULL_HANDLE;
    VkShaderModule fragModule = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    auto cleanup = [&]() {
        if (pipeline != VK_NULL_HANDLE) ops.destroy_pipeline(device, pipeline, nullptr);
        if (pipelineLayout != VK_NULL_HANDLE) ops.destroy_pipeline_layout(device, pipelineLayout, nullptr);
        if (fragModule != VK_NULL_HANDLE) ops.destroy_shader_module(device, fragModule, nullptr);
        if (vertModule != VK_NULL_HANDLE) ops.destroy_shader_module(device, vertModule, nullptr);
    };

    VkShaderModuleCreateInfo vertInfo{};
    vertInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vertInfo.codeSize = vertexSpirv.size();
    vertInfo.pCode = reinterpret_cast<const std::uint32_t*>(vertexSpirv.data());
    if (ops.create_shader_module(device, &vertInfo, nullptr, &vertModule) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateShaderModule failed for grass vertex shader.";
        return std::nullopt;
    }

    VkShaderModuleCreateInfo fragInfo{};
    fragInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fragInfo.codeSize = fragmentSpirv.size();
    fragInfo.pCode = reinterpret_cast<const std::uint32_t*>(fragmentSpirv.data());
    if (ops.create_shader_module(device, &fragInfo, nullptr, &fragModule) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateShaderModule failed for grass fragment shader.";
        return std::nullopt;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(GrassPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &config.descriptor_set_layout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    if (ops.create_pipeline_layout(device, &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
        cleanup();
        error = "vkCreatePipelineLayout failed for VulkanGrassPipeline.";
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

    std::array<VkVertexInputBindingDescription, 2> bindings{};
    bindings[0].binding = 0;
    bindings[0].stride = sizeof(offroad::world::GrassVertex);
    bindings[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    bindings[1].binding = 1;
    bindings[1].stride = sizeof(offroad::world::GrassInstance);
    bindings[1].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;

    std::array<VkVertexInputAttributeDescription, 7> attrs{};
    // Per-vertex (binding 0)
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(offroad::world::GrassVertex, position)};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(offroad::world::GrassVertex, normal)};
    attrs[2] = {2, 0, VK_FORMAT_R32_SFLOAT, offsetof(offroad::world::GrassVertex, height_norm)};
    attrs[3] = {3, 0, VK_FORMAT_R32_SFLOAT, offsetof(offroad::world::GrassVertex, blade_seed)};
    // Per-instance (binding 1)
    attrs[4] = {4, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(offroad::world::GrassInstance, world_pos)};
    attrs[5] = {5, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(offroad::world::GrassInstance, yaw_rad)};
    attrs[6] = {6, 1, VK_FORMAT_R32G32_SFLOAT, offsetof(offroad::world::GrassInstance, stiffness)};

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = static_cast<std::uint32_t>(bindings.size());
    vertexInput.pVertexBindingDescriptions = bindings.data();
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
    rasterizer.cullMode = VK_CULL_MODE_NONE; // Two-sided grass blades
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.blendEnable = VK_FALSE;
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;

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
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;

    if (ops.create_graphics_pipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) != VK_SUCCESS) {
        cleanup();
        error = "vkCreateGraphicsPipelines failed for VulkanGrassPipeline.";
        return std::nullopt;
    }

    ops.destroy_shader_module(device, fragModule, nullptr);
    ops.destroy_shader_module(device, vertModule, nullptr);

    return VulkanGrassPipeline(device, pipelineLayout, pipeline, ops);
}

std::optional<VulkanGrassPipeline> VulkanGrassPipeline::createFromFiles(
    VkDevice device,
    const std::filesystem::path& vertexSpirvPath,
    const std::filesystem::path& fragmentSpirvPath,
    const GrassPipelineConfig& config,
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

VulkanGrassPipeline::VulkanGrassPipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkPipeline pipeline,
    MeshPipelineOps ops
) noexcept
    : device_(device)
    , layout_(layout)
    , pipeline_(pipeline)
    , ops_(ops) {}

VulkanGrassPipeline::~VulkanGrassPipeline() {
    release();
}

VulkanGrassPipeline::VulkanGrassPipeline(VulkanGrassPipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , layout_(std::exchange(other.layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , ops_(other.ops_) {}

VulkanGrassPipeline& VulkanGrassPipeline::operator=(VulkanGrassPipeline&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        ops_ = other.ops_;
    }
    return *this;
}

void VulkanGrassPipeline::release() noexcept {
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

VkPipeline VulkanGrassPipeline::handle() const noexcept { return pipeline_; }
VkPipelineLayout VulkanGrassPipeline::layout() const noexcept { return layout_; }
VkDevice VulkanGrassPipeline::device() const noexcept { return device_; }

} // namespace offroad::renderer
