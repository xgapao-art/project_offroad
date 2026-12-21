#include "renderer/VulkanMeshPipeline.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <utility>
#include <vector>

namespace offroad::renderer {

namespace {

bool hasRequiredPipelineOps(const MeshPipelineOps& ops) noexcept {
    return ops.create_shader_module &&
           ops.destroy_shader_module &&
           ops.create_pipeline_layout &&
           ops.destroy_pipeline_layout &&
           ops.create_graphics_pipelines &&
           ops.destroy_pipeline;
}

struct ScopedShaderModule {
    VkDevice device = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    MeshPipelineOps::DestroyShaderModuleFn destroy_fn = nullptr;

    ~ScopedShaderModule() {
        if (device != VK_NULL_HANDLE && module != VK_NULL_HANDLE && destroy_fn) {
            destroy_fn(device, module, nullptr);
        }
    }
};

bool readSpirvFile(
    const std::filesystem::path& path,
    std::vector<std::uint8_t>& outBytes,
    std::string& error
) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        error = "Failed to open SPIR-V shader file '" + path.string() + "'.";
        return false;
    }

    const std::streampos endPos = file.tellg();
    if (endPos <= 0) {
        error = "SPIR-V shader file '" + path.string() + "' is empty or unreadable.";
        return false;
    }

    const std::size_t fileSize = static_cast<std::size_t>(endPos);
    file.seekg(0, std::ios::beg);
    outBytes.resize(fileSize);
    file.read(reinterpret_cast<char*>(outBytes.data()), static_cast<std::streamsize>(fileSize));
    if (!file) {
        outBytes.clear();
        error = "Failed to read SPIR-V shader file '" + path.string() + "'.";
        return false;
    }
    return true;
}

} // namespace

std::optional<VulkanMeshPipeline> VulkanMeshPipeline::create(
    VkDevice device,
    std::span<const std::uint8_t> vertexSpirv,
    std::span<const std::uint8_t> fragmentSpirv,
    const StaticMeshPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    if (device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanMeshPipeline with a null VkDevice.";
        return std::nullopt;
    }

    if (vertexSpirv.empty() || (vertexSpirv.size() % 4) != 0 ||
        fragmentSpirv.empty() || (fragmentSpirv.size() % 4) != 0) {
        error = "Cannot create VulkanMeshPipeline: SPIR-V bytecodes must be non-empty and 4-byte aligned.";
        return std::nullopt;
    }

    if (config.color_format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create VulkanMeshPipeline: color_format must not be VK_FORMAT_UNDEFINED.";
        return std::nullopt;
    }

    if (config.enable_depth_test && config.depth_format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create VulkanMeshPipeline: depth_format must be specified when depth test is enabled.";
        return std::nullopt;
    }

    if (config.vertex_layout.stride < 24) {
        error = "Cannot create VulkanMeshPipeline: vertex stride is too small for POSITION + NORMAL.";
        return std::nullopt;
    }

    if (!hasRequiredPipelineOps(ops)) {
        error = "Cannot create VulkanMeshPipeline: invalid Vulkan function pointers.";
        return std::nullopt;
    }

    auto createShader = [&](std::span<const std::uint8_t> code, const char* label,
                            VkShaderModule& outMod) -> bool {
        // Copy into aligned uint32_t storage so unaligned byte spans never cause UB.
        std::vector<std::uint32_t> alignedCode(code.size() / sizeof(std::uint32_t));
        std::memcpy(alignedCode.data(), code.data(), code.size());

        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = code.size();
        info.pCode = alignedCode.data();
        const VkResult res = ops.create_shader_module(device, &info, nullptr, &outMod);
        if (res != VK_SUCCESS || outMod == VK_NULL_HANDLE) {
            error = std::string("vkCreateShaderModule failed for ") + label +
                    " (VkResult " + std::to_string(static_cast<int>(res)) + ").";
            return false;
        }
        return true;
    };

    VkShaderModule rawVert = VK_NULL_HANDLE;
    if (!createShader(vertexSpirv, "vertex shader", rawVert)) {
        return std::nullopt;
    }
    ScopedShaderModule vertGuard{device, rawVert, ops.destroy_shader_module};

    VkShaderModule rawFrag = VK_NULL_HANDLE;
    if (!createShader(fragmentSpirv, "fragment shader", rawFrag)) {
        return std::nullopt;
    }
    ScopedShaderModule fragGuard{device, rawFrag, ops.destroy_shader_module};

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(StaticMeshPushConstants);

    std::array<VkDescriptorSetLayout, 2> setLayouts{
        config.descriptor_set_layout,
        config.material_descriptor_set_layout
    };
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    if (config.descriptor_set_layout != VK_NULL_HANDLE) {
        layoutInfo.setLayoutCount = (config.material_descriptor_set_layout != VK_NULL_HANDLE) ? 2u : 1u;
        layoutInfo.pSetLayouts = setLayouts.data();
    }
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    VkPipelineLayout rawLayout = VK_NULL_HANDLE;
    const VkResult layoutRes = ops.create_pipeline_layout(device, &layoutInfo, nullptr, &rawLayout);
    if (layoutRes != VK_SUCCESS || rawLayout == VK_NULL_HANDLE) {
        error = "vkCreatePipelineLayout failed (VkResult " +
                std::to_string(static_cast<int>(layoutRes)) + ").";
        return std::nullopt;
    }

    VulkanMeshPipeline result(device, rawLayout, VK_NULL_HANDLE, ops);

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = rawVert;
    stages[0].pName = "main";

    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = rawFrag;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = config.vertex_layout.stride;
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 5> attributes{};
    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = config.vertex_layout.position_offset;

    attributes[1].location = 1;
    attributes[1].binding = 0;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = config.vertex_layout.normal_offset;

    attributes[2].location = 2;
    attributes[2].binding = 0;
    attributes[2].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attributes[2].offset = config.vertex_layout.tangent_offset;

    attributes[3].location = 3;
    attributes[3].binding = 0;
    attributes[3].format = VK_FORMAT_R32G32_SFLOAT;
    attributes[3].offset = config.vertex_layout.texcoord0_offset;

    attributes[4].location = 4;
    attributes[4].binding = 0;
    attributes[4].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attributes[4].offset = config.vertex_layout.color0_offset;

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
    vertexInput.pVertexAttributeDescriptions = attributes.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.cullMode = config.cull_mode;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_FALSE;
    rasterizer.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = config.enable_depth_test ? VK_TRUE : VK_FALSE;
    depthStencil.depthWriteEnable = config.enable_depth_test ? VK_TRUE : VK_FALSE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlend{};
    colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlend.logicOpEnable = VK_FALSE;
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
    pipelineInfo.stageCount = static_cast<std::uint32_t>(stages.size());
    pipelineInfo.pStages = stages.data();
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisample;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlend;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = rawLayout;
    pipelineInfo.renderPass = VK_NULL_HANDLE;
    pipelineInfo.subpass = 0;

    VkPipeline rawPipeline = VK_NULL_HANDLE;
    const VkResult pipeRes = ops.create_graphics_pipelines(
        device,
        VK_NULL_HANDLE,
        1,
        &pipelineInfo,
        nullptr,
        &rawPipeline
    );
    if (pipeRes != VK_SUCCESS || rawPipeline == VK_NULL_HANDLE) {
        error = "vkCreateGraphicsPipelines failed (VkResult " +
                std::to_string(static_cast<int>(pipeRes)) + ").";
        return std::nullopt;
    }
    result.pipeline_ = rawPipeline;

    error.clear();
    return result;
}

std::optional<VulkanMeshPipeline> VulkanMeshPipeline::createFromFiles(
    VkDevice device,
    const std::filesystem::path& vertexSpirvPath,
    const std::filesystem::path& fragmentSpirvPath,
    const StaticMeshPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    std::vector<std::uint8_t> vertBytes;
    if (!readSpirvFile(vertexSpirvPath, vertBytes, error)) {
        return std::nullopt;
    }
    std::vector<std::uint8_t> fragBytes;
    if (!readSpirvFile(fragmentSpirvPath, fragBytes, error)) {
        return std::nullopt;
    }
    return create(device, vertBytes, fragBytes, config, error, ops);
}

VulkanMeshPipeline::VulkanMeshPipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkPipeline pipeline,
    MeshPipelineOps ops
) noexcept
    : device_(device)
    , layout_(layout)
    , pipeline_(pipeline)
    , ops_(ops) {}

VulkanMeshPipeline::~VulkanMeshPipeline() {
    release();
}

VulkanMeshPipeline::VulkanMeshPipeline(VulkanMeshPipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , layout_(std::exchange(other.layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , ops_(other.ops_) {}

VulkanMeshPipeline& VulkanMeshPipeline::operator=(VulkanMeshPipeline&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        ops_ = other.ops_;
    }
    return *this;
}

VkPipeline VulkanMeshPipeline::handle() const noexcept {
    return pipeline_;
}

VkPipelineLayout VulkanMeshPipeline::layout() const noexcept {
    return layout_;
}

VkDevice VulkanMeshPipeline::device() const noexcept {
    return device_;
}

void VulkanMeshPipeline::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (pipeline_ != VK_NULL_HANDLE && ops_.destroy_pipeline) {
            ops_.destroy_pipeline(device_, pipeline_, nullptr);
        }
        if (layout_ != VK_NULL_HANDLE && ops_.destroy_pipeline_layout) {
            ops_.destroy_pipeline_layout(device_, layout_, nullptr);
        }
    }
    pipeline_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

} // namespace offroad::renderer
