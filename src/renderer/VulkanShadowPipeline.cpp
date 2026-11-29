#include "renderer/VulkanShadowPipeline.hpp"

#include <array>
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
        error = "Failed to open shadow SPIR-V shader file '" + path.string() + "'.";
        return false;
    }

    const std::ifstream::pos_type endPos = file.tellg();
    if (endPos <= 0) {
        error = "Shadow SPIR-V shader file '" + path.string() + "' is empty.";
        return false;
    }

    outBytes.resize(static_cast<std::size_t>(endPos));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), endPos)) {
        error = "Failed to read shadow SPIR-V shader file '" + path.string() + "'.";
        return false;
    }

    return true;
}

struct ScopedShaderModule {
    VkDevice device = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    MeshPipelineOps::DestroyShaderModuleFn destroy = nullptr;

    ~ScopedShaderModule() {
        if (device != VK_NULL_HANDLE && module != VK_NULL_HANDLE && destroy) {
            destroy(device, module, nullptr);
        }
    }
};

} // namespace

std::optional<VulkanShadowPipeline> VulkanShadowPipeline::create(
    VkDevice device,
    std::span<const std::uint8_t> vertexSpirv,
    const ShadowPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    error.clear();

    if (device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanShadowPipeline: device handle is null.";
        return std::nullopt;
    }

    if (vertexSpirv.empty() || (vertexSpirv.size() % sizeof(std::uint32_t)) != 0) {
        error = "Cannot create VulkanShadowPipeline: invalid SPIR-V shader byte size.";
        return std::nullopt;
    }

    if (config.depth_format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create VulkanShadowPipeline: depth_format must not be VK_FORMAT_UNDEFINED.";
        return std::nullopt;
    }

    if (config.vertex_layout.stride == 0) {
        error = "Cannot create VulkanShadowPipeline: vertex stride must be > 0.";
        return std::nullopt;
    }

    if (!ops.create_shader_module || !ops.destroy_shader_module ||
        !ops.create_pipeline_layout || !ops.destroy_pipeline_layout ||
        !ops.create_graphics_pipelines || !ops.destroy_pipeline) {
        error = "Cannot create VulkanShadowPipeline: required Vulkan function pointer is null.";
        return std::nullopt;
    }

    std::vector<std::uint32_t> alignedCode(vertexSpirv.size() / sizeof(std::uint32_t));
    std::memcpy(alignedCode.data(), vertexSpirv.data(), vertexSpirv.size());

    VkShaderModuleCreateInfo shaderInfo{};
    shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderInfo.codeSize = vertexSpirv.size();
    shaderInfo.pCode = alignedCode.data();

    VkShaderModule rawVert = VK_NULL_HANDLE;
    const VkResult shaderRes = ops.create_shader_module(device, &shaderInfo, nullptr, &rawVert);
    if (shaderRes != VK_SUCCESS || rawVert == VK_NULL_HANDLE) {
        error = "vkCreateShaderModule failed for shadow vertex shader (VkResult " +
                std::to_string(static_cast<int>(shaderRes)) + ").";
        return std::nullopt;
    }
    ScopedShaderModule vertGuard{device, rawVert, ops.destroy_shader_module};

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(ShadowPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    VkPipelineLayout rawLayout = VK_NULL_HANDLE;
    const VkResult layoutRes = ops.create_pipeline_layout(device, &layoutInfo, nullptr, &rawLayout);
    if (layoutRes != VK_SUCCESS || rawLayout == VK_NULL_HANDLE) {
        error = "vkCreatePipelineLayout failed for shadow pipeline (VkResult " +
                std::to_string(static_cast<int>(layoutRes)) + ").";
        return std::nullopt;
    }

    VulkanShadowPipeline result(device, rawLayout, VK_NULL_HANDLE, ops);

    VkPipelineShaderStageCreateInfo vertStage{};
    vertStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertStage.module = rawVert;
    vertStage.pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = config.vertex_layout.stride;
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription posAttr{};
    posAttr.location = 0;
    posAttr.binding = 0;
    posAttr.format = VK_FORMAT_R32G32B32_SFLOAT;
    posAttr.offset = config.vertex_layout.position_offset;

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 1;
    vertexInput.pVertexAttributeDescriptions = &posAttr;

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
    rasterizer.depthBiasEnable = VK_TRUE;
    rasterizer.depthBiasConstantFactor = config.depth_bias_constant;
    rasterizer.depthBiasClamp = 0.0f;
    rasterizer.depthBiasSlopeFactor = config.depth_bias_slope;
    rasterizer.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlend{};
    colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlend.logicOpEnable = VK_FALSE;
    colorBlend.attachmentCount = 0;
    colorBlend.pAttachments = nullptr;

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
    renderingInfo.colorAttachmentCount = 0;
    renderingInfo.pColorAttachmentFormats = nullptr;
    renderingInfo.depthAttachmentFormat = config.depth_format;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.pNext = &renderingInfo;
    pipelineInfo.stageCount = 1;
    pipelineInfo.pStages = &vertStage;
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
        error = "vkCreateGraphicsPipelines failed for shadow pipeline (VkResult " +
                std::to_string(static_cast<int>(pipeRes)) + ").";
        return std::nullopt;
    }

    result.pipeline_ = rawPipeline;
    return result;
}

std::optional<VulkanShadowPipeline> VulkanShadowPipeline::createFromFile(
    VkDevice device,
    const std::filesystem::path& vertexSpirvPath,
    const ShadowPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    std::vector<std::uint8_t> vertBytes;
    if (!readSpirvBytes(vertexSpirvPath, vertBytes, error)) {
        return std::nullopt;
    }
    return create(device, vertBytes, config, error, ops);
}

VulkanShadowPipeline::VulkanShadowPipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkPipeline pipeline,
    MeshPipelineOps ops
) noexcept
    : device_(device)
    , layout_(layout)
    , pipeline_(pipeline)
    , ops_(ops) {}

VulkanShadowPipeline::~VulkanShadowPipeline() {
    release();
}

VulkanShadowPipeline::VulkanShadowPipeline(VulkanShadowPipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , layout_(std::exchange(other.layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , ops_(other.ops_) {}

VulkanShadowPipeline& VulkanShadowPipeline::operator=(VulkanShadowPipeline&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        ops_ = other.ops_;
    }
    return *this;
}

VkPipeline VulkanShadowPipeline::handle() const noexcept {
    return pipeline_;
}

VkPipelineLayout VulkanShadowPipeline::layout() const noexcept {
    return layout_;
}

VkDevice VulkanShadowPipeline::device() const noexcept {
    return device_;
}

void VulkanShadowPipeline::release() noexcept {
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

} // namespace offroad::renderer
