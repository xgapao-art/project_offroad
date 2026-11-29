#include "renderer/VulkanOverlayPipeline.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <utility>
#include <vector>

namespace offroad::renderer {
namespace {

// Compact 5x7 ASCII bitmap font (columns=5, rows=7; each byte is a row, bits 4..0 left-to-right).
constexpr std::array<std::array<std::uint8_t, 7>, 95> kFont5x7 = {{
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, // ' ' (32)
    {0x04, 0x04, 0x04, 0x04, 0x00, 0x00, 0x04}, // '!'
    {0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00}, // '"'
    {0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A}, // '#'
    {0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04}, // '$'
    {0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03}, // '%'
    {0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D}, // '&'
    {0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00}, // '\''
    {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02}, // '('
    {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08}, // ')'
    {0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00}, // '*'
    {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00}, // '+'
    {0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08}, // ','
    {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00}, // '-'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}, // '.'
    {0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00}, // '/'
    {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}, // '0'
    {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}, // '1'
    {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F}, // '2'
    {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E}, // '3'
    {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}, // '4'
    {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}, // '5'
    {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}, // '6'
    {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}, // '7'
    {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}, // '8'
    {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}, // '9'
    {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00}, // ':'
    {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08}, // ';'
    {0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02}, // '<'
    {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00}, // '='
    {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08}, // '>'
    {0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04}, // '?'
    {0x0E, 0x11, 0x01, 0x0D, 0x15, 0x15, 0x0E}, // '@'
    {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}, // 'A'
    {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}, // 'B'
    {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}, // 'C'
    {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C}, // 'D'
    {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}, // 'E'
    {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}, // 'F'
    {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}, // 'G'
    {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}, // 'H'
    {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}, // 'I'
    {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C}, // 'J'
    {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}, // 'K'
    {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}, // 'L'
    {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}, // 'M'
    {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11}, // 'N'
    {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}, // 'O'
    {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}, // 'P'
    {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}, // 'Q'
    {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}, // 'R'
    {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}, // 'S'
    {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}, // 'T'
    {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}, // 'U'
    {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}, // 'V'
    {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}, // 'W'
    {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}, // 'X'
    {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}, // 'Y'
    {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}, // 'Z'
    {0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E}, // '['
    {0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00}, // '\'
    {0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E}, // ']'
    {0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00}, // '^'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F}, // '_'
    {0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00}, // '`'
    {0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F}, // 'a'
    {0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E}, // 'b'
    {0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E}, // 'c'
    {0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F}, // 'd'
    {0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E}, // 'e'
    {0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08}, // 'f'
    {0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E}, // 'g'
    {0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11}, // 'h'
    {0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E}, // 'i'
    {0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C}, // 'j'
    {0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12}, // 'k'
    {0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}, // 'l'
    {0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11}, // 'm'
    {0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11}, // 'n'
    {0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E}, // 'o'
    {0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10}, // 'p'
    {0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01}, // 'q'
    {0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10}, // 'r'
    {0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E}, // 's'
    {0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06}, // 't'
    {0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D}, // 'u'
    {0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04}, // 'v'
    {0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A}, // 'w'
    {0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11}, // 'x'
    {0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E}, // 'y'
    {0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F}, // 'z'
    {0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02}, // '{'
    {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}, // '|'
    {0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08}, // '}'
    {0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00}  // '~'
}};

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

void emitQuad(
    float x0,
    float y0,
    float x1,
    float y1,
    const std::array<float, 4>& color,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    if (writeIndex + 6 > outVertices.size()) {
        return;
    }
    const OverlayVertex v00{x0, y0, color[0], color[1], color[2], color[3]};
    const OverlayVertex v10{x1, y0, color[0], color[1], color[2], color[3]};
    const OverlayVertex v11{x1, y1, color[0], color[1], color[2], color[3]};
    const OverlayVertex v01{x0, y1, color[0], color[1], color[2], color[3]};
    outVertices[writeIndex++] = v00;
    outVertices[writeIndex++] = v10;
    outVertices[writeIndex++] = v11;
    outVertices[writeIndex++] = v00;
    outVertices[writeIndex++] = v11;
    outVertices[writeIndex++] = v01;
}

void emitTextPass(
    std::string_view text,
    float originX,
    float originY,
    float scale,
    const std::array<float, 4>& color,
    std::span<OverlayVertex> outVertices,
    std::size_t& writeIndex
) noexcept {
    const float glyphAdvanceX = 6.0f * scale;
    const float lineAdvanceY = 10.0f * scale;
    float cursorX = originX;
    float cursorY = originY;

    for (const char rawCh : text) {
        if (rawCh == '\n') {
            cursorX = originX;
            cursorY += lineAdvanceY;
            continue;
        }
        if (rawCh == '\r') {
            continue;
        }

        const unsigned char uch = static_cast<unsigned char>(rawCh);
        const std::size_t glyphIndex = (uch >= 32 && uch <= 126)
            ? static_cast<std::size_t>(uch - 32)
            : static_cast<std::size_t>('?' - 32);
        const auto& rows = kFont5x7[glyphIndex];

        for (std::size_t row = 0; row < rows.size(); ++row) {
            const std::uint8_t bits = rows[row];
            if (bits == 0) {
                continue;
            }
            const float y0 = cursorY + static_cast<float>(row) * scale;
            const float y1 = y0 + scale;

            int col = 0;
            while (col < 5) {
                const bool lit = (bits & (1u << (4 - col))) != 0;
                if (!lit) {
                    ++col;
                    continue;
                }
                const int runStart = col;
                while (col < 5 && ((bits & (1u << (4 - col))) != 0)) {
                    ++col;
                }
                const float x0 = cursorX + static_cast<float>(runStart) * scale;
                const float x1 = cursorX + static_cast<float>(col) * scale;
                emitQuad(x0, y0, x1, y1, color, outVertices, writeIndex);
            }
        }

        cursorX += glyphAdvanceX;
    }
}

} // namespace

std::size_t buildOverlayTextVertices(
    std::string_view text,
    const OverlayTextStyle& style,
    std::span<OverlayVertex> outVertices
) noexcept {
    if (text.empty() || outVertices.size() < 6 || style.pixel_scale <= 0.0f) {
        return 0;
    }

    std::size_t writeIndex = 0;
    if (style.shadow_offset_px != 0.0f && style.shadow_color[3] > 0.0f) {
        emitTextPass(
            text,
            style.origin_x + style.shadow_offset_px,
            style.origin_y + style.shadow_offset_px,
            style.pixel_scale,
            style.shadow_color,
            outVertices,
            writeIndex
        );
    }
    emitTextPass(
        text,
        style.origin_x,
        style.origin_y,
        style.pixel_scale,
        style.text_color,
        outVertices,
        writeIndex
    );
    return writeIndex;
}

std::optional<VulkanOverlayPipeline> VulkanOverlayPipeline::create(
    VkDevice device,
    std::span<const std::uint8_t> vertexSpirv,
    std::span<const std::uint8_t> fragmentSpirv,
    const OverlayPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    error.clear();

    if (device == VK_NULL_HANDLE) {
        error = "Cannot create VulkanOverlayPipeline: device handle is null.";
        return std::nullopt;
    }

    if (vertexSpirv.empty() || (vertexSpirv.size() % sizeof(std::uint32_t)) != 0 ||
        fragmentSpirv.empty() || (fragmentSpirv.size() % sizeof(std::uint32_t)) != 0) {
        error = "Cannot create VulkanOverlayPipeline: invalid SPIR-V shader byte size.";
        return std::nullopt;
    }

    if (config.color_format == VK_FORMAT_UNDEFINED) {
        error = "Cannot create VulkanOverlayPipeline: color_format must not be VK_FORMAT_UNDEFINED.";
        return std::nullopt;
    }

    if (!ops.create_shader_module || !ops.destroy_shader_module ||
        !ops.create_pipeline_layout || !ops.destroy_pipeline_layout ||
        !ops.create_graphics_pipelines || !ops.destroy_pipeline) {
        error = "Cannot create VulkanOverlayPipeline: required Vulkan function pointer is null.";
        return std::nullopt;
    }

    auto createShader = [&](std::span<const std::uint8_t> code,
                            const char* label,
                            VkShaderModule& outMod) -> bool {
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
    if (!createShader(vertexSpirv, "overlay vertex shader", rawVert)) {
        return std::nullopt;
    }
    ScopedShaderModule vertGuard{device, rawVert, ops.destroy_shader_module};

    VkShaderModule rawFrag = VK_NULL_HANDLE;
    if (!createShader(fragmentSpirv, "overlay fragment shader", rawFrag)) {
        return std::nullopt;
    }
    ScopedShaderModule fragGuard{device, rawFrag, ops.destroy_shader_module};

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(OverlayPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    VkPipelineLayout rawLayout = VK_NULL_HANDLE;
    const VkResult layoutRes = ops.create_pipeline_layout(device, &layoutInfo, nullptr, &rawLayout);
    if (layoutRes != VK_SUCCESS || rawLayout == VK_NULL_HANDLE) {
        error = "vkCreatePipelineLayout failed for overlay (VkResult " +
                std::to_string(static_cast<int>(layoutRes)) + ").";
        return std::nullopt;
    }

    VulkanOverlayPipeline result(device, rawLayout, VK_NULL_HANDLE, ops);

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
    binding.stride = sizeof(OverlayVertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 2> attributes{};
    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32_SFLOAT;
    attributes[0].offset = offsetof(OverlayVertex, x);

    attributes[1].location = 1;
    attributes[1].binding = 0;
    attributes[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attributes[1].offset = offsetof(OverlayVertex, r);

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
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_FALSE;
    rasterizer.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_FALSE;
    depthStencil.depthWriteEnable = VK_FALSE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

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
        error = "vkCreateGraphicsPipelines failed for overlay (VkResult " +
                std::to_string(static_cast<int>(pipeRes)) + ").";
        return std::nullopt;
    }

    result.pipeline_ = rawPipeline;
    return result;
}

std::optional<VulkanOverlayPipeline> VulkanOverlayPipeline::createFromFiles(
    VkDevice device,
    const std::filesystem::path& vertexSpirvPath,
    const std::filesystem::path& fragmentSpirvPath,
    const OverlayPipelineConfig& config,
    std::string& error,
    MeshPipelineOps ops
) {
    std::vector<std::uint8_t> vertBytes;
    if (!readSpirvBytes(vertexSpirvPath, vertBytes, error)) {
        return std::nullopt;
    }

    std::vector<std::uint8_t> fragBytes;
    if (!readSpirvBytes(fragmentSpirvPath, fragBytes, error)) {
        return std::nullopt;
    }

    return create(device, vertBytes, fragBytes, config, error, ops);
}

VulkanOverlayPipeline::VulkanOverlayPipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkPipeline pipeline,
    MeshPipelineOps ops
) noexcept
    : device_(device)
    , layout_(layout)
    , pipeline_(pipeline)
    , ops_(ops) {}

VulkanOverlayPipeline::~VulkanOverlayPipeline() {
    release();
}

VulkanOverlayPipeline::VulkanOverlayPipeline(VulkanOverlayPipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE))
    , layout_(std::exchange(other.layout_, VK_NULL_HANDLE))
    , pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE))
    , ops_(other.ops_) {}

VulkanOverlayPipeline& VulkanOverlayPipeline::operator=(VulkanOverlayPipeline&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::exchange(other.device_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        ops_ = other.ops_;
    }
    return *this;
}

VkPipeline VulkanOverlayPipeline::handle() const noexcept {
    return pipeline_;
}

VkPipelineLayout VulkanOverlayPipeline::layout() const noexcept {
    return layout_;
}

VkDevice VulkanOverlayPipeline::device() const noexcept {
    return device_;
}

void VulkanOverlayPipeline::release() noexcept {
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
