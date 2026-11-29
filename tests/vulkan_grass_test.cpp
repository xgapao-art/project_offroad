#include "renderer/VulkanGrassDeformMask.hpp"
#include "renderer/VulkanGrassPipeline.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

struct GrassMockState {
    int create_shader_calls = 0;
    int destroy_shader_calls = 0;
    int create_layout_calls = 0;
    int destroy_layout_calls = 0;
    int create_pipeline_calls = 0;
    int destroy_pipeline_calls = 0;
    VkBool32 depth_test = VK_FALSE;
    VkBool32 depth_write = VK_FALSE;
    VkBool32 blend_enable = VK_TRUE;
    VkCullModeFlags cull_mode = VK_CULL_MODE_BACK_BIT;
    std::uint32_t binding_count = 0;
    std::uint32_t attr_count = 0;
    std::uint32_t push_constant_size = 0;

    static GrassMockState*& active() {
        static GrassMockState* ptr = nullptr;
        return ptr;
    }
};

VkResult mockCreateShader(VkDevice, const VkShaderModuleCreateInfo*,
                          const VkAllocationCallbacks*, VkShaderModule* out) {
    ++GrassMockState::active()->create_shader_calls;
    *out = reinterpret_cast<VkShaderModule>(0x101);
    return VK_SUCCESS;
}

void mockDestroyShader(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {
    ++GrassMockState::active()->destroy_shader_calls;
}

VkResult mockCreateLayout(VkDevice, const VkPipelineLayoutCreateInfo* info,
                          const VkAllocationCallbacks*, VkPipelineLayout* out) {
    auto* st = GrassMockState::active();
    ++st->create_layout_calls;
    if (info && info->pushConstantRangeCount > 0 && info->pPushConstantRanges) {
        st->push_constant_size = info->pPushConstantRanges[0].size;
    }
    *out = reinterpret_cast<VkPipelineLayout>(0x202);
    return VK_SUCCESS;
}

void mockDestroyLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {
    ++GrassMockState::active()->destroy_layout_calls;
}

VkResult mockCreatePipelines(VkDevice, VkPipelineCache, std::uint32_t,
                             const VkGraphicsPipelineCreateInfo* infos,
                             const VkAllocationCallbacks*, VkPipeline* out) {
    auto* st = GrassMockState::active();
    ++st->create_pipeline_calls;
    if (infos) {
        if (infos->pDepthStencilState) {
            st->depth_test = infos->pDepthStencilState->depthTestEnable;
            st->depth_write = infos->pDepthStencilState->depthWriteEnable;
        }
        if (infos->pColorBlendState && infos->pColorBlendState->pAttachments) {
            st->blend_enable = infos->pColorBlendState->pAttachments[0].blendEnable;
        }
        if (infos->pRasterizationState) {
            st->cull_mode = infos->pRasterizationState->cullMode;
        }
        if (infos->pVertexInputState) {
            st->binding_count = infos->pVertexInputState->vertexBindingDescriptionCount;
            st->attr_count = infos->pVertexInputState->vertexAttributeDescriptionCount;
        }
    }
    *out = reinterpret_cast<VkPipeline>(0x303);
    return VK_SUCCESS;
}

void mockDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*) {
    ++GrassMockState::active()->destroy_pipeline_calls;
}

offroad::renderer::MeshPipelineOps makeMockOps() {
    offroad::renderer::MeshPipelineOps ops{};
    ops.create_shader_module = mockCreateShader;
    ops.destroy_shader_module = mockDestroyShader;
    ops.create_pipeline_layout = mockCreateLayout;
    ops.destroy_pipeline_layout = mockDestroyLayout;
    ops.create_graphics_pipelines = mockCreatePipelines;
    ops.destroy_pipeline = mockDestroyPipeline;
    return ops;
}

void testVulkanGrassPipelineCreation() {
    GrassMockState state;
    GrassMockState::active() = &state;

    const std::vector<std::uint8_t> dummySpirv(16, 0u);
    offroad::renderer::GrassPipelineConfig cfg{};
    cfg.color_format = VK_FORMAT_B8G8R8A8_SRGB;
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;
    cfg.descriptor_set_layout = reinterpret_cast<VkDescriptorSetLayout>(0x404);

    std::string err;
    {
        auto pipe = offroad::renderer::VulkanGrassPipeline::create(
            reinterpret_cast<VkDevice>(0x505),
            dummySpirv,
            dummySpirv,
            cfg,
            err,
            makeMockOps()
        );
        check(pipe.has_value(), "VulkanGrassPipeline::create succeeds with valid mock args");
        check(state.depth_test == VK_TRUE, "Depth test enabled");
        check(state.depth_write == VK_TRUE, "Depth write enabled");
        check(state.blend_enable == VK_FALSE, "Opaque rendering (no alpha blending)");
        check(state.cull_mode == VK_CULL_MODE_NONE, "Two-sided blade rendering");
        check(state.binding_count == 2, "Per-vertex and per-instance bindings configured");
        check(state.attr_count == 7, "All 7 vertex + instance attributes configured");
        check(state.push_constant_size == sizeof(offroad::renderer::GrassPushConstants),
              "GrassPushConstants size matches");
    }

    check(state.destroy_shader_calls == 2, "Shader modules destroyed after pipeline creation");
    check(state.destroy_pipeline_calls == 1, "Pipeline destroyed on scope exit");
    check(state.destroy_layout_calls == 1, "Pipeline layout destroyed on scope exit");
}

void testWheelTravelDirectionQuads() {
    std::vector<offroad::renderer::GrassWheelDirVertex> verts;

    // 1. Forward (-Z) travel
    offroad::world::TireTrackSegment fwdSeg{};
    fwdSeg.start_pos = {0.0f, 0.0f, 10.0f};
    fwdSeg.end_pos = {0.0f, 0.0f, 9.0f};
    fwdSeg.width_m = 0.26f;
    offroad::renderer::appendGrassWheelDirQuadVertices(fwdSeg, verts);
    check(verts.size() == 6, "Forward segment emits 6 quad vertices");
    check(verts[0].dir_x == 0.0f && verts[0].dir_z == -1.0f, "Forward travel direction is (0, -1)");

    // 2. Reverse (+Z) travel
    verts.clear();
    offroad::world::TireTrackSegment revSeg{};
    revSeg.start_pos = {0.0f, 0.0f, 9.0f};
    revSeg.end_pos = {0.0f, 0.0f, 10.0f};
    revSeg.width_m = 0.26f;
    offroad::renderer::appendGrassWheelDirQuadVertices(revSeg, verts);
    check(verts.size() == 6, "Reverse segment emits 6 quad vertices");
    check(verts[0].dir_x == 0.0f && verts[0].dir_z == 1.0f, "Reverse travel direction is (0, +1)");

    // 3. Curved / diagonal turning trajectory
    verts.clear();
    offroad::world::TireTrackSegment turnSeg{};
    turnSeg.start_pos = {1.0f, 0.0f, 2.0f};
    turnSeg.end_pos = {1.6f, 0.0f, 1.2f};
    turnSeg.width_m = 0.26f;
    offroad::renderer::appendGrassWheelDirQuadVertices(turnSeg, verts);
    check(verts.size() == 6, "Curved segment emits 6 quad vertices");
    const float len = std::sqrt(verts[0].dir_x * verts[0].dir_x + verts[0].dir_z * verts[0].dir_z);
    check(std::abs(len - 1.0f) < 1e-5f, "Curved travel direction is unit length");
    check(verts[0].dir_x > 0.5f && verts[0].dir_z < -0.7f, "Curved travel direction matches (+0.6, -0.8)");

    // 4. Stationary / zero-length segment produces no unstable vertices
    verts.clear();
    offroad::world::TireTrackSegment zeroSeg{};
    zeroSeg.start_pos = {3.0f, 0.0f, 4.0f};
    zeroSeg.end_pos = {3.0f, 0.0f, 4.0f};
    offroad::renderer::appendGrassWheelDirQuadVertices(zeroSeg, verts);
    check(verts.empty(), "Zero-displacement segment emits no unstable direction");
}

} // namespace

int main() {
    testVulkanGrassPipelineCreation();
    testWheelTravelDirectionQuads();

    if (gFailures == 0) {
        std::cout << "ALL VULKAN GRASS PIPELINE TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " VULKAN GRASS PIPELINE TEST(S) FAILED\n";
    return 1;
}
