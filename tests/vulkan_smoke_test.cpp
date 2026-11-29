#include "renderer/VulkanSmokePipeline.hpp"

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

struct SmokeMockState {
    int create_shader_calls = 0;
    int destroy_shader_calls = 0;
    int create_layout_calls = 0;
    int destroy_layout_calls = 0;
    int create_pipeline_calls = 0;
    int destroy_pipeline_calls = 0;
    VkBool32 depth_test = VK_FALSE;
    VkBool32 depth_write = VK_TRUE;
    VkBool32 blend_enable = VK_FALSE;
    VkCullModeFlags cull_mode = VK_CULL_MODE_BACK_BIT;
    std::uint32_t push_constant_size = 0;

    static SmokeMockState*& active() {
        static SmokeMockState* ptr = nullptr;
        return ptr;
    }
};

VkResult mockCreateShader(VkDevice, const VkShaderModuleCreateInfo*,
                          const VkAllocationCallbacks*, VkShaderModule* out) {
    ++SmokeMockState::active()->create_shader_calls;
    *out = reinterpret_cast<VkShaderModule>(0x101);
    return VK_SUCCESS;
}

void mockDestroyShader(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {
    ++SmokeMockState::active()->destroy_shader_calls;
}

VkResult mockCreateLayout(VkDevice, const VkPipelineLayoutCreateInfo* info,
                          const VkAllocationCallbacks*, VkPipelineLayout* out) {
    auto* st = SmokeMockState::active();
    ++st->create_layout_calls;
    if (info && info->pushConstantRangeCount > 0 && info->pPushConstantRanges) {
        st->push_constant_size = info->pPushConstantRanges[0].size;
    }
    *out = reinterpret_cast<VkPipelineLayout>(0x202);
    return VK_SUCCESS;
}

void mockDestroyLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {
    ++SmokeMockState::active()->destroy_layout_calls;
}

VkResult mockCreatePipelines(VkDevice, VkPipelineCache, std::uint32_t,
                             const VkGraphicsPipelineCreateInfo* info,
                             const VkAllocationCallbacks*, VkPipeline* out) {
    auto* st = SmokeMockState::active();
    ++st->create_pipeline_calls;
    if (info && info->pDepthStencilState) {
        st->depth_test = info->pDepthStencilState->depthTestEnable;
        st->depth_write = info->pDepthStencilState->depthWriteEnable;
    }
    if (info && info->pColorBlendState && info->pColorBlendState->attachmentCount > 0) {
        st->blend_enable = info->pColorBlendState->pAttachments[0].blendEnable;
    }
    if (info && info->pRasterizationState) {
        st->cull_mode = info->pRasterizationState->cullMode;
    }
    *out = reinterpret_cast<VkPipeline>(0x303);
    return VK_SUCCESS;
}

void mockDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*) {
    ++SmokeMockState::active()->destroy_pipeline_calls;
}

void testSmokePipelineStateAndLifetime() {
    SmokeMockState st{};
    SmokeMockState::active() = &st;

    offroad::renderer::MeshPipelineOps ops{};
    ops.create_shader_module = mockCreateShader;
    ops.destroy_shader_module = mockDestroyShader;
    ops.create_pipeline_layout = mockCreateLayout;
    ops.destroy_pipeline_layout = mockDestroyLayout;
    ops.create_graphics_pipelines = mockCreatePipelines;
    ops.destroy_pipeline = mockDestroyPipeline;

    const std::vector<std::uint8_t> dummySpirv(16, 0u);
    offroad::renderer::SmokePipelineConfig cfg{};
    cfg.color_format = VK_FORMAT_B8G8R8A8_UNORM;
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;

    std::string err;
    {
        auto pipe = offroad::renderer::VulkanSmokePipeline::create(
            reinterpret_cast<VkDevice>(0x1234),
            dummySpirv,
            dummySpirv,
            cfg,
            err,
            ops
        );
        check(pipe.has_value(), "VulkanSmokePipeline::create succeeds");
        check(st.depth_test == VK_TRUE, "depth test enabled");
        check(st.depth_write == VK_FALSE, "depth write disabled");
        check(st.blend_enable == VK_TRUE, "alpha blending enabled");
        check(st.cull_mode == VK_CULL_MODE_NONE, "back-face culling disabled");
        check(st.push_constant_size == sizeof(offroad::renderer::SmokePushConstants),
              "push constants match SmokePushConstants");
    }

    check(st.create_shader_calls == 2 && st.destroy_shader_calls == 2,
          "shader modules cleaned up");
    check(st.create_layout_calls == 1 && st.destroy_layout_calls == 1,
          "pipeline layout destroyed");
    check(st.create_pipeline_calls == 1 && st.destroy_pipeline_calls == 1,
          "pipeline destroyed");
    SmokeMockState::active() = nullptr;
}

void testBillboardSortingAndVertexGeneration() {
    std::vector<offroad::world::SmokeParticle> particles(4);
    // Near particle (dark diesel soot)
    particles[0].active = true;
    particles[0].pos = {0.0f, 1.0f, 2.0f};
    particles[0].current_alpha = 0.6f;
    particles[0].current_size_m = 0.5f;
    particles[0].darkness = 0.95f;
    // Inactive particle (skipped)
    particles[1].active = false;
    // Far particle
    particles[2].active = true;
    particles[2].pos = {0.0f, 1.0f, 12.0f};
    particles[2].current_alpha = 0.25f;
    particles[2].current_size_m = 1.2f;
    particles[2].darkness = 0.20f;
    // Zero-alpha particle (skipped)
    particles[3].active = true;
    particles[3].pos = {0.0f, 1.0f, 5.0f};
    particles[3].current_alpha = 0.0f;
    particles[3].current_size_m = 0.8f;

    std::vector<std::pair<float, std::size_t>> scratch;
    std::vector<offroad::renderer::SmokeVertex> verts;
    const std::array<float, 3> camPos{0.0f, 1.0f, 0.0f};

    offroad::renderer::buildSortedSmokeBillboardVertices(particles, camPos, scratch, verts);
    check(verts.size() == 12, "only 2 active visible particles emit 12 vertices");
    if (verts.size() == 12) {
        // Back-to-front: far (z=12) first, near (z=2) second
        check(std::abs(verts[0].world_z - 12.0f) < 1e-4f, "farther particle sorted first");
        check(std::abs(verts[6].world_z - 2.0f) < 1e-4f, "nearer particle sorted second");
        check(verts[6].color_r < 0.08f, "high darkness keeps dark diesel color");
    }

    // Empty input produces 0 vertices without crash
    std::vector<offroad::world::SmokeParticle> empty;
    offroad::renderer::buildSortedSmokeBillboardVertices(empty, camPos, scratch, verts);
    check(verts.empty(), "empty particle list produces 0 vertices");
}

} // namespace

int main() {
    testSmokePipelineStateAndLifetime();
    testBillboardSortingAndVertexGeneration();

    if (gFailures == 0) {
        std::cout << "ALL VULKAN SMOKE TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " VULKAN SMOKE TEST(S) FAILED\n";
    return 1;
}
