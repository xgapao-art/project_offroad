#include "renderer/VulkanWaterPipeline.hpp"
#include "renderer/VulkanWaterSim.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::cerr << __FILE__ << ":" << __LINE__ << ": Check failed: "        \
                      << #expr << '\n';                                           \
            ++g_failures;                                                         \
        }                                                                         \
    } while (false)

struct WaterMockTracker {
    int create_shader_calls = 0;
    int destroy_shader_calls = 0;
    int create_layout_calls = 0;
    int destroy_layout_calls = 0;
    int create_pipeline_calls = 0;
    int destroy_pipeline_calls = 0;
    VkCullModeFlags last_cull_mode = VK_CULL_MODE_BACK_BIT;
    VkBool32 last_depth_test = VK_FALSE;
    VkBool32 last_depth_write = VK_TRUE;
    VkBool32 last_blend_enable = VK_FALSE;
    VkPushConstantRange last_push_range{};

    static WaterMockTracker*& active() {
        static WaterMockTracker* ptr = nullptr;
        return ptr;
    }
};

VkDevice fakeDevice() { return reinterpret_cast<VkDevice>(0x1234); }

VkResult mockCreateShader(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule* m) {
    auto* t = WaterMockTracker::active();
    ++t->create_shader_calls;
    *m = reinterpret_cast<VkShaderModule>(static_cast<std::uintptr_t>(0x100 + t->create_shader_calls));
    return VK_SUCCESS;
}
void mockDestroyShader(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {
    ++WaterMockTracker::active()->destroy_shader_calls;
}
VkResult mockCreateLayout(VkDevice, const VkPipelineLayoutCreateInfo* info, const VkAllocationCallbacks*, VkPipelineLayout* l) {
    auto* t = WaterMockTracker::active();
    ++t->create_layout_calls;
    if (info && info->pushConstantRangeCount > 0 && info->pPushConstantRanges) {
        t->last_push_range = info->pPushConstantRanges[0];
    }
    *l = reinterpret_cast<VkPipelineLayout>(0x200);
    return VK_SUCCESS;
}
void mockDestroyLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {
    ++WaterMockTracker::active()->destroy_layout_calls;
}
VkResult mockCreatePipeline(VkDevice, VkPipelineCache, std::uint32_t, const VkGraphicsPipelineCreateInfo* info, const VkAllocationCallbacks*, VkPipeline* p) {
    auto* t = WaterMockTracker::active();
    ++t->create_pipeline_calls;
    if (info) {
        t->last_cull_mode = info->pRasterizationState->cullMode;
        t->last_depth_test = info->pDepthStencilState->depthTestEnable;
        t->last_depth_write = info->pDepthStencilState->depthWriteEnable;
        t->last_blend_enable = info->pColorBlendState->pAttachments[0].blendEnable;
    }
    *p = reinterpret_cast<VkPipeline>(0x300);
    return VK_SUCCESS;
}
void mockDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*) {
    ++WaterMockTracker::active()->destroy_pipeline_calls;
}

offroad::renderer::MeshPipelineOps makeOps() {
    offroad::renderer::MeshPipelineOps ops{};
    ops.create_shader_module = mockCreateShader;
    ops.destroy_shader_module = mockDestroyShader;
    ops.create_pipeline_layout = mockCreateLayout;
    ops.destroy_pipeline_layout = mockDestroyLayout;
    ops.create_graphics_pipelines = mockCreatePipeline;
    ops.destroy_pipeline = mockDestroyPipeline;
    return ops;
}

void testWaterPipelineAndConfig() {
    WaterMockTracker tracker{};
    WaterMockTracker::active() = &tracker;
    const std::vector<std::uint8_t> dummySpv = {0x03, 0x02, 0x23, 0x07};
    offroad::renderer::WaterPipelineConfig cfg{};
    cfg.color_format = VK_FORMAT_B8G8R8A8_SRGB;
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;
    std::string error;

    {
        auto pipe = offroad::renderer::VulkanWaterPipeline::create(
            fakeDevice(), dummySpv, dummySpv, cfg, error, makeOps()
        );
        CHECK(pipe.has_value());
        CHECK(error.empty());
        CHECK(tracker.last_cull_mode == VK_CULL_MODE_NONE);
        CHECK(tracker.last_depth_test == VK_TRUE);
        CHECK(tracker.last_depth_write == VK_FALSE);
        CHECK(tracker.last_blend_enable == VK_TRUE);
        CHECK(tracker.last_push_range.size == sizeof(offroad::renderer::WaterPushConstants));
    }

    CHECK(tracker.destroy_pipeline_calls == 1);
    CHECK(tracker.destroy_layout_calls == 1);

    offroad::world::WaterLagoonConfig lagoon{};
    lagoon.world_min_x = -40.0f;
    lagoon.world_min_z = -10.0f;
    lagoon.world_size_x = 80.0f;
    lagoon.world_size_z = 50.0f;
    lagoon.water_level_y = -0.35f;
    const auto simCfg = offroad::renderer::makeWaterSimConfig(lagoon);
    CHECK(simCfg.world_min_x == -40.0f);
    CHECK(simCfg.world_min_z == -10.0f);
    CHECK(simCfg.world_size_x == 80.0f);
    CHECK(simCfg.world_size_z == 50.0f);
    CHECK(simCfg.water_level_y == -0.35f);
    CHECK(simCfg.resolution == 512u);
    CHECK(simCfg.wave_speed_mps > 1.0f);
    CHECK(simCfg.damping > 0.0f && simCfg.damping < 0.2f);
    // Exact 2-substep alignment with 60 Hz benchmark fixed step keeps ping-pong wave views deterministic.
    CHECK(2.0f * simCfg.fixed_timestep_sec == (1.0f / 60.0f));

    CHECK(!offroad::renderer::VulkanWaterSim::create(
        VK_NULL_HANDLE, fakeDevice(), dummySpv, dummySpv, simCfg, error
    ).has_value());
    CHECK(!error.empty());
}

} // namespace

int main() {
    testWaterPipelineAndConfig();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanWater tests passed.\n";
    return 0;
}
