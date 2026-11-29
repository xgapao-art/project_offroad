#include "renderer/VulkanOverlayPipeline.hpp"

#include <array>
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

struct OverlayPipelineMockTracker {
    int create_shader_calls = 0;
    int destroy_shader_calls = 0;
    int create_layout_calls = 0;
    int destroy_layout_calls = 0;
    int create_pipeline_calls = 0;
    int destroy_pipeline_calls = 0;
    VkCullModeFlags last_cull_mode = VK_CULL_MODE_BACK_BIT;
    VkBool32 last_depth_test = VK_TRUE;
    VkBool32 last_depth_write = VK_TRUE;
    VkBool32 last_blend_enable = VK_FALSE;
    VkPushConstantRange last_push_range{};

    static OverlayPipelineMockTracker*& active() {
        static OverlayPipelineMockTracker* ptr = nullptr;
        return ptr;
    }
};

VkDevice fakeDevice(std::uintptr_t v) {
    return reinterpret_cast<VkDevice>(v);
}

VkResult mockCreateShaderModule(
    VkDevice,
    const VkShaderModuleCreateInfo*,
    const VkAllocationCallbacks*,
    VkShaderModule* pShaderModule
) {
    auto* t = OverlayPipelineMockTracker::active();
    ++t->create_shader_calls;
    *pShaderModule = reinterpret_cast<VkShaderModule>(
        static_cast<std::uintptr_t>(0x100 + t->create_shader_calls)
    );
    return VK_SUCCESS;
}

void mockDestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {
    ++OverlayPipelineMockTracker::active()->destroy_shader_calls;
}

VkResult mockCreatePipelineLayout(
    VkDevice,
    const VkPipelineLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks*,
    VkPipelineLayout* pPipelineLayout
) {
    auto* t = OverlayPipelineMockTracker::active();
    ++t->create_layout_calls;
    if (pCreateInfo && pCreateInfo->pushConstantRangeCount > 0 && pCreateInfo->pPushConstantRanges) {
        t->last_push_range = pCreateInfo->pPushConstantRanges[0];
    }
    *pPipelineLayout = reinterpret_cast<VkPipelineLayout>(0x200);
    return VK_SUCCESS;
}

void mockDestroyPipelineLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {
    ++OverlayPipelineMockTracker::active()->destroy_layout_calls;
}

VkResult mockCreateGraphicsPipelines(
    VkDevice,
    VkPipelineCache,
    std::uint32_t,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks*,
    VkPipeline* pPipelines
) {
    auto* t = OverlayPipelineMockTracker::active();
    ++t->create_pipeline_calls;
    if (pCreateInfos) {
        if (pCreateInfos->pRasterizationState) {
            t->last_cull_mode = pCreateInfos->pRasterizationState->cullMode;
        }
        if (pCreateInfos->pDepthStencilState) {
            t->last_depth_test = pCreateInfos->pDepthStencilState->depthTestEnable;
            t->last_depth_write = pCreateInfos->pDepthStencilState->depthWriteEnable;
        }
        if (pCreateInfos->pColorBlendState &&
            pCreateInfos->pColorBlendState->attachmentCount > 0 &&
            pCreateInfos->pColorBlendState->pAttachments) {
            t->last_blend_enable = pCreateInfos->pColorBlendState->pAttachments[0].blendEnable;
        }
    }
    *pPipelines = reinterpret_cast<VkPipeline>(0x300);
    return VK_SUCCESS;
}

void mockDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*) {
    ++OverlayPipelineMockTracker::active()->destroy_pipeline_calls;
}

offroad::renderer::MeshPipelineOps makeOps() {
    offroad::renderer::MeshPipelineOps ops{};
    ops.create_shader_module = mockCreateShaderModule;
    ops.destroy_shader_module = mockDestroyShaderModule;
    ops.create_pipeline_layout = mockCreatePipelineLayout;
    ops.destroy_pipeline_layout = mockDestroyPipelineLayout;
    ops.create_graphics_pipelines = mockCreateGraphicsPipelines;
    ops.destroy_pipeline = mockDestroyPipeline;
    return ops;
}

void testTextVertexGeneration() {
    std::array<offroad::renderer::OverlayVertex, 4096> verts{};
    const offroad::renderer::OverlayTextStyle style{};

    CHECK(offroad::renderer::buildOverlayTextVertices("", style, verts) == 0);

    const std::size_t count = offroad::renderer::buildOverlayTextVertices(
        "GPU: Test GPU\nFPS: 144",
        style,
        verts
    );
    CHECK(count > 0);
    CHECK((count % 6) == 0);

    // Capacity clamping: small buffer never overflows and stays triangle-aligned.
    std::array<offroad::renderer::OverlayVertex, 12> tiny{};
    const std::size_t clampedCount = offroad::renderer::buildOverlayTextVertices(
        "GPU: Test GPU\nFPS: 144",
        style,
        tiny
    );
    CHECK(clampedCount <= tiny.size());
    CHECK((clampedCount % 6) == 0);
}

void testOverlayPipelineStateAndLifetime() {
    OverlayPipelineMockTracker tracker{};
    OverlayPipelineMockTracker::active() = &tracker;
    const std::vector<std::uint8_t> dummySpv = {0x03, 0x02, 0x23, 0x07};
    offroad::renderer::OverlayPipelineConfig cfg{};
    cfg.color_format = VK_FORMAT_B8G8R8A8_SRGB;
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;
    std::string error;

    {
        auto pipe = offroad::renderer::VulkanOverlayPipeline::create(
            fakeDevice(1), dummySpv, dummySpv, cfg, error, makeOps()
        );
        CHECK(pipe.has_value());
        CHECK(error.empty());
        CHECK(tracker.last_cull_mode == VK_CULL_MODE_NONE);
        CHECK(tracker.last_depth_test == VK_FALSE);
        CHECK(tracker.last_depth_write == VK_FALSE);
        CHECK(tracker.last_blend_enable == VK_TRUE);
        CHECK(tracker.last_push_range.size == sizeof(offroad::renderer::OverlayPushConstants));
        CHECK(tracker.last_push_range.stageFlags == VK_SHADER_STAGE_VERTEX_BIT);
    }

    CHECK(tracker.destroy_pipeline_calls == 1);
    CHECK(tracker.destroy_layout_calls == 1);
}

} // namespace

int main() {
    testTextVertexGeneration();
    testOverlayPipelineStateAndLifetime();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanOverlayPipeline tests passed.\n";
    return 0;
}
