#include "assets/AssetModel.hpp"
#include "renderer/VulkanMeshPipeline.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace offroad::renderer;

static_assert(sizeof(offroad::assets::AssetVertex) == StaticMeshVertexLayout{}.stride);
static_assert(offsetof(offroad::assets::AssetVertex, position) ==
              StaticMeshVertexLayout{}.position_offset);
static_assert(offsetof(offroad::assets::AssetVertex, normal) ==
              StaticMeshVertexLayout{}.normal_offset);

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

VkDevice fakeDevice(std::uintptr_t id) {
    return reinterpret_cast<VkDevice>(id);
}

struct PipelineMockTracker {
    int create_shader_calls = 0;
    int destroy_shader_calls = 0;
    int create_layout_calls = 0;
    int destroy_layout_calls = 0;
    int create_pipeline_calls = 0;
    int destroy_pipeline_calls = 0;

    VkPushConstantRange last_push_range{};
    VkFormat last_color_format = VK_FORMAT_UNDEFINED;
    VkFormat last_depth_format = VK_FORMAT_UNDEFINED;
    VkCullModeFlags last_cull_mode = 0;
    VkFrontFace last_front_face = VK_FRONT_FACE_CLOCKWISE;
    VkBool32 last_depth_test = VK_FALSE;
    std::vector<std::string> destroy_order;

    bool all_shader_pcode_aligned = true;
    int fail_on_shader_call = -1;
    VkResult next_layout_result = VK_SUCCESS;
    VkResult next_pipeline_result = VK_SUCCESS;

    std::uintptr_t next_id = 0x100;

    static PipelineMockTracker*& active() {
        static PipelineMockTracker* ptr = nullptr;
        return ptr;
    }
};

VkResult mockCreateShader(VkDevice, const VkShaderModuleCreateInfo* pInfo, const VkAllocationCallbacks*, VkShaderModule* pMod) {
    auto* t = PipelineMockTracker::active();
    if (reinterpret_cast<std::uintptr_t>(pInfo->pCode) % alignof(std::uint32_t) != 0) {
        t->all_shader_pcode_aligned = false;
    }
    if (t->fail_on_shader_call == t->create_shader_calls) {
        ++t->create_shader_calls;
        *pMod = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    ++t->create_shader_calls;
    *pMod = reinterpret_cast<VkShaderModule>(++t->next_id);
    return VK_SUCCESS;
}

void mockDestroyShader(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {
    ++PipelineMockTracker::active()->destroy_shader_calls;
}

VkResult mockCreateLayout(VkDevice, const VkPipelineLayoutCreateInfo* pInfo, const VkAllocationCallbacks*, VkPipelineLayout* pLayout) {
    auto* t = PipelineMockTracker::active();
    ++t->create_layout_calls;
    if (pInfo->pushConstantRangeCount > 0 && pInfo->pPushConstantRanges) {
        t->last_push_range = pInfo->pPushConstantRanges[0];
    }
    if (t->next_layout_result != VK_SUCCESS) {
        *pLayout = VK_NULL_HANDLE;
        return t->next_layout_result;
    }
    *pLayout = reinterpret_cast<VkPipelineLayout>(++t->next_id);
    return VK_SUCCESS;
}

void mockDestroyLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {
    auto* t = PipelineMockTracker::active();
    ++t->destroy_layout_calls;
    t->destroy_order.push_back("destroy_layout");
}

VkResult mockCreatePipelines(
    VkDevice,
    VkPipelineCache,
    std::uint32_t,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks*,
    VkPipeline* pPipelines
) {
    auto* t = PipelineMockTracker::active();
    ++t->create_pipeline_calls;
    const auto* rendering = static_cast<const VkPipelineRenderingCreateInfo*>(pCreateInfos->pNext);
    if (rendering && rendering->colorAttachmentCount > 0 && rendering->pColorAttachmentFormats) {
        t->last_color_format = rendering->pColorAttachmentFormats[0];
        t->last_depth_format = rendering->depthAttachmentFormat;
    }
    if (pCreateInfos->pRasterizationState) {
        t->last_cull_mode = pCreateInfos->pRasterizationState->cullMode;
        t->last_front_face = pCreateInfos->pRasterizationState->frontFace;
    }
    if (pCreateInfos->pDepthStencilState) {
        t->last_depth_test = pCreateInfos->pDepthStencilState->depthTestEnable;
    }
    if (t->next_pipeline_result != VK_SUCCESS) {
        *pPipelines = VK_NULL_HANDLE;
        return t->next_pipeline_result;
    }
    *pPipelines = reinterpret_cast<VkPipeline>(++t->next_id);
    return VK_SUCCESS;
}

void mockDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*) {
    auto* t = PipelineMockTracker::active();
    ++t->destroy_pipeline_calls;
    t->destroy_order.push_back("destroy_pipeline");
}

MeshPipelineOps makeOps() {
    MeshPipelineOps ops{};
    ops.create_shader_module = mockCreateShader;
    ops.destroy_shader_module = mockDestroyShader;
    ops.create_pipeline_layout = mockCreateLayout;
    ops.destroy_pipeline_layout = mockDestroyLayout;
    ops.create_graphics_pipelines = mockCreatePipelines;
    ops.destroy_pipeline = mockDestroyPipeline;
    return ops;
}

void testCreateMoveAndDestructionOrder() {
    PipelineMockTracker tracker{};
    PipelineMockTracker::active() = &tracker;
    const std::vector<std::uint8_t> dummySpv = {0x03, 0x02, 0x23, 0x07};
    StaticMeshPipelineConfig cfg{};
    cfg.color_format = VK_FORMAT_B8G8R8A8_SRGB;
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;
    std::string error = "stale";

    {
        auto pipe = VulkanMeshPipeline::create(fakeDevice(1), dummySpv, dummySpv, cfg, error, makeOps());
        CHECK(pipe.has_value());
        CHECK(error.empty());
        CHECK(tracker.create_shader_calls == 2);
        CHECK(tracker.destroy_shader_calls == 2); // Temporary modules destroyed immediately
        CHECK(tracker.last_push_range.size == sizeof(StaticMeshPushConstants));
        CHECK(tracker.last_color_format == VK_FORMAT_B8G8R8A8_SRGB);
        CHECK(tracker.last_depth_format == VK_FORMAT_D32_SFLOAT);
        CHECK(tracker.last_cull_mode == VK_CULL_MODE_BACK_BIT);
        CHECK(tracker.last_front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE);
        CHECK(tracker.last_depth_test == VK_TRUE);

        VulkanMeshPipeline moved(std::move(*pipe));
        CHECK(pipe->handle() == VK_NULL_HANDLE);
        CHECK(pipe->layout() == VK_NULL_HANDLE);
        CHECK(moved.handle() != VK_NULL_HANDLE);
    }

    CHECK(tracker.destroy_pipeline_calls == 1);
    CHECK(tracker.destroy_layout_calls == 1);
    CHECK(tracker.destroy_order.size() == 2);
    CHECK(tracker.destroy_order[0] == "destroy_pipeline");
    CHECK(tracker.destroy_order[1] == "destroy_layout");
}

void testFailureCleanupAndValidation() {
    const std::vector<std::uint8_t> dummySpv = {0x03, 0x02, 0x23, 0x07};
    StaticMeshPipelineConfig cfg{};
    cfg.color_format = VK_FORMAT_B8G8R8A8_SRGB;
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;
    std::string error;

    // 1. Validation rejections
    const std::vector<std::uint8_t> unalignedSpv = {1, 2, 3};
    CHECK(!VulkanMeshPipeline::create(VK_NULL_HANDLE, dummySpv, dummySpv, cfg, error, makeOps()).has_value());
    CHECK(!VulkanMeshPipeline::create(fakeDevice(1), unalignedSpv, dummySpv, cfg, error, makeOps()).has_value());

    // 2. Fragment shader creation failure cleans up vertex shader
    {
        PipelineMockTracker tracker{};
        tracker.fail_on_shader_call = 1;
        PipelineMockTracker::active() = &tracker;
        CHECK(!VulkanMeshPipeline::create(fakeDevice(1), dummySpv, dummySpv, cfg, error, makeOps()).has_value());
        CHECK(tracker.destroy_shader_calls == 1);
        CHECK(tracker.create_layout_calls == 0);
    }

    // 3. Pipeline creation failure cleans up shaders and pipeline layout
    {
        PipelineMockTracker tracker{};
        tracker.next_pipeline_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        PipelineMockTracker::active() = &tracker;
        CHECK(!VulkanMeshPipeline::create(fakeDevice(1), dummySpv, dummySpv, cfg, error, makeOps()).has_value());
        CHECK(tracker.destroy_shader_calls == 2);
        CHECK(tracker.destroy_layout_calls == 1);
        CHECK(tracker.destroy_pipeline_calls == 0);
    }

    // 4. Unaligned byte span input is safely copied into 4-byte aligned storage
    {
        PipelineMockTracker tracker{};
        PipelineMockTracker::active() = &tracker;
        const std::vector<std::uint8_t> padded = {0xFF, 0x03, 0x02, 0x23, 0x07};
        const std::span<const std::uint8_t> unalignedSpan(padded.data() + 1, 4);
        CHECK(reinterpret_cast<std::uintptr_t>(unalignedSpan.data()) % alignof(std::uint32_t) != 0);
        auto pipe = VulkanMeshPipeline::create(fakeDevice(1), unalignedSpan, unalignedSpan, cfg, error, makeOps());
        CHECK(pipe.has_value());
        CHECK(tracker.all_shader_pcode_aligned);
    }

    // 5. createFromFiles missing and empty SPIR-V inputs
    {
        PipelineMockTracker tracker{};
        PipelineMockTracker::active() = &tracker;
        CHECK(!VulkanMeshPipeline::createFromFiles(
            fakeDevice(1), "/nonexistent_vert.spv", "/nonexistent_frag.spv", cfg, error, makeOps()
        ).has_value());
        CHECK(!error.empty());

        const auto emptyPath = std::filesystem::temp_directory_path() / "offroad_empty_shader.spv";
        {
            std::ofstream out(emptyPath, std::ios::binary);
        }
        CHECK(!VulkanMeshPipeline::createFromFiles(
            fakeDevice(1), emptyPath, emptyPath, cfg, error, makeOps()
        ).has_value());
        CHECK(!error.empty());
        std::error_code ec;
        std::filesystem::remove(emptyPath, ec);
    }
}

void testDoubleSidedCullMode() {
    PipelineMockTracker tracker{};
    PipelineMockTracker::active() = &tracker;
    const std::vector<std::uint8_t> dummySpv = {0x03, 0x02, 0x23, 0x07};
    StaticMeshPipelineConfig cfg{};
    cfg.color_format = VK_FORMAT_B8G8R8A8_SRGB;
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;
    cfg.cull_mode = VK_CULL_MODE_NONE;
    std::string error;

    auto pipe = VulkanMeshPipeline::create(fakeDevice(1), dummySpv, dummySpv, cfg, error, makeOps());
    CHECK(pipe.has_value());
    CHECK(error.empty());
    CHECK(tracker.last_cull_mode == VK_CULL_MODE_NONE);
}

} // namespace

int main() {
    testCreateMoveAndDestructionOrder();
    testFailureCleanupAndValidation();
    testDoubleSidedCullMode();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanMeshPipeline tests passed.\n";
    return 0;
}
