#include "renderer/VulkanShadowMap.hpp"
#include "renderer/VulkanShadowPipeline.hpp"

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

struct ShadowMockTracker {
    int create_image_calls = 0;
    int destroy_image_calls = 0;
    int create_view_calls = 0;
    int destroy_view_calls = 0;
    int create_sampler_calls = 0;
    int destroy_sampler_calls = 0;
    int free_memory_calls = 0;
    VkExtent3D last_extent{};
    VkFilter last_mag_filter = VK_FILTER_NEAREST;
    VkCompareOp last_compare_op = VK_COMPARE_OP_NEVER;
    bool linear_supported = true;

    int create_pipeline_calls = 0;
    int destroy_pipeline_calls = 0;
    int destroy_layout_calls = 0;
    VkCullModeFlags last_cull_mode = VK_CULL_MODE_BACK_BIT;
    VkBool32 last_depth_bias = VK_FALSE;
    std::uint32_t last_color_attachments = 1;

    static ShadowMockTracker*& active() {
        static ShadowMockTracker* ptr = nullptr;
        return ptr;
    }
};

VkPhysicalDevice fakePhysDev() { return reinterpret_cast<VkPhysicalDevice>(0x1111); }
VkDevice fakeDev() { return reinterpret_cast<VkDevice>(0x2222); }

void mockGetPhysProps(VkPhysicalDevice, VkPhysicalDeviceProperties* props) {
    *props = VkPhysicalDeviceProperties{};
    props->limits.maxImageDimension2D = 16384;
}

void mockGetFmtProps(VkPhysicalDevice, VkFormat fmt, VkFormatProperties* props) {
    *props = VkFormatProperties{};
    if (fmt == VK_FORMAT_D32_SFLOAT) {
        props->optimalTilingFeatures =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            (ShadowMockTracker::active()->linear_supported
                ? VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
                : 0u);
    }
}

void mockGetMemProps(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* props) {
    *props = VkPhysicalDeviceMemoryProperties{};
    props->memoryTypeCount = 1;
    props->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
}

VkResult mockCreateImage(VkDevice, const VkImageCreateInfo* info, const VkAllocationCallbacks*, VkImage* img) {
    auto* t = ShadowMockTracker::active();
    ++t->create_image_calls;
    t->last_extent = info->extent;
    *img = reinterpret_cast<VkImage>(0x3333);
    return VK_SUCCESS;
}

void mockDestroyImage(VkDevice, VkImage, const VkAllocationCallbacks*) {
    ++ShadowMockTracker::active()->destroy_image_calls;
}

void mockGetImageMemReq(VkDevice, VkImage, VkMemoryRequirements* req) {
    *req = VkMemoryRequirements{};
    req->size = 2048 * 2048 * 4;
    req->memoryTypeBits = 1;
}

VkResult mockAllocMem(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory* mem) {
    *mem = reinterpret_cast<VkDeviceMemory>(0x4444);
    return VK_SUCCESS;
}

void mockFreeMem(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
    ++ShadowMockTracker::active()->free_memory_calls;
}

VkResult mockBindImageMem(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) {
    return VK_SUCCESS;
}

VkResult mockCreateView(VkDevice, const VkImageViewCreateInfo*, const VkAllocationCallbacks*, VkImageView* view) {
    ++ShadowMockTracker::active()->create_view_calls;
    *view = reinterpret_cast<VkImageView>(0x5555);
    return VK_SUCCESS;
}

void mockDestroyView(VkDevice, VkImageView, const VkAllocationCallbacks*) {
    ++ShadowMockTracker::active()->destroy_view_calls;
}

VkResult mockCreateSampler(VkDevice, const VkSamplerCreateInfo* info, const VkAllocationCallbacks*, VkSampler* sampler) {
    auto* t = ShadowMockTracker::active();
    ++t->create_sampler_calls;
    t->last_mag_filter = info->magFilter;
    t->last_compare_op = info->compareOp;
    *sampler = reinterpret_cast<VkSampler>(0x6666);
    return VK_SUCCESS;
}

void mockDestroySampler(VkDevice, VkSampler, const VkAllocationCallbacks*) {
    ++ShadowMockTracker::active()->destroy_sampler_calls;
}

VkResult mockCreateShader(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule* m) {
    *m = reinterpret_cast<VkShaderModule>(0x7777);
    return VK_SUCCESS;
}

void mockDestroyShader(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {}

VkResult mockCreateLayout(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout* l) {
    *l = reinterpret_cast<VkPipelineLayout>(0x8888);
    return VK_SUCCESS;
}

void mockDestroyLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {
    ++ShadowMockTracker::active()->destroy_layout_calls;
}

VkResult mockCreatePipe(VkDevice, VkPipelineCache, std::uint32_t, const VkGraphicsPipelineCreateInfo* info, const VkAllocationCallbacks*, VkPipeline* p) {
    auto* t = ShadowMockTracker::active();
    ++t->create_pipeline_calls;
    t->last_cull_mode = info->pRasterizationState->cullMode;
    t->last_depth_bias = info->pRasterizationState->depthBiasEnable;
    const auto* rendering = static_cast<const VkPipelineRenderingCreateInfo*>(info->pNext);
    t->last_color_attachments = rendering->colorAttachmentCount;
    *p = reinterpret_cast<VkPipeline>(0x9999);
    return VK_SUCCESS;
}

void mockDestroyPipe(VkDevice, VkPipeline, const VkAllocationCallbacks*) {
    ++ShadowMockTracker::active()->destroy_pipeline_calls;
}

offroad::renderer::ShadowMapOps makeShadowMapOps() {
    offroad::renderer::ShadowMapOps ops{};
    ops.depth_ops.get_physical_device_format_properties = mockGetFmtProps;
    ops.depth_ops.get_physical_device_memory_properties = mockGetMemProps;
    ops.depth_ops.create_image = mockCreateImage;
    ops.depth_ops.destroy_image = mockDestroyImage;
    ops.depth_ops.get_image_memory_requirements = mockGetImageMemReq;
    ops.depth_ops.allocate_memory = mockAllocMem;
    ops.depth_ops.free_memory = mockFreeMem;
    ops.depth_ops.bind_image_memory = mockBindImageMem;
    ops.depth_ops.create_image_view = mockCreateView;
    ops.depth_ops.destroy_image_view = mockDestroyView;
    ops.get_physical_device_properties = mockGetPhysProps;
    ops.create_sampler = mockCreateSampler;
    ops.destroy_sampler = mockDestroySampler;
    return ops;
}

offroad::renderer::MeshPipelineOps makePipeOps() {
    offroad::renderer::MeshPipelineOps ops{};
    ops.create_shader_module = mockCreateShader;
    ops.destroy_shader_module = mockDestroyShader;
    ops.create_pipeline_layout = mockCreateLayout;
    ops.destroy_pipeline_layout = mockDestroyLayout;
    ops.create_graphics_pipelines = mockCreatePipe;
    ops.destroy_pipeline = mockDestroyPipe;
    return ops;
}

void testShadowMapCreationAndCleanup() {
    ShadowMockTracker tracker{};
    ShadowMockTracker::active() = &tracker;
    std::string error;

    {
        auto sm = offroad::renderer::VulkanShadowMap::create(
            fakePhysDev(), fakeDev(), 2048, error, makeShadowMapOps()
        );
        CHECK(sm.has_value());
        CHECK(error.empty());
        CHECK(sm->format() == VK_FORMAT_D32_SFLOAT);
        CHECK(sm->extent().width == 2048);
        CHECK(sm->extent().height == 2048);
        CHECK(sm->supportsLinearFiltering());
        CHECK(tracker.last_mag_filter == VK_FILTER_LINEAR);
        CHECK(tracker.last_compare_op == VK_COMPARE_OP_LESS_OR_EQUAL);
    }

    CHECK(tracker.destroy_sampler_calls == 1);
    CHECK(tracker.destroy_view_calls == 1);
    CHECK(tracker.destroy_image_calls == 1);
    CHECK(tracker.free_memory_calls == 1);

    // Fallback to NEAREST when linear filtering is unsupported on device
    tracker.linear_supported = false;
    auto smNearest = offroad::renderer::VulkanShadowMap::create(
        fakePhysDev(), fakeDev(), 2048, error, makeShadowMapOps()
    );
    CHECK(smNearest.has_value());
    CHECK(!smNearest->supportsLinearFiltering());
    CHECK(tracker.last_mag_filter == VK_FILTER_NEAREST);
}

void testShadowPipelineVariants() {
    ShadowMockTracker tracker{};
    ShadowMockTracker::active() = &tracker;
    const std::vector<std::uint8_t> dummySpv = {0x03, 0x02, 0x23, 0x07};
    std::string error;

    offroad::renderer::ShadowPipelineConfig cfg{};
    cfg.depth_format = VK_FORMAT_D32_SFLOAT;
    cfg.cull_mode = VK_CULL_MODE_BACK_BIT;
    {
        auto p = offroad::renderer::VulkanShadowPipeline::create(
            fakeDev(), dummySpv, cfg, error, makePipeOps()
        );
        CHECK(p.has_value());
        CHECK(tracker.last_cull_mode == VK_CULL_MODE_BACK_BIT);
        CHECK(tracker.last_depth_bias == VK_TRUE);
        CHECK(tracker.last_color_attachments == 0);
    }

    cfg.cull_mode = VK_CULL_MODE_NONE;
    {
        auto p2 = offroad::renderer::VulkanShadowPipeline::create(
            fakeDev(), dummySpv, cfg, error, makePipeOps()
        );
        CHECK(p2.has_value());
        CHECK(tracker.last_cull_mode == VK_CULL_MODE_NONE);
    }
    CHECK(tracker.destroy_pipeline_calls == 2);
    CHECK(tracker.destroy_layout_calls == 2);
}

} // namespace

int main() {
    testShadowMapCreationAndCleanup();
    testShadowPipelineVariants();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VulkanShadow tests passed.\n";
    return 0;
}
