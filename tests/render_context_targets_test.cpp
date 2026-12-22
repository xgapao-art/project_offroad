#include "renderer/RenderContext.hpp"
#include "renderer/SceneRenderTargets.hpp"
#include "renderer/VulkanFrameExecutor.hpp"

#include <iostream>
#include <string>
#include <utility>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #expr "\n";   \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

void testFrameRenderInputsDefaults() {
    offroad::renderer::FrameRenderInputs inputs{};
    CHECK(inputs.depth_image == nullptr);
    CHECK(inputs.depth_image_handle == VK_NULL_HANDLE);
    CHECK(inputs.depth_image_view == VK_NULL_HANDLE);
    CHECK(inputs.depth_format == VK_FORMAT_UNDEFINED);
    CHECK(inputs.draw_batch == nullptr);
    CHECK(inputs.overlay == nullptr);
    CHECK(inputs.shadow_pass == nullptr);
    CHECK(inputs.track_mask == nullptr);
    CHECK(inputs.smoke == nullptr);
    CHECK(inputs.grass == nullptr);
    CHECK(inputs.grass_deform_mask == nullptr);
    CHECK(inputs.water == nullptr);
    CHECK(inputs.water_sim == nullptr);
    CHECK(inputs.mud == nullptr);
    CHECK(inputs.ssr == nullptr);
    CHECK(inputs.env_cubemap == nullptr);
    CHECK(inputs.vehicle_wetness == nullptr);
    CHECK(inputs.lagoon_ice == nullptr);
    CHECK(inputs.precipitation == nullptr);
    CHECK(inputs.snow_mask == nullptr);
    CHECK(inputs.track_profile_mask == nullptr);
    CHECK(inputs.gpu_timestamps == nullptr);
    CHECK(!inputs.skip_frame_fence_wait);
}

void testSceneRenderTargetsSizingAndLifecycle() {
    using offroad::renderer::SceneRenderTargets;

    CHECK(SceneRenderTargets::computeEnvCubemapMipLevels(0u) == 0u);
    CHECK(SceneRenderTargets::computeEnvCubemapMipLevels(1u) == 1u);
    CHECK(SceneRenderTargets::computeEnvCubemapMipLevels(2u) == 2u);
    CHECK(SceneRenderTargets::computeEnvCubemapMipLevels(64u) == 7u);
    CHECK(SceneRenderTargets::computeEnvCubemapMipLevels(SceneRenderTargets::kEnvCubemapSize) ==
          SceneRenderTargets::kEnvCubemapMipLevels);

    CHECK(!SceneRenderTargets::isValidTargetExtent(VkExtent2D{0u, 0u}));
    CHECK(!SceneRenderTargets::isValidTargetExtent(VkExtent2D{1280u, 0u}));
    CHECK(!SceneRenderTargets::isValidTargetExtent(VkExtent2D{0u, 720u}));
    CHECK(SceneRenderTargets::isValidTargetExtent(VkExtent2D{1280u, 720u}));

    SceneRenderTargets targets;
    CHECK(!targets.hasDepthImage());
    CHECK(!targets.hasShadowMap());
    CHECK(!targets.hasSsrTargets());
    CHECK(!targets.hasEnvCubemapTargets());
    CHECK(targets.depthImage() == nullptr);
    CHECK(targets.shadowMap() == nullptr);
    CHECK(!targets.isEnvCubemapInitialized());

    targets.setEnvCubemapInitialized(true);
    CHECK(targets.isEnvCubemapInitialized());
    targets.invalidateEnvCubemap();
    CHECK(!targets.isEnvCubemapInitialized());

    // Empty pass-data helpers return safe null/zero structs.
    const auto ssrData = targets.makeSsrSceneCopyData(nullptr);
    CHECK(ssrData.color_image == VK_NULL_HANDLE);
    CHECK(ssrData.depth_image == VK_NULL_HANDLE);
    CHECK(ssrData.extent.width == 0u);
    CHECK(ssrData.extent.height == 0u);
    CHECK(ssrData.vehicle_draw_batch == nullptr);

    const auto shadowData = targets.makeShadowPassData(VK_NULL_HANDLE, VK_NULL_HANDLE);
    CHECK(shadowData.shadow_image == VK_NULL_HANDLE);
    CHECK(shadowData.shadow_image_view == VK_NULL_HANDLE);
    CHECK(shadowData.extent.width == 0u);
    CHECK(shadowData.extent.height == 0u);

    // Safe empty destroy, move construction, move assignment, and moved-from destroy.
    targets.destroySwapchainDependent();
    targets.destroy();

    targets.setEnvCubemapInitialized(true);
    SceneRenderTargets moved(std::move(targets));
    CHECK(moved.isEnvCubemapInitialized());
    CHECK(!targets.isEnvCubemapInitialized());
    targets.destroy();

    SceneRenderTargets moveAssigned;
    moveAssigned = std::move(moved);
    CHECK(moveAssigned.isEnvCubemapInitialized());
    CHECK(!moved.isEnvCubemapInitialized());
    moved.destroy();
    moveAssigned.destroy();
    CHECK(!moveAssigned.isEnvCubemapInitialized());
}

void testRenderContextValidationAndLifecycle() {
    using offroad::renderer::RenderContext;
    using offroad::renderer::RenderContextCreateInfo;
    using offroad::renderer::RenderContextInitDiagnostics;
    using offroad::renderer::SceneRenderTargets;
    using offroad::renderer::SwapchainRecreateResult;

    // Validation catches invalid inputs cleanly without touching Vulkan/SDL.
    std::string error;
    RenderContextCreateInfo info{};
    CHECK(!RenderContext::validateCreateInfo(info, error));
    CHECK(!error.empty());

    offroad::core::GraphicsConfig gfxCfg{};
    info.window = reinterpret_cast<SDL_Window*>(0x1);
    info.graphics_config = nullptr;
    CHECK(!RenderContext::validateCreateInfo(info, error));

    info.graphics_config = &gfxCfg;
    info.drawable_width = 0;
    info.drawable_height = 720;
    CHECK(!RenderContext::validateCreateInfo(info, error));

    info.drawable_width = 1280;
    info.drawable_height = -1;
    CHECK(!RenderContext::validateCreateInfo(info, error));

    info.drawable_height = 720;
    info.frames_in_flight = 0u;
    CHECK(!RenderContext::validateCreateInfo(info, error));

    info.frames_in_flight = 2u;
    CHECK(RenderContext::validateCreateInfo(info, error));
    CHECK(error.empty());

    // RenderContext::create fails gracefully on invalid CreateInfo without touching GPU.
    RenderContextCreateInfo badInfo{};
    RenderContextInitDiagnostics diag{};
    const auto created = RenderContext::create(badInfo, diag, error);
    CHECK(!created.has_value());
    CHECK(!error.empty());

    // Default-constructed, moved, and destroyed RenderContext are safe no-ops.
    RenderContext ctx;
    CHECK(!ctx.isValid());
    CHECK(ctx.waitIdle() == VK_SUCCESS);

    SceneRenderTargets targets;
    SwapchainRecreateResult recreateRes{};
    CHECK(!ctx.recreateSwapchain(1280, 720, targets, {}, {}, recreateRes, error));
    CHECK(!error.empty());

    ctx.destroy();
    CHECK(!ctx.isValid());

    RenderContext moved(std::move(ctx));
    CHECK(!moved.isValid());
    CHECK(ctx.waitIdle() == VK_SUCCESS);
    ctx.destroy();

    RenderContext moveAssigned;
    moveAssigned = std::move(moved);
    CHECK(!moveAssigned.isValid());
    CHECK(moved.waitIdle() == VK_SUCCESS);
    moved.destroy();
    moveAssigned.destroy();
}

} // namespace

int main() {
    testFrameRenderInputsDefaults();
    testSceneRenderTargetsSizingAndLifecycle();
    testRenderContextValidationAndLifecycle();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All RenderContext/SceneRenderTargets tests passed.\n";
    return 0;
}
