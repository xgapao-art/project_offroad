#include "renderer/RenderContext.hpp"

#include "renderer/SceneRenderTargets.hpp"
#include "renderer/VulkanDevicePlan.hpp"
#include "renderer/VulkanQueueSelector.hpp"

#include <algorithm>
#include <utility>

namespace offroad::renderer {

RenderContext::~RenderContext() noexcept {
    destroy();
}

RenderContext::RenderContext(RenderContext&& other) noexcept
    : instance_(std::move(other.instance_))
    , physical_devices_(std::move(other.physical_devices_))
    , surface_(std::move(other.surface_))
    , device_(std::move(other.device_))
    , swapchain_(std::move(other.swapchain_))
    , swapchain_image_views_(std::move(other.swapchain_image_views_))
    , frame_sync_(std::move(other.frame_sync_))
    , command_pool_(std::move(other.command_pool_))
    , frame_executor_(std::move(other.frame_executor_))
    , gpu_selection_(std::move(other.gpu_selection_))
    , surface_diagnostics_(std::move(other.surface_diagnostics_))
    , selected_device_index_(std::exchange(other.selected_device_index_, 0))
    , vsync_(std::exchange(other.vsync_, true))
    , prefer_immediate_present_(std::exchange(other.prefer_immediate_present_, false))
    , frames_in_flight_(std::exchange(other.frames_in_flight_, kDefaultFramesInFlight)) {
    other.instance_.reset();
    other.physical_devices_.reset();
    other.surface_.reset();
    other.device_.reset();
    other.swapchain_.reset();
    other.swapchain_image_views_.reset();
    other.frame_sync_.reset();
    other.command_pool_.reset();
    other.frame_executor_.reset();
}

RenderContext& RenderContext::operator=(RenderContext&& other) noexcept {
    if (this != &other) {
        destroy();
        instance_ = std::move(other.instance_);
        physical_devices_ = std::move(other.physical_devices_);
        surface_ = std::move(other.surface_);
        device_ = std::move(other.device_);
        swapchain_ = std::move(other.swapchain_);
        swapchain_image_views_ = std::move(other.swapchain_image_views_);
        frame_sync_ = std::move(other.frame_sync_);
        command_pool_ = std::move(other.command_pool_);
        frame_executor_ = std::move(other.frame_executor_);
        gpu_selection_ = std::move(other.gpu_selection_);
        surface_diagnostics_ = std::move(other.surface_diagnostics_);
        selected_device_index_ = std::exchange(other.selected_device_index_, 0);
        vsync_ = std::exchange(other.vsync_, true);
        prefer_immediate_present_ = std::exchange(other.prefer_immediate_present_, false);
        frames_in_flight_ = std::exchange(other.frames_in_flight_, kDefaultFramesInFlight);

        other.instance_.reset();
        other.physical_devices_.reset();
        other.surface_.reset();
        other.device_.reset();
        other.swapchain_.reset();
        other.swapchain_image_views_.reset();
        other.frame_sync_.reset();
        other.command_pool_.reset();
        other.frame_executor_.reset();
    }
    return *this;
}

bool RenderContext::validateCreateInfo(
    const RenderContextCreateInfo& info,
    std::string& error
) {
    if (info.window == nullptr) {
        error = "Cannot create RenderContext with a null SDL_Window.";
        return false;
    }
    if (info.graphics_config == nullptr) {
        error = "Cannot create RenderContext with a null GraphicsConfig.";
        return false;
    }
    if (info.drawable_width <= 0 || info.drawable_height <= 0) {
        error = "Cannot create RenderContext with non-positive drawable dimensions.";
        return false;
    }
    if (info.frames_in_flight == 0u) {
        error = "Cannot create RenderContext with zero frames_in_flight.";
        return false;
    }
    error.clear();
    return true;
}

std::optional<RenderContext> RenderContext::create(
    const RenderContextCreateInfo& info,
    RenderContextInitDiagnostics& diagnostics,
    std::string& error
) {
    diagnostics = RenderContextInitDiagnostics{};
    if (!validateCreateInfo(info, error)) {
        return std::nullopt;
    }

    RenderContext ctx;
    ctx.vsync_ = info.graphics_config->vsync;
    ctx.prefer_immediate_present_ = info.prefer_immediate_present;
    ctx.frames_in_flight_ = info.frames_in_flight;

    ctx.instance_ = VulkanInstance::create(
        info.window,
        *info.graphics_config,
        error,
        diagnostics.instance_warnings
    );
    if (!ctx.instance_) {
        return std::nullopt;
    }

    ctx.physical_devices_ = VulkanPhysicalDevices::enumerate(
        ctx.instance_->handle(),
        error,
        diagnostics.physical_device_warnings
    );
    if (!ctx.physical_devices_) {
        return std::nullopt;
    }

    ctx.surface_ = VulkanSurface::create(
        *ctx.instance_,
        info.window,
        error,
        diagnostics.surface_warnings
    );
    if (!ctx.surface_) {
        return std::nullopt;
    }

    ctx.surface_diagnostics_ = ctx.surface_->queryDeviceDiagnostics(
        *ctx.physical_devices_,
        diagnostics.presentation_warnings
    );

    ctx.gpu_selection_ = selectPhysicalGpu(
        ctx.physical_devices_->devices(),
        ctx.surface_diagnostics_,
        *info.graphics_config,
        info.gpu_override,
        info.config_source
    );
    if (!ctx.gpu_selection_.succeeded) {
        error = ctx.gpu_selection_.error_message;
        return std::nullopt;
    }

    ctx.selected_device_index_ = ctx.gpu_selection_.selected_device_index;
    const auto& selectedPhysicalDevice = ctx.physical_devices_->devices()[ctx.selected_device_index_];
    const auto& selectedSurfaceDiag = ctx.surface_diagnostics_[ctx.selected_device_index_];

    const auto queueSelection = selectQueueFamilies(selectedSurfaceDiag);
    if (!queueSelection.succeeded) {
        error = queueSelection.error_message;
        return std::nullopt;
    }

    const auto devicePlan = buildVulkanDevicePlan(
        ctx.gpu_selection_,
        selectedPhysicalDevice,
        selectedSurfaceDiag,
        queueSelection
    );
    if (!devicePlan.succeeded) {
        error = devicePlan.error_message;
        return std::nullopt;
    }

    ctx.device_ = VulkanDevice::create(devicePlan, error);
    if (!ctx.device_) {
        return std::nullopt;
    }

    SwapchainConfigRequest swapRequest;
    swapRequest.capabilities = selectedSurfaceDiag.capabilities;
    swapRequest.formats = selectedSurfaceDiag.formats;
    swapRequest.present_modes = selectedSurfaceDiag.present_modes;
    swapRequest.graphics_queue_family = ctx.device_->graphicsQueueFamily();
    swapRequest.present_queue_family = ctx.device_->presentQueueFamily();
    swapRequest.drawable_width = info.drawable_width;
    swapRequest.drawable_height = info.drawable_height;
    swapRequest.vsync = ctx.vsync_;
    swapRequest.prefer_immediate_present = ctx.prefer_immediate_present_;

    ctx.swapchain_ = VulkanSwapchain::create(
        ctx.device_->handle(),
        ctx.surface_->handle(),
        swapRequest,
        error,
        diagnostics.swapchain_warnings
    );
    if (!ctx.swapchain_) {
        return std::nullopt;
    }

    ctx.swapchain_image_views_ = VulkanSwapchainImageViews::create(
        ctx.device_->handle(),
        *ctx.swapchain_,
        error
    );
    if (!ctx.swapchain_image_views_) {
        return std::nullopt;
    }

    ctx.frame_sync_ = VulkanFrameSync::create(
        ctx.device_->handle(),
        ctx.frames_in_flight_,
        ctx.swapchain_->images().size(),
        error
    );
    if (!ctx.frame_sync_) {
        return std::nullopt;
    }

    ctx.command_pool_ = VulkanCommandPool::create(
        *ctx.device_,
        *ctx.frame_sync_,
        error
    );
    if (!ctx.command_pool_) {
        return std::nullopt;
    }

    ctx.frame_executor_ = VulkanFrameExecutor::create(
        *ctx.device_,
        error
    );
    if (!ctx.frame_executor_) {
        return std::nullopt;
    }

    error.clear();
    return ctx;
}

void RenderContext::destroy() noexcept {
    // Explicit strict reverse destruction order.
    frame_executor_.reset();
    command_pool_.reset();
    frame_sync_.reset();
    swapchain_image_views_.reset();
    swapchain_.reset();
    device_.reset();
    surface_.reset();
    physical_devices_.reset();
    instance_.reset();

    gpu_selection_ = GpuSelectionResult{};
    surface_diagnostics_.clear();
    selected_device_index_ = 0;
}

VkResult RenderContext::waitIdle() const noexcept {
    if (!device_.has_value() || device_->handle() == VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    return vkDeviceWaitIdle(device_->handle());
}

bool RenderContext::recreateSwapchain(
    int drawableWidth,
    int drawableHeight,
    SceneRenderTargets& sceneTargets,
    std::span<const VkDescriptorSet> sceneDescriptorSets,
    std::span<const VkDescriptorSet> envCubemapDescriptorSets,
    SwapchainRecreateResult& result,
    std::string& error,
    VkExtent2D renderExtentOverride
) {
    result = SwapchainRecreateResult{};

    if (!isValid()) {
        error = "Cannot recreate swapchain on an uninitialized RenderContext.";
        return false;
    }
    if (drawableWidth <= 0 || drawableHeight <= 0) {
        error = "Cannot recreate swapchain with non-positive drawable dimensions.";
        return false;
    }

    const VkFormat oldColorFormat = swapchain_->imageFormat();
    const VkFormat oldDepthFormat = sceneTargets.hasDepthImage()
        ? sceneTargets.depthImage()->format()
        : VK_FORMAT_UNDEFINED;

    const VkResult idleRes = waitIdle();
    if (idleRes != VK_SUCCESS) {
        error = "vkDeviceWaitIdle failed during swapchain recreation (VkResult " +
                std::to_string(static_cast<int>(idleRes)) + ").";
        return false;
    }

    // Strict swapchain-dependent teardown order before swapchain destruction.
    sceneTargets.destroySwapchainDependent();
    swapchain_image_views_.reset();
    swapchain_.reset();

    const auto surfaceDiags = surface_->queryDeviceDiagnostics(
        *physical_devices_,
        result.presentation_warnings
    );
    if (selected_device_index_ >= surfaceDiags.size()) {
        error = "selected GPU index out of range during swapchain recreation.";
        return false;
    }
    const auto& surfDiag = surfaceDiags[selected_device_index_];

    SwapchainConfigRequest swapRequest;
    swapRequest.capabilities = surfDiag.capabilities;
    swapRequest.formats = surfDiag.formats;
    swapRequest.present_modes = surfDiag.present_modes;
    swapRequest.graphics_queue_family = device_->graphicsQueueFamily();
    swapRequest.present_queue_family = device_->presentQueueFamily();
    swapRequest.drawable_width = drawableWidth;
    swapRequest.drawable_height = drawableHeight;
    swapRequest.vsync = vsync_;
    swapRequest.prefer_immediate_present = prefer_immediate_present_;

    swapchain_ = VulkanSwapchain::create(
        device_->handle(),
        surface_->handle(),
        swapRequest,
        error,
        result.swapchain_warnings
    );
    if (!swapchain_) {
        return false;
    }

    swapchain_image_views_ = VulkanSwapchainImageViews::create(
        device_->handle(),
        *swapchain_,
        error
    );
    if (!swapchain_image_views_) {
        return false;
    }

    const VkExtent2D swapExtent = swapchain_->extent();
    const bool useOffscreenScene =
        renderExtentOverride.width > 0u && renderExtentOverride.height > 0u &&
        (renderExtentOverride.width < swapExtent.width || renderExtentOverride.height < swapExtent.height);
    const VkExtent2D sceneExtent = useOffscreenScene
        ? VkExtent2D{
              std::min(renderExtentOverride.width, swapExtent.width),
              std::min(renderExtentOverride.height, swapExtent.height)
          }
        : swapExtent;

    if (!sceneTargets.createDepthImage(*device_, sceneExtent, error)) {
        return false;
    }

    if (useOffscreenScene) {
        if (!sceneTargets.recreateSceneColorTarget(
                *device_,
                sceneExtent,
                swapchain_->imageFormat(),
                error)) {
            return false;
        }
    } else {
        sceneTargets.destroySceneColorTarget();
    }

    if (!sceneTargets.recreateSsrTargets(
            *device_,
            *command_pool_,
            sceneExtent,
            swapchain_->imageFormat(),
            sceneTargets.depthImage()->format(),
            sceneDescriptorSets,
            envCubemapDescriptorSets,
            error)) {
        return false;
    }

    result.formats_changed =
        (swapchain_->imageFormat() != oldColorFormat ||
         sceneTargets.depthImage()->format() != oldDepthFormat);

    if (result.formats_changed) {
        if (!sceneTargets.recreateEnvCubemapTargets(
                *device_,
                *command_pool_,
                swapchain_->imageFormat(),
                sceneTargets.depthImage()->format(),
                sceneDescriptorSets,
                envCubemapDescriptorSets,
                error)) {
            return false;
        }
    }

    if (swapchain_->images().size() == frame_sync_->swapchainImageCount()) {
        frame_sync_->clearImageTracking();
    } else {
        auto replacementSync = VulkanFrameSync::create(
            device_->handle(),
            frames_in_flight_,
            swapchain_->images().size(),
            error
        );
        if (!replacementSync) {
            return false;
        }
        *frame_sync_ = std::move(*replacementSync);
    }

    result.new_extent = swapchain_->extent();
    result.new_color_format = swapchain_->imageFormat();
    result.new_depth_format = sceneTargets.depthImage()->format();
    result.new_image_count = swapchain_->images().size();
    error.clear();
    return true;
}

bool RenderContext::isValid() const noexcept {
    return instance_.has_value() &&
           physical_devices_.has_value() &&
           surface_.has_value() &&
           device_.has_value() &&
           swapchain_.has_value() &&
           swapchain_image_views_.has_value() &&
           frame_sync_.has_value() &&
           command_pool_.has_value() &&
           frame_executor_.has_value();
}

} // namespace offroad::renderer
