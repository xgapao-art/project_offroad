#pragma once

#include "core/CliOptions.hpp"
#include "core/Config.hpp"
#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanFrameExecutor.hpp"
#include "renderer/VulkanFrameSync.hpp"
#include "renderer/VulkanGpuSelector.hpp"
#include "renderer/VulkanInstance.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"
#include "renderer/VulkanSurface.hpp"
#include "renderer/VulkanSwapchain.hpp"
#include "renderer/VulkanSwapchainImageViews.hpp"

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

struct SDL_Window;

namespace offroad::renderer {

class SceneRenderTargets;

struct RenderContextCreateInfo {
    SDL_Window* window = nullptr;
    const core::GraphicsConfig* graphics_config = nullptr;
    core::GpuSelectionOverride gpu_override{};
    GpuSelectionSource config_source = GpuSelectionSource::UserConfig;
    int drawable_width = 0;
    int drawable_height = 0;
    bool prefer_immediate_present = false;
    std::uint32_t frames_in_flight = kDefaultFramesInFlight;
};

struct RenderContextInitDiagnostics {
    std::vector<std::string> instance_warnings;
    std::vector<std::string> physical_device_warnings;
    std::vector<std::string> surface_warnings;
    std::vector<std::string> presentation_warnings;
    std::vector<std::string> swapchain_warnings;
};

struct SwapchainRecreateResult {
    bool formats_changed = false;
    VkExtent2D new_extent{};
    VkFormat new_color_format = VK_FORMAT_UNDEFINED;
    VkFormat new_depth_format = VK_FORMAT_UNDEFINED;
    std::size_t new_image_count = 0;
    std::vector<std::string> presentation_warnings;
    std::vector<std::string> swapchain_warnings;
};

class RenderContext {
public:
    RenderContext() = default;
    ~RenderContext() noexcept;

    RenderContext(const RenderContext&) = delete;
    RenderContext& operator=(const RenderContext&) = delete;

    RenderContext(RenderContext&& other) noexcept;
    RenderContext& operator=(RenderContext&& other) noexcept;

    [[nodiscard]]
    static bool validateCreateInfo(
        const RenderContextCreateInfo& info,
        std::string& error
    );

    [[nodiscard]]
    static std::optional<RenderContext> create(
        const RenderContextCreateInfo& info,
        RenderContextInitDiagnostics& diagnostics,
        std::string& error
    );

    void destroy() noexcept;

    [[nodiscard]]
    VkResult waitIdle() const noexcept;

    [[nodiscard]]
    bool recreateSwapchain(
        int drawableWidth,
        int drawableHeight,
        SceneRenderTargets& sceneTargets,
        std::span<const VkDescriptorSet> sceneDescriptorSets,
        std::span<const VkDescriptorSet> envCubemapDescriptorSets,
        SwapchainRecreateResult& result,
        std::string& error,
        VkExtent2D renderExtentOverride = {0, 0}
    );

    [[nodiscard]]
    bool vsync() const noexcept { return vsync_; }

    void setVsync(bool vsync) noexcept { vsync_ = vsync; }

    [[nodiscard]]
    bool isValid() const noexcept;

    [[nodiscard]]
    const VulkanInstance& instance() const noexcept { return *instance_; }

    [[nodiscard]]
    const VulkanPhysicalDevices& physicalDevices() const noexcept { return *physical_devices_; }

    [[nodiscard]]
    const VulkanSurface& surface() const noexcept { return *surface_; }

    [[nodiscard]]
    const VulkanDevice& device() const noexcept { return *device_; }

    [[nodiscard]]
    VulkanDevice& device() noexcept { return *device_; }

    [[nodiscard]]
    const VulkanSwapchain& swapchain() const noexcept { return *swapchain_; }

    [[nodiscard]]
    const VulkanSwapchainImageViews& swapchainImageViews() const noexcept { return *swapchain_image_views_; }

    [[nodiscard]]
    const VulkanFrameSync& frameSync() const noexcept { return *frame_sync_; }

    [[nodiscard]]
    VulkanFrameSync& frameSync() noexcept { return *frame_sync_; }

    [[nodiscard]]
    const VulkanCommandPool& commandPool() const noexcept { return *command_pool_; }

    [[nodiscard]]
    VulkanCommandPool& commandPool() noexcept { return *command_pool_; }

    [[nodiscard]]
    const VulkanFrameExecutor& frameExecutor() const noexcept { return *frame_executor_; }

    [[nodiscard]]
    VulkanFrameExecutor& frameExecutor() noexcept { return *frame_executor_; }

    [[nodiscard]]
    const GpuSelectionResult& gpuSelection() const noexcept { return gpu_selection_; }

    [[nodiscard]]
    const std::vector<DeviceSurfaceDiagnostics>& surfaceDiagnostics() const noexcept {
        return surface_diagnostics_;
    }

    [[nodiscard]]
    std::size_t selectedDeviceIndex() const noexcept { return selected_device_index_; }

    [[nodiscard]]
    const std::string& selectedGpuName() const noexcept { return gpu_selection_.device_name; }

private:
    // Ordered by creation so destroy() and reverse member teardown always
    // dismantle swapchain/sync/commands before device, surface, and instance.
    std::optional<VulkanInstance> instance_;
    std::optional<VulkanPhysicalDevices> physical_devices_;
    std::optional<VulkanSurface> surface_;
    std::optional<VulkanDevice> device_;
    std::optional<VulkanSwapchain> swapchain_;
    std::optional<VulkanSwapchainImageViews> swapchain_image_views_;
    std::optional<VulkanFrameSync> frame_sync_;
    std::optional<VulkanCommandPool> command_pool_;
    std::optional<VulkanFrameExecutor> frame_executor_;

    GpuSelectionResult gpu_selection_{};
    std::vector<DeviceSurfaceDiagnostics> surface_diagnostics_{};
    std::size_t selected_device_index_ = 0;
    bool vsync_ = true;
    bool prefer_immediate_present_ = false;
    std::uint32_t frames_in_flight_ = kDefaultFramesInFlight;
};

} // namespace offroad::renderer
