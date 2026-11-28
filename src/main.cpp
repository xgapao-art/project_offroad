#include "core/CliOptions.hpp"
#include "core/Config.hpp"
#include "platform/Window.hpp"
#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanDevicePlan.hpp"
#include "renderer/VulkanFrameExecutor.hpp"
#include "renderer/VulkanFrameSync.hpp"
#include "renderer/VulkanGpuSelector.hpp"
#include "renderer/VulkanInstance.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"
#include "renderer/VulkanQueueSelector.hpp"
#include "renderer/VulkanSurface.hpp"
#include "renderer/VulkanSwapchain.hpp"
#include "renderer/VulkanSwapchainImageViews.hpp"

#include <SDL3/SDL.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::filesystem::path resolveDefaultConfigPath() {
    if (const char* basePath = SDL_GetBasePath()) {
        return std::filesystem::path(basePath) / "config" / "default_settings.json";
    }
    return std::filesystem::path("config") / "default_settings.json";
}

std::filesystem::path resolveUserConfigPath(std::string& error) {
    const auto dir = offroad::core::getUserConfigDirectory(&error);
    if (dir.empty()) {
        return {};
    }
    return dir / "settings.json";
}

void printConfig(const offroad::core::AppConfig& config) {
    std::cout << "Project Offroad Configuration:\n"
              << "  schema_version: " << config.schema_version << '\n'
              << "  graphics.gpu_selection: " << offroad::core::toString(config.graphics.gpu_selection) << '\n'
              << "  graphics.preferred_gpu_uuid: "
              << (config.graphics.preferred_gpu_uuid.empty() ? "<none>" : config.graphics.preferred_gpu_uuid) << '\n'
              << "  graphics.vsync: " << (config.graphics.vsync ? "true" : "false") << '\n'
              << "  graphics.validation_layers: " << (config.graphics.validation_layers ? "true" : "false") << '\n'
              << "  display.width: " << config.display.width << '\n'
              << "  display.height: " << config.display.height << '\n'
              << "  display.fullscreen: " << (config.display.fullscreen ? "true" : "false") << '\n'
              << "  display.borderless: " << (config.display.borderless ? "true" : "false") << '\n'
              << "  display.monitor: " << config.display.monitor << '\n'
              << "  performance.max_fps: " << config.performance.max_fps << '\n'
              << "  audio.master_volume: " << config.audio.master_volume << '\n'
              << "  audio.music_volume: " << config.audio.music_volume << '\n'
              << "  audio.effects_volume: " << config.audio.effects_volume << '\n';
}

void printWindowDiagnostics(const offroad::platform::WindowDiagnostics& diag) {
    std::cout << "Window Diagnostics:\n"
              << "  title: " << diag.title << '\n'
              << "  video_driver: " << (diag.video_driver.empty() ? "<unknown>" : diag.video_driver) << '\n'
              << "  mode: " << offroad::platform::toString(diag.mode) << '\n'
              << "  requested_resolution: " << diag.requested_width << "x" << diag.requested_height << '\n'
              << "  actual_size: " << diag.actual_width << "x" << diag.actual_height << '\n'
              << "  pixel_size: " << diag.pixel_width << "x" << diag.pixel_height << '\n'
              << "  requested_monitor: " << diag.requested_monitor << '\n'
              << "  selected_display: " << diag.display_id;
    if (!diag.display_name.empty()) {
        std::cout << " (" << diag.display_name << ")";
    }
    std::cout << '\n';
}

void printVulkanDiagnostics(const offroad::renderer::VulkanInstanceDiagnostics& diag) {
    std::cout << "Vulkan Instance Diagnostics:\n"
              << "  loader_version: " << offroad::renderer::formatVulkanVersion(diag.loader_version) << '\n'
              << "  requested_api_version: " << offroad::renderer::formatVulkanVersion(diag.requested_api_version) << '\n'
              << "  selected_api_version: " << offroad::renderer::formatVulkanVersion(diag.selected_api_version) << '\n'
              << "  validation_requested: " << (diag.validation_requested ? "true" : "false") << '\n'
              << "  validation_enabled: " << (diag.validation_enabled ? "true" : "false") << '\n'
              << "  debug_messenger_created: " << (diag.debug_messenger_created ? "true" : "false") << '\n'
              << "  enabled_extensions (" << diag.enabled_extensions.size() << "):";
    for (const auto& ext : diag.enabled_extensions) {
        std::cout << ' ' << ext;
    }
    std::cout << "\n  enabled_layers (" << diag.enabled_layers.size() << "):";
    if (diag.enabled_layers.empty()) {
        std::cout << " <none>";
    } else {
        for (const auto& layer : diag.enabled_layers) {
            std::cout << ' ' << layer;
        }
    }
    std::cout << '\n';
}

void printPhysicalDeviceDiagnostics(const offroad::renderer::VulkanPhysicalDevices& inventory) {
    std::cout << "Vulkan Physical Devices (" << inventory.size() << "):\n";
    if (inventory.empty()) {
        std::cout << "  <none>\n";
        return;
    }

    const auto& devices = inventory.devices();
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& dev = devices[i];
        std::cout << "  [" << i << "] " << dev.device_name
                  << " (" << offroad::renderer::toString(dev.device_type) << ")\n"
                  << "      vendor_id: 0x" << std::hex << std::setw(4) << std::setfill('0')
                  << dev.vendor_id
                  << "  device_id: 0x" << std::setw(4) << std::setfill('0')
                  << dev.device_id << std::dec << '\n'
                  << "      api_version: " << offroad::renderer::formatVulkanVersion(dev.api_version)
                  << "  driver_version: 0x" << std::hex << dev.driver_version << std::dec << '\n'
                  << "      device_uuid: " << dev.device_uuid_str
                  << (dev.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
                  << "      driver_uuid: " << dev.driver_uuid_str << '\n'
                  << "      queue_families (" << dev.queue_families.size() << "):\n";

        for (const auto& qf : dev.queue_families) {
            std::cout << "        [" << qf.index << "] count=" << qf.queue_count
                      << " flags=[" << offroad::renderer::formatQueueFlags(qf.flags) << "]"
                      << " timestamp_bits=" << qf.timestamp_valid_bits
                      << " min_transfer=("
                      << qf.min_image_transfer_granularity.width << ", "
                      << qf.min_image_transfer_granularity.height << ", "
                      << qf.min_image_transfer_granularity.depth << ")\n";
        }
    }
}

void printSurfaceDiagnostics(const std::vector<offroad::renderer::DeviceSurfaceDiagnostics>& surfaceDiags) {
    std::cout << "Vulkan Surface Diagnostics:\n"
              << "  surface_created: true\n\n"
              << "Presentation Support:\n";

    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        for (const auto& qf : dev.queue_families) {
            std::cout << "    queue_family[" << qf.queue_family_index << "]:"
                      << " graphics=" << (qf.supports_graphics ? "true" : "false")
                      << " compute=" << (qf.supports_compute ? "true" : "false")
                      << " transfer=" << (qf.supports_transfer ? "true" : "false")
                      << " present=";
            if (!qf.query_succeeded) {
                std::cout << "error(VkResult " << static_cast<int>(qf.query_result) << ")";
            } else {
                std::cout << (qf.supports_present ? "true" : "false");
            }
            std::cout << '\n';
        }
    }

    std::cout << "\nSurface Capabilities:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            if (dev.any_present_query_failed) {
                std::cout << "    unknown (presentation support query failed)\n";
            } else {
                std::cout << "    not supported (no queue family supports presentation to this surface)\n";
            }
            continue;
        }
        if (!dev.capabilities_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.capabilities_result) << ")\n";
            continue;
        }
        const auto& cap = dev.capabilities;
        std::cout << "    min_image_count: " << cap.minImageCount << '\n'
                  << "    max_image_count: " << offroad::renderer::formatMaxImageCount(cap.maxImageCount) << '\n'
                  << "    current_extent: " << offroad::renderer::formatCurrentExtent(cap.currentExtent) << '\n'
                  << "    min_image_extent: " << offroad::renderer::formatExtent2D(cap.minImageExtent) << '\n'
                  << "    max_image_extent: " << offroad::renderer::formatExtent2D(cap.maxImageExtent) << '\n'
                  << "    current_transform: " << offroad::renderer::formatSurfaceTransform(cap.currentTransform) << '\n'
                  << "    supported_transforms: " << offroad::renderer::formatSurfaceTransforms(cap.supportedTransforms) << '\n'
                  << "    supported_composite_alpha: " << offroad::renderer::formatCompositeAlphaFlags(cap.supportedCompositeAlpha) << '\n'
                  << "    supported_usage_flags: " << offroad::renderer::formatImageUsageFlags(cap.supportedUsageFlags) << '\n';
    }

    std::cout << "\nSurface Formats:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            std::cout << (dev.any_present_query_failed
                              ? "    unknown (presentation support query failed)\n"
                              : "    not supported\n");
            continue;
        }
        if (!dev.formats_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.formats_result) << ")\n";
            continue;
        }
        if (dev.formats.empty()) {
            std::cout << "    <none>\n";
            continue;
        }
        if (dev.formats.size() == 1 && dev.formats[0].format == VK_FORMAT_UNDEFINED) {
            std::cout << "    any format (VK_FORMAT_UNDEFINED), color_space="
                      << offroad::renderer::formatColorSpace(dev.formats[0].colorSpace) << '\n';
            continue;
        }
        for (const auto& fmt : dev.formats) {
            std::cout << "    " << offroad::renderer::formatVkFormat(fmt.format)
                      << " (" << offroad::renderer::formatColorSpace(fmt.colorSpace) << ")\n";
        }
    }

    std::cout << "\nPresent Modes:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            std::cout << (dev.any_present_query_failed
                              ? "    unknown (presentation support query failed)\n"
                              : "    not supported\n");
            continue;
        }
        if (!dev.present_modes_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.present_modes_result) << ")\n";
            continue;
        }
        if (dev.present_modes.empty()) {
            std::cout << "    <none>\n";
            continue;
        }
        for (VkPresentModeKHR mode : dev.present_modes) {
            std::cout << "    " << offroad::renderer::formatPresentMode(mode) << '\n';
        }
    }
}

void printGpuSelectionDiagnostics(const offroad::renderer::GpuSelectionResult& sel) {
    std::cout << "\nGPU Selection:\n"
              << "  selection_source: " << offroad::renderer::toString(sel.selection_source) << '\n'
              << "  requested_mode: " << offroad::core::toString(sel.requested_mode) << '\n';
    if (!sel.requested_uuid.empty()) {
        std::cout << "  requested_uuid: " << sel.requested_uuid << '\n';
    }
    std::cout << "  fallback_occurred: " << (sel.fallback_occurred ? "true" : "false") << '\n';
    if (sel.fallback_occurred && !sel.fallback_reason.empty()) {
        std::cout << "  fallback_reason: " << sel.fallback_reason << '\n';
    }
    std::cout << "  selected_gpu: " << sel.device_name
              << " (" << offroad::renderer::toString(sel.device_type) << ")\n"
              << "  selected_uuid: " << sel.device_uuid
              << (sel.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
              << "  swapchain_extension: " << (sel.supports_swapchain_extension ? "supported" : "unsupported") << '\n'
              << "  graphics_queue_family: " << sel.graphics_queue_family << '\n'
              << "  present_queue_family: " << sel.present_queue_family << '\n'
              << "  reason: " << sel.selection_reason << '\n';
}

void printLogicalDeviceDiagnostics(const offroad::renderer::VulkanDevice& device) {
    std::cout << "\nVulkan Logical Device:\n"
              << "  device_created: true\n"
              << "  graphics_queue_family: " << device.graphicsQueueFamily()
              << " (valid=" << (device.graphicsQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n"
              << "  present_queue_family: " << device.presentQueueFamily()
              << " (valid=" << (device.presentQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n"
              << "  graphics_and_present_shared: "
              << (device.graphicsAndPresentShared() ? "true" : "false") << '\n';
    if (device.computeQueueFamily().has_value()) {
        std::cout << "  compute_queue_family: " << *device.computeQueueFamily()
                  << " (valid=" << (device.computeQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n";
    }
    if (device.transferQueueFamily().has_value()) {
        std::cout << "  transfer_queue_family: " << *device.transferQueueFamily()
                  << " (valid=" << (device.transferQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n";
    }
}

void printSwapchainDiagnostics(const offroad::renderer::VulkanSwapchain& swapchain) {
    const auto& s = swapchain.settings();
    std::cout << "\nVulkan Swapchain:\n"
              << "  created: true\n"
              << "  image_count: " << swapchain.images().size() << '\n'
              << "  image_format: " << offroad::renderer::formatVkFormat(s.surface_format.format) << '\n'
              << "  color_space: " << offroad::renderer::formatColorSpace(s.surface_format.colorSpace) << '\n'
              << "  extent: " << offroad::renderer::formatExtent2D(s.extent) << '\n'
              << "  present_mode: " << offroad::renderer::formatPresentMode(s.present_mode) << '\n'
              << "  image_usage: " << offroad::renderer::formatImageUsageFlags(s.image_usage) << '\n'
              << "  sharing_mode: " << offroad::renderer::formatSharingMode(s.sharing_mode) << '\n'
              << "  graphics_queue_family: " << s.graphics_queue_family << '\n'
              << "  present_queue_family: " << s.present_queue_family << '\n'
              << "  composite_alpha: " << offroad::renderer::formatCompositeAlphaFlags(s.composite_alpha) << '\n';
}

void printSwapchainImageViewsDiagnostics(const offroad::renderer::VulkanSwapchainImageViews& imageViews) {
    std::cout << "\nVulkan Swapchain Image Views:\n"
              << "  created: true\n"
              << "  count: " << imageViews.count() << '\n'
              << "  format: " << offroad::renderer::formatVkFormat(imageViews.format()) << '\n';
}

void printFrameSyncDiagnostics(const offroad::renderer::VulkanFrameSync& frameSync) {
    std::cout << "\nVulkan Frame Sync:\n"
              << "  created: true\n"
              << "  frames_in_flight: " << frameSync.framesInFlight() << '\n'
              << "  image_available_semaphores: " << frameSync.imageAvailableSemaphores().size() << '\n'
              << "  in_flight_fences: " << frameSync.inFlightFences().size() << '\n'
              << "  render_finished_semaphores: " << frameSync.renderFinishedSemaphores().size() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    const auto cli = offroad::core::parseCliOptions(argc, argv);
    if (!cli.succeeded) {
        std::cerr << "Argument error: " << cli.error_message << '\n';
        return 1;
    }
    if (cli.help_requested) {
        std::cout << offroad::core::formatCliUsage(argc > 0 ? argv[0] : "project_offroad");
        return 0;
    }
    const bool configOnly = cli.config_only;

    const auto defaultConfigPath = resolveDefaultConfigPath();
    std::string userConfigDirError;
    const auto userConfigPath = resolveUserConfigPath(userConfigDirError);
    if (userConfigPath.empty()) {
        std::cerr << "Error: " << userConfigDirError << '\n';
        return 1;
    }

    std::cout << "Default config path: " << defaultConfigPath << '\n'
              << "User config path:    " << userConfigPath << '\n';

    auto result = offroad::core::Config::load(defaultConfigPath, userConfigPath);

    if (result.user_config_created) {
        std::cout << "Created new user configuration at: " << userConfigPath << '\n';
    }

    for (const auto& warning : result.warnings) {
        std::cerr << "Config warning: " << warning << '\n';
    }

    printConfig(result.config);

    if (configOnly) {
        return 0;
    }

    std::string windowError;
    std::vector<std::string> windowWarnings;
    auto window = offroad::platform::Window::create(
        result.config.display,
        windowError,
        windowWarnings
    );

    for (const auto& warning : windowWarnings) {
        std::cerr << "Window warning: " << warning << '\n';
    }

    if (!window) {
        std::cerr << "Error: " << windowError << '\n';
        return 1;
    }

    printWindowDiagnostics(window->diagnostics());

    std::string vkError;
    std::vector<std::string> vkWarnings;
    auto vulkanInstance = offroad::renderer::VulkanInstance::create(
        window->nativeHandle(),
        result.config.graphics,
        vkError,
        vkWarnings
    );

    for (const auto& warning : vkWarnings) {
        std::cerr << "Vulkan warning: " << warning << '\n';
    }

    if (!vulkanInstance) {
        std::cerr << "Error: " << vkError << '\n';
        return 1;
    }

    printVulkanDiagnostics(vulkanInstance->diagnostics());

    std::string pdError;
    std::vector<std::string> pdWarnings;
    auto physicalDevices = offroad::renderer::VulkanPhysicalDevices::enumerate(
        vulkanInstance->handle(),
        pdError,
        pdWarnings
    );

    for (const auto& warning : pdWarnings) {
        std::cerr << "Vulkan physical device warning: " << warning << '\n';
    }

    if (!physicalDevices) {
        std::cerr << "Error: " << pdError << '\n';
        return 1;
    }

    printPhysicalDeviceDiagnostics(*physicalDevices);

    std::string surfaceError;
    std::vector<std::string> surfaceWarnings;
    auto surface = offroad::renderer::VulkanSurface::create(
        *vulkanInstance,
        window->nativeHandle(),
        surfaceError,
        surfaceWarnings
    );

    for (const auto& warning : surfaceWarnings) {
        std::cerr << "Vulkan surface warning: " << warning << '\n';
    }

    if (!surface) {
        std::cerr << "Error: " << surfaceError << '\n';
        return 1;
    }

    std::optional<offroad::renderer::VulkanDevice> logicalDevice;
    std::optional<offroad::renderer::VulkanSwapchain> swapchain;
    std::optional<offroad::renderer::VulkanSwapchainImageViews> swapchainImageViews;
    std::optional<offroad::renderer::VulkanFrameSync> frameSync;
    std::optional<offroad::renderer::VulkanCommandPool> commandPool;
    std::optional<offroad::renderer::VulkanFrameExecutor> frameExecutor;
    std::size_t selectedDeviceIndex = 0;
    {
        std::vector<std::string> presentWarnings;
        const auto surfaceDiags = surface->queryDeviceDiagnostics(*physicalDevices, presentWarnings);
        for (const auto& warning : presentWarnings) {
            std::cerr << "Vulkan presentation warning: " << warning << '\n';
        }
        printSurfaceDiagnostics(surfaceDiags);

        const auto configSource = result.user_config_created
            ? offroad::renderer::GpuSelectionSource::DefaultConfig
            : offroad::renderer::GpuSelectionSource::UserConfig;

        const auto gpuSelection = offroad::renderer::selectPhysicalGpu(
            physicalDevices->devices(),
            surfaceDiags,
            result.config.graphics,
            cli.gpu_override,
            configSource
        );
        if (!gpuSelection.succeeded) {
            std::cerr << "Error: " << gpuSelection.error_message << '\n';
            return 1;
        }
        if (gpuSelection.manual_recovery_triggered) {
            const auto recovery = offroad::renderer::applyManualGpuRecovery(
                gpuSelection,
                result.config,
                userConfigPath
            );
            std::cerr << "GPU Selection Warning:\n"
                      << "  configured_mode: manual\n"
                      << "  configured_uuid: "
                      << (gpuSelection.requested_uuid.empty() ? "<none>" : gpuSelection.requested_uuid) << '\n'
                      << "  result: " << gpuSelection.manual_recovery_reason << '\n'
                      << "  recovery: switched to automatic\n"
                      << "  selected_gpu: " << gpuSelection.device_name << '\n'
                      << "  selected_uuid: " << gpuSelection.device_uuid
                      << (gpuSelection.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
                      << "  configuration_updated: " << (recovery.config_saved ? "true" : "false") << '\n';
            if (!recovery.config_saved && !recovery.save_error.empty()) {
                std::cerr << "  configuration_error: " << recovery.save_error << '\n';
            }
            for (const auto& warning : recovery.warnings) {
                std::cerr << "Config warning: " << warning << '\n';
            }
        }
        printGpuSelectionDiagnostics(gpuSelection);

        selectedDeviceIndex = gpuSelection.selected_device_index;
        const auto& selectedPhysicalDevice =
            physicalDevices->devices()[selectedDeviceIndex];
        const auto& selectedSurfaceDiag =
            surfaceDiags[selectedDeviceIndex];

        const auto queueSelection = offroad::renderer::selectQueueFamilies(selectedSurfaceDiag);
        if (!queueSelection.succeeded) {
            std::cerr << "Error: " << queueSelection.error_message << '\n';
            return 1;
        }

        const auto devicePlan = offroad::renderer::buildVulkanDevicePlan(
            gpuSelection,
            selectedPhysicalDevice,
            selectedSurfaceDiag,
            queueSelection
        );
        if (!devicePlan.succeeded) {
            std::cerr << "Error: " << devicePlan.error_message << '\n';
            return 1;
        }

        std::string deviceError;
        logicalDevice = offroad::renderer::VulkanDevice::create(devicePlan, deviceError);
        if (!logicalDevice) {
            std::cerr << "Error: " << deviceError << '\n';
            return 1;
        }
        printLogicalDeviceDiagnostics(*logicalDevice);

        const auto windowDiag = window->diagnostics();
        offroad::renderer::SwapchainConfigRequest swapRequest;
        swapRequest.capabilities = selectedSurfaceDiag.capabilities;
        swapRequest.formats = selectedSurfaceDiag.formats;
        swapRequest.present_modes = selectedSurfaceDiag.present_modes;
        swapRequest.graphics_queue_family = logicalDevice->graphicsQueueFamily();
        swapRequest.present_queue_family = logicalDevice->presentQueueFamily();
        swapRequest.drawable_width = windowDiag.pixel_width;
        swapRequest.drawable_height = windowDiag.pixel_height;
        swapRequest.vsync = result.config.graphics.vsync;

        std::string swapError;
        std::vector<std::string> swapWarnings;
        swapchain = offroad::renderer::VulkanSwapchain::create(
            logicalDevice->handle(),
            surface->handle(),
            swapRequest,
            swapError,
            swapWarnings
        );

        for (const auto& warning : swapWarnings) {
            std::cerr << "Vulkan swapchain warning: " << warning << '\n';
        }

        if (!swapchain) {
            std::cerr << "Error: " << swapError << '\n';
            return 1;
        }
        printSwapchainDiagnostics(*swapchain);

        std::string viewsError;
        swapchainImageViews = offroad::renderer::VulkanSwapchainImageViews::create(
            logicalDevice->handle(),
            *swapchain,
            viewsError
        );
        if (!swapchainImageViews) {
            std::cerr << "Error: " << viewsError << '\n';
            return 1;
        }
        printSwapchainImageViewsDiagnostics(*swapchainImageViews);

        std::string syncError;
        frameSync = offroad::renderer::VulkanFrameSync::create(
            logicalDevice->handle(),
            offroad::renderer::kDefaultFramesInFlight,
            swapchain->images().size(),
            syncError
        );
        if (!frameSync) {
            std::cerr << "Error: " << syncError << '\n';
            return 1;
        }
        printFrameSyncDiagnostics(*frameSync);

        std::string cmdError;
        commandPool = offroad::renderer::VulkanCommandPool::create(
            *logicalDevice,
            *frameSync,
            cmdError
        );
        if (!commandPool) {
            std::cerr << "Error: " << cmdError << '\n';
            return 1;
        }
        std::cout << "Vulkan Command Pool:\n"
                  << "  queue_family:    " << commandPool->queueFamilyIndex() << '\n'
                  << "  command_buffers: " << commandPool->commandBufferCount() << '\n';

        std::string execError;
        frameExecutor = offroad::renderer::VulkanFrameExecutor::create(
            *logicalDevice,
            execError
        );
        if (!frameExecutor) {
            std::cerr << "Error: " << execError << '\n';
            return 1;
        }
    }

    auto recreateSwapchain = [&]() -> bool {
        auto [drawableWidth, drawableHeight] = window->drawableSize();
        while (!window->shouldClose() &&
               (window->isMinimized() || drawableWidth <= 0 || drawableHeight <= 0)) {
            window->waitAndProcessEvents();
            std::tie(drawableWidth, drawableHeight) = window->drawableSize();
        }
        if (window->shouldClose()) {
            return true;
        }

        const VkResult idleRes = vkDeviceWaitIdle(logicalDevice->handle());
        if (idleRes != VK_SUCCESS) {
            std::cerr << "Error: vkDeviceWaitIdle failed during swapchain recreation (VkResult "
                      << static_cast<int>(idleRes) << ").\n";
            return false;
        }

        swapchainImageViews.reset();
        swapchain.reset();

        std::vector<std::string> presentWarnings;
        const auto surfaceDiags = surface->queryDeviceDiagnostics(*physicalDevices, presentWarnings);
        for (const auto& warning : presentWarnings) {
            std::cerr << "Vulkan presentation warning: " << warning << '\n';
        }
        if (selectedDeviceIndex >= surfaceDiags.size()) {
            std::cerr << "Error: selected GPU index out of range during swapchain recreation.\n";
            return false;
        }
        const auto& surfDiag = surfaceDiags[selectedDeviceIndex];

        offroad::renderer::SwapchainConfigRequest swapRequest;
        swapRequest.capabilities = surfDiag.capabilities;
        swapRequest.formats = surfDiag.formats;
        swapRequest.present_modes = surfDiag.present_modes;
        swapRequest.graphics_queue_family = logicalDevice->graphicsQueueFamily();
        swapRequest.present_queue_family = logicalDevice->presentQueueFamily();
        swapRequest.drawable_width = drawableWidth;
        swapRequest.drawable_height = drawableHeight;
        swapRequest.vsync = result.config.graphics.vsync;

        std::string swapError;
        std::vector<std::string> swapWarnings;
        swapchain = offroad::renderer::VulkanSwapchain::create(
            logicalDevice->handle(),
            surface->handle(),
            swapRequest,
            swapError,
            swapWarnings
        );
        for (const auto& warning : swapWarnings) {
            std::cerr << "Vulkan swapchain warning: " << warning << '\n';
        }
        if (!swapchain) {
            std::cerr << "Error: " << swapError << '\n';
            return false;
        }

        std::string viewsError;
        swapchainImageViews = offroad::renderer::VulkanSwapchainImageViews::create(
            logicalDevice->handle(),
            *swapchain,
            viewsError
        );
        if (!swapchainImageViews) {
            std::cerr << "Error: " << viewsError << '\n';
            return false;
        }

        if (swapchain->images().size() == frameSync->swapchainImageCount()) {
            frameSync->clearImageTracking();
        } else {
            std::string syncError;
            auto replacementSync = offroad::renderer::VulkanFrameSync::create(
                logicalDevice->handle(),
                offroad::renderer::kDefaultFramesInFlight,
                swapchain->images().size(),
                syncError
            );
            if (!replacementSync) {
                std::cerr << "Error: " << syncError << '\n';
                return false;
            }
            *frameSync = std::move(*replacementSync);
        }

        std::cout << "Swapchain recreated: "
                  << swapchain->extent().width << "x" << swapchain->extent().height
                  << ", images=" << swapchain->images().size() << '\n';
        return true;
    };

    constexpr auto kResizeDebounceDelay = std::chrono::milliseconds(150);
    constexpr int kDebounceWaitTimeoutMs = 16;
    bool recreatePending = false;
    bool swapchainUsable = true;
    auto lastObservedSize = window->drawableSize();
    auto lastResizeEventTime = std::chrono::steady_clock::now() - kResizeDebounceDelay;

    // Drain any initial window-creation events that match the initial swapchain extent.
    window->pollEvents();
    if (window->consumeFramebufferResized()) {
        const auto currentSize = window->drawableSize();
        if (currentSize != lastObservedSize) {
            lastObservedSize = currentSize;
            lastResizeEventTime = std::chrono::steady_clock::now();
            recreatePending = true;
        }
    }

    const VkClearColorValue clearColor{{0.08f, 0.12f, 0.18f, 1.0f}};
    while (!window->shouldClose()) {
        if (window->isMinimized()) {
            window->waitAndProcessEvents();
            continue;
        }

        if (!swapchainUsable) {
            window->waitEventsTimeout(kDebounceWaitTimeoutMs);
        } else {
            window->pollEvents();
        }
        if (window->shouldClose()) {
            break;
        }

        const bool resizeEvent = window->consumeFramebufferResized();
        const auto currentSize = window->drawableSize();
        if (currentSize.first <= 0 || currentSize.second <= 0) {
            continue;
        }

        if (resizeEvent || currentSize != lastObservedSize) {
            lastObservedSize = currentSize;
            lastResizeEventTime = std::chrono::steady_clock::now();
            recreatePending = true;
        }

        const auto now = std::chrono::steady_clock::now();
        const bool debounceSettled = (now - lastResizeEventTime) >= kResizeDebounceDelay;
        if (recreatePending && debounceSettled) {
            recreatePending = false;
            if (!recreateSwapchain()) {
                return 1;
            }
            swapchainUsable = true;
            lastObservedSize = window->drawableSize();
            if (window->shouldClose()) {
                break;
            }
        }

        if (!swapchainUsable) {
            continue;
        }

        std::string frameError;
        const auto status = frameExecutor->renderFrame(
            *swapchain,
            *swapchainImageViews,
            *frameSync,
            *commandPool,
            clearColor,
            frameError
        );

        switch (status) {
            case offroad::renderer::FrameStatus::Rendered:
                break;
            case offroad::renderer::FrameStatus::SwapchainSuboptimal:
                recreatePending = true;
                break;
            case offroad::renderer::FrameStatus::SwapchainOutOfDate:
                swapchainUsable = false;
                recreatePending = true;
                if (currentSize.first != static_cast<int>(swapchain->extent().width) ||
                    currentSize.second != static_cast<int>(swapchain->extent().height)) {
                    lastObservedSize = currentSize;
                    lastResizeEventTime = std::chrono::steady_clock::now();
                }
                break;
            case offroad::renderer::FrameStatus::DeviceLost:
            case offroad::renderer::FrameStatus::Error:
                std::cerr << "Frame render error: " << frameError << '\n';
                return 1;
        }
    }

    const VkResult shutdownIdleRes = vkDeviceWaitIdle(logicalDevice->handle());
    if (shutdownIdleRes != VK_SUCCESS) {
        std::cerr << "Warning: vkDeviceWaitIdle on shutdown failed (VkResult "
                  << static_cast<int>(shutdownIdleRes) << ").\n";
    }

    if (!window->lastError().empty()) {
        std::cerr << "Window event loop error: " << window->lastError() << '\n';
        return 1;
    }

    return 0;
}
