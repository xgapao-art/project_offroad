#include "app/StartupDiagnostics.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace offroad::app {

void FramePacingTracker::reset() noexcept {
    sample_count = 0;
    window_elapsed_sec = 0.0;
    delta_min_ms = 0.0;
    delta_max_ms = 0.0;
    delta_sum_ms = 0.0;
    out_of_band_frames = 0;
    substep_hist.fill(0);
    sim_frames = 0;
    alpha_min = 1.0f;
    alpha_max = 0.0f;
    prev_alpha = 0.0f;
    max_alpha_jump = 0.0f;
    has_prev_alpha = false;
    timed_render_frames = 0;
    wait_fence_sum = 0.0; wait_fence_max = 0.0;
    acquire_sum = 0.0; acquire_max = 0.0;
    wait_image_sum = 0.0; wait_image_max = 0.0;
    record_sum = 0.0; record_max = 0.0;
    submit_sum = 0.0; submit_max = 0.0;
    present_sum = 0.0; present_max = 0.0;
}

void FramePacingTracker::recordLoopSample(
    double deltaSeconds,
    bool simActive,
    std::uint32_t substepsExecuted,
    float interpAlpha
) noexcept {
    const double deltaMs = deltaSeconds * 1000.0;
    if (sample_count == 0) {
        delta_min_ms = deltaMs;
        delta_max_ms = deltaMs;
    } else {
        delta_min_ms = std::min(delta_min_ms, deltaMs);
        delta_max_ms = std::max(delta_max_ms, deltaMs);
    }
    delta_sum_ms += deltaMs;
    window_elapsed_sec += deltaSeconds;
    if (deltaMs < 14.0 || deltaMs > 19.0) {
        ++out_of_band_frames;
    }
    if (sample_count < kMaxSamples) {
        delta_ms_samples[sample_count++] = deltaMs;
    }

    if (simActive) {
        const std::size_t bin = std::min<std::size_t>(substepsExecuted, 3);
        ++substep_hist[bin];
        if (sim_frames == 0) {
            alpha_min = interpAlpha;
            alpha_max = interpAlpha;
        } else {
            alpha_min = std::min(alpha_min, interpAlpha);
            alpha_max = std::max(alpha_max, interpAlpha);
        }
        if (has_prev_alpha) {
            max_alpha_jump = std::max(max_alpha_jump, std::abs(interpAlpha - prev_alpha));
        }
        prev_alpha = interpAlpha;
        has_prev_alpha = true;
        ++sim_frames;
    }
}

void FramePacingTracker::recordRenderTimings(const offroad::renderer::FramePhaseTimingsMs& t) noexcept {
    if (!t.valid) {
        return;
    }
    ++timed_render_frames;
    wait_fence_sum += t.wait_fence_ms;
    wait_fence_max = std::max(wait_fence_max, t.wait_fence_ms);
    acquire_sum += t.acquire_image_ms;
    acquire_max = std::max(acquire_max, t.acquire_image_ms);
    wait_image_sum += t.wait_image_ms;
    wait_image_max = std::max(wait_image_max, t.wait_image_ms);
    record_sum += t.record_commands_ms;
    record_max = std::max(record_max, t.record_commands_ms);
    submit_sum += t.queue_submit_ms;
    submit_max = std::max(submit_max, t.queue_submit_ms);
    present_sum += t.queue_present_ms;
    present_max = std::max(present_max, t.queue_present_ms);
}

void FramePacingTracker::maybeFlushAndPrint(std::uint32_t fpsDisplayed, const char* camLabel) {
    if (sample_count == 0 || (window_elapsed_sec < kWindowSeconds && sample_count < kMaxSamples)) {
        return;
    }

    std::sort(delta_ms_samples.begin(), delta_ms_samples.begin() + static_cast<std::ptrdiff_t>(sample_count));
    const std::size_t p95Idx = std::min(
        sample_count - 1,
        static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(sample_count))) - 1
    );
    const double p95Ms = delta_ms_samples[p95Idx];
    const double avgMs = delta_sum_ms / static_cast<double>(sample_count);

    std::cout << std::fixed << std::setprecision(2)
              << "[FramePacing] n=" << sample_count
              << " fps=" << fpsDisplayed
              << " cam=" << (camLabel ? camLabel : "?")
              << " dt_ms(min/avg/p95/max)=" << delta_min_ms << "/" << avgMs << "/" << p95Ms << "/" << delta_max_ms
              << " out_[14,19]=" << out_of_band_frames
              << " substeps(0/1/2/3+)=" << substep_hist[0] << "/" << substep_hist[1] << "/" << substep_hist[2] << "/" << substep_hist[3];

    if (sim_frames > 0) {
        std::cout << std::setprecision(3)
                  << " alpha(min/max/maxJump)=" << alpha_min << "/" << alpha_max << "/" << max_alpha_jump;
    } else {
        std::cout << " alpha=paused";
    }

    if (timed_render_frames > 0) {
        const double invN = 1.0 / static_cast<double>(timed_render_frames);
        std::cout << std::setprecision(2)
                  << " | vk_ms(avg/max) waitFence=" << (wait_fence_sum * invN) << "/" << wait_fence_max
                  << " acq=" << (acquire_sum * invN) << "/" << acquire_max
                  << " waitImg=" << (wait_image_sum * invN) << "/" << wait_image_max
                  << " rec=" << (record_sum * invN) << "/" << record_max
                  << " sub=" << (submit_sum * invN) << "/" << submit_max
                  << " pres=" << (present_sum * invN) << "/" << present_max;
    }
    std::cout << '\n';
    reset();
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
              << "  sync_validation_enabled: " << (diag.sync_validation_enabled ? "true" : "false") << '\n'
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

} // namespace offroad::app
