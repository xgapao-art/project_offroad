#pragma once

#include "core/Config.hpp"
#include "platform/Window.hpp"
#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanFrameExecutor.hpp"
#include "renderer/VulkanFrameSync.hpp"
#include "renderer/VulkanGpuSelector.hpp"
#include "renderer/VulkanInstance.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"
#include "renderer/VulkanSurface.hpp"
#include "renderer/VulkanSwapchain.hpp"
#include "renderer/VulkanSwapchainImageViews.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace offroad::app {

struct FramePacingTracker {
    static constexpr std::size_t kMaxSamples = 256;
    static constexpr double kWindowSeconds = 1.0;

    std::array<double, kMaxSamples> delta_ms_samples{};
    std::size_t sample_count = 0;
    double window_elapsed_sec = 0.0;
    double delta_min_ms = 0.0;
    double delta_max_ms = 0.0;
    double delta_sum_ms = 0.0;
    std::uint32_t out_of_band_frames = 0;

    std::array<std::uint32_t, 4> substep_hist{}; // 0, 1, 2, >=3
    std::uint32_t sim_frames = 0;
    float alpha_min = 1.0f;
    float alpha_max = 0.0f;
    float prev_alpha = 0.0f;
    float max_alpha_jump = 0.0f;
    bool has_prev_alpha = false;

    std::uint32_t timed_render_frames = 0;
    double wait_fence_sum = 0.0, wait_fence_max = 0.0;
    double acquire_sum = 0.0, acquire_max = 0.0;
    double wait_image_sum = 0.0, wait_image_max = 0.0;
    double record_sum = 0.0, record_max = 0.0;
    double submit_sum = 0.0, submit_max = 0.0;
    double present_sum = 0.0, present_max = 0.0;

    void reset() noexcept;
    void recordLoopSample(
        double deltaSeconds,
        bool simActive,
        std::uint32_t substepsExecuted,
        float interpAlpha
    ) noexcept;
    void recordRenderTimings(const offroad::renderer::FramePhaseTimingsMs& t) noexcept;
    void maybeFlushAndPrint(std::uint32_t fpsDisplayed, const char* camLabel);
};

void printConfig(const offroad::core::AppConfig& config);
void printWindowDiagnostics(const offroad::platform::WindowDiagnostics& diag);
void printVulkanDiagnostics(const offroad::renderer::VulkanInstanceDiagnostics& diag);
void printPhysicalDeviceDiagnostics(const offroad::renderer::VulkanPhysicalDevices& inventory);
void printSurfaceDiagnostics(const std::vector<offroad::renderer::DeviceSurfaceDiagnostics>& surfaceDiags);
void printGpuSelectionDiagnostics(const offroad::renderer::GpuSelectionResult& sel);
void printLogicalDeviceDiagnostics(const offroad::renderer::VulkanDevice& device);
void printSwapchainDiagnostics(const offroad::renderer::VulkanSwapchain& swapchain);
void printSwapchainImageViewsDiagnostics(const offroad::renderer::VulkanSwapchainImageViews& imageViews);
void printFrameSyncDiagnostics(const offroad::renderer::VulkanFrameSync& frameSync);

} // namespace offroad::app
