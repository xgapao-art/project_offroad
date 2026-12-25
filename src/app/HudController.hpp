#pragma once

#include "app/BenchmarkRunner.hpp"
#include "physics/PhysicsWorld.hpp"
#include "renderer/FreeFlyCamera.hpp"
#include "renderer/VulkanOverlayPipeline.hpp"
#include "world/GrassSystem.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/PrecipitationSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/WindSystem.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace offroad::app {

struct HudNormalUpdateInput {
    std::string_view gpu_name{};
    bool has_fps_sample = false;
    std::uint32_t fps_value = 0;
    bool is_paused = true;
    bool placement_mode_active = false;
    bool placement_moved = false;
    bool scene_reset = false;
    offroad::renderer::CameraMode camera_mode = offroad::renderer::CameraMode::FreeFly;
    const char* camera_mode_label = "FREE FLY";
    std::uint32_t viewport_width = 0;
    std::uint32_t viewport_height = 0;
    std::chrono::steady_clock::time_point now{};

    bool is_tracked = false;
    bool has_physics_world = false;
    std::array<float, 3> chassis_position{0.0f, 0.0f, 0.0f};
    float hand_brake_input = 0.0f;
    bool low_range = false;
    bool four_wheel_drive = false;
    bool diff_locks = false;

    const offroad::physics::VehicleTelemetry* telemetry = nullptr;
    const offroad::physics::DrivetrainState* drivetrain = nullptr;
    const offroad::physics::VehicleDamageState* damage = nullptr;
    const offroad::physics::QuadWalkerDiagnostics* walker_diag = nullptr;
    std::span<const offroad::physics::DestructibleTreePose> tree_poses{};

    offroad::world::GrassCullStats grass_stats{};
    offroad::world::WindState wind_state{};
    offroad::world::LagoonIceDiagnostics ice_diag{};
    offroad::world::PrecipitationDiagnostics precip_diag{};
    offroad::world::SnowDiagnostics snow_diag{};
    std::string_view controls_hint{};
    std::string_view controls_text{};
};

struct HudBenchmarkUpdateInput {
    const BenchmarkFrameAction* action = nullptr;
    bool has_fps_sample = false;
    std::uint32_t fps_value = 0;
    std::uint32_t viewport_width = 0;
    std::uint32_t viewport_height = 0;
    std::chrono::steady_clock::time_point now{};
};

/// Pure-CPU HUD overlay layout, diagnostics formatting, benchmark HUD, and revision tracking.
/// Owns no Vulkan handles; callers upload `vertices()` only when `revision()` advances.
class HudController {
public:
    static constexpr std::size_t kMaxOverlayVertices = 262144;
    static constexpr auto kDiagRefreshInterval = std::chrono::milliseconds(125);

    explicit HudController(bool defaultShowDiagnostics = true);

    [[nodiscard]] bool showDiagnostics() const noexcept { return show_diagnostics_; }
    void setShowDiagnostics(bool show) noexcept { show_diagnostics_ = show; }
    void toggleDiagnostics() noexcept { show_diagnostics_ = !show_diagnostics_; }
    void resetDiagnosticsToDefault() noexcept { show_diagnostics_ = default_show_diagnostics_; }

    [[nodiscard]] bool showControls() const noexcept { return show_controls_; }
    void setShowControls(bool show) noexcept { show_controls_ = show; }
    void toggleControls() noexcept { show_controls_ = !show_controls_; }

    /// Evaluates change-detection and rebuilds normal HUD vertices only when state changed or `forceRebuild` is true.
    /// Returns true if vertices were rebuilt (incrementing `revision()`).
    bool updateNormal(const HudNormalUpdateInput& input, bool forceRebuild = false);

    /// Evaluates change-detection and rebuilds minimal benchmark HUD vertices only when state changed or `forceRebuild` is true.
    /// Returns true if vertices were rebuilt (incrementing `revision()`).
    bool updateBenchmark(const HudBenchmarkUpdateInput& input, bool forceRebuild = false);

    [[nodiscard]] std::span<const offroad::renderer::OverlayVertex> vertices() const noexcept {
        return std::span<const offroad::renderer::OverlayVertex>(vertices_.data(), vertex_count_);
    }
    [[nodiscard]] std::size_t vertexCount() const noexcept { return vertex_count_; }
    [[nodiscard]] std::uint64_t revision() const noexcept { return revision_; }
    [[nodiscard]] std::string_view lastRenderedText() const noexcept {
        return std::string_view(text_buf_.data(), last_text_len_);
    }

private:
    void rebuildNormal(const HudNormalUpdateInput& input);
    void rebuildBenchmark(const HudBenchmarkUpdateInput& input);

    std::vector<offroad::renderer::OverlayVertex> vertices_;
    std::array<char, 4096> text_buf_{};
    std::size_t last_text_len_ = 0;
    std::size_t vertex_count_ = 0;
    std::uint64_t revision_ = 1u;

    bool default_show_diagnostics_ = true;
    bool show_diagnostics_ = true;
    bool show_controls_ = false;
    bool last_controls_ = false;
    std::string last_controls_hint_{};
    std::string last_controls_text_{};

    std::uint32_t last_fps_ = std::numeric_limits<std::uint32_t>::max();
    bool last_has_sample_ = false;
    bool last_paused_ = true;
    bool last_diag_ = true;
    bool last_placement_ = false;
    offroad::renderer::CameraMode last_cam_mode_ = offroad::renderer::CameraMode::FreeFly;
    std::chrono::steady_clock::time_point last_refresh_time_{};
    bool has_refresh_time_ = false;

    int last_hud_gear_ = 0;
    std::uint32_t last_hud_speed_kmh_ = 0;
    bool last_hud_parking_brake_ = false;
    bool last_hud_low_range_ = false;
    bool last_hud_four_wheel_drive_ = false;
    bool last_hud_diff_locks_ = false;
    long last_hud_temp_tenths_ = 100;
    offroad::world::PrecipitationMode last_hud_precip_mode_ = offroad::world::PrecipitationMode::Auto;
    int last_hud_precip_level_ = 0;
    int last_hud_precip_kind_tag_ = 0;
    std::uint32_t last_viewport_w_ = 0;
    std::uint32_t last_viewport_h_ = 0;
    std::size_t last_bench_phase_ = std::numeric_limits<std::size_t>::max();
};

} // namespace offroad::app
