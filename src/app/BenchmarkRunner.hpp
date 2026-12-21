#pragma once

#include "renderer/FreeFlyCamera.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace offroad::app {

struct BenchmarkMetadata {
    std::string build_type = "Unknown";
    std::string gpu_name = "Unknown";
    int width = 1280;
    int height = 720;
    std::string present_mode = "Unknown";
    std::string vehicle = "defender90";
};

struct BenchmarkObstacle {
    float x = 0.0f;
    float z = 0.0f;
    float radius_m = 2.5f;
};

struct BenchmarkSceneGeometry {
    /// World positions (x, terrainY, z) of all standing destructible maple trees.
    std::vector<std::array<float, 3>> trees;
    /// Static rigid obstacles (e.g., boulders) that benchmark runways must avoid.
    std::vector<BenchmarkObstacle> obstacles;
    bool lagoon_enabled = true;
    float lagoon_center_x = -18.0f;
    float lagoon_center_z = 20.0f;
    float lagoon_radius_m = 18.0f;
    float lagoon_water_level_y = -0.25f;
    /// Optional terrain height sampler (x, z) -> worldY.
    std::function<float(float, float)> sample_terrain_height;
};

struct BenchmarkPhaseSpec {
    const char* name = "";
    std::uint32_t frame_count = 0;
    bool measured = true;
};

struct BenchmarkStats {
    std::size_t frames = 0;
    double total_ms = 0.0;
    double avg_ms = 0.0;
    double avg_fps = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double one_percent_low_fps = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

struct BenchmarkCpuSample {
    double physics_ms = 0.0;
    double world_sim_ms = 0.0;
    double uploads_ms = 0.0;
    double acquire_wait_ms = 0.0;
    double record_ms = 0.0;
    double submit_present_ms = 0.0;
};

struct BenchmarkCpuBreakdown {
    std::size_t samples = 0;
    double physics_ms = 0.0;
    double world_sim_ms = 0.0;
    double uploads_ms = 0.0;
    double acquire_wait_ms = 0.0;
    double record_ms = 0.0;
    double submit_present_ms = 0.0;
    double sum_ms = 0.0;
};

struct BenchmarkGpuSample {
    double total_ms = 0.0;
    double masks_and_transfers_ms = 0.0;
    double shadow_ms = 0.0;
    double env_cubemap_ms = 0.0;
    double main_env_ms = 0.0;
    double ssr_copy_ms = 0.0;
    double vehicle_fx_ui_ms = 0.0;
};

struct BenchmarkGpuBreakdown {
    std::size_t samples = 0;
    double total_ms = 0.0;
    double masks_and_transfers_ms = 0.0;
    double shadow_ms = 0.0;
    double env_cubemap_ms = 0.0;
    double main_env_ms = 0.0;
    double ssr_copy_ms = 0.0;
    double vehicle_fx_ui_ms = 0.0;
};

struct BenchmarkFrameAction {
    std::uint32_t global_frame = 0;
    std::size_t phase_index = 0; // 0 = warmup, 1..8 = measured phases
    std::uint32_t phase_frame = 0;
    const char* phase_name = "warmup";
    bool is_measured = false;

    // One-shot transition commands (populated only on phase/sub-phase start frames)
    bool repair_and_teleport = false;
    std::array<float, 3> teleport_pos{0.0f, 0.5f, 0.0f};
    float teleport_yaw_rad = 0.0f;

    std::optional<float> set_temperature_c;
    std::optional<int> set_precip_level;
    std::optional<float> set_wind_gust_override_mps;
    std::optional<float> set_ice_thickness_m;
    std::optional<float> set_snow_depth_m;
    bool clear_tracks = false;

    // Per-frame vehicle driving controls
    float drive_target = 0.0f;
    float steering_target = 0.0f;
    float handbrake_target = 0.0f;
    bool four_wheel_drive = true;
    bool diff_locks = false;
    bool low_range = false;

    // Per-frame camera command
    bool use_custom_look_at = false;
    std::array<float, 3> cam_pos{0.0f, 4.0f, 10.0f};
    std::array<float, 3> cam_target{0.0f, 1.0f, 0.0f};
    offroad::renderer::CameraMode camera_mode = offroad::renderer::CameraMode::FollowClose;
};

struct ResolvedBenchmarkTargets {
    std::array<float, 3> tree1_pos{14.0f, 0.0f, -4.0f};
    std::array<float, 2> tree1_approach_dir_xz{0.0f, -1.0f};
    std::array<float, 3> tree2_pos{-3.5f, 0.0f, -15.5f};
    std::array<float, 2> tree2_approach_dir_xz{0.0f, -1.0f};
    std::array<float, 3> frost_tree_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> lagoon_entry_pos{-18.0f, 0.6f, -2.0f};
    std::array<float, 2> lagoon_cross_dir_xz{0.0f, 1.0f};
    float lagoon_entry_yaw_rad = 3.14159265f;
};

/// Computes exact frame-time statistics (average, p50/p95/p99, 1% low FPS, min/max).
[[nodiscard]]
BenchmarkStats computeBenchmarkStats(const std::vector<double>& frameTimesMs);

/// Deterministic 8-phase (+ warmup) scripted benchmark controller.
/// Produces identical fixed-step simulation timelines (1/60 s per frame) across runs.
class BenchmarkRunner {
public:
    static constexpr float kFixedStepSeconds = 1.0f / 60.0f;
    static constexpr std::uint32_t kWarmupFrames = 60u;
    static constexpr std::size_t kMeasuredPhaseCount = 8u;
    static constexpr std::size_t kTotalSegmentCount = 9u; // warmup + 8 phases
    static constexpr std::uint32_t kMeasuredFrames = 2640u;
    static constexpr std::uint32_t kTotalFrames = 2700u;

    static const std::array<BenchmarkPhaseSpec, kTotalSegmentCount>& phaseSpecs() noexcept;

    void initialize(
        const BenchmarkSceneGeometry& scene,
        const BenchmarkMetadata& metadata
    );

    void setMetadata(const BenchmarkMetadata& metadata);
    [[nodiscard]] const BenchmarkMetadata& metadata() const noexcept { return metadata_; }
    [[nodiscard]] const ResolvedBenchmarkTargets& resolvedTargets() const noexcept { return targets_; }

    [[nodiscard]] bool isFinished() const noexcept { return current_frame_ >= kTotalFrames; }
    [[nodiscard]] std::uint32_t currentFrame() const noexcept { return current_frame_; }

    /// Computes deterministic controls & camera for the current frame without advancing the frame counter.
    [[nodiscard]]
    BenchmarkFrameAction prepareCurrentFrame(
        const std::array<float, 3>& vehiclePos,
        const std::array<float, 3>& vehicleFwd
    ) const noexcept;

    /// Records the measured wall-clock frame time (ms) for the current frame and advances by 1 frame.
    void recordFrameTimeMs(double frameTimeMs);
    void recordFrameTimeMs(double frameTimeMs, const BenchmarkCpuSample& cpuSample);

    /// Records a delayed GPU timestamp sample for the specified `globalFrame` (exluding warmup).
    void recordGpuSampleForFrame(std::uint32_t globalFrame, const BenchmarkGpuSample& gpuSample);

    void setGpuTimestampsSupported(bool supported) noexcept { gpu_timestamps_supported_ = supported; }
    [[nodiscard]] bool gpuTimestampsSupported() const noexcept { return gpu_timestamps_supported_; }

    [[nodiscard]] BenchmarkStats computeOverallStats() const;
    [[nodiscard]] BenchmarkStats computePhaseStats(std::size_t measuredPhaseIdx) const;
    [[nodiscard]] BenchmarkCpuBreakdown computeOverallCpuBreakdown() const;
    [[nodiscard]] BenchmarkCpuBreakdown computePhaseCpuBreakdown(std::size_t measuredPhaseIdx) const;
    [[nodiscard]] BenchmarkGpuBreakdown computeOverallGpuBreakdown() const;
    [[nodiscard]] BenchmarkGpuBreakdown computePhaseGpuBreakdown(std::size_t measuredPhaseIdx) const;

    [[nodiscard]] std::string formatSummaryTable() const;
    [[nodiscard]] std::string toJsonString() const;
    [[nodiscard]] bool writeJsonReport(const std::filesystem::path& path, std::string& error) const;

private:
    void locateCurrentSegment(
        std::uint32_t globalFrame,
        std::size_t& outSegIdx,
        std::uint32_t& outLocalFrame
    ) const noexcept;

    float sampleGround(float x, float z) const noexcept;
    void resolveSceneTargets(const BenchmarkSceneGeometry& scene);

    BenchmarkMetadata metadata_{};
    BenchmarkSceneGeometry scene_{};
    ResolvedBenchmarkTargets targets_{};
    std::uint32_t current_frame_ = 0u;
    bool gpu_timestamps_supported_ = false;
    std::vector<double> overall_ms_;
    std::array<std::vector<double>, kMeasuredPhaseCount> phase_ms_{};
    std::vector<BenchmarkCpuSample> overall_cpu_;
    std::array<std::vector<BenchmarkCpuSample>, kMeasuredPhaseCount> phase_cpu_{};
    std::vector<BenchmarkGpuSample> overall_gpu_;
    std::array<std::vector<BenchmarkGpuSample>, kMeasuredPhaseCount> phase_gpu_{};
};

} // namespace offroad::app
