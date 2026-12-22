#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace offroad::world {

struct TireTrackConfig {
    float min_segment_length_m = 0.10f;
    float min_direction_change_step_m = 0.04f;
    float max_direction_dot = 0.9961947f; // cos(5 deg)
    float min_movement_m = 0.015f;
    float max_segment_length_m = 1.50f;
    float reference_wheel_load_n = 5000.0f;
    float slip_width_gain = 0.25f;
    float speed_reference_mps = 12.0f;
};

struct WheelContactSample {
    bool has_contact = false;
    std::array<float, 3> contact_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> contact_normal{0.0f, 1.0f, 0.0f};
    std::array<float, 3> contact_longitudinal{0.0f, 0.0f, -1.0f};
    std::array<float, 3> contact_lateral{1.0f, 0.0f, 0.0f};
    float wheel_width_m = 0.260f;
    float normal_load_n = 0.0f;
    float longitudinal_slip = 0.0f;
    float lateral_slip_deg = 0.0f;
    float angular_velocity_rad_s = 0.0f;
    float wheel_radius_m = 0.389f;
    float contact_longitudinal_speed_mps = 0.0f;
    bool has_contact_longitudinal_speed = false;
    bool brake_active = false;
    bool handbrake_active = false;
    float vehicle_speed_mps = 0.0f;
    float sand_factor = 0.0f;
    float dig_intensity = 0.0f;
    float wheel_sinkage_m = 0.0f;
    std::uint8_t tread_profile_id = 0;
};

struct TireTrackSegment {
    std::array<float, 3> start_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> end_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> start_lateral{1.0f, 0.0f, 0.0f};
    std::array<float, 3> end_lateral{1.0f, 0.0f, 0.0f};
    std::array<float, 3> contact_normal{0.0f, 1.0f, 0.0f};
    float width_m = 0.260f;
    float base_wheel_width_m = 0.260f;
    float compaction_intensity = 0.0f;
    float slip_intensity = 0.0f;
    std::uint8_t wheel_index = 0;
    std::uint8_t tread_profile_id = 0;
};

class TireTrackSystem {
public:
    static constexpr std::size_t kWheelCount = 4;
    static constexpr std::uint32_t kRutGridResolution = 1024;
    static constexpr std::uint32_t kRutTileSize = 32;
    static constexpr std::uint32_t kRutTilesPerAxis = kRutGridResolution / kRutTileSize;
    static constexpr std::size_t kRutTileCount =
        static_cast<std::size_t>(kRutTilesPerAxis) * static_cast<std::size_t>(kRutTilesPerAxis);
    static constexpr float kRutGridMinX = -80.0f;
    static constexpr float kRutGridMinZ = -80.0f;
    static constexpr float kRutGridSizeM = 160.0f;
    static constexpr float kRutGridMaxDepthM = 0.50f;

    explicit TireTrackSystem(TireTrackConfig config = {});

    void update(const std::array<WheelContactSample, kWheelCount>& samples);
    /// Appends a pre-computed swept track segment (used by tracked vehicles with >4 road wheels).
    void stampDirectSegment(const TireTrackSegment& segment, float sandFactor = 0.0f);
    /// Gradually fills/buries carved CPU ruts when fresh snow falls (> 0 m). No-op at 0.
    void applySnowfallDecay(float freshSnowMeters) noexcept;
    void reset();

    [[nodiscard]] const std::vector<TireTrackSegment>& pendingSegments() const noexcept;
    [[nodiscard]] std::vector<TireTrackSegment> consumePendingSegments();
    [[nodiscard]] std::size_t totalSegmentsGenerated() const noexcept;
    [[nodiscard]] const TireTrackConfig& config() const noexcept;

    /// Bilinear O(1) lookup of persistent CPU rut depth in meters at world (x, z).
    [[nodiscard]] float sampleRutDepth(float worldX, float worldZ) const noexcept;

    /// Central-difference gradient (dDepth/dx, dDepth/dz) pointing toward deeper rut center.
    [[nodiscard]] std::array<float, 2> sampleRutGradientXZ(float worldX, float worldZ) const noexcept;

private:
    struct WheelTrackState {
        bool has_anchor = false;
        std::array<float, 3> anchor_pos{0.0f, 0.0f, 0.0f};
        std::array<float, 3> anchor_lateral{1.0f, 0.0f, 0.0f};
        bool has_prev_dir = false;
        std::array<float, 3> prev_dir{0.0f, 0.0f, 0.0f};
        float last_dig_stamp_sinkage_m = 0.0f;
        float last_spin_stamp_slip = 0.0f;
        std::uint32_t stationary_spin_ticks = 0u;
    };

    void stampRutSegment(
        const std::array<float, 3>& startPos,
        const std::array<float, 3>& endPos,
        float widthM,
        float depthM
    ) noexcept;

    TireTrackConfig config_{};
    std::array<WheelTrackState, kWheelCount> wheel_states_{};
    std::vector<TireTrackSegment> pending_segments_{};
    std::vector<std::uint16_t> rut_depth_grid_;
    std::array<std::uint8_t, kRutTileCount> active_rut_tiles_{};
    bool has_rut_depth_ = false;
    std::size_t total_segments_generated_ = 0;
};

} // namespace offroad::world
