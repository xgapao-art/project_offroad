#pragma once

#include "world/TerrainData.hpp"
#include "world/WindSystem.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace offroad::world {

enum class PrecipitationMode {
    Auto,
    Hail
};

enum class PrecipitationKind : std::uint8_t {
    Rain = 0,
    Snow = 1,
    Hail = 2
};

struct PrecipitationConfig {
    static constexpr std::size_t kMaxParticles = 4096;

    std::array<float, 5> level_intensities{0.0f, 0.25f, 0.50f, 0.80f, 1.00f};
    float hail_default_intensity = 0.90f;
    float volume_half_extent_xz_m = 18.0f;
    float volume_height_m = 18.0f;
    float volume_y_below_cam_m = 6.0f;
    float rain_fall_speed_min_mps = 11.0f;
    float rain_fall_speed_max_mps = 14.5f;
    float snow_fall_speed_min_mps = 1.2f;
    float snow_fall_speed_max_mps = 2.1f;
    float hail_fall_speed_min_mps = 16.0f;
    float hail_fall_speed_max_mps = 21.0f;
    float rain_wind_drag = 0.60f;
    float snow_wind_drag = 1.55f;
    float hail_wind_drag = 0.30f;
    float max_delta_seconds = 0.10f;
};

struct PrecipitationParticle {
    bool active = false;
    PrecipitationKind kind = PrecipitationKind::Rain;
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> vel{0.0f, 0.0f, 0.0f};
    float size_m = 0.02f;
    float length_m = 0.45f;
    float alpha = 0.0f;
    float phase_rad = 0.0f;
    float seed = 0.0f;
    bool bounced = false;
    float age_after_bounce_sec = 0.0f;
};

struct PrecipitationUpdateInput {
    std::array<float, 3> camera_pos{0.0f, 2.0f, 0.0f};
    WindState wind{};
    const TerrainData* terrain = nullptr;
    bool water_enabled = false;
    float water_level_y = -0.25f;
    float water_min_x = -50.0f;
    float water_min_z = -12.0f;
    float water_size_x = 64.0f;
    float water_size_z = 64.0f;
    bool has_vehicle_aabb = false;
    std::array<float, 3> vehicle_aabb_min{0.0f, 0.0f, 0.0f};
    std::array<float, 3> vehicle_aabb_max{0.0f, 0.0f, 0.0f};
    bool paused = false;
};

struct PrecipitationDiagnostics {
    PrecipitationMode mode = PrecipitationMode::Auto;
    int intensity_level = 0;
    float intensity = 0.0f;
    float rain_weight = 0.0f;
    float snow_weight = 0.0f;
    float hail_weight = 0.0f;
    std::uint32_t active_particles = 0;
    std::array<float, 2> wind_drift_xz_mps{0.0f, 0.0f};
};

/// Computes normalized precipitation mixture weights [0..1] from mode, intensity, and air temperature.
void computePrecipitationWeights(
    PrecipitationMode mode,
    float intensity,
    float airTemperatureC,
    float& outRainWeight,
    float& outSnowWeight,
    float& outHailWeight
) noexcept;

/// Temperature- and wind-driven precipitation particle simulator in a camera-centered wraparound volume.
class PrecipitationSystem {
public:
    static constexpr std::size_t kMaxParticles = PrecipitationConfig::kMaxParticles;

    explicit PrecipitationSystem(PrecipitationConfig config = {});

    void reset() noexcept;
    void setAutoLevel(int level) noexcept;
    void activateHailMode() noexcept;
    void update(const PrecipitationUpdateInput& input, float deltaSeconds) noexcept;

    [[nodiscard]] const PrecipitationConfig& config() const noexcept;
    [[nodiscard]] const PrecipitationDiagnostics& diagnostics() const noexcept;
    [[nodiscard]] const std::vector<PrecipitationParticle>& particles() const noexcept;

private:
    void refreshWeights(float airTemperatureC, const WindState& wind) noexcept;
    PrecipitationKind pickKindForSlot(std::size_t slotIdx) const noexcept;
    void spawnParticle(
        std::size_t slotIdx,
        const PrecipitationUpdateInput& input,
        bool randomHeightInVolume
    ) noexcept;
    float sampleGroundY(const PrecipitationUpdateInput& input, float x, float z) const noexcept;

    PrecipitationConfig config_{};
    PrecipitationDiagnostics diagnostics_{};
    std::vector<PrecipitationParticle> particles_;
    std::uint32_t rng_state_ = 0x52A1D09Fu;
    float sim_clock_sec_ = 0.0f;
};

} // namespace offroad::world
