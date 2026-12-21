#pragma once

#include "world/WindSystem.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace offroad::world {

class LagoonIceSystem;
class SnowAccumulationSystem;
struct TerrainData;

struct ExhaustSmokeConfig {
    /// Local tailpipe outlet position in Defender 90 chassis coordinates (rear-left under bumper).
    std::array<float, 3> exhaust_local_pos{-0.62f, 0.31f, 1.96f};
    /// Local exhaust ejection direction (backward, slightly downward and left).
    std::array<float, 3> exhaust_local_dir{-0.12f, -0.18f, 0.976f};
    /// Forward spawn offset from physical pipe outlet along normalized exhaust direction.
    float smoke_spawn_offset_m = 0.09f;
    std::array<float, 3> wind_velocity_mps{0.35f, 0.0f, -0.15f};

    float min_rpm = 600.0f;
    float idle_rpm = 900.0f;
    float max_rpm = 4500.0f;

    float idle_rate_per_sec = 3.0f;
    float light_throttle_rate_per_sec = 16.0f;
    float sustained_load_rate_per_sec = 40.0f;
    float surge_rate_per_sec = 62.0f;

    float min_lifetime_sec = 1.4f;
    float max_lifetime_sec = 2.8f;

    float buoyancy_mps2 = 1.05f;
    float air_drag_per_sec = 2.35f;
    float max_delta_seconds = 0.1f;
};

struct ExhaustSmokeInput {
    float throttle = 0.0f;
    float engine_rpm = 900.0f;
    float acoustic_load = 0.0f;
    bool engine_running = true;
    bool paused = false;
    bool valid = true;
    /// Column-major 4x4 chassis world transform.
    std::array<float, 16> chassis_world_matrix{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    std::array<float, 3> vehicle_velocity_mps{0.0f, 0.0f, 0.0f};
    std::optional<WindState> wind;
    float air_temperature_c = 10.0f;
    bool water_enabled = false;
    float water_level_y = -0.25f;
    float water_min_x = 0.0f;
    float water_min_z = 0.0f;
    float water_size_x = 0.0f;
    float water_size_z = 0.0f;
    const LagoonIceSystem* ice_system = nullptr;
    const SnowAccumulationSystem* snow_system = nullptr;
    const TerrainData* terrain = nullptr;
};

struct SmokeParticle {
    bool active = false;
    bool is_bubble = false;
    bool is_sand_dust = false;
    bool is_snow_plume = false;
    float snow_wetness = 0.0f;
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> vel{0.0f, 0.0f, 0.0f};
    float age_sec = 0.0f;
    float max_lifetime_sec = 2.0f;
    float start_size_m = 0.16f;
    float end_size_m = 1.25f;
    float current_size_m = 0.16f;
    float darkness = 0.25f;
    float initial_alpha = 0.16f;
    float current_alpha = 0.16f;
    float rotation_rad = 0.0f;
    float angular_vel_rad_s = 0.0f;
    float seed = 0.0f;
    float submerged_depth_m = 0.0f;
};

struct BubblePopEvent {
    float pos_x = 0.0f;
    float pos_z = 0.0f;
    float spawn_time_sec = -100.0f;
    float bubble_radius_m = 0.0f;
};

/// Deterministic, allocation-free CPU diesel exhaust smoke particle simulator.
class ExhaustSmokeSystem {
public:
    static constexpr std::size_t kMaxParticles = 512;
    static constexpr std::size_t kMaxBubblePopEvents = 24;

    explicit ExhaustSmokeSystem(ExhaustSmokeConfig config = {}) noexcept;

    void reset() noexcept;
    void update(const ExhaustSmokeInput& input, float deltaSeconds) noexcept;
    void emitRadiatorSteam(
        const std::array<float, 3>& worldPos,
        const std::array<float, 3>& vehicleVel,
        float intensity,
        float dt
    ) noexcept;

    [[nodiscard]] std::size_t activeCount() const noexcept;
    [[nodiscard]] const std::array<SmokeParticle, kMaxParticles>& particles() const noexcept;
    [[nodiscard]] std::uint64_t totalEmittedCount() const noexcept;
    [[nodiscard]] float currentEmissionRatePerSec() const noexcept;
    [[nodiscard]] float smoothedLoad() const noexcept;
    [[nodiscard]] const ExhaustSmokeConfig& config() const noexcept;
    [[nodiscard]] const std::array<float, 2>& bubbleSurfaceXZ() const noexcept;
    [[nodiscard]] float bubbleSurfaceIntensity() const noexcept;
    [[nodiscard]] const std::array<BubblePopEvent, kMaxBubblePopEvents>& bubblePopEvents() const noexcept;
    [[nodiscard]] float bubbleClockSec() const noexcept;

private:
    void emitParticle(
        const std::array<float, 3>& worldPos,
        const std::array<float, 3>& worldDir,
        const std::array<float, 3>& vehicleVel,
        float intensity,
        bool isBubble,
        float coldFactor = 0.0f
    ) noexcept;

    std::size_t acquireSlot() noexcept;

    ExhaustSmokeConfig config_{};
    std::array<SmokeParticle, kMaxParticles> particles_{};
    std::size_t active_count_ = 0;
    std::uint64_t total_emitted_count_ = 0;
    float emit_accumulator_ = 0.0f;
    float radiator_steam_accum_ = 0.0f;
    float smoothed_load_ = 0.0f;
    float smoothed_rate_ = 0.0f;
    float prev_throttle_ = 0.0f;
    float surge_env_ = 0.0f;
    std::array<float, 2> bubble_surface_xz_{0.0f, 0.0f};
    float bubble_surface_intensity_ = 0.0f;
    std::array<BubblePopEvent, kMaxBubblePopEvents> bubble_pop_events_{};
    std::size_t bubble_pop_write_idx_ = 0;
    float bubble_clock_sec_ = 0.0f;
    std::uint32_t prng_state_ = 0x9E3779B9u;
};

} // namespace offroad::world
