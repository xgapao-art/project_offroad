#pragma once

#include <array>
#include <optional>

namespace offroad::world {

struct WindConfig {
    bool enabled = true;
    std::array<float, 2> prevailing_dir_xz{0.84f, -0.54f};
    float max_dir_deviation_deg = 10.0f;
    float base_speed_min_mps = 0.75f;
    float base_speed_max_mps = 1.55f;
    float gust_peak_speed_mps = 1.90f;
    float base_turbulence = 0.15f;
    float gust_turbulence_boost = 0.30f;
    float max_delta_seconds = 0.10f;
    /// Asymmetric plant response time constants (fast bend attack, slow damped recovery).
    float plant_attack_tau_sec = 0.45f;
    float plant_recovery_tau_sec = 2.60f;
    /// Surface capillary water ripples travel slower than air flow.
    float water_ripple_speed_scale = 0.20f;
    float default_air_temperature_c = 10.0f;
    float min_air_temperature_c = -40.0f;
    float max_air_temperature_c = 55.0f;
    float temperature_tap_step_c = 1.0f;
    float temperature_hold_delay_sec = 0.30f;
    float temperature_hold_rate_c_per_sec = 3.0f;
};

struct WindState {
    std::array<float, 2> direction_xz{1.0f, 0.0f};
    float base_speed_mps = 0.0f;
    float gust_strength_mps = 0.0f;
    float effective_speed_mps = 0.0f;
    std::array<float, 3> effective_velocity_mps{0.0f, 0.0f, 0.0f};
    /// Asymmetric fast-attack / slow-recovery wind velocity for vegetation bending.
    std::array<float, 2> plant_velocity_xz{0.0f, 0.0f};
    float plant_speed_mps = 0.0f;
    /// Incrementally integrated 2D phase offset for water surface ripples (prevents jumps on wind changes).
    std::array<float, 2> water_ripple_offset_xz{0.0f, 0.0f};
    float turbulence = 0.0f;
    float accumulated_time_sec = 0.0f;
    float air_temperature_c = 10.0f;
};

/// Deterministic, frame-rate-independent environmental wind & atmosphere simulator.
class WindSystem {
public:
    explicit WindSystem(WindConfig config = {}) noexcept;

    void reset() noexcept;
    void update(float deltaSeconds) noexcept;
    void setAirTemperatureC(float tempC) noexcept;
    void setGustOverrideMps(std::optional<float> gustMps) noexcept;
    void updateTemperatureInput(bool plusDown, bool minusDown, float deltaSeconds) noexcept;

    [[nodiscard]] const WindState& state() const noexcept;
    [[nodiscard]] const WindConfig& config() const noexcept;

private:
    void evaluateAtTime(float timeSec) noexcept;

    WindConfig config_{};
    WindState state_{};
    bool prev_plus_down_ = false;
    bool prev_minus_down_ = false;
    float temp_hold_timer_sec_ = 0.0f;
    std::optional<float> gust_override_mps_;
};

} // namespace offroad::world
