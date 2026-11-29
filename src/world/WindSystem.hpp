#pragma once

#include <array>

namespace offroad::world {

struct WindConfig {
    bool enabled = true;
    std::array<float, 2> prevailing_dir_xz{0.84f, -0.54f};
    float max_dir_deviation_deg = 16.0f;
    float base_speed_min_mps = 1.6f;
    float base_speed_max_mps = 3.4f;
    float gust_peak_speed_mps = 4.2f;
    float base_turbulence = 0.25f;
    float gust_turbulence_boost = 0.55f;
    float max_delta_seconds = 0.10f;
    /// Asymmetric plant response time constants (fast bend attack, slow damped recovery).
    float plant_attack_tau_sec = 0.35f;
    float plant_recovery_tau_sec = 2.20f;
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
    float turbulence = 0.0f;
    float accumulated_time_sec = 0.0f;
};

/// Deterministic, frame-rate-independent environmental wind simulator shared by grass and exhaust smoke.
class WindSystem {
public:
    explicit WindSystem(WindConfig config = {}) noexcept;

    void reset() noexcept;
    void update(float deltaSeconds) noexcept;

    [[nodiscard]] const WindState& state() const noexcept;
    [[nodiscard]] const WindConfig& config() const noexcept;

private:
    void evaluateAtTime(float timeSec) noexcept;

    WindConfig config_{};
    WindState state_{};
};

} // namespace offroad::world
