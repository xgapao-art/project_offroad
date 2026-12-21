#include "world/WindSystem.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::world {
namespace {

constexpr float kPi = 3.14159265358979323846f;

float sanitizeFinite(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

float smoothstepf(float edge0, float edge1, float x) noexcept {
    if (edge0 >= edge1) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

std::array<float, 2> normalize2Or(const std::array<float, 2>& v, const std::array<float, 2>& fallback) noexcept {
    const float x = sanitizeFinite(v[0], fallback[0]);
    const float z = sanitizeFinite(v[1], fallback[1]);
    const float len = std::sqrt(x * x + z * z);
    if (len <= 1.0e-5f || !std::isfinite(len)) {
        return fallback;
    }
    return {x / len, z / len};
}

} // namespace

WindSystem::WindSystem(WindConfig config) noexcept
    : config_(config) {
    reset();
}

void WindSystem::reset() noexcept {
    state_ = WindState{};
    evaluateAtTime(0.0f);
    state_.plant_velocity_xz = {
        state_.effective_velocity_mps[0],
        state_.effective_velocity_mps[2]
    };
    state_.plant_speed_mps = state_.effective_speed_mps;
    prev_plus_down_ = false;
    prev_minus_down_ = false;
    temp_hold_timer_sec_ = 0.0f;
    gust_override_mps_.reset();
    setAirTemperatureC(config_.default_air_temperature_c);
}

void WindSystem::setAirTemperatureC(float tempC) noexcept {
    const float minT = sanitizeFinite(config_.min_air_temperature_c, -40.0f);
    const float maxT = std::max(minT, sanitizeFinite(config_.max_air_temperature_c, 55.0f));
    const float clean = sanitizeFinite(tempC, config_.default_air_temperature_c);
    state_.air_temperature_c = std::clamp(clean, minT, maxT);
}

void WindSystem::setGustOverrideMps(std::optional<float> gustMps) noexcept {
    if (gustMps.has_value() && std::isfinite(*gustMps)) {
        gust_override_mps_ = std::max(0.0f, *gustMps);
    } else {
        gust_override_mps_.reset();
    }
    evaluateAtTime(state_.accumulated_time_sec);
}

void WindSystem::updateTemperatureInput(bool plusDown, bool minusDown, float deltaSeconds) noexcept {
    if (plusDown == minusDown) {
        temp_hold_timer_sec_ = 0.0f;
        prev_plus_down_ = plusDown;
        prev_minus_down_ = minusDown;
        return;
    }

    const float maxDt = std::max(1.0e-4f, sanitizeFinite(config_.max_delta_seconds, 0.10f));
    const float cleanDt = sanitizeFinite(deltaSeconds, 0.0f);
    const float dt = std::clamp(cleanDt, 0.0f, maxDt);
    const float tapStep = std::max(0.0f, sanitizeFinite(config_.temperature_tap_step_c, 1.0f));
    const float holdDelay = std::max(0.0f, sanitizeFinite(config_.temperature_hold_delay_sec, 0.30f));
    const float holdRate = std::max(0.0f, sanitizeFinite(config_.temperature_hold_rate_c_per_sec, 3.0f));

    const float dir = plusDown ? 1.0f : -1.0f;
    const bool wasDown = plusDown ? prev_plus_down_ : prev_minus_down_;
    if (!wasDown) {
        setAirTemperatureC(state_.air_temperature_c + dir * tapStep);
        temp_hold_timer_sec_ = 0.0f;
    } else if (dt > 0.0f) {
        temp_hold_timer_sec_ += dt;
        if (temp_hold_timer_sec_ >= holdDelay) {
            setAirTemperatureC(state_.air_temperature_c + dir * holdRate * dt);
        }
    }

    prev_plus_down_ = plusDown;
    prev_minus_down_ = minusDown;
}

void WindSystem::update(float deltaSeconds) noexcept {
    const float cleanDt = sanitizeFinite(deltaSeconds, 0.0f);
    if (cleanDt <= 0.0f) {
        return;
    }
    const float maxDt = std::max(1.0e-4f, sanitizeFinite(config_.max_delta_seconds, 0.10f));
    const float dt = std::min(cleanDt, maxDt);
    state_.accumulated_time_sec += dt;
    evaluateAtTime(state_.accumulated_time_sec);

    // Asymmetric fast-attack / slow-recovery filter for plant bending:
    // bends quickly when wind force rises, recovers slowly and smoothly when wind drops.
    const float targetVx = state_.effective_velocity_mps[0];
    const float targetVz = state_.effective_velocity_mps[2];
    const float targetSpeed = state_.effective_speed_mps;
    const float curSpeed = state_.plant_speed_mps;

    const float tau = (targetSpeed >= curSpeed)
        ? std::max(0.05f, sanitizeFinite(config_.plant_attack_tau_sec, 0.35f))
        : std::max(0.10f, sanitizeFinite(config_.plant_recovery_tau_sec, 2.20f));
    const float alpha = 1.0f - std::exp(-dt / tau);

    state_.plant_velocity_xz[0] += (targetVx - state_.plant_velocity_xz[0]) * alpha;
    state_.plant_velocity_xz[1] += (targetVz - state_.plant_velocity_xz[1]) * alpha;
    state_.plant_speed_mps = std::sqrt(
        state_.plant_velocity_xz[0] * state_.plant_velocity_xz[0] +
        state_.plant_velocity_xz[1] * state_.plant_velocity_xz[1]
    );

    // Incremental phase integration for water capillary ripples (smooth across direction/speed changes)
    const float rippleScale = std::max(0.0f, sanitizeFinite(config_.water_ripple_speed_scale, 0.20f));
    state_.water_ripple_offset_xz[0] += state_.direction_xz[0] * (state_.effective_speed_mps * rippleScale) * dt;
    state_.water_ripple_offset_xz[1] += state_.direction_xz[1] * (state_.effective_speed_mps * rippleScale) * dt;
}

void WindSystem::evaluateAtTime(float timeSec) noexcept {
    const std::array<float, 2> baseDir = normalize2Or(config_.prevailing_dir_xz, {1.0f, 0.0f});
    state_.accumulated_time_sec = timeSec;

    if (!config_.enabled) {
        state_.direction_xz = baseDir;
        state_.base_speed_mps = 0.0f;
        state_.gust_strength_mps = 0.0f;
        state_.effective_speed_mps = 0.0f;
        state_.effective_velocity_mps = {0.0f, 0.0f, 0.0f};
        state_.turbulence = 0.0f;
        return;
    }

    // Very slow, smooth directional drift around prevailing direction
    const float maxDevRad = std::max(0.0f, sanitizeFinite(config_.max_dir_deviation_deg, 0.0f)) * (kPi / 180.0f);
    const float dirWave = 0.68f * std::sin(timeSec * 0.025f) + 0.32f * std::sin(timeSec * 0.061f + 1.3f);
    const float angleOffset = dirWave * maxDevRad;
    const float c = std::cos(angleOffset);
    const float s = std::sin(angleOffset);
    state_.direction_xz = normalize2Or(
        {baseDir[0] * c - baseDir[1] * s, baseDir[0] * s + baseDir[1] * c},
        baseDir
    );

    // Slowly varying base wind speed
    const float minBase = std::max(0.0f, sanitizeFinite(config_.base_speed_min_mps, 0.0f));
    const float maxBase = std::max(minBase, sanitizeFinite(config_.base_speed_max_mps, minBase));
    const float baseWave = 0.5f + 0.5f * (0.65f * std::sin(timeSec * 0.06f + 0.4f) +
                                          0.35f * std::sin(timeSec * 0.13f + 2.1f));
    state_.base_speed_mps = minBase + (maxBase - minBase) * baseWave;

    // Naturally evolving gusts with smooth, unhurried onset and decay
    const float gustPeak = gust_override_mps_.has_value()
        ? *gust_override_mps_
        : std::max(0.0f, sanitizeFinite(config_.gust_peak_speed_mps, 0.0f));
    const float gustRaw = 0.62f * std::sin(timeSec * 0.21f + 0.3f) +
                          0.38f * std::sin(timeSec * 0.37f + 0.8f);
    const float gustNorm = std::pow(smoothstepf(0.25f, 0.88f, gustRaw), 1.4f);
    state_.gust_strength_mps = gustPeak * gustNorm;

    state_.effective_speed_mps = state_.base_speed_mps + state_.gust_strength_mps;
    state_.effective_velocity_mps = {
        state_.direction_xz[0] * state_.effective_speed_mps,
        0.0f,
        state_.direction_xz[1] * state_.effective_speed_mps
    };

    const float baseTurb = std::max(0.0f, sanitizeFinite(config_.base_turbulence, 0.0f));
    const float gustTurb = std::max(0.0f, sanitizeFinite(config_.gust_turbulence_boost, 0.0f));
    state_.turbulence = (state_.effective_speed_mps > 1.0e-4f)
        ? std::clamp(baseTurb + gustTurb * gustNorm, 0.0f, 1.0f)
        : 0.0f;
}

const WindState& WindSystem::state() const noexcept { return state_; }
const WindConfig& WindSystem::config() const noexcept { return config_; }

} // namespace offroad::world
