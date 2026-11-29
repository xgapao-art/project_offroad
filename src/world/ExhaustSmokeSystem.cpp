#include "world/ExhaustSmokeSystem.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::world {
namespace {

float sanitizeFinite(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

float nextUnitFloat(std::uint32_t& state) noexcept {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) * (1.0f / 16777215.0f); // [0, 1]
}

std::array<float, 3> transformPointColMajor(
    const std::array<float, 16>& m,
    const std::array<float, 3>& p
) noexcept {
    return {
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]
    };
}

std::array<float, 3> transformDirColMajor(
    const std::array<float, 16>& m,
    const std::array<float, 3>& d
) noexcept {
    const float x = m[0] * d[0] + m[4] * d[1] + m[8] * d[2];
    const float y = m[1] * d[0] + m[5] * d[1] + m[9] * d[2];
    const float z = m[2] * d[0] + m[6] * d[1] + m[10] * d[2];
    const float len = std::sqrt(x * x + y * y + z * z);
    if (len <= 1.0e-5f || !std::isfinite(len)) {
        return {0.0f, 0.0f, 1.0f};
    }
    const float inv = 1.0f / len;
    return {x * inv, y * inv, z * inv};
}

} // namespace

ExhaustSmokeSystem::ExhaustSmokeSystem(ExhaustSmokeConfig config) noexcept
    : config_(config) {
    reset();
}

void ExhaustSmokeSystem::reset() noexcept {
    for (auto& p : particles_) {
        p = SmokeParticle{};
    }
    active_count_ = 0;
    total_emitted_count_ = 0;
    emit_accumulator_ = 0.0f;
    smoothed_load_ = 0.0f;
    smoothed_rate_ = 0.0f;
    prev_throttle_ = 0.0f;
    surge_env_ = 0.0f;
    prng_state_ = 0x9E3779B9u;
}

std::size_t ExhaustSmokeSystem::acquireSlot() noexcept {
    std::size_t oldestIdx = 0;
    float maxRelAge = -1.0f;
    for (std::size_t i = 0; i < kMaxParticles; ++i) {
        if (!particles_[i].active) {
            return i;
        }
        const float relAge = particles_[i].age_sec / std::max(0.05f, particles_[i].max_lifetime_sec);
        if (relAge > maxRelAge) {
            maxRelAge = relAge;
            oldestIdx = i;
        }
    }
    return oldestIdx;
}

void ExhaustSmokeSystem::emitParticle(
    const std::array<float, 3>& worldPos,
    const std::array<float, 3>& worldDir,
    const std::array<float, 3>& vehicleVel,
    float intensity
) noexcept {
    const std::size_t idx = acquireSlot();
    const bool wasActive = particles_[idx].active;

    const float r0 = nextUnitFloat(prng_state_);
    const float r1 = nextUnitFloat(prng_state_);
    const float r2 = nextUnitFloat(prng_state_);
    const float r3 = nextUnitFloat(prng_state_);
    const float r4 = nextUnitFloat(prng_state_);

    const float ejectSpeed = 2.2f + 4.8f * intensity + 0.8f * r0;
    const float spread = 0.35f + 0.45f * intensity;
    const float jx = (r1 - 0.5f) * 2.0f * spread;
    const float jy = (r2 - 0.5f) * 2.0f * spread * 0.7f;
    const float jz = (r3 - 0.5f) * 2.0f * spread;

    SmokeParticle& p = particles_[idx];
    p.active = true;
    p.pos = worldPos;
    p.vel = {
        vehicleVel[0] * 0.65f + worldDir[0] * ejectSpeed + jx,
        vehicleVel[1] * 0.65f + worldDir[1] * ejectSpeed + jy + 0.15f,
        vehicleVel[2] * 0.65f + worldDir[2] * ejectSpeed + jz
    };
    p.age_sec = 0.0f;
    p.max_lifetime_sec = config_.min_lifetime_sec +
        (config_.max_lifetime_sec - config_.min_lifetime_sec) * (0.30f + 0.70f * r4);
    p.start_size_m = 0.16f + 0.12f * intensity;
    p.end_size_m = 1.05f + 1.05f * intensity + 0.25f * r0;
    p.current_size_m = p.start_size_m;
    p.darkness = std::clamp(0.24f + 0.74f * intensity, 0.0f, 1.0f);
    p.initial_alpha = std::clamp(0.16f + 0.66f * intensity, 0.08f, 0.86f);
    p.current_alpha = p.initial_alpha;
    p.rotation_rad = r1 * 6.2831853f;
    p.angular_vel_rad_s = (r2 - 0.5f) * 1.8f;
    p.seed = r3;

    if (!wasActive) {
        ++active_count_;
    }
    ++total_emitted_count_;
}

void ExhaustSmokeSystem::update(const ExhaustSmokeInput& input, float deltaSeconds) noexcept {
    if (input.paused || !std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        return;
    }

    const float dt = std::min(deltaSeconds, config_.max_delta_seconds);
    const std::array<float, 3> ambientWind = input.wind.has_value()
        ? std::array<float, 3>{
              sanitizeFinite(input.wind->effective_velocity_mps[0], 0.0f),
              sanitizeFinite(input.wind->effective_velocity_mps[1], 0.0f),
              sanitizeFinite(input.wind->effective_velocity_mps[2], 0.0f)
          }
        : config_.wind_velocity_mps;
    const float windTurbulence = input.wind.has_value()
        ? std::clamp(sanitizeFinite(input.wind->turbulence, 0.0f), 0.0f, 1.0f)
        : 0.0f;
    const float windTime = input.wind.has_value()
        ? sanitizeFinite(input.wind->accumulated_time_sec, 0.0f)
        : 0.0f;

    // 1. Advance existing particles independently of current vehicle transform
    std::size_t liveCount = 0;
    const float dragFactor = std::exp(-config_.air_drag_per_sec * dt);
    for (auto& p : particles_) {
        if (!p.active) {
            continue;
        }
        p.age_sec += dt;
        if (p.age_sec >= p.max_lifetime_sec) {
            p.active = false;
            continue;
        }

        // Per-particle turbulence dispersion when shared wind is active
        const float turbPhase = windTime * 2.4f + p.age_sec * 3.1f + p.seed * 6.2831853f;
        const float turbMag = windTurbulence * 0.75f;
        const float targetVx = ambientWind[0] + std::sin(turbPhase) * turbMag;
        const float targetVy = ambientWind[1];
        const float targetVz = ambientWind[2] + std::cos(turbPhase * 1.17f) * turbMag;

        // Pull toward ambient wind with air drag + add thermal buoyancy (+Y)
        p.vel[0] = targetVx + (p.vel[0] - targetVx) * dragFactor;
        p.vel[1] = targetVy + (p.vel[1] - targetVy) * dragFactor + config_.buoyancy_mps2 * dt;
        p.vel[2] = targetVz + (p.vel[2] - targetVz) * dragFactor;

        p.pos[0] += p.vel[0] * dt;
        p.pos[1] += p.vel[1] * dt;
        p.pos[2] += p.vel[2] * dt;
        p.rotation_rad += p.angular_vel_rad_s * dt;

        const float lifeNorm = std::clamp(p.age_sec / std::max(0.05f, p.max_lifetime_sec), 0.0f, 1.0f);
        const float expand = std::sqrt(lifeNorm);
        p.current_size_m = p.start_size_m + (p.end_size_m - p.start_size_m) * expand;

        const float fadeIn = std::clamp(lifeNorm / 0.06f, 0.0f, 1.0f);
        const float fadeOut = std::pow(1.0f - lifeNorm, 1.35f);
        p.current_alpha = p.initial_alpha * fadeIn * fadeOut;
        ++liveCount;
    }
    active_count_ = liveCount;

    // 2. Emission control
    const float cleanRpm = sanitizeFinite(input.engine_rpm, 0.0f);
    if (!input.valid || !input.engine_running || cleanRpm <= 0.0f) {
        emit_accumulator_ = 0.0f;
        smoothed_load_ = 0.0f;
        smoothed_rate_ = 0.0f;
        prev_throttle_ = 0.0f;
        surge_env_ = 0.0f;
        return;
    }

    const float throttle = std::clamp(sanitizeFinite(input.throttle, 0.0f), 0.0f, 1.0f);
    const float acousticLoad = std::clamp(sanitizeFinite(input.acoustic_load, 0.0f), 0.0f, 1.0f);
    const float rpmSpan = std::max(1.0f, config_.max_rpm - config_.min_rpm);
    const float rpmNorm = std::clamp((cleanRpm - config_.min_rpm) / rpmSpan, 0.0f, 1.0f);

    // Detect rapid throttle application (diesel soot puff on surge)
    const float dThrottle = std::max(0.0f, throttle - prev_throttle_);
    prev_throttle_ = throttle;
    surge_env_ = std::clamp(surge_env_ * std::exp(-2.2f * dt) + dThrottle * 2.2f, 0.0f, 1.0f);

    const float rawLoad = std::clamp(
        std::max(throttle, acousticLoad) * 0.85f + rpmNorm * 0.15f,
        0.0f,
        1.0f
    );
    const float smoothCoeff = 1.0f - std::exp(-8.0f * dt);
    smoothed_load_ += (rawLoad - smoothed_load_) * smoothCoeff;

    float targetRate = config_.idle_rate_per_sec;
    if (smoothed_load_ <= 0.35f) {
        const float t = smoothed_load_ / 0.35f;
        targetRate = config_.idle_rate_per_sec +
            (config_.light_throttle_rate_per_sec - config_.idle_rate_per_sec) * t;
    } else {
        const float t = (smoothed_load_ - 0.35f) / 0.65f;
        targetRate = config_.light_throttle_rate_per_sec +
            (config_.sustained_load_rate_per_sec - config_.light_throttle_rate_per_sec) * t;
    }
    targetRate += surge_env_ * (config_.surge_rate_per_sec - config_.sustained_load_rate_per_sec);
    smoothed_rate_ += (targetRate - smoothed_rate_) * smoothCoeff;

    const float emissionIntensity = std::clamp(smoothed_load_ * 0.80f + surge_env_ * 0.35f, 0.0f, 1.0f);

    bool matFinite = true;
    for (float v : input.chassis_world_matrix) {
        if (!std::isfinite(v)) {
            matFinite = false;
            break;
        }
    }
    if (!matFinite) {
        return;
    }

    const std::array<float, 3> outletWorldPos =
        transformPointColMajor(input.chassis_world_matrix, config_.exhaust_local_pos);
    const std::array<float, 3> worldDir =
        transformDirColMajor(input.chassis_world_matrix, config_.exhaust_local_dir);
    const float spawnOffset = std::max(0.0f, sanitizeFinite(config_.smoke_spawn_offset_m, 0.0f));
    const std::array<float, 3> spawnWorldPos{
        outletWorldPos[0] + worldDir[0] * spawnOffset,
        outletWorldPos[1] + worldDir[1] * spawnOffset,
        outletWorldPos[2] + worldDir[2] * spawnOffset
    };
    const std::array<float, 3> vehVel{
        sanitizeFinite(input.vehicle_velocity_mps[0], 0.0f),
        sanitizeFinite(input.vehicle_velocity_mps[1], 0.0f),
        sanitizeFinite(input.vehicle_velocity_mps[2], 0.0f)
    };

    emit_accumulator_ += smoothed_rate_ * dt;
    while (emit_accumulator_ >= 1.0f) {
        emit_accumulator_ -= 1.0f;
        emitParticle(spawnWorldPos, worldDir, vehVel, emissionIntensity);
    }
}

std::size_t ExhaustSmokeSystem::activeCount() const noexcept { return active_count_; }
const std::array<SmokeParticle, ExhaustSmokeSystem::kMaxParticles>&
ExhaustSmokeSystem::particles() const noexcept { return particles_; }
std::uint64_t ExhaustSmokeSystem::totalEmittedCount() const noexcept { return total_emitted_count_; }
float ExhaustSmokeSystem::currentEmissionRatePerSec() const noexcept { return smoothed_rate_; }
float ExhaustSmokeSystem::smoothedLoad() const noexcept { return smoothed_load_; }
const ExhaustSmokeConfig& ExhaustSmokeSystem::config() const noexcept { return config_; }

} // namespace offroad::world
