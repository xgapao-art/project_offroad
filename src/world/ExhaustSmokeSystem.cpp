#include "world/ExhaustSmokeSystem.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainData.hpp"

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

bool isPointUnderIntactIce(const LagoonIceSystem* iceSystem, float x, float z) noexcept {
    if (iceSystem == nullptr) {
        return false;
    }
    const auto sample = iceSystem->sampleAt(x, z);
    return sample.in_domain && sample.thickness_m > 0.015f && sample.intact_mask > 0.5f;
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
    radiator_steam_accum_ = 0.0f;
    smoothed_load_ = 0.0f;
    smoothed_rate_ = 0.0f;
    prev_throttle_ = 0.0f;
    surge_env_ = 0.0f;
    bubble_surface_xz_ = {0.0f, 0.0f};
    bubble_surface_intensity_ = 0.0f;
    for (auto& ev : bubble_pop_events_) {
        ev = BubblePopEvent{};
    }
    bubble_pop_write_idx_ = 0;
    bubble_clock_sec_ = 0.0f;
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
    float intensity,
    bool isBubble,
    float coldFactor
) noexcept {
    const std::size_t idx = acquireSlot();
    const bool wasActive = particles_[idx].active;

    const float r0 = nextUnitFloat(prng_state_);
    const float r1 = nextUnitFloat(prng_state_);
    const float r2 = nextUnitFloat(prng_state_);
    const float r3 = nextUnitFloat(prng_state_);
    const float r4 = nextUnitFloat(prng_state_);

    SmokeParticle& p = particles_[idx];
    p.active = true;
    p.is_bubble = isBubble;
    p.pos = worldPos;
    p.age_sec = 0.0f;
    p.rotation_rad = r1 * 6.2831853f;
    p.angular_vel_rad_s = (r2 - 0.5f) * 1.8f;
    p.seed = r3;

    if (isBubble) {
        const float ejectSpeed = 1.2f + 3.4f * intensity + 0.5f * r0;
        const float spread = 0.25f + 0.35f * intensity;
        const float jx = (r1 - 0.5f) * 2.0f * spread;
        const float jy = (r2 - 0.5f) * 2.0f * spread * 0.6f;
        const float jz = (r3 - 0.5f) * 2.0f * spread;

        p.vel = {
            vehicleVel[0] * 0.45f + worldDir[0] * ejectSpeed + jx,
            vehicleVel[1] * 0.45f + worldDir[1] * ejectSpeed + jy,
            vehicleVel[2] * 0.45f + worldDir[2] * ejectSpeed + jz
        };
        p.max_lifetime_sec = 1.6f + 1.4f * r4;
        const float sizeCurve = r0 * r0; // skewed toward many tiny bubbles + occasional larger clusters
        p.start_size_m = 0.018f + 0.065f * sizeCurve + 0.018f * intensity * r4;
        p.end_size_m = p.start_size_m * (1.25f + 0.35f * r4);
        p.current_size_m = p.start_size_m;
        p.darkness = 0.0f;
        p.initial_alpha = 0.45f + 0.32f * r1;
        p.current_alpha = p.initial_alpha;
        p.submerged_depth_m = 0.0f;
    } else {
        const float ejectSpeed = 2.2f + 4.8f * intensity + 0.8f * r0;
        const float spread = 0.35f + 0.45f * intensity;
        const float jx = (r1 - 0.5f) * 2.0f * spread;
        const float jy = (r2 - 0.5f) * 2.0f * spread * 0.7f;
        const float jz = (r3 - 0.5f) * 2.0f * spread;

        p.vel = {
            vehicleVel[0] * 0.65f + worldDir[0] * ejectSpeed + jx,
            vehicleVel[1] * 0.65f + worldDir[1] * ejectSpeed + jy + 0.15f,
            vehicleVel[2] * 0.65f + worldDir[2] * ejectSpeed + jz
        };
        p.max_lifetime_sec = config_.min_lifetime_sec +
            (config_.max_lifetime_sec - config_.min_lifetime_sec) * (0.30f + 0.70f * r4);
        p.start_size_m = 0.16f + 0.12f * intensity;
        p.end_size_m = 1.05f + 1.05f * intensity + 0.25f * r0;
        p.current_size_m = p.start_size_m;
        const float baseDarkness = std::clamp(0.24f + 0.74f * intensity, 0.0f, 1.0f);
        // Cold ambient air produces white condensation vapor mixing into diesel soot,
        // softening dark plumes over bright snowy terrain without losing load responsiveness.
        const float lowLoadMask = 1.0f - 0.50f * intensity;
        p.darkness = std::clamp(baseDarkness * (1.0f - 0.72f * coldFactor * lowLoadMask), 0.04f, 0.78f + 0.22f * (1.0f - coldFactor));
        const float coldAlphaBoost = 0.16f * coldFactor * (1.0f - 0.60f * intensity);
        p.initial_alpha = std::clamp((0.16f + 0.60f * intensity) * (1.0f - 0.18f * coldFactor) + coldAlphaBoost, 0.08f, 0.78f);
        p.current_alpha = p.initial_alpha;
    }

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
    bubble_clock_sec_ += dt;
    bubble_surface_intensity_ *= std::exp(-5.5f * dt);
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

        if (p.is_bubble) {
            // Underwater bubbles: strong water drag brakes horizontal ejection, buoyancy lifts with wobble
            const float waterDrag = std::exp(-7.2f * dt);
            const float sizeNorm = std::clamp((p.start_size_m - 0.018f) / 0.070f, 0.0f, 1.0f);
            const float riseTarget = 0.38f + 0.55f * (0.40f * p.seed + 0.60f * sizeNorm);
            const float wobblePhase = p.age_sec * (6.5f + 5.5f * p.seed) + p.seed * 6.2831853f;
            const float wobbleAmp = 0.18f + 0.28f * (1.0f - p.seed);
            const float wobbleVx = std::sin(wobblePhase) * wobbleAmp;
            const float wobbleVz = std::cos(wobblePhase * 1.31f + 1.1f) * wobbleAmp;

            p.vel[0] = wobbleVx + (p.vel[0] - wobbleVx) * waterDrag;
            p.vel[1] = riseTarget + (p.vel[1] - riseTarget) * std::exp(-4.5f * dt);
            p.vel[2] = wobbleVz + (p.vel[2] - wobbleVz) * waterDrag;

            p.pos[0] += p.vel[0] * dt;
            p.pos[1] += p.vel[1] * dt;
            p.pos[2] += p.vel[2] * dt;

            if (input.water_enabled) {
                if (isPointUnderIntactIce(input.ice_system, p.pos[0], p.pos[2])) {
                    p.active = false;
                    continue;
                }
                if (p.pos[1] >= input.water_level_y) {
                    const float jx = (nextUnitFloat(prng_state_) - 0.5f) * 0.28f;
                    const float jz = (nextUnitFloat(prng_state_) - 0.5f) * 0.28f;
                    bubble_surface_xz_ = {p.pos[0] + jx, p.pos[2] + jz};
                    bubble_surface_intensity_ = std::min(1.0f, bubble_surface_intensity_ + 0.30f);

                    BubblePopEvent& ev = bubble_pop_events_[bubble_pop_write_idx_];
                    ev.pos_x = p.pos[0];
                    ev.pos_z = p.pos[2];
                    ev.spawn_time_sec = bubble_clock_sec_;
                    ev.bubble_radius_m = std::clamp(p.current_size_m * 0.5f, 0.015f, 0.12f);
                    bubble_pop_write_idx_ = (bubble_pop_write_idx_ + 1) % kMaxBubblePopEvents;

                    p.active = false;
                    continue;
                }
                p.submerged_depth_m = std::max(0.0f, input.water_level_y - p.pos[1]);
            } else {
                p.submerged_depth_m = 0.0f;
            }
        } else {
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
        }
        p.rotation_rad += p.angular_vel_rad_s * dt;

        const float lifeNorm = std::clamp(p.age_sec / std::max(0.05f, p.max_lifetime_sec), 0.0f, 1.0f);
        const float expand = std::sqrt(lifeNorm);
        p.current_size_m = p.start_size_m + (p.end_size_m - p.start_size_m) * expand;

        const float fadeIn = std::clamp(lifeNorm / 0.06f, 0.0f, 1.0f);
        const float fadeOut = p.is_bubble
            ? std::pow(1.0f - lifeNorm, 0.65f)
            : std::pow(1.0f - lifeNorm, 1.35f);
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

    const bool inWaterDomain = input.water_enabled &&
        outletWorldPos[0] >= input.water_min_x &&
        outletWorldPos[0] <= input.water_min_x + input.water_size_x &&
        outletWorldPos[2] >= input.water_min_z &&
        outletWorldPos[2] <= input.water_min_z + input.water_size_z;
    const float airTempC = input.wind.has_value()
        ? sanitizeFinite(input.wind->air_temperature_c, sanitizeFinite(input.air_temperature_c, 10.0f))
        : sanitizeFinite(input.air_temperature_c, 10.0f);
    const float coldFactor = std::clamp((10.0f - airTempC) / 20.0f, 0.0f, 1.0f);

    const bool exhaustSubmerged = inWaterDomain &&
        (outletWorldPos[1] < input.water_level_y || spawnWorldPos[1] < input.water_level_y);
    const bool outletUnderIce = exhaustSubmerged &&
        isPointUnderIntactIce(input.ice_system, outletWorldPos[0], outletWorldPos[2]);
    if (outletUnderIce) {
        emit_accumulator_ = 0.0f;
        return;
    }
    float effectiveRate = exhaustSubmerged
        ? (smoothed_rate_ * 1.35f)
        : (smoothed_rate_ * (1.0f + 0.45f * coldFactor * (1.0f - 0.60f * emissionIntensity)));

    std::array<float, 3> effectiveSpawnPos = spawnWorldPos;
    std::array<float, 3> effectiveDir = worldDir;
    if (!exhaustSubmerged && input.snow_system != nullptr && input.terrain != nullptr && input.terrain->isValid()) {
        const float groundY = input.terrain->sampleHeight(spawnWorldPos[0], spawnWorldPos[2]);
        const auto snowS = input.snow_system->sampleAt(spawnWorldPos[0], spawnWorldPos[2], input.ice_system);
        if (!snowS.on_open_water && snowS.effective_depth_m > 0.05f) {
            const float snowSurfaceY = groundY + snowS.effective_depth_m;
            if (effectiveSpawnPos[1] <= snowSurfaceY + 0.08f && snowS.effective_depth_m < 1.15f) {
                // Deflect warm exhaust plume upward out of shallow-to-moderate tailpipe snow pockets
                effectiveSpawnPos[1] = std::max(effectiveSpawnPos[1], snowSurfaceY + 0.05f);
                effectiveDir[1] = std::max(effectiveDir[1], 0.42f);
                const float dl = std::sqrt(
                    effectiveDir[0] * effectiveDir[0] +
                    effectiveDir[1] * effectiveDir[1] +
                    effectiveDir[2] * effectiveDir[2]
                );
                if (dl > 1.0e-5f) {
                    effectiveDir[0] /= dl;
                    effectiveDir[1] /= dl;
                    effectiveDir[2] /= dl;
                }
            }
        }
    }

    emit_accumulator_ += effectiveRate * dt;
    while (emit_accumulator_ >= 1.0f) {
        emit_accumulator_ -= 1.0f;
        emitParticle(effectiveSpawnPos, effectiveDir, vehVel, emissionIntensity, exhaustSubmerged, coldFactor);
    }
}

void ExhaustSmokeSystem::emitRadiatorSteam(
    const std::array<float, 3>& worldPos,
    const std::array<float, 3>& vehicleVel,
    float intensity,
    float dt
) noexcept {
    if (intensity <= 0.05f || dt <= 0.0f) {
        return;
    }
    const float clampedDt = std::min(dt, config_.max_delta_seconds);
    const int count = (intensity > 0.65f) ? 2 : 1;
    // Emit light white/grey rising steam puffs every ~0.08 s using the existing particle pool
    radiator_steam_accum_ += (6.0f + 10.0f * std::clamp(intensity, 0.0f, 1.0f)) * clampedDt;
    int emitted = 0;
    while (radiator_steam_accum_ >= 1.0f && emitted < count) {
        radiator_steam_accum_ -= 1.0f;
        ++emitted;
        const std::size_t slot = acquireSlot();
        SmokeParticle& p = particles_[slot];
        if (!p.active) {
            ++active_count_;
        }
        const float r1 = (static_cast<float>((prng_state_ = prng_state_ * 1664525u + 1013904223u) & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
        const float r2 = (static_cast<float>((prng_state_ = prng_state_ * 1664525u + 1013904223u) & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
        const float r3 = (static_cast<float>((prng_state_ = prng_state_ * 1664525u + 1013904223u) & 0xFFFFu) / 65535.0f);
        p = SmokeParticle{};
        p.active = true;
        p.is_snow_plume = true; // Soft light white/grey mist shading
        p.snow_wetness = 0.25f;
        p.pos = {worldPos[0] + r1 * 0.26f, worldPos[1] + 0.04f, worldPos[2] + r2 * 0.16f};
        p.vel = {
            vehicleVel[0] * 0.35f + r1 * 0.22f,
            0.85f + 0.75f * r3,
            vehicleVel[2] * 0.35f + r2 * 0.22f
        };
        p.max_lifetime_sec = 1.4f + 0.9f * r3;
        p.start_size_m = 0.20f;
        p.end_size_m = 1.05f + 0.35f * r3;
        p.current_size_m = p.start_size_m;
        p.darkness = 0.12f;
        p.initial_alpha = 0.28f + 0.20f * std::clamp(intensity, 0.0f, 1.0f);
        p.current_alpha = p.initial_alpha;
        p.rotation_rad = r1 * 3.14f;
        p.angular_vel_rad_s = r2 * 0.9f;
        p.seed = r3;
        ++total_emitted_count_;
    }
}

std::size_t ExhaustSmokeSystem::activeCount() const noexcept { return active_count_; }
const std::array<SmokeParticle, ExhaustSmokeSystem::kMaxParticles>&
ExhaustSmokeSystem::particles() const noexcept { return particles_; }
std::uint64_t ExhaustSmokeSystem::totalEmittedCount() const noexcept { return total_emitted_count_; }
float ExhaustSmokeSystem::currentEmissionRatePerSec() const noexcept { return smoothed_rate_; }
float ExhaustSmokeSystem::smoothedLoad() const noexcept { return smoothed_load_; }
const ExhaustSmokeConfig& ExhaustSmokeSystem::config() const noexcept { return config_; }
const std::array<float, 2>& ExhaustSmokeSystem::bubbleSurfaceXZ() const noexcept { return bubble_surface_xz_; }
float ExhaustSmokeSystem::bubbleSurfaceIntensity() const noexcept { return bubble_surface_intensity_; }
const std::array<BubblePopEvent, ExhaustSmokeSystem::kMaxBubblePopEvents>&
ExhaustSmokeSystem::bubblePopEvents() const noexcept { return bubble_pop_events_; }
float ExhaustSmokeSystem::bubbleClockSec() const noexcept { return bubble_clock_sec_; }

} // namespace offroad::world
