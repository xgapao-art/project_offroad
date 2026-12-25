#include "world/TireMudSystem.hpp"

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
    return static_cast<float>(state >> 8) * (1.0f / 16777215.0f);
}

std::array<float, 3> normalizeOr(
    const std::array<float, 3>& v,
    const std::array<float, 3>& fallback
) noexcept {
    const float x = sanitizeFinite(v[0], fallback[0]);
    const float y = sanitizeFinite(v[1], fallback[1]);
    const float z = sanitizeFinite(v[2], fallback[2]);
    const float len = std::sqrt(x * x + y * y + z * z);
    if (len <= 1.0e-5f || !std::isfinite(len)) {
        return fallback;
    }
    const float inv = 1.0f / len;
    return {x * inv, y * inv, z * inv};
}

float dot3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

} // namespace

TireMudSystem::TireMudSystem(TireMudConfig config) noexcept
    : config_(config) {
    reset();
}

void TireMudSystem::reset() noexcept {
    for (auto& p : particles_) {
        p = MudClodParticle{};
    }
    for (auto& dc : dust_clouds_) {
        dc = SmokeParticle{};
    }
    wheel_emit_accum_.fill(0.0f);
    dust_emit_accum_.fill(0.0f);
    active_count_ = 0;
    active_dust_count_ = 0;
    total_emitted_count_ = 0;
    prng_state_ = 0x243F6A88u;
}

std::size_t TireMudSystem::acquireDustSlot() noexcept {
    std::size_t oldestIdx = 0;
    float maxRelAge = -1.0f;
    for (std::size_t i = 0; i < kMaxDustClouds; ++i) {
        if (!dust_clouds_[i].active) {
            return i;
        }
        const float relAge = dust_clouds_[i].age_sec / std::max(0.05f, dust_clouds_[i].max_lifetime_sec);
        if (relAge > maxRelAge) {
            maxRelAge = relAge;
            oldestIdx = i;
        }
    }
    return oldestIdx;
}

std::size_t TireMudSystem::acquireSlot() noexcept {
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

void TireMudSystem::resolveChassisCollision(MudClodParticle& p, const ChassisOBB& obb) const noexcept {
    const std::array<float, 3> rel{
        p.pos[0] - obb.center[0],
        p.pos[1] - obb.center[1],
        p.pos[2] - obb.center[2]
    };
    const float lx = dot3(rel, obb.axis_x);
    const float ly = dot3(rel, obb.axis_y);
    const float lz = dot3(rel, obb.axis_z);

    const float margin = p.size_m * 0.55f;
    const float hx = obb.half_extents[0] + margin;
    const float hy = obb.half_extents[1] + margin;
    const float hz = obb.half_extents[2] + margin;

    if (std::abs(lx) >= hx || std::abs(ly) >= hy || std::abs(lz) >= hz) {
        return;
    }

    const float penX = hx - std::abs(lx);
    const float penY = hy - std::abs(ly);
    const float penZ = hz - std::abs(lz);

    std::array<float, 3> worldNormal{0.0f, 1.0f, 0.0f};
    float pushDist = 0.0f;
    if (penX <= penY && penX <= penZ) {
        const float sgn = (lx >= 0.0f) ? 1.0f : -1.0f;
        worldNormal = {obb.axis_x[0] * sgn, obb.axis_x[1] * sgn, obb.axis_x[2] * sgn};
        pushDist = penX + 0.005f;
    } else if (penY <= penX && penY <= penZ) {
        const float sgn = (ly >= 0.0f) ? 1.0f : -1.0f;
        worldNormal = {obb.axis_y[0] * sgn, obb.axis_y[1] * sgn, obb.axis_y[2] * sgn};
        pushDist = penY + 0.005f;
    } else {
        const float sgn = (lz >= 0.0f) ? 1.0f : -1.0f;
        worldNormal = {obb.axis_z[0] * sgn, obb.axis_z[1] * sgn, obb.axis_z[2] * sgn};
        pushDist = penZ + 0.005f;
    }

    p.pos[0] += worldNormal[0] * pushDist;
    p.pos[1] += worldNormal[1] * pushDist;
    p.pos[2] += worldNormal[2] * pushDist;

    const float vn = dot3(p.vel, worldNormal);
    if (vn < 0.0f) {
        const float restitution = std::clamp(config_.chassis_restitution, 0.0f, 0.8f);
        const float impulse = (1.0f + restitution) * vn;
        p.vel[0] = (p.vel[0] - impulse * worldNormal[0]) * 0.72f;
        p.vel[1] = (p.vel[1] - impulse * worldNormal[1]) * 0.72f;
        p.vel[2] = (p.vel[2] - impulse * worldNormal[2]) * 0.72f;
    }
}

void TireMudSystem::emitClod(
    const TireMudWheelInput& wheel,
    const ChassisOBB& obb,
    float rimSpeed,
    float intensity
) noexcept {
    const std::size_t idx = acquireSlot();
    const bool wasActive = particles_[idx].active;

    const float r0 = nextUnitFloat(prng_state_);
    const float r1 = nextUnitFloat(prng_state_);
    const float r2 = nextUnitFloat(prng_state_);
    const float r3 = nextUnitFloat(prng_state_);
    const float r4 = nextUnitFloat(prng_state_);

    const std::array<float, 3> normalDir = normalizeOr(wheel.contact_normal_world, {0.0f, 1.0f, 0.0f});
    const std::array<float, 3> longDir = normalizeOr(wheel.contact_longitudinal_world, {0.0f, 0.0f, -1.0f});
    const std::array<float, 3> latDir = normalizeOr(wheel.contact_lateral_world, {1.0f, 0.0f, 0.0f});

    // Positive angular velocity rotates forward -> bottom tread kicks dirt backward (-longDir).
    const float rollSign = (wheel.angular_velocity_rad_s >= 0.0f) ? 1.0f : -1.0f;
    const std::array<float, 3> ejectBack{
        -rollSign * longDir[0],
        -rollSign * longDir[1],
        -rollSign * longDir[2]
    };

    const float radius = std::max(0.15f, sanitizeFinite(wheel.radius_m, 0.389f));
    const float width = std::max(0.10f, sanitizeFinite(wheel.width_m, 0.275f));

    // Spawn at rear-bottom tread exit, outside the contact patch
    const float backOffset = radius * (0.58f + 0.16f * r0);
    const float upOffset = 0.04f + 0.07f * r1;
    const float latOffset = (r2 - 0.5f) * width * 0.90f;

    MudClodParticle& p = particles_[idx];
    p.active = true;
    p.settled = false;
    p.pos = {
        wheel.contact_point_world[0] + ejectBack[0] * backOffset + normalDir[0] * upOffset + latDir[0] * latOffset,
        wheel.contact_point_world[1] + ejectBack[1] * backOffset + normalDir[1] * upOffset + latDir[1] * latOffset,
        wheel.contact_point_world[2] + ejectBack[2] * backOffset + normalDir[2] * upOffset + latDir[2] * latOffset
    };

    const float treadThrow = 0.42f * rimSpeed + 1.15f * intensity + 0.75f * r3;
    const float upwardLoft = 0.85f + 2.15f * intensity + 0.85f * r4;
    const float latCone = (r1 - 0.5f) * (0.65f + 1.15f * intensity);

    p.vel = {
        wheel.wheel_world_velocity_mps[0] * 0.35f + ejectBack[0] * treadThrow + normalDir[0] * upwardLoft + latDir[0] * latCone,
        wheel.wheel_world_velocity_mps[1] * 0.35f + ejectBack[1] * treadThrow + normalDir[1] * upwardLoft + latDir[1] * latCone,
        wheel.wheel_world_velocity_mps[2] * 0.35f + ejectBack[2] * treadThrow + normalDir[2] * upwardLoft + latDir[2] * latCone
    };

    // Skewed clod size: fine sand grains on sand, larger mud clods on dirt
    const float sand = std::clamp(wheel.sand_factor, 0.0f, 1.0f);
    const float sizeSkew = r0 * r0;
    const float mudSize = 0.016f + 0.048f * sizeSkew + 0.012f * intensity * r4;
    const float sandSize = 0.011f + 0.020f * r0 + 0.008f * intensity * r4;
    p.size_m = mudSize + (sandSize - mudSize) * sand;
    p.age_sec = 0.0f;
    p.settled_age_sec = 0.0f;
    p.max_lifetime_sec = config_.min_lifetime_sec +
        (config_.max_lifetime_sec - config_.min_lifetime_sec) * (0.25f + 0.75f * r3);
    p.rotation_rad = r2 * 6.2831853f;
    p.angular_vel_rad_s = (r4 - 0.5f) * 18.0f;
    p.shade = 0.30f + 0.65f * r1;
    p.seed = r3;
    p.sand_factor = sand;

    resolveChassisCollision(p, obb);

    if (!wasActive) {
        ++active_count_;
    }
    ++total_emitted_count_;
}

void TireMudSystem::emitSandDustCloud(
    const TireMudWheelInput& wheel,
    float rimSpeed,
    float slip
) noexcept {
    const std::size_t idx = acquireDustSlot();
    const bool wasActive = dust_clouds_[idx].active;

    const float r0 = nextUnitFloat(prng_state_);
    const float r1 = nextUnitFloat(prng_state_);
    const float r2 = nextUnitFloat(prng_state_);
    const float r3 = nextUnitFloat(prng_state_);
    const float r4 = nextUnitFloat(prng_state_);

    const auto longDir = normalizeOr(wheel.contact_longitudinal_world, {0.0f, 0.0f, -1.0f});
    const auto latDir = normalizeOr(wheel.contact_lateral_world, {1.0f, 0.0f, 0.0f});
    const auto normalDir = normalizeOr(wheel.contact_normal_world, {0.0f, 1.0f, 0.0f});
    const float spinSign = (wheel.angular_velocity_rad_s >= 0.0f) ? 1.0f : -1.0f;
    const std::array<float, 3> ejectBack{
        -longDir[0] * spinSign,
        -longDir[1] * spinSign,
        -longDir[2] * spinSign
    };

    const float backOff = 0.14f + 0.14f * r0;
    const float upOff = 0.08f + 0.12f * r1;
    const float latOff = (r2 - 0.5f) * (wheel.width_m * 0.9f);

    SmokeParticle& dc = dust_clouds_[idx];
    dc.active = true;
    dc.is_bubble = false;
    dc.is_sand_dust = true;
    dc.pos = {
        wheel.contact_point_world[0] + ejectBack[0] * backOff + normalDir[0] * upOff + latDir[0] * latOff,
        wheel.contact_point_world[1] + ejectBack[1] * backOff + normalDir[1] * upOff + latDir[1] * latOff,
        wheel.contact_point_world[2] + ejectBack[2] * backOff + normalDir[2] * upOff + latDir[2] * latOff
    };

    const float intensity = std::clamp(slip * 0.65f + rimSpeed * 0.08f, 0.15f, 1.0f);
    const float backSpeed = 0.65f + 1.15f * intensity + 0.50f * r3;
    const float upSpeed = 0.25f + 0.45f * intensity + 0.20f * r4;
    const float latSpeed = (r1 - 0.5f) * (0.45f + 0.85f * intensity);

    dc.vel = {
        wheel.wheel_world_velocity_mps[0] * 0.25f + ejectBack[0] * backSpeed + latDir[0] * latSpeed,
        upSpeed,
        wheel.wheel_world_velocity_mps[2] * 0.25f + ejectBack[2] * backSpeed + latDir[2] * latSpeed
    };

    dc.age_sec = 0.0f;
    dc.max_lifetime_sec = 0.9f + 0.7f * r3; // 0.9 .. 1.6 s
    dc.start_size_m = 0.18f + 0.14f * r0;    // 0.18 .. 0.32 m
    dc.end_size_m = dc.start_size_m * (2.5f + 1.0f * r2); // 2.5x .. 3.5x expansion
    dc.current_size_m = dc.start_size_m;
    dc.initial_alpha = 0.14f + 0.10f * (0.5f * intensity + 0.5f * r4); // 0.14 .. 0.24
    dc.current_alpha = 0.0f;
    dc.darkness = 0.0f;
    dc.rotation_rad = r2 * 6.2831853f;
    dc.angular_vel_rad_s = (r4 - 0.5f) * 1.6f;
    dc.seed = r1;
    dc.submerged_depth_m = 0.0f;

    if (!wasActive) {
        ++active_dust_count_;
    }
}

void TireMudSystem::update(const TireMudInput& input, float deltaSeconds) noexcept {
    if (input.paused || !std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        return;
    }

    const float dt = std::min(deltaSeconds, config_.max_delta_seconds);

    // Build chassis OBB from column-major 4x4 matrix
    ChassisOBB obb{};
    obb.axis_x = normalizeOr(
        {input.chassis_world_matrix[0], input.chassis_world_matrix[1], input.chassis_world_matrix[2]},
        {1.0f, 0.0f, 0.0f}
    );
    obb.axis_y = normalizeOr(
        {input.chassis_world_matrix[4], input.chassis_world_matrix[5], input.chassis_world_matrix[6]},
        {0.0f, 1.0f, 0.0f}
    );
    obb.axis_z = normalizeOr(
        {input.chassis_world_matrix[8], input.chassis_world_matrix[9], input.chassis_world_matrix[10]},
        {0.0f, 0.0f, 1.0f}
    );
    const auto& off = config_.chassis_obb_offset_local;
    obb.center = {
        sanitizeFinite(input.chassis_world_matrix[12], 0.0f) + obb.axis_x[0] * off[0] + obb.axis_y[0] * off[1] + obb.axis_z[0] * off[2],
        sanitizeFinite(input.chassis_world_matrix[13], 0.0f) + obb.axis_x[1] * off[0] + obb.axis_y[1] * off[1] + obb.axis_z[1] * off[2],
        sanitizeFinite(input.chassis_world_matrix[14], 0.0f) + obb.axis_x[2] * off[0] + obb.axis_y[2] * off[1] + obb.axis_z[2] * off[2]
    };
    obb.half_extents = config_.chassis_half_extents;

    // 1. Advance active ballistic clods
    std::size_t liveCount = 0;
    const float airDrag = std::exp(-config_.air_drag_per_sec * dt);
    for (auto& p : particles_) {
        if (!p.active) {
            continue;
        }
        p.age_sec += dt;
        if (p.settled) {
            p.settled_age_sec += dt;
            if (p.settled_age_sec >= config_.settled_fade_sec || p.age_sec >= p.max_lifetime_sec) {
                p.active = false;
                continue;
            }
            ++liveCount;
            continue;
        }

        if (p.age_sec >= p.max_lifetime_sec) {
            p.active = false;
            continue;
        }

        p.vel[1] -= config_.gravity_mps2 * dt;
        p.vel[0] *= airDrag;
        p.vel[1] *= airDrag;
        p.vel[2] *= airDrag;

        p.pos[0] += p.vel[0] * dt;
        p.pos[1] += p.vel[1] * dt;
        p.pos[2] += p.vel[2] * dt;
        p.rotation_rad += p.angular_vel_rad_s * dt;

        resolveChassisCollision(p, obb);

        if (input.terrain != nullptr) {
            const float groundY = input.terrain->sampleHeight(p.pos[0], p.pos[2]);
            const float halfSize = p.size_m * 0.45f;
            if (std::isfinite(groundY) && p.pos[1] - halfSize <= groundY) {
                p.pos[1] = groundY + halfSize;
                if (p.vel[1] < -1.05f) {
                    p.vel[1] = -p.vel[1] * config_.restitution;
                    p.vel[0] *= 0.55f;
                    p.vel[2] *= 0.55f;
                    p.angular_vel_rad_s *= 0.5f;
                } else {
                    p.vel = {0.0f, 0.0f, 0.0f};
                    p.angular_vel_rad_s = 0.0f;
                    p.settled = true;
                    p.settled_age_sec = 0.0f;
                }
            }
        }
        ++liveCount;
    }
    active_count_ = liveCount;

    // 1b. Advance soft wind-driven sand dust clouds
    std::array<float, 3> windVel{0.35f, 0.0f, -0.15f};
    if (input.wind.has_value()) {
        windVel = {
            input.wind->direction_xz[0] * input.wind->effective_speed_mps,
            0.0f,
            input.wind->direction_xz[1] * input.wind->effective_speed_mps
        };
    }
    const float dustAirBlend = 1.0f - std::exp(-2.8f * dt);
    std::size_t liveDustCount = 0;
    for (auto& dc : dust_clouds_) {
        if (!dc.active) {
            continue;
        }
        dc.age_sec += dt;
        if (dc.age_sec >= dc.max_lifetime_sec) {
            dc.active = false;
            continue;
        }
        const float lifeNorm = std::clamp(dc.age_sec / dc.max_lifetime_sec, 0.0f, 1.0f);
        const float turb = std::sin(dc.age_sec * 4.5f + dc.seed * 19.0f) * 0.18f;
        const std::array<float, 3> targetVel{
            windVel[0] + turb,
            0.22f + 0.12f * dc.seed, // Gentle upward rise (0.15 .. 0.35 m/s)
            windVel[2] - turb * 0.7f
        };
        dc.vel[0] += (targetVel[0] - dc.vel[0]) * dustAirBlend;
        dc.vel[1] += (targetVel[1] - dc.vel[1]) * dustAirBlend;
        dc.vel[2] += (targetVel[2] - dc.vel[2]) * dustAirBlend;

        dc.pos[0] += dc.vel[0] * dt;
        dc.pos[1] += dc.vel[1] * dt;
        dc.pos[2] += dc.vel[2] * dt;
        dc.rotation_rad += dc.angular_vel_rad_s * dt;

        const float expandT = 1.0f - std::pow(1.0f - lifeNorm, 1.4f);
        dc.current_size_m = dc.start_size_m + (dc.end_size_m - dc.start_size_m) * expandT;
        const float fadeIn = std::clamp(dc.age_sec / 0.12f, 0.0f, 1.0f);
        const float fadeOut = std::pow(std::max(0.0f, 1.0f - lifeNorm), 1.35f);
        dc.current_alpha = dc.initial_alpha * fadeIn * fadeOut;
        ++liveDustCount;
    }
    active_dust_count_ = liveDustCount;

    // 2. Emit new mud clods & sand dust clouds per wheel
    if (!input.valid) {
        wheel_emit_accum_.fill(0.0f);
        dust_emit_accum_.fill(0.0f);
        return;
    }

    for (std::size_t wi = 0; wi < 4; ++wi) {
        const auto& w = input.wheels[wi];
        const float radius = std::max(0.0f, sanitizeFinite(w.radius_m, 0.0f));
        const float angVel = sanitizeFinite(w.angular_velocity_rad_s, 0.0f);
        const float rimSpeed = std::abs(angVel) * radius;

        if (!w.has_contact || w.submerged_in_water || rimSpeed <= config_.min_rim_speed_mps) {
            wheel_emit_accum_[wi] = 0.0f;
            dust_emit_accum_[wi] = 0.0f;
            continue;
        }

        const float slipFactor = std::clamp(std::abs(sanitizeFinite(w.longitudinal_slip, 0.0f)), 0.0f, 3.0f);
        const float intensity = std::clamp(
            (rimSpeed - config_.min_rim_speed_mps) / 8.0f + slipFactor * 0.35f,
            0.05f,
            1.0f
        );
        const float digBoost = std::clamp(sanitizeFinite(w.dig_intensity, 0.0f), 0.0f, 1.5f);
        float rate = config_.idle_rate_per_sec +
            (config_.max_rate_per_sec - config_.idle_rate_per_sec) * intensity;
        if (w.sand_factor > 0.4f) {
            rate *= 1.0f + 1.35f * std::clamp(w.sand_factor, 0.0f, 1.0f) * (0.5f + 0.8f * std::min(slipFactor, 1.5f) + 0.9f * digBoost);
        }

        wheel_emit_accum_[wi] += rate * dt;
        while (wheel_emit_accum_[wi] >= 1.0f) {
            wheel_emit_accum_[wi] -= 1.0f;
            emitClod(w, obb, rimSpeed, intensity);
        }

        if (w.sand_factor > 0.35f && (slipFactor > 0.18f || rimSpeed > 2.2f || digBoost > 0.05f)) {
            const float dustRate = (8.0f + 18.0f * std::min(slipFactor, 1.2f) + 1.2f * std::min(rimSpeed, 8.0f) + 16.0f * digBoost) * w.sand_factor;
            dust_emit_accum_[wi] += dustRate * dt;
            while (dust_emit_accum_[wi] >= 1.0f) {
                dust_emit_accum_[wi] -= 1.0f;
                emitSandDustCloud(w, rimSpeed, slipFactor);
            }
        } else {
            dust_emit_accum_[wi] = 0.0f;
        }
    }
}

std::size_t TireMudSystem::activeCount() const noexcept { return active_count_; }
const std::array<MudClodParticle, TireMudSystem::kMaxParticles>&
TireMudSystem::particles() const noexcept { return particles_; }
const std::array<SmokeParticle, TireMudSystem::kMaxDustClouds>&
TireMudSystem::dustClouds() const noexcept { return dust_clouds_; }
std::size_t TireMudSystem::activeDustCloudCount() const noexcept { return active_dust_count_; }
std::uint64_t TireMudSystem::totalEmittedCount() const noexcept { return total_emitted_count_; }
const TireMudConfig& TireMudSystem::config() const noexcept { return config_; }

void TireMudSystem::spawnFootBurst(
    const std::array<float, 3>& posWorld,
    const std::array<float, 2>& forwardXZ,
    float sandFactor,
    float intensity,
    int clodCount,
    int dustCount,
    bool isRadialPuff
) noexcept {
    const float clampedInt = std::clamp(sanitizeFinite(intensity, 0.4f), 0.10f, 1.0f);
    const float sandF = std::clamp(sanitizeFinite(sandFactor, 0.0f), 0.0f, 1.0f);
    const float fLen = std::hypot(forwardXZ[0], forwardXZ[1]);
    const float fwdX = (fLen > 1.0e-4f) ? (forwardXZ[0] / fLen) : 0.0f;
    const float fwdZ = (fLen > 1.0e-4f) ? (forwardXZ[1] / fLen) : -1.0f;
    const float rightX = -fwdZ;
    const float rightZ = fwdX;

    for (int i = 0; i < clodCount; ++i) {
        const std::size_t idx = acquireSlot();
        const bool wasActive = particles_[idx].active;
        const float r0 = nextUnitFloat(prng_state_);
        const float r1 = nextUnitFloat(prng_state_);
        const float r2 = nextUnitFloat(prng_state_);
        const float r3 = nextUnitFloat(prng_state_);

        float vx = 0.0f;
        float vz = 0.0f;
        if (isRadialPuff) {
            const float angle = r0 * 6.2831853f;
            const float spd = (0.55f + 1.35f * clampedInt) * (0.65f + 0.70f * r1);
            vx = std::cos(angle) * spd;
            vz = std::sin(angle) * spd;
        } else {
            // Kick slightly backward opposite foot_forward_xz.
            const float backSpd = (0.9f + 1.6f * clampedInt) * (0.7f + 0.6f * r1);
            const float latSpd = (r0 - 0.5f) * (0.7f + 0.8f * clampedInt);
            vx = -fwdX * backSpd + rightX * latSpd;
            vz = -fwdZ * backSpd + rightZ * latSpd;
        }
        const float vy = (0.9f + 1.4f * clampedInt) * (0.65f + 0.65f * r2);

        MudClodParticle& p = particles_[idx];
        p.active = true;
        p.settled = false;
        p.pos = {
            posWorld[0] + (r0 - 0.5f) * 0.24f,
            posWorld[1] + 0.04f + 0.04f * r2,
            posWorld[2] + (r1 - 0.5f) * 0.24f
        };
        p.vel = {vx, vy, vz};
        p.age_sec = 0.0f;
        p.max_lifetime_sec = 0.55f + 0.55f * r3;
        p.settled_age_sec = 0.0f;
        p.size_m = 0.024f + 0.028f * r2 * (0.6f + 0.4f * clampedInt);
        p.rotation_rad = r0 * 6.2831853f;
        p.angular_vel_rad_s = (r3 - 0.5f) * 14.0f;
        p.shade = 0.30f + 0.40f * r1;
        p.seed = r2;
        p.sand_factor = sandF;
        if (!wasActive) {
            ++active_count_;
        }
        ++total_emitted_count_;
    }

    // Dust/smoke cloud puffs intentionally disabled for walker foot bursts (keep flying dirt clods only).
    (void)dustCount;
}

} // namespace offroad::world
