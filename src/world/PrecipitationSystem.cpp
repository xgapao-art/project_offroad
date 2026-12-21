#include "world/PrecipitationSystem.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::world {
namespace {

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

float wrapCoord(float v, float minV, float span) noexcept {
    if (span <= 1.0e-4f || !std::isfinite(v)) {
        return minV + span * 0.5f;
    }
    float offset = std::fmod(v - minV, span);
    if (offset < 0.0f) {
        offset += span;
    }
    return minV + offset;
}

float nextUnitFloat(std::uint32_t& state) noexcept {
    state ^= (state << 13);
    state ^= (state >> 17);
    state ^= (state << 5);
    if (state == 0u) {
        state = 0x6D2B79F5u;
    }
    return static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float slotHashUnit(std::size_t idx) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(idx) * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

} // namespace

void computePrecipitationWeights(
    PrecipitationMode mode,
    float intensity,
    float airTemperatureC,
    float& outRainWeight,
    float& outSnowWeight,
    float& outHailWeight
) noexcept {
    const float cleanInt = std::clamp(sanitizeFinite(intensity, 0.0f), 0.0f, 1.0f);
    if (cleanInt <= 1.0e-4f) {
        outRainWeight = 0.0f;
        outSnowWeight = 0.0f;
        outHailWeight = 0.0f;
        return;
    }

    const float tempC = sanitizeFinite(airTemperatureC, 10.0f);
    if (mode == PrecipitationMode::Hail) {
        outHailWeight = 0.90f;
        outRainWeight = (tempC > 0.0f) ? 0.10f : 0.0f;
        outSnowWeight = (tempC <= 0.0f) ? 0.10f : 0.0f;
        return;
    }

    outHailWeight = 0.0f;
    if (tempC > 2.0f) {
        outRainWeight = 1.0f;
        outSnowWeight = 0.0f;
    } else if (tempC < -1.0f) {
        outRainWeight = 0.0f;
        outSnowWeight = 1.0f;
    } else {
        outRainWeight = smoothstepf(-1.0f, 2.0f, tempC);
        outSnowWeight = 1.0f - outRainWeight;
    }
}

PrecipitationSystem::PrecipitationSystem(PrecipitationConfig config)
    : config_(config)
    , particles_(kMaxParticles) {
    reset();
}

void PrecipitationSystem::reset() noexcept {
    diagnostics_ = PrecipitationDiagnostics{};
    diagnostics_.mode = PrecipitationMode::Auto;
    diagnostics_.intensity_level = 0;
    diagnostics_.intensity = config_.level_intensities[0];
    sim_clock_sec_ = 0.0f;
    rng_state_ = 0x52A1D09Fu;
    for (auto& p : particles_) {
        p = PrecipitationParticle{};
    }
}

void PrecipitationSystem::setAutoLevel(int level) noexcept {
    const int clamped = std::clamp(level, 0, 4);
    diagnostics_.mode = PrecipitationMode::Auto;
    diagnostics_.intensity_level = clamped;
    diagnostics_.intensity = std::clamp(
        sanitizeFinite(config_.level_intensities[static_cast<std::size_t>(clamped)], 0.0f),
        0.0f,
        1.0f
    );
    if (diagnostics_.intensity <= 0.0f) {
        diagnostics_.rain_weight = 0.0f;
        diagnostics_.snow_weight = 0.0f;
        diagnostics_.hail_weight = 0.0f;
        diagnostics_.active_particles = 0;
        for (auto& p : particles_) {
            p.active = false;
        }
    }
}

void PrecipitationSystem::activateHailMode() noexcept {
    diagnostics_.mode = PrecipitationMode::Hail;
    if (diagnostics_.intensity <= 0.0f) {
        diagnostics_.intensity = std::clamp(
            sanitizeFinite(config_.hail_default_intensity, 0.90f),
            0.0f,
            1.0f
        );
        diagnostics_.intensity_level = 4;
    }
}

const PrecipitationConfig& PrecipitationSystem::config() const noexcept {
    return config_;
}

const PrecipitationDiagnostics& PrecipitationSystem::diagnostics() const noexcept {
    return diagnostics_;
}

const std::vector<PrecipitationParticle>& PrecipitationSystem::particles() const noexcept {
    return particles_;
}

void PrecipitationSystem::refreshWeights(float airTemperatureC, const WindState& wind) noexcept {
    computePrecipitationWeights(
        diagnostics_.mode,
        diagnostics_.intensity,
        airTemperatureC,
        diagnostics_.rain_weight,
        diagnostics_.snow_weight,
        diagnostics_.hail_weight
    );
    const float wDirX = sanitizeFinite(wind.direction_xz[0], 1.0f);
    const float wDirZ = sanitizeFinite(wind.direction_xz[1], 0.0f);
    const float wSpeed = std::max(0.0f, sanitizeFinite(wind.effective_speed_mps, 0.0f));
    const float avgDrag =
        diagnostics_.rain_weight * config_.rain_wind_drag +
        diagnostics_.snow_weight * config_.snow_wind_drag +
        diagnostics_.hail_weight * config_.hail_wind_drag;
    diagnostics_.wind_drift_xz_mps = {wDirX * wSpeed * avgDrag, wDirZ * wSpeed * avgDrag};
}

PrecipitationKind PrecipitationSystem::pickKindForSlot(std::size_t slotIdx) const noexcept {
    const float u = slotHashUnit(slotIdx);
    if (u < diagnostics_.hail_weight) {
        return PrecipitationKind::Hail;
    }
    if (u < diagnostics_.hail_weight + diagnostics_.snow_weight) {
        return PrecipitationKind::Snow;
    }
    return PrecipitationKind::Rain;
}

float PrecipitationSystem::sampleGroundY(
    const PrecipitationUpdateInput& input,
    float x,
    float z
) const noexcept {
    float groundY = -1.0e5f;
    if (input.terrain != nullptr && input.terrain->isValid()) {
        const float th = input.terrain->sampleHeight(x, z);
        if (std::isfinite(th)) {
            groundY = th;
        }
    }
    if (input.water_enabled &&
        x >= input.water_min_x && x <= input.water_min_x + input.water_size_x &&
        z >= input.water_min_z && z <= input.water_min_z + input.water_size_z &&
        std::isfinite(input.water_level_y)) {
        groundY = std::max(groundY, input.water_level_y);
    }
    return groundY;
}

void PrecipitationSystem::spawnParticle(
    std::size_t slotIdx,
    const PrecipitationUpdateInput& input,
    bool randomHeightInVolume
) noexcept {
    PrecipitationParticle& p = particles_[slotIdx];
    const float halfXZ = std::max(2.0f, sanitizeFinite(config_.volume_half_extent_xz_m, 18.0f));
    const float spanXZ = 2.0f * halfXZ;
    const float spanY = std::max(4.0f, sanitizeFinite(config_.volume_height_m, 18.0f));
    const float minX = sanitizeFinite(input.camera_pos[0], 0.0f) - halfXZ;
    const float minZ = sanitizeFinite(input.camera_pos[2], 0.0f) - halfXZ;
    const float minY = sanitizeFinite(input.camera_pos[1], 2.0f) -
        std::max(1.0f, sanitizeFinite(config_.volume_y_below_cam_m, 6.0f));
    const float maxY = minY + spanY;

    const float rx = nextUnitFloat(rng_state_);
    const float rz = nextUnitFloat(rng_state_);
    const float ry = nextUnitFloat(rng_state_);
    const float r1 = nextUnitFloat(rng_state_);
    const float r2 = nextUnitFloat(rng_state_);

    p.active = true;
    p.kind = pickKindForSlot(slotIdx);
    p.bounced = false;
    p.age_after_bounce_sec = 0.0f;
    p.phase_rad = r1 * 6.2831853f;
    p.seed = r2;

    const float wx = minX + rx * spanXZ;
    const float wz = minZ + rz * spanXZ;
    const float groundY = sampleGroundY(input, wx, wz);
    const float floorY = (groundY > -1.0e4f) ? std::min(maxY - 0.5f, groundY + 0.25f) : minY;
    const float lowY = std::max(minY, floorY);
    const float wy = randomHeightInVolume
        ? (lowY + ry * std::max(0.5f, maxY - lowY))
        : (maxY - ry * 1.5f);
    p.pos = {wx, wy, wz};

    const float wDirX = sanitizeFinite(input.wind.direction_xz[0], 1.0f);
    const float wDirZ = sanitizeFinite(input.wind.direction_xz[1], 0.0f);
    const float wSpeed = std::max(0.0f, sanitizeFinite(input.wind.effective_speed_mps, 0.0f));

    if (p.kind == PrecipitationKind::Rain) {
        const float fall = config_.rain_fall_speed_min_mps +
            r1 * (config_.rain_fall_speed_max_mps - config_.rain_fall_speed_min_mps);
        const float drift = wSpeed * config_.rain_wind_drag;
        p.vel = {wDirX * drift, -fall, wDirZ * drift};
        p.size_m = 0.008f + 0.004f * r2;
        p.length_m = 0.34f + 0.20f * r1;
        p.alpha = 0.32f + 0.14f * r2;
    } else if (p.kind == PrecipitationKind::Snow) {
        const float fall = config_.snow_fall_speed_min_mps +
            r1 * (config_.snow_fall_speed_max_mps - config_.snow_fall_speed_min_mps);
        const float drift = wSpeed * config_.snow_wind_drag;
        p.vel = {wDirX * drift, -fall, wDirZ * drift};
        p.size_m = 0.032f + 0.026f * r2;
        p.length_m = p.size_m;
        p.alpha = 0.68f + 0.24f * r1;
    } else {
        const float fall = config_.hail_fall_speed_min_mps +
            r1 * (config_.hail_fall_speed_max_mps - config_.hail_fall_speed_min_mps);
        const float drift = wSpeed * config_.hail_wind_drag;
        p.vel = {wDirX * drift, -fall, wDirZ * drift};
        p.size_m = 0.020f + 0.014f * r2;
        p.length_m = p.size_m;
        p.alpha = 0.88f + 0.10f * r1;
    }
}

void PrecipitationSystem::update(const PrecipitationUpdateInput& input, float deltaSeconds) noexcept {
    refreshWeights(input.wind.air_temperature_c, input.wind);

    const std::size_t targetCount = static_cast<std::size_t>(
        std::lround(static_cast<float>(kMaxParticles) * diagnostics_.intensity)
    );
    if (targetCount == 0u || diagnostics_.intensity <= 1.0e-4f) {
        diagnostics_.active_particles = 0u;
        for (auto& p : particles_) {
            p.active = false;
        }
        return;
    }

    const float maxDt = std::max(1.0e-4f, sanitizeFinite(config_.max_delta_seconds, 0.10f));
    const float cleanDt = sanitizeFinite(deltaSeconds, 0.0f);
    const float dt = input.paused ? 0.0f : std::clamp(cleanDt, 0.0f, maxDt);
    sim_clock_sec_ += dt;

    const float halfXZ = std::max(2.0f, sanitizeFinite(config_.volume_half_extent_xz_m, 18.0f));
    const float spanXZ = 2.0f * halfXZ;
    const float spanY = std::max(4.0f, sanitizeFinite(config_.volume_height_m, 18.0f));
    const float camX = sanitizeFinite(input.camera_pos[0], 0.0f);
    const float camY = sanitizeFinite(input.camera_pos[1], 2.0f);
    const float camZ = sanitizeFinite(input.camera_pos[2], 0.0f);
    const float minX = camX - halfXZ;
    const float maxX = camX + halfXZ;
    const float minZ = camZ - halfXZ;
    const float maxZ = camZ + halfXZ;
    const float minY = camY - std::max(1.0f, sanitizeFinite(config_.volume_y_below_cam_m, 6.0f));
    const float maxY = minY + spanY;

    const float wDirX = sanitizeFinite(input.wind.direction_xz[0], 1.0f);
    const float wDirZ = sanitizeFinite(input.wind.direction_xz[1], 0.0f);
    const float wSpeed = std::max(0.0f, sanitizeFinite(input.wind.effective_speed_mps, 0.0f));
    const float turb = std::max(0.0f, sanitizeFinite(input.wind.turbulence, 0.0f));

    // Hoist loop-invariant drag, flutter, and exponential blend factors out of the 4,096-particle loop.
    const float rainDriftX = wDirX * wSpeed * config_.rain_wind_drag;
    const float rainDriftZ = wDirZ * wSpeed * config_.rain_wind_drag;
    const float snowDriftX = wDirX * wSpeed * config_.snow_wind_drag;
    const float snowDriftZ = wDirZ * wSpeed * config_.snow_wind_drag;
    const float hailDriftX = wDirX * wSpeed * config_.hail_wind_drag;
    const float hailDriftZ = wDirZ * wSpeed * config_.hail_wind_drag;
    const float snowFlutterAmp = 0.48f + 0.42f * turb + 0.12f * wSpeed;
    const float rainBlend = (dt > 0.0f) ? (1.0f - std::exp(-dt * 4.5f)) : 0.0f;
    const float snowBlend = (dt > 0.0f) ? (1.0f - std::exp(-dt * 3.5f)) : 0.0f;
    const float hailBlend = (dt > 0.0f) ? (1.0f - std::exp(-dt * 2.5f)) : 0.0f;
    const float simClock21 = sim_clock_sec_ * 2.1f;
    const float simClock18 = sim_clock_sec_ * 1.8f;

    std::uint32_t liveCount = 0u;
    for (std::size_t i = 0; i < kMaxParticles; ++i) {
        if (i >= targetCount) {
            particles_[i].active = false;
            continue;
        }
        PrecipitationParticle& p = particles_[i];
        const PrecipitationKind desiredKind = pickKindForSlot(i);
        const bool kindAllowed =
            (p.kind == PrecipitationKind::Rain && diagnostics_.rain_weight > 0.01f) ||
            (p.kind == PrecipitationKind::Snow && diagnostics_.snow_weight > 0.01f) ||
            (p.kind == PrecipitationKind::Hail && diagnostics_.hail_weight > 0.01f);
        if (!p.active || (!kindAllowed && p.kind != desiredKind)) {
            spawnParticle(i, input, true);
            ++liveCount;
            continue;
        }

        if (dt > 0.0f) {
            if (!p.bounced) {
                if (p.kind == PrecipitationKind::Rain) {
                    p.vel[0] += (rainDriftX - p.vel[0]) * rainBlend;
                    p.vel[2] += (rainDriftZ - p.vel[2]) * rainBlend;
                } else if (p.kind == PrecipitationKind::Snow) {
                    const float flutterX = std::cos(p.phase_rad + simClock21) * snowFlutterAmp;
                    const float flutterZ = std::sin(p.phase_rad * 1.37f + simClock18) * snowFlutterAmp;
                    p.vel[0] += ((snowDriftX + flutterX) - p.vel[0]) * snowBlend;
                    p.vel[2] += ((snowDriftZ + flutterZ) - p.vel[2]) * snowBlend;
                } else {
                    p.vel[0] += (hailDriftX - p.vel[0]) * hailBlend;
                    p.vel[2] += (hailDriftZ - p.vel[2]) * hailBlend;
                }
            } else {
                p.vel[1] -= 9.81f * dt;
                p.age_after_bounce_sec += dt;
            }

            const float prevY = p.pos[1];
            p.pos[0] += p.vel[0] * dt;
            p.pos[1] += p.vel[1] * dt;
            p.pos[2] += p.vel[2] * dt;

            bool wrapped = false;
            if (p.pos[0] < minX || p.pos[0] > maxX) {
                p.pos[0] = wrapCoord(p.pos[0], minX, spanXZ);
                wrapped = true;
            }
            if (p.pos[2] < minZ || p.pos[2] > maxZ) {
                p.pos[2] = wrapCoord(p.pos[2], minZ, spanXZ);
                wrapped = true;
            }

            const float groundY = sampleGroundY(input, p.pos[0], p.pos[2]);
            if (wrapped && groundY > -1.0e4f && p.pos[1] <= groundY) {
                spawnParticle(i, input, true);
                ++liveCount;
                continue;
            }
            bool hitRoof = false;
            float roofY = groundY;
            if (input.has_vehicle_aabb &&
                p.pos[0] >= input.vehicle_aabb_min[0] && p.pos[0] <= input.vehicle_aabb_max[0] &&
                p.pos[2] >= input.vehicle_aabb_min[2] && p.pos[2] <= input.vehicle_aabb_max[2] &&
                prevY >= input.vehicle_aabb_max[1] - 0.15f &&
                p.pos[1] <= input.vehicle_aabb_max[1] &&
                p.pos[1] >= input.vehicle_aabb_min[1]) {
                hitRoof = true;
                roofY = input.vehicle_aabb_max[1];
            }

            const float hitY = hitRoof ? std::max(groundY, roofY) : groundY;
            const bool hitSurface = (hitY > -1.0e4f) && (p.pos[1] <= hitY);
            if (p.kind == PrecipitationKind::Hail) {
                if (hitSurface && !p.bounced && p.vel[1] < 0.0f) {
                    const float rx = nextUnitFloat(rng_state_) - 0.5f;
                    const float rz = nextUnitFloat(rng_state_) - 0.5f;
                    const float bounceScale = 0.28f + 0.14f * p.seed;
                    p.pos[1] = hitY + 0.025f;
                    p.vel[0] += rx * 3.4f;
                    p.vel[1] = std::max(2.6f, std::abs(p.vel[1]) * bounceScale);
                    p.vel[2] += rz * 3.4f;
                    p.bounced = true;
                    p.age_after_bounce_sec = 0.0f;
                } else if ((p.bounced && (p.age_after_bounce_sec > 0.42f || (hitSurface && p.vel[1] < 0.0f))) ||
                           p.pos[1] < minY || p.pos[1] > maxY + 2.0f) {
                    spawnParticle(i, input, false);
                }
            } else {
                if (hitSurface || p.pos[1] < minY || p.pos[1] > maxY + 2.0f) {
                    spawnParticle(i, input, false);
                }
            }
        }
        ++liveCount;
    }

    diagnostics_.active_particles = liveCount;
}

} // namespace offroad::world
