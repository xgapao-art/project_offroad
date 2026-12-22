#include "world/LagoonIceSystem.hpp"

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
    return static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

} // namespace

IceSlabMeshData buildProceduralIceSlabMesh() {
    IceSlabMeshData mesh;
    constexpr std::uint32_t kSides = 6;
    constexpr float kTwoPi = 6.28318530718f;
    constexpr std::array<float, kSides> kRadii{0.52f, 0.44f, 0.50f, 0.46f, 0.54f, 0.42f};

    auto pushVert = [&](float x, float y, float z, float nx, float ny, float nz) {
        offroad::assets::AssetVertex v{};
        v.position[0] = x;
        v.position[1] = y;
        v.position[2] = z;
        v.normal[0] = nx;
        v.normal[1] = ny;
        v.normal[2] = nz;
        mesh.vertices.push_back(v);
    };

    // Top face (center + ring)
    pushVert(0.0f, 0.5f, 0.0f, 0.0f, 1.0f, 0.0f);
    for (std::uint32_t i = 0; i < kSides; ++i) {
        const float a = kTwoPi * (static_cast<float>(i) / static_cast<float>(kSides));
        pushVert(kRadii[i] * std::cos(a), 0.5f, kRadii[i] * std::sin(a), 0.0f, 1.0f, 0.0f);
    }
    for (std::uint32_t i = 0; i < kSides; ++i) {
        const std::uint32_t next = (i + 1) % kSides;
        mesh.indices.push_back(0);
        mesh.indices.push_back(1 + next);
        mesh.indices.push_back(1 + i);
    }

    // Bottom face (center + ring)
    const std::uint32_t botCenter = static_cast<std::uint32_t>(mesh.vertices.size());
    pushVert(0.0f, -0.5f, 0.0f, 0.0f, -1.0f, 0.0f);
    for (std::uint32_t i = 0; i < kSides; ++i) {
        const float a = kTwoPi * (static_cast<float>(i) / static_cast<float>(kSides));
        pushVert(kRadii[i] * std::cos(a), -0.5f, kRadii[i] * std::sin(a), 0.0f, -1.0f, 0.0f);
    }
    for (std::uint32_t i = 0; i < kSides; ++i) {
        const std::uint32_t next = (i + 1) % kSides;
        mesh.indices.push_back(botCenter);
        mesh.indices.push_back(botCenter + 1 + i);
        mesh.indices.push_back(botCenter + 1 + next);
    }

    // Side quads
    for (std::uint32_t i = 0; i < kSides; ++i) {
        const std::uint32_t next = (i + 1) % kSides;
        const float a0 = kTwoPi * (static_cast<float>(i) / static_cast<float>(kSides));
        const float a1 = kTwoPi * (static_cast<float>(next) / static_cast<float>(kSides));
        const float x0 = kRadii[i] * std::cos(a0);
        const float z0 = kRadii[i] * std::sin(a0);
        const float x1 = kRadii[next] * std::cos(a1);
        const float z1 = kRadii[next] * std::sin(a1);
        const float ex = x1 - x0;
        const float ez = z1 - z0;
        const float len = std::max(1.0e-4f, std::hypot(ex, ez));
        const float nx = ez / len;
        const float nz = -ex / len;
        const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
        pushVert(x0,  0.5f, z0, nx, 0.0f, nz);
        pushVert(x1,  0.5f, z1, nx, 0.0f, nz);
        pushVert(x1, -0.5f, z1, nx, 0.0f, nz);
        pushVert(x0, -0.5f, z0, nx, 0.0f, nz);
        mesh.indices.insert(mesh.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    return mesh;
}

LagoonIceSystem::LagoonIceSystem() noexcept {
    configure(LagoonIceConfig{}, nullptr);
}

void LagoonIceSystem::configure(const WaterLagoonConfig& lagoon, const TerrainData* terrain) {
    LagoonIceConfig cfg{};
    cfg.world_min_x = lagoon.world_min_x;
    cfg.world_min_z = lagoon.world_min_z;
    cfg.world_size_x = lagoon.world_size_x;
    cfg.world_size_z = lagoon.world_size_z;
    cfg.water_level_y = lagoon.water_level_y;
    configure(cfg, terrain);
}

void LagoonIceSystem::configure(const LagoonIceConfig& config, const TerrainData* terrain) {
    config_ = config;
    config_.resolution = std::max<std::uint32_t>(8u, config_.resolution);
    const std::size_t count = static_cast<std::size_t>(config_.resolution) * config_.resolution;
    thickness_m_.assign(count, 0.0f);
    intact_mask_.assign(count, 0.0f);
    refreeze_delay_sec_.assign(count, 0.0f);
    water_depth_m_.assign(count, 1.0f);
    gpu_bytes_.assign(count * 2u, std::uint8_t{0});

    if (terrain && terrain->isValid()) {
        const float cellW = config_.world_size_x / static_cast<float>(config_.resolution);
        const float cellD = config_.world_size_z / static_cast<float>(config_.resolution);
        for (std::uint32_t iz = 0; iz < config_.resolution; ++iz) {
            const float wz = config_.world_min_z + (static_cast<float>(iz) + 0.5f) * cellD;
            for (std::uint32_t ix = 0; ix < config_.resolution; ++ix) {
                const float wx = config_.world_min_x + (static_cast<float>(ix) + 0.5f) * cellW;
                const float bedY = terrain->sampleHeight(wx, wz);
                const float depth = std::isfinite(bedY) ? std::max(0.0f, config_.water_level_y - bedY) : 0.0f;
                water_depth_m_[static_cast<std::size_t>(iz) * config_.resolution + ix] = depth;
            }
        }
    }
    reset();
}

void LagoonIceSystem::reset() noexcept {
    std::fill(thickness_m_.begin(), thickness_m_.end(), 0.0f);
    std::fill(intact_mask_.begin(), intact_mask_.end(), 0.0f);
    std::fill(refreeze_delay_sec_.begin(), refreeze_delay_sec_.end(), 0.0f);
    for (auto& c : chunks_) {
        c = IceChunk{};
    }
    chunk_write_idx_ = 0;
    active_chunk_count_ = 0;
    for (auto& imp : wave_impulses_) {
        imp = LagoonWaveImpulse{};
    }
    wave_write_idx_ = 0;
    wave_clock_sec_ = 0.0f;
    diagnostics_ = LagoonIceDiagnostics{};
    has_any_ice_ = false;
    has_fractured_open_water_ = false;
    breaking_this_step_ = false;
    break_indicator_timer_sec_ = 0.0f;
    rebuildGpuBytes();
    gpu_dirty_ = true;
}

void LagoonIceSystem::setUniformThickness(float thicknessM) noexcept {
    const float clean = std::clamp(sanitizeFinite(thicknessM, 0.0f), 0.0f, config_.max_thickness_m);
    bool anyIce = false;
    for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
        const float depth = water_depth_m_[i];
        if (depth <= 0.001f || clean <= 0.0f) {
            thickness_m_[i] = 0.0f;
            intact_mask_[i] = 0.0f;
        } else {
            thickness_m_[i] = std::min(clean, depth);
            intact_mask_[i] = 1.0f;
            anyIce = true;
        }
        refreeze_delay_sec_[i] = 0.0f;
    }
    has_any_ice_ = anyIce;
    has_fractured_open_water_ = false;
    rebuildGpuBytes();
    gpu_dirty_ = true;
}

void LagoonIceSystem::recordWaveImpulse(
    float worldX,
    float worldZ,
    float amplitudeM,
    float speedMps,
    float freqRadPerM
) noexcept {
    if (!std::isfinite(worldX) || !std::isfinite(worldZ)) {
        return;
    }
    LagoonWaveImpulse& imp = wave_impulses_[wave_write_idx_];
    wave_write_idx_ = (wave_write_idx_ + 1) % kMaxWaveImpulses;
    imp.active = true;
    imp.pos_x = worldX;
    imp.pos_z = worldZ;
    imp.spawn_time_sec = wave_clock_sec_;
    imp.amplitude_m = std::clamp(sanitizeFinite(amplitudeM, 0.032f), 0.002f, 0.12f);
    imp.speed_mps = std::clamp(sanitizeFinite(speedMps, 1.95f), 0.4f, 6.0f);
    imp.freq_rad_per_m = std::clamp(sanitizeFinite(freqRadPerM, 3.2f), 0.5f, 10.0f);
}

float LagoonIceSystem::evalWaveHeightAt(
    float worldX,
    float worldZ,
    float timeSec,
    const WindState& wind
) const noexcept {
    const auto s = sampleAt(worldX, worldZ);
    if (!s.in_domain || s.water_depth_m <= 0.01f) {
        return 0.0f;
    }
    const float iceCover = std::clamp((s.thickness_m - 0.004f) / (0.025f - 0.004f), 0.0f, 1.0f) * s.intact_mask;
    const float openWater = std::max(0.0f, 1.0f - iceCover);
    if (openWater <= 1.0e-3f) {
        return 0.0f;
    }
    const float shoreMask = std::clamp(s.water_depth_m / 0.15f, 0.0f, 1.0f);

    const float wSpeed = std::max(0.0f, sanitizeFinite(wind.effective_speed_mps, 0.0f));
    const float wAmp = (0.008f + 0.007f * std::min(wSpeed, 4.0f)) * openWater * shoreMask;
    const float wx = sanitizeFinite(wind.direction_xz[0], 0.84f);
    const float wz = sanitizeFinite(wind.direction_xz[1], -0.54f);
    const float p1 = (worldX * wx + worldZ * wz) * 1.45f - timeSec * (2.2f + 0.35f * wSpeed);
    const float p2 = (worldX * (wx * 0.86f - wz * 0.50f) + worldZ * (wx * 0.50f + wz * 0.86f)) * 2.35f -
        timeSec * (2.9f + 0.45f * wSpeed);
    float h = wAmp * (0.65f * std::sin(p1) + 0.35f * std::sin(p2));

    for (const auto& imp : wave_impulses_) {
        if (!imp.active || imp.amplitude_m <= 1.0e-4f) {
            continue;
        }
        const float age = timeSec - imp.spawn_time_sec;
        if (age < 0.0f || age > 4.5f) {
            continue;
        }
        const float timeEnv = std::exp(-age * 1.15f);
        if (timeEnv * imp.amplitude_m <= 5.0e-4f) {
            continue;
        }
        const float frontR = imp.speed_mps * age;
        const float ringWidth = 1.4f + 0.55f * age;
        const float maxDist = frontR + 2.8f * ringWidth;
        const float dx = worldX - imp.pos_x;
        const float dz = worldZ - imp.pos_z;
        const float distSq = dx * dx + dz * dz;
        if (distSq > maxDist * maxDist) {
            continue;
        }
        const float minDist = std::max(0.0f, frontR - 2.8f * ringWidth);
        if (minDist > 0.0f && distSq < minDist * minDist) {
            continue;
        }
        const float dist = std::sqrt(distSq);
        const float dr = dist - frontR;
        const float env = timeEnv * std::exp(-(dr * dr) / (ringWidth * ringWidth));
        const float phase = dist * imp.freq_rad_per_m - age * imp.speed_mps * imp.freq_rad_per_m;
        h += imp.amplitude_m * openWater * shoreMask * env * std::sin(phase);
    }
    return h;
}

WaveSurfaceSample LagoonIceSystem::sampleWaveSurface(
    float worldX,
    float worldZ,
    float timeSec,
    const WindState& wind
) const noexcept {
    WaveSurfaceSample out{};
    if (!std::isfinite(worldX) || !std::isfinite(worldZ) || !std::isfinite(timeSec)) {
        return out;
    }
    const auto s = sampleAt(worldX, worldZ);
    if (!s.in_domain || s.water_depth_m <= 0.01f) {
        return out;
    }
    const float iceCover = std::clamp((s.thickness_m - 0.004f) / (0.025f - 0.004f), 0.0f, 1.0f) * s.intact_mask;
    const float openWater = std::max(0.0f, 1.0f - iceCover);
    if (openWater <= 1.0e-3f) {
        return out;
    }
    const float shoreMask = std::clamp(s.water_depth_m / 0.15f, 0.0f, 1.0f);
    const float envMask = openWater * shoreMask;

    const float wSpeed = std::max(0.0f, sanitizeFinite(wind.effective_speed_mps, 0.0f));
    const float wAmp = (0.008f + 0.007f * std::min(wSpeed, 4.0f)) * envMask;
    const float wx = sanitizeFinite(wind.direction_xz[0], 0.84f);
    const float wz = sanitizeFinite(wind.direction_xz[1], -0.54f);
    const float k1x = wx * 1.45f;
    const float k1z = wz * 1.45f;
    const float k2x = (wx * 0.86f - wz * 0.50f) * 2.35f;
    const float k2z = (wx * 0.50f + wz * 0.86f) * 2.35f;
    const float p1 = (worldX * k1x + worldZ * k1z) - timeSec * (2.2f + 0.35f * wSpeed);
    const float p2 = (worldX * k2x + worldZ * k2z) - timeSec * (2.9f + 0.45f * wSpeed);

    const float s1 = std::sin(p1);
    const float c1 = std::cos(p1);
    const float s2 = std::sin(p2);
    const float c2 = std::cos(p2);

    float h = wAmp * (0.65f * s1 + 0.35f * s2);
    float gx = wAmp * (0.65f * c1 * k1x + 0.35f * c2 * k2x);
    float gz = wAmp * (0.65f * c1 * k1z + 0.35f * c2 * k2z);

    for (const auto& imp : wave_impulses_) {
        if (!imp.active || imp.amplitude_m <= 1.0e-4f) {
            continue;
        }
        const float age = timeSec - imp.spawn_time_sec;
        if (age < 0.0f || age > 4.5f) {
            continue;
        }
        const float timeEnv = std::exp(-age * 1.15f);
        if (timeEnv * imp.amplitude_m <= 5.0e-4f) {
            continue;
        }
        const float frontR = imp.speed_mps * age;
        const float ringWidth = 1.4f + 0.55f * age;
        const float maxDist = frontR + 2.8f * ringWidth;
        const float dx = worldX - imp.pos_x;
        const float dz = worldZ - imp.pos_z;
        const float distSq = dx * dx + dz * dz;
        if (distSq > maxDist * maxDist) {
            continue;
        }
        const float minDist = std::max(0.0f, frontR - 2.8f * ringWidth);
        if (minDist > 0.0f && distSq < minDist * minDist) {
            continue;
        }
        const float dist = std::sqrt(distSq);
        const float dr = dist - frontR;
        const float invRingW2 = 1.0f / (ringWidth * ringWidth);
        const float env = timeEnv * std::exp(-(dr * dr) * invRingW2);
        const float phase = dist * imp.freq_rad_per_m - age * imp.speed_mps * imp.freq_rad_per_m;
        const float sinP = std::sin(phase);
        const float cosP = std::cos(phase);
        const float ampScale = imp.amplitude_m * envMask * env;
        h += ampScale * sinP;
        if (dist > 1.0e-5f) {
            const float dfDr = ampScale * (imp.freq_rad_per_m * cosP - (2.0f * dr * invRingW2) * sinP);
            const float invDist = 1.0f / dist;
            gx += dfDr * (dx * invDist);
            gz += dfDr * (dz * invDist);
        }
    }

    out.height_offset_m = h;
    out.grad_x = gx;
    out.grad_z = gz;
    return out;
}

void LagoonIceSystem::update(float airTemperatureC, float deltaSeconds) noexcept {
    update(airTemperatureC, deltaSeconds, WindState{}, -1.0f);
}

void LagoonIceSystem::update(
    float airTemperatureC,
    float deltaSeconds,
    const WindState& wind,
    float waveTimeSec
) noexcept {
    const float cleanDt = sanitizeFinite(deltaSeconds, 0.0f);
    if (cleanDt <= 0.0f) {
        return;
    }
    const float dt = std::min(cleanDt, std::max(1.0e-4f, config_.max_delta_seconds));
    const float tempC = sanitizeFinite(airTemperatureC, 10.0f);
    if (std::isfinite(waveTimeSec) && waveTimeSec >= 0.0f) {
        wave_clock_sec_ = waveTimeSec;
    } else {
        wave_clock_sec_ += dt;
    }

    bool gridChanged = false;
    float maxH = 0.0f;
    bool anyIceCell = false;
    bool anyFracturedOpenWater = false;

    if (tempC < 0.0f) {
        const float subZero = -tempC;
        const float eqThick = targetThicknessForTemperature(tempC);
        const float kFreeze = std::max(0.0f, config_.stefan_k_freeze);
        const float hMin = std::max(0.005f, config_.stefan_min_thickness_m);
        const float healRate = 0.22f * std::clamp(subZero / 20.0f, 0.25f, 2.0f);

        for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
            const float depth = water_depth_m_[i];
            if (depth <= 0.001f) {
                continue;
            }
            if (refreeze_delay_sec_[i] > 0.0f) {
                refreeze_delay_sec_[i] = std::max(0.0f, refreeze_delay_sec_[i] - dt);
                anyFracturedOpenWater = true;
                anyIceCell = true;
                continue;
            }
            const float targetLocal = std::min(eqThick, depth);
            float h = thickness_m_[i];
            if (h < targetLocal) {
                const float gapRatio = std::clamp((targetLocal - h) / std::max(0.005f, targetLocal), 0.0f, 1.0f);
                const float taper = 0.25f + 0.75f * gapRatio;
                const float dh = (kFreeze * subZero / std::max(h, hMin)) * taper * dt;
                const float nextH = std::min(targetLocal, h + dh);
                if (nextH != h) {
                    thickness_m_[i] = nextH;
                    h = nextH;
                    gridChanged = true;
                }
            } else if (h > targetLocal) {
                const float thinStep = ((h - targetLocal) * 0.06f + 0.0015f) * dt;
                const float nextH = std::max(targetLocal, h - thinStep);
                if (nextH != h) {
                    thickness_m_[i] = nextH;
                    h = nextH;
                    if (h <= 0.0005f) {
                        thickness_m_[i] = 0.0f;
                        intact_mask_[i] = 0.0f;
                    }
                    gridChanged = true;
                }
            }
            if (h > 0.002f && intact_mask_[i] < 1.0f) {
                intact_mask_[i] = std::min(1.0f, intact_mask_[i] + healRate * dt);
                gridChanged = true;
            }
            if (h > 0.0f) {
                anyIceCell = true;
            }
            if (depth >= 0.02f && intact_mask_[i] < 0.5f) {
                anyFracturedOpenWater = true;
            }
            if (intact_mask_[i] > 0.1f && h > maxH) {
                maxH = h;
            }
        }
        has_any_ice_ = anyIceCell;
        has_fractured_open_water_ = (maxH > 0.004f) && anyFracturedOpenWater;
    } else if (has_any_ice_) {
        if (tempC > 0.0f) {
            const float meltStep = std::max(0.0f, config_.melt_rate_per_deg_sec) * tempC * dt;
            for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
                if (refreeze_delay_sec_[i] > 0.0f) {
                    refreeze_delay_sec_[i] = std::max(0.0f, refreeze_delay_sec_[i] - dt);
                    anyIceCell = true;
                    anyFracturedOpenWater = true;
                }
                if (thickness_m_[i] > 0.0f) {
                    thickness_m_[i] = std::max(0.0f, thickness_m_[i] - meltStep);
                    if (thickness_m_[i] <= 0.0005f) {
                        thickness_m_[i] = 0.0f;
                        intact_mask_[i] = 0.0f;
                    } else {
                        anyIceCell = true;
                    }
                    gridChanged = true;
                }
                if (intact_mask_[i] > 0.1f && thickness_m_[i] > maxH) {
                    maxH = thickness_m_[i];
                } else if (water_depth_m_[i] >= 0.02f && intact_mask_[i] < 0.5f) {
                    anyFracturedOpenWater = true;
                }
            }
        } else {
            for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
                if (thickness_m_[i] > 0.0f || refreeze_delay_sec_[i] > 0.0f) {
                    anyIceCell = true;
                }
                if (intact_mask_[i] > 0.1f && thickness_m_[i] > maxH) {
                    maxH = thickness_m_[i];
                } else if (water_depth_m_[i] >= 0.02f && intact_mask_[i] < 0.5f) {
                    anyFracturedOpenWater = true;
                }
            }
        }
        has_any_ice_ = anyIceCell;
        has_fractured_open_water_ = (maxH > 0.004f) && anyFracturedOpenWater;
    } else {
        has_fractured_open_water_ = false;
    }

    diagnostics_.max_thickness_m = maxH;
    if (breaking_this_step_) {
        break_indicator_timer_sec_ = 0.45f;
        breaking_this_step_ = false;
    } else {
        break_indicator_timer_sec_ = std::max(0.0f, break_indicator_timer_sec_ - dt);
    }

    // Advance broken ice slab chunks bobbing, pitching/rolling, and drifting with water waves
    std::size_t liveChunks = 0;
    const float meltMult = (tempC > 0.0f) ? (1.0f + tempC * 0.14f) : 0.45f;
    const float windDirX = sanitizeFinite(wind.direction_xz[0], 0.84f);
    const float windDirZ = sanitizeFinite(wind.direction_xz[1], -0.54f);
    const float windSpeed = std::max(0.0f, sanitizeFinite(wind.effective_speed_mps, 0.0f));
    constexpr float kMaxTiltRad = 0.34906585f; // +/- 20 deg

    for (auto& c : chunks_) {
        if (!c.active) {
            continue;
        }
        c.age_sec += dt * meltMult;
        if (c.age_sec >= c.max_lifetime_sec) {
            c.active = false;
            continue;
        }
        const auto cellSample = sampleAt(c.pos[0], c.pos[2]);
        if (!cellSample.in_domain || cellSample.intact_mask >= 0.92f) {
            // Despawn chunks if pushed onto dry ground or fully refrozen into the solid ice sheet
            c.active = false;
            continue;
        }

        // Smoothly damp bobbing, tilt, and drift to zero as wake cell refreezes (intact_mask -> 1.0)
        const float mobility = std::clamp(1.0f - cellSample.intact_mask, 0.0f, 1.0f);
        if (mobility > 0.001f) {
            const WaveSurfaceSample wave = sampleWaveSurface(c.pos[0], c.pos[2], wave_clock_sec_, wind);

            const float effectiveHalfH = 0.5f * c.base_scale[1] * c.current_scale_factor;
            const float draft = effectiveHalfH * 0.22f;
            const float targetY = config_.water_level_y - draft + wave.height_offset_m * mobility;
            const float area = std::max(0.15f, c.base_scale[0] * c.base_scale[2]);
            const float inertiaScale = std::clamp(0.40f / area, 0.65f, 1.35f);
            c.vel[1] += (targetY - c.pos[1]) * (28.0f * inertiaScale) * dt;
            c.vel[1] *= std::exp(-6.5f * dt);
            c.pos[1] += c.vel[1] * dt;

            // Gentle horizontal drift from wind + wave slope, staying inside broken open-water wake
            const float windDriftX = windDirX * windSpeed * 0.09f * mobility;
            const float windDriftZ = windDirZ * windSpeed * 0.09f * mobility;
            const float slopePushX = -wave.grad_x * 0.65f * mobility;
            const float slopePushZ = -wave.grad_z * 0.65f * mobility;
            const float drag = std::exp(-2.6f * dt);
            c.vel[0] = (c.vel[0] * drag + (windDriftX + slopePushX) * (1.0f - drag)) * mobility;
            c.vel[2] = (c.vel[2] * drag + (windDriftZ + slopePushZ) * (1.0f - drag)) * mobility;

            const float candX = c.pos[0] + c.vel[0] * dt;
            const float candZ = c.pos[2] + c.vel[2] * dt;
            const auto nextSample = sampleAt(candX, candZ);
            if (nextSample.in_domain && nextSample.water_depth_m > 0.02f && nextSample.intact_mask < 0.55f) {
                c.pos[0] = candX;
                c.pos[2] = candZ;
            } else {
                c.vel[0] *= -0.25f;
                c.vel[2] *= -0.25f;
            }

            // Align pitch/roll smoothly to local wave surface normal (buildTrs uses R = Ry * Rx * Rz)
            const float yaw = c.rotation_rad[1];
            const float cy = std::cos(yaw);
            const float sy = std::sin(yaw);
            const float slopeX = wave.grad_x * mobility;
            const float slopeZ = wave.grad_z * mobility;
            const float localSlopeX = slopeX * cy - slopeZ * sy;
            const float localSlopeZ = slopeX * sy + slopeZ * cy;
            const float targetPitch = std::clamp(-std::atan(localSlopeZ), -kMaxTiltRad, kMaxTiltRad);
            const float targetRoll = std::clamp(std::atan(localSlopeX), -kMaxTiltRad, kMaxTiltRad);
            const float tiltAlpha = 1.0f - std::exp(-dt * 7.5f * mobility);

            c.rotation_rad[0] = std::clamp(
                c.rotation_rad[0] + (targetPitch - c.rotation_rad[0]) * tiltAlpha + c.angular_vel_rad_s[0] * mobility * dt,
                -kMaxTiltRad,
                kMaxTiltRad
            );
            c.rotation_rad[2] = std::clamp(
                c.rotation_rad[2] + (targetRoll - c.rotation_rad[2]) * tiltAlpha + c.angular_vel_rad_s[2] * mobility * dt,
                -kMaxTiltRad,
                kMaxTiltRad
            );
            c.rotation_rad[1] += (c.angular_vel_rad_s[1] + (wave.grad_x - wave.grad_z) * 0.35f) * mobility * dt;
            for (int a = 0; a < 3; ++a) {
                c.angular_vel_rad_s[a] *= std::exp(-2.4f * dt);
            }
        } else {
            c.vel = {0.0f, 0.0f, 0.0f};
            c.angular_vel_rad_s = {0.0f, 0.0f, 0.0f};
        }

        const float lifeNorm = std::clamp(c.age_sec / std::max(0.1f, c.max_lifetime_sec), 0.0f, 1.0f);
        c.current_scale_factor = std::max(0.0f, 1.0f - lifeNorm * lifeNorm);
        ++liveChunks;
    }
    active_chunk_count_ = liveChunks;

    if (gridChanged) {
        grid_dirty_ = true;
        gpu_dirty_ = true;
    }
    if (grid_dirty_) {
        rebuildGpuBytes();
    }
}

float LagoonIceSystem::targetThicknessForTemperature(float airTemperatureC) const noexcept {
    const float tempC = sanitizeFinite(airTemperatureC, 10.0f);
    if (tempC >= 0.0f) {
        return 0.0f;
    }
    const float subZero = -tempC;
    const float rate = std::max(0.0f, sanitizeFinite(config_.equilibrium_m_per_deg_c, 0.017f));
    const float maxThick = std::max(0.0f, sanitizeFinite(config_.max_thickness_m, 0.25f));
    return std::min(maxThick, subZero * rate);
}

IceSample LagoonIceSystem::sampleAt(float worldX, float worldZ) const noexcept {
    IceSample out{};
    if (!std::isfinite(worldX) || !std::isfinite(worldZ) ||
        config_.world_size_x <= 0.0f || config_.world_size_z <= 0.0f ||
        thickness_m_.empty()) {
        return out;
    }
    const float u = (worldX - config_.world_min_x) / config_.world_size_x;
    const float v = (worldZ - config_.world_min_z) / config_.world_size_z;
    if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) {
        return out;
    }
    out.in_domain = true;
    const int res = static_cast<int>(config_.resolution);
    const int ix = std::clamp(static_cast<int>(u * static_cast<float>(res)), 0, res - 1);
    const int iz = std::clamp(static_cast<int>(v * static_cast<float>(res)), 0, res - 1);
    const std::size_t idx = static_cast<std::size_t>(iz) * static_cast<std::size_t>(res) + static_cast<std::size_t>(ix);

    out.thickness_m = thickness_m_[idx];
    out.intact_mask = intact_mask_[idx];
    out.water_depth_m = water_depth_m_[idx];
    out.grounded = (out.water_depth_m > 0.001f) &&
                   (out.thickness_m >= config_.grounded_min_thickness_m) &&
                   (out.thickness_m >= out.water_depth_m - config_.grounded_margin_m);
    if (out.thickness_m > 0.0f) {
        const float hCm = out.thickness_m * 100.0f;
        // Single continuous, monotonic bearing-capacity curve (Gold's formula).
        // Bottom-fast shore ice keeps out.grounded=true to resist collapse without jumping cap to 1e6.
        const float crackFactor = (out.intact_mask > 0.1f) ? 1.0f : std::clamp(out.intact_mask / 0.1f, 0.15f, 1.0f);
        out.capacity_kg = config_.gold_coeff_a * hCm * hCm * crackFactor;
    }
    return out;
}

bool LagoonIceSystem::fractureDisc(
    float worldX,
    float worldZ,
    float radiusM,
    float pushDirX,
    float pushDirZ,
    float vehicleSpeedMps,
    float loadMassKg
) noexcept {
    if (radiusM <= 0.0f || thickness_m_.empty() ||
        config_.world_size_x <= 0.0f || config_.world_size_z <= 0.0f) {
        return false;
    }
    const float cellW = config_.world_size_x / static_cast<float>(config_.resolution);
    const float cellD = config_.world_size_z / static_cast<float>(config_.resolution);
    const int res = static_cast<int>(config_.resolution);

    const int minX = std::clamp(static_cast<int>(std::floor((worldX - radiusM - config_.world_min_x) / cellW)), 0, res - 1);
    const int maxX = std::clamp(static_cast<int>(std::floor((worldX + radiusM - config_.world_min_x) / cellW)), 0, res - 1);
    const int minZ = std::clamp(static_cast<int>(std::floor((worldZ - radiusM - config_.world_min_z) / cellD)), 0, res - 1);
    const int maxZ = std::clamp(static_cast<int>(std::floor((worldZ + radiusM - config_.world_min_z) / cellD)), 0, res - 1);

    const float rSq = radiusM * radiusM;
    bool anyBroken = false;
    bool anySignificantBreak = false;
    std::uint32_t spawnedHere = 0;

    for (int iz = minZ; iz <= maxZ; ++iz) {
        const float cz = config_.world_min_z + (static_cast<float>(iz) + 0.5f) * cellD;
        for (int ix = minX; ix <= maxX; ++ix) {
            const float cx = config_.world_min_x + (static_cast<float>(ix) + 0.5f) * cellW;
            const float dx = cx - worldX;
            const float dz = cz - worldZ;
            if (dx * dx + dz * dz > rSq) {
                continue;
            }
            const std::size_t idx = static_cast<std::size_t>(iz) * static_cast<std::size_t>(res) + static_cast<std::size_t>(ix);
            const float h = thickness_m_[idx];
            if (intact_mask_[idx] <= 0.25f || h <= 0.004f) {
                continue;
            }
            const float depth = water_depth_m_[idx];
            if (depth <= config_.grounded_min_thickness_m) {
                continue; // Paper-thin shoreline mud skim is not floating ice
            }
            const bool grounded = (depth > 0.001f) &&
                                  (h >= config_.grounded_min_thickness_m) &&
                                  (h >= depth - config_.grounded_margin_m);
            const float hCm = h * 100.0f;
            const float capKg = grounded ? 1.0e6f : (config_.gold_coeff_a * hCm * hCm);
            if (capKg >= loadMassKg) {
                continue;
            }

            intact_mask_[idx] = 0.0f;
            thickness_m_[idx] = 0.0f;
            refreeze_delay_sec_[idx] = config_.fracture_refreeze_delay_sec;
            anyBroken = true;
            anySignificantBreak = true;
            if (spawnedHere < 5u && h > 0.012f) {
                spawnChunk(cx, cz, h, pushDirX, pushDirZ, vehicleSpeedMps);
                ++spawnedHere;
            }
        }
    }

    if (anyBroken) {
        has_fractured_open_water_ = true;
        if (anySignificantBreak) {
            breaking_this_step_ = true;
            break_indicator_timer_sec_ = 0.45f;
        }
        const float amp = std::clamp(0.022f + 0.004f * std::abs(vehicleSpeedMps), 0.022f, 0.065f);
        recordWaveImpulse(worldX, worldZ, amp, 1.95f, 3.2f);
        std::size_t live = 0;
        for (const auto& c : chunks_) {
            if (c.active) ++live;
        }
        active_chunk_count_ = live;
        grid_dirty_ = true;
        gpu_dirty_ = true;
    }
    return anyBroken;
}

void LagoonIceSystem::disturbWake(float worldX, float worldZ, float radiusM, float minDelaySec) noexcept {
    if (radiusM <= 0.0f || minDelaySec <= 0.0f || refreeze_delay_sec_.empty() ||
        config_.world_size_x <= 0.0f || config_.world_size_z <= 0.0f) {
        return;
    }
    const float cellW = config_.world_size_x / static_cast<float>(config_.resolution);
    const float cellD = config_.world_size_z / static_cast<float>(config_.resolution);
    const int res = static_cast<int>(config_.resolution);
    const int minX = std::clamp(static_cast<int>(std::floor((worldX - radiusM - config_.world_min_x) / cellW)), 0, res - 1);
    const int maxX = std::clamp(static_cast<int>(std::floor((worldX + radiusM - config_.world_min_x) / cellW)), 0, res - 1);
    const int minZ = std::clamp(static_cast<int>(std::floor((worldZ - radiusM - config_.world_min_z) / cellD)), 0, res - 1);
    const int maxZ = std::clamp(static_cast<int>(std::floor((worldZ + radiusM - config_.world_min_z) / cellD)), 0, res - 1);
    const float rSq = radiusM * radiusM;
    for (int iz = minZ; iz <= maxZ; ++iz) {
        const float cz = config_.world_min_z + (static_cast<float>(iz) + 0.5f) * cellD;
        for (int ix = minX; ix <= maxX; ++ix) {
            const float cx = config_.world_min_x + (static_cast<float>(ix) + 0.5f) * cellW;
            const float dx = cx - worldX;
            const float dz = cz - worldZ;
            if (dx * dx + dz * dz > rSq) {
                continue;
            }
            const std::size_t idx = static_cast<std::size_t>(iz) * static_cast<std::size_t>(res) + static_cast<std::size_t>(ix);
            if (intact_mask_[idx] < 0.65f) {
                refreeze_delay_sec_[idx] = std::max(refreeze_delay_sec_[idx], minDelaySec);
            }
        }
    }
}

void LagoonIceSystem::spawnChunk(
    float worldX,
    float worldZ,
    float thicknessM,
    float pushDirX,
    float pushDirZ,
    float vehicleSpeedMps
) noexcept {
    IceChunk& c = chunks_[chunk_write_idx_];
    chunk_write_idx_ = (chunk_write_idx_ + 1) % kMaxChunks;

    const float r0 = nextUnitFloat(prng_state_);
    const float r1 = nextUnitFloat(prng_state_);
    const float r2 = nextUnitFloat(prng_state_);
    const float r3 = nextUnitFloat(prng_state_);

    const float dirLen = std::hypot(pushDirX, pushDirZ);
    const float nx = (dirLen > 1.0e-4f) ? (pushDirX / dirLen) : 0.0f;
    const float nz = (dirLen > 1.0e-4f) ? (pushDirZ / dirLen) : -1.0f;
    const float latX = -nz;
    const float latZ = nx;
    const float side = (r0 - 0.5f) * 2.0f;
    const float speed = std::clamp(vehicleSpeedMps, 0.5f, 10.0f);

    c.active = true;
    // Push shards slightly outward along the lateral edge and spawn above the water plane
    // so they are visibly thrown around the vehicle's hull/tracks instead of occluded underneath.
    const float outOffset = 0.55f + 0.45f * r0;
    c.pos = {
        worldX + latX * side * outOffset,
        config_.water_level_y + 0.03f + 0.05f * r2,
        worldZ + latZ * side * outOffset
    };
    c.vel = {
        nx * (0.50f * speed + 0.65f * r1) + latX * side * (1.25f + 0.35f * speed),
        0.32f + 0.30f * r2,
        nz * (0.50f * speed + 0.65f * r1) + latZ * side * (1.25f + 0.35f * speed)
    };
    const float slabW = 0.38f + 0.42f * r1;
    const float slabL = 0.38f + 0.42f * r2;
    const float slabH = std::clamp(thicknessM * 1.15f, 0.055f, 0.12f);
    c.base_scale = {slabW, slabH, slabL};
    c.rotation_rad = {(r0 - 0.5f) * 0.24f, r3 * 6.283185f, (r1 - 0.5f) * 0.24f};
    c.angular_vel_rad_s = {(r2 - 0.5f) * 1.4f, (r3 - 0.5f) * 1.6f, (r0 - 0.5f) * 1.4f};
    c.age_sec = 0.0f;
    c.max_lifetime_sec = 4.0f + 2.5f * r3;
    c.current_scale_factor = 1.0f;
    c.mesh_variant = static_cast<std::uint8_t>(prng_state_ % 4u);
}

void LagoonIceSystem::notifyBreakingThisStep(bool breaking) noexcept {
    if (breaking) {
        breaking_this_step_ = true;
        break_indicator_timer_sec_ = 0.45f;
    }
}

void LagoonIceSystem::updateDiagnostics(float vehicleX, float vehicleZ, float loadMassKg, float iceEntrapment) noexcept {
    const IceSample s = sampleAt(vehicleX, vehicleZ);
    diagnostics_.under_vehicle_thickness_m = s.thickness_m;
    diagnostics_.under_vehicle_capacity_kg = s.capacity_kg;
    diagnostics_.ice_entrapment = std::clamp(sanitizeFinite(iceEntrapment, 0.0f), 0.0f, 1.0f);

    if (break_indicator_timer_sec_ > 0.0f && s.in_domain &&
        (s.thickness_m > 0.005f || diagnostics_.ice_entrapment > 0.01f)) {
        diagnostics_.state = LagoonIceState::Breaking;
    } else if (s.in_domain && s.intact_mask > 0.25f && s.thickness_m > 0.005f) {
        diagnostics_.state = s.supportsLoadKg(loadMassKg)
            ? LagoonIceState::SafeIce
            : LagoonIceState::ThinIce;
    } else if (diagnostics_.max_thickness_m > 0.01f) {
        const float maxCm = diagnostics_.max_thickness_m * 100.0f;
        diagnostics_.state = (config_.gold_coeff_a * maxCm * maxCm >= loadMassKg)
            ? LagoonIceState::SafeIce
            : LagoonIceState::ThinIce;
    } else {
        diagnostics_.state = LagoonIceState::OpenWater;
    }
}

void LagoonIceSystem::rebuildGpuBytes() const noexcept {
    const float invMax = 1.0f / std::max(0.01f, config_.max_thickness_m);
    for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
        const float hNorm = std::clamp(thickness_m_[i] * invMax, 0.0f, 1.0f);
        const float mNorm = std::clamp(intact_mask_[i], 0.0f, 1.0f);
        gpu_bytes_[i * 2u + 0u] = static_cast<std::uint8_t>(std::lround(hNorm * 255.0f));
        gpu_bytes_[i * 2u + 1u] = static_cast<std::uint8_t>(std::lround(mNorm * 255.0f));
    }
    grid_dirty_ = false;
}

const LagoonIceConfig& LagoonIceSystem::config() const noexcept { return config_; }
const LagoonIceDiagnostics& LagoonIceSystem::diagnostics() const noexcept { return diagnostics_; }
const std::array<IceChunk, LagoonIceSystem::kMaxChunks>& LagoonIceSystem::chunks() const noexcept { return chunks_; }
std::size_t LagoonIceSystem::activeChunkCount() const noexcept { return active_chunk_count_; }
const std::vector<std::uint8_t>& LagoonIceSystem::gpuBytes() const noexcept {
    if (grid_dirty_) {
        rebuildGpuBytes();
    }
    return gpu_bytes_;
}
bool LagoonIceSystem::gpuDirty() const noexcept { return gpu_dirty_; }
void LagoonIceSystem::clearGpuDirty() noexcept { gpu_dirty_ = false; }

} // namespace offroad::world
