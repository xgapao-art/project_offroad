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
    diagnostics_ = LagoonIceDiagnostics{};
    breaking_this_step_ = false;
    break_indicator_timer_sec_ = 0.0f;
    rebuildGpuBytes();
}

void LagoonIceSystem::setUniformThickness(float thicknessM) noexcept {
    const float clean = std::clamp(sanitizeFinite(thicknessM, 0.0f), 0.0f, config_.max_thickness_m);
    for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
        const float depth = water_depth_m_[i];
        if (depth <= 0.001f || clean <= 0.0f) {
            thickness_m_[i] = 0.0f;
            intact_mask_[i] = 0.0f;
        } else {
            thickness_m_[i] = std::min(clean, depth);
            intact_mask_[i] = 1.0f;
        }
    }
    rebuildGpuBytes();
}

void LagoonIceSystem::update(float airTemperatureC, float deltaSeconds) noexcept {
    const float cleanDt = sanitizeFinite(deltaSeconds, 0.0f);
    if (cleanDt <= 0.0f) {
        return;
    }
    const float dt = std::min(cleanDt, std::max(1.0e-4f, config_.max_delta_seconds));
    const float tempC = sanitizeFinite(airTemperatureC, 10.0f);

    bool gridChanged = false;
    float maxH = 0.0f;

    if (tempC < 0.0f) {
        const float subZero = -tempC;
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
                continue;
            }
            const float maxLocal = std::min(config_.max_thickness_m, depth);
            float h = thickness_m_[i];
            if (h < maxLocal) {
                const float dh = (kFreeze * subZero / std::max(h, hMin)) * dt;
                h = std::min(maxLocal, h + dh);
                thickness_m_[i] = h;
                gridChanged = true;
            }
            if (h > 0.002f && intact_mask_[i] < 1.0f) {
                intact_mask_[i] = std::min(1.0f, intact_mask_[i] + healRate * dt);
                gridChanged = true;
            }
            if (intact_mask_[i] > 0.1f && h > maxH) {
                maxH = h;
            }
        }
    } else if (tempC > 0.0f) {
        const float meltStep = std::max(0.0f, config_.melt_rate_per_deg_sec) * tempC * dt;
        for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
            if (thickness_m_[i] > 0.0f) {
                thickness_m_[i] = std::max(0.0f, thickness_m_[i] - meltStep);
                if (thickness_m_[i] <= 0.0005f) {
                    thickness_m_[i] = 0.0f;
                    intact_mask_[i] = 0.0f;
                }
                gridChanged = true;
            }
            if (intact_mask_[i] > 0.1f && thickness_m_[i] > maxH) {
                maxH = thickness_m_[i];
            }
        }
    } else {
        for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
            if (intact_mask_[i] > 0.1f && thickness_m_[i] > maxH) {
                maxH = thickness_m_[i];
            }
        }
    }

    diagnostics_.max_thickness_m = maxH;
    if (breaking_this_step_) {
        break_indicator_timer_sec_ = 0.45f;
        breaking_this_step_ = false;
    } else {
        break_indicator_timer_sec_ = std::max(0.0f, break_indicator_timer_sec_ - dt);
    }

    // Advance broken ice slab chunks bobbing/melting in fractured open-water wakes
    std::size_t liveChunks = 0;
    const float meltMult = (tempC > 0.0f) ? (1.0f + tempC * 0.14f) : 0.45f;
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
        if (!cellSample.in_domain || cellSample.intact_mask >= 0.5f) {
            // Despawn/sink chunks if pushed onto dry ground or refrozen solid ice
            c.active = false;
            continue;
        }
        const float drag = std::exp(-2.8f * dt);
        c.vel[0] *= drag;
        c.vel[2] *= drag;
        const float targetY = config_.water_level_y - 0.015f + 0.012f * std::sin(c.age_sec * 4.2f + c.rotation_rad[1]);
        c.vel[1] = (c.vel[1] + (targetY - c.pos[1]) * 14.0f * dt) * std::exp(-4.5f * dt);

        c.pos[0] += c.vel[0] * dt;
        c.pos[1] += c.vel[1] * dt;
        c.pos[2] += c.vel[2] * dt;
        c.rotation_rad[0] = std::clamp(c.rotation_rad[0] + c.angular_vel_rad_s[0] * dt, -0.20f, 0.20f);
        c.rotation_rad[1] += c.angular_vel_rad_s[1] * dt;
        c.rotation_rad[2] = std::clamp(c.rotation_rad[2] + c.angular_vel_rad_s[2] * dt, -0.20f, 0.20f);
        for (int a = 0; a < 3; ++a) {
            c.angular_vel_rad_s[a] *= std::exp(-2.4f * dt);
        }
        const float lifeNorm = std::clamp(c.age_sec / std::max(0.1f, c.max_lifetime_sec), 0.0f, 1.0f);
        c.current_scale_factor = std::max(0.0f, 1.0f - lifeNorm * lifeNorm);
        ++liveChunks;
    }
    active_chunk_count_ = liveChunks;

    if (gridChanged) {
        rebuildGpuBytes();
    }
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
    if (out.grounded) {
        out.capacity_kg = 1.0e6f;
    } else if (out.intact_mask > 0.1f && out.thickness_m > 0.0f) {
        const float hCm = out.thickness_m * 100.0f;
        out.capacity_kg = config_.gold_coeff_a * hCm * hCm;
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
            if (spawnedHere < 3u && h > 0.012f) {
                spawnChunk(cx, cz, h, pushDirX, pushDirZ, vehicleSpeedMps);
                ++spawnedHere;
            }
        }
    }

    if (anyBroken) {
        breaking_this_step_ = true;
        break_indicator_timer_sec_ = 0.45f;
        rebuildGpuBytes();
    }
    return anyBroken;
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
    c.pos = {worldX, config_.water_level_y - 0.015f, worldZ};
    c.vel = {
        nx * (0.45f * speed + 0.6f * r1) + latX * side * (0.9f + 0.3f * speed),
        0.18f + 0.22f * r2,
        nz * (0.45f * speed + 0.6f * r1) + latZ * side * (0.9f + 0.3f * speed)
    };
    const float slabW = 0.35f + 0.38f * r1;
    const float slabL = 0.35f + 0.38f * r2;
    const float slabH = std::clamp(thicknessM, 0.03f, 0.12f);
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

    if (break_indicator_timer_sec_ > 0.0f) {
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

void LagoonIceSystem::rebuildGpuBytes() noexcept {
    const float invMax = 1.0f / std::max(0.01f, config_.max_thickness_m);
    for (std::size_t i = 0; i < thickness_m_.size(); ++i) {
        const float hNorm = std::clamp(thickness_m_[i] * invMax, 0.0f, 1.0f);
        const float mNorm = std::clamp(intact_mask_[i], 0.0f, 1.0f);
        gpu_bytes_[i * 2u + 0u] = static_cast<std::uint8_t>(std::lround(hNorm * 255.0f));
        gpu_bytes_[i * 2u + 1u] = static_cast<std::uint8_t>(std::lround(mNorm * 255.0f));
    }
    gpu_dirty_ = true;
}

const LagoonIceConfig& LagoonIceSystem::config() const noexcept { return config_; }
const LagoonIceDiagnostics& LagoonIceSystem::diagnostics() const noexcept { return diagnostics_; }
const std::array<IceChunk, LagoonIceSystem::kMaxChunks>& LagoonIceSystem::chunks() const noexcept { return chunks_; }
std::size_t LagoonIceSystem::activeChunkCount() const noexcept { return active_chunk_count_; }
const std::vector<std::uint8_t>& LagoonIceSystem::gpuBytes() const noexcept { return gpu_bytes_; }
bool LagoonIceSystem::gpuDirty() const noexcept { return gpu_dirty_; }
void LagoonIceSystem::clearGpuDirty() noexcept { gpu_dirty_ = false; }

} // namespace offroad::world
