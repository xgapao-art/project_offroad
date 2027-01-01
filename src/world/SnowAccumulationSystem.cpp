#include "world/SnowAccumulationSystem.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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

float hash2Df(int ix, int iz) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(ix) * 374761393u +
                      static_cast<std::uint32_t>(iz) * 668265263u + 0x9E3779B9u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float valueNoise2Df(float x, float z) noexcept {
    const int ix = static_cast<int>(std::floor(x));
    const int iz = static_cast<int>(std::floor(z));
    const float tx = x - static_cast<float>(ix);
    const float tz = z - static_cast<float>(iz);
    const float u = tx * tx * (3.0f - 2.0f * tx);
    const float v = tz * tz * (3.0f - 2.0f * tz);
    const float n00 = hash2Df(ix, iz);
    const float n10 = hash2Df(ix + 1, iz);
    const float n01 = hash2Df(ix, iz + 1);
    const float n11 = hash2Df(ix + 1, iz + 1);
    const float nx0 = n00 + (n10 - n00) * u;
    const float nx1 = n01 + (n11 - n01) * u;
    return nx0 + (nx1 - nx0) * v;
}

} // namespace

SnowAccumulationSystem::SnowAccumulationSystem(SnowAccumulationConfig config) noexcept
    : config_(config) {
    config_.resolution = std::max<std::uint32_t>(32u, config_.resolution);
    const std::size_t cellCount =
        static_cast<std::size_t>(config_.resolution) * config_.resolution;
    cleared_.assign(cellCount, 0.0f);
    compaction_.assign(cellCount, 0.0f);
    berm_.assign(cellCount, 0.0f);
    shelter_.assign(cellCount, 0.0f);
    gpu_bytes_.assign(cellCount * 4u, 0u);
    reset();
}

void SnowAccumulationSystem::configure(
    const TerrainData* terrain,
    const LagoonIceSystem* iceSystem
) noexcept {
    terrain_ = terrain;
    ice_system_ = iceSystem;
}

void SnowAccumulationSystem::setLagoonIceSystem(const LagoonIceSystem* iceSystem) noexcept {
    ice_system_ = iceSystem;
}

void SnowAccumulationSystem::reset() noexcept {
    depth_m_ = 0.0f;
    temp_cap_m_ = 0.0f;
    equilibrium_cap_m_ = 0.0f;
    wetness_ = 0.0f;
    bury_accum_m_ = 0.0f;
    last_fresh_snow_m_ = 0.0f;
    last_applied_snow_delta_m_ = 0.0f;
    open_water_sync_accum_s_ = 0.0f;
    resetPlowState();
    diagnostics_ = SnowDiagnostics{};
    std::fill(cleared_.begin(), cleared_.end(), 0.0f);
    std::fill(compaction_.begin(), compaction_.end(), 0.0f);
    std::fill(berm_.begin(), berm_.end(), 0.0f);
    std::fill(shelter_.begin(), shelter_.end(), 0.0f);
    std::fill(gpu_bytes_.begin(), gpu_bytes_.end(), static_cast<std::uint8_t>(0u));
    active_min_x_ = 0;
    active_min_z_ = 0;
    active_max_x_ = -1;
    active_max_z_ = -1;
    dirty_min_x_ = 0;
    dirty_min_z_ = 0;
    dirty_max_x_ = static_cast<int>(config_.resolution) - 1;
    dirty_max_z_ = static_cast<int>(config_.resolution) - 1;
    gpu_dirty_ = true;
}

void SnowAccumulationSystem::flattenUnderbodySnow(
    float centerWorldX,
    float centerWorldZ,
    float fwdX,
    float fwdZ,
    float halfWidthM,
    float halfLengthM,
    float underbodyClearanceM,
    bool flatBottomFullWidth
) noexcept {
    const float dirLen = std::hypot(fwdX, fwdZ);
    if (depth_m_ <= 0.004f || dirLen <= 1.0e-5f ||
        !std::isfinite(centerWorldX) || !std::isfinite(centerWorldZ) ||
        !std::isfinite(halfWidthM) || !std::isfinite(halfLengthM) ||
        !std::isfinite(underbodyClearanceM) || halfWidthM <= 0.0f || halfLengthM <= 0.0f) {
        return;
    }

    const float maxSnowHeightM = std::max(0.03f, underbodyClearanceM * 0.70f);
    const float fX = fwdX / dirLen;
    const float fZ = fwdZ / dirLen;
    const float rX = -fZ;
    const float rZ = fX;

    const float outerHalfW = halfWidthM * 1.18f;
    const float outerHalfL = halfLengthM * 1.10f;
    const int res = static_cast<int>(config_.resolution);
    const float cellSize = config_.world_size_x / static_cast<float>(res);
    const float extX = outerHalfW * std::abs(rX) + outerHalfL * std::abs(fX) + cellSize;
    const float extZ = outerHalfW * std::abs(rZ) + outerHalfL * std::abs(fZ) + cellSize;
    const int minX = std::max(0, static_cast<int>(std::floor((centerWorldX - extX - config_.world_min_x) / cellSize)));
    const int maxX = std::min(res - 1, static_cast<int>(std::ceil((centerWorldX + extX - config_.world_min_x) / cellSize)));
    const int minZ = std::max(0, static_cast<int>(std::floor((centerWorldZ - extZ - config_.world_min_z) / cellSize)));
    const int maxZ = std::min(res - 1, static_cast<int>(std::ceil((centerWorldZ + extZ - config_.world_min_z) / cellSize)));
    if (minX > maxX || minZ > maxZ) {
        return;
    }

    const float baseTargetClear = (depth_m_ > maxSnowHeightM)
        ? std::clamp(1.0f - maxSnowHeightM / depth_m_, 0.0f, 0.92f)
        : 0.0f;

    for (int gz = minZ; gz <= maxZ; ++gz) {
        const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
        const float dz = cellZ - centerWorldZ;
        for (int gx = minX; gx <= maxX; ++gx) {
            const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
            const float dx = cellX - centerWorldX;
            const float u = dx * rX + dz * rZ;
            const float v = dx * fX + dz * fZ;
            const float absU = std::abs(u);
            const float absV = std::abs(v);
            if (absU > outerHalfW || absV > outerHalfL) {
                continue;
            }
            bool cellIce = false;
            if (isOpenWaterCell(cellX, cellZ, ice_system_, cellIce)) {
                continue;
            }

            // Wide, soft snow bevels so displaced tracks read like compacted powder instead of concrete walls.
            // Tracked vehicles request full flat-bottom clearing out to ~92% of halfWidthM so excess snow
            // never piles up along the outer track edges (±1.425 m on MT-LB).
            const float latFlatInner = flatBottomFullWidth ? (halfWidthM * 0.92f) : (halfWidthM * 0.45f);
            const float lonFlatInner = flatBottomFullWidth ? (halfLengthM * 0.85f) : (halfLengthM * 0.65f);
            const float latBlend = 1.0f - smoothstepf(latFlatInner, outerHalfW, absU);
            const float lonBlend = 1.0f - smoothstepf(lonFlatInner, outerHalfL, absV);
            const float blend = latBlend * lonBlend;
            if (blend <= 0.001f) {
                continue;
            }

            const std::size_t idx =
                static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                static_cast<std::size_t>(gx);
            bool cellChanged = false;
            const float targetClear = baseTargetClear * blend;
            if (targetClear > cleared_[idx] + 0.002f) {
                cleared_[idx] = targetClear;
                cellChanged = true;
            }
            const float targetBerm = berm_[idx] * (1.0f - blend * 0.96f);
            if (berm_[idx] > targetBerm + 0.002f) {
                berm_[idx] = targetBerm;
                cellChanged = true;
            }
            const float targetCompact = 0.42f * blend;
            if (targetCompact > compaction_[idx] + 0.002f) {
                compaction_[idx] = targetCompact;
                cellChanged = true;
            }
            if (cellChanged) {
                updateCellBytes(idx);
                markActiveCell(gx, gz);
                markDirtyCell(gx, gz);
            }
        }
    }
}

void SnowAccumulationSystem::resetPlowState() noexcept {
    front_pile_m3_ = 0.0f;
    rear_pile_m3_ = 0.0f;
    has_last_front_plow_ = false;
    has_last_rear_plow_ = false;
    last_front_plow_xz_ = {0.0f, 0.0f};
    last_rear_plow_xz_ = {0.0f, 0.0f};
    last_plow_reverse_ = false;
    diagnostics_.bumper_pile_m3 = 0.0f;
    diagnostics_.actively_plowing = false;
    diagnostics_.underbody_stuck = false;
}

void SnowAccumulationSystem::setUniformDepthForTest(float depthM, float wetness) noexcept {
    depth_m_ = std::clamp(sanitizeFinite(depthM, 0.0f), 0.0f, config_.max_depth_m);
    temp_cap_m_ = depth_m_;
    equilibrium_cap_m_ = depth_m_;
    wetness_ = (depth_m_ > 0.0f)
        ? std::clamp(sanitizeFinite(wetness, 0.0f), 0.0f, 1.0f)
        : 0.0f;
    bury_accum_m_ = 0.0f;
    last_fresh_snow_m_ = 0.0f;
    last_applied_snow_delta_m_ = 0.0f;
    resetPlowState();
    std::fill(cleared_.begin(), cleared_.end(), 0.0f);
    std::fill(compaction_.begin(), compaction_.end(), 0.0f);
    std::fill(berm_.begin(), berm_.end(), 0.0f);
    std::fill(shelter_.begin(), shelter_.end(), 0.0f);
    std::fill(gpu_bytes_.begin(), gpu_bytes_.end(), static_cast<std::uint8_t>(0u));
    active_min_x_ = 0;
    active_min_z_ = 0;
    active_max_x_ = -1;
    active_max_z_ = -1;
    dirty_min_x_ = 0;
    dirty_min_z_ = 0;
    dirty_max_x_ = static_cast<int>(config_.resolution) - 1;
    dirty_max_z_ = static_cast<int>(config_.resolution) - 1;
    gpu_dirty_ = true;
    diagnostics_.snow_depth_m = depth_m_;
    diagnostics_.temp_cap_m = temp_cap_m_;
    diagnostics_.accum_cap_m = equilibrium_cap_m_;
    diagnostics_.bumper_pile_m3 = 0.0f;
    diagnostics_.snow_wetness = wetness_;
}

float SnowAccumulationSystem::computeSnowEquilibriumCapMeters(
    float airTempC,
    float snowfallIntensityNorm,
    float maxDepthM
) noexcept {
    if (!std::isfinite(airTempC) || airTempC >= 0.0f) {
        return 0.0f;
    }
    const float maxCap = std::clamp(sanitizeFinite(maxDepthM, 2.00f), 0.0f, 2.00f);
    const float intensityNorm = std::clamp(sanitizeFinite(snowfallIntensityNorm, 0.0f), 0.0f, 1.0f);
    const float tempCap = std::clamp(0.04f + 0.066f * (-airTempC), 0.0f, maxCap);
    return tempCap * intensityNorm;
}

void SnowAccumulationSystem::markDirtyCell(int gx, int gz) noexcept {
    if (dirty_max_x_ < dirty_min_x_) {
        dirty_min_x_ = gx;
        dirty_max_x_ = gx;
        dirty_min_z_ = gz;
        dirty_max_z_ = gz;
    } else {
        dirty_min_x_ = std::min(dirty_min_x_, gx);
        dirty_max_x_ = std::max(dirty_max_x_, gx);
        dirty_min_z_ = std::min(dirty_min_z_, gz);
        dirty_max_z_ = std::max(dirty_max_z_, gz);
    }
    gpu_dirty_ = true;
}

void SnowAccumulationSystem::markActiveCell(int gx, int gz) noexcept {
    if (active_max_x_ < active_min_x_) {
        active_min_x_ = gx;
        active_max_x_ = gx;
        active_min_z_ = gz;
        active_max_z_ = gz;
    } else {
        active_min_x_ = std::min(active_min_x_, gx);
        active_max_x_ = std::max(active_max_x_, gx);
        active_min_z_ = std::min(active_min_z_, gz);
        active_max_z_ = std::max(active_max_z_, gz);
    }
}

void SnowAccumulationSystem::updateCellBytes(std::size_t idx) noexcept {
    const float clr = std::clamp(cleared_[idx], 0.0f, 1.0f);
    const float cmp = std::clamp(compaction_[idx], 0.0f, 1.0f);
    const float brm = std::clamp(berm_[idx], 0.0f, 1.0f);
    const float shl = std::clamp(shelter_[idx], 0.0f, 1.0f);
    gpu_bytes_[idx * 4u + 0u] = static_cast<std::uint8_t>(std::lround(clr * 255.0f));
    gpu_bytes_[idx * 4u + 1u] = static_cast<std::uint8_t>(std::lround(cmp * 255.0f));
    gpu_bytes_[idx * 4u + 2u] = static_cast<std::uint8_t>(std::lround(brm * 255.0f));
    gpu_bytes_[idx * 4u + 3u] = static_cast<std::uint8_t>(std::lround(shl * 255.0f));
}

void SnowAccumulationSystem::update(
    float airTemperatureC,
    float snowFallRate,
    float rainFallRate,
    float deltaSeconds,
    const SnowVehicleFootprint* vehicleFootprint
) noexcept {
    const float dt = std::clamp(sanitizeFinite(deltaSeconds, 0.0f), 0.0f, config_.max_delta_seconds);
    last_fresh_snow_m_ = 0.0f;
    last_applied_snow_delta_m_ = 0.0f;
    if (dt <= 0.0f) {
        return;
    }

    const float tempC = sanitizeFinite(airTemperatureC, 10.0f);
    const float snowRate = std::clamp(sanitizeFinite(snowFallRate, 0.0f), 0.0f, 1.0f);
    const float rainRate = std::clamp(sanitizeFinite(rainFallRate, 0.0f), 0.0f, 1.0f);
    const int res = static_cast<int>(config_.resolution);

    temp_cap_m_ = computeSnowEquilibriumCapMeters(tempC, 1.0f, config_.max_depth_m);
    equilibrium_cap_m_ = computeSnowEquilibriumCapMeters(tempC, snowRate, config_.max_depth_m);

    if (tempC < 0.0f && snowRate > 1.0e-4f) {
        // Below 0 C snow accumulates smoothly up toward the temperature + intensity equilibrium cap.
        // Only actual positive net snow depth growth (appliedDh > 0) buries tracks and furrows;
        // when depth_m_ is flat at equilibrium_cap_m_ (dh == 0), carved furrows persist.
        const float freshSnowM = config_.accumulate_rate_m_per_sec * snowRate * dt;
        last_fresh_snow_m_ = freshSnowM;
        const float prevDepth = depth_m_;
        float dh = 0.0f;
        if (depth_m_ < equilibrium_cap_m_) {
            dh = std::min(freshSnowM, equilibrium_cap_m_ - depth_m_);
            depth_m_ = std::min(config_.max_depth_m, depth_m_ + dh);
        }
        const float appliedDh = std::max(0.0f, depth_m_ - prevDepth);
        last_applied_snow_delta_m_ = appliedDh;

        // Sheltered vehicle footprint shadow: use a smooth rounded-squircle (p=4) metric within
        // 0.98 x 0.96 of half-extents so empty rectangular corners round naturally while all 4
        // parked wheel/track contact patches remain sheltered beneath the vehicle fenders/sills.
        int fpMinX = 0;
        int fpMaxX = -1;
        int fpMinZ = 0;
        int fpMaxZ = -1;
        if (appliedDh > 1.0e-6f && depth_m_ > 1.0e-5f && vehicleFootprint != nullptr && vehicleFootprint->valid) {
            const float rx = vehicleFootprint->right_xz[0];
            const float rz = vehicleFootprint->right_xz[1];
            const float fx = vehicleFootprint->forward_xz[0];
            const float fz = vehicleFootprint->forward_xz[1];
            const float hw = std::max(0.25f, vehicleFootprint->half_width_m);
            const float hl = std::max(0.50f, vehicleFootprint->half_length_m);
            const float effHalfW = hw * 1.02f;
            const float effHalfL = hl * 0.96f;
            const float extX = effHalfW * std::abs(rx) + effHalfL * std::abs(fx) + 0.35f;
            const float extZ = effHalfW * std::abs(rz) + effHalfL * std::abs(fz) + 0.35f;
            const float cellSize = config_.world_size_x / static_cast<float>(res);
            fpMinX = std::max(0, static_cast<int>(std::floor((vehicleFootprint->center_xz[0] - extX - config_.world_min_x) / cellSize)));
            fpMaxX = std::min(res - 1, static_cast<int>(std::ceil((vehicleFootprint->center_xz[0] + extX - config_.world_min_x) / cellSize)));
            fpMinZ = std::max(0, static_cast<int>(std::floor((vehicleFootprint->center_xz[1] - extZ - config_.world_min_z) / cellSize)));
            fpMaxZ = std::min(res - 1, static_cast<int>(std::ceil((vehicleFootprint->center_xz[1] + extZ - config_.world_min_z) / cellSize)));

            auto cellHashNoise = [](int ix, int iz) noexcept -> float {
                std::uint32_t h = static_cast<std::uint32_t>(ix) * 374761393u +
                                  static_cast<std::uint32_t>(iz) * 668265263u;
                h = (h ^ (h >> 13u)) * 1274126177u;
                h = h ^ (h >> 16u);
                return static_cast<float>(h & 0xFFFFu) / 65535.0f;
            };

            for (int gz = fpMinZ; gz <= fpMaxZ; ++gz) {
                const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
                const float dz = cellZ - vehicleFootprint->center_xz[1];
                for (int gx = fpMinX; gx <= fpMaxX; ++gx) {
                    const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
                    const float dx = cellX - vehicleFootprint->center_xz[0];
                    const float u = std::abs(dx * rx + dz * rz);
                    const float v = std::abs(dx * fx + dz * fz);
                    const float nu = u / effHalfW;
                    const float nv = v / effHalfL;
                    const float squircleDist = std::sqrt(std::sqrt(nu * nu * nu * nu + nv * nv * nv * nv));
                    const float driftNoise = (cellHashNoise(gx, gz) - 0.5f) * 0.10f * smoothstepf(0.72f, 1.05f, squircleDist);
                    const float shelter = 1.0f - smoothstepf(0.70f, 1.14f, squircleDist + driftNoise);
                    if (shelter <= 0.01f) {
                        continue;
                    }
                    const std::size_t idx =
                        static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                        static_cast<std::size_t>(gx);
                    const float prevLocal = prevDepth * (1.0f - cleared_[idx]);
                    const float localDh = appliedDh * (1.0f - shelter * 0.84f);
                    const float nextLocal = prevLocal + localDh;
                    const float nextCleared = std::clamp(1.0f - (nextLocal / depth_m_), 0.0f, 0.90f);
                    if (std::abs(nextCleared - cleared_[idx]) > 1.0e-4f ||
                        std::abs(shelter - shelter_[idx]) > 1.0e-4f) {
                        cleared_[idx] = nextCleared;
                        shelter_[idx] = std::max(shelter_[idx], shelter);
                        updateCellBytes(idx);
                        markActiveCell(gx, gz);
                        markDirtyCell(gx, gz);
                    }
                }
            }
        }

        // Smooth per-frame burial strictly proportional to actual snow height increase (appliedDh > 0),
        // levelling out both wheel ruts and refrozen lagoon furrows over ~15-20 cm of real depth growth.
        if (appliedDh > 1.0e-6f && depth_m_ > 1.0e-4f && active_max_x_ >= active_min_x_) {
            const float cellSize = config_.world_size_x / static_cast<float>(res);
            const float treadBuryStep = appliedDh / 0.045f;
            const float clearExpDecay = std::exp(-appliedDh / 0.065f);
            const float clearFloorDrop = appliedDh * 0.65f;
            const float bermExpDecay = std::exp(-appliedDh / 0.075f);
            const float bermFloorDrop = appliedDh * 0.50f;
            const float smoothBlend = std::clamp(appliedDh / 0.030f, 0.0f, 0.25f);

            const bool hasLagoon = (terrain_ != nullptr && terrain_->config.lagoon.enabled);
            int lagMinX = 1;
            int lagMaxX = 0;
            int lagMinZ = 1;
            int lagMaxZ = 0;
            if (hasLagoon) {
                const auto& lag = terrain_->config.lagoon;
                lagMinX = std::max(0, static_cast<int>(std::floor((lag.world_min_x - config_.world_min_x) / cellSize)));
                lagMaxX = std::min(res - 1, static_cast<int>(std::ceil((lag.world_min_x + lag.world_size_x - config_.world_min_x) / cellSize)));
                lagMinZ = std::max(0, static_cast<int>(std::floor((lag.world_min_z - config_.world_min_z) / cellSize)));
                lagMaxZ = std::min(res - 1, static_cast<int>(std::ceil((lag.world_min_z + lag.world_size_z - config_.world_min_z) / cellSize)));
            }

            const auto isSheltered = [&](int gx, int gz, std::size_t idx) noexcept -> bool {
                return gx >= fpMinX && gx <= fpMaxX && gz >= fpMinZ && gz <= fpMaxZ && shelter_[idx] > 0.15f;
            };
            const auto cellIsOpenWater = [&](int gx, int gz, float cellX, float cellZ) noexcept -> bool {
                if (!hasLagoon || gx < lagMinX || gx > lagMaxX || gz < lagMinZ || gz > lagMaxZ) {
                    return false;
                }
                bool cellOnIce = false;
                return isOpenWaterCell(cellX, cellZ, ice_system_, cellOnIce);
            };

            int nextActiveMinX = res;
            int nextActiveMinZ = res;
            int nextActiveMaxX = -1;
            int nextActiveMaxZ = -1;

            for (int gz = active_min_z_; gz <= active_max_z_; ++gz) {
                const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
                for (int gx = active_min_x_; gx <= active_max_x_; ++gx) {
                    const std::size_t idx =
                        static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                        static_cast<std::size_t>(gx);
                    if (isSheltered(gx, gz, idx)) {
                        nextActiveMinX = std::min(nextActiveMinX, gx);
                        nextActiveMaxX = std::max(nextActiveMaxX, gx);
                        nextActiveMinZ = std::min(nextActiveMinZ, gz);
                        nextActiveMaxZ = std::max(nextActiveMaxZ, gz);
                        continue;
                    }
                    const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
                    if (cellIsOpenWater(gx, gz, cellX, cellZ)) {
                        if (cleared_[idx] > 0.0f || compaction_[idx] > 0.0f || berm_[idx] > 0.0f || shelter_[idx] > 0.0f) {
                            nextActiveMinX = std::min(nextActiveMinX, gx);
                            nextActiveMaxX = std::max(nextActiveMaxX, gx);
                            nextActiveMinZ = std::min(nextActiveMinZ, gz);
                            nextActiveMaxZ = std::max(nextActiveMaxZ, gz);
                        }
                        continue;
                    }
                    if (cleared_[idx] > 0.0f || compaction_[idx] > 0.0f || berm_[idx] > 0.0f || shelter_[idx] > 0.0f) {
                        const float c = std::max(0.0f, cleared_[idx] * clearExpDecay - clearFloorDrop);
                        const float k = std::max(0.0f, compaction_[idx] - treadBuryStep);
                        const float b = std::max(0.0f, berm_[idx] * bermExpDecay - bermFloorDrop);
                        const float s = std::max(0.0f, shelter_[idx] * clearExpDecay);
                        cleared_[idx] = c;
                        compaction_[idx] = k;
                        berm_[idx] = b;
                        shelter_[idx] = s;
                        updateCellBytes(idx);
                        markDirtyCell(gx, gz);
                        if (c > 0.0f || k > 0.0f || b > 0.0f || s > 0.0f) {
                            nextActiveMinX = std::min(nextActiveMinX, gx);
                            nextActiveMaxX = std::max(nextActiveMaxX, gx);
                            nextActiveMinZ = std::min(nextActiveMinZ, gz);
                            nextActiveMaxZ = std::max(nextActiveMaxZ, gz);
                        }
                    }
                }
            }

            if (nextActiveMaxX >= nextActiveMinX) {
                active_min_x_ = nextActiveMinX;
                active_max_x_ = nextActiveMaxX;
                active_min_z_ = nextActiveMinZ;
                active_max_z_ = nextActiveMaxZ;
            } else {
                active_min_x_ = 0;
                active_min_z_ = 0;
                active_max_x_ = -1;
                active_max_z_ = -1;
            }

            // Soften sharp furrow walls and berm edges as fresh powder settles across the active region
            // (fused single read pass + single write pass for both cleared_ and berm_).
            if (smoothBlend > 1.0e-5f && active_max_x_ >= active_min_x_) {
                const int sMinX = std::max(1, active_min_x_);
                const int sMaxX = std::min(res - 2, active_max_x_);
                const int sMinZ = std::max(1, active_min_z_);
                const int sMaxZ = std::min(res - 2, active_max_z_);
                if (sMaxX >= sMinX && sMaxZ >= sMinZ) {
                    const std::size_t rw = static_cast<std::size_t>(sMaxX - sMinX + 1);
                    const std::size_t rh = static_cast<std::size_t>(sMaxZ - sMinZ + 1);
                    const std::size_t resU = static_cast<std::size_t>(res);
                    cleared_relax_scratch_.resize(rw * rh);
                    berm_relax_scratch_.resize(rw * rh);

                    for (int gz = sMinZ; gz <= sMaxZ; ++gz) {
                        const std::size_t lz = static_cast<std::size_t>(gz - sMinZ);
                        const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
                        for (int gx = sMinX; gx <= sMaxX; ++gx) {
                            const std::size_t lx = static_cast<std::size_t>(gx - sMinX);
                            const std::size_t idx = static_cast<std::size_t>(gz) * resU + static_cast<std::size_t>(gx);
                            const std::size_t sIdx = lz * rw + lx;
                            const float c = cleared_[idx];
                            const float b = berm_[idx];
                            if (isSheltered(gx, gz, idx)) {
                                cleared_relax_scratch_[sIdx] = c;
                                berm_relax_scratch_[sIdx] = b;
                                continue;
                            }
                            const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
                            if (cellIsOpenWater(gx, gz, cellX, cellZ)) {
                                cleared_relax_scratch_[sIdx] = c;
                            } else {
                                const float avgC = 0.25f * (
                                    cleared_[idx - 1u] + cleared_[idx + 1u] +
                                    cleared_[idx - resU] + cleared_[idx + resU]);
                                float nextC = c + (avgC - c) * smoothBlend;
                                if (nextC < 0.0015f) {
                                    nextC = 0.0f;
                                }
                                cleared_relax_scratch_[sIdx] = nextC;
                            }
                            const float avgB = 0.25f * (
                                berm_[idx - 1u] + berm_[idx + 1u] +
                                berm_[idx - resU] + berm_[idx + resU]);
                            float nextB = b + (avgB - b) * smoothBlend;
                            if (nextB < 0.0015f) {
                                nextB = 0.0f;
                            }
                            berm_relax_scratch_[sIdx] = nextB;
                        }
                    }
                    for (int gz = sMinZ; gz <= sMaxZ; ++gz) {
                        const std::size_t lz = static_cast<std::size_t>(gz - sMinZ);
                        for (int gx = sMinX; gx <= sMaxX; ++gx) {
                            const std::size_t lx = static_cast<std::size_t>(gx - sMinX);
                            const std::size_t idx = static_cast<std::size_t>(gz) * resU + static_cast<std::size_t>(gx);
                            const std::size_t sIdx = lz * rw + lx;
                            const float nextC = cleared_relax_scratch_[sIdx];
                            const float nextB = berm_relax_scratch_[sIdx];
                            if (std::abs(nextC - cleared_[idx]) > 1.0e-5f ||
                                std::abs(nextB - berm_[idx]) > 1.0e-5f) {
                                cleared_[idx] = nextC;
                                berm_[idx] = nextB;
                                updateCellBytes(idx);
                                markDirtyCell(gx, gz);
                            }
                        }
                    }
                }
            }
        }
        if (depth_m_ > 0.0f) {
            const float targetWet = smoothstepf(-4.0f, 0.0f, tempC) * 0.78f;
            const float blendRate = std::clamp(dt * (0.45f + snowRate * 0.85f), 0.0f, 1.0f);
            wetness_ += (targetWet - wetness_) * blendRate;
        }
    }

    if (tempC < 0.0f && depth_m_ > temp_cap_m_) {
        // When air warms while still below 0 C, smoothly settle/compact lying snow down toward temp_cap_m
        const float excess = depth_m_ - temp_cap_m_;
        const float settleStep = (0.008f + excess * 0.040f) * dt;
        depth_m_ = std::max(temp_cap_m_, depth_m_ - settleStep);
    }

    if (tempC >= 0.0f && depth_m_ > 0.0f) {
        const float rainMult = 1.0f + config_.rain_melt_boost * rainRate;
        const float effectiveWarmth = (tempC > 0.0f) ? tempC : (0.25f * rainRate);
        const float melt = config_.melt_rate_per_deg_sec * effectiveWarmth * rainMult * dt;
        const float prevD = depth_m_;
        depth_m_ = std::max(0.0f, depth_m_ - melt);
        if (prevD > 1.0e-4f && active_max_x_ >= active_min_x_ && melt > 1.0e-5f) {
            const float ratio = depth_m_ / prevD;
            for (int gz = active_min_z_; gz <= active_max_z_; ++gz) {
                for (int gx = active_min_x_; gx <= active_max_x_; ++gx) {
                    const std::size_t idx =
                        static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                        static_cast<std::size_t>(gx);
                    if (berm_[idx] > 1.0e-4f) {
                        berm_[idx] *= ratio;
                        updateCellBytes(idx);
                        markDirtyCell(gx, gz);
                    }
                }
            }
        }
        front_pile_m3_ *= (prevD > 1.0e-4f) ? (depth_m_ / prevD) : 0.0f;
        rear_pile_m3_ *= (prevD > 1.0e-4f) ? (depth_m_ / prevD) : 0.0f;
        const float targetWet = std::clamp(0.75f + 0.05f * tempC + 0.20f * rainRate, 0.75f, 1.0f);
        wetness_ += (targetWet - wetness_) * std::clamp(dt * 0.75f, 0.0f, 1.0f);
    } else if (depth_m_ > 0.0f && snowRate <= 1.0e-4f) {
        const float targetWet = smoothstepf(-4.0f, 0.0f, tempC) * 0.65f;
        wetness_ += (targetWet - wetness_) * std::clamp(dt * 0.12f, 0.0f, 1.0f);
    }

    if (depth_m_ <= 1.0e-5f) {
        depth_m_ = 0.0f;
        wetness_ = 0.0f;
        bury_accum_m_ = 0.0f;
        resetPlowState();
        if (active_max_x_ >= active_min_x_) {
            for (int gz = active_min_z_; gz <= active_max_z_; ++gz) {
                for (int gx = active_min_x_; gx <= active_max_x_; ++gx) {
                    const std::size_t idx =
                        static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                        static_cast<std::size_t>(gx);
                    if (cleared_[idx] > 0.0f || compaction_[idx] > 0.0f || berm_[idx] > 0.0f || shelter_[idx] > 0.0f) {
                        cleared_[idx] = 0.0f;
                        compaction_[idx] = 0.0f;
                        berm_[idx] = 0.0f;
                        shelter_[idx] = 0.0f;
                        gpu_bytes_[idx * 4u + 0u] = 0u;
                        gpu_bytes_[idx * 4u + 1u] = 0u;
                        gpu_bytes_[idx * 4u + 2u] = 0u;
                        gpu_bytes_[idx * 4u + 3u] = 0u;
                        markDirtyCell(gx, gz);
                    }
                }
            }
            active_min_x_ = 0;
            active_min_z_ = 0;
            active_max_x_ = -1;
            active_max_z_ = -1;
        }
    }

    // Permanently melt/clear snow on fractured open-water lagoon cells while the lagoon is frozen
    // so refreezing with snow=0.0 leaves a bare-ice furrow instead of popping snow back up.
    if (depth_m_ > 0.004f && ice_system_ != nullptr &&
        ice_system_->hasFracturedOpenWater() &&
        ice_system_->diagnostics().max_thickness_m > 0.004f &&
        terrain_ != nullptr && terrain_->config.lagoon.enabled) {
        open_water_sync_accum_s_ += dt;
        if (open_water_sync_accum_s_ >= 0.025f) {
            open_water_sync_accum_s_ = 0.0f;
            const auto& lag = terrain_->config.lagoon;
            const float cellSize = config_.world_size_x / static_cast<float>(res);
            const int minX = std::max(0, static_cast<int>(std::floor((lag.world_min_x - config_.world_min_x) / cellSize)));
            const int maxX = std::min(res - 1, static_cast<int>(std::ceil((lag.world_min_x + lag.world_size_x - config_.world_min_x) / cellSize)));
            const int minZ = std::max(0, static_cast<int>(std::floor((lag.world_min_z - config_.world_min_z) / cellSize)));
            const int maxZ = std::min(res - 1, static_cast<int>(std::ceil((lag.world_min_z + lag.world_size_z - config_.world_min_z) / cellSize)));
            for (int gz = minZ; gz <= maxZ; ++gz) {
                const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
                for (int gx = minX; gx <= maxX; ++gx) {
                    const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
                    bool onIce = false;
                    if (isOpenWaterCell(cellX, cellZ, ice_system_, onIce)) {
                        const std::size_t idx =
                            static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                            static_cast<std::size_t>(gx);
                        if (cleared_[idx] < 0.995f || compaction_[idx] > 0.001f || berm_[idx] > 0.001f) {
                            cleared_[idx] = 1.0f;
                            compaction_[idx] = 0.0f;
                            berm_[idx] = 0.0f;
                            shelter_[idx] = 0.0f;
                            updateCellBytes(idx);
                            markActiveCell(gx, gz);
                            markDirtyCell(gx, gz);
                        }
                    }
                }
            }
        }
    }

    wetness_ = std::clamp(wetness_, 0.0f, 1.0f);
    diagnostics_.snow_depth_m = depth_m_;
    diagnostics_.temp_cap_m = temp_cap_m_;
    diagnostics_.accum_cap_m = equilibrium_cap_m_;
    diagnostics_.bumper_pile_m3 = last_plow_reverse_ ? rear_pile_m3_ : front_pile_m3_;
    diagnostics_.snow_wetness = wetness_;
}

bool SnowAccumulationSystem::isOpenWaterCell(
    float worldX,
    float worldZ,
    const LagoonIceSystem* icePtr,
    bool& outOnIce
) const noexcept {
    outOnIce = false;
    if (icePtr != nullptr) {
        const auto iceS = icePtr->sampleAt(worldX, worldZ);
        // Require water depth >= 2 cm (strictly above the 1.5 cm ice-support threshold)
        // so shallow shoreline fringe cells that can never freeze to 1.5 cm are not
        // permanently misclassified as open water and stamped with cleared = 1.0.
        if (iceS.in_domain && iceS.water_depth_m >= 0.02f) {
            if (iceS.intact_mask >= 0.5f && iceS.thickness_m >= 0.015f) {
                outOnIce = true;
                return false;
            }
            return true;
        }
    } else if (terrain_ != nullptr && terrain_->config.lagoon.enabled) {
        const auto& lag = terrain_->config.lagoon;
        if (worldX >= lag.world_min_x && worldX <= lag.world_min_x + lag.world_size_x &&
            worldZ >= lag.world_min_z && worldZ <= lag.world_min_z + lag.world_size_z) {
            if (terrain_->sampleHeight(worldX, worldZ) < lag.water_level_y - 0.005f) {
                return true;
            }
        }
    }
    return false;
}

SnowSample SnowAccumulationSystem::sampleAt(
    float worldX,
    float worldZ,
    const LagoonIceSystem* iceOverride
) const noexcept {
    SnowSample out{};
    out.global_depth_m = depth_m_;
    out.wetness = wetness_;

    const LagoonIceSystem* icePtr = (iceOverride != nullptr) ? iceOverride : ice_system_;
    bool onIce = false;
    if (isOpenWaterCell(worldX, worldZ, icePtr, onIce)) {
        out.on_open_water = true;
        out.effective_depth_m = 0.0f;
        return out;
    }
    out.on_ice = onIce;

    if (depth_m_ <= 1.0e-5f) {
        return out;
    }

    const float u = (worldX - config_.world_min_x) / config_.world_size_x;
    const float v = (worldZ - config_.world_min_z) / config_.world_size_z;
    if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
        const int res = static_cast<int>(config_.resolution);
        const float fx = std::clamp(u * static_cast<float>(res) - 0.5f, 0.0f, static_cast<float>(res - 1));
        const float fz = std::clamp(v * static_cast<float>(res) - 0.5f, 0.0f, static_cast<float>(res - 1));
        const int x0 = static_cast<int>(std::floor(fx));
        const int z0 = static_cast<int>(std::floor(fz));
        const int x1 = std::min(x0 + 1, res - 1);
        const int z1 = std::min(z0 + 1, res - 1);
        const float tx = fx - static_cast<float>(x0);
        const float tz = fz - static_cast<float>(z0);

        auto idxOf = [res](int x, int z) noexcept {
            return static_cast<std::size_t>(z) * static_cast<std::size_t>(res) + static_cast<std::size_t>(x);
        };
        const std::size_t i00 = idxOf(x0, z0);
        const std::size_t i10 = idxOf(x1, z0);
        const std::size_t i01 = idxOf(x0, z1);
        const std::size_t i11 = idxOf(x1, z1);

        const float c0 = cleared_[i00] * (1.0f - tx) + cleared_[i10] * tx;
        const float c1 = cleared_[i01] * (1.0f - tx) + cleared_[i11] * tx;
        out.cleared_factor = std::clamp(c0 * (1.0f - tz) + c1 * tz, 0.0f, 1.0f);

        const float p0 = compaction_[i00] * (1.0f - tx) + compaction_[i10] * tx;
        const float p1 = compaction_[i01] * (1.0f - tx) + compaction_[i11] * tx;
        out.compacted_ratio = std::clamp(p0 * (1.0f - tz) + p1 * tz, 0.0f, 1.0f);

        const float b0 = berm_[i00] * (1.0f - tx) + berm_[i10] * tx;
        const float b1 = berm_[i01] * (1.0f - tx) + berm_[i11] * tx;
        out.berm_height_m = std::clamp(b0 * (1.0f - tz) + b1 * tz, 0.0f, 1.0f) * config_.max_berm_m;

        const float s0 = shelter_[i00] * (1.0f - tx) + shelter_[i10] * tx;
        const float s1 = shelter_[i01] * (1.0f - tx) + shelter_[i11] * tx;
        out.shelter_factor = std::clamp(s0 * (1.0f - tz) + s1 * tz, 0.0f, 1.0f);
    }

    out.effective_depth_m = depth_m_ * (1.0f - out.cleared_factor) + out.berm_height_m;
    return out;
}

void SnowAccumulationSystem::clearSnowDisc(
    float worldX,
    float worldZ,
    float radiusM
) noexcept {
    if (depth_m_ <= 0.004f || !std::isfinite(worldX) || !std::isfinite(worldZ) ||
        !std::isfinite(radiusM) || radiusM <= 0.01f) {
        return;
    }
    const int res = static_cast<int>(config_.resolution);
    const float cellSize = config_.world_size_x / static_cast<float>(res);
    const float outerR = radiusM + cellSize * 0.5f;
    const int minX = std::max(0, static_cast<int>(std::floor((worldX - outerR - config_.world_min_x) / cellSize)));
    const int maxX = std::min(res - 1, static_cast<int>(std::ceil((worldX + outerR - config_.world_min_x) / cellSize)));
    const int minZ = std::max(0, static_cast<int>(std::floor((worldZ - outerR - config_.world_min_z) / cellSize)));
    const int maxZ = std::min(res - 1, static_cast<int>(std::ceil((worldZ + outerR - config_.world_min_z) / cellSize)));
    for (int gz = minZ; gz <= maxZ; ++gz) {
        const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
        const float dz = cellZ - worldZ;
        for (int gx = minX; gx <= maxX; ++gx) {
            const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
            const float dx = cellX - worldX;
            const float dist = std::hypot(dx, dz);
            if (dist > outerR) {
                continue;
            }
            const float clearW = 1.0f - smoothstepf(radiusM * 0.72f, outerR, dist);
            const std::size_t idx =
                static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                static_cast<std::size_t>(gx);
            bool changed = false;
            if (clearW > cleared_[idx] + 0.002f) {
                cleared_[idx] = clearW;
                changed = true;
            }
            if (clearW > 0.5f && (compaction_[idx] > 0.001f || berm_[idx] > 0.001f)) {
                compaction_[idx] *= (1.0f - clearW);
                berm_[idx] *= (1.0f - clearW);
                changed = true;
            }
            if (changed) {
                updateCellBytes(idx);
                markActiveCell(gx, gz);
                markDirtyCell(gx, gz);
            }
        }
    }
}

void SnowAccumulationSystem::carveWheelRut(
    float worldX,
    float worldZ,
    float /*wheelRadiusM*/,
    float wheelWidthM,
    float loadKg
) noexcept {
    if (depth_m_ <= 0.004f ||
        !std::isfinite(worldX) || !std::isfinite(worldZ) ||
        !std::isfinite(wheelWidthM) || !std::isfinite(loadKg)) {
        return;
    }

    bool dummyIce = false;
    if (isOpenWaterCell(worldX, worldZ, ice_system_, dummyIce)) {
        return;
    }

    const int res = static_cast<int>(config_.resolution);
    const float cellSize = config_.world_size_x / static_cast<float>(res);
    const float rutRadius = std::clamp(wheelWidthM * 0.96f, 0.22f, 0.48f);
    const float shoulderRadius = rutRadius * 1.40f;

    const float cx = (worldX - config_.world_min_x) / cellSize;
    const float cz = (worldZ - config_.world_min_z) / cellSize;
    const int radCells = static_cast<int>(std::ceil(shoulderRadius / cellSize)) + 1;
    const int minX = std::max(0, static_cast<int>(std::floor(cx)) - radCells);
    const int maxX = std::min(res - 1, static_cast<int>(std::ceil(cx)) + radCells);
    const int minZ = std::max(0, static_cast<int>(std::floor(cz)) - radCells);
    const int maxZ = std::min(res - 1, static_cast<int>(std::ceil(cz)) + radCells);
    if (minX > maxX || minZ > maxZ) {
        return;
    }

    const float loadScale = std::clamp(loadKg / 450.0f, 0.40f, 1.30f);
    const float maxClear = std::clamp(0.76f + 0.12f * loadScale - 0.10f * wetness_, 0.62f, 0.90f);
    const float maxCompact = std::clamp(0.78f + 0.16f * (0.35f + 0.65f * wetness_), 0.68f, 0.96f);

    for (int gz = minZ; gz <= maxZ; ++gz) {
        const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
        const float dz = cellZ - worldZ;
        for (int gx = minX; gx <= maxX; ++gx) {
            const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
            const float dx = cellX - worldX;
            const float dist = std::hypot(dx, dz);
            if (dist > shoulderRadius) {
                continue;
            }
            const std::size_t idx =
                static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                static_cast<std::size_t>(gx);

            bool cellChanged = false;
            if (dist <= rutRadius) {
                const float falloff = 1.0f - smoothstepf(rutRadius * 0.42f, rutRadius, dist);
                const float targetClear = maxClear * falloff;
                const float targetCompact = maxCompact * std::clamp(0.35f + 0.65f * falloff, 0.0f, 1.0f);
                const float nextBerm = berm_[idx] * (1.0f - falloff * 0.96f);
                if (targetClear > cleared_[idx] + 0.002f) {
                    cleared_[idx] = targetClear;
                    cellChanged = true;
                }
                if (targetCompact > compaction_[idx] + 0.002f) {
                    compaction_[idx] = targetCompact;
                    cellChanged = true;
                }
                if (berm_[idx] > nextBerm + 0.002f) {
                    berm_[idx] = nextBerm;
                    cellChanged = true;
                }
            } else {
                const float rim = 1.0f - smoothstepf(rutRadius, shoulderRadius, dist);
                const float targetCompact = 0.34f * rim;
                if (targetCompact > compaction_[idx] + 0.002f) {
                    compaction_[idx] = targetCompact;
                    cellChanged = true;
                }
            }
            if (cellChanged) {
                updateCellBytes(idx);
                markActiveCell(gx, gz);
                markDirtyCell(gx, gz);
            }
        }
    }
}

void SnowAccumulationSystem::carveWheelRutSegment(
    float startX,
    float startZ,
    float endX,
    float endZ,
    float wheelRadiusM,
    float wheelWidthM,
    float loadKg
) noexcept {
    if (depth_m_ <= 0.004f ||
        !std::isfinite(startX) || !std::isfinite(startZ) ||
        !std::isfinite(endX) || !std::isfinite(endZ)) {
        return;
    }
    const float dx = endX - startX;
    const float dz = endZ - startZ;
    const float dist = std::hypot(dx, dz);
    const float cellSize = config_.world_size_x / static_cast<float>(std::max<std::uint32_t>(1u, config_.resolution));
    const float maxStep = std::max(0.08f, 0.5f * cellSize);
    if (dist <= maxStep) {
        carveWheelRut(endX, endZ, wheelRadiusM, wheelWidthM, loadKg);
        return;
    }
    const int steps = std::min(32, static_cast<int>(std::ceil(dist / maxStep)));
    const float invSteps = 1.0f / static_cast<float>(steps);
    for (int s = 1; s <= steps; ++s) {
        const float t = static_cast<float>(s) * invSteps;
        carveWheelRut(
            startX + dx * t,
            startZ + dz * t,
            wheelRadiusM,
            wheelWidthM,
            loadKg
        );
    }
}

void SnowAccumulationSystem::stampSnowFootprint(
    float worldX,
    float worldZ,
    float fwdX,
    float fwdZ,
    float widthM,
    float lengthM,
    float compactionIntensity,
    float impactBoost,
    bool addRimBerm,
    bool isTrailingPass
) noexcept {
    if (depth_m_ <= 0.02f ||
        !std::isfinite(worldX) || !std::isfinite(worldZ) ||
        !std::isfinite(fwdX) || !std::isfinite(fwdZ) ||
        !std::isfinite(widthM) || !std::isfinite(lengthM) ||
        !std::isfinite(compactionIntensity) || !std::isfinite(impactBoost) ||
        widthM <= 0.0f || lengthM <= 0.0f) {
        return;
    }

    bool dummyIce = false;
    if (isOpenWaterCell(worldX, worldZ, ice_system_, dummyIce)) {
        return;
    }

    float dirLen = std::hypot(fwdX, fwdZ);
    const float fX = (dirLen > 1.0e-5f) ? (fwdX / dirLen) : 0.0f;
    const float fZ = (dirLen > 1.0e-5f) ? (fwdZ / dirLen) : -1.0f;
    const float rX = -fZ;
    const float rZ = fX;

    const int res = static_cast<int>(config_.resolution);
    const float cellSize = config_.world_size_x / static_cast<float>(res);
    const float halfW = 0.5f * widthM + 0.06f;
    const float halfL = 0.5f * lengthM + 0.06f;
    const float outerScale = addRimBerm ? 1.75f : 1.15f;
    const float extX = (halfW * std::abs(rX) + halfL * std::abs(fX)) * outerScale + cellSize;
    const float extZ = (halfW * std::abs(rZ) + halfL * std::abs(fZ)) * outerScale + cellSize;
    const int minX = std::max(0, static_cast<int>(std::floor((worldX - extX - config_.world_min_x) / cellSize)));
    const int maxX = std::min(res - 1, static_cast<int>(std::ceil((worldX + extX - config_.world_min_x) / cellSize)));
    const int minZ = std::max(0, static_cast<int>(std::floor((worldZ - extZ - config_.world_min_z) / cellSize)));
    const int maxZ = std::min(res - 1, static_cast<int>(std::ceil((worldZ + extZ - config_.world_min_z) / cellSize)));
    if (minX > maxX || minZ > maxZ) {
        return;
    }

    const float compNorm = std::clamp(compactionIntensity, 0.25f, 1.15f);
    // Leading pass carves partial depth (<= 0.60) so trailing/repeat passes visibly deepen
    // and compact the same snow track up toward the safe 0.90 ceiling (zero brown bleed).
    const float leadMaxClear = std::clamp(0.50f + 0.08f * compNorm + 0.03f * impactBoost - 0.05f * wetness_, 0.42f, 0.60f);
    const float leadMaxCompact = std::clamp(0.54f + 0.12f * (0.35f + 0.65f * wetness_), 0.46f, 0.68f);
    const float leadMaxRimBerm = std::min(config_.max_berm_m, std::min(0.065f, depth_m_ * 0.14f));
    const float trailMaxClear = std::clamp(0.78f + 0.10f * compNorm + 0.05f * impactBoost - 0.06f * wetness_, 0.68f, 0.90f);
    const float trailMaxCompact = std::clamp(0.80f + 0.16f * (0.35f + 0.65f * wetness_), 0.72f, 0.96f);
    const float trailMaxRimBerm = std::min(config_.max_berm_m, std::min(0.10f, depth_m_ * 0.20f));

    for (int gz = minZ; gz <= maxZ; ++gz) {
        const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
        const float dz = cellZ - worldZ;
        for (int gx = minX; gx <= maxX; ++gx) {
            const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
            const float dx = cellX - worldX;
            const float u = dx * rX + dz * rZ;
            const float v = dx * fX + dz * fZ;
            const float uNorm = std::abs(u) / halfW;
            const float vNorm = std::abs(v) / halfL;
            const float boxDist = std::max(uNorm, vNorm);
            if (boxDist > outerScale) {
                continue;
            }
            bool cellIce = false;
            if (isOpenWaterCell(cellX, cellZ, ice_system_, cellIce)) {
                continue;
            }
            const std::size_t idx =
                static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                static_cast<std::size_t>(gx);
            bool cellChanged = false;
            if (boxDist <= 1.0f) {
                const bool alreadyDisturbed = (cleared_[idx] > 0.06f);
                const bool useTrailCap = isTrailingPass && alreadyDisturbed;
                const float cellMaxClear = useTrailCap ? trailMaxClear : leadMaxClear;
                const float cellMaxCompact = useTrailCap ? trailMaxCompact : leadMaxCompact;
                const float falloff = 1.0f - smoothstepf(0.55f, 1.0f, boxDist);
                const float targetClear = cellMaxClear * falloff;
                const float targetCompact = cellMaxCompact * std::clamp(0.35f + 0.65f * falloff, 0.0f, 1.0f);
                const float nextBerm = berm_[idx] * (1.0f - falloff * 0.95f);
                if (targetClear > cleared_[idx] + 0.002f) {
                    cleared_[idx] = targetClear;
                    cellChanged = true;
                }
                if (targetCompact > compaction_[idx] + 0.002f) {
                    compaction_[idx] = targetCompact;
                    cellChanged = true;
                }
                if (berm_[idx] > nextBerm + 0.002f) {
                    berm_[idx] = nextBerm;
                    cellChanged = true;
                }
            } else if (addRimBerm && depth_m_ > 0.04f) {
                const float maxRimBerm = isTrailingPass ? trailMaxRimBerm : leadMaxRimBerm;
                const float rim = 1.0f - smoothstepf(1.0f, 1.75f, boxDist);
                const float bermTarget = maxRimBerm * rim * std::clamp(compNorm, 0.40f, 1.0f);
                const float targetCompact = (isTrailingPass ? 0.34f : 0.24f) * rim;
                if (bermTarget > berm_[idx] + 0.002f) {
                    berm_[idx] = bermTarget;
                    cellChanged = true;
                }
                if (targetCompact > compaction_[idx] + 0.002f) {
                    compaction_[idx] = targetCompact;
                    cellChanged = true;
                }
            }
            if (cellChanged) {
                updateCellBytes(idx);
                markActiveCell(gx, gz);
                markDirtyCell(gx, gz);
            }
        }
    }
}

void SnowAccumulationSystem::carveSnowFurrowSegment(
    float startX,
    float startZ,
    float endX,
    float endZ,
    float widthM,
    float depthFraction,
    bool addSideBerms,
    bool isTrailingPass
) noexcept {
    if (depth_m_ <= 0.02f ||
        !std::isfinite(startX) || !std::isfinite(startZ) ||
        !std::isfinite(endX) || !std::isfinite(endZ) ||
        !std::isfinite(widthM) || !std::isfinite(depthFraction) ||
        widthM <= 0.0f || depthFraction <= 0.01f) {
        return;
    }

    const float segDx = endX - startX;
    const float segDz = endZ - startZ;
    const float segDist = std::hypot(segDx, segDz);
    if (segDist < 0.005f) {
        return;
    }

    const float dirX = segDx / segDist;
    const float dirZ = segDz / segDist;
    const float rX = -dirZ;
    const float rZ = dirX;

    const int res = static_cast<int>(config_.resolution);
    const float cellSize = config_.world_size_x / static_cast<float>(res);
    const float rutRadius = std::clamp(widthM * 1.15f, 0.36f, 0.56f);
    const float bermRadius = addSideBerms ? (rutRadius * 1.65f) : (rutRadius * 1.25f);
    const float maxStep = std::max(0.08f, 0.45f * cellSize);
    const int steps = std::min(32, std::max(1, static_cast<int>(std::ceil(segDist / maxStep))));
    const float invSteps = 1.0f / static_cast<float>(steps);

    const float dFrac = std::clamp(depthFraction, 0.0f, 1.0f);
    // Two-pass deepening: leading pass breaks fresh snow to <= 0.58; trailing pass over an
    // already-disturbed furrow deepens & compacts up toward the safe 0.88 ceiling (zero brown bleed).
    const float leadMaxClear = std::clamp((0.36f + 0.22f * dFrac) - 0.04f * wetness_, 0.30f, 0.58f);
    const float leadMaxCompact = std::clamp(0.46f + 0.16f * dFrac, 0.38f, 0.64f);
    const float leadSideBerm = std::min(config_.max_berm_m, std::min(0.08f, depth_m_ * 0.15f)) * dFrac;
    const float trailMaxClear = std::clamp((0.56f + 0.32f * dFrac) - 0.05f * wetness_, 0.48f, 0.88f);
    const float trailMaxCompact = std::clamp(0.72f + 0.22f * dFrac, 0.62f, 0.94f);
    const float trailSideBerm = std::min(config_.max_berm_m, std::min(0.13f, depth_m_ * 0.24f)) * dFrac;
    const int radCells = static_cast<int>(std::ceil(bermRadius / cellSize)) + 1;

    // Snapshot cells that were already disturbed BEFORE this segment call so overlapping
    // substeps inside the same call never self-upgrade fresh snow to trailing-pass depth.
    const int bboxMinX = std::max(0, static_cast<int>(std::floor((std::min(startX, endX) - config_.world_min_x) / cellSize)) - radCells);
    const int bboxMaxX = std::min(res - 1, static_cast<int>(std::ceil((std::max(startX, endX) - config_.world_min_x) / cellSize)) + radCells);
    const int bboxMinZ = std::max(0, static_cast<int>(std::floor((std::min(startZ, endZ) - config_.world_min_z) / cellSize)) - radCells);
    const int bboxMaxZ = std::min(res - 1, static_cast<int>(std::ceil((std::max(startZ, endZ) - config_.world_min_z) / cellSize)) + radCells);
    if (bboxMinX > bboxMaxX || bboxMinZ > bboxMaxZ) {
        return;
    }
    const int bboxW = bboxMaxX - bboxMinX + 1;
    const int bboxH = bboxMaxZ - bboxMinZ + 1;
    static thread_local std::vector<std::uint8_t> wasDisturbedScratch;
    if (isTrailingPass) {
        wasDisturbedScratch.assign(static_cast<std::size_t>(bboxW) * static_cast<std::size_t>(bboxH), 0u);
        for (int gz = bboxMinZ; gz <= bboxMaxZ; ++gz) {
            const std::size_t rowOff = static_cast<std::size_t>(gz) * static_cast<std::size_t>(res);
            const std::size_t sRowOff = static_cast<std::size_t>(gz - bboxMinZ) * static_cast<std::size_t>(bboxW);
            for (int gx = bboxMinX; gx <= bboxMaxX; ++gx) {
                if (cleared_[rowOff + static_cast<std::size_t>(gx)] > 0.06f) {
                    wasDisturbedScratch[sRowOff + static_cast<std::size_t>(gx - bboxMinX)] = 1u;
                }
            }
        }
    }

    for (int s = 1; s <= steps; ++s) {
        const float t = static_cast<float>(s) * invSteps;
        const float px = startX + segDx * t;
        const float pz = startZ + segDz * t;
        bool dummyIce = false;
        if (isOpenWaterCell(px, pz, ice_system_, dummyIce)) {
            continue;
        }
        const float cx = (px - config_.world_min_x) / cellSize;
        const float cz = (pz - config_.world_min_z) / cellSize;
        const int minX = std::max(bboxMinX, static_cast<int>(std::floor(cx)) - radCells);
        const int maxX = std::min(bboxMaxX, static_cast<int>(std::ceil(cx)) + radCells);
        const int minZ = std::max(bboxMinZ, static_cast<int>(std::floor(cz)) - radCells);
        const int maxZ = std::min(bboxMaxZ, static_cast<int>(std::ceil(cz)) + radCells);
        if (minX > maxX || minZ > maxZ) {
            continue;
        }
        for (int gz = minZ; gz <= maxZ; ++gz) {
            const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
            const float dz = cellZ - pz;
            for (int gx = minX; gx <= maxX; ++gx) {
                const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
                const float dx = cellX - px;
                const float dist = std::hypot(dx, dz);
                if (dist > bermRadius) {
                    continue;
                }
                const std::size_t idx =
                    static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                    static_cast<std::size_t>(gx);
                bool cellChanged = false;
                if (dist <= rutRadius) {
                    const bool alreadyDisturbed = isTrailingPass &&
                        (wasDisturbedScratch[static_cast<std::size_t>(gz - bboxMinZ) * static_cast<std::size_t>(bboxW) +
                                             static_cast<std::size_t>(gx - bboxMinX)] != 0u);
                    const bool useTrailCap = isTrailingPass && alreadyDisturbed;
                    const float cellMaxClear = useTrailCap ? trailMaxClear : leadMaxClear;
                    const float cellMaxCompact = useTrailCap ? trailMaxCompact : leadMaxCompact;
                    const float falloff = 1.0f - smoothstepf(rutRadius * 0.50f, rutRadius, dist);
                    const float targetClear = cellMaxClear * falloff;
                    const float targetCompact = cellMaxCompact * std::clamp(0.35f + 0.65f * falloff, 0.0f, 1.0f);
                    const float nextBerm = berm_[idx] * (1.0f - falloff * 0.94f);
                    if (targetClear > cleared_[idx] + 0.002f) {
                        cleared_[idx] = targetClear;
                        cellChanged = true;
                    }
                    if (targetCompact > compaction_[idx] + 0.002f) {
                        compaction_[idx] = targetCompact;
                        cellChanged = true;
                    }
                    if (berm_[idx] > nextBerm + 0.002f) {
                        berm_[idx] = nextBerm;
                        cellChanged = true;
                    }
                } else if (addSideBerms && depth_m_ > 0.05f && dist > 1.0e-4f) {
                    const float maxSideBerm = isTrailingPass ? trailSideBerm : leadSideBerm;
                    const float rim = 1.0f - smoothstepf(rutRadius, bermRadius, dist);
                    const float latWeight = std::abs((dx * rX + dz * rZ) / dist);
                    const float bermTarget = maxSideBerm * rim * std::max(0.20f, latWeight);
                    const float targetCompact = (isTrailingPass ? 0.34f : 0.22f) * rim;
                    if (bermTarget > berm_[idx] + 0.002f) {
                        berm_[idx] = bermTarget;
                        cellChanged = true;
                    }
                    if (targetCompact > compaction_[idx] + 0.002f) {
                        compaction_[idx] = targetCompact;
                        cellChanged = true;
                    }
                }
                if (cellChanged) {
                    updateCellBytes(idx);
                    markActiveCell(gx, gz);
                    markDirtyCell(gx, gz);
                }
            }
        }
    }
}

BumperPlowResult SnowAccumulationSystem::pushSnowBumper(
    float bumperWorldX,
    float bumperWorldZ,
    float travelDirX,
    float travelDirZ,
    float bumperHalfWidthM,
    float bumperBottomY,
    float travelSpeedMps,
    bool reverseMode,
    float dt,
    float maxPassCutM
) noexcept {
    BumperPlowResult resOut{};
    const float dirLen = std::hypot(travelDirX, travelDirZ);
    if (depth_m_ <= 0.004f || dirLen <= 1.0e-5f ||
        !std::isfinite(bumperWorldX) || !std::isfinite(bumperWorldZ) ||
        !std::isfinite(bumperHalfWidthM) || !std::isfinite(bumperBottomY) ||
        !std::isfinite(travelSpeedMps) || !std::isfinite(dt) || dt <= 0.0f) {
        return resOut;
    }

    bool dummyIce = false;
    if (isOpenWaterCell(bumperWorldX, bumperWorldZ, ice_system_, dummyIce)) {
        return resOut;
    }

    const float fwdX = travelDirX / dirLen;
    const float fwdZ = travelDirZ / dirLen;
    const float rightX = -fwdZ;
    const float rightZ = fwdX;

    // Select active bumper pile scalar (front vs rear), and detach opposite bumper pile once reversing away
    float& activePile = reverseMode ? rear_pile_m3_ : front_pile_m3_;
    float& oppositePile = reverseMode ? front_pile_m3_ : rear_pile_m3_;
    bool& hasLastActive = reverseMode ? has_last_rear_plow_ : has_last_front_plow_;
    std::array<float, 2>& lastActiveXZ = reverseMode ? last_rear_plow_xz_ : last_front_plow_xz_;

    float stepDistM = travelSpeedMps * dt;
    if (hasLastActive) {
        const float dxMove = bumperWorldX - lastActiveXZ[0];
        const float dzMove = bumperWorldZ - lastActiveXZ[1];
        const float dotFwd = dxMove * fwdX + dzMove * fwdZ;
        if (dotFwd < -0.12f) {
            // Bumper backed away from the mound it previously pushed — leave mound behind & detach pile
            activePile = 0.0f;
        }
        if (dotFwd > 0.0f) {
            stepDistM = std::max(stepDistM, dotFwd);
        }
    }
    if (last_plow_reverse_ != reverseMode) {
        // Switched travel direction: detach opposite end's pile cleanly so mounds aren't glued across reversals
        oppositePile = std::max(0.0f, oppositePile * 0.25f);
    }
    last_plow_reverse_ = reverseMode;
    lastActiveXZ = {bumperWorldX, bumperWorldZ};
    hasLastActive = true;

    const float halfW = std::clamp(bumperHalfWidthM, 0.35f, 2.00f);
    const float sideSpillWidth = 0.88f;
    const float aheadMax = 1.05f;
    const float backMin = -0.32f - std::min(stepDistM, 0.75f);

    const float cutFloorY = std::max(0.04f, bumperBottomY * 0.85f);
    // Respect per-pass cut limit so wheeled vehicles cannot tunnel through >1-2 m walls,
    // while tracked vehicles pass a larger maxPassCutM to keep deep snow from closing over the hull.
    const float effectiveMaxCut = std::max(0.05f, maxPassCutM);
    const float swathFloorY = std::max(cutFloorY, depth_m_ - effectiveMaxCut);
    const float targetClear = std::clamp(1.0f - swathFloorY / std::max(depth_m_, 0.01f), 0.0f, 0.90f);

    const int res = static_cast<int>(config_.resolution);
    const float cellSize = config_.world_size_x / static_cast<float>(res);
    const float cellArea = cellSize * cellSize;

    const float totalHalfU = halfW + sideSpillWidth + 0.15f;
    const float extX = totalHalfU * std::abs(rightX) + aheadMax * std::abs(fwdX) + 0.25f;
    const float extZ = totalHalfU * std::abs(rightZ) + aheadMax * std::abs(fwdZ) + 0.25f;
    const int minX = std::max(0, static_cast<int>(std::floor((bumperWorldX - extX - config_.world_min_x) / cellSize)));
    const int maxX = std::min(res - 1, static_cast<int>(std::ceil((bumperWorldX + extX - config_.world_min_x) / cellSize)));
    const int minZ = std::max(0, static_cast<int>(std::floor((bumperWorldZ - extZ - config_.world_min_z) / cellSize)));
    const int maxZ = std::min(res - 1, static_cast<int>(std::ceil((bumperWorldZ + extZ - config_.world_min_z) / cellSize)));
    if (minX > maxX || minZ > maxZ) {
        return resOut;
    }

    // Pass 1: Clear bumper swath & collect cut snow volume + any berm swept ahead by the blade
    float cutVolumeM3 = 0.0f;
    float maxLocalCuttingM = 0.0f;
    float maxExistingBermAhead = 0.0f;

    if (travelSpeedMps > 0.05f && stepDistM > 1.0e-4f) {
        for (int gz = minZ; gz <= maxZ; ++gz) {
            const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
            const float dz = cellZ - bumperWorldZ;
            for (int gx = minX; gx <= maxX; ++gx) {
                const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
                const float dx = cellX - bumperWorldX;
                const float u = dx * rightX + dz * rightZ;
                const float v = dx * fwdX + dz * fwdZ;
                const float absU = std::abs(u);

                if (absU <= halfW + 0.10f && v >= backMin && v <= 0.24f) {
                    bool cellIce = false;
                    if (isOpenWaterCell(cellX, cellZ, ice_system_, cellIce)) {
                        continue;
                    }
                    const std::size_t idx =
                        static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                        static_cast<std::size_t>(gx);
                    const float lateralFade = 1.0f - smoothstepf(halfW - 0.10f, halfW + 0.10f, absU);
                    const float swathClear = targetClear * lateralFade;
                    const float preLocalSnow = depth_m_ * (1.0f - cleared_[idx]) + berm_[idx] * config_.max_berm_m;
                    const float localCut = std::max(0.0f, preLocalSnow - cutFloorY);
                    maxLocalCuttingM = std::max(maxLocalCuttingM, localCut * lateralFade);

                    bool changed = false;
                    if (swathClear > cleared_[idx] + 0.002f) {
                        const float cutDelta = (swathClear - cleared_[idx]) * depth_m_;
                        cutVolumeM3 += cutDelta * cellArea;
                        cleared_[idx] = swathClear;
                        changed = true;
                    }
                    // Sweep existing loose berm at the bumper blade forward into activePile
                    if (berm_[idx] > 0.003f && lateralFade > 0.15f) {
                        const float sweptBerm = berm_[idx] * lateralFade;
                        cutVolumeM3 += sweptBerm * config_.max_berm_m * cellArea;
                        berm_[idx] = std::max(0.0f, berm_[idx] - sweptBerm);
                        changed = true;
                    }
                    const float targetComp = 0.58f * lateralFade;
                    if (targetComp > compaction_[idx] + 0.002f) {
                        compaction_[idx] = targetComp;
                        changed = true;
                    }
                    if (changed) {
                        updateCellBytes(idx);
                        markActiveCell(gx, gz);
                        markDirtyCell(gx, gz);
                    }
                }
            }
        }
    }

    // Grow pile from newly cut snow and spill overflow slowly around the bumper edges while moving
    if (cutVolumeM3 > 0.0f) {
        activePile = std::min(0.95f, activePile + cutVolumeM3 * (0.95f + 0.35f * wetness_));
    }
    if (travelSpeedMps > 0.06f && activePile > 0.0f) {
        const float spillRate = (0.32f + 0.55f * std::clamp(travelSpeedMps / 4.0f, 0.0f, 1.0f)) * dt;
        activePile = std::max(0.0f, activePile - activePile * std::min(0.85f, spillRate));
    }

    // Pass 2: Deposit the bow-wave berm ahead of the bumper and softly tapering side walls along trench edges
    if (activePile > 0.005f && travelSpeedMps > 0.05f) {
        const float bermDepthCapNorm = std::clamp(
            (depth_m_ * 0.78f) / std::max(config_.max_berm_m, 0.10f),
            0.14f,
            0.82f
        );
        const float aheadStrength = std::clamp(activePile / 0.62f, 0.0f, 1.0f) * bermDepthCapNorm;
        const float sideStrength = std::clamp(activePile / 0.68f, 0.0f, 0.85f) * bermDepthCapNorm;
        for (int gz = minZ; gz <= maxZ; ++gz) {
            const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
            const float dz = cellZ - bumperWorldZ;
            for (int gx = minX; gx <= maxX; ++gx) {
                const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
                const float dx = cellX - bumperWorldX;
                const float u = dx * rightX + dz * rightZ;
                const float v = dx * fwdX + dz * fwdZ;
                const float absU = std::abs(u);

                bool cellIce = false;
                if (isOpenWaterCell(cellX, cellZ, ice_system_, cellIce)) {
                    continue;
                }
                const std::size_t idx =
                    static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                    static_cast<std::size_t>(gx);

                const float organicVar = 0.85f + 0.30f * valueNoise2Df(cellX * 0.85f, cellZ * 0.85f);
                float targetBerm = 0.0f;
                // Ahead bow wave (v in +0.28..+1.05 m, soft rounded profile across bumper width)
                if (v >= 0.28f && v <= aheadMax && absU <= halfW + 0.24f) {
                    const float vBell = smoothstepf(0.28f, 0.52f, v) * (1.0f - smoothstepf(0.58f, aheadMax, v));
                    const float uBell = 1.0f - smoothstepf(halfW - 0.14f, halfW + 0.24f, absU);
                    targetBerm = std::max(targetBerm, aheadStrength * vBell * uBell * organicVar);
                }
                // Lateral trench side walls strictly outside wheel tracks (|u| >= halfW + 0.16 m),
                // tapering gently outward into untouched snow.
                if (absU >= halfW + 0.16f && absU <= halfW + sideSpillWidth && v >= -0.30f && v <= 0.70f) {
                    const float uWall = smoothstepf(halfW + 0.16f, halfW + 0.38f, absU) *
                                        (1.0f - smoothstepf(halfW + 0.44f, halfW + sideSpillWidth, absU));
                    const float vWall = smoothstepf(-0.30f, -0.02f, v) * (1.0f - smoothstepf(0.32f, 0.70f, v));
                    targetBerm = std::max(targetBerm, sideStrength * uWall * vWall * 0.82f * organicVar);
                }

                // Soft saturation cap so overlapping passes round off smoothly rather than building sharp walls
                const float clampedTarget = std::min(bermDepthCapNorm, targetBerm);
                if (clampedTarget > berm_[idx] + 0.002f) {
                    berm_[idx] = clampedTarget;
                    compaction_[idx] = std::max(compaction_[idx], berm_[idx] * 0.45f);
                    updateCellBytes(idx);
                    markActiveCell(gx, gz);
                    markDirtyCell(gx, gz);
                }
                if (v >= 0.24f && v <= aheadMax && absU <= halfW) {
                    maxExistingBermAhead = std::max(maxExistingBermAhead, berm_[idx] * config_.max_berm_m);
                }
            }
        }

        // Pass 3: Local angle-of-repose slumping & neighbor relaxation strictly inside the touched bounding box
        // (eliminates single-texel sawtooth spikes & checkerboard artifacts on diagonal/curved passes).
        const int rMinX = std::max(0, minX - 2);
        const int rMaxX = std::min(res - 1, maxX + 2);
        const int rMinZ = std::max(0, minZ - 2);
        const int rMaxZ = std::min(res - 1, maxZ + 2);
        const int rw = rMaxX - rMinX + 1;
        const int rh = rMaxZ - rMinZ + 1;
        if (rw >= 3 && rh >= 3) {
            berm_relax_scratch_.resize(static_cast<std::size_t>(rw) * static_cast<std::size_t>(rh));
            const float maxStepNorm = std::clamp(
                (config_.max_repose_slope * cellSize) / std::max(config_.max_berm_m, 0.10f),
                0.08f,
                0.40f
            );

            for (int pass = 0; pass < 2; ++pass) {
                for (int lz = 0; lz < rh; ++lz) {
                    const int gz = rMinZ + lz;
                    for (int lx = 0; lx < rw; ++lx) {
                        const int gx = rMinX + lx;
                        const std::size_t gIdx =
                            static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                            static_cast<std::size_t>(gx);
                        const float c = berm_[gIdx];
                        if (cleared_[gIdx] > 0.55f) {
                            // Keep tire tracks cleanly recessed & low-berm
                            berm_relax_scratch_[static_cast<std::size_t>(lz) * rw + lx] =
                                c * std::max(0.0f, 1.0f - (cleared_[gIdx] - 0.55f) * 2.5f);
                            continue;
                        }
                        float cardSum = 0.0f;
                        int cardCount = 0;
                        float diagSum = 0.0f;
                        int diagCount = 0;
                        float minCard = c;
                        for (int oz = -1; oz <= 1; ++oz) {
                            const int nz = std::clamp(gz + oz, 0, res - 1);
                            for (int ox = -1; ox <= 1; ++ox) {
                                if (ox == 0 && oz == 0) continue;
                                const int nx = std::clamp(gx + ox, 0, res - 1);
                                const std::size_t nIdx =
                                    static_cast<std::size_t>(nz) * static_cast<std::size_t>(res) +
                                    static_cast<std::size_t>(nx);
                                const float nb = berm_[nIdx];
                                if (ox == 0 || oz == 0) {
                                    cardSum += nb;
                                    ++cardCount;
                                    minCard = std::min(minCard, nb);
                                } else {
                                    diagSum += nb;
                                    ++diagCount;
                                }
                            }
                        }
                        const float avgCard = (cardCount > 0) ? (cardSum / static_cast<float>(cardCount)) : c;
                        const float avgDiag = (diagCount > 0) ? (diagSum / static_cast<float>(diagCount)) : c;
                        float relaxed = c;
                        if (c > 0.002f || avgCard > 0.015f) {
                            relaxed = 0.50f * c + 0.34f * avgCard + 0.16f * avgDiag;
                            relaxed = std::min(relaxed, minCard + maxStepNorm);
                        }
                        berm_relax_scratch_[static_cast<std::size_t>(lz) * rw + lx] = std::clamp(relaxed, 0.0f, bermDepthCapNorm);
                    }
                }
                for (int lz = 0; lz < rh; ++lz) {
                    const int gz = rMinZ + lz;
                    for (int lx = 0; lx < rw; ++lx) {
                        const int gx = rMinX + lx;
                        const std::size_t gIdx =
                            static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                            static_cast<std::size_t>(gx);
                        const float nextB = berm_relax_scratch_[static_cast<std::size_t>(lz) * rw + lx];
                        if (std::abs(nextB - berm_[gIdx]) > 0.0015f) {
                            berm_[gIdx] = nextB;
                            updateCellBytes(gIdx);
                            markActiveCell(gx, gz);
                            markDirtyCell(gx, gz);
                        }
                    }
                }
            }
        }
    }

    resOut.cleared_depth_m = std::max(0.0f, depth_m_ - cutFloorY);
    resOut.pushed_berm_m = maxExistingBermAhead;
    resOut.pile_volume_m3 = activePile;
    resOut.cutting_depth_m = maxLocalCuttingM;
    resOut.actively_plowing = (activePile > 0.015f || maxLocalCuttingM > 0.02f) && (travelSpeedMps > 0.06f);
    return resOut;
}

BumperPlowResult SnowAccumulationSystem::sweepPivotHullSnow(
    float centerWorldX,
    float centerWorldZ,
    float fwdX,
    float fwdZ,
    float halfWidthM,
    float halfLengthM,
    float underbodyClearanceM,
    float chassisVelX,
    float chassisVelZ,
    float yawRateRadS,
    float dt
) noexcept {
    BumperPlowResult resOut{};
    const float dirLen = std::hypot(fwdX, fwdZ);
    const float absYaw = std::abs(yawRateRadS);
    if (depth_m_ <= 0.004f || dirLen <= 1.0e-5f || absYaw <= 0.04f ||
        !std::isfinite(centerWorldX) || !std::isfinite(centerWorldZ) ||
        !std::isfinite(halfWidthM) || !std::isfinite(halfLengthM) ||
        !std::isfinite(underbodyClearanceM) || !std::isfinite(dt) || dt <= 0.0f ||
        halfWidthM <= 0.0f || halfLengthM <= 0.0f) {
        return resOut;
    }

    const float halfW = std::clamp(halfWidthM, 0.35f, 2.50f);
    const float halfL = std::clamp(halfLengthM, 0.50f, 5.00f);
    const float sweepRadiusM = std::hypot(halfW, halfL);
    const float chassisSpeed = std::hypot(chassisVelX, chassisVelZ);
    const float maxCornerSpeed = chassisSpeed + absYaw * sweepRadiusM;
    if (maxCornerSpeed <= 0.08f) {
        return resOut;
    }

    const float cutFloorY = std::max(0.04f, underbodyClearanceM * 0.78f);
    if (depth_m_ <= cutFloorY + 0.005f) {
        return resOut;
    }

    const float fX = fwdX / dirLen;
    const float fZ = fwdZ / dirLen;
    const float rX = -fZ;
    const float rZ = fX;

    const float sideBermWidth = 0.92f;
    const float outerMaxR = sweepRadiusM + sideBermWidth;
    const int res = static_cast<int>(config_.resolution);
    const float cellSize = config_.world_size_x / static_cast<float>(res);
    const float cellArea = cellSize * cellSize;

    const int minX = std::max(0, static_cast<int>(std::floor((centerWorldX - outerMaxR - cellSize - config_.world_min_x) / cellSize)));
    const int maxX = std::min(res - 1, static_cast<int>(std::ceil((centerWorldX + outerMaxR + cellSize - config_.world_min_x) / cellSize)));
    const int minZ = std::max(0, static_cast<int>(std::floor((centerWorldZ - outerMaxR - cellSize - config_.world_min_z) / cellSize)));
    const int maxZ = std::min(res - 1, static_cast<int>(std::ceil((centerWorldZ + outerMaxR + cellSize - config_.world_min_z) / cellSize)));
    if (minX > maxX || minZ > maxZ) {
        return resOut;
    }

    const float targetClearBase = std::clamp(1.0f - cutFloorY / std::max(depth_m_, 0.01f), 0.0f, 0.92f);
    const float clearHalfW = halfW + 0.05f;
    const float clearHalfL = halfL + 0.05f;

    float cutVolumeM3 = 0.0f;
    float maxLocalCuttingM = 0.0f;
    float maxBermAhead = 0.0f;

    // Pass 1: Clear the rotating hull OBB (front bow, rear stern, sides, and all 4 corners).
    for (int gz = minZ; gz <= maxZ; ++gz) {
        const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
        const float dz = cellZ - centerWorldZ;
        for (int gx = minX; gx <= maxX; ++gx) {
            const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
            const float dx = cellX - centerWorldX;
            const float u = dx * rX + dz * rZ;
            const float v = dx * fX + dz * fZ;
            const float absU = std::abs(u);
            const float absV = std::abs(v);
            if (absU > clearHalfW || absV > clearHalfL) {
                continue;
            }
            bool cellIce = false;
            if (isOpenWaterCell(cellX, cellZ, ice_system_, cellIce)) {
                continue;
            }

            // World-space corner/point velocity: v = v_chassis + omega x r (omega = (0, yawRateRadS, 0)).
            const float vpX = chassisVelX + yawRateRadS * dz;
            const float vpZ = chassisVelZ - yawRateRadS * dx;
            const float ptSpeed = std::hypot(vpX, vpZ);
            if (ptSpeed <= 0.04f) {
                continue;
            }

            const float latFade = 1.0f - smoothstepf(halfW - 0.14f, clearHalfW, absU);
            const float lonFade = 1.0f - smoothstepf(halfL - 0.14f, clearHalfL, absV);
            const float hullBlend = latFade * lonFade;
            if (hullBlend <= 0.002f) {
                continue;
            }

            const std::size_t idx =
                static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                static_cast<std::size_t>(gx);
            const float preLocalSnow = depth_m_ * (1.0f - cleared_[idx]) + berm_[idx] * config_.max_berm_m;
            const float localCut = std::max(0.0f, preLocalSnow - cutFloorY);
            maxLocalCuttingM = std::max(maxLocalCuttingM, localCut * hullBlend);

            bool changed = false;
            const float swathClear = targetClearBase * hullBlend;
            if (swathClear > cleared_[idx] + 0.002f) {
                cutVolumeM3 += (swathClear - cleared_[idx]) * depth_m_ * cellArea;
                cleared_[idx] = swathClear;
                changed = true;
            }
            if (berm_[idx] > 0.003f && hullBlend > 0.15f) {
                const float sweptBerm = berm_[idx] * hullBlend;
                cutVolumeM3 += sweptBerm * config_.max_berm_m * cellArea;
                berm_[idx] = std::max(0.0f, berm_[idx] - sweptBerm);
                changed = true;
            }
            const float targetComp = 0.56f * hullBlend;
            if (targetComp > compaction_[idx] + 0.002f) {
                compaction_[idx] = targetComp;
                changed = true;
            }
            if (changed) {
                updateCellBytes(idx);
                markActiveCell(gx, gz);
                markDirtyCell(gx, gz);
            }
        }
    }

    // Pass 2: Deposit displaced snow outward along the leading bow/stern sides and the outer corner sweep ring.
    const float bermDepthCapNorm = std::clamp(
        (depth_m_ * 0.78f) / std::max(config_.max_berm_m, 0.10f),
        0.14f,
        0.82f
    );
    const float pivotStrength = std::clamp(
        (maxLocalCuttingM / std::max(depth_m_, 0.10f)) * 0.85f + cutVolumeM3 * 1.15f,
        0.0f,
        1.0f
    ) * bermDepthCapNorm;

    if (pivotStrength > 0.01f) {
        const float cornerDist = std::hypot(clearHalfW, clearHalfL);
        bool depositedAnyBerm = false;
        for (int gz = minZ; gz <= maxZ; ++gz) {
            const float cellZ = config_.world_min_z + (static_cast<float>(gz) + 0.5f) * cellSize;
            const float dz = cellZ - centerWorldZ;
            for (int gx = minX; gx <= maxX; ++gx) {
                const float cellX = config_.world_min_x + (static_cast<float>(gx) + 0.5f) * cellSize;
                const float dx = cellX - centerWorldX;
                const float r = std::hypot(dx, dz);
                if (r < halfW * 0.85f || r > outerMaxR) {
                    continue;
                }
                bool cellIce = false;
                if (isOpenWaterCell(cellX, cellZ, ice_system_, cellIce)) {
                    continue;
                }

                const float u = dx * rX + dz * rZ;
                const float v = dx * fX + dz * fZ;
                const float absU = std::abs(u);
                const float absV = std::abs(v);
                // Skip cells strictly inside the rotating hull footprint
                if (absU <= clearHalfW - 0.04f && absV <= clearHalfL - 0.04f) {
                    continue;
                }

                const float vpX = chassisVelX + yawRateRadS * dz;
                const float vpZ = chassisVelZ - yawRateRadS * dx;
                const float ptSpeed = std::hypot(vpX, vpZ);
                if (ptSpeed <= 0.08f) {
                    continue;
                }

                const float organicVar = 0.85f + 0.30f * valueNoise2Df(cellX * 0.85f, cellZ * 0.85f);
                float targetBerm = 0.0f;

                // A. Tangential snow wave pushed outward off the leading sides of the front bow and rear stern
                const float sideSign = (u >= 0.0f) ? 1.0f : -1.0f;
                const float sideVelOut = (vpX * rX + vpZ * rZ) * sideSign;
                if (sideVelOut > 0.05f && absU >= halfW + 0.06f && absU <= halfW + sideBermWidth && absV <= halfL + 0.42f) {
                    const float uWall = smoothstepf(halfW + 0.06f, halfW + 0.28f, absU) *
                                        (1.0f - smoothstepf(halfW + 0.42f, halfW + sideBermWidth, absU));
                    const float vEndBias = smoothstepf(halfL * 0.35f, halfL * 0.90f, absV) *
                                           (1.0f - smoothstepf(halfL + 0.14f, halfL + 0.42f, absV));
                    targetBerm = std::max(targetBerm, pivotStrength * uWall * vEndBias * 0.88f * organicVar);
                }

                // B. Rounded outer perimeter berm right outside the swept corner circle (r = hypot(clearHalfW, clearHalfL))
                if (r >= cornerDist - 0.02f && r <= outerMaxR) {
                    const float ringBell = smoothstepf(cornerDist - 0.02f, cornerDist + 0.22f, r) *
                                           (1.0f - smoothstepf(cornerDist + 0.34f, outerMaxR, r));
                    // Weight highest right beside the swept front/rear corners currently carving the outer rim
                    const float dFrontL = std::hypot(u + halfW, v - halfL);
                    const float dFrontR = std::hypot(u - halfW, v - halfL);
                    const float dRearL  = std::hypot(u + halfW, v + halfL);
                    const float dRearR  = std::hypot(u - halfW, v + halfL);
                    const float minCornerD = std::min(std::min(dFrontL, dFrontR), std::min(dRearL, dRearR));
                    const float cornerProx = 1.0f - smoothstepf(0.15f, 1.35f, minCornerD);
                    targetBerm = std::max(targetBerm, pivotStrength * ringBell * cornerProx * organicVar);
                }

                if (targetBerm > 0.002f) {
                    const std::size_t idx =
                        static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                        static_cast<std::size_t>(gx);
                    const float clampedTarget = std::min(bermDepthCapNorm, targetBerm);
                    if (clampedTarget > berm_[idx] + 0.002f) {
                        berm_[idx] = clampedTarget;
                        compaction_[idx] = std::max(compaction_[idx], berm_[idx] * 0.45f);
                        updateCellBytes(idx);
                        markActiveCell(gx, gz);
                        markDirtyCell(gx, gz);
                        depositedAnyBerm = true;
                    }
                    maxBermAhead = std::max(maxBermAhead, berm_[idx] * config_.max_berm_m);
                }
            }
        }

        // Pass 3: Local angle-of-repose slumping only when new snow was moved/deposited
        // (avoids diffusing an already-formed circular berm away during prolonged spinning).
        if (depositedAnyBerm || cutVolumeM3 > 0.002f) {
            const int rMinX = std::max(0, minX - 1);
            const int rMaxX = std::min(res - 1, maxX + 1);
            const int rMinZ = std::max(0, minZ - 1);
            const int rMaxZ = std::min(res - 1, maxZ + 1);
            const int rw = rMaxX - rMinX + 1;
            const int rh = rMaxZ - rMinZ + 1;
            if (rw >= 3 && rh >= 3) {
                berm_relax_scratch_.resize(static_cast<std::size_t>(rw) * static_cast<std::size_t>(rh));
                const float maxStepNorm = std::clamp(
                    (config_.max_repose_slope * cellSize) / std::max(config_.max_berm_m, 0.10f),
                    0.08f,
                    0.40f
                );
                for (int lz = 0; lz < rh; ++lz) {
                    const int gz = rMinZ + lz;
                    for (int lx = 0; lx < rw; ++lx) {
                        const int gx = rMinX + lx;
                        const std::size_t gIdx =
                            static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                            static_cast<std::size_t>(gx);
                        const float c = berm_[gIdx];
                        if (cleared_[gIdx] > 0.55f) {
                            berm_relax_scratch_[static_cast<std::size_t>(lz) * rw + lx] =
                                c * std::max(0.0f, 1.0f - (cleared_[gIdx] - 0.55f) * 2.5f);
                            continue;
                        }
                        float cardSum = 0.0f;
                        int cardCount = 0;
                        float diagSum = 0.0f;
                        int diagCount = 0;
                        float minCard = c;
                        for (int oz = -1; oz <= 1; ++oz) {
                            const int nz = std::clamp(gz + oz, 0, res - 1);
                            for (int ox = -1; ox <= 1; ++ox) {
                                if (ox == 0 && oz == 0) continue;
                                const int nx = std::clamp(gx + ox, 0, res - 1);
                                const std::size_t nIdx =
                                    static_cast<std::size_t>(nz) * static_cast<std::size_t>(res) +
                                    static_cast<std::size_t>(nx);
                                const float nb = berm_[nIdx];
                                if (ox == 0 || oz == 0) {
                                    cardSum += nb;
                                    ++cardCount;
                                    minCard = std::min(minCard, nb);
                                } else {
                                    diagSum += nb;
                                    ++diagCount;
                                }
                            }
                        }
                        const float avgCard = (cardCount > 0) ? (cardSum / static_cast<float>(cardCount)) : c;
                        const float avgDiag = (diagCount > 0) ? (diagSum / static_cast<float>(diagCount)) : c;
                        float relaxed = c;
                        if (c > 0.002f || avgCard > 0.015f) {
                            relaxed = 0.88f * c + 0.08f * avgCard + 0.04f * avgDiag;
                            relaxed = std::min(relaxed, minCard + maxStepNorm);
                        }
                        berm_relax_scratch_[static_cast<std::size_t>(lz) * rw + lx] = std::clamp(relaxed, 0.0f, bermDepthCapNorm);
                    }
                }
                for (int lz = 0; lz < rh; ++lz) {
                    const int gz = rMinZ + lz;
                    for (int lx = 0; lx < rw; ++lx) {
                        const int gx = rMinX + lx;
                        const std::size_t gIdx =
                            static_cast<std::size_t>(gz) * static_cast<std::size_t>(res) +
                            static_cast<std::size_t>(gx);
                        const float nextB = berm_relax_scratch_[static_cast<std::size_t>(lz) * rw + lx];
                        if (std::abs(nextB - berm_[gIdx]) > 0.0015f) {
                            berm_[gIdx] = nextB;
                            updateCellBytes(gIdx);
                            markActiveCell(gx, gz);
                            markDirtyCell(gx, gz);
                        }
                    }
                }
            }
        }
    }

    resOut.cleared_depth_m = std::max(0.0f, depth_m_ - cutFloorY);
    resOut.pushed_berm_m = maxBermAhead;
    resOut.pile_volume_m3 = std::min(0.95f, cutVolumeM3 * 1.4f);
    resOut.cutting_depth_m = maxLocalCuttingM;
    resOut.actively_plowing = (maxLocalCuttingM > 0.02f || cutVolumeM3 > 0.005f);
    return resOut;
}

void SnowAccumulationSystem::updateDiagnostics(
    const std::array<SnowSample, 4>& wheelSamples,
    const std::array<bool, 4>& wheelHasContact,
    float airTemperatureC,
    bool activelyPlowing,
    bool underbodyStuck,
    float activePileM3
) noexcept {
    diagnostics_.snow_depth_m = depth_m_;
    diagnostics_.temp_cap_m = temp_cap_m_;
    diagnostics_.accum_cap_m = equilibrium_cap_m_;
    if (activePileM3 >= 0.0f) {
        diagnostics_.bumper_pile_m3 = activePileM3;
    } else {
        diagnostics_.bumper_pile_m3 = last_plow_reverse_ ? rear_pile_m3_ : front_pile_m3_;
    }
    diagnostics_.actively_plowing = activelyPlowing;
    diagnostics_.underbody_stuck = underbodyStuck;
    diagnostics_.snow_wetness = wetness_;

    float depthSum = 0.0f;
    float compactSum = 0.0f;
    std::uint32_t snowWheels = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        if (wheelHasContact[i] && wheelSamples[i].effective_depth_m > 0.004f) {
            depthSum += wheelSamples[i].effective_depth_m;
            compactSum += wheelSamples[i].compacted_ratio;
            ++snowWheels;
        }
    }
    diagnostics_.under_wheel_count = snowWheels;
    diagnostics_.snow_under_vehicle_m = (snowWheels > 0) ? (depthSum / static_cast<float>(snowWheels)) : 0.0f;
    diagnostics_.under_wheel_compacted = (snowWheels > 0) ? (compactSum / static_cast<float>(snowWheels)) : 0.0f;

    if (depth_m_ <= 1.0e-4f) {
        diagnostics_.state = SnowSurfaceState::Clear;
    } else if (airTemperatureC > 0.0f) {
        diagnostics_.state = SnowSurfaceState::Melting;
    } else if (wetness_ >= 0.35f) {
        diagnostics_.state = SnowSurfaceState::Wet;
    } else {
        diagnostics_.state = SnowSurfaceState::Dry;
    }
}

const SnowAccumulationConfig& SnowAccumulationSystem::config() const noexcept {
    return config_;
}

const SnowDiagnostics& SnowAccumulationSystem::diagnostics() const noexcept {
    return diagnostics_;
}

float SnowAccumulationSystem::depthMeters() const noexcept {
    return depth_m_;
}

float SnowAccumulationSystem::tempCapMeters() const noexcept {
    return temp_cap_m_;
}

float SnowAccumulationSystem::equilibriumCapMeters() const noexcept {
    return equilibrium_cap_m_;
}

float SnowAccumulationSystem::bumperPileCubicMeters() const noexcept {
    return last_plow_reverse_ ? rear_pile_m3_ : front_pile_m3_;
}

float SnowAccumulationSystem::wetness() const noexcept {
    return wetness_;
}

float SnowAccumulationSystem::lastStepFreshSnowMeters() const noexcept {
    return last_fresh_snow_m_;
}

float SnowAccumulationSystem::lastStepAppliedSnowDeltaMeters() const noexcept {
    return last_applied_snow_delta_m_;
}

const std::vector<std::uint8_t>& SnowAccumulationSystem::gpuBytes() const noexcept {
    return gpu_bytes_;
}

bool SnowAccumulationSystem::gpuDirty() const noexcept {
    return gpu_dirty_;
}

SnowDirtyRect SnowAccumulationSystem::gpuDirtyRect() const noexcept {
    if (dirty_max_x_ < dirty_min_x_ || dirty_max_z_ < dirty_min_z_) {
        return {};
    }
    return SnowDirtyRect{
        static_cast<std::uint32_t>(dirty_min_x_),
        static_cast<std::uint32_t>(dirty_min_z_),
        static_cast<std::uint32_t>(dirty_max_x_ - dirty_min_x_ + 1),
        static_cast<std::uint32_t>(dirty_max_z_ - dirty_min_z_ + 1)
    };
}

void SnowAccumulationSystem::copyGpuDirtyRectBytes(std::vector<std::uint8_t>& outScratch) const noexcept {
    const SnowDirtyRect r = gpuDirtyRect();
    if (r.empty()) {
        outScratch.clear();
        return;
    }
    const std::size_t rowBytes = static_cast<std::size_t>(r.width) * 4u;
    const std::size_t totalBytes = rowBytes * static_cast<std::size_t>(r.height);
    outScratch.resize(totalBytes);
    const std::size_t stride = static_cast<std::size_t>(config_.resolution) * 4u;
    for (std::uint32_t row = 0; row < r.height; ++row) {
        const std::size_t srcOff =
            static_cast<std::size_t>(r.z + row) * stride + static_cast<std::size_t>(r.x) * 4u;
        std::memcpy(outScratch.data() + static_cast<std::size_t>(row) * rowBytes,
                    gpu_bytes_.data() + srcOff,
                    rowBytes);
    }
}

void SnowAccumulationSystem::clearGpuDirty() noexcept {
    dirty_min_x_ = 0;
    dirty_min_z_ = 0;
    dirty_max_x_ = -1;
    dirty_max_z_ = -1;
    gpu_dirty_ = false;
}

void stepVehicleFrontSnow(
    VehicleFrontSnowState& state,
    float effectiveDepthAtFrontM,
    float bumperBottomYM,
    float wetness,
    float speedMps,
    bool forwardPlowing,
    float cuttingDepthM,
    float pileM3,
    float airTempC,
    float rainFallRate,
    float globalSnowDepthM,
    float dt
) noexcept {
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    const float clampedDt = std::min(dt, 0.10f);
    const float wet = std::clamp(std::isfinite(wetness) ? wetness : 0.0f, 0.0f, 1.0f);
    const float speed = std::max(0.0f, std::isfinite(speedMps) ? speedMps : 0.0f);
    const float depthFront = std::max(0.0f, std::isfinite(effectiveDepthAtFrontM) ? effectiveDepthAtFrontM : 0.0f);
    const float bumperY = std::clamp(std::isfinite(bumperBottomYM) ? bumperBottomYM : 0.36f, 0.18f, 0.70f);
    const float cut = std::max(0.0f, std::isfinite(cuttingDepthM) ? cuttingDepthM : 0.0f);
    const float pile = std::max(0.0f, std::isfinite(pileM3) ? pileM3 : 0.0f);
    const float rain = std::max(0.0f, std::isfinite(rainFallRate) ? rainFallRate : 0.0f);
    const float globDepth = std::max(0.0f, std::isfinite(globalSnowDepthM) ? globalSnowDepthM : 0.0f);

    // 1. Bottom-up grille & bumper packing (both active plowing and deep snow immersion)
    const float immersionDepth = std::max(0.0f, depthFront - (bumperY - 0.05f));
    const float wetStickMult = 0.85f + 0.40f * wet;
    const float immersionTarget = std::clamp(immersionDepth / 0.42f * wetStickMult, 0.0f, 0.94f);
    const float plowPackRate = forwardPlowing
        ? ((0.75f * cut + 0.95f * pile + 0.25f * std::clamp(speed / 3.0f, 0.0f, 1.0f)) * (1.25f + 0.55f * wet))
        : 0.0f;
    if (plowPackRate > 0.0f) {
        const float plowTarget = std::clamp(0.45f + 1.35f * cut + 0.85f * pile, 0.0f, 0.99f);
        if (state.grille_snow_pack < plowTarget) {
            state.grille_snow_pack = std::min(plowTarget, state.grille_snow_pack + plowPackRate * clampedDt);
        }
    }
    if (immersionTarget > state.grille_snow_pack && speed < 3.0f) {
        state.grille_snow_pack = std::min(immersionTarget, state.grille_snow_pack + 0.65f * clampedDt);
    }

    // 2. Hood & wing bow wave spills over top of packed grille / front bumper lip and advances rearward
    const bool overGrilleSpill = (state.grille_snow_pack > 0.16f) && (forwardPlowing || depthFront > bumperY + 0.10f);
    if (overGrilleSpill) {
        const float grilleGate = std::clamp((state.grille_snow_pack - 0.12f) / 0.40f, 0.15f, 1.0f);
        const float speedSpill = 0.40f + 0.60f * std::clamp(speed / 3.5f, 0.0f, 1.0f);
        const float bowDepthFactor = std::clamp((depthFront - (bumperY - 0.02f)) / 0.34f + cut * 1.45f + pile * 1.15f, 0.0f, 1.40f);
        const float dryReach = 1.0f - 0.22f * wet; // dry powder creeps slightly further rearward across hood
        const float hoodTarget = std::clamp(bowDepthFactor * grilleGate * (0.72f + 0.28f * speedSpill) * dryReach, 0.0f, 0.98f);
        const float hoodRate = (0.45f + 0.90f * bowDepthFactor * speedSpill) * grilleGate * clampedDt;
        if (state.hood_snow_wave < hoodTarget) {
            state.hood_snow_wave = std::min(hoodTarget, state.hood_snow_wave + hoodRate);
        }
    }

    // 3. Lower windshield cowl & leading roof edge powder dusting during sustained dry-snow plowing
    const float dryPowder = 1.0f - 0.72f * wet;
    if (forwardPlowing && dryPowder > 0.15f && (cut > 0.03f || pile > 0.04f) && speed > 0.65f) {
        const float sprayIntensity = std::clamp((speed - 0.4f) / 4.2f, 0.0f, 1.0f) *
            std::clamp(cut * 2.2f + pile * 1.4f, 0.0f, 1.0f) * dryPowder;
        const float wsTarget = std::clamp(0.25f + 0.72f * sprayIntensity, 0.0f, 0.95f);
        if (state.windshield_snow_dust < wsTarget) {
            state.windshield_snow_dust = std::min(wsTarget, state.windshield_snow_dust + (0.42f * sprayIntensity + 0.08f) * clampedDt);
        }
    }

    // 4. Aerodynamic shedding at higher cruising speeds when not actively plowing deep snow (never snaps on stop!)
    if (!forwardPlowing && speed > 4.5f && globDepth <= 0.04f) {
        const float airClear = 0.14f * (speed - 3.8f) * clampedDt;
        const float wetHold = 1.0f - 0.62f * wet; // wet slush crust resists light airflow longer
        state.grille_snow_pack = std::max(0.0f, state.grille_snow_pack - airClear * wetHold * 0.75f);
        state.hood_snow_wave = std::max(0.0f, state.hood_snow_wave - airClear * wetHold * 0.95f);
        state.windshield_snow_dust = std::max(0.0f, state.windshield_snow_dust - airClear * 1.35f);
    }

    // 5. Progressive melting above 0 C or in rain
    if (airTempC > 0.0f || rain > 1.0e-4f) {
        const float tempMelt = std::max(0.0f, airTempC) * 0.032f +
            ((airTempC > 0.0f && globDepth <= 0.001f) ? 0.045f : 0.0f);
        const float rainMult = 1.0f + 1.8f * rain;
        const float meltStep = (tempMelt + 0.06f * rain) * rainMult * clampedDt;
        state.grille_snow_pack = std::max(0.0f, state.grille_snow_pack - meltStep * (1.0f - 0.25f * wet));
        state.hood_snow_wave = std::max(0.0f, state.hood_snow_wave - meltStep);
        state.windshield_snow_dust = std::max(0.0f, state.windshield_snow_dust - meltStep * 1.25f);
    }
    if (globDepth <= 0.001f && airTempC > 0.0f) {
        if (state.grille_snow_pack <= 0.001f) state.grille_snow_pack = 0.0f;
        if (state.hood_snow_wave <= 0.001f) state.hood_snow_wave = 0.0f;
        if (state.windshield_snow_dust <= 0.001f) state.windshield_snow_dust = 0.0f;
    }
}

} // namespace offroad::world
