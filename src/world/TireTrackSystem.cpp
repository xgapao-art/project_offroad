#include "world/TireTrackSystem.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::world {
namespace {

float dot3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

float length3(const std::array<float, 3>& v) noexcept {
    return std::sqrt(dot3(v, v));
}

std::array<float, 3> normalizeOr(const std::array<float, 3>& v,
                                 const std::array<float, 3>& fallback) noexcept {
    const float len = length3(v);
    if (len <= 1.0e-5f || !std::isfinite(len)) {
        return fallback;
    }
    const float inv = 1.0f / len;
    return {v[0] * inv, v[1] * inv, v[2] * inv};
}

float clamp01(float v) noexcept {
    return std::clamp(v, 0.0f, 1.0f);
}

} // namespace

TireTrackSystem::TireTrackSystem(TireTrackConfig config)
    : config_(config),
      rut_depth_grid_(static_cast<std::size_t>(kRutGridResolution) * static_cast<std::size_t>(kRutGridResolution), 0u) {}

void TireTrackSystem::stampRutSegment(
    const std::array<float, 3>& startPos,
    const std::array<float, 3>& endPos,
    float widthM,
    float depthM
) noexcept {
    if (rut_depth_grid_.empty() || depthM <= 1.0e-4f || !std::isfinite(depthM)) {
        return;
    }
    const float clampedDepth = std::clamp(depthM, 0.0f, kRutGridMaxDepthM);
    const float halfW = std::max(0.10f, widthM * 0.58f);
    const float cellSize = kRutGridSizeM / static_cast<float>(kRutGridResolution);
    const float invCell = 1.0f / cellSize;

    const float minX = std::min(startPos[0], endPos[0]) - halfW;
    const float maxX = std::max(startPos[0], endPos[0]) + halfW;
    const float minZ = std::min(startPos[2], endPos[2]) - halfW;
    const float maxZ = std::max(startPos[2], endPos[2]) + halfW;

    const int ix0 = std::clamp(static_cast<int>(std::floor((minX - kRutGridMinX) * invCell)), 0, static_cast<int>(kRutGridResolution) - 1);
    const int ix1 = std::clamp(static_cast<int>(std::ceil((maxX - kRutGridMinX) * invCell)), 0, static_cast<int>(kRutGridResolution) - 1);
    const int iz0 = std::clamp(static_cast<int>(std::floor((minZ - kRutGridMinZ) * invCell)), 0, static_cast<int>(kRutGridResolution) - 1);
    const int iz1 = std::clamp(static_cast<int>(std::ceil((maxZ - kRutGridMinZ) * invCell)), 0, static_cast<int>(kRutGridResolution) - 1);

    const float sx = endPos[0] - startPos[0];
    const float sz = endPos[2] - startPos[2];
    const float segLenSq = sx * sx + sz * sz;
    const float halfWSq = halfW * halfW;

    for (int iz = iz0; iz <= iz1; ++iz) {
        const float wz = kRutGridMinZ + (static_cast<float>(iz) + 0.5f) * cellSize;
        const std::size_t rowOff = static_cast<std::size_t>(iz) * static_cast<std::size_t>(kRutGridResolution);
        for (int ix = ix0; ix <= ix1; ++ix) {
            const float wx = kRutGridMinX + (static_cast<float>(ix) + 0.5f) * cellSize;
            float t = 0.0f;
            if (segLenSq > 1.0e-6f) {
                t = std::clamp(((wx - startPos[0]) * sx + (wz - startPos[2]) * sz) / segLenSq, 0.0f, 1.0f);
            }
            const float cx = startPos[0] + sx * t;
            const float cz = startPos[2] + sz * t;
            const float dx = wx - cx;
            const float dz = wz - cz;
            const float dSq = dx * dx + dz * dz;
            if (dSq >= halfWSq) {
                continue;
            }
            const float normDist = std::sqrt(dSq) / halfW;
            // Smooth parabolic tire-trough cross-section
            const float profile = 1.0f - normDist * normDist;
            const float localDepth = clampedDepth * profile;
            const auto qDepth = static_cast<std::uint16_t>(
                std::clamp(std::lround((localDepth / kRutGridMaxDepthM) * 65535.0f), 0l, 65535l)
            );
            std::uint16_t& cell = rut_depth_grid_[rowOff + static_cast<std::size_t>(ix)];
            if (qDepth > cell) {
                cell = qDepth;
                has_rut_depth_ = true;
                const std::size_t tileIdx =
                    (static_cast<std::size_t>(iz) / kRutTileSize) * kRutTilesPerAxis +
                    (static_cast<std::size_t>(ix) / kRutTileSize);
                active_rut_tiles_[tileIdx] = 1u;
            }
        }
    }
}

float TireTrackSystem::sampleRutDepth(float worldX, float worldZ) const noexcept {
    if (rut_depth_grid_.empty() || !std::isfinite(worldX) || !std::isfinite(worldZ)) {
        return 0.0f;
    }
    const float u = (worldX - kRutGridMinX) / kRutGridSizeM;
    const float v = (worldZ - kRutGridMinZ) / kRutGridSizeM;
    if (u < 0.0f || u >= 1.0f || v < 0.0f || v >= 1.0f) {
        return 0.0f;
    }
    const float gx = u * static_cast<float>(kRutGridResolution) - 0.5f;
    const float gz = v * static_cast<float>(kRutGridResolution) - 0.5f;
    const int x0 = std::clamp(static_cast<int>(std::floor(gx)), 0, static_cast<int>(kRutGridResolution) - 1);
    const int z0 = std::clamp(static_cast<int>(std::floor(gz)), 0, static_cast<int>(kRutGridResolution) - 1);
    const int x1 = std::min(x0 + 1, static_cast<int>(kRutGridResolution) - 1);
    const int z1 = std::min(z0 + 1, static_cast<int>(kRutGridResolution) - 1);
    const float fx = std::clamp(gx - static_cast<float>(x0), 0.0f, 1.0f);
    const float fz = std::clamp(gz - static_cast<float>(z0), 0.0f, 1.0f);

    const auto at = [&](int ix, int iz) noexcept -> float {
        const std::size_t idx = static_cast<std::size_t>(iz) * static_cast<std::size_t>(kRutGridResolution) + static_cast<std::size_t>(ix);
        return (static_cast<float>(rut_depth_grid_[idx]) / 65535.0f) * kRutGridMaxDepthM;
    };
    const float d00 = at(x0, z0);
    const float d10 = at(x1, z0);
    const float d01 = at(x0, z1);
    const float d11 = at(x1, z1);
    const float d0 = d00 + (d10 - d00) * fx;
    const float d1 = d01 + (d11 - d01) * fx;
    return d0 + (d1 - d0) * fz;
}

std::array<float, 2> TireTrackSystem::sampleRutGradientXZ(float worldX, float worldZ) const noexcept {
    const float step = kRutGridSizeM / static_cast<float>(kRutGridResolution);
    const float dL = sampleRutDepth(worldX - step, worldZ);
    const float dR = sampleRutDepth(worldX + step, worldZ);
    const float dB = sampleRutDepth(worldX, worldZ - step);
    const float dF = sampleRutDepth(worldX, worldZ + step);
    const float inv2Step = 0.5f / step;
    return {(dR - dL) * inv2Step, (dF - dB) * inv2Step};
}

void TireTrackSystem::update(const std::array<WheelContactSample, kWheelCount>& samples) {
    for (std::size_t i = 0; i < kWheelCount; ++i) {
        const WheelContactSample& sample = samples[i];
        WheelTrackState& state = wheel_states_[i];

        if (!sample.has_contact) {
            state.has_anchor = false;
            state.has_prev_dir = false;
            state.last_dig_stamp_sinkage_m = 0.0f;
            state.last_spin_stamp_slip = 0.0f;
            state.stationary_spin_ticks = 0u;
            continue;
        }

        const std::array<float, 3> lateral =
            normalizeOr(sample.contact_lateral, {1.0f, 0.0f, 0.0f});
        const std::array<float, 3> normal =
            normalizeOr(sample.contact_normal, {0.0f, 1.0f, 0.0f});
        const std::array<float, 3> longitudinal =
            normalizeOr(sample.contact_longitudinal, {0.0f, 0.0f, -1.0f});

        const float sand = clamp01(sample.sand_factor);
        const float dig = std::clamp(sample.dig_intensity, 0.0f, 1.5f);
        const float sink = std::max(0.0f, sample.wheel_sinkage_m);

        const float load_ratio = std::clamp(
            sample.normal_load_n / std::max(1.0f, config_.reference_wheel_load_n),
            0.0f,
            1.5f);
        const float speed_ratio = clamp01(
            std::abs(sample.vehicle_speed_mps) / std::max(0.1f, config_.speed_reference_mps));
        const float compaction_intensity = clamp01(
            0.25f + 0.60f * (load_ratio / 1.5f) + 0.15f * speed_ratio + 0.32f * sand + 0.35f * dig);

        const float v_long = sample.has_contact_longitudinal_speed
            ? sample.contact_longitudinal_speed_mps
            : sample.vehicle_speed_mps;
        const float rim_speed = sample.angular_velocity_rad_s * std::max(0.05f, sample.wheel_radius_m);
        const float v_ref = std::max(std::abs(v_long), 0.5f);
        const float kinematic_spin = std::abs(rim_speed - v_long) / v_ref;
        const float effective_long_slip = std::max(std::abs(sample.longitudinal_slip), kinematic_spin);
        const float long_slip_norm = clamp01(effective_long_slip);
        const float lat_slip_norm = clamp01(std::abs(sample.lateral_slip_deg) / 22.0f);
        const float brake_boost =
            (sample.handbrake_active ? 0.35f : 0.0f) +
            (sample.brake_active ? 0.20f : 0.0f);
        const float moving_scale = clamp01(std::abs(sample.vehicle_speed_mps) / 3.0f);
        const float slip_intensity = clamp01(std::max(
            long_slip_norm,
            0.70f * long_slip_norm +
            0.65f * lat_slip_norm +
            brake_boost * std::max(0.20f, moving_scale) +
            sand * (0.30f * long_slip_norm) +
            0.35f * dig));

        // Stationary or slow digging in sand: carve a persistent pit in both GPU trackMask and CPU rut grid
        if (sand > 0.25f && (sink > 0.04f || dig > 0.05f)) {
            const float pitWidth = std::max(0.10f, sample.wheel_width_m) * (1.30f + 0.40f * std::min(sink / 0.32f, 1.0f));
            const float halfLen = 0.24f + 0.14f * std::min(sink / 0.32f, 1.0f);
            const std::array<float, 3> pStart{
                sample.contact_pos[0] - longitudinal[0] * halfLen,
                sample.contact_pos[1],
                sample.contact_pos[2] - longitudinal[2] * halfLen
            };
            const std::array<float, 3> pEnd{
                sample.contact_pos[0] + longitudinal[0] * halfLen,
                sample.contact_pos[1],
                sample.contact_pos[2] + longitudinal[2] * halfLen
            };
            stampRutSegment(pStart, pEnd, pitWidth, sink);
            if (sink >= state.last_dig_stamp_sinkage_m + 0.015f || (dig > 0.15f && state.last_dig_stamp_sinkage_m <= 0.0f)) {
                TireTrackSegment pitSeg{};
                pitSeg.start_pos = pStart;
                pitSeg.end_pos = pEnd;
                pitSeg.start_lateral = lateral;
                pitSeg.end_lateral = lateral;
                pitSeg.contact_normal = normal;
                pitSeg.width_m = pitWidth;
                pitSeg.base_wheel_width_m = std::max(0.05f, sample.wheel_width_m);
                pitSeg.compaction_intensity = clamp01(0.50f + 0.50f * (sink / 0.32f));
                pitSeg.slip_intensity = std::max(slip_intensity, clamp01(0.45f + 0.55f * std::min(dig + sink / 0.32f, 1.0f)));
                pitSeg.wheel_index = static_cast<std::uint8_t>(i);
                pitSeg.tread_profile_id = sample.tread_profile_id;
                pending_segments_.push_back(pitSeg);
                ++total_segments_generated_;
                state.last_dig_stamp_sinkage_m = sink;
                state.last_spin_stamp_slip = pitSeg.slip_intensity;
            }
        }

        // Stationary or crawling wheelspin on mud/snow/sand: stamp/overwrite high-slip patch in trackMask
        const bool crawlingOrStationary =
            std::abs(v_long) < 0.8f && std::abs(sample.vehicle_speed_mps) < 0.8f;
        if (crawlingOrStationary && slip_intensity > 0.35f && std::abs(rim_speed) > 0.35f) {
            ++state.stationary_spin_ticks;
            if (slip_intensity >= state.last_spin_stamp_slip + 0.08f || (state.stationary_spin_ticks % 6u) == 1u) {
                const float base_width = std::max(0.05f, sample.wheel_width_m);
                const float patch_width = base_width * (1.0f + (config_.slip_width_gain + 0.20f * sand) * slip_intensity + 0.18f * sand);
                constexpr float kSpinPatchHalfLen = 0.16f;
                TireTrackSegment spinSeg{};
                spinSeg.start_pos = {
                    sample.contact_pos[0] - longitudinal[0] * kSpinPatchHalfLen,
                    sample.contact_pos[1],
                    sample.contact_pos[2] - longitudinal[2] * kSpinPatchHalfLen
                };
                spinSeg.end_pos = {
                    sample.contact_pos[0] + longitudinal[0] * kSpinPatchHalfLen,
                    sample.contact_pos[1],
                    sample.contact_pos[2] + longitudinal[2] * kSpinPatchHalfLen
                };
                spinSeg.start_lateral = lateral;
                spinSeg.end_lateral = lateral;
                spinSeg.contact_normal = normal;
                spinSeg.width_m = patch_width;
                spinSeg.base_wheel_width_m = base_width;
                spinSeg.compaction_intensity = std::max(compaction_intensity, 0.55f);
                spinSeg.slip_intensity = slip_intensity;
                spinSeg.wheel_index = static_cast<std::uint8_t>(i);
                spinSeg.tread_profile_id = sample.tread_profile_id;
                pending_segments_.push_back(spinSeg);
                ++total_segments_generated_;
                state.last_spin_stamp_slip = slip_intensity;
            }
        } else {
            state.last_spin_stamp_slip = 0.0f;
            state.stationary_spin_ticks = 0u;
        }

        if (!state.has_anchor) {
            state.has_anchor = true;
            state.anchor_pos = sample.contact_pos;
            state.anchor_lateral = lateral;
            state.has_prev_dir = false;
            continue;
        }

        const std::array<float, 3> delta{
            sample.contact_pos[0] - state.anchor_pos[0],
            sample.contact_pos[1] - state.anchor_pos[1],
            sample.contact_pos[2] - state.anchor_pos[2],
        };
        const float dist = length3(delta);
        if (dist < config_.min_movement_m || !std::isfinite(dist)) {
            continue;
        }

        if (dist >= config_.max_segment_length_m) {
            state.anchor_pos = sample.contact_pos;
            state.anchor_lateral = lateral;
            state.has_prev_dir = false;
            state.last_dig_stamp_sinkage_m = 0.0f;
            continue;
        }

        const float inv_dist = 1.0f / dist;
        const std::array<float, 3> dir{
            delta[0] * inv_dist,
            delta[1] * inv_dist,
            delta[2] * inv_dist,
        };

        const bool length_reached = dist >= config_.min_segment_length_m;
        const bool direction_changed =
            state.has_prev_dir &&
            dist >= config_.min_direction_change_step_m &&
            dot3(state.prev_dir, dir) < config_.max_direction_dot;

        if (!length_reached && !direction_changed) {
            continue;
        }

        const float base_width = std::max(0.05f, sample.wheel_width_m);
        const float width_m = base_width * (1.0f + (config_.slip_width_gain + 0.20f * sand) * slip_intensity + 0.28f * sand + 0.22f * dig);

        TireTrackSegment segment{};
        segment.start_pos = state.anchor_pos;
        segment.end_pos = sample.contact_pos;
        segment.start_lateral = state.anchor_lateral;
        segment.end_lateral = lateral;
        segment.contact_normal = normal;
        segment.width_m = width_m;
        segment.base_wheel_width_m = base_width;
        segment.compaction_intensity = compaction_intensity;
        segment.slip_intensity = slip_intensity;
        segment.wheel_index = static_cast<std::uint8_t>(i);
        segment.tread_profile_id = sample.tread_profile_id;

        pending_segments_.push_back(segment);
        ++total_segments_generated_;

        // Stamp into persistent CPU rut depth grid (monotonically takes std::max)
        const float targetRutDepth = (sand > 0.10f)
            ? std::max(sink, 0.025f * sand + 0.06f * slip_intensity * sand)
            : (0.012f * compaction_intensity + 0.025f * slip_intensity);
        stampRutSegment(state.anchor_pos, sample.contact_pos, width_m, targetRutDepth);

        state.anchor_pos = sample.contact_pos;
        state.anchor_lateral = lateral;
        state.prev_dir = dir;
        state.has_prev_dir = true;
        state.last_dig_stamp_sinkage_m = sink;
    }
}

void TireTrackSystem::stampDirectSegment(const TireTrackSegment& segment, float sandFactor) {
    pending_segments_.push_back(segment);
    ++total_segments_generated_;
    const float baseDepth = (0.045f + 0.085f * segment.compaction_intensity) * (1.0f + 0.45f * std::clamp(sandFactor, 0.0f, 1.0f));
    const float targetDepthM = std::clamp(baseDepth, 0.0f, kRutGridMaxDepthM);
    if (targetDepthM > 0.005f) {
        stampRutSegment(segment.start_pos, segment.end_pos, segment.width_m, targetDepthM);
    }
}

void TireTrackSystem::applySnowfallDecay(float freshSnowMeters) noexcept {
    if (!has_rut_depth_ || rut_depth_grid_.empty() ||
        !std::isfinite(freshSnowMeters) || freshSnowMeters <= 0.0f) {
        return;
    }
    // ~15-20 cm of fresh snowfall fills & buries existing tire ruts completely.
    const float decayScale = std::exp(-freshSnowMeters / 0.075f);
    const float linearDropUnits = (freshSnowMeters / 0.18f) * (0.12f / kRutGridMaxDepthM) * 65535.0f;
    bool anyNonZero = false;
    for (std::uint32_t tz = 0; tz < kRutTilesPerAxis; ++tz) {
        const std::size_t tileRowOff = static_cast<std::size_t>(tz) * kRutTilesPerAxis;
        const std::uint32_t z0 = tz * kRutTileSize;
        const std::uint32_t z1 = z0 + kRutTileSize;
        for (std::uint32_t tx = 0; tx < kRutTilesPerAxis; ++tx) {
            const std::size_t tileIdx = tileRowOff + tx;
            if (active_rut_tiles_[tileIdx] == 0u) {
                continue;
            }
            const std::uint32_t x0 = tx * kRutTileSize;
            const std::uint32_t x1 = x0 + kRutTileSize;
            bool tileAnyNonZero = false;
            for (std::uint32_t iz = z0; iz < z1; ++iz) {
                const std::size_t rowOff =
                    static_cast<std::size_t>(iz) * static_cast<std::size_t>(kRutGridResolution);
                for (std::uint32_t ix = x0; ix < x1; ++ix) {
                    std::uint16_t& cell = rut_depth_grid_[rowOff + ix];
                    if (cell == 0u) {
                        continue;
                    }
                    const float nextVal = static_cast<float>(cell) * decayScale - linearDropUnits;
                    if (nextVal <= 0.5f) {
                        cell = 0u;
                    } else {
                        cell = static_cast<std::uint16_t>(std::lround(nextVal));
                        tileAnyNonZero = true;
                    }
                }
            }
            if (!tileAnyNonZero) {
                active_rut_tiles_[tileIdx] = 0u;
            } else {
                anyNonZero = true;
            }
        }
    }
    has_rut_depth_ = anyNonZero;
}

void TireTrackSystem::reset() {
    for (auto& state : wheel_states_) {
        state = WheelTrackState{};
    }
    pending_segments_.clear();
    std::fill(rut_depth_grid_.begin(), rut_depth_grid_.end(), static_cast<std::uint16_t>(0u));
    active_rut_tiles_.fill(0u);
    has_rut_depth_ = false;
    total_segments_generated_ = 0;
}

const std::vector<TireTrackSegment>& TireTrackSystem::pendingSegments() const noexcept {
    return pending_segments_;
}

std::vector<TireTrackSegment> TireTrackSystem::consumePendingSegments() {
    std::vector<TireTrackSegment> out;
    out.swap(pending_segments_);
    return out;
}

std::size_t TireTrackSystem::totalSegmentsGenerated() const noexcept {
    return total_segments_generated_;
}

const TireTrackConfig& TireTrackSystem::config() const noexcept {
    return config_;
}

} // namespace offroad::world
