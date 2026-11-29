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
    : config_(config) {}

void TireTrackSystem::update(const std::array<WheelContactSample, kWheelCount>& samples) {
    for (std::size_t i = 0; i < kWheelCount; ++i) {
        const WheelContactSample& sample = samples[i];
        WheelTrackState& state = wheel_states_[i];

        if (!sample.has_contact) {
            state.has_anchor = false;
            state.has_prev_dir = false;
            continue;
        }

        const std::array<float, 3> lateral =
            normalizeOr(sample.contact_lateral, {1.0f, 0.0f, 0.0f});
        const std::array<float, 3> normal =
            normalizeOr(sample.contact_normal, {0.0f, 1.0f, 0.0f});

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

        const float load_ratio = std::clamp(
            sample.normal_load_n / std::max(1.0f, config_.reference_wheel_load_n),
            0.0f,
            1.5f);
        const float speed_ratio = clamp01(
            std::abs(sample.vehicle_speed_mps) / std::max(0.1f, config_.speed_reference_mps));
        const float compaction_intensity = clamp01(
            0.25f + 0.60f * (load_ratio / 1.5f) + 0.15f * speed_ratio);

        const float long_slip_norm = clamp01(std::abs(sample.longitudinal_slip));
        const float lat_slip_norm = clamp01(std::abs(sample.lateral_slip_deg) / 25.0f);
        const float brake_boost =
            (sample.handbrake_active ? 0.35f : 0.0f) +
            (sample.brake_active ? 0.20f : 0.0f);
        const float moving_scale = clamp01(std::abs(sample.vehicle_speed_mps) / 3.0f);
        const float slip_intensity = clamp01(
            0.65f * long_slip_norm +
            0.55f * lat_slip_norm +
            brake_boost * std::max(0.20f, moving_scale));

        const float base_width = std::max(0.05f, sample.wheel_width_m);
        const float width_m = base_width * (1.0f + config_.slip_width_gain * slip_intensity);

        TireTrackSegment segment{};
        segment.start_pos = state.anchor_pos;
        segment.end_pos = sample.contact_pos;
        segment.start_lateral = state.anchor_lateral;
        segment.end_lateral = lateral;
        segment.contact_normal = normal;
        segment.width_m = width_m;
        segment.compaction_intensity = compaction_intensity;
        segment.slip_intensity = slip_intensity;
        segment.wheel_index = static_cast<std::uint8_t>(i);

        pending_segments_.push_back(segment);
        ++total_segments_generated_;

        state.anchor_pos = sample.contact_pos;
        state.anchor_lateral = lateral;
        state.prev_dir = dir;
        state.has_prev_dir = true;
    }
}

void TireTrackSystem::reset() {
    for (auto& state : wheel_states_) {
        state = WheelTrackState{};
    }
    pending_segments_.clear();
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
