#include "physics/VehicleDamageState.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace offroad::physics {

void VehicleDamageTracker::reset(VehicleDamageState& state) noexcept {
    state = VehicleDamageState{};
    next_slot_ = 0;
}

void VehicleDamageTracker::applyImpact(
    VehicleDamageState& state,
    const PendingVehicleImpactEvent& ev,
    float chassisMassKg,
    float chassisHalfExtentX,
    bool isTracked,
    const VehicleSuspensionConfig* initialVehicleConfig,
    const std::array<float, 4>& wheelRadii
) noexcept {
    const float speedFactor = std::clamp((ev.closing_speed_mps - 2.2f) / 10.0f, 0.08f, 1.0f);
    const float impFactor = std::clamp(ev.impulse_ns / std::max(1.0f, chassisMassKg * 9.5f), 0.08f, 1.0f);
    const float strength = std::clamp(speedFactor * 0.60f + impFactor * 0.40f, 0.08f, 1.0f);
    const float sizeScale = std::clamp(chassisHalfExtentX / 0.935f, 0.85f, 1.85f);
    const float radius = std::clamp((0.50f + strength * 0.65f) * sizeScale, 0.45f, 1.25f);

    state.impact_count++;
    int mergeIdx = -1;
    for (std::size_t s = 0; s < kMaxDamageImpacts; ++s) {
        const auto& slot = state.impacts[s];
        if (slot.strength <= 0.001f) {
            continue;
        }
        const float dx = slot.local_pos[0] - ev.local_pos[0];
        const float dy = slot.local_pos[1] - ev.local_pos[1];
        const float dz = slot.local_pos[2] - ev.local_pos[2];
        if (dx * dx + dy * dy + dz * dz < (0.55f * 0.55f)) {
            mergeIdx = static_cast<int>(s);
            break;
        }
    }
    if (mergeIdx >= 0) {
        auto& slot = state.impacts[static_cast<std::size_t>(mergeIdx)];
        slot.strength = std::min(1.0f, slot.strength + strength * 0.75f);
        slot.radius_m = std::max(slot.radius_m, radius);
    } else {
        const std::size_t idx = next_slot_ % kMaxDamageImpacts;
        next_slot_ = (next_slot_ + 1u) % static_cast<std::uint32_t>(kMaxDamageImpacts);
        auto& slot = state.impacts[idx];
        slot.local_pos = ev.local_pos;
        slot.local_inward_dir = ev.local_inward_dir;
        slot.radius_m = radius;
        slot.strength = strength;
    }

    // Aggregate directional zones (vehicle forward = -Z, right = +X)
    if (ev.local_pos[2] < -0.25f) {
        state.zone_front = std::min(1.0f, state.zone_front + strength * 0.85f);
    } else if (ev.local_pos[2] > 0.25f) {
        state.zone_rear = std::min(1.0f, state.zone_rear + strength * 0.85f);
    }
    if (ev.local_pos[0] < -0.20f) {
        state.zone_left = std::min(1.0f, state.zone_left + strength * 0.85f);
    } else if (ev.local_pos[0] > 0.20f) {
        state.zone_right = std::min(1.0f, state.zone_right + strength * 0.85f);
    }

    if (isTracked) {
        const std::size_t side = (ev.local_pos[0] < 0.0f) ? 0u : 1u;
        state.track_damage[side] = std::min(1.0f, state.track_damage[side] + strength * 0.55f);
    } else if (initialVehicleConfig != nullptr) {
        const float wheelScale = std::clamp(wheelRadii[0] / 0.389f, 0.7f, 2.5f);
        const float hitRadSq = (1.55f * wheelScale) * (1.55f * wheelScale);
        for (std::size_t wi = 0; wi < 4; ++wi) {
            const auto& wp = initialVehicleConfig->wheels[wi].attachment_position;
            const float dx = ev.local_pos[0] - wp[0];
            const float dy = ev.local_pos[1] - wp[1];
            const float dz = ev.local_pos[2] - wp[2];
            const float dSq = dx * dx + dy * dy + dz * dz;
            if (dSq <= hitRadSq) {
                const float falloff = 1.0f - std::sqrt(dSq) / std::sqrt(hitRadSq);
                const float wheelDmg = strength * (0.35f + 0.65f * falloff);
                auto& wd = state.wheels[wi];
                wd.health = std::clamp(wd.health - wheelDmg * 0.72f, 0.0f, 1.0f);
                if (wd.health < 0.85f) {
                    wd.tire_deflation = std::clamp((0.85f - wd.health) / 0.55f, 0.0f, 1.0f);
                }
                const float signX = (wp[0] < 0.0f) ? -1.0f : 1.0f;
                const float camberDelta = (ev.local_inward_dir[0] * signX < 0.0f ? -1.0f : 1.0f) * wheelDmg * 0.16f;
                const float toeDelta = (ev.local_inward_dir[2] > 0.0f ? -signX : signX) * wheelDmg * 0.14f;
                wd.bent_camber_rad = std::clamp(wd.bent_camber_rad + camberDelta, -0.24f, 0.24f);
                wd.bent_toe_rad = std::clamp(wd.bent_toe_rad + toeDelta, -0.20f, 0.20f);
            }
        }
    }

    // Phase 2 severe frontal wreckage / engine disable (heavier armored/tractor vehicles have higher thresholds)
    if (ev.local_pos[2] < -0.25f) {
        const float massRatio = std::clamp(chassisMassKg / 1900.0f, 0.5f, 8.0f);
        const float engineDmgScale = isTracked ? 0.45f : ((massRatio > 2.0f) ? 0.55f : 1.0f);
        const float engineZoneThresh = isTracked ? 0.95f : ((massRatio > 2.0f) ? 0.90f : 0.70f);
        const float jamZoneThresh = (massRatio > 2.0f) ? 0.95f : 0.80f;
        state.engine_health = std::clamp(
            state.engine_health - strength * 0.85f * engineDmgScale,
            0.0f,
            1.0f
        );
        if (state.zone_front >= engineZoneThresh || state.engine_health <= 0.10f) {
            state.engine_disabled = true;
        }
        if (!isTracked && state.zone_front >= jamZoneThresh) {
            state.front_wheels_jammed = true;
        }
    }
}

} // namespace offroad::physics
