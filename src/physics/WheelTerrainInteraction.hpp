#pragma once

#include "physics/PhysicsWorld.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>

#include <array>
#include <cstddef>
#include <optional>

namespace JPH {
class PhysicsSystem;
class Wheel;
} // namespace JPH

namespace offroad::world {
class LagoonIceSystem;
class SnowAccumulationSystem;
class TireTrackSystem;
struct WheelContactSample;
} // namespace offroad::world

namespace offroad::physics {

/// Non-owning context for pre-step per-wheel sand/snow sinkage, rut carving,
/// rolling resistance, and rut-wall guiding forces.
struct WheelTerrainInteractionContext {
    JPH::PhysicsSystem* physics_system = nullptr;
    offroad::world::SnowAccumulationSystem* snow_system = nullptr;
    offroad::world::LagoonIceSystem* ice_system = nullptr;
    offroad::world::TireTrackSystem* tire_track_system = nullptr;
    JPH::BodyID chassis_body_id;
    bool is_tracked = false;
    float rolling_resistance_coeff = 0.0f;
    float rolling_resistance_blend_speed_mps = 0.15f;
    float chassis_mass_kg = 1900.0f;
    float current_steering_input = 0.0f;
    bool snow_underbody_stuck = false;
    std::size_t wheel_count = 0;
    std::array<JPH::Wheel*, 4> wheels{nullptr, nullptr, nullptr, nullptr};
    std::array<float, 4>* prev_wheel_lengths = nullptr;
    bool* has_prev_wheel_lengths = nullptr;
    const std::array<float, 4>* last_wheel_forces = nullptr;
    const std::array<float, 4>* wheel_radii = nullptr;
    const std::array<float, 4>* wheel_base_attachment_y = nullptr;
    const std::array<float, 4>* wheel_base_damping_ratio = nullptr;
    std::array<float, 4>* wheel_sand_factor = nullptr;
    std::array<float, 4>* wheel_snow_depth_m = nullptr;
    std::array<float, 4>* wheel_snow_compaction = nullptr;
    std::array<float, 4>* wheel_snow_wetness = nullptr;
    std::array<bool, 4>* wheel_has_last_snow_carve = nullptr;
    std::array<std::array<float, 2>, 4>* wheel_last_snow_carve_xz = nullptr;
    std::array<float, 4>* wheel_extra_sinkage_m = nullptr;
    std::array<float, 4>* wheel_own_sinkage_m = nullptr;
    std::array<float, 4>* wheel_sinkage_m = nullptr;
    std::array<float, 4>* wheel_dig_rate_mps = nullptr;
    ForceBudgetTelemetry* last_force_budget = nullptr;
};

/// Non-owning context for post-step tire track stamping and tracked pivot fill.
struct TireTrackUpdateContext {
    static constexpr std::size_t kTrackedStripSamplesPerSide = 9;
    static constexpr std::size_t kTrackedStripTotalSamples = kTrackedStripSamplesPerSide * 2;

    JPH::PhysicsSystem* physics_system = nullptr;
    offroad::world::TireTrackSystem* tire_track_system = nullptr;
    JPH::VehicleConstraint* vehicle_constraint = nullptr;
    JPH::BodyID chassis_body_id;
    bool is_tracked = false;
    float track_width_m = 0.35f;
    const std::optional<VehicleSuspensionConfig>* initial_vehicle_config = nullptr;
    const std::array<float, 2>* track_ratio = nullptr;
    const std::array<float, 12>* track_wheel_forces = nullptr;
    std::array<bool, kTrackedStripTotalSamples>* tracked_strip_has_anchor = nullptr;
    std::array<std::array<float, 3>, kTrackedStripTotalSamples>* tracked_strip_anchor_pos = nullptr;
    std::array<std::array<float, 3>, kTrackedStripTotalSamples>* tracked_strip_anchor_lat = nullptr;
};

void updateWheelTerrainInteraction(const WheelTerrainInteractionContext& ctx, float dt);

void updateTireTracksAndPivotFill(
    const TireTrackUpdateContext& ctx,
    const std::array<offroad::world::WheelContactSample, 4>& wheelSamples
);

} // namespace offroad::physics
