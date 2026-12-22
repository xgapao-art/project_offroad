#pragma once

#include "physics/PhysicsWorld.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Core/Reference.h>
#include <Jolt/Math/Real.h>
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
struct TerrainData;
} // namespace offroad::world

namespace offroad::physics {

/// Non-owning context for applyWaterBuoyancyAndDrag().
/// Caller MUST gather wheelWorldPos before calling so BodyLockWrite waterLock
/// never nests with GetBodyInterface().GetRotation() on bent wheels (EDEADLK hazard).
struct WaterBuoyancyContext {
    JPH::PhysicsSystem* physics_system = nullptr;
    const WaterPhysicsConfig* water_config = nullptr;
    const std::optional<offroad::world::TerrainData>* terrain_data = nullptr;
    offroad::world::LagoonIceSystem* ice_system = nullptr;
    JPH::BodyID chassis_body_id;
    const ChassisBodyConfig* chassis_config = nullptr;
    float chassis_mass_kg = 1900.0f;
    bool is_tracked = false;
    bool has_vehicle_constraint = false;
    std::size_t wheel_count = 0;
    std::array<JPH::Wheel*, 4> wheels{nullptr, nullptr, nullptr, nullptr};
    std::array<JPH::RVec3, 4> wheel_world_pos{};
    const std::array<float, 4>* wheel_radii = nullptr;
    const std::array<bool, 4>* wheel_on_ice = nullptr;
    const std::array<float, 4>* prev_wheel_lengths = nullptr;
    bool has_prev_wheel_lengths = false;
    ForceBudgetTelemetry* last_force_budget = nullptr;
    WaterInteractionSample* water_interaction = nullptr;
};

/// Non-owning context for updateLagoonIceSupportAndEntrapment().
struct LagoonIceContext {
    JPH::PhysicsSystem* physics_system = nullptr;
    offroad::world::LagoonIceSystem* ice_system = nullptr;
    offroad::world::SnowAccumulationSystem* snow_system = nullptr;
    const WaterPhysicsConfig* water_config = nullptr;
    JPH::VehicleConstraint* vehicle_constraint = nullptr;
    JPH::BodyID chassis_body_id;
    JPH::BodyID rear_chassis_body_id;
    bool is_articulated = false;
    bool is_tracked = false;
    float chassis_mass_kg = 1900.0f;
    bool low_range_enabled = false;
    float current_forward_input = 0.0f;
    float target_drive_input = 0.0f;
    const std::optional<VehicleSuspensionConfig>* initial_vehicle_config = nullptr;
    std::size_t wheel_count = 0;
    std::array<JPH::Wheel*, 4> wheels{nullptr, nullptr, nullptr, nullptr};
    const std::array<float, 4>* wheel_radii = nullptr;
    std::array<JPH::BodyID, 5>* ice_support_pad_ids = nullptr;
    std::array<bool, 5>* ice_pad_parked = nullptr;
    std::array<bool, 4>* wheel_on_ice = nullptr;
    std::array<bool, 4>* wheel_submerged = nullptr;
    std::array<bool, 4>* wheel_frozen = nullptr;
    std::array<float, 4>* wheel_ice_entrapment = nullptr;
    std::array<float, 4>* wheel_locked_steer_rad = nullptr;
    std::array<float, 4>* wheel_locked_angle_rad = nullptr;
    bool* chassis_submerged = nullptr;
    float* ice_entrapment = nullptr;
    bool* has_pending_ice_break = nullptr;
    std::array<float, 2>* pending_ice_break_xz = nullptr;
};

/// Non-owning context for updateSnowPlowAndBellyDrag().
struct SnowPlowContext {
    JPH::PhysicsSystem* physics_system = nullptr;
    offroad::world::SnowAccumulationSystem* snow_system = nullptr;
    offroad::world::LagoonIceSystem* ice_system = nullptr;
    JPH::VehicleConstraint* vehicle_constraint = nullptr;
    JPH::BodyID chassis_body_id;
    JPH::BodyID rear_chassis_body_id;
    bool is_articulated = false;
    bool is_tracked = false;
    float chassis_mass_kg = 1900.0f;
    float current_forward_input = 0.0f;
    const ChassisBodyConfig* chassis_config = nullptr;
    const std::optional<VehicleSuspensionConfig>* initial_vehicle_config = nullptr;
    const std::array<float, 4>* wheel_radii = nullptr;
    const std::array<float, 4>* wheel_snow_depth_m = nullptr;
    std::array<float, 4>* wheel_belly_unload = nullptr;
    bool* snow_actively_plowing = nullptr;
    bool* snow_reverse_plowing = nullptr;
    bool* snow_underbody_stuck = nullptr;
    float* snow_bumper_pile_m3 = nullptr;
    float* snow_bumper_cutting_m = nullptr;
    float* snow_spray_speed_mps = nullptr;
    std::array<float, 3>* snow_corner_left_world = nullptr;
    std::array<float, 3>* snow_corner_right_world = nullptr;
    std::array<float, 3>* snow_spray_dir_left_xz = nullptr;
    std::array<float, 3>* snow_spray_dir_right_xz = nullptr;
    float* tracked_plow_drag_smooth_n = nullptr;
    ForceBudgetTelemetry* last_force_budget = nullptr;
};

/// Non-owning context for applyPostStepIceDamping().
struct PostStepIceDampingContext {
    JPH::PhysicsSystem* physics_system = nullptr;
    JPH::VehicleConstraint* vehicle_constraint = nullptr;
    JPH::BodyID chassis_body_id;
    const std::array<bool, 4>* wheel_frozen = nullptr;
    const std::array<bool, 4>* wheel_submerged = nullptr;
    const std::array<float, 4>* wheel_locked_steer_rad = nullptr;
    const std::array<float, 4>* wheel_locked_angle_rad = nullptr;
    const std::array<float, 4>* wheel_base_max_steer_rad = nullptr;
    float ice_entrapment = 0.0f;
    float* current_steering_input = nullptr;
};

void applyWaterBuoyancyAndDrag(const WaterBuoyancyContext& ctx, float dt);
void updateLagoonIceSupportAndEntrapment(const LagoonIceContext& ctx, float dt);
void updateSnowPlowAndBellyDrag(const SnowPlowContext& ctx, float dt);
void applyPostStepIceDamping(const PostStepIceDampingContext& ctx, float dt);

} // namespace offroad::physics
