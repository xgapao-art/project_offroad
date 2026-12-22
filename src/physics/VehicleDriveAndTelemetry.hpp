#pragma once

#include "physics/PhysicsWorld.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>

#include <array>
#include <cstddef>
#include <optional>

namespace JPH {
class PhysicsSystem;
class Wheel;
} // namespace JPH

namespace offroad::physics {

/// Non-owning context for pre-step steering/throttle/brake input shaping and
/// tracked/articulated/wheeled controller SetDriverInput().
struct VehicleDriveInputContext {
    JPH::PhysicsSystem* physics_system = nullptr;
    JPH::VehicleConstraint* vehicle_constraint = nullptr;
    JPH::VehicleConstraint* rear_vehicle_constraint = nullptr;
    JPH::SixDOFConstraint* articulation_constraint = nullptr;
    JPH::BodyID chassis_body_id;
    JPH::BodyID rear_chassis_body_id;
    bool is_tracked = false;
    bool is_articulated = false;
    float max_articulation_steer_rad = 0.0f;
    float target_steering_input = 0.0f;
    float* current_steering_input = nullptr;
    float steering_rise_rate_per_sec = 1.5f;
    float steering_return_rate_per_sec = 2.0f;
    float steering_full_authority_speed_mps = 2.0f;
    float steering_high_speed_mps = 14.0f;
    float steering_high_speed_scale = 0.25f;
    float target_drive_input = 0.0f;
    float* current_forward_input = nullptr;
    float* current_brake_input = nullptr;
    float target_hand_brake_input = 0.0f;
    float* current_hand_brake_input = nullptr;
    float reverse_throttle_scale = 0.55f;
    float throttle_rise_rate_per_sec = 2.5f;
    float throttle_release_rate_per_sec = 4.0f;
    float brake_rate_per_sec = 5.0f;
    float direction_switch_speed_threshold_mps = 0.4f;
    bool low_range_enabled = false;
    bool four_wheel_drive_enabled = false;
    bool snow_actively_plowing = false;
    float snow_bumper_cutting_m = 0.0f;
    bool* track_low_gear_hold = nullptr;
    std::array<float, 2>* track_ratio = nullptr;
    float ice_entrapment = 0.0f;
    const std::array<bool, 4>* wheel_frozen = nullptr;
    const std::array<float, 4>* wheel_ice_entrapment = nullptr;
    const VehicleDamageState* damage_state = nullptr;
};

/// Non-owning context for post-step lateral acceleration, suspension velocities/forces,
/// tracked scroll/wheel forces, and wheeled 1st-gear auto-downshift.
struct PostStepDriveMetricsContext {
    JPH::PhysicsSystem* physics_system = nullptr;
    JPH::VehicleConstraint* vehicle_constraint = nullptr;
    JPH::BodyID chassis_body_id;
    bool is_tracked = false;
    bool low_range_enabled = false;
    float current_forward_input = 0.0f;
    float track_wheel_radius_m = 0.285f;
    const std::optional<VehicleSuspensionConfig>* initial_vehicle_config = nullptr;
    bool has_prev_chassis_vel = false;
    const JPH::Vec3* prev_chassis_vel = nullptr;
    float* last_lateral_accel_mps2 = nullptr;
    std::size_t wheel_count = 0;
    std::array<JPH::Wheel*, 4> wheels{nullptr, nullptr, nullptr, nullptr};
    bool has_prev_wheel_lengths = false;
    const std::array<float, 4>* prev_wheel_lengths = nullptr;
    std::array<float, 4>* last_wheel_velocities = nullptr;
    std::array<float, 4>* last_wheel_forces = nullptr;
    std::array<float, 2>* track_linear_vel_mps = nullptr;
    std::array<float, 2>* track_scroll_dist_m = nullptr;
    std::array<float, 12>* track_wheel_lengths = nullptr;
    std::array<float, 12>* track_wheel_forces = nullptr;
    const std::array<std::size_t, 4>* track_corner_indices = nullptr;
};

/// Non-owning read-only context for buildVehicleTelemetry().
struct VehicleTelemetryContext {
    const JPH::PhysicsSystem* physics_system = nullptr;
    const JPH::VehicleConstraint* vehicle_constraint = nullptr;
    const JPH::VehicleConstraint* rear_vehicle_constraint = nullptr;
    JPH::BodyID chassis_body_id;
    JPH::BodyID rear_chassis_body_id;
    bool is_tracked = false;
    bool is_articulated = false;
    std::size_t wheel_count = 0;
    std::array<const JPH::Wheel*, 4> wheels{nullptr, nullptr, nullptr, nullptr};
    const std::array<float, 4>* last_wheel_velocities = nullptr;
    const std::array<float, 4>* last_wheel_forces = nullptr;
    const std::array<float, 4>* wheel_sand_factor = nullptr;
    const std::array<float, 4>* wheel_snow_depth_m = nullptr;
    const std::array<float, 4>* wheel_sinkage_m = nullptr;
    const std::array<float, 4>* wheel_dig_rate_mps = nullptr;
    const std::array<float, 4>* wheel_belly_unload = nullptr;
    const std::array<float, 4>* wheel_longitudinal_force_n = nullptr;
    const std::array<bool, 4>* wheel_frozen = nullptr;
    float current_steering_input = 0.0f;
    float current_forward_input = 0.0f;
    float current_brake_input = 0.0f;
    float current_hand_brake_input = 0.0f;
    const std::array<float, 2>* track_linear_vel_mps = nullptr;
    const std::array<float, 2>* track_scroll_dist_m = nullptr;
    const std::array<float, 2>* track_ratio = nullptr;
    const std::array<float, 12>* track_wheel_forces = nullptr;
    bool low_range_enabled = false;
    bool four_wheel_drive_enabled = false;
    bool diff_locks_enabled = false;
    float last_lateral_accel_mps2 = 0.0f;
    bool snow_actively_plowing = false;
    bool snow_reverse_plowing = false;
    bool snow_underbody_stuck = false;
    float snow_bumper_pile_m3 = 0.0f;
    float snow_bumper_cutting_m = 0.0f;
    float snow_spray_speed_mps = 0.0f;
    const std::array<float, 3>* snow_corner_left_world = nullptr;
    const std::array<float, 3>* snow_corner_right_world = nullptr;
    const std::array<float, 3>* snow_spray_dir_left_xz = nullptr;
    const std::array<float, 3>* snow_spray_dir_right_xz = nullptr;
    const ForceBudgetTelemetry* last_force_budget = nullptr;
    const VehicleDamageState* damage_state = nullptr;
};

void applyVehicleDriveInput(const VehicleDriveInputContext& ctx, float dt);
void updatePostStepDriveMetrics(const PostStepDriveMetricsContext& ctx, float dt);
[[nodiscard]]
VehicleTelemetry buildVehicleTelemetry(const VehicleTelemetryContext& ctx) noexcept;

} // namespace offroad::physics
