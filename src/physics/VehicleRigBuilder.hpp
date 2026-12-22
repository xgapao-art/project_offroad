#pragma once

#include "physics/PhysicsWorld.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Core/Reference.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>
#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>

#include <array>
#include <functional>
#include <string>

namespace JPH {
class PhysicsSystem;
class WheeledVehicleControllerSettings;
} // namespace JPH

namespace offroad::physics {

inline constexpr JPH::uint64 kUserDataChassis = 1u;

/// Non-owning view into live PhysicsWorld::Impl state read/updated by Jolt vehicle callbacks.
/// All pointed-to objects must outlive the created VehicleConstraint instances.
struct VehicleRigRuntimeState {
    JPH::BodyFilter* wheel_body_filter = nullptr;
    const std::array<float, 4>* wheel_sand_factor = nullptr;
    const std::array<bool, 4>* wheel_frozen = nullptr;
    const std::array<bool, 4>* wheel_on_ice = nullptr;
    const std::array<float, 4>* wheel_snow_depth_m = nullptr;
    const std::array<float, 4>* wheel_snow_compaction = nullptr;
    const std::array<float, 4>* wheel_snow_wetness = nullptr;
    const std::array<float, 4>* wheel_belly_unload = nullptr;
    const std::array<float, 4>* wheel_radii = nullptr;
    const std::array<float, 4>* wheel_locked_steer_rad = nullptr;
    const std::array<float, 4>* wheel_locked_angle_rad = nullptr;
    const bool* diff_locks_enabled = nullptr;
    const bool* four_wheel_drive_enabled = nullptr;
    const bool* low_range_enabled = nullptr;
    const float* current_forward_input = nullptr;
    const float* chassis_mass_kg = nullptr;
    JPH::Vec3* last_substep_drive_force_xz = nullptr;
    const JPH::Ref<JPH::VehicleConstraint>* vehicle_constraint = nullptr;
};

/// Jolt handles and derived rig metadata produced by VehicleRigBuilder.
struct VehicleRigBuildResult {
    JPH::BodyID chassis_body_id;
    JPH::BodyID rear_chassis_body_id;
    JPH::Ref<JPH::GroupFilterTable> articulation_group_filter;
    JPH::Ref<JPH::SixDOFConstraint> articulation_constraint;
    JPH::Ref<JPH::VehicleCollisionTester> vehicle_collision_tester;
    JPH::Ref<JPH::VehicleConstraint> vehicle_constraint;
    JPH::Ref<JPH::VehicleConstraint> rear_vehicle_constraint;
    bool is_articulated = false;
    float max_articulation_steer_rad = JPH::DegreesToRadians(35.0f);
    float max_articulation_roll_rad = JPH::DegreesToRadians(16.0f);
    float articulation_hinge_y_m = 0.80f;
    bool is_tracked = false;
    float track_wheel_radius_m = 0.285f;
    float track_gauge_half_x_m = 1.25f;
    float track_width_m = 0.35f;
    float track_contact_length_m = 3.70f;
    ChassisBodyConfig chassis_config{};
    std::array<float, 4> wheel_radii{0.389f, 0.389f, 0.389f, 0.389f};
    std::array<float, 4> wheel_base_attachment_y{0.670f, 0.670f, 0.670f, 0.670f};
    std::array<float, 4> wheel_base_damping_ratio{0.78f, 0.78f, 0.78f, 0.78f};
    std::array<float, 4> wheel_base_max_steer_rad{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> prev_wheel_lengths{0.0f, 0.0f, 0.0f, 0.0f};
    bool has_prev_wheel_lengths = false;
};

[[nodiscard]]
bool buildChassisBody(
    JPH::PhysicsSystem& physicsSystem,
    const ChassisBodyConfig& config,
    JPH::BodyID& outChassisBodyId,
    ChassisBodyConfig& outChassisConfig,
    std::string& error
);

[[nodiscard]]
bool buildTrackedVehicleRig(
    JPH::PhysicsSystem& physicsSystem,
    const VehicleSuspensionConfig& config,
    const VehicleRigRuntimeState& runtime,
    VehicleRigBuildResult& outResult,
    std::string& error
);

[[nodiscard]]
bool buildArticulatedRearRig(
    JPH::PhysicsSystem& physicsSystem,
    const VehicleSuspensionConfig& config,
    const VehicleRigRuntimeState& runtime,
    JPH::BodyID rearChassisBodyId,
    JPH::VehicleConstraint* frontConstraint,
    JPH::VehicleCollisionTester* collisionTester,
    const JPH::WheeledVehicleControllerSettings& frontControllerSettings,
    float diffRatio,
    JPH::Ref<JPH::VehicleConstraint>& outRearConstraint,
    std::string& error
);

[[nodiscard]]
bool buildWheeledVehicleRig(
    JPH::PhysicsSystem& physicsSystem,
    const VehicleSuspensionConfig& config,
    const VehicleRigRuntimeState& runtime,
    VehicleRigBuildResult& outResult,
    std::string& error
);

[[nodiscard]]
bool buildSuspendedVehicleRig(
    JPH::PhysicsSystem& physicsSystem,
    const VehicleSuspensionConfig& config,
    const VehicleRigRuntimeState& runtime,
    const std::function<void()>& destroyExistingVehicle,
    VehicleRigBuildResult& outResult,
    bool& outDidDestroyExisting,
    std::string& error
);

} // namespace offroad::physics
