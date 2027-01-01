#include "physics/PhysicsWorld.hpp"
#include "physics/DestructibleTreeSystem.hpp"
#include "physics/JoltLayers.hpp"
#include "physics/QuadWalkerController.hpp"
#include "physics/VehicleDamageState.hpp"
#include "physics/VehicleRigBuilder.hpp"
#include "physics/VehicleEnvironmentForces.hpp"
#include "physics/VehicleDriveAndTelemetry.hpp"
#include "physics/WheelTerrainInteraction.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/EstimateCollisionResponse.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/ObjectLayerPairFilterTable.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Vehicle/TrackedVehicleController.h>
#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>

namespace offroad::physics {

namespace {

constexpr float kBaseFirstGearRatio = 3.50f;
constexpr float kBaseReverseGearRatio = -2.80f;
constexpr float kLowRangeRatio = 4.0f;

} // namespace

struct PhysicsWorld::Impl {
    PhysicsConfig config{};
    float accumulator = 0.0f;
    bool paused = true;

    std::unique_ptr<JPH::TempAllocatorImpl> temp_allocator;
    std::unique_ptr<JPH::JobSystemThreadPool> job_system;

    BPLayerInterfaceImpl broad_phase_layer_interface;
    ObjectVsBroadPhaseLayerFilterImpl object_vs_broad_phase_filter;
    ObjectLayerPairFilterImpl object_vs_object_filter;

    std::unique_ptr<JPH::PhysicsSystem> physics_system;

    JPH::BodyID terrain_body_id;
    JPH::BodyID chassis_body_id;
    JPH::BodyID rear_chassis_body_id;
    JPH::Ref<JPH::GroupFilterTable> articulation_group_filter;
    JPH::Ref<JPH::SixDOFConstraint> articulation_constraint;
    bool is_articulated = false;
    float max_articulation_steer_rad = JPH::DegreesToRadians(35.0f);
    float max_articulation_roll_rad = JPH::DegreesToRadians(16.0f);
    float articulation_hinge_y_m = 0.80f;
    bool is_tracked = false;
    bool is_walker = false;
    QuadWalkerController walker_controller{};
    std::vector<QuadWalkerFootEvent> pending_walker_foot_events{};
    std::array<float, 4> walker_last_compaction{};
    std::array<float, 4> walker_water_submersion_m{};
    std::array<float, 4> walker_leg_ice_freeze{};
    std::array<bool, 4> walker_leg_frozen{};
    std::array<bool, 4> walker_leg_has_anchor{};
    std::array<std::array<float, 3>, 4> walker_leg_frozen_anchor{};
    std::array<float, 4> walker_leg_ice_pull_n{};
    std::array<float, 4> walker_leg_ice_stress{};
    float walker_belly_ice_freeze = 0.0f;
    bool walker_belly_frozen = false;
    bool walker_belly_has_anchor = false;
    std::array<float, 3> walker_belly_frozen_anchor{};
    float walker_belly_ice_stress = 0.0f;
    float walker_ice_break_charge = 0.0f;
    float walker_air_temp_c = 10.0f;
    float walker_rain_intensity = 0.0f;
    float walker_snow_intensity = 0.0f;
    std::array<float, 2> track_linear_vel_mps{0.0f, 0.0f};
    std::array<float, 2> track_scroll_dist_m{0.0f, 0.0f};
    std::array<float, 2> track_ratio{1.0f, 1.0f};
    std::array<float, 12> track_wheel_forces{};
    std::array<float, 12> track_wheel_lengths{};
    float track_wheel_radius_m = 0.285f;
    float track_gauge_half_x_m = 1.25f;
    float track_width_m = 0.35f;
    float track_contact_length_m = 3.70f;
    bool track_low_gear_hold = false;
    float tracked_plow_drag_smooth_n = 0.0f;
    static constexpr std::size_t kTrackedStripSamplesPerSide = 9;
    static constexpr std::size_t kTrackedStripTotalSamples = kTrackedStripSamplesPerSide * 2;
    std::array<bool, kTrackedStripTotalSamples> tracked_strip_has_anchor{};
    std::array<std::array<float, 3>, kTrackedStripTotalSamples> tracked_strip_anchor_pos{};
    std::array<std::array<float, 3>, kTrackedStripTotalSamples> tracked_strip_anchor_lat{};
    std::vector<JPH::BodyID> static_prop_body_ids;
    JPH::Ref<JPH::VehicleCollisionTester> vehicle_collision_tester;
    JPH::Ref<JPH::VehicleConstraint> vehicle_constraint;
    JPH::Ref<JPH::VehicleConstraint> rear_vehicle_constraint;

    static constexpr std::array<std::size_t, 4> kTrackCornerIndices{0u, 6u, 5u, 11u};

    JPH::Wheel* getWheelPtr(std::size_t wi) const noexcept {
        if (is_tracked) {
            if (vehicle_constraint && wi < 4 && kTrackCornerIndices[wi] < vehicle_constraint->GetWheels().size()) {
                return vehicle_constraint->GetWheel(static_cast<JPH::uint>(kTrackCornerIndices[wi]));
            }
            return nullptr;
        }
        if (is_articulated) {
            if (wi < 2 && vehicle_constraint && wi < vehicle_constraint->GetWheels().size()) {
                return vehicle_constraint->GetWheel(static_cast<JPH::uint>(wi));
            }
            if (wi >= 2 && wi < 4 && rear_vehicle_constraint && (wi - 2) < rear_vehicle_constraint->GetWheels().size()) {
                return rear_vehicle_constraint->GetWheel(static_cast<JPH::uint>(wi - 2));
            }
            return nullptr;
        }
        return (vehicle_constraint && wi < vehicle_constraint->GetWheels().size())
            ? vehicle_constraint->GetWheel(static_cast<JPH::uint>(wi))
            : nullptr;
    }

    JPH::BodyID getWheelBodyID(std::size_t wi) const noexcept {
        return (is_articulated && wi >= 2 && !rear_chassis_body_id.IsInvalid())
            ? rear_chassis_body_id
            : chassis_body_id;
    }

    JPH::RMat44 getWheelWorldTransform(std::size_t wi) const noexcept {
        if (is_tracked) {
            if (vehicle_constraint && wi < 4 && kTrackCornerIndices[wi] < vehicle_constraint->GetWheels().size()) {
                return vehicle_constraint->GetWheelWorldTransform(
                    static_cast<JPH::uint>(kTrackCornerIndices[wi]),
                    JPH::Vec3(1.0f, 0.0f, 0.0f),
                    JPH::Vec3(0.0f, 1.0f, 0.0f)
                );
            }
            return JPH::RMat44::sIdentity();
        }
        if (!is_tracked && wi < 4 && vehicle_constraint) {
            const auto& wd = damage_state.wheels[wi];
            if (std::abs(wd.bent_camber_rad) > 1.0e-4f || std::abs(wd.bent_toe_rad) > 1.0e-4f) {
                const JPH::RMat44 base = is_articulated && wi >= 2 && rear_vehicle_constraint
                    ? rear_vehicle_constraint->GetWheelWorldTransform(
                        static_cast<JPH::uint>(wi - 2), JPH::Vec3(1.0f, 0.0f, 0.0f), JPH::Vec3(0.0f, 1.0f, 0.0f))
                    : vehicle_constraint->GetWheelWorldTransform(
                        static_cast<JPH::uint>(wi), JPH::Vec3(1.0f, 0.0f, 0.0f), JPH::Vec3(0.0f, 1.0f, 0.0f));
                // Apply camber/toe in CHASSIS space (on the LEFT of base spin rotation) so the bend stays
                // fixed relative to the suspension/fender instead of spinning around with the tire.
                JPH::Quat chassisRot = JPH::Quat::sIdentity();
                if (physics_system) {
                    const JPH::BodyID ownerBody = (is_articulated && wi >= 2 && !rear_chassis_body_id.IsInvalid())
                        ? rear_chassis_body_id
                        : chassis_body_id;
                    if (!ownerBody.IsInvalid()) {
                        chassisRot = physics_system->GetBodyInterface().GetRotation(ownerBody).Normalized();
                    }
                }
                const JPH::Quat bendLocal =
                    JPH::Quat::sRotation(JPH::Vec3::sAxisY(), wd.bent_toe_rad) *
                    JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), wd.bent_camber_rad);
                const JPH::Quat bendWorld = chassisRot * bendLocal * chassisRot.Conjugated();
                return JPH::RMat44::sRotationTranslation(
                    (bendWorld * base.GetQuaternion()).Normalized(),
                    base.GetTranslation()
                );
            }
        }
        if (is_articulated && wi >= 2 && wi < 4 && rear_vehicle_constraint &&
            (wi - 2) < rear_vehicle_constraint->GetWheels().size()) {
            return rear_vehicle_constraint->GetWheelWorldTransform(
                static_cast<JPH::uint>(wi - 2),
                JPH::Vec3(1.0f, 0.0f, 0.0f),
                JPH::Vec3(0.0f, 1.0f, 0.0f)
            );
        }
        if (vehicle_constraint && wi < vehicle_constraint->GetWheels().size()) {
            return vehicle_constraint->GetWheelWorldTransform(
                static_cast<JPH::uint>(wi),
                JPH::Vec3(1.0f, 0.0f, 0.0f),
                JPH::Vec3(0.0f, 1.0f, 0.0f)
            );
        }
        return JPH::RMat44::sIdentity();
    }

    std::size_t totalWheelCount() const noexcept {
        if (is_tracked) {
            return (vehicle_constraint && vehicle_constraint->GetWheels().size() >= 12) ? 4u : 0u;
        }
        std::size_t count = vehicle_constraint ? vehicle_constraint->GetWheels().size() : 0;
        if (is_articulated && rear_vehicle_constraint) {
            count += rear_vehicle_constraint->GetWheels().size();
        }
        return count;
    }

    class TreeContactListener final : public JPH::ContactListener {
    public:
        Impl* owner = nullptr;

        void handleContact(
            const JPH::Body& inBody1,
            const JPH::Body& inBody2,
            const JPH::ContactManifold& inManifold,
            JPH::ContactSettings& ioSettings,
            bool isAdded
        ) const {
            if (!owner) {
                return;
            }
            const JPH::uint64 u1 = inBody1.GetUserData();
            const JPH::uint64 u2 = inBody2.GetUserData();
            bool treeIsBody2 = false;
            std::size_t treeIdx = std::numeric_limits<std::size_t>::max();
            bool otherIsChassis = false;
            if (u2 >= kUserDataTreeBase && u1 == kUserDataChassis) {
                treeIsBody2 = true;
                treeIdx = static_cast<std::size_t>(u2 - kUserDataTreeBase);
                otherIsChassis = true;
            } else if (u1 >= kUserDataTreeBase && u2 == kUserDataChassis) {
                treeIsBody2 = false;
                treeIdx = static_cast<std::size_t>(u1 - kUserDataTreeBase);
                otherIsChassis = true;
            }
            if (!otherIsChassis || treeIdx >= owner->tree_system.count()) {
                // Vehicle chassis rigid-body impact capture for Phase 1 damage system
                // (ignores destructible trees, soft bumps, and normal driving/snow contacts).
                if (isAdded && !otherIsChassis &&
                    ((u1 == kUserDataChassis && u2 < kUserDataTreeBase) ||
                     (u2 == kUserDataChassis && u1 < kUserDataTreeBase))) {
                    const bool vehIsBody1 = (u1 == kUserDataChassis);
                    const JPH::Body& vehBody = vehIsBody1 ? inBody1 : inBody2;
                    const JPH::Body& otherBody = vehIsBody1 ? inBody2 : inBody1;
                    // Normal pointing from otherBody INTO vehBody (inward dent direction)
                    const JPH::Vec3 inwardW = vehIsBody1
                        ? -inManifold.mWorldSpaceNormal
                        : inManifold.mWorldSpaceNormal;
                    const JPH::Vec3 relVel = vehBody.GetLinearVelocity() - otherBody.GetLinearVelocity();
                    const float closingSpeed = std::max(0.0f, -relVel.Dot(inwardW));
                    const bool mostlyVertical = std::abs(inwardW.GetY()) > 0.78f;
                    const float speedThresh = mostlyVertical ? 5.5f : 2.2f;
                    if (closingSpeed >= speedThresh) {
                        JPH::CollisionEstimationResult est{};
                        JPH::EstimateCollisionResponse(inBody1, inBody2, inManifold, est, ioSettings, 1.0f, 2);
                        float totalImp = 0.0f;
                        for (float imp : est.mContactImpulse) {
                            if (imp > 0.0f) {
                                totalImp += imp;
                            }
                        }
                        if (totalImp < 1.0f) {
                            totalImp = owner->chassis_mass_kg * closingSpeed * 0.45f;
                        }
                        if (totalImp >= owner->chassis_mass_kg * 1.4f) {
                            const JPH::RVec3 cpW = vehIsBody1
                                ? inManifold.GetWorldSpaceContactPointOn1(0)
                                : inManifold.GetWorldSpaceContactPointOn2(0);
                            const JPH::RVec3 vPos = vehBody.GetPosition();
                            const JPH::Quat vInvRot = vehBody.GetRotation().Normalized().Conjugated();
                            const JPH::Vec3 localP = vInvRot * JPH::Vec3(cpW - vPos);
                            const JPH::Vec3 localDir = (vInvRot * inwardW).Normalized();
                            PendingVehicleImpactEvent dmgEv{};
                            dmgEv.local_pos = {localP.GetX(), localP.GetY(), localP.GetZ()};
                            dmgEv.local_inward_dir = {localDir.GetX(), localDir.GetY(), localDir.GetZ()};
                            dmgEv.closing_speed_mps = closingSpeed;
                            dmgEv.impulse_ns = totalImp;
                            std::lock_guard<std::mutex> lock(owner->tree_contact_mutex);
                            owner->pending_damage_impacts.push_back(dmgEv);
                        }
                    }
                }
                return;
            }
            const auto& rec = owner->tree_system.trees()[treeIdx];
            if (rec.state != DestructibleTreeState::Standing &&
                rec.state != DestructibleTreeState::Bending) {
                return;
            }

            const JPH::Body& vehBody = treeIsBody2 ? inBody1 : inBody2;
            const JPH::Body& treeBody = treeIsBody2 ? inBody2 : inBody1;

            const JPH::RVec3 dpTree = treeBody.GetPosition() - vehBody.GetPosition();
            JPH::Vec3 dpXZ(static_cast<float>(dpTree.GetX()), 0.0f, static_cast<float>(dpTree.GetZ()));
            const JPH::Vec3 rawN = treeIsBody2
                ? inManifold.mWorldSpaceNormal
                : -inManifold.mWorldSpaceNormal;
            JPH::Vec3 pushDir(rawN.GetX(), 0.0f, rawN.GetZ());
            if (pushDir.LengthSq() > 1.0e-6f) {
                pushDir = pushDir.Normalized();
                if (dpXZ.LengthSq() > 1.0e-6f && pushDir.Dot(dpXZ) < 0.0f) {
                    pushDir = dpXZ.Normalized();
                }
            } else if (dpXZ.LengthSq() > 1.0e-6f) {
                pushDir = dpXZ.Normalized();
            } else {
                pushDir = JPH::Vec3(0.0f, 0.0f, -1.0f);
            }

            TreeContactEvent ev{};
            ev.tree_index = treeIdx;
            ev.push_dir_xz = {pushDir.GetX(), 0.0f, pushDir.GetZ()};
            ev.is_added = isAdded;

            if (isAdded) {
                const float relVel = (vehBody.GetLinearVelocity() - treeBody.GetLinearVelocity()).Dot(pushDir);
                ev.rel_vel_into_tree = relVel;

                JPH::CollisionEstimationResult est{};
                JPH::EstimateCollisionResponse(inBody1, inBody2, inManifold, est, ioSettings, 1.0f, 2);
                float totalImp = 0.0f;
                for (float imp : est.mContactImpulse) {
                    if (imp > 0.0f) {
                        totalImp += imp;
                    }
                }
                const float horizDot = std::max(0.0f, rawN.GetX() * pushDir.GetX() + rawN.GetZ() * pushDir.GetZ());
                float horizImpulse = totalImp * horizDot;
                if (relVel > 0.10f && horizImpulse < 1.0f) {
                    horizImpulse = owner->chassis_mass_kg * relVel * 0.45f;
                }
                ev.horiz_impulse_ns = horizImpulse;

                const float effectiveUproot = rec.config.uproot_impulse_ns * std::max(0.15f, rec.root_integrity);
                if (horizImpulse >= effectiveUproot && relVel > 0.35f) {
                    ioSettings.mIsSensor = true;
                    ioSettings.mCombinedRestitution = 0.0f;
                    ev.instant_uproot = true;
                } else if (horizImpulse >= rec.config.min_bend_impulse_ns || rec.state == DestructibleTreeState::Bending) {
                    ioSettings.mCombinedRestitution = 0.0f;
                }
            }

            std::lock_guard<std::mutex> lock(owner->tree_contact_mutex);
            owner->pending_tree_contacts.push_back(ev);
        }

        void OnContactAdded(
            const JPH::Body& inBody1,
            const JPH::Body& inBody2,
            const JPH::ContactManifold& inManifold,
            JPH::ContactSettings& ioSettings
        ) override {
            handleContact(inBody1, inBody2, inManifold, ioSettings, true);
        }

        void OnContactPersisted(
            const JPH::Body& inBody1,
            const JPH::Body& inBody2,
            const JPH::ContactManifold& inManifold,
            JPH::ContactSettings& ioSettings
        ) override {
            handleContact(inBody1, inBody2, inManifold, ioSettings, false);
        }
    };

    TreeContactListener tree_contact_listener{};
    class WheelBodyFilter final : public JPH::BodyFilter {
    public:
        const Impl* owner = nullptr;
        bool ShouldCollide(const JPH::BodyID& inBodyID) const override {
            if (!owner) {
                return true;
            }
            if (inBodyID == owner->chassis_body_id) {
                return false;
            }
            if (!owner->rear_chassis_body_id.IsInvalid() && inBodyID == owner->rear_chassis_body_id) {
                return false;
            }
            return true;
        }
        bool ShouldCollideLocked(const JPH::Body& inBody) const override {
            if (!owner) {
                return true;
            }
            const JPH::BodyID id = inBody.GetID();
            if (id == owner->chassis_body_id ||
                (!owner->rear_chassis_body_id.IsInvalid() && id == owner->rear_chassis_body_id)) {
                return false;
            }
            return inBody.GetUserData() < kUserDataTreeBase;
        }
    };
    WheelBodyFilter wheel_body_filter{};
    std::mutex tree_contact_mutex;
    std::vector<TreeContactEvent> pending_tree_contacts;
    std::vector<PendingVehicleImpactEvent> pending_damage_impacts;
    std::vector<TreeContactEvent> scratch_tree_contacts;
    std::vector<PendingVehicleImpactEvent> scratch_damage_impacts;
    VehicleDamageState damage_state{};
    VehicleDamageTracker damage_tracker{};

    void resetDamage() noexcept {
        damage_tracker.reset(damage_state);
        std::lock_guard<std::mutex> lock(tree_contact_mutex);
        pending_damage_impacts.clear();
    }

    void applyDamageImpact(const PendingVehicleImpactEvent& ev) noexcept {
        damage_tracker.applyImpact(
            damage_state,
            ev,
            chassis_mass_kg,
            chassis_config.half_extents[0],
            is_tracked,
            initial_vehicle_config.has_value() ? &(*initial_vehicle_config) : nullptr,
            wheel_radii
        );
    }
    DestructibleTreeSystem tree_system{};
    JPH::Vec3 last_substep_drive_force_xz = JPH::Vec3::sZero();
    JPH::Vec3 smoothed_drive_force_xz = JPH::Vec3::sZero();

    std::array<float, 4> prev_wheel_lengths{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> last_wheel_velocities{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> last_wheel_forces{0.0f, 0.0f, 0.0f, 0.0f};
    bool has_prev_wheel_lengths = false;
    JPH::Vec3 prev_chassis_vel = JPH::Vec3::sZero();
    bool has_prev_chassis_vel = false;
    float last_lateral_accel_mps2 = 0.0f;

    struct RenderPoseSnapshot {
        JPH::RVec3 chassis_pos = JPH::RVec3::sZero();
        JPH::Quat chassis_rot = JPH::Quat::sIdentity();
        JPH::RVec3 rear_chassis_pos = JPH::RVec3::sZero();
        JPH::Quat rear_chassis_rot = JPH::Quat::sIdentity();
        std::array<JPH::RVec3, 4> wheel_pos{
            JPH::RVec3::sZero(), JPH::RVec3::sZero(),
            JPH::RVec3::sZero(), JPH::RVec3::sZero()
        };
        std::array<JPH::Quat, 4> wheel_rot{
            JPH::Quat::sIdentity(), JPH::Quat::sIdentity(),
            JPH::Quat::sIdentity(), JPH::Quat::sIdentity()
        };
        bool valid = false;
    };
    RenderPoseSnapshot prev_render_pose{};
    RenderPoseSnapshot curr_render_pose{};
    bool in_step_frame = false;

    void captureRenderPose(RenderPoseSnapshot& out) const noexcept {
        out.valid = false;
        if (!physics_system || chassis_body_id.IsInvalid()) {
            return;
        }
        const JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        bodyInterface.GetPositionAndRotation(chassis_body_id, out.chassis_pos, out.chassis_rot);
        out.chassis_rot = out.chassis_rot.Normalized();
        if (is_articulated && !rear_chassis_body_id.IsInvalid()) {
            bodyInterface.GetPositionAndRotation(rear_chassis_body_id, out.rear_chassis_pos, out.rear_chassis_rot);
            out.rear_chassis_rot = out.rear_chassis_rot.Normalized();
        } else {
            out.rear_chassis_pos = out.chassis_pos;
            out.rear_chassis_rot = out.chassis_rot;
        }
        const std::size_t wc = totalWheelCount();
        for (std::size_t i = 0; i < 4 && i < wc; ++i) {
            const JPH::RMat44 wMat = getWheelWorldTransform(i);
            out.wheel_pos[i] = wMat.GetTranslation();
            out.wheel_rot[i] = wMat.GetQuaternion().Normalized();
        }
        out.valid = true;
    }

    void syncRenderPosesToCurrent() noexcept {
        captureRenderPose(curr_render_pose);
        prev_render_pose = curr_render_pose;
    }
    float target_steering_input = 0.0f;
    float current_steering_input = 0.0f;
    float steering_rise_rate_per_sec = 1.5f;
    float steering_return_rate_per_sec = 2.0f;
    float steering_full_authority_speed_mps = 2.0f;
    float steering_high_speed_mps = 14.0f;
    float steering_high_speed_scale = 0.25f;
    float target_drive_input = 0.0f;
    float current_forward_input = 0.0f;
    float current_brake_input = 0.0f;
    float target_hand_brake_input = 0.0f;
    float current_hand_brake_input = 0.0f;
    bool low_range_enabled = false;
    bool four_wheel_drive_enabled = false;
    bool diff_locks_enabled = false;
    float reverse_throttle_scale = 0.55f;
    float throttle_rise_rate_per_sec = 2.5f;
    float throttle_release_rate_per_sec = 4.0f;
    float brake_rate_per_sec = 5.0f;
    float direction_switch_speed_threshold_mps = 0.4f;
    float pre_simulation_move_speed_mps = 6.0f;
    float pre_simulation_yaw_speed_deg_per_sec = 90.0f;
    float rolling_resistance_coeff = 0.045f;
    float rolling_resistance_blend_speed_mps = 0.15f;
    float chassis_mass_kg = 1900.0f;
    bool has_started_simulation = false;
    bool placement_mode_active = true;
    std::optional<VehicleSuspensionConfig> initial_vehicle_config;

    bool runtime_acquired = false;
    offroad::world::TireTrackSystem* tire_track_system = nullptr;
    std::optional<offroad::world::TerrainData> terrain_data;
    ChassisBodyConfig chassis_config{};
    std::array<float, 4> wheel_radii{0.389f, 0.389f, 0.389f, 0.389f};
    std::array<float, 4> wheel_base_attachment_y{0.670f, 0.670f, 0.670f, 0.670f};
    std::array<float, 4> wheel_base_damping_ratio{0.78f, 0.78f, 0.78f, 0.78f};
    std::array<float, 4> wheel_sand_factor{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_snow_depth_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_snow_compaction{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_snow_wetness{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_belly_unload{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_longitudinal_force_n{0.0f, 0.0f, 0.0f, 0.0f};
    ForceBudgetTelemetry last_force_budget{};
    std::array<bool, 4> wheel_has_last_snow_carve{false, false, false, false};
    std::array<std::array<float, 2>, 4> wheel_last_snow_carve_xz{{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}}};
    bool snow_actively_plowing = false;
    bool snow_reverse_plowing = false;
    bool snow_underbody_stuck = false;
    float snow_bumper_pile_m3 = 0.0f;
    float snow_bumper_cutting_m = 0.0f;
    float snow_spray_speed_mps = 0.0f;
    std::array<float, 3> snow_corner_left_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> snow_corner_right_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> snow_spray_dir_left_xz{-0.85f, 0.0f, -0.52f};
    std::array<float, 3> snow_spray_dir_right_xz{0.85f, 0.0f, -0.52f};
    std::array<float, 4> wheel_extra_sinkage_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_own_sinkage_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_sinkage_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_dig_rate_mps{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<bool, 4> wheel_on_ice{false, false, false, false};
    std::array<bool, 4> wheel_submerged{false, false, false, false};
    std::array<bool, 4> wheel_frozen{false, false, false, false};
    std::array<float, 4> wheel_ice_entrapment{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_base_max_steer_rad{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_locked_steer_rad{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_locked_angle_rad{0.0f, 0.0f, 0.0f, 0.0f};
    bool chassis_submerged = false;
    float ice_entrapment = 0.0f;
    offroad::world::LagoonIceSystem* ice_system = nullptr;
    offroad::world::SnowAccumulationSystem* snow_system = nullptr;
    std::array<JPH::BodyID, 5> ice_support_pad_ids{};
    std::array<bool, 5> ice_pad_parked{true, true, true, true, true};
    bool has_pending_ice_break = false;
    std::array<float, 2> pending_ice_break_xz{0.0f, 0.0f};
    WaterPhysicsConfig water_config{};
    WaterInteractionSample water_interaction{};

    void destroyVehicleAndChassis() noexcept {
        if (tire_track_system) {
            tire_track_system->reset();
        }
        water_interaction = WaterInteractionSample{};
        wheel_sand_factor.fill(0.0f);
        wheel_snow_depth_m.fill(0.0f);
        wheel_snow_compaction.fill(0.0f);
        wheel_snow_wetness.fill(0.0f);
        wheel_belly_unload.fill(0.0f);
        wheel_has_last_snow_carve.fill(false);
        snow_actively_plowing = false;
        snow_reverse_plowing = false;
        snow_underbody_stuck = false;
        snow_bumper_pile_m3 = 0.0f;
        snow_bumper_cutting_m = 0.0f;
        snow_spray_speed_mps = 0.0f;
        wheel_extra_sinkage_m.fill(0.0f);
        wheel_own_sinkage_m.fill(0.0f);
        wheel_sinkage_m.fill(0.0f);
        wheel_dig_rate_mps.fill(0.0f);
        wheel_on_ice.fill(false);
        wheel_submerged.fill(false);
        wheel_frozen.fill(false);
        wheel_ice_entrapment.fill(0.0f);
        wheel_locked_steer_rad.fill(0.0f);
        wheel_locked_angle_rad.fill(0.0f);
        chassis_submerged = false;
        ice_entrapment = 0.0f;
        has_pending_ice_break = false;
        low_range_enabled = false;
        four_wheel_drive_enabled = false;
        diff_locks_enabled = false;
        prev_wheel_lengths.fill(0.0f);
        last_wheel_velocities.fill(0.0f);
        last_wheel_forces.fill(0.0f);
        has_prev_wheel_lengths = false;
        prev_chassis_vel = JPH::Vec3::sZero();
        has_prev_chassis_vel = false;
        last_lateral_accel_mps2 = 0.0f;
        last_substep_drive_force_xz = JPH::Vec3::sZero();
        smoothed_drive_force_xz = JPH::Vec3::sZero();
        {
            std::lock_guard<std::mutex> lock(tree_contact_mutex);
            pending_tree_contacts.clear();
        }
        prev_render_pose = RenderPoseSnapshot{};
        curr_render_pose = RenderPoseSnapshot{};
        target_steering_input = 0.0f;
        current_steering_input = 0.0f;
        target_drive_input = 0.0f;
        current_forward_input = 0.0f;
        current_brake_input = 0.0f;
        target_hand_brake_input = 0.0f;
        current_hand_brake_input = 0.0f;
        has_started_simulation = false;
        placement_mode_active = true;
        if (!physics_system) {
            return;
        }
        if (articulation_constraint) {
            physics_system->RemoveConstraint(articulation_constraint.GetPtr());
            articulation_constraint = nullptr;
        }
        articulation_group_filter = nullptr;
        is_articulated = false;
        is_tracked = false;
        is_walker = false;
        pending_walker_foot_events.clear();
        walker_last_compaction.fill(0.0f);
        walker_water_submersion_m.fill(0.0f);
        walker_leg_ice_freeze.fill(0.0f);
        walker_leg_frozen.fill(false);
        walker_leg_has_anchor.fill(false);
        walker_leg_frozen_anchor.fill({0.0f, 0.0f, 0.0f});
        walker_leg_ice_pull_n.fill(0.0f);
        walker_leg_ice_stress.fill(0.0f);
        walker_belly_ice_freeze = 0.0f;
        walker_belly_frozen = false;
        walker_belly_has_anchor = false;
        walker_belly_frozen_anchor = {0.0f, 0.0f, 0.0f};
        walker_belly_ice_stress = 0.0f;
        walker_ice_break_charge = 0.0f;
        track_linear_vel_mps.fill(0.0f);
        track_scroll_dist_m.fill(0.0f);
        track_ratio = {1.0f, 1.0f};
        track_wheel_forces.fill(0.0f);
        track_wheel_lengths.fill(0.0f);
        track_low_gear_hold = false;
        tracked_plow_drag_smooth_n = 0.0f;
        tracked_strip_has_anchor.fill(false);
        if (rear_vehicle_constraint) {
            physics_system->RemoveStepListener(rear_vehicle_constraint.GetPtr());
            physics_system->RemoveConstraint(rear_vehicle_constraint.GetPtr());
            rear_vehicle_constraint = nullptr;
        }
        if (vehicle_constraint) {
            physics_system->RemoveStepListener(vehicle_constraint.GetPtr());
            physics_system->RemoveConstraint(vehicle_constraint.GetPtr());
            vehicle_constraint = nullptr;
        }
        vehicle_collision_tester = nullptr;
        JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        if (!rear_chassis_body_id.IsInvalid()) {
            bodyInterface.RemoveBody(rear_chassis_body_id);
            bodyInterface.DestroyBody(rear_chassis_body_id);
            rear_chassis_body_id = JPH::BodyID();
        }
        if (!chassis_body_id.IsInvalid()) {
            bodyInterface.RemoveBody(chassis_body_id);
            bodyInterface.DestroyBody(chassis_body_id);
            chassis_body_id = JPH::BodyID();
        }
        for (std::size_t i = 0; i < ice_support_pad_ids.size(); ++i) {
            const JPH::BodyID padId = ice_support_pad_ids[i];
            if (!padId.IsInvalid() && !ice_pad_parked[i]) {
                bodyInterface.SetPosition(padId, JPH::RVec3(0.0, -1000.0, 0.0), JPH::EActivation::DontActivate);
                ice_pad_parked[i] = true;
            }
        }
    }

    void destroyStaticPropColliders() noexcept {
        if (!physics_system || static_prop_body_ids.empty()) {
            static_prop_body_ids.clear();
            return;
        }
        JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        for (const JPH::BodyID id : static_prop_body_ids) {
            if (!id.IsInvalid()) {
                bodyInterface.RemoveBody(id);
                bodyInterface.DestroyBody(id);
            }
        }
        static_prop_body_ids.clear();
    }

    void destroyDestructibleTrees() noexcept {
        {
            std::lock_guard<std::mutex> lock(tree_contact_mutex);
            pending_tree_contacts.clear();
        }
        tree_system.destroyAll(physics_system.get());
    }

    ~Impl() {
        // Non-owning observer pointers must not be dereferenced during destruction.
        tire_track_system = nullptr;
        ice_system = nullptr;
        snow_system = nullptr;
        if (physics_system) {
            physics_system->SetContactListener(nullptr);
            destroyVehicleAndChassis();
            destroyStaticPropColliders();
            destroyDestructibleTrees();
            JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
            for (std::size_t i = 0; i < ice_support_pad_ids.size(); ++i) {
                JPH::BodyID& padId = ice_support_pad_ids[i];
                if (!padId.IsInvalid()) {
                    bodyInterface.RemoveBody(padId);
                    bodyInterface.DestroyBody(padId);
                    padId = JPH::BodyID();
                }
                ice_pad_parked[i] = true;
            }
            if (!terrain_body_id.IsInvalid()) {
                bodyInterface.RemoveBody(terrain_body_id);
                bodyInterface.DestroyBody(terrain_body_id);
                terrain_body_id = JPH::BodyID();
            }
            physics_system.reset();
        }
        job_system.reset();
        temp_allocator.reset();
        if (runtime_acquired) {
            releaseJoltRuntime();
            runtime_acquired = false;
        }
    }
};

std::optional<PhysicsWorld> PhysicsWorld::create(
    const PhysicsConfig& config,
    std::string& error
) {
    if (!std::isfinite(config.fixed_timestep_seconds) || config.fixed_timestep_seconds <= 0.0f) {
        error = "PhysicsConfig fixed_timestep_seconds must be finite and > 0.";
        return std::nullopt;
    }
    if (!std::isfinite(config.max_frame_delta_seconds) || config.max_frame_delta_seconds <= 0.0f) {
        error = "PhysicsConfig max_frame_delta_seconds must be finite and > 0.";
        return std::nullopt;
    }
    if (config.max_substeps_per_frame == 0) {
        error = "PhysicsConfig max_substeps_per_frame must be > 0.";
        return std::nullopt;
    }

    auto impl = std::make_unique<Impl>();
    impl->config = config;
    impl->paused = config.start_paused;

    acquireJoltRuntime();
    impl->runtime_acquired = true;

    constexpr JPH::uint cTempAllocatorBytes = 10 * 1024 * 1024;
    impl->temp_allocator = std::make_unique<JPH::TempAllocatorImpl>(cTempAllocatorBytes);

    const unsigned hwThreads = std::thread::hardware_concurrency();
    const int workerCount = std::max(1, static_cast<int>(hwThreads > 1 ? hwThreads - 1 : 1));
    impl->job_system = std::make_unique<JPH::JobSystemThreadPool>(
        JPH::cMaxPhysicsJobs,
        JPH::cMaxPhysicsBarriers,
        workerCount
    );

    constexpr JPH::uint cMaxBodies = 1024;
    constexpr JPH::uint cNumBodyMutexes = 0;
    constexpr JPH::uint cMaxBodyPairs = 1024;
    constexpr JPH::uint cMaxContactConstraints = 1024;

    impl->physics_system = std::make_unique<JPH::PhysicsSystem>();
    impl->physics_system->Init(
        cMaxBodies,
        cNumBodyMutexes,
        cMaxBodyPairs,
        cMaxContactConstraints,
        impl->broad_phase_layer_interface,
        impl->object_vs_broad_phase_filter,
        impl->object_vs_object_filter
    );

    impl->physics_system->SetGravity(
        JPH::Vec3(config.gravity[0], config.gravity[1], config.gravity[2])
    );
    impl->tree_contact_listener.owner = impl.get();
    impl->physics_system->SetContactListener(&impl->tree_contact_listener);

    error.clear();
    return PhysicsWorld(std::move(impl));
}

PhysicsWorld::PhysicsWorld(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

PhysicsWorld::~PhysicsWorld() = default;

PhysicsWorld::PhysicsWorld(PhysicsWorld&& other) noexcept = default;
PhysicsWorld& PhysicsWorld::operator=(PhysicsWorld&& other) noexcept = default;

bool PhysicsWorld::createTerrainCollider(
    const offroad::world::TerrainData& terrain,
    std::string& error
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create terrain collider: PhysicsWorld is not initialized.";
        return false;
    }
    if (!terrain.isValid()) {
        error = "Cannot create terrain collider: TerrainData is invalid.";
        return false;
    }
    if (terrain.config.sample_count_x != terrain.config.sample_count_z) {
        error = "Cannot create terrain collider: Jolt HeightFieldShape requires square grid (sample_count_x == sample_count_z).";
        return false;
    }

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    if (!impl_->terrain_body_id.IsInvalid()) {
        bodyInterface.RemoveBody(impl_->terrain_body_id);
        bodyInterface.DestroyBody(impl_->terrain_body_id);
        impl_->terrain_body_id = JPH::BodyID();
    }

    const JPH::Vec3 offset(terrain.config.origin_x, 0.0f, terrain.config.origin_z);
    const JPH::Vec3 scale(terrain.config.cell_size, 1.0f, terrain.config.cell_size);
    const JPH::uint32 sampleCount = terrain.config.sample_count_x;

    JPH::HeightFieldShapeSettings heightFieldSettings(
        terrain.heights.data(),
        offset,
        scale,
        sampleCount
    );
    heightFieldSettings.SetEmbedded();

    const JPH::ShapeSettings::ShapeResult shapeResult = heightFieldSettings.Create();
    if (shapeResult.HasError()) {
        error = std::string("Jolt HeightFieldShape creation failed: ") + shapeResult.GetError().c_str();
        return false;
    }

    JPH::BodyCreationSettings bodySettings(
        shapeResult.Get(),
        JPH::RVec3::sZero(),
        JPH::Quat::sIdentity(),
        JPH::EMotionType::Static,
        Layers::NON_MOVING
    );
    bodySettings.mFriction = 0.68f;
    bodySettings.mRestitution = 0.0f;

    const JPH::Body* terrainBody = bodyInterface.CreateBody(bodySettings);
    if (!terrainBody) {
        error = "Jolt CreateBody failed for terrain collider.";
        return false;
    }

    impl_->terrain_body_id = terrainBody->GetID();
    impl_->terrain_data = terrain;
    bodyInterface.AddBody(impl_->terrain_body_id, JPH::EActivation::DontActivate);
    impl_->physics_system->OptimizeBroadPhase();

    error.clear();
    return true;
}

bool PhysicsWorld::createChassisBody(
    const ChassisBodyConfig& config,
    std::string& error
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create chassis body: PhysicsWorld is not initialized.";
        return false;
    }
    if (config.half_extents[0] <= 0.0f || config.half_extents[1] <= 0.0f || config.half_extents[2] <= 0.0f) {
        error = "Cannot create chassis body: half_extents must all be > 0.";
        return false;
    }
    if (!std::isfinite(config.mass_kg) || config.mass_kg <= 0.0f) {
        error = "Cannot create chassis body: mass_kg must be finite and > 0.";
        return false;
    }

    impl_->destroyVehicleAndChassis();
    return buildChassisBody(
        *impl_->physics_system,
        config,
        impl_->chassis_body_id,
        impl_->chassis_config,
        error
    );
}

bool PhysicsWorld::createSuspendedVehicle(
    const VehicleSuspensionConfig& config,
    std::string& error
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create suspended vehicle: PhysicsWorld is not initialized.";
        return false;
    }

    if (config.is_walker) {
        impl_->destroyVehicleAndChassis();

        const JPH::Vec3 halfExtents(
            config.chassis.half_extents[0],
            config.chassis.half_extents[1],
            config.chassis.half_extents[2]
        );
        JPH::RefConst<JPH::Shape> boxShape = new JPH::BoxShape(halfExtents);
        const JPH::Vec3 centerOffset(0.0f, config.chassis.center_offset_y, 0.0f);
        JPH::RefConst<JPH::Shape> shiftedShape =
            new JPH::RotatedTranslatedShape(centerOffset, JPH::Quat::sIdentity(), boxShape.GetPtr());
        const JPH::Vec3 comOffset(0.0f, config.chassis.com_offset_y, 0.0f);
        JPH::RefConst<JPH::Shape> chassisShape =
            new JPH::OffsetCenterOfMassShape(shiftedShape.GetPtr(), comOffset - centerOffset);

        JPH::BodyCreationSettings bcs(
            chassisShape.GetPtr(),
            JPH::RVec3(
                config.chassis.initial_position[0],
                config.chassis.initial_position[1],
                config.chassis.initial_position[2]
            ),
            JPH::Quat::sIdentity(),
            JPH::EMotionType::Dynamic,
            Layers::MOVING
        );
        bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        bcs.mMassPropertiesOverride.mMass = config.chassis.mass_kg;
        bcs.mFriction = 0.7f;
        bcs.mRestitution = 0.05f;
        bcs.mAllowSleeping = false;
        bcs.mUserData = kUserDataChassis;

        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        const JPH::BodyID bodyId = bodyInterface.CreateAndAddBody(bcs, JPH::EActivation::Activate);
        if (bodyId.IsInvalid()) {
            error = "Failed to create QuadWalker chassis body.";
            return false;
        }

        impl_->chassis_body_id = bodyId;
        impl_->chassis_config = config.chassis;
        impl_->chassis_mass_kg = config.chassis.mass_kg;
        impl_->is_walker = true;
        impl_->is_tracked = false;
        impl_->is_articulated = false;
        impl_->four_wheel_drive_enabled = true;
        impl_->diff_locks_enabled = true;
        impl_->last_wheel_velocities.fill(0.0f);
        impl_->last_wheel_forces.fill(0.0f);
        impl_->prev_chassis_vel = JPH::Vec3::sZero();
        impl_->has_prev_chassis_vel = false;
        impl_->last_lateral_accel_mps2 = 0.0f;
        impl_->target_steering_input = 0.0f;
        impl_->current_steering_input = 0.0f;
        impl_->target_drive_input = 0.0f;
        impl_->current_forward_input = 0.0f;
        impl_->current_brake_input = 0.0f;
        impl_->target_hand_brake_input = 0.0f;
        impl_->current_hand_brake_input = 0.0f;
        impl_->steering_rise_rate_per_sec = config.steering_rise_rate_per_sec;
        impl_->steering_return_rate_per_sec = config.steering_return_rate_per_sec;
        impl_->throttle_rise_rate_per_sec = config.throttle_rise_rate_per_sec;
        impl_->throttle_release_rate_per_sec = config.throttle_release_rate_per_sec;
        impl_->brake_rate_per_sec = config.brake_rate_per_sec;
        impl_->pre_simulation_move_speed_mps = config.pre_simulation_move_speed_mps;
        impl_->pre_simulation_yaw_speed_deg_per_sec = config.pre_simulation_yaw_speed_deg_per_sec;
        impl_->has_started_simulation = false;
        impl_->placement_mode_active = impl_->paused;
        impl_->initial_vehicle_config = config;
        impl_->syncRenderPosesToCurrent();
        impl_->walker_controller.reset(chassisWorldMatrix());
        error.clear();
        return true;
    }

    impl_->wheel_body_filter.owner = impl_.get();
    const VehicleRigRuntimeState runtime{
        &impl_->wheel_body_filter,
        &impl_->wheel_sand_factor,
        &impl_->wheel_frozen,
        &impl_->wheel_on_ice,
        &impl_->wheel_snow_depth_m,
        &impl_->wheel_snow_compaction,
        &impl_->wheel_snow_wetness,
        &impl_->wheel_belly_unload,
        &impl_->wheel_radii,
        &impl_->wheel_locked_steer_rad,
        &impl_->wheel_locked_angle_rad,
        &impl_->diff_locks_enabled,
        &impl_->four_wheel_drive_enabled,
        &impl_->low_range_enabled,
        &impl_->current_forward_input,
        &impl_->chassis_mass_kg,
        &impl_->last_substep_drive_force_xz,
        &impl_->vehicle_constraint
    };

    VehicleRigBuildResult rig{};
    bool didDestroyExisting = false;
    const bool built = buildSuspendedVehicleRig(
        *impl_->physics_system,
        config,
        runtime,
        [this]() { impl_->destroyVehicleAndChassis(); },
        rig,
        didDestroyExisting,
        error
    );

    if (didDestroyExisting) {
        impl_->chassis_body_id = rig.chassis_body_id;
        impl_->rear_chassis_body_id = rig.rear_chassis_body_id;
        impl_->articulation_group_filter = rig.articulation_group_filter;
        impl_->articulation_constraint = rig.articulation_constraint;
        impl_->vehicle_collision_tester = rig.vehicle_collision_tester;
        impl_->vehicle_constraint = rig.vehicle_constraint;
        impl_->rear_vehicle_constraint = rig.rear_vehicle_constraint;
        impl_->is_articulated = rig.is_articulated;
        impl_->max_articulation_steer_rad = rig.max_articulation_steer_rad;
        impl_->max_articulation_roll_rad = rig.max_articulation_roll_rad;
        impl_->articulation_hinge_y_m = rig.articulation_hinge_y_m;
        impl_->is_tracked = rig.is_tracked;
        impl_->track_wheel_radius_m = rig.track_wheel_radius_m;
        impl_->track_gauge_half_x_m = rig.track_gauge_half_x_m;
        impl_->track_width_m = rig.track_width_m;
        impl_->track_contact_length_m = rig.track_contact_length_m;
        impl_->chassis_config = rig.chassis_config;
        impl_->wheel_radii = rig.wheel_radii;
        impl_->wheel_base_attachment_y = rig.wheel_base_attachment_y;
        impl_->wheel_base_damping_ratio = rig.wheel_base_damping_ratio;
        impl_->wheel_base_max_steer_rad = rig.wheel_base_max_steer_rad;
        impl_->prev_wheel_lengths = rig.prev_wheel_lengths;
        impl_->has_prev_wheel_lengths = rig.has_prev_wheel_lengths;
    }

    if (!built) {
        return false;
    }

    if (impl_->is_tracked) {
        impl_->track_linear_vel_mps.fill(0.0f);
        impl_->track_scroll_dist_m.fill(0.0f);
        impl_->track_ratio = {1.0f, 1.0f};
        impl_->track_wheel_forces.fill(0.0f);
        impl_->track_wheel_lengths.fill(0.0f);
    }

    impl_->last_wheel_velocities.fill(0.0f);
    impl_->last_wheel_forces.fill(0.0f);
    impl_->prev_chassis_vel = JPH::Vec3::sZero();
    impl_->has_prev_chassis_vel = false;
    impl_->last_lateral_accel_mps2 = 0.0f;
    impl_->target_steering_input = 0.0f;
    impl_->current_steering_input = 0.0f;
    impl_->target_drive_input = 0.0f;
    impl_->current_forward_input = 0.0f;
    impl_->current_brake_input = 0.0f;
    impl_->target_hand_brake_input = 0.0f;
    impl_->current_hand_brake_input = 0.0f;
    impl_->steering_rise_rate_per_sec = config.steering_rise_rate_per_sec;
    impl_->steering_return_rate_per_sec = config.steering_return_rate_per_sec;
    impl_->steering_full_authority_speed_mps = config.steering_full_authority_speed_mps;
    impl_->steering_high_speed_mps = config.steering_high_speed_mps;
    impl_->steering_high_speed_scale = config.steering_high_speed_scale;
    impl_->reverse_throttle_scale = config.reverse_throttle_scale;
    impl_->throttle_rise_rate_per_sec = config.throttle_rise_rate_per_sec;
    impl_->throttle_release_rate_per_sec = config.throttle_release_rate_per_sec;
    impl_->brake_rate_per_sec = config.brake_rate_per_sec;
    impl_->direction_switch_speed_threshold_mps = config.direction_switch_speed_threshold_mps;
    impl_->pre_simulation_move_speed_mps = config.pre_simulation_move_speed_mps;
    impl_->pre_simulation_yaw_speed_deg_per_sec = config.pre_simulation_yaw_speed_deg_per_sec;
    impl_->rolling_resistance_coeff = config.rolling_resistance_coeff;
    impl_->rolling_resistance_blend_speed_mps = config.rolling_resistance_blend_speed_mps;
    impl_->chassis_mass_kg = config.chassis.mass_kg;
    impl_->wheel_frozen.fill(false);
    impl_->wheel_ice_entrapment.fill(0.0f);
    impl_->wheel_locked_steer_rad.fill(0.0f);
    impl_->wheel_locked_angle_rad.fill(0.0f);
    impl_->has_started_simulation = false;
    impl_->placement_mode_active = impl_->paused;
    if (impl_->is_tracked) {
        impl_->four_wheel_drive_enabled = true;
        impl_->diff_locks_enabled = true;
    }
    impl_->initial_vehicle_config = config;
    impl_->syncRenderPosesToCurrent();

    error.clear();
    return true;
}

bool PhysicsWorld::createStaticPropCollider(
    const std::vector<offroad::assets::AssetColliderPart>& colliders,
    const std::array<float, 3>& worldPosition,
    const std::array<float, 4>& worldRotationQuat,
    std::string& error,
    float friction,
    float restitution
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create static prop collider: PhysicsWorld is not initialized.";
        return false;
    }
    JPH::RefConst<JPH::Shape> shape;
    if (!buildJoltShapeFromColliders(colliders, true, shape, error)) {
        return false;
    }
    JPH::Quat rot(worldRotationQuat[0], worldRotationQuat[1], worldRotationQuat[2], worldRotationQuat[3]);
    if (rot.LengthSq() < 1.0e-8f) {
        rot = JPH::Quat::sIdentity();
    } else {
        rot = rot.Normalized();
    }
    JPH::BodyCreationSettings bodySettings(
        shape,
        JPH::RVec3(worldPosition[0], worldPosition[1], worldPosition[2]),
        rot,
        JPH::EMotionType::Static,
        Layers::NON_MOVING
    );
    bodySettings.mFriction = friction;
    bodySettings.mRestitution = restitution;

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::Body* body = bodyInterface.CreateBody(bodySettings);
    if (!body) {
        error = "Jolt CreateBody failed for static prop collider.";
        return false;
    }
    const JPH::BodyID id = body->GetID();
    bodyInterface.AddBody(id, JPH::EActivation::DontActivate);
    impl_->static_prop_body_ids.push_back(id);
    impl_->physics_system->OptimizeBroadPhase();
    error.clear();
    return true;
}

void PhysicsWorld::clearStaticPropColliders() noexcept {
    if (!impl_) {
        return;
    }
    impl_->destroyStaticPropColliders();
    if (impl_->physics_system) {
        impl_->physics_system->OptimizeBroadPhase();
    }
}

std::size_t PhysicsWorld::staticPropColliderCount() const noexcept {
    return impl_ ? impl_->static_prop_body_ids.size() : 0;
}

bool PhysicsWorld::raycast(
    const std::array<float, 3>& origin,
    const std::array<float, 3>& directionAndLength,
    float& outFraction
) const noexcept {
    outFraction = 1.0f;
    if (!impl_ || !impl_->physics_system) {
        return false;
    }
    const JPH::RRayCast ray(
        JPH::RVec3(origin[0], origin[1], origin[2]),
        JPH::Vec3(directionAndLength[0], directionAndLength[1], directionAndLength[2])
    );
    JPH::RayCastResult hit;
    if (impl_->physics_system->GetNarrowPhaseQuery().CastRay(ray, hit)) {
        outFraction = hit.mFraction;
        return true;
    }
    return false;
}

PhysicsStepResult PhysicsWorld::stepFrame(float frameDeltaSeconds) {
    PhysicsStepResult result{};
    if (!impl_ || !impl_->physics_system) {
        result.step_succeeded = false;
        return result;
    }

    if (impl_->paused) {
        impl_->accumulator = 0.0f;
        return result;
    }

    const float clamped = (std::isfinite(frameDeltaSeconds) && frameDeltaSeconds > 0.0f)
        ? std::min(frameDeltaSeconds, impl_->config.max_frame_delta_seconds)
        : 0.0f;
    result.clamped_delta_seconds = clamped;
    impl_->accumulator += clamped;

    const float fixedDt = impl_->config.fixed_timestep_seconds;
    struct ScopedStepFrameFlag {
        bool& flag;
        explicit ScopedStepFrameFlag(bool& f) noexcept : flag(f) { flag = true; }
        ~ScopedStepFrameFlag() noexcept { flag = false; }
    } stepFrameGuard(impl_->in_step_frame);
    while (impl_->accumulator >= fixedDt &&
           result.substeps_executed < impl_->config.max_substeps_per_frame) {
        if (!impl_->curr_render_pose.valid) {
            impl_->syncRenderPosesToCurrent();
        }
        impl_->prev_render_pose = impl_->curr_render_pose;
        if (!stepFixed(fixedDt)) {
            result.step_succeeded = false;
            return result;
        }
        impl_->captureRenderPose(impl_->curr_render_pose);
        impl_->accumulator -= fixedDt;
        ++result.substeps_executed;
    }

    // Discard excess accumulated time if we hit max_substeps_per_frame to prevent spiral of death.
    if (result.substeps_executed == impl_->config.max_substeps_per_frame &&
        impl_->accumulator >= fixedDt) {
        impl_->accumulator = std::fmod(impl_->accumulator, fixedDt);
    }

    return result;
}

bool PhysicsWorld::stepFixed(float dt) {
    if (!impl_ || !impl_->physics_system || !impl_->temp_allocator || !impl_->job_system) {
        return false;
    }
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return false;
    }

    if (impl_->is_walker && !impl_->chassis_body_id.IsInvalid()) {
        auto ramp = [](float current, float target, float rate, float stepDt) noexcept -> float {
            const float delta = target - current;
            const float maxStep = rate * stepDt;
            if (std::abs(delta) <= maxStep) {
                return target;
            }
            return current + (delta > 0.0f ? maxStep : -maxStep);
        };
        const float steerRate = (std::abs(impl_->target_steering_input) > std::abs(impl_->current_steering_input))
            ? impl_->steering_rise_rate_per_sec
            : impl_->steering_return_rate_per_sec;
        impl_->current_steering_input = ramp(impl_->current_steering_input, impl_->target_steering_input, steerRate * 2.0f, dt);
        const float driveRate = (std::abs(impl_->target_drive_input) > std::abs(impl_->current_forward_input))
            ? impl_->throttle_rise_rate_per_sec
            : impl_->throttle_release_rate_per_sec;
        impl_->current_forward_input = ramp(impl_->current_forward_input, impl_->target_drive_input, driveRate * 2.0f, dt);
        impl_->current_hand_brake_input = ramp(impl_->current_hand_brake_input, impl_->target_hand_brake_input, impl_->brake_rate_per_sec, dt);
        impl_->current_brake_input = (impl_->current_hand_brake_input > 0.1f) ? impl_->current_hand_brake_input : 0.0f;

        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        const JPH::RMat44 wMat = bodyInterface.GetWorldTransform(impl_->chassis_body_id);
        std::array<float, 16> rootMat{};
        for (int col = 0; col < 4; ++col) {
            const JPH::Vec4 c = (col == 3)
                ? JPH::Vec4(wMat.GetTranslation(), 1.0f)
                : wMat.GetColumn4(col);
            rootMat[static_cast<std::size_t>(col * 4 + 0)] = c.GetX();
            rootMat[static_cast<std::size_t>(col * 4 + 1)] = c.GetY();
            rootMat[static_cast<std::size_t>(col * 4 + 2)] = c.GetZ();
            rootMat[static_cast<std::size_t>(col * 4 + 3)] = c.GetW();
        }
        const JPH::Vec3 linVel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        const JPH::Vec3 angVel = bodyInterface.GetAngularVelocity(impl_->chassis_body_id);

        const JPH::IgnoreSingleBodyFilter ignoreChassis(impl_->chassis_body_id);
        const auto& npq = impl_->physics_system->GetNarrowPhaseQuery();
        auto raycastFn = [&](const std::array<float, 3>& origin,
                             const std::array<float, 3>& dirAndLen) -> QuadWalkerRaycastHit {
            QuadWalkerRaycastHit hitOut{};
            const JPH::RRayCast ray(
                JPH::RVec3(origin[0], origin[1], origin[2]),
                JPH::Vec3(dirAndLen[0], dirAndLen[1], dirAndLen[2])
            );
            JPH::RayCastResult hit;
            if (npq.CastRay(ray, hit, {}, {}, ignoreChassis)) {
                hitOut.hit = true;
                const JPH::RVec3 p = ray.GetPointOnRay(hit.mFraction);
                hitOut.position = {
                    static_cast<float>(p.GetX()),
                    static_cast<float>(p.GetY()),
                    static_cast<float>(p.GetZ())
                };
                const float len = std::sqrt(
                    dirAndLen[0] * dirAndLen[0] +
                    dirAndLen[1] * dirAndLen[1] +
                    dirAndLen[2] * dirAndLen[2]
                );
                hitOut.distance_m = hit.mFraction * len;
                JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), hit.mBodyID);
                if (lock.Succeeded()) {
                    const JPH::Vec3 n = lock.GetBody().GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, p);
                    hitOut.normal = {n.GetX(), n.GetY(), n.GetZ()};
                }
            }
            // Thick load-bearing lagoon ice supports walker suspension & foot rays at water_level_y,
            // EXCEPT around legs that are already submerged below the ice surface (so refreezing ice
            // traps submerged legs in place instead of popping them upward onto the sheet).
            if (impl_->water_config.enabled && impl_->ice_system != nullptr) {
                const float iceTopY = impl_->water_config.water_level_y;
                if (origin[1] >= iceTopY && (!hitOut.hit || hitOut.position[1] < iceTopY)) {
                    const auto iceS = impl_->ice_system->sampleAt(origin[0], origin[2]);
                    if (iceS.in_domain && iceS.supportsLoadKg(impl_->chassis_mass_kg)) {
                        bool legAlreadySubmergedHere = false;
                        const auto& curLegs = impl_->walker_controller.legs();
                        for (std::size_t li = 0; li < 4; ++li) {
                            const bool useAnchor = impl_->walker_leg_frozen[li] && impl_->walker_leg_has_anchor[li];
                            const auto& refPos = useAnchor
                                ? impl_->walker_leg_frozen_anchor[li]
                                : curLegs[li].foot_world_sole;
                            const float dx = refPos[0] - origin[0];
                            const float dz = refPos[2] - origin[2];
                            if ((dx * dx + dz * dz) < 0.85f * 0.85f &&
                                (useAnchor || refPos[1] < iceTopY - 0.10f)) {
                                legAlreadySubmergedHere = true;
                                break;
                            }
                        }
                        if (!legAlreadySubmergedHere) {
                            hitOut.hit = true;
                            hitOut.position = {origin[0], iceTopY, origin[2]};
                            hitOut.distance_m = origin[1] - iceTopY;
                            hitOut.normal = {0.0f, 1.0f, 0.0f};
                        }
                    }
                }
            }
            return hitOut;
        };

        QuadWalkerStepInput stepIn{};
        stepIn.chassis_world_matrix = rootMat;
        stepIn.linear_velocity_world = {linVel.GetX(), linVel.GetY(), linVel.GetZ()};
        stepIn.angular_velocity_world = {angVel.GetX(), angVel.GetY(), angVel.GetZ()};
        stepIn.mass_kg = impl_->chassis_mass_kg;
        stepIn.drive_input = impl_->current_forward_input;
        stepIn.steer_input = impl_->current_steering_input;
        stepIn.hand_brake_input = impl_->current_hand_brake_input;
        stepIn.low_range = impl_->low_range_enabled;
        float avgLegSnowDepthM = 0.0f;
        float bellySnowDepthM = 0.0f;
        float aheadSnowDepthM = 0.0f;
        float activeSnowWetness = 0.0f;
        const float rawFwdX = -rootMat[8];
        const float rawFwdZ = -rootMat[10];
        const float rawFwdLen = std::hypot(rawFwdX, rawFwdZ);
        const float travelSign = (impl_->current_forward_input < -0.05f || impl_->target_drive_input < -0.05f) ? -1.0f : 1.0f;
        const float probeDirX = ((rawFwdLen > 1.0e-4f) ? (rawFwdX / rawFwdLen) : 0.0f) * travelSign;
        const float probeDirZ = ((rawFwdLen > 1.0e-4f) ? (rawFwdZ / rawFwdLen) : -1.0f) * travelSign;
        for (std::size_t li = 0; li < 4; ++li) {
            const auto& sole = impl_->walker_controller.legs()[li].foot_world_sole;
            const float sandF = offroad::world::getSandFactor(sole[0], sole[2]);
            const auto snowS = impl_->snow_system
                ? impl_->snow_system->sampleAt(sole[0], sole[2])
                : offroad::world::SnowSample{};
            const float snowDepthM = snowS.effective_depth_m;
            if (impl_->snow_system) {
                // Probe ahead in the travel direction so forward hits fresh snow walls
                // while reversing sees the lower already-cleared trench behind the walker.
                const float legProbeDist = (travelSign > 0.0f) ? 0.75f : 0.45f;
                const float px = sole[0] + probeDirX * legProbeDist;
                const float pz = sole[2] + probeDirZ * legProbeDist;
                const auto aheadS = impl_->snow_system->sampleAt(px, pz);
                const float aheadDepthM = (!aheadS.on_open_water) ? aheadS.effective_depth_m : 0.0f;
                if (aheadDepthM > 0.02f) {
                    float legGroundY = (impl_->terrain_data.has_value() && impl_->terrain_data->isValid())
                        ? impl_->terrain_data->sampleHeight(px, pz)
                        : impl_->walker_controller.legs()[li].contact_point_world[1];
                    if (aheadS.on_ice && impl_->water_config.enabled) {
                        legGroundY = std::max(legGroundY, impl_->water_config.water_level_y);
                    }
                    avgLegSnowDepthM += std::max(0.0f, (legGroundY + aheadDepthM) - sole[1]);
                    activeSnowWetness = std::max(activeSnowWetness, aheadS.wetness);
                }
            }
            float stiff = 1.0f - 0.38f * sandF;
            if (snowDepthM > 0.04f) {
                stiff *= std::clamp(1.0f - snowDepthM * 0.9f, 0.55f, 1.0f);
            }
            stepIn.surface_stiffness[li] = std::clamp(stiff, 0.45f, 1.0f);
            if (impl_->water_config.enabled && impl_->ice_system != nullptr && snowDepthM <= 0.04f) {
                const auto iceS = impl_->ice_system->sampleAt(sole[0], sole[2]);
                stepIn.on_ice[li] = iceS.in_domain && iceS.supportsLoadKg(impl_->chassis_mass_kg) &&
                                    sole[1] >= impl_->water_config.water_level_y - 0.10f;
            }
        }
        avgLegSnowDepthM *= 0.25f;
        if (impl_->snow_system && impl_->snow_system->depthMeters() > 0.02f) {
            const auto visualRootSnow = impl_->walker_controller.applyBodyMotion(rootMat);
            // Forward probes fresh bow snow (+2.10 m); reverse probes the cleared trench (-1.50 m).
            const float hullProbeDist = (travelSign > 0.0f) ? 2.10f : 1.50f;
            const float bx = visualRootSnow[12] + probeDirX * hullProbeDist;
            const float by = visualRootSnow[13] + impl_->walker_controller.geometry().belly_clearance_m;
            const float bz = visualRootSnow[14] + probeDirZ * hullProbeDist;
            const auto bSnowS = impl_->snow_system->sampleAt(bx, bz);
            if (!bSnowS.on_open_water && bSnowS.effective_depth_m > 0.02f) {
                aheadSnowDepthM = bSnowS.effective_depth_m;
                float bGroundY = (impl_->terrain_data.has_value() && impl_->terrain_data->isValid())
                    ? impl_->terrain_data->sampleHeight(bx, bz)
                    : visualRootSnow[13];
                if (bSnowS.on_ice && impl_->water_config.enabled) {
                    bGroundY = std::max(bGroundY, impl_->water_config.water_level_y);
                }
                bellySnowDepthM = std::max(0.0f, (bGroundY + bSnowS.effective_depth_m) - by);
                activeSnowWetness = std::max(activeSnowWetness, bSnowS.wetness);
            }
        }
        stepIn.snow_leg_depth_m = avgLegSnowDepthM;
        stepIn.snow_belly_depth_m = bellySnowDepthM;
        stepIn.snow_ahead_depth_m = aheadSnowDepthM;
        stepIn.snow_wetness = activeSnowWetness;
        stepIn.ice_hold_factor = std::clamp(impl_->ice_entrapment, 0.0f, 1.0f);
        stepIn.belly_frozen_hold = impl_->walker_belly_frozen;
        stepIn.leg_frozen = impl_->walker_leg_frozen;
        stepIn.leg_ice_freeze = impl_->walker_leg_ice_freeze;
        stepIn.leg_has_anchor = impl_->walker_leg_has_anchor;
        stepIn.leg_frozen_anchors = impl_->walker_leg_frozen_anchor;
        stepIn.belly_has_anchor = impl_->walker_belly_has_anchor;
        stepIn.belly_frozen_anchor = impl_->walker_belly_frozen_anchor;
        stepIn.dt = dt;

        const QuadWalkerStepOutput walkerOut = impl_->walker_controller.step(stepIn, raycastFn);
        impl_->walker_leg_ice_pull_n = walkerOut.frozen_leg_pull_forces_n;

        int frozenLegCountNow = 0;
        for (std::size_t li = 0; li < 4; ++li) {
            if (impl_->walker_leg_frozen[li]) {
                ++frozenLegCountNow;
            }
        }
        const bool anyAnchorLocked = (frozenLegCountNow > 0) || impl_->walker_belly_frozen;

        for (std::size_t i = 0; i < 4; ++i) {
            const auto& f = walkerOut.hip_forces_world[i];
            const auto& hp = walkerOut.hip_world_positions[i];
            if (f[0] != 0.0f || f[1] != 0.0f || f[2] != 0.0f) {
                bodyInterface.AddForce(
                    impl_->chassis_body_id,
                    JPH::Vec3(f[0], f[1], f[2]),
                    JPH::RVec3(hp[0], hp[1], hp[2])
                );
            }
        }
        bodyInterface.AddForce(
            impl_->chassis_body_id,
            JPH::Vec3(
                walkerOut.drive_force_world[0] + walkerOut.snow_drag_force_world[0],
                walkerOut.drive_force_world[1] + walkerOut.snow_drag_force_world[1],
                walkerOut.drive_force_world[2] + walkerOut.snow_drag_force_world[2]
            )
        );
        bodyInterface.AddTorque(
            impl_->chassis_body_id,
            JPH::Vec3(
                walkerOut.stabilization_torque_world[0] + walkerOut.yaw_torque_world[0],
                walkerOut.stabilization_torque_world[1] + walkerOut.yaw_torque_world[1],
                walkerOut.stabilization_torque_world[2] + walkerOut.yaw_torque_world[2]
            )
        );
        // Unconditionally stable velocity-space anchor constraint (zero Euler bounce/jitter!).
        if (anyAnchorLocked) {
            const float effDrive = std::max(std::abs(impl_->target_drive_input), std::abs(impl_->target_steering_input));
            const bool isIdleAnchored = (effDrive <= 0.05f);
            JPH::Vec3 newVel = linVel;
            JPH::Vec3 newAng = angVel;

            // Gentle exponential correction gain (dt * kGain <= 0.20 -> guaranteed monotonic decay, no overshoot!).
            const float kPosGain = std::min(10.0f, 0.22f / std::max(1.0e-4f, dt));
            const float strainOffsetM = (walkerOut.free_pull_effort > 0.05f && !impl_->walker_belly_frozen && frozenLegCountNow <= 2)
                ? (0.045f * walkerOut.free_pull_effort)
                : 0.0f;
            const auto& pullDir = walkerOut.free_pull_dir_world;

            auto clampSpeedXZ = [](float& vx, float& vz, float maxSpeed) {
                const float spd = std::hypot(vx, vz);
                if (spd > maxSpeed && spd > 1.0e-5f) {
                    const float s = maxSpeed / spd;
                    vx *= s;
                    vz *= s;
                }
            };

            if (impl_->walker_belly_frozen || frozenLegCountNow >= 3) {
                float tx = 0.0f;
                float tz = 0.0f;
                if (impl_->walker_belly_frozen && impl_->walker_belly_has_anchor) {
                    tx = (impl_->walker_belly_frozen_anchor[0] - rootMat[12]) * kPosGain;
                    tz = (impl_->walker_belly_frozen_anchor[2] - rootMat[14]) * kPosGain;
                } else {
                    float errSumX = 0.0f;
                    float errSumZ = 0.0f;
                    int ancCount = 0;
                    for (std::size_t li = 0; li < 4; ++li) {
                        if (!impl_->walker_leg_frozen[li] || !impl_->walker_leg_has_anchor[li]) {
                            continue;
                        }
                        errSumX += impl_->walker_leg_frozen_anchor[li][0] - walkerOut.hip_world_positions[li][0];
                        errSumZ += impl_->walker_leg_frozen_anchor[li][2] - walkerOut.hip_world_positions[li][2];
                        ++ancCount;
                    }
                    if (ancCount > 0) {
                        tx = (errSumX / static_cast<float>(ancCount)) * kPosGain;
                        tz = (errSumZ / static_cast<float>(ancCount)) * kPosGain;
                    }
                }
                clampSpeedXZ(tx, tz, 0.35f);
                newVel.SetX(tx);
                newVel.SetZ(tz);
                newAng.SetY(angVel.GetY() * 0.35f);
            } else if (frozenLegCountNow == 2) {
                std::array<std::size_t, 2> fIdx{};
                int fi = 0;
                for (std::size_t li = 0; li < 4 && fi < 2; ++li) {
                    if (impl_->walker_leg_frozen[li] && impl_->walker_leg_has_anchor[li]) {
                        fIdx[static_cast<std::size_t>(fi++)] = li;
                    }
                }
                if (fi == 2) {
                    const auto& a0 = impl_->walker_leg_frozen_anchor[fIdx[0]];
                    const auto& a1 = impl_->walker_leg_frozen_anchor[fIdx[1]];
                    const auto& h0 = walkerOut.hip_world_positions[fIdx[0]];
                    const auto& h1 = walkerOut.hip_world_positions[fIdx[1]];
                    const float midAncX = 0.5f * (a0[0] + a1[0]) + pullDir[0] * strainOffsetM;
                    const float midAncZ = 0.5f * (a0[2] + a1[2]) + pullDir[2] * strainOffsetM;
                    const float midHipX = 0.5f * (h0[0] + h1[0]);
                    const float midHipZ = 0.5f * (h0[2] + h1[2]);
                    float tx = (midAncX - midHipX) * kPosGain;
                    float tz = (midAncZ - midHipZ) * kPosGain;
                    clampSpeedXZ(tx, tz, 0.45f);
                    newVel.SetX(tx);
                    newVel.SetZ(tz);

                    // Hold yaw aligned with the 2 frozen anchors (zero violent yaw slamming!).
                    const float adx = a1[0] - a0[0];
                    const float adz = a1[2] - a0[2];
                    const float hdx = h1[0] - h0[0];
                    const float hdz = h1[2] - h0[2];
                    if (std::hypot(adx, adz) > 0.2f && std::hypot(hdx, hdz) > 0.2f) {
                        const float targetYaw = std::atan2(-adz, adx);
                        const float curYaw = std::atan2(-hdz, hdx);
                        float yawErr = targetYaw - curYaw;
                        while (yawErr > 3.14159265f) yawErr -= 6.2831853f;
                        while (yawErr < -3.14159265f) yawErr += 6.2831853f;
                        newAng.SetY(std::clamp(yawErr * 6.0f, -0.8f, 0.8f));
                    } else {
                        newAng.SetY(angVel.GetY() * 0.35f);
                    }
                }
            } else {
                // Single frozen leg: smooth exponential tether + exact rigid-body pivot about the anchor
                // (v_com = v_anchor_corr + omega_y x (com - hip)) so hip stays pinned to the ice anchor!
                for (std::size_t li = 0; li < 4; ++li) {
                    if (!impl_->walker_leg_frozen[li] || !impl_->walker_leg_has_anchor[li]) {
                        continue;
                    }
                    const auto& anc = impl_->walker_leg_frozen_anchor[li];
                    const auto& hp = walkerOut.hip_world_positions[li];
                    const float pivotTarget = isIdleAnchored
                        ? 0.0f
                        : std::clamp(walkerOut.free_yaw_torque / (impl_->chassis_mass_kg * 32.0f), -0.18f, 0.18f);
                    const float nextYaw = angVel.GetY() + (pivotTarget - angVel.GetY()) * 0.25f;
                    const float rX = rootMat[12] - hp[0];
                    const float rZ = rootMat[14] - hp[2];
                    const float targetX = anc[0] + pullDir[0] * strainOffsetM;
                    const float targetZ = anc[2] + pullDir[2] * strainOffsetM;
                    float tx = (targetX - hp[0]) * kPosGain + nextYaw * rZ;
                    float tz = (targetZ - hp[2]) * kPosGain - nextYaw * rX;
                    clampSpeedXZ(tx, tz, 0.55f);
                    newVel.SetX(tx);
                    newVel.SetZ(tz);
                    newAng.SetY(nextYaw);
                    break;
                }
            }

            // Smoothly settle vertical/pitch/roll velocity when idle and anchored so suspension forces
            // stay dead-steady instead of ping-ponging between 4.2 kN and 7.2 kN.
            if (isIdleAnchored) {
                newVel.SetY(linVel.GetY() * 0.65f);
                newAng.SetX(angVel.GetX() * 0.65f);
                newAng.SetZ(angVel.GetZ() * 0.65f);
            } else {
                newVel.SetY(std::clamp(linVel.GetY(), -1.5f, 1.5f));
                newAng.SetX(std::clamp(angVel.GetX(), -0.8f, 0.8f));
                newAng.SetZ(std::clamp(angVel.GetZ(), -0.8f, 0.8f));
            }
            bodyInterface.SetLinearVelocity(impl_->chassis_body_id, newVel);
            bodyInterface.SetAngularVelocity(impl_->chassis_body_id, newAng);
        }
        bodyInterface.ActivateBody(impl_->chassis_body_id);
        impl_->last_force_budget = ForceBudgetTelemetry{};
        impl_->last_force_budget.tire_drive_force_n = anyAnchorLocked
            ? 0.0f
            : std::hypot(walkerOut.drive_force_world[0], walkerOut.drive_force_world[2]);
        impl_->last_force_budget.plow_drag_n = walkerOut.snow_leg_plow_drag_n;
        impl_->last_force_budget.belly_drag_n = walkerOut.snow_belly_drag_n;

        // Record walker foot events and emit discrete footprints (strictly walker-only path).
        const auto& wGeom = impl_->walker_controller.geometry();
        const float halfLen = 0.5f * wGeom.footprint_length_m;
        for (std::size_t ei = 0; ei < walkerOut.foot_event_count; ++ei) {
            const auto& ev = walkerOut.foot_events[ei];
            if (impl_->pending_walker_foot_events.size() < 64u) {
                impl_->pending_walker_foot_events.push_back(ev);
            }
            if (impl_->tire_track_system && (ev.is_touchdown || ev.is_slip_smear)) {
                const float fx = ev.foot_sole_world[0];
                const float fy = ev.foot_sole_world[1];
                const float fz = ev.foot_sole_world[2];
                bool onSolidIce = false;
                if (impl_->ice_system) {
                    const auto iceS = impl_->ice_system->sampleAt(fx, fz);
                    onSolidIce = iceS.in_domain && iceS.supportsLoadKg(impl_->chassis_mass_kg);
                }
                const auto trackSnowS = impl_->snow_system
                    ? impl_->snow_system->sampleAt(fx, fz)
                    : offroad::world::SnowSample{};
                const float snowDepthM = trackSnowS.effective_depth_m;
                const float globalSnowDepthM = trackSnowS.global_depth_m;
                const float fadeDepthM = std::max(globalSnowDepthM, snowDepthM);
                // Smoothly fade high-res trackMask decals from full strength at <= 10 cm snow down
                // to 0.0 by 22 cm snow (instead of a hard binary 15 cm snap). VulkanTrackMask uses
                // VK_BLEND_OP_MAX so overlapping stamps stay capped at the attenuated strength.
                const float fadeT = std::clamp((fadeDepthM - 0.10f) / (0.22f - 0.10f), 0.0f, 1.0f);
                const float decalFade = 1.0f - fadeT * fadeT * (3.0f - 2.0f * fadeT);
                const bool allowGroundDecal =
                    !trackSnowS.on_open_water &&
                    (decalFade > 0.01f) &&
                    (!onSolidIce || snowDepthM > 0.02f);
                if (allowGroundDecal) {
                    const float sandF = offroad::world::getSandFactor(fx, fz);
                    const float softness = std::clamp(0.82f + 0.18f * sandF + std::min(0.18f, snowDepthM * 1.2f), 0.82f, 1.0f);
                    const float loadNorm = std::clamp(0.80f + (ev.spring_force_n / 16000.0f), 0.80f, 1.15f);
                    const float impactBoost = ev.is_touchdown
                        ? std::clamp(std::abs(ev.vertical_vel_mps) * 0.08f, 0.0f, 0.20f)
                        : 0.0f;

                    offroad::world::TireTrackSegment seg{};
                    if (ev.is_slip_smear && !ev.is_touchdown) {
                        seg.start_pos = ev.prev_sole_world;
                        seg.end_pos = ev.foot_sole_world;
                        seg.compaction_intensity = std::clamp(0.62f * softness * loadNorm, 0.45f, 0.85f) * decalFade;
                    } else {
                        seg.start_pos = {
                            fx - ev.foot_forward_xz[0] * halfLen,
                            fy,
                            fz - ev.foot_forward_xz[1] * halfLen
                        };
                        seg.end_pos = {
                            fx + ev.foot_forward_xz[0] * halfLen,
                            fy,
                            fz + ev.foot_forward_xz[1] * halfLen
                        };
                        seg.compaction_intensity = std::clamp((0.88f + impactBoost) * softness * loadNorm, 0.72f, 1.0f) * decalFade;
                    }
                    seg.start_lateral = {ev.foot_right_xz[0], 0.0f, ev.foot_right_xz[1]};
                    seg.end_lateral = seg.start_lateral;
                    seg.contact_normal = ev.ground_normal;
                    seg.width_m = wGeom.footprint_width_m;
                    seg.base_wheel_width_m = wGeom.footprint_width_m;
                    seg.slip_intensity = (ev.is_slip_smear ? 0.55f : 0.15f) * decalFade;
                    seg.wheel_index = ev.leg_index;
                    seg.tread_profile_id = 0u;
                    impl_->tire_track_system->stampDirectSegment(seg, sandF);
                    if (ev.leg_index < 4) {
                        impl_->walker_last_compaction[ev.leg_index] = seg.compaction_intensity;
                    }
                }
            }
            if (impl_->snow_system && (ev.is_touchdown || ev.is_slip_smear)) {
                const float fx = ev.foot_sole_world[0];
                const float fz = ev.foot_sole_world[2];
                const auto snowS = impl_->snow_system->sampleAt(fx, fz);
                if (!snowS.on_open_water && snowS.effective_depth_m > 0.02f) {
                    const float loadNorm = std::clamp(0.75f + (ev.spring_force_n / 16000.0f), 0.75f, 1.15f);
                    const float impactBoost = ev.is_touchdown
                        ? std::clamp(std::abs(ev.vertical_vel_mps) * 0.10f, 0.0f, 0.25f)
                        : 0.0f;
                    const bool isLeadingEventLeg = (travelSign >= 0.0f) ? (ev.leg_index < 2u) : (ev.leg_index >= 2u);
                    const bool isTrailingEventLeg = !isLeadingEventLeg;
                    if (ev.is_slip_smear && !ev.is_touchdown) {
                        const float depthFrac = std::clamp(0.45f + snowS.effective_depth_m * 0.80f, 0.45f, 0.90f);
                        impl_->snow_system->carveSnowFurrowSegment(
                            ev.prev_sole_world[0],
                            ev.prev_sole_world[2],
                            fx,
                            fz,
                            wGeom.footprint_width_m,
                            depthFrac,
                            true,
                            isTrailingEventLeg
                        );
                    } else {
                        impl_->snow_system->stampSnowFootprint(
                            fx,
                            fz,
                            ev.foot_forward_xz[0],
                            ev.foot_forward_xz[1],
                            wGeom.footprint_width_m,
                            wGeom.footprint_length_m,
                            loadNorm,
                            impactBoost,
                            true,
                            isTrailingEventLeg
                        );
                    }
                }
            }
        }

        // Per-leg deep-snow furrows (SWING & drag below snow top) + crouched belly press (walker-only).
        if (impl_->snow_system && impl_->snow_system->depthMeters() > 0.02f) {
            const auto& wLegs = impl_->walker_controller.legs();
            for (std::size_t li = 0; li < 4; ++li) {
                const auto& curr = wLegs[li].foot_world_sole;
                const auto& prev = wLegs[li].prev_foot_world_sole;
                const float segDist = std::hypot(curr[0] - prev[0], curr[2] - prev[2]);
                if (segDist < 0.005f) {
                    continue;
                }
                const auto sn = impl_->snow_system->sampleAt(curr[0], curr[2]);
                if (sn.on_open_water || sn.effective_depth_m <= 0.02f) {
                    continue;
                }
                float groundY = (impl_->terrain_data.has_value() && impl_->terrain_data->isValid())
                    ? impl_->terrain_data->sampleHeight(curr[0], curr[2])
                    : wLegs[li].contact_point_world[1];
                if (sn.on_ice && impl_->water_config.enabled) {
                    groundY = std::max(groundY, impl_->water_config.water_level_y);
                }
                const float snowTopY = groundY + sn.effective_depth_m;
                const float penetrationM = snowTopY - curr[1];
                if (penetrationM > 0.01f) {
                    // Direction-aware roles: forward -> FL/FR lead, RL/RR trail; reverse -> RL/RR lead, FL/FR trail.
                    const bool isLeadingLeg = (travelSign >= 0.0f) ? (li < 2u) : (li >= 2u);
                    const bool isTrailingLeg = !isLeadingLeg;
                    const float depthFrac = std::clamp(
                        penetrationM / std::max(0.05f, sn.effective_depth_m),
                        0.30f,
                        1.0f
                    );
                    const float furrowWidthM = isLeadingLeg
                        ? (wGeom.footprint_width_m * 1.35f)
                        : (wGeom.footprint_width_m * 1.08f);
                    impl_->snow_system->carveSnowFurrowSegment(
                        prev[0],
                        prev[2],
                        curr[0],
                        curr[2],
                        furrowWidthM,
                        depthFrac,
                        true,
                        isTrailingLeg
                    );
                }
            }
            // Flatten central snow ridge whenever the live belly/hull intersects snow
            // (both while standing/walking through deep snow and while crouching X).
            {
                const auto visualRoot = impl_->walker_controller.applyBodyMotion(rootMat);
                const float bellyX = visualRoot[12];
                const float bellyY = visualRoot[13] + wGeom.belly_clearance_m;
                const float bellyZ = visualRoot[14];
                const auto snBelly = impl_->snow_system->sampleAt(bellyX, bellyZ);
                if (!snBelly.on_open_water && snBelly.effective_depth_m > 0.04f) {
                    float bellyGroundY = (impl_->terrain_data.has_value() && impl_->terrain_data->isValid())
                        ? impl_->terrain_data->sampleHeight(bellyX, bellyZ)
                        : visualRoot[13];
                    if (snBelly.on_ice && impl_->water_config.enabled) {
                        bellyGroundY = std::max(bellyGroundY, impl_->water_config.water_level_y);
                    }
                    if (bellyY < bellyGroundY + snBelly.effective_depth_m) {
                        const float fwdX = -visualRoot[8];
                        const float fwdZ = -visualRoot[10];
                        const float clearanceM = std::max(0.0f, bellyY - bellyGroundY);
                        impl_->snow_system->flattenUnderbodySnow(
                            bellyX,
                            bellyZ,
                            fwdX,
                            fwdZ,
                            0.97f,
                            1.90f,
                            clearanceM,
                            true
                        );
                    }
                }
            }
        }

        // Per-foot & belly LagoonIceSystem fracture, freeze-in hold, break-free, and wake disturbance (walker-only).
        if (impl_->water_config.enabled && impl_->ice_system != nullptr) {
            const float iceTopY = impl_->water_config.water_level_y;
            const float horizSpeed = std::hypot(linVel.GetX(), linVel.GetZ());
            const float fwdX = -rootMat[8];
            const float fwdZ = -rootMat[10];
            const float fwdLen = std::hypot(fwdX, fwdZ);
            const float nfx = (fwdLen > 1.0e-4f) ? (fwdX / fwdLen) : 0.0f;
            const float nfz = (fwdLen > 1.0e-4f) ? (fwdZ / fwdLen) : -1.0f;
            const float driveMag = std::abs(impl_->target_drive_input);
            const float steerMag = std::abs(impl_->target_steering_input);
            const bool wantsMove = (driveMag > 0.05f || steerMag > 0.05f || horizSpeed >= 0.25f);
            const bool wantsStandUp = !impl_->walker_controller.isCrouchRequested() &&
                                      (impl_->walker_controller.crouchAmount() > 0.05f);
            const bool activelyTryingToMove = wantsMove || wantsStandUp;
            bool brokeAnyIceThisStep = false;

            auto breakDiscAt = [&](float fx, float fz, float radiusM, float loadKg) -> bool {
                if (impl_->ice_system->fractureDisc(fx, fz, radiusM, nfx, nfz, horizSpeed, loadKg)) {
                    if (impl_->snow_system) {
                        impl_->snow_system->clearSnowDisc(fx, fz, radiusM + 0.15f);
                    }
                    impl_->has_pending_ice_break = true;
                    impl_->pending_ice_break_xz = {fx, fz};
                    brokeAnyIceThisStep = true;
                    return true;
                }
                return false;
            };

            const auto& bm = impl_->walker_controller.bodyMotion();
            // 1. Touchdown / slip-smear events always apply impact loading onto thin intact ice.
            for (std::size_t ei = 0; ei < walkerOut.foot_event_count; ++ei) {
                const auto& ev = walkerOut.foot_events[ei];
                if (ev.is_touchdown || ev.is_slip_smear) {
                    const float fx = ev.foot_sole_world[0];
                    const float fy = ev.foot_sole_world[1];
                    const float fz = ev.foot_sole_world[2];
                    const auto iceS = impl_->ice_system->sampleAt(fx, fz);
                    if (!iceS.in_domain) continue;
                    const float fnKg = (ev.leg_index < 4) ? (bm.foot_normal_forces_n[ev.leg_index] / 9.81f) : 0.0f;
                    const float impactLoadKg = ev.is_touchdown
                        ? std::max(impl_->chassis_mass_kg, fnKg)
                        : std::max(impl_->chassis_mass_kg * 0.5f, fnKg);
                    if (iceS.intact_mask > 0.25f && iceS.thickness_m > 0.004f && fy <= iceTopY + 0.25f) {
                        (void)breakDiscAt(fx, fz, 0.55f, impactLoadKg);
                    } else if (iceS.intact_mask <= 0.25f && fy <= iceTopY + 0.08f) {
                        impl_->ice_system->disturbWake(fx, fz, 0.65f, 2.5f);
                    }
                }
            }

            // 2. Per-leg freeze-in / force-based breakout with immutable anchor coordinates.
            const auto& wLegsIce = impl_->walker_controller.legs();
            float maxFreezeEnt = 0.0f;
            for (std::size_t li = 0; li < 4; ++li) {
                const bool wasLegFrozen = impl_->walker_leg_frozen[li];
                const auto& posRef = (wasLegFrozen && impl_->walker_leg_has_anchor[li])
                    ? impl_->walker_leg_frozen_anchor[li]
                    : wLegsIce[li].foot_world_sole;
                const float fx = posRef[0];
                const float fy = posRef[1];
                const float fz = posRef[2];
                const auto iceS = impl_->ice_system->sampleAt(fx, fz);
                const bool legSubmerged = iceS.in_domain && (fy < iceTopY - 0.08f);
                const bool legOnTopThin = !wasLegFrozen && iceS.in_domain &&
                                          (fy >= iceTopY - 0.08f && fy <= iceTopY + 0.25f) &&
                                          wLegsIce[li].grounded && !wLegsIce[li].swinging;
                if (legOnTopThin && iceS.intact_mask > 0.25f && iceS.thickness_m > 0.004f) {
                    const float fnKg = bm.foot_normal_forces_n[li] / 9.81f;
                    const float loadKg = std::max(impl_->chassis_mass_kg, fnKg);
                    if (loadKg > iceS.capacity_kg) {
                        (void)breakDiscAt(fx, fz, 0.55f, loadKg);
                    }
                    impl_->walker_leg_ice_freeze[li] = std::max(0.0f, impl_->walker_leg_ice_freeze[li] - 3.0f * dt);
                    impl_->walker_leg_frozen[li] = false;
                    impl_->walker_leg_has_anchor[li] = false;
                    impl_->walker_leg_ice_stress[li] = 0.0f;
                } else if (legSubmerged) {
                    if (wasLegFrozen || activelyTryingToMove) {
                        const float hCm = iceS.thickness_m * 100.0f;
                        const float legBreakReqN = 180.0f * hCm * hCm;
                        if (iceS.intact_mask > 0.25f && iceS.thickness_m > 0.015f) {
                            const float pullN = walkerOut.frozen_leg_pull_forces_n[li];
                            const float stressRatio = (activelyTryingToMove && pullN > 100.0f)
                                ? (pullN / std::max(1.0f, legBreakReqN))
                                : 0.0f;
                            if (stressRatio >= 1.0f) {
                                (void)breakDiscAt(fx, fz, 0.70f, 1.0e9f);
                                impl_->walker_leg_ice_freeze[li] = 0.0f;
                                impl_->walker_leg_frozen[li] = false;
                                impl_->walker_leg_has_anchor[li] = false;
                                impl_->walker_leg_ice_stress[li] = 0.0f;
                            } else if (stressRatio >= 0.42f) {
                                // Sustained tugging on thin/moderate ice accumulates cracks until breakthrough.
                                // (< 42% of ultimate ice strength holds elastically without fatigue cracking.)
                                impl_->walker_leg_ice_stress[li] += (stressRatio - 0.34f) * 2.80f * dt;
                                if (impl_->walker_leg_ice_stress[li] >= 1.0f) {
                                    (void)breakDiscAt(fx, fz, 0.70f, 1.0e9f);
                                    impl_->walker_leg_ice_freeze[li] = 0.0f;
                                    impl_->walker_leg_frozen[li] = false;
                                    impl_->walker_leg_has_anchor[li] = false;
                                    impl_->walker_leg_ice_stress[li] = 0.0f;
                                } else if (wasLegFrozen || !activelyTryingToMove) {
                                    const float targetF = std::clamp((iceS.thickness_m - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
                                    impl_->walker_leg_ice_freeze[li] = std::max(impl_->walker_leg_ice_freeze[li], targetF);
                                    impl_->walker_leg_frozen[li] = (iceS.thickness_m >= 0.025f && impl_->walker_leg_ice_freeze[li] >= 0.40f);
                                }
                            } else if (wasLegFrozen) {
                                // Thick ice (e.g. ~20 cm) holding an already-frozen leg firmly without creeping or snapping.
                                impl_->walker_leg_ice_stress[li] = std::max(0.0f, impl_->walker_leg_ice_stress[li] - 0.35f * dt);
                                const float targetF = std::clamp((iceS.thickness_m - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
                                if (!activelyTryingToMove) {
                                    impl_->walker_leg_ice_freeze[li] = std::min(1.0f, std::max(impl_->walker_leg_ice_freeze[li], targetF * 0.5f) + 1.20f * dt);
                                    impl_->walker_leg_ice_freeze[li] = std::min(impl_->walker_leg_ice_freeze[li], targetF);
                                } else {
                                    impl_->walker_leg_ice_freeze[li] = std::max(impl_->walker_leg_ice_freeze[li], targetF);
                                }
                                impl_->walker_leg_frozen[li] = (iceS.thickness_m >= 0.025f && impl_->walker_leg_ice_freeze[li] >= 0.40f);
                            } else {
                                // Unfrozen leg actively wading past an ice edge: do NOT instant-freeze solid in 1 frame.
                                // Crack the edge if thin/moderate; decay any residual freeze grip.
                                const float wadeEffort = std::max({driveMag, steerMag, wantsStandUp ? 1.0f : 0.0f});
                                const float wadePushN = std::max(pullN, wadeEffort * 12000.0f * (impl_->low_range_enabled ? 1.35f : 1.0f));
                                if (wadePushN > legBreakReqN * 0.45f) {
                                    (void)breakDiscAt(fx, fz, 0.65f, 1.0e9f);
                                }
                                impl_->walker_leg_ice_freeze[li] = std::max(0.0f, impl_->walker_leg_ice_freeze[li] - 2.5f * dt);
                                impl_->walker_leg_frozen[li] = false;
                                impl_->walker_leg_has_anchor[li] = false;
                                impl_->walker_leg_ice_stress[li] = 0.0f;
                            }
                        } else {
                            if (horizSpeed > 0.25f) {
                                impl_->ice_system->disturbWake(fx, fz, 0.65f, 2.5f);
                            }
                            impl_->walker_leg_ice_freeze[li] = std::max(0.0f, impl_->walker_leg_ice_freeze[li] - 2.5f * dt);
                            impl_->walker_leg_frozen[li] = false;
                            impl_->walker_leg_has_anchor[li] = false;
                            impl_->walker_leg_ice_stress[li] = 0.0f;
                        }
                    } else {
                        // Completely stationary submerged leg: allow ice to refreeze tightly around it!
                        if (iceS.thickness_m > 0.015f) {
                            const float targetF = std::clamp((iceS.thickness_m - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
                            impl_->walker_leg_ice_freeze[li] = std::min(1.0f, std::max(impl_->walker_leg_ice_freeze[li], targetF * 0.5f) + 1.20f * dt);
                            impl_->walker_leg_ice_freeze[li] = std::min(impl_->walker_leg_ice_freeze[li], targetF);
                            impl_->walker_leg_frozen[li] = (iceS.thickness_m >= 0.025f && impl_->walker_leg_ice_freeze[li] >= 0.40f);
                        } else {
                            impl_->walker_leg_ice_freeze[li] = std::max(0.0f, impl_->walker_leg_ice_freeze[li] - 1.5f * dt);
                            impl_->walker_leg_frozen[li] = false;
                            impl_->walker_leg_has_anchor[li] = false;
                            impl_->walker_leg_ice_stress[li] = 0.0f;
                        }
                    }
                } else {
                    impl_->walker_leg_ice_freeze[li] = std::max(0.0f, impl_->walker_leg_ice_freeze[li] - 3.0f * dt);
                    impl_->walker_leg_frozen[li] = false;
                    impl_->walker_leg_has_anchor[li] = false;
                    impl_->walker_leg_ice_stress[li] = 0.0f;
                }

                // Capture immutable world anchor on the exact frame a leg freezes in!
                if (impl_->walker_leg_frozen[li] && !impl_->walker_leg_has_anchor[li]) {
                    impl_->walker_leg_frozen_anchor[li] = wLegsIce[li].foot_world_sole;
                    impl_->walker_leg_has_anchor[li] = true;
                    impl_->walker_leg_ice_stress[li] = 0.0f;
                } else if (!impl_->walker_leg_frozen[li]) {
                    impl_->walker_leg_has_anchor[li] = false;
                    impl_->walker_leg_ice_pull_n[li] = 0.0f;
                }

                impl_->wheel_frozen[li] = impl_->walker_leg_frozen[li];
                impl_->wheel_ice_entrapment[li] = impl_->walker_leg_ice_freeze[li];
                maxFreezeEnt = std::max(maxFreezeEnt, impl_->walker_leg_ice_freeze[li]);
            }

            // 3. Torso/belly ice-breaking (initial crouch drop onto thin ice or stand-up breakout) & freeze-in.
            {
                const auto visualRoot = impl_->walker_controller.applyBodyMotion(rootMat);
                const float bellyWorldY = visualRoot[13] + impl_->walker_controller.geometry().belly_clearance_m;
                const float cx = (impl_->walker_belly_frozen && impl_->walker_belly_has_anchor)
                    ? impl_->walker_belly_frozen_anchor[0]
                    : visualRoot[12];
                const float cz = (impl_->walker_belly_frozen && impl_->walker_belly_has_anchor)
                    ? impl_->walker_belly_frozen_anchor[2]
                    : visualRoot[14];
                constexpr std::array<float, 3> kBellyOffsets{-1.00f, 0.0f, 1.00f};
                constexpr float kBellyDiscRadiusM = 1.15f;
                const bool crouchLowering = impl_->walker_controller.isCrouchRequested() &&
                                            (impl_->walker_controller.crouchAmount() < 0.99f);
                const bool bellySubmerged = (bellyWorldY <= iceTopY + 0.08f);
                if (bellySubmerged) {
                    const auto centerIce = impl_->ice_system->sampleAt(cx, cz);
                    if (crouchLowering) {
                        for (const float off : kBellyOffsets) {
                            const float bx = cx + nfx * off;
                            const float bz = cz + nfz * off;
                            const auto iceS = impl_->ice_system->sampleAt(bx, bz);
                            if (!iceS.in_domain) continue;
                            if (iceS.intact_mask > 0.25f && iceS.thickness_m > 0.004f) {
                                (void)breakDiscAt(bx, bz, kBellyDiscRadiusM, impl_->chassis_mass_kg);
                            } else if (off == 0.0f && iceS.intact_mask <= 0.25f) {
                                impl_->ice_system->disturbWake(bx, bz, kBellyDiscRadiusM, 2.5f);
                            }
                        }
                        impl_->walker_belly_frozen = false;
                        impl_->walker_belly_has_anchor = false;
                        impl_->walker_belly_ice_stress = 0.0f;
                        impl_->walker_belly_ice_freeze = std::max(0.0f, impl_->walker_belly_ice_freeze - 2.0f * dt);
                    } else if (wantsStandUp || wantsMove) {
                        const float hCm = centerIce.thickness_m * 100.0f;
                        const float bellyBreakReqN = 180.0f * hCm * hCm * 1.15f;
                        if (centerIce.in_domain && centerIce.intact_mask > 0.25f && centerIce.thickness_m > 0.015f) {
                            const float bellyPullN = walkerOut.belly_break_pull_force_n;
                            const float bRatio = bellyPullN / std::max(1.0f, bellyBreakReqN);
                            if (bRatio >= 1.0f) {
                                for (const float off : kBellyOffsets) {
                                    (void)breakDiscAt(cx + nfx * off, cz + nfz * off, kBellyDiscRadiusM, 1.0e9f);
                                }
                                impl_->walker_belly_frozen = false;
                                impl_->walker_belly_has_anchor = false;
                                impl_->walker_belly_ice_stress = 0.0f;
                                impl_->walker_belly_ice_freeze = 0.0f;
                            } else if (bRatio >= 0.35f) {
                                impl_->walker_belly_ice_stress += (bRatio - 0.30f) * 1.60f * dt;
                                if (impl_->walker_belly_ice_stress >= 1.0f) {
                                    for (const float off : kBellyOffsets) {
                                        (void)breakDiscAt(cx + nfx * off, cz + nfz * off, kBellyDiscRadiusM, 1.0e9f);
                                    }
                                    impl_->walker_belly_frozen = false;
                                    impl_->walker_belly_has_anchor = false;
                                    impl_->walker_belly_ice_stress = 0.0f;
                                    impl_->walker_belly_ice_freeze = 0.0f;
                                } else {
                                    const float targetB = std::clamp((centerIce.thickness_m - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
                                    impl_->walker_belly_ice_freeze = std::max(impl_->walker_belly_ice_freeze, targetB);
                                    impl_->walker_belly_frozen = (centerIce.thickness_m >= 0.025f && impl_->walker_belly_ice_freeze >= 0.40f);
                                }
                            } else {
                                impl_->walker_belly_ice_stress = std::max(0.0f, impl_->walker_belly_ice_stress - 0.35f * dt);
                                const float targetB = std::clamp((centerIce.thickness_m - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
                                impl_->walker_belly_ice_freeze = std::max(impl_->walker_belly_ice_freeze, targetB);
                                impl_->walker_belly_frozen = (centerIce.thickness_m >= 0.025f && impl_->walker_belly_ice_freeze >= 0.40f);
                            }
                        } else {
                            impl_->walker_belly_frozen = false;
                            impl_->walker_belly_has_anchor = false;
                            impl_->walker_belly_ice_stress = 0.0f;
                            impl_->walker_belly_ice_freeze = std::max(0.0f, impl_->walker_belly_ice_freeze - 2.5f * dt);
                        }
                    } else if (centerIce.in_domain && centerIce.thickness_m > 0.015f) {
                        // Lying completely still crouched in freezing water: refreeze around torso!
                        const float targetB = std::clamp((centerIce.thickness_m - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
                        impl_->walker_belly_ice_freeze = std::min(1.0f, std::max(impl_->walker_belly_ice_freeze, targetB * 0.5f) + 1.20f * dt);
                        impl_->walker_belly_ice_freeze = std::min(impl_->walker_belly_ice_freeze, targetB);
                        impl_->walker_belly_frozen = (centerIce.thickness_m >= 0.025f && impl_->walker_belly_ice_freeze >= 0.40f);
                    }
                    if (impl_->walker_belly_frozen && !impl_->walker_belly_has_anchor) {
                        impl_->walker_belly_frozen_anchor = {rootMat[12], rootMat[13], rootMat[14]};
                        impl_->walker_belly_has_anchor = true;
                        impl_->walker_belly_ice_stress = 0.0f;
                    }
                    maxFreezeEnt = std::max(maxFreezeEnt, impl_->walker_belly_ice_freeze);
                } else {
                    impl_->walker_belly_frozen = false;
                    impl_->walker_belly_has_anchor = false;
                    impl_->walker_belly_ice_stress = 0.0f;
                    impl_->walker_belly_ice_freeze = std::max(0.0f, impl_->walker_belly_ice_freeze - 3.0f * dt);
                }
            }

            if (brokeAnyIceThisStep && !impl_->walker_leg_frozen[0] && !impl_->walker_leg_frozen[1] &&
                !impl_->walker_leg_frozen[2] && !impl_->walker_leg_frozen[3] && !impl_->walker_belly_frozen) {
                impl_->walker_ice_break_charge = 0.0f;
            }
            impl_->ice_entrapment = maxFreezeEnt;
            impl_->ice_system->notifyBreakingThisStep(brokeAnyIceThisStep);
        }

        // Update walker-specific water interaction sample for the 4 independent feet.
        if (impl_->water_config.enabled) {
            WaterInteractionSample ws{};
            ws.valid = true;
            ws.chassis_center_xz = {rootMat[12], rootMat[14]};
            ws.chassis_speed_mps = std::hypot(linVel.GetX(), linVel.GetZ());
            const float wLevel = impl_->water_config.water_level_y;
            const auto& legs = impl_->walker_controller.legs();
            for (std::size_t li = 0; li < 4; ++li) {
                const bool useAnchor = impl_->walker_leg_frozen[li] && impl_->walker_leg_has_anchor[li];
                const auto& refPos = useAnchor
                    ? impl_->walker_leg_frozen_anchor[li]
                    : legs[li].foot_world_sole;
                const float fx = refPos[0];
                const float fy = refPos[1];
                const float fz = refPos[2];
                const bool inWaterBounds =
                    fx >= impl_->water_config.world_min_x &&
                    fx <= impl_->water_config.world_min_x + impl_->water_config.world_size_x &&
                    fz >= impl_->water_config.world_min_z &&
                    fz <= impl_->water_config.world_min_z + impl_->water_config.world_size_z;
                bool onIce = false;
                if (impl_->ice_system && inWaterBounds && !useAnchor) {
                    const auto iceS = impl_->ice_system->sampleAt(fx, fz);
                    onIce = iceS.in_domain && iceS.supportsLoadKg(impl_->chassis_mass_kg) &&
                            (fy >= wLevel - 0.10f);
                }
                impl_->wheel_on_ice[li] = onIce;
                const float subDepthM = (inWaterBounds && !onIce && fy < wLevel)
                    ? (wLevel - fy)
                    : 0.0f;
                impl_->walker_water_submersion_m[li] = subDepthM;
                const float sub = (inWaterBounds && !onIce && fy < wLevel + 0.05f)
                    ? std::clamp((wLevel - fy) / 0.25f, 0.0f, 1.0f)
                    : 0.0f;
                const bool edgeSplash = (legs[li].grounded != legs[li].was_grounded) && (sub > 0.0f);
                const float speed = std::max(
                    legs[li].foot_horiz_speed_mps,
                    edgeSplash ? std::max(1.2f, std::abs(legs[li].foot_vertical_vel_mps)) : 0.0f
                );
                ws.wheels[li].world_pos = legs[li].foot_world_sole;
                ws.wheels[li].velocity_xz = {
                    (legs[li].foot_world_sole[0] - legs[li].prev_foot_world_sole[0]) / dt,
                    (legs[li].foot_world_sole[2] - legs[li].prev_foot_world_sole[2]) / dt
                };
                ws.wheels[li].submersion = sub;
                ws.wheels[li].speed_mps = (sub > 0.0f) ? speed : 0.0f;
            }
            impl_->water_interaction = ws;
        }

        // Update per-segment walker dirt/sand/wetness coating and water wash-off.
        {
            QuadWalkerDirtInput dirtIn{};
            dirtIn.dt = dt;
            dirtIn.horiz_speed_mps = std::hypot(linVel.GetX(), linVel.GetZ());
            dirtIn.air_temperature_c = impl_->walker_air_temp_c;
            dirtIn.rain_intensity = impl_->walker_rain_intensity;
            dirtIn.snow_fall_rate = impl_->walker_snow_intensity;
            dirtIn.chassis_snow_belly_depth_m = bellySnowDepthM;
            dirtIn.chassis_global_snow_depth_m = impl_->snow_system
                ? impl_->snow_system->depthMeters()
                : 0.0f;
            if (impl_->water_config.enabled) {
                // Measure submersion against the LIVE crouched/VMC visual torso pose,
                // not the un-crouched Jolt physics root height.
                const auto visualRoot = impl_->walker_controller.applyBodyMotion(rootMat);
                const float rx = visualRoot[12];
                const float ry = visualRoot[13];
                const float rz = visualRoot[14];
                const bool chInWater =
                    rx >= impl_->water_config.world_min_x &&
                    rx <= impl_->water_config.world_min_x + impl_->water_config.world_size_x &&
                    rz >= impl_->water_config.world_min_z &&
                    rz <= impl_->water_config.world_min_z + impl_->water_config.world_size_z;
                bool chOnIce = false;
                if (impl_->ice_system && chInWater) {
                    const auto iceS = impl_->ice_system->sampleAt(rx, rz);
                    chOnIce = iceS.in_domain && iceS.supportsLoadKg(impl_->chassis_mass_kg);
                }
                if (chInWater && !chOnIce) {
                    const float wY = impl_->water_config.water_level_y;
                    dirtIn.chassis_belly_submersion_m = std::max(0.0f, wY - (ry + 1.20f));
                    dirtIn.chassis_upper_submersion_m = std::max(0.0f, wY - (ry + 1.55f));
                    dirtIn.chassis_water_plane_valid = true;
                    dirtIn.chassis_water_level_y = wY;
                    dirtIn.chassis_visual_world_matrix = visualRoot;
                }
            }
            for (std::size_t ei = 0; ei < walkerOut.foot_event_count; ++ei) {
                const auto& ev = walkerOut.foot_events[ei];
                if (ev.leg_index < 4) {
                    if (ev.is_touchdown) dirtIn.touchdown_event[ev.leg_index] = true;
                    if (ev.is_slip_smear) dirtIn.slip_event[ev.leg_index] = true;
                }
            }
            const auto& wLegs = impl_->walker_controller.legs();
            dirtIn.travel_sign = travelSign;
            dirtIn.crouch_in_snow = (impl_->walker_controller.crouchAmount() > 0.15f) &&
                                    impl_->snow_system && (impl_->snow_system->depthMeters() > 0.04f);
            for (std::size_t li = 0; li < 4; ++li) {
                const float fx = wLegs[li].foot_world_sole[0];
                const float fy = wLegs[li].foot_world_sole[1];
                const float fz = wLegs[li].foot_world_sole[2];
                dirtIn.sand_factor[li] = offroad::world::getSandFactor(fx, fz);
                dirtIn.leg_is_leading[li] = (travelSign >= 0.0f) ? (li < 2u) : (li >= 2u);
                if (impl_->snow_system) {
                    const auto dirtSnowS = impl_->snow_system->sampleAt(fx, fz);
                    const auto aheadSnowS = impl_->snow_system->sampleAt(
                        fx + probeDirX * 0.55f,
                        fz + probeDirZ * 0.55f
                    );
                    // Use max(effective, global) so stepping inside our own cleared snow
                    // footprint/furrow never re-enables brown dirt accumulation on clean snow.
                    dirtIn.snow_depth_m[li] = (!dirtSnowS.on_open_water)
                        ? std::max(dirtSnowS.effective_depth_m, dirtSnowS.global_depth_m)
                        : 0.0f;
                    const float snowBankDepthM = (!dirtSnowS.on_open_water && dirtSnowS.global_depth_m > 0.04f)
                        ? std::max(dirtSnowS.effective_depth_m, aheadSnowS.effective_depth_m)
                        : 0.0f;
                    if (snowBankDepthM > 0.04f) {
                        float legGroundY = (impl_->terrain_data.has_value() && impl_->terrain_data->isValid())
                            ? impl_->terrain_data->sampleHeight(fx, fz)
                            : wLegs[li].contact_point_world[1];
                        if (dirtSnowS.on_ice && impl_->water_config.enabled) {
                            legGroundY = std::max(legGroundY, impl_->water_config.water_level_y);
                        }
                        const float snowTopY = legGroundY + snowBankDepthM;
                        dirtIn.snow_leg_height_m[li] = QuadWalkerController::computeBentLegWaterlineHeightM(
                            snowTopY,
                            fy,
                            wLegs[li].knee_world_y,
                            wLegs[li].hip_world_y,
                            dirtIn.horiz_speed_mps,
                            impl_->walker_controller.geometry()
                        );
                        dirtIn.snow_upper_start_y_m[li] = QuadWalkerController::computeBentLegUpperSubmersionStartYM(
                            snowTopY,
                            wLegs[li].knee_world_y,
                            wLegs[li].hip_world_y,
                            impl_->walker_controller.geometry()
                        );
                    }
                } else {
                    dirtIn.snow_depth_m[li] = 0.0f;
                }
                const float rawSubM = impl_->walker_water_submersion_m[li];
                const bool footInWaterBounds =
                    impl_->water_config.enabled &&
                    fx >= impl_->water_config.world_min_x &&
                    fx <= impl_->water_config.world_min_x + impl_->water_config.world_size_x &&
                    fz >= impl_->water_config.world_min_z &&
                    fz <= impl_->water_config.world_min_z + impl_->water_config.world_size_z;
                dirtIn.water_submersion_m[li] = (rawSubM > 0.0f && impl_->water_config.enabled)
                    ? QuadWalkerController::computeBentLegWaterlineHeightM(
                          impl_->water_config.water_level_y,
                          fy,
                          wLegs[li].knee_world_y,
                          wLegs[li].hip_world_y,
                          dirtIn.horiz_speed_mps,
                          impl_->walker_controller.geometry()
                      )
                    : 0.0f;
                if (impl_->ice_system) {
                    const auto iceS = impl_->ice_system->sampleAt(fx, fz);
                    dirtIn.on_solid_ice[li] = iceS.in_domain && iceS.supportsLoadKg(impl_->chassis_mass_kg);
                }
                dirtIn.upper_sub_start_y_m[li] = (footInWaterBounds && !dirtIn.on_solid_ice[li])
                    ? QuadWalkerController::computeBentLegUpperSubmersionStartYM(
                          impl_->water_config.water_level_y,
                          wLegs[li].knee_world_y,
                          wLegs[li].hip_world_y,
                          impl_->walker_controller.geometry()
                      )
                    : QuadWalkerDirtState::kLegMaxLocalY;
            }
            impl_->walker_controller.updateDirt(dirtIn);
        }
    }

    if (impl_->vehicle_constraint) {
        applyVehicleDriveInput(
            VehicleDriveInputContext{
                impl_->physics_system.get(),
                impl_->vehicle_constraint.GetPtr(),
                impl_->rear_vehicle_constraint.GetPtr(),
                impl_->articulation_constraint.GetPtr(),
                impl_->chassis_body_id,
                impl_->rear_chassis_body_id,
                impl_->is_tracked,
                impl_->is_articulated,
                impl_->max_articulation_steer_rad,
                impl_->target_steering_input,
                &impl_->current_steering_input,
                impl_->steering_rise_rate_per_sec,
                impl_->steering_return_rate_per_sec,
                impl_->steering_full_authority_speed_mps,
                impl_->steering_high_speed_mps,
                impl_->steering_high_speed_scale,
                impl_->target_drive_input,
                &impl_->current_forward_input,
                &impl_->current_brake_input,
                impl_->target_hand_brake_input,
                &impl_->current_hand_brake_input,
                impl_->reverse_throttle_scale,
                impl_->throttle_rise_rate_per_sec,
                impl_->throttle_release_rate_per_sec,
                impl_->brake_rate_per_sec,
                impl_->direction_switch_speed_threshold_mps,
                impl_->low_range_enabled,
                impl_->four_wheel_drive_enabled,
                impl_->snow_actively_plowing,
                impl_->snow_bumper_cutting_m,
                &impl_->track_low_gear_hold,
                &impl_->track_ratio,
                impl_->ice_entrapment,
                &impl_->wheel_frozen,
                &impl_->wheel_ice_entrapment,
                &impl_->damage_state
            },
            dt
        );

        impl_->last_force_budget = ForceBudgetTelemetry{};
        impl_->wheel_longitudinal_force_n.fill(0.0f);

        {
            const std::size_t wheelTotal = impl_->totalWheelCount();
            const std::array<JPH::Wheel*, 4> wheelPtrs{
                impl_->getWheelPtr(0), impl_->getWheelPtr(1),
                impl_->getWheelPtr(2), impl_->getWheelPtr(3)
            };
            updateWheelTerrainInteraction(
                WheelTerrainInteractionContext{
                    impl_->physics_system.get(),
                    impl_->snow_system,
                    impl_->ice_system,
                    impl_->tire_track_system,
                    impl_->chassis_body_id,
                    impl_->is_tracked,
                    impl_->rolling_resistance_coeff,
                    impl_->rolling_resistance_blend_speed_mps,
                    impl_->chassis_mass_kg,
                    impl_->current_steering_input,
                    impl_->snow_underbody_stuck,
                    wheelTotal,
                    wheelPtrs,
                    &impl_->prev_wheel_lengths,
                    &impl_->has_prev_wheel_lengths,
                    &impl_->last_wheel_forces,
                    &impl_->wheel_radii,
                    &impl_->wheel_base_attachment_y,
                    &impl_->wheel_base_damping_ratio,
                    &impl_->wheel_sand_factor,
                    &impl_->wheel_snow_depth_m,
                    &impl_->wheel_snow_compaction,
                    &impl_->wheel_snow_wetness,
                    &impl_->wheel_has_last_snow_carve,
                    &impl_->wheel_last_snow_carve_xz,
                    &impl_->wheel_extra_sinkage_m,
                    &impl_->wheel_own_sinkage_m,
                    &impl_->wheel_sinkage_m,
                    &impl_->wheel_dig_rate_mps,
                    &impl_->last_force_budget
                },
                dt
            );
        }
    }

    if (!impl_->chassis_body_id.IsInvalid()) {
        const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        impl_->prev_chassis_vel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        impl_->has_prev_chassis_vel = true;
    }

    {
        const std::size_t wheelTotal = impl_->vehicle_constraint ? impl_->totalWheelCount() : 0u;
        const std::array<JPH::Wheel*, 4> wheelPtrs{
            impl_->vehicle_constraint ? impl_->getWheelPtr(0) : nullptr,
            impl_->vehicle_constraint ? impl_->getWheelPtr(1) : nullptr,
            impl_->vehicle_constraint ? impl_->getWheelPtr(2) : nullptr,
            impl_->vehicle_constraint ? impl_->getWheelPtr(3) : nullptr
        };

        if (impl_->water_config.enabled && !impl_->chassis_body_id.IsInvalid()) {
            // Gather wheel world positions BEFORE acquiring BodyLockWrite waterLock (EDEADLK hazard on bent wheels).
            std::array<JPH::RVec3, 4> wheelWorldPos{};
            for (std::size_t wi = 0; wi < 4 && wi < wheelTotal; ++wi) {
                wheelWorldPos[wi] = impl_->getWheelWorldTransform(wi).GetTranslation();
            }
        if (!impl_->is_walker) {
            applyWaterBuoyancyAndDrag(
                WaterBuoyancyContext{
                    impl_->physics_system.get(),
                    &impl_->water_config,
                    &impl_->terrain_data,
                    impl_->ice_system,
                    impl_->chassis_body_id,
                    &impl_->chassis_config,
                    impl_->chassis_mass_kg,
                    impl_->is_tracked,
                    impl_->vehicle_constraint != nullptr,
                    wheelTotal,
                    wheelPtrs,
                    wheelWorldPos,
                    &impl_->wheel_radii,
                    &impl_->wheel_on_ice,
                    &impl_->prev_wheel_lengths,
                    impl_->has_prev_wheel_lengths,
                    &impl_->last_force_budget,
                    &impl_->water_interaction
                },
                dt
            );
        }
        }

        updateLagoonIceSupportAndEntrapment(
            LagoonIceContext{
                impl_->physics_system.get(),
                impl_->ice_system,
                impl_->snow_system,
                &impl_->water_config,
                impl_->vehicle_constraint.GetPtr(),
                impl_->chassis_body_id,
                impl_->rear_chassis_body_id,
                impl_->is_articulated,
                impl_->is_tracked,
                impl_->chassis_mass_kg,
                impl_->low_range_enabled,
                impl_->current_forward_input,
                impl_->target_drive_input,
                &impl_->initial_vehicle_config,
                wheelTotal,
                wheelPtrs,
                &impl_->wheel_radii,
                &impl_->ice_support_pad_ids,
                &impl_->ice_pad_parked,
                &impl_->wheel_on_ice,
                &impl_->wheel_submerged,
                &impl_->wheel_frozen,
                &impl_->wheel_ice_entrapment,
                &impl_->wheel_locked_steer_rad,
                &impl_->wheel_locked_angle_rad,
                &impl_->chassis_submerged,
                &impl_->ice_entrapment,
                &impl_->has_pending_ice_break,
                &impl_->pending_ice_break_xz
            },
            dt
        );

        updateSnowPlowAndBellyDrag(
            SnowPlowContext{
                impl_->physics_system.get(),
                impl_->snow_system,
                impl_->ice_system,
                impl_->vehicle_constraint.GetPtr(),
                impl_->chassis_body_id,
                impl_->rear_chassis_body_id,
                impl_->is_articulated,
                impl_->is_tracked,
                impl_->chassis_mass_kg,
                impl_->current_forward_input,
                &impl_->chassis_config,
                &impl_->initial_vehicle_config,
                &impl_->wheel_radii,
                &impl_->wheel_snow_depth_m,
                &impl_->wheel_belly_unload,
                &impl_->snow_actively_plowing,
                &impl_->snow_reverse_plowing,
                &impl_->snow_underbody_stuck,
                &impl_->snow_bumper_pile_m3,
                &impl_->snow_bumper_cutting_m,
                &impl_->snow_spray_speed_mps,
                &impl_->snow_corner_left_world,
                &impl_->snow_corner_right_world,
                &impl_->snow_spray_dir_left_xz,
                &impl_->snow_spray_dir_right_xz,
                &impl_->tracked_plow_drag_smooth_n,
                &impl_->last_force_budget
            },
            dt
        );
    }

    impl_->last_substep_drive_force_xz = JPH::Vec3::sZero();
    bool treeContactOrUprootThisStep = false;
    JPH::Vec3 preTreeVel = JPH::Vec3::sZero();
    float preTreeHorizSpeed = 0.0f;
    if (!impl_->chassis_body_id.IsInvalid()) {
        preTreeVel = impl_->physics_system->GetBodyInterface().GetLinearVelocity(impl_->chassis_body_id);
        preTreeHorizSpeed = std::hypot(preTreeVel.GetX(), preTreeVel.GetZ());
    }

    // Wheel-to-tree knock-down check: wheels never treat tree trunks as ramps,
    // and heavy vehicles (>= 5000 kg) immediately uproot standing/bending trees on wheel contact.
    if (impl_->vehicle_constraint && !impl_->chassis_body_id.IsInvalid() && !impl_->tree_system.empty()) {
        if (impl_->totalWheelCount() == 4) {
            constexpr float kTrunkRadiusM = 0.24f;
            for (std::size_t wi = 0; wi < 4; ++wi) {
                const JPH::Wheel* w = impl_->getWheelPtr(wi);
                const float rW = impl_->wheel_radii[wi];
                const float wheelRimSpeed = std::abs(w->GetAngularVelocity()) * rW;
                if (preTreeHorizSpeed <= 0.20f && wheelRimSpeed <= 0.35f) {
                    continue;
                }
                const JPH::RVec3 hubPos = impl_->getWheelWorldTransform(wi).GetTranslation();
                const float wx = static_cast<float>(hubPos.GetX());
                const float wy = static_cast<float>(hubPos.GetY());
                const float wz = static_cast<float>(hubPos.GetZ());
                const float contactThresh = rW * 0.85f + kTrunkRadiusM;
                const float contactThreshSq = contactThresh * contactThresh;

                for (std::size_t tidx = 0; tidx < impl_->tree_system.count(); ++tidx) {
                    auto& rec = impl_->tree_system.trees()[tidx];
                    if (rec.state != DestructibleTreeState::Standing &&
                        rec.state != DestructibleTreeState::Bending) {
                        continue;
                    }
                    const float tx = rec.config.world_position[0];
                    const float ty = rec.config.world_position[1];
                    const float tz = rec.config.world_position[2];
                    if (wy + rW < ty - 0.25f || wy - rW > ty + 2.80f) {
                        continue;
                    }
                    const float dx = tx - wx;
                    const float dz = tz - wz;
                    const float distSq = dx * dx + dz * dz;
                    if (distSq >= contactThreshSq) {
                        continue;
                    }
                    std::array<float, 3> pDirXZ{0.0f, 0.0f, -1.0f};
                    if (preTreeHorizSpeed > 0.15f) {
                        pDirXZ = {preTreeVel.GetX() / preTreeHorizSpeed, 0.0f, preTreeVel.GetZ() / preTreeHorizSpeed};
                    } else if (distSq > 1.0e-6f) {
                        const float d = std::sqrt(distSq);
                        pDirXZ = {dx / d, 0.0f, dz / d};
                    }
                    const float wheelImpNs = impl_->chassis_mass_kg * std::max(preTreeHorizSpeed, 0.5f) * 0.60f;
                    const float effectiveUproot = rec.config.uproot_impulse_ns * std::max(0.15f, rec.root_integrity);
                    if (impl_->chassis_mass_kg >= 5000.0f || wheelImpNs >= effectiveUproot) {
                        impl_->tree_system.uprootToDynamic(
                            impl_->physics_system.get(),
                            impl_->chassis_body_id,
                            impl_->chassis_mass_kg,
                            impl_->chassis_config.front_bumper_bottom_y,
                            rec,
                            tidx,
                            pDirXZ,
                            wheelImpNs,
                            true
                        );
                        treeContactOrUprootThisStep = true;
                    } else {
                        if (rec.state == DestructibleTreeState::Standing) {
                            rec.state = DestructibleTreeState::Bending;
                            rec.state_timer_s = 0.0f;
                            impl_->physics_system->GetBodyInterface().SetObjectLayer(rec.body_id, Layers::MOVING);
                            impl_->physics_system->GetBodyInterface().SetMotionType(rec.body_id, JPH::EMotionType::Kinematic, JPH::EActivation::Activate);
                        }
                        rec.active_push_contact = true;
                        rec.last_push_dir_xz = pDirXZ;
                        rec.bend_axis_xz = {pDirXZ[2], 0.0f, -pDirXZ[0]};
                        rec.bend_angular_vel_rad_s += std::clamp(wheelImpNs / std::max(1.0f, rec.config.uproot_impulse_ns), 0.15f, 1.8f);
                        treeContactOrUprootThisStep = true;
                    }
                }
            }
        }
    }

    for (auto& rec : impl_->tree_system.trees()) {
        if (!treeContactOrUprootThisStep) {
            rec.active_push_contact = false;
        }
        if (rec.state == DestructibleTreeState::Bending && !rec.body_id.IsInvalid()) {
            const JPH::RVec3 basePos(
                rec.config.world_position[0],
                rec.config.world_position[1],
                rec.config.world_position[2]
            );
            const JPH::Quat targetRot = DestructibleTreeSystem::computeTiltRotation(
                rec.config.yaw_rad,
                rec.bend_axis_xz,
                rec.bend_angle_rad
            );
            impl_->physics_system->GetBodyInterface().MoveKinematic(rec.body_id, basePos, targetRot, dt);
        }
    }

    constexpr int cCollisionSteps = 2;
    const JPH::EPhysicsUpdateError err = impl_->physics_system->Update(
        dt,
        cCollisionSteps,
        impl_->temp_allocator.get(),
        impl_->job_system.get()
    );
    if (!impl_->is_tracked && impl_->vehicle_constraint && !impl_->chassis_body_id.IsInvalid()) {
        const std::size_t wheelTotal = impl_->totalWheelCount();
        const float substepDt = dt / static_cast<float>(cCollisionSteps);
        float totalDriveN = 0.0f;
        for (std::size_t wi = 0; wi < 4 && wi < wheelTotal; ++wi) {
            const JPH::Wheel* w = impl_->getWheelPtr(wi);
            const auto* wv = static_cast<const JPH::WheelWV*>(w);
            const float longForceN = (wv && substepDt > 0.0f) ? (wv->GetLongitudinalLambda() / substepDt) : 0.0f;
            impl_->wheel_longitudinal_force_n[wi] = longForceN;
            totalDriveN += longForceN;
        }
        impl_->last_force_budget.tire_drive_force_n = totalDriveN;
        const JPH::Quat rot = impl_->physics_system->GetBodyInterface().GetRotation(impl_->chassis_body_id);
        const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
        impl_->last_force_budget.gravity_parallel_n = impl_->chassis_mass_kg * 9.81f * fwd.GetY();
    }
    if (impl_->vehicle_constraint && impl_->diff_locks_enabled && impl_->chassis_mass_kg > 5000.0f) {
        const std::size_t wheelTotal = impl_->totalWheelCount();
        const bool anyFrozen = impl_->wheel_frozen[0] || impl_->wheel_frozen[1] ||
            impl_->wheel_frozen[2] || impl_->wheel_frozen[3];
        if (wheelTotal == 4 && impl_->four_wheel_drive_enabled && !anyFrozen) {
            const float commonOmega = 0.25f * (
                impl_->getWheelPtr(0)->GetAngularVelocity() + impl_->getWheelPtr(1)->GetAngularVelocity() +
                impl_->getWheelPtr(2)->GetAngularVelocity() + impl_->getWheelPtr(3)->GetAngularVelocity()
            );
            for (std::size_t wi = 0; wi < 4; ++wi) {
                impl_->getWheelPtr(wi)->SetAngularVelocity(commonOmega);
            }
        }
    }
    if (err != JPH::EPhysicsUpdateError::None) {
        return false;
    }

    {
        const float forceAlpha = 1.0f - std::exp(-dt / 0.055f);
        impl_->smoothed_drive_force_xz += (impl_->last_substep_drive_force_xz - impl_->smoothed_drive_force_xz) * forceAlpha;
    }

    {
        auto& dmgEvents = impl_->scratch_damage_impacts;
        dmgEvents.clear();
        {
            std::lock_guard<std::mutex> lock(impl_->tree_contact_mutex);
            dmgEvents.swap(impl_->pending_damage_impacts);
        }
        for (const auto& dm : dmgEvents) {
            impl_->applyDamageImpact(dm);
        }
        // Apply deflated-tire rolling drag (wheeled) or asymmetric track drag (MT-LB)
        if (!impl_->chassis_body_id.IsInvalid()) {
            JPH::BodyInterface& dmgBI = impl_->physics_system->GetBodyInterface();
            const JPH::Vec3 dmgVel = dmgBI.GetLinearVelocity(impl_->chassis_body_id);
            const float dmgSpd = std::hypot(dmgVel.GetX(), dmgVel.GetZ());
            if (dmgSpd > 0.10f) {
                const JPH::Vec3 hDir(dmgVel.GetX() / dmgSpd, 0.0f, dmgVel.GetZ() / dmgSpd);
                if (impl_->is_tracked) {
                    const JPH::Quat q = dmgBI.GetRotation(impl_->chassis_body_id).Normalized();
                    const JPH::RVec3 p = dmgBI.GetPosition(impl_->chassis_body_id);
                    const JPH::Vec3 right = q * JPH::Vec3(1.0f, 0.0f, 0.0f);
                    for (std::size_t s = 0; s < 2; ++s) {
                        const float td = impl_->damage_state.track_damage[s];
                        if (td > 0.05f) {
                            const float sideSign = (s == 0) ? -1.0f : 1.0f;
                            const float dragN = td * impl_->chassis_mass_kg * 0.45f;
                            dmgBI.AddForce(
                                impl_->chassis_body_id,
                                hDir * (-dragN),
                                p + JPH::RVec3(right * (sideSign * impl_->chassis_config.half_extents[0])),
                                JPH::EActivation::DontActivate
                            );
                        }
                    }
                } else {
                    float totalDefl = 0.0f;
                    for (const auto& wd : impl_->damage_state.wheels) {
                        totalDefl += wd.tire_deflation;
                    }
                    if (totalDefl > 0.01f) {
                        const float flatDragN = totalDefl * (impl_->chassis_mass_kg * 9.81f * 0.055f);
                        dmgBI.AddForce(impl_->chassis_body_id, hDir * (-flatDragN), JPH::EActivation::DontActivate);
                    }
                }
            }
        }
    }

    {
        auto& contactEvents = impl_->scratch_tree_contacts;
        contactEvents.clear();
        {
            std::lock_guard<std::mutex> lock(impl_->tree_contact_mutex);
            contactEvents.swap(impl_->pending_tree_contacts);
        }
        if (impl_->tree_system.stepContactsAndStates(
                *impl_->physics_system,
                impl_->chassis_body_id,
                impl_->chassis_mass_kg,
                impl_->chassis_config.front_bumper_bottom_y,
                impl_->smoothed_drive_force_xz,
                contactEvents,
                dt)) {
            treeContactOrUprootThisStep = true;
        }
    }

    // Hard velocity-spike guard: tree contacts/transitions may never accelerate or launch the vehicle.
    if (treeContactOrUprootThisStep && !impl_->chassis_body_id.IsInvalid()) {
        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        const JPH::Vec3 postVel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        const float postHoriz = std::hypot(postVel.GetX(), postVel.GetZ());
        if (postHoriz > preTreeHorizSpeed + 0.15f && postHoriz > 0.10f) {
            const float targetHoriz = preTreeHorizSpeed + 0.05f;
            const float scale = targetHoriz / postHoriz;
            bodyInterface.SetLinearVelocity(
                impl_->chassis_body_id,
                JPH::Vec3(postVel.GetX() * scale, std::min(postVel.GetY(), preTreeVel.GetY() + 0.15f), postVel.GetZ() * scale)
            );
        }
    }

    applyPostStepIceDamping(
        PostStepIceDampingContext{
            impl_->physics_system.get(),
            impl_->vehicle_constraint.GetPtr(),
            impl_->chassis_body_id,
            &impl_->wheel_frozen,
            &impl_->wheel_submerged,
            &impl_->wheel_locked_steer_rad,
            &impl_->wheel_locked_angle_rad,
            &impl_->wheel_base_max_steer_rad,
            impl_->ice_entrapment,
            &impl_->current_steering_input
        },
        dt
    );

    {
        const std::size_t wheelTotal = impl_->vehicle_constraint ? impl_->totalWheelCount() : 0u;
        const std::array<JPH::Wheel*, 4> wheelPtrs{
            impl_->vehicle_constraint ? impl_->getWheelPtr(0) : nullptr,
            impl_->vehicle_constraint ? impl_->getWheelPtr(1) : nullptr,
            impl_->vehicle_constraint ? impl_->getWheelPtr(2) : nullptr,
            impl_->vehicle_constraint ? impl_->getWheelPtr(3) : nullptr
        };
        updatePostStepDriveMetrics(
            PostStepDriveMetricsContext{
                impl_->physics_system.get(),
                impl_->vehicle_constraint.GetPtr(),
                impl_->chassis_body_id,
                impl_->is_tracked,
                impl_->low_range_enabled,
                impl_->current_forward_input,
                impl_->track_wheel_radius_m,
                &impl_->initial_vehicle_config,
                impl_->has_prev_chassis_vel,
                &impl_->prev_chassis_vel,
                &impl_->last_lateral_accel_mps2,
                wheelTotal,
                wheelPtrs,
                impl_->has_prev_wheel_lengths,
                &impl_->prev_wheel_lengths,
                &impl_->last_wheel_velocities,
                &impl_->last_wheel_forces,
                &impl_->track_linear_vel_mps,
                &impl_->track_scroll_dist_m,
                &impl_->track_wheel_lengths,
                &impl_->track_wheel_forces,
                &Impl::kTrackCornerIndices
            },
            dt
        );
    }

    if (impl_->tire_track_system) {
        updateTireTracksAndPivotFill(
            TireTrackUpdateContext{
                impl_->physics_system.get(),
                impl_->tire_track_system,
                impl_->vehicle_constraint.GetPtr(),
                impl_->chassis_body_id,
                impl_->is_tracked,
                impl_->track_width_m,
                &impl_->initial_vehicle_config,
                &impl_->track_ratio,
                &impl_->track_wheel_forces,
                &impl_->tracked_strip_has_anchor,
                &impl_->tracked_strip_anchor_pos,
                &impl_->tracked_strip_anchor_lat
            },
            wheelContactSamples()
        );
    }

    if (!impl_->in_step_frame) {
        impl_->syncRenderPosesToCurrent();
    }

    return true;
}

bool PhysicsWorld::isPaused() const noexcept {
    return impl_ ? impl_->paused : true;
}

void PhysicsWorld::setPaused(bool paused) noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->paused != paused) {
        impl_->paused = paused;
        impl_->accumulator = 0.0f;
        impl_->syncRenderPosesToCurrent();
    }
    if (!paused) {
        impl_->has_started_simulation = true;
        impl_->placement_mode_active = false;
    }
}

void PhysicsWorld::togglePaused() noexcept {
    if (!impl_) {
        return;
    }
    setPaused(!impl_->paused);
}

void PhysicsWorld::setSteeringTarget(float targetRightInput) noexcept {
    if (!impl_) {
        return;
    }
    impl_->target_steering_input = std::isfinite(targetRightInput)
        ? std::clamp(targetRightInput, -1.0f, 1.0f)
        : 0.0f;
}

float PhysicsWorld::steeringInput() const noexcept {
    return impl_ ? impl_->current_steering_input : 0.0f;
}

void PhysicsWorld::setDriveTarget(float targetDriveInput) noexcept {
    if (!impl_) {
        return;
    }
    impl_->target_drive_input = std::isfinite(targetDriveInput)
        ? std::clamp(targetDriveInput, -1.0f, 1.0f)
        : 0.0f;
}

float PhysicsWorld::throttleInput() const noexcept {
    return impl_ ? std::abs(impl_->current_forward_input) : 0.0f;
}

float PhysicsWorld::brakeInput() const noexcept {
    return impl_ ? impl_->current_brake_input : 0.0f;
}

void PhysicsWorld::setHandBrakeTarget(float targetHandBrakeInput) noexcept {
    if (!impl_) {
        return;
    }
    impl_->target_hand_brake_input = std::isfinite(targetHandBrakeInput)
        ? std::clamp(targetHandBrakeInput, 0.0f, 1.0f)
        : 0.0f;
}

void PhysicsWorld::toggleHandBrake() noexcept {
    if (!impl_ || impl_->paused) {
        return;
    }
    impl_->target_hand_brake_input = (impl_->target_hand_brake_input >= 0.5f) ? 0.0f : 1.0f;
    impl_->current_hand_brake_input = impl_->target_hand_brake_input;
}

float PhysicsWorld::handBrakeInput() const noexcept {
    return impl_ ? impl_->current_hand_brake_input : 0.0f;
}

namespace {

void applyDrivetrainSettings(
    JPH::VehicleConstraint* constraint,
    bool fourWheelDrive,
    bool diffLocksEnabled
) noexcept {
    if (!constraint) {
        return;
    }
    auto* controller = static_cast<JPH::WheeledVehicleController*>(constraint->GetController());
    if (!controller) {
        return;
    }
    constexpr float kOpenSlip = std::numeric_limits<float>::max();
    constexpr float kLockedSlip = 1.05f; // Strictly > 1.0f per Jolt requirements

    const float frontTorque = fourWheelDrive ? 0.5f : 0.0f;
    const float rearTorque = fourWheelDrive ? 0.5f : 1.0f;
    const float centerSlip = fourWheelDrive ? kLockedSlip : kOpenSlip;
    const float axleSlip = diffLocksEnabled ? kLockedSlip : kOpenSlip;

    controller->SetDifferentialLimitedSlipRatio(centerSlip);
    auto& diffs = controller->GetDifferentials();
    if (diffs.size() >= 2) {
        diffs[0].mEngineTorqueRatio = frontTorque;
        diffs[0].mLeftRightSplit = 0.5f;
        diffs[0].mLimitedSlipRatio = axleSlip;
        diffs[1].mEngineTorqueRatio = rearTorque;
        diffs[1].mLeftRightSplit = 0.5f;
        diffs[1].mLimitedSlipRatio = axleSlip;
    }
}

void applyArticulatedDrivetrain(
    JPH::VehicleConstraint* frontConstraint,
    JPH::VehicleConstraint* rearConstraint,
    float baseMaxTorque,
    bool fourWheelDrive,
    bool diffLocksEnabled
) noexcept {
    constexpr float kOpenSlip = std::numeric_limits<float>::max();
    constexpr float kLockedSlip = 1.05f;
    const float axleSlip = diffLocksEnabled ? kLockedSlip : kOpenSlip;
    const float frontTorque = fourWheelDrive ? (0.5f * baseMaxTorque) : 0.0f;
    const float rearTorque = fourWheelDrive ? (0.5f * baseMaxTorque) : baseMaxTorque;
    auto configureOne = [&](JPH::VehicleConstraint* vc, float maxTorque) {
        if (!vc) return;
        auto* ctrl = static_cast<JPH::WheeledVehicleController*>(vc->GetController());
        if (!ctrl) return;
        ctrl->GetEngine().mMaxTorque = maxTorque;
        ctrl->SetDifferentialLimitedSlipRatio(kOpenSlip);
        auto& diffs = ctrl->GetDifferentials();
        if (!diffs.empty()) {
            diffs[0].mEngineTorqueRatio = 1.0f; // Jolt requires sum == 1.0; 2H disconnects clutch/gear below
            diffs[0].mLeftRightSplit = 0.5f;
            diffs[0].mLimitedSlipRatio = axleSlip;
        }
        if (maxTorque <= 0.0f) {
            ctrl->GetTransmission().Set(0, 0.0f);
        }
    };
    configureOne(frontConstraint, frontTorque);
    configureOne(rearConstraint, rearTorque);
}

} // namespace

void PhysicsWorld::setLowRange(bool enabled) noexcept {
    if (!impl_) {
        return;
    }
    impl_->low_range_enabled = enabled;
    if (impl_->is_tracked || impl_->is_walker) {
        return;
    }
    if (impl_->vehicle_constraint) {
        const float baseMaxTorque = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->engine_max_torque_nm
            : 560.0f;
        const float baseFirst = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->base_first_gear_ratio
            : kBaseFirstGearRatio;
        const float baseReverse = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->base_reverse_gear_ratio
            : kBaseReverseGearRatio;
        const float baseShiftUp = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->shift_up_rpm
            : 3400.0f;
        const float effectiveLowRange = (impl_->chassis_mass_kg > 5000.0f)
            ? std::min(kLowRangeRatio, 54.0f / std::max(std::abs(baseFirst), 1.0f))
            : std::min(kLowRangeRatio, 38.0f / std::max(std::abs(baseFirst), 1.0f));
        auto updateTrans = [&](JPH::VehicleConstraint* vc, bool setEngineMax) {
            if (!vc) return;
            if (auto* controller = static_cast<JPH::WheeledVehicleController*>(vc->GetController())) {
                auto& trans = controller->GetTransmission();
                auto& engine = controller->GetEngine();
                if (enabled) {
                    if (!trans.mGearRatios.empty()) {
                        trans.mGearRatios[0] = baseFirst * effectiveLowRange;
                    }
                    if (!trans.mReverseGearRatios.empty()) {
                        trans.mReverseGearRatios[0] = baseReverse * effectiveLowRange;
                    }
                    trans.mShiftUpRPM = 100000.0f;
                    if (setEngineMax) engine.mMaxTorque = baseMaxTorque;
                    if (trans.GetCurrentGear() > 1) {
                        trans.Set(1, 1.0f);
                    }
                } else {
                    if (!trans.mGearRatios.empty()) {
                        trans.mGearRatios[0] = baseFirst;
                    }
                    if (!trans.mReverseGearRatios.empty()) {
                        trans.mReverseGearRatios[0] = baseReverse;
                    }
                    trans.mShiftUpRPM = baseShiftUp;
                    if (setEngineMax) engine.mMaxTorque = baseMaxTorque;
                }
            }
        };
        if (impl_->is_articulated) {
            updateTrans(impl_->vehicle_constraint.GetPtr(), false);
            updateTrans(impl_->rear_vehicle_constraint.GetPtr(), false);
            applyArticulatedDrivetrain(
                impl_->vehicle_constraint.GetPtr(),
                impl_->rear_vehicle_constraint.GetPtr(),
                baseMaxTorque,
                impl_->four_wheel_drive_enabled,
                impl_->diff_locks_enabled
            );
        } else {
            updateTrans(impl_->vehicle_constraint.GetPtr(), true);
            applyDrivetrainSettings(
                impl_->vehicle_constraint.GetPtr(),
                impl_->four_wheel_drive_enabled,
                impl_->diff_locks_enabled
            );
        }
    }
}

void PhysicsWorld::toggleLowRange() noexcept {
    if (!impl_) {
        return;
    }
    setLowRange(!impl_->low_range_enabled);
}

bool PhysicsWorld::isLowRange() const noexcept {
    return impl_ ? impl_->low_range_enabled : false;
}

void PhysicsWorld::setFourWheelDrive(bool enabled) noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->is_tracked || impl_->is_walker) {
        impl_->four_wheel_drive_enabled = true;
        return;
    }
    impl_->four_wheel_drive_enabled = enabled;
    if (impl_->is_articulated) {
        const float baseMaxTorque = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->engine_max_torque_nm
            : 1150.0f;
        applyArticulatedDrivetrain(
            impl_->vehicle_constraint.GetPtr(),
            impl_->rear_vehicle_constraint.GetPtr(),
            baseMaxTorque,
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
    } else {
        applyDrivetrainSettings(
            impl_->vehicle_constraint.GetPtr(),
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
    }
}

void PhysicsWorld::toggleFourWheelDrive() noexcept {
    if (!impl_ || impl_->is_tracked || impl_->is_walker) {
        return;
    }
    setFourWheelDrive(!impl_->four_wheel_drive_enabled);
}

bool PhysicsWorld::isFourWheelDrive() const noexcept {
    return impl_ ? (impl_->is_walker ? true : impl_->four_wheel_drive_enabled) : false;
}

void PhysicsWorld::setDiffLocks(bool enabled) noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->is_tracked || impl_->is_walker) {
        impl_->diff_locks_enabled = true;
        return;
    }
    impl_->diff_locks_enabled = enabled;
    if (impl_->is_articulated) {
        const float baseMaxTorque = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->engine_max_torque_nm
            : 1150.0f;
        applyArticulatedDrivetrain(
            impl_->vehicle_constraint.GetPtr(),
            impl_->rear_vehicle_constraint.GetPtr(),
            baseMaxTorque,
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
    } else {
        applyDrivetrainSettings(
            impl_->vehicle_constraint.GetPtr(),
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
    }
}

void PhysicsWorld::toggleDiffLocks() noexcept {
    if (!impl_ || impl_->is_tracked || impl_->is_walker) {
        return;
    }
    setDiffLocks(!impl_->diff_locks_enabled);
}

bool PhysicsWorld::isDiffLocksEnabled() const noexcept {
    return impl_ ? (impl_->is_walker ? true : impl_->diff_locks_enabled) : false;
}

DrivetrainState PhysicsWorld::drivetrainState() const noexcept {
    DrivetrainState state{};
    if (!impl_) {
        return state;
    }
    state.four_wheel_drive = impl_->four_wheel_drive_enabled;
    state.diff_locks_enabled = impl_->diff_locks_enabled;
    constexpr float kOpenSlip = std::numeric_limits<float>::max();
    constexpr float kLockedSlip = 1.05f;
    state.front_torque_ratio = impl_->four_wheel_drive_enabled ? 0.5f : 0.0f;
    state.rear_torque_ratio = impl_->four_wheel_drive_enabled ? 0.5f : 1.0f;
    state.center_limited_slip_ratio = impl_->four_wheel_drive_enabled ? kLockedSlip : kOpenSlip;
    state.front_limited_slip_ratio = impl_->diff_locks_enabled ? kLockedSlip : kOpenSlip;
    state.rear_limited_slip_ratio = impl_->diff_locks_enabled ? kLockedSlip : kOpenSlip;
    if (!impl_->is_tracked && impl_->vehicle_constraint) {
        if (const auto* controller = static_cast<const JPH::WheeledVehicleController*>(
                impl_->vehicle_constraint->GetController())) {
            state.center_limited_slip_ratio = controller->GetDifferentialLimitedSlipRatio();
            const auto& diffs = controller->GetDifferentials();
            if (diffs.size() >= 2) {
                state.front_torque_ratio = diffs[0].mEngineTorqueRatio;
                state.front_limited_slip_ratio = diffs[0].mLimitedSlipRatio;
                state.rear_torque_ratio = diffs[1].mEngineTorqueRatio;
                state.rear_limited_slip_ratio = diffs[1].mLimitedSlipRatio;
            }
        }
    }
    return state;
}

void PhysicsWorld::recoverVehicleInPlace() noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return;
    }

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    JPH::RVec3 pos{};
    JPH::Quat rot{};
    bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, pos, rot);

    // Compute yaw from projected forward (-Z) vector in XZ plane; fallback to right (+X) if vertical
    const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
    float fx = fwd.GetX();
    float fz = fwd.GetZ();
    if (fx * fx + fz * fz < 1.0e-4f) {
        const JPH::Vec3 right = rot * JPH::Vec3(1.0f, 0.0f, 0.0f);
        fx = right.GetZ();
        fz = -right.GetX();
    }
    const float yaw = (fx * fx + fz * fz > 1.0e-6f) ? std::atan2(-fx, -fz) : 0.0f;
    const JPH::Quat targetRot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), yaw);

    // Reset sand sinkage & restore Jolt wheel attachment/radius so wheels are freed from dug ruts
    impl_->wheel_sand_factor.fill(0.0f);
    impl_->wheel_snow_depth_m.fill(0.0f);
    impl_->wheel_snow_compaction.fill(0.0f);
    impl_->wheel_snow_wetness.fill(0.0f);
    impl_->last_force_budget = ForceBudgetTelemetry{};
    impl_->wheel_longitudinal_force_n.fill(0.0f);
    impl_->wheel_has_last_snow_carve.fill(false);
    impl_->resetDamage();
    impl_->snow_actively_plowing = false;
    impl_->snow_reverse_plowing = false;
    impl_->snow_underbody_stuck = false;
    impl_->snow_bumper_pile_m3 = 0.0f;
    impl_->snow_bumper_cutting_m = 0.0f;
    impl_->snow_spray_speed_mps = 0.0f;
    impl_->track_low_gear_hold = false;
    impl_->tracked_plow_drag_smooth_n = 0.0f;
    impl_->tracked_strip_has_anchor.fill(false);
    if (impl_->snow_system) {
        impl_->snow_system->resetPlowState();
    }
    impl_->wheel_extra_sinkage_m.fill(0.0f);
    impl_->wheel_own_sinkage_m.fill(0.0f);
    impl_->wheel_sinkage_m.fill(0.0f);
    impl_->wheel_dig_rate_mps.fill(0.0f);
    impl_->wheel_on_ice.fill(false);
    impl_->wheel_submerged.fill(false);
    impl_->wheel_frozen.fill(false);
    impl_->wheel_ice_entrapment.fill(0.0f);
    impl_->wheel_locked_steer_rad.fill(0.0f);
    impl_->wheel_locked_angle_rad.fill(0.0f);
    impl_->chassis_submerged = false;
    impl_->ice_entrapment = 0.0f;
    if (impl_->vehicle_constraint) {
        const std::size_t wheelTotal = impl_->totalWheelCount();
        for (std::size_t i = 0; i < 4 && i < wheelTotal; ++i) {
            JPH::Wheel* w = impl_->getWheelPtr(i);
            auto* wsMut = const_cast<JPH::WheelSettings*>(w->GetSettings());
            wsMut->mPosition.SetY(impl_->wheel_base_attachment_y[i]);
            wsMut->mSuspensionSpring.mDamping = impl_->wheel_base_damping_ratio[i];
            wsMut->mRadius = impl_->wheel_radii[i];
            w->SetAngularVelocity(0.0f);
        }
        if (impl_->is_tracked) {
            const auto& allWheels = impl_->vehicle_constraint->GetWheels();
            for (JPH::Wheel* w : allWheels) {
                if (w) {
                    w->SetAngularVelocity(0.0f);
                }
            }
            if (auto* tv = static_cast<JPH::TrackedVehicleController*>(
                    impl_->vehicle_constraint->GetController())) {
                tv->GetTracks()[0].mAngularVelocity = 0.0f;
                tv->GetTracks()[1].mAngularVelocity = 0.0f;
            }
        }
    }

    // Sample maximum terrain (+ load-bearing ice) height under center and all 4 wheel footprints under targetRot
    const float cx = static_cast<float>(pos.GetX());
    const float cz = static_cast<float>(pos.GetZ());
    auto sampleSupportY = [&](float x, float z) noexcept -> float {
        float h = (impl_->terrain_data.has_value() && impl_->terrain_data->isValid())
            ? impl_->terrain_data->sampleHeight(x, z)
            : static_cast<float>(pos.GetY());
        if (impl_->ice_system && impl_->water_config.enabled) {
            const auto iceS = impl_->ice_system->sampleAt(x, z);
            if (iceS.supportsLoadKg(impl_->chassis_mass_kg)) {
                h = std::max(h, impl_->water_config.water_level_y);
            }
        }
        return h;
    };
    float maxGroundY = sampleSupportY(cx, cz);
    if (impl_->initial_vehicle_config.has_value()) {
        for (std::size_t i = 0; i < 4; ++i) {
            const auto& ap = impl_->initial_vehicle_config->wheels[i].attachment_position;
            const JPH::Vec3 wOff = targetRot * JPH::Vec3(ap[0], 0.0f, ap[2]);
            maxGroundY = std::max(maxGroundY, sampleSupportY(cx + wOff.GetX(), cz + wOff.GetZ()));
        }
    }

    // At neutral Defender ride height, tire bottoms sit near root local Y = 0.0 m;
    // lift chassis root 0.50 m above maxGroundY so all 4 tires clear the terrain by 0.50 m.
    const float targetRootY = maxGroundY + 0.50f;
    const JPH::RVec3 targetPos(
        static_cast<JPH::Real>(cx),
        static_cast<JPH::Real>(targetRootY),
        static_cast<JPH::Real>(cz)
    );
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        targetPos,
        targetRot,
        JPH::EActivation::Activate
    );
    bodyInterface.SetLinearVelocity(impl_->chassis_body_id, JPH::Vec3::sZero());
    bodyInterface.SetAngularVelocity(impl_->chassis_body_id, JPH::Vec3::sZero());
    bodyInterface.ActivateBody(impl_->chassis_body_id);
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        bodyInterface.SetPositionAndRotation(
            impl_->rear_chassis_body_id,
            targetPos,
            targetRot,
            JPH::EActivation::Activate
        );
        bodyInterface.SetLinearAndAngularVelocity(
            impl_->rear_chassis_body_id,
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero()
        );
        bodyInterface.ActivateBody(impl_->rear_chassis_body_id);
        if (impl_->articulation_constraint) {
            impl_->articulation_constraint->SetTargetOrientationCS(JPH::Quat::sIdentity());
        }
    }
    impl_->prev_chassis_vel = JPH::Vec3::sZero();
    impl_->has_prev_chassis_vel = false;
    impl_->syncRenderPosesToCurrent();
}

void PhysicsWorld::setChassisRotationEulerForTest(float pitchRad, float yawRad, float rollRad) noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return;
    }
    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::RVec3 pos = bodyInterface.GetPosition(impl_->chassis_body_id);
    const JPH::Quat q = JPH::Quat::sEulerAngles(JPH::Vec3(pitchRad, yawRad, rollRad));
    bodyInterface.SetPositionAndRotation(impl_->chassis_body_id, pos, q, JPH::EActivation::Activate);
    impl_->syncRenderPosesToCurrent();
}

bool PhysicsWorld::hasStartedSimulation() const noexcept {
    return impl_ ? impl_->has_started_simulation : false;
}

bool PhysicsWorld::isPlacementModeActive() const noexcept {
    return impl_ && !impl_->has_started_simulation && impl_->paused && impl_->placement_mode_active;
}

void PhysicsWorld::setPlacementModeActive(bool active) noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->has_started_simulation || !impl_->paused) {
        impl_->placement_mode_active = false;
        return;
    }
    impl_->placement_mode_active = active;
}

void PhysicsWorld::togglePlacementMode() noexcept {
    if (!impl_) {
        return;
    }
    setPlacementModeActive(!impl_->placement_mode_active);
}

bool PhysicsWorld::translateVehiclePreSimulation(const std::array<float, 3>& deltaMeters) noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return false;
    }
    if (impl_->has_started_simulation || !impl_->paused || !impl_->placement_mode_active) {
        return false;
    }
    if (!std::isfinite(deltaMeters[0]) || !std::isfinite(deltaMeters[1]) || !std::isfinite(deltaMeters[2])) {
        return false;
    }

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    JPH::RVec3 pos{};
    JPH::Quat rot{};
    bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, pos, rot);
    const JPH::RVec3 newPos(
        pos.GetX() + static_cast<JPH::Real>(deltaMeters[0]),
        pos.GetY() + static_cast<JPH::Real>(deltaMeters[1]),
        pos.GetZ() + static_cast<JPH::Real>(deltaMeters[2])
    );
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        newPos,
        rot,
        JPH::EActivation::DontActivate
    );
    bodyInterface.SetLinearAndAngularVelocity(
        impl_->chassis_body_id,
        JPH::Vec3::sZero(),
        JPH::Vec3::sZero()
    );
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        bodyInterface.SetPositionAndRotation(
            impl_->rear_chassis_body_id,
            newPos,
            rot,
            JPH::EActivation::DontActivate
        );
        bodyInterface.SetLinearAndAngularVelocity(
            impl_->rear_chassis_body_id,
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero()
        );
    }
    impl_->accumulator = 0.0f;
    impl_->syncRenderPosesToCurrent();
    if (impl_->is_walker) {
        impl_->walker_controller.reset(chassisWorldMatrix());
    }
    return true;
}

bool PhysicsWorld::rotateVehicleYawPreSimulation(float deltaYawRadians) noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return false;
    }
    if (impl_->has_started_simulation || !impl_->paused || !impl_->placement_mode_active) {
        return false;
    }
    if (!std::isfinite(deltaYawRadians)) {
        return false;
    }

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    JPH::RVec3 pos{};
    JPH::Quat rot{};
    bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, pos, rot);
    const JPH::Quat deltaQ = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), deltaYawRadians);
    const JPH::Quat newRot = (deltaQ * rot).Normalized();
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        pos,
        newRot,
        JPH::EActivation::DontActivate
    );
    bodyInterface.SetLinearAndAngularVelocity(
        impl_->chassis_body_id,
        JPH::Vec3::sZero(),
        JPH::Vec3::sZero()
    );
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        bodyInterface.SetPositionAndRotation(
            impl_->rear_chassis_body_id,
            pos,
            newRot,
            JPH::EActivation::DontActivate
        );
        bodyInterface.SetLinearAndAngularVelocity(
            impl_->rear_chassis_body_id,
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero()
        );
    }
    impl_->accumulator = 0.0f;
    impl_->syncRenderPosesToCurrent();
    if (impl_->is_walker) {
        impl_->walker_controller.reset(chassisWorldMatrix());
    }
    return true;
}

void PhysicsWorld::resetVehicleDamage() noexcept {
    if (impl_) {
        impl_->resetDamage();
    }
}

VehicleDamageState PhysicsWorld::vehicleDamageState() const noexcept {
    if (!impl_) {
        return {};
    }
    return impl_->damage_state;
}

bool PhysicsWorld::teleportVehicleTo(
    const std::array<float, 3>& position,
    float yawRad
) noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return false;
    }
    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::Quat rot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), yawRad);
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        JPH::RVec3(position[0], position[1], position[2]),
        rot,
        JPH::EActivation::Activate
    );
    bodyInterface.SetLinearAndAngularVelocity(
        impl_->chassis_body_id,
        JPH::Vec3::sZero(),
        JPH::Vec3::sZero()
    );
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        bodyInterface.SetPositionAndRotation(
            impl_->rear_chassis_body_id,
            JPH::RVec3(position[0], position[1], position[2]),
            rot,
            JPH::EActivation::Activate
        );
        bodyInterface.SetLinearAndAngularVelocity(
            impl_->rear_chassis_body_id,
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero()
        );
        if (impl_->articulation_constraint) {
            impl_->articulation_constraint->SetTargetOrientationCS(JPH::Quat::sIdentity());
        }
    }
    impl_->accumulator = 0.0f;
    impl_->syncRenderPosesToCurrent();
    if (impl_->is_walker) {
        impl_->walker_controller.reset(chassisWorldMatrix());
    }
    return true;
}

float PhysicsWorld::preSimulationMoveSpeedMps() const noexcept {
    return impl_ ? impl_->pre_simulation_move_speed_mps : 6.0f;
}

float PhysicsWorld::preSimulationYawSpeedDegPerSec() const noexcept {
    return impl_ ? impl_->pre_simulation_yaw_speed_deg_per_sec : 90.0f;
}

bool PhysicsWorld::resetScene(std::string& error) {
    error.clear();
    if (!impl_ || !impl_->physics_system || !impl_->initial_vehicle_config.has_value()) {
        error = "Cannot reset scene: vehicle has not been initialized.";
        return false;
    }

    const VehicleSuspensionConfig savedConfig = *impl_->initial_vehicle_config;
    impl_->paused = impl_->config.start_paused;
    impl_->accumulator = 0.0f;
    if (!createSuspendedVehicle(savedConfig, error)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->tree_contact_mutex);
        impl_->pending_tree_contacts.clear();
        impl_->pending_damage_impacts.clear();
        impl_->damage_tracker.reset(impl_->damage_state);
    }
    impl_->tree_system.clearPendingEvents();
    if (!impl_->tree_system.reattachAllBodies(*impl_->physics_system, error)) {
        return false;
    }
    impl_->physics_system->OptimizeBroadPhase();
    return true;
}

bool PhysicsWorld::hasTerrainCollider() const noexcept {
    return impl_ && !impl_->terrain_body_id.IsInvalid();
}

bool PhysicsWorld::hasChassisBody() const noexcept {
    return impl_ && !impl_->chassis_body_id.IsInvalid();
}

bool PhysicsWorld::hasVehicleConstraint() const noexcept {
    return impl_ && impl_->vehicle_constraint != nullptr;
}

std::size_t PhysicsWorld::wheelCount() const noexcept {
    if (!impl_ || !impl_->vehicle_constraint) {
        return 0;
    }
    return impl_->totalWheelCount();
}

std::array<float, 16> PhysicsWorld::chassisWorldMatrix() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    return toColumnMajorArray(bodyInterface.GetWorldTransform(impl_->chassis_body_id));
}

std::array<float, 16> PhysicsWorld::rearChassisWorldMatrix() const noexcept {
    if (!impl_ || !impl_->is_articulated || !impl_->physics_system || impl_->rear_chassis_body_id.IsInvalid()) {
        return chassisWorldMatrix();
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    return toColumnMajorArray(bodyInterface.GetWorldTransform(impl_->rear_chassis_body_id));
}

std::array<float, 16> PhysicsWorld::wheelWorldMatrix(std::size_t wheelIndex) const noexcept {
    if (!impl_ || !impl_->vehicle_constraint || wheelIndex >= impl_->totalWheelCount()) {
        return {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
    }
    return toColumnMajorArray(impl_->getWheelWorldTransform(wheelIndex));
}

float PhysicsWorld::interpolationAlpha() const noexcept {
    if (!impl_ || impl_->paused || !impl_->curr_render_pose.valid) {
        return 1.0f;
    }
    const float fixedDt = impl_->config.fixed_timestep_seconds;
    if (!std::isfinite(fixedDt) || fixedDt <= 0.0f) {
        return 1.0f;
    }
    return std::clamp(impl_->accumulator / fixedDt, 0.0f, 1.0f);
}

std::array<float, 16> PhysicsWorld::interpolatedChassisWorldMatrix() const noexcept {
    if (!impl_ || !impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        return chassisWorldMatrix();
    }
    const float alpha = interpolationAlpha();
    const JPH::RVec3 pos =
        impl_->prev_render_pose.chassis_pos +
        (impl_->curr_render_pose.chassis_pos - impl_->prev_render_pose.chassis_pos) * static_cast<JPH::Real>(alpha);
    JPH::Quat q0 = impl_->prev_render_pose.chassis_rot;
    JPH::Quat q1 = impl_->curr_render_pose.chassis_rot;
    if (q0.Dot(q1) < 0.0f) {
        q1 = -q1;
    }
    const JPH::Quat rot = q0.SLERP(q1, alpha).Normalized();
    return toColumnMajorArray(JPH::RMat44::sRotationTranslation(rot, pos));
}

std::array<float, 16> PhysicsWorld::interpolatedRearChassisWorldMatrix() const noexcept {
    if (!impl_ || !impl_->is_articulated) {
        return interpolatedChassisWorldMatrix();
    }
    if (!impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        return rearChassisWorldMatrix();
    }
    const float alpha = interpolationAlpha();
    const JPH::RVec3 pos =
        impl_->prev_render_pose.rear_chassis_pos +
        (impl_->curr_render_pose.rear_chassis_pos - impl_->prev_render_pose.rear_chassis_pos) * static_cast<JPH::Real>(alpha);
    JPH::Quat q0 = impl_->prev_render_pose.rear_chassis_rot;
    JPH::Quat q1 = impl_->curr_render_pose.rear_chassis_rot;
    if (q0.Dot(q1) < 0.0f) {
        q1 = -q1;
    }
    const JPH::Quat rot = q0.SLERP(q1, alpha).Normalized();
    return toColumnMajorArray(JPH::RMat44::sRotationTranslation(rot, pos));
}

std::array<float, 3> PhysicsWorld::interpolatedChassisPosition() const noexcept {
    if (!impl_ || !impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        return chassisPosition();
    }
    const float alpha = interpolationAlpha();
    const JPH::RVec3 pos =
        impl_->prev_render_pose.chassis_pos +
        (impl_->curr_render_pose.chassis_pos - impl_->prev_render_pose.chassis_pos) * static_cast<JPH::Real>(alpha);
    return {static_cast<float>(pos.GetX()), static_cast<float>(pos.GetY()), static_cast<float>(pos.GetZ())};
}

std::array<float, 3> PhysicsWorld::interpolatedChassisForward() const noexcept {
    if (!impl_ || !impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        const auto m = chassisWorldMatrix();
        return {-m[8], -m[9], -m[10]};
    }
    const float alpha = interpolationAlpha();
    JPH::Quat q0 = impl_->prev_render_pose.chassis_rot;
    JPH::Quat q1 = impl_->curr_render_pose.chassis_rot;
    if (q0.Dot(q1) < 0.0f) {
        q1 = -q1;
    }
    const JPH::Quat rot = q0.SLERP(q1, alpha).Normalized();
    const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
    return {fwd.GetX(), fwd.GetY(), fwd.GetZ()};
}

std::array<float, 16> PhysicsWorld::interpolatedWheelWorldMatrix(std::size_t wheelIndex) const noexcept {
    if (!impl_ || wheelIndex >= 4 || !impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        return wheelWorldMatrix(wheelIndex);
    }
    const float alpha = interpolationAlpha();
    const JPH::RVec3 pos =
        impl_->prev_render_pose.wheel_pos[wheelIndex] +
        (impl_->curr_render_pose.wheel_pos[wheelIndex] - impl_->prev_render_pose.wheel_pos[wheelIndex]) * static_cast<JPH::Real>(alpha);
    JPH::Quat q0 = impl_->prev_render_pose.wheel_rot[wheelIndex];
    JPH::Quat q1 = impl_->curr_render_pose.wheel_rot[wheelIndex];
    if (q0.Dot(q1) < 0.0f) {
        q1 = -q1;
    }
    const JPH::Quat rot = q0.SLERP(q1, alpha).Normalized();
    return toColumnMajorArray(JPH::RMat44::sRotationTranslation(rot, pos));
}

bool PhysicsWorld::isWalkerVehicle() const noexcept {
    return impl_ && impl_->is_walker;
}

std::array<float, 16> PhysicsWorld::interpolatedWalkerChassisVisualMatrix() const noexcept {
    if (!impl_ || !impl_->is_walker) {
        return interpolatedChassisWorldMatrix();
    }
    return impl_->walker_controller.applyBodyMotion(interpolatedChassisWorldMatrix());
}

std::array<QuadWalkerLegWorldMatrices, 4> PhysicsWorld::interpolatedWalkerLegWorldMatrices() const noexcept {
    if (!impl_ || !impl_->is_walker) {
        return {};
    }
    return impl_->walker_controller.computeLegWorldMatrices(interpolatedChassisWorldMatrix());
}

std::vector<QuadWalkerFootEvent> PhysicsWorld::consumeWalkerFootEvents() {
    if (!impl_ || impl_->pending_walker_foot_events.empty()) {
        return {};
    }
    std::vector<QuadWalkerFootEvent> out;
    out.swap(impl_->pending_walker_foot_events);
    return out;
}

QuadWalkerDiagnostics PhysicsWorld::walkerDiagnostics() const noexcept {
    if (!impl_ || !impl_->is_walker) {
        return QuadWalkerDiagnostics{};
    }
    QuadWalkerDiagnostics diag = impl_->walker_controller.diagnostics();
    for (std::size_t i = 0; i < 4; ++i) {
        diag.legs[i].last_compaction = impl_->walker_last_compaction[i];
        diag.legs[i].water_submersion_m = impl_->walker_water_submersion_m[i];
        diag.legs[i].ice_freeze = impl_->walker_leg_ice_freeze[i];
        diag.legs[i].frozen_in_ice = impl_->walker_leg_frozen[i];
        diag.legs[i].ice_pull_force_n = impl_->walker_leg_ice_pull_n[i];
    }
    diag.ice_entrapment = impl_->ice_entrapment;
    diag.belly_frozen_in_ice = impl_->walker_belly_frozen;
    return diag;
}

void PhysicsWorld::setWalkerWeather(float airTempC, float rainIntensity, float snowFallRate) noexcept {
    if (!impl_ || !impl_->is_walker) {
        return;
    }
    impl_->walker_air_temp_c = airTempC;
    impl_->walker_rain_intensity = std::clamp(rainIntensity, 0.0f, 1.0f);
    impl_->walker_snow_intensity = std::clamp(snowFallRate, 0.0f, 1.0f);
}

void PhysicsWorld::setWalkerCrouch(bool crouched) noexcept {
    if (!impl_ || !impl_->is_walker) {
        return;
    }
    impl_->walker_controller.setCrouchRequested(crouched);
}

void PhysicsWorld::toggleWalkerCrouch() noexcept {
    if (!impl_ || !impl_->is_walker) {
        return;
    }
    impl_->walker_controller.toggleCrouch();
}

bool PhysicsWorld::isWalkerCrouched() const noexcept {
    return (impl_ && impl_->is_walker) ? impl_->walker_controller.isCrouchRequested() : false;
}

bool PhysicsWorld::wheelHasContact(std::size_t wheelIndex) const noexcept {
    if (!impl_ || !impl_->vehicle_constraint || wheelIndex >= impl_->totalWheelCount()) {
        return false;
    }
    const JPH::Wheel* w = impl_->getWheelPtr(wheelIndex);
    return w && w->HasContact();
}

float PhysicsWorld::wheelSuspensionLength(std::size_t wheelIndex) const noexcept {
    if (!impl_ || !impl_->vehicle_constraint || wheelIndex >= impl_->totalWheelCount()) {
        return 0.0f;
    }
    const JPH::Wheel* w = impl_->getWheelPtr(wheelIndex);
    return w ? w->GetSuspensionLength() : 0.0f;
}

VehicleTelemetry PhysicsWorld::vehicleTelemetry() const noexcept {
    if (!impl_) {
        return VehicleTelemetry{};
    }
    if (impl_->is_walker && !impl_->chassis_body_id.IsInvalid()) {
        VehicleTelemetry t{};
        t.valid = true;
        t.steering_input = impl_->current_steering_input;
        t.throttle_input = std::max(0.0f, impl_->current_forward_input);
        t.brake_input = impl_->current_brake_input;
        t.hand_brake_input = impl_->current_hand_brake_input;
        t.reverse_lights_on = (impl_->current_forward_input < -0.05f);
        t.brake_lights_on = (impl_->current_brake_input > 0.05f || impl_->current_hand_brake_input > 0.1f);
        t.current_gear = (impl_->current_forward_input < -0.05f) ? -1 : ((impl_->current_forward_input > 0.05f) ? 1 : 0);
        t.four_wheel_drive_enabled = true;
        t.diff_locks_enabled = true;
        t.low_range_enabled = impl_->low_range_enabled;
        t.force_budget = impl_->last_force_budget;
        t.damage = impl_->damage_state;

        JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
        const JPH::Vec3 vel = bi.GetLinearVelocity(impl_->chassis_body_id);
        const JPH::Quat rot = bi.GetRotation(impl_->chassis_body_id);
        const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
        const JPH::Vec3 right = rot * JPH::Vec3(1.0f, 0.0f, 0.0f);
        t.chassis_speed_mps = std::hypot(vel.GetX(), vel.GetZ());
        t.chassis_vertical_velocity_mps = vel.GetY();
        t.chassis_pitch_deg = std::asin(std::clamp(fwd.GetY(), -1.0f, 1.0f)) * (180.0f / 3.14159265358979323846f);
        t.chassis_roll_deg = std::asin(std::clamp(-right.GetY(), -1.0f, 1.0f)) * (180.0f / 3.14159265358979323846f);

        static constexpr std::array<const char*, 4> kLabels{"FL", "FR", "RL", "RR"};
        const auto& legs = impl_->walker_controller.legs();
        for (std::size_t i = 0; i < 4; ++i) {
            t.wheels[i].label = kLabels[i];
            t.wheels[i].has_contact = legs[i].grounded;
            t.wheels[i].suspension_length_m = legs[i].suspension_length_m;
            t.wheels[i].compression_norm = legs[i].compression_norm;
            t.wheels[i].spring_force_n = legs[i].spring_force_n;
            t.wheels[i].contact_point_world = legs[i].contact_point_world;
            t.wheels[i].contact_normal_world = legs[i].ground_normal;
        }
        t.terrain_slope = computeTerrainSlopeFromContacts(t.wheels, {fwd.GetX(), fwd.GetY(), fwd.GetZ()});
        return t;
    }
    const std::size_t wheelTotal = impl_->vehicle_constraint ? impl_->totalWheelCount() : 0u;
    const std::array<const JPH::Wheel*, 4> wheelPtrs{
        impl_->vehicle_constraint ? impl_->getWheelPtr(0) : nullptr,
        impl_->vehicle_constraint ? impl_->getWheelPtr(1) : nullptr,
        impl_->vehicle_constraint ? impl_->getWheelPtr(2) : nullptr,
        impl_->vehicle_constraint ? impl_->getWheelPtr(3) : nullptr
    };
    return buildVehicleTelemetry(VehicleTelemetryContext{
        impl_->physics_system.get(),
        impl_->vehicle_constraint.GetPtr(),
        impl_->rear_vehicle_constraint.GetPtr(),
        impl_->chassis_body_id,
        impl_->rear_chassis_body_id,
        impl_->is_tracked,
        impl_->is_articulated,
        wheelTotal,
        wheelPtrs,
        &impl_->last_wheel_velocities,
        &impl_->last_wheel_forces,
        &impl_->wheel_sand_factor,
        &impl_->wheel_snow_depth_m,
        &impl_->wheel_sinkage_m,
        &impl_->wheel_dig_rate_mps,
        &impl_->wheel_belly_unload,
        &impl_->wheel_longitudinal_force_n,
        &impl_->wheel_frozen,
        impl_->current_steering_input,
        impl_->current_forward_input,
        impl_->current_brake_input,
        impl_->current_hand_brake_input,
        &impl_->track_linear_vel_mps,
        &impl_->track_scroll_dist_m,
        &impl_->track_ratio,
        &impl_->track_wheel_forces,
        impl_->low_range_enabled,
        impl_->four_wheel_drive_enabled,
        impl_->diff_locks_enabled,
        impl_->last_lateral_accel_mps2,
        impl_->snow_actively_plowing,
        impl_->snow_reverse_plowing,
        impl_->snow_underbody_stuck,
        impl_->snow_bumper_pile_m3,
        impl_->snow_bumper_cutting_m,
        impl_->snow_spray_speed_mps,
        &impl_->snow_corner_left_world,
        &impl_->snow_corner_right_world,
        &impl_->snow_spray_dir_left_xz,
        &impl_->snow_spray_dir_right_xz,
        &impl_->last_force_budget,
        &impl_->damage_state
    });
}

std::array<float, 3> PhysicsWorld::chassisPosition() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::RVec3 p = bodyInterface.GetPosition(impl_->chassis_body_id);
    return {static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ())};
}

std::array<float, 3> PhysicsWorld::chassisLinearVelocity() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::Vec3 v = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
    return {v.GetX(), v.GetY(), v.GetZ()};
}

std::array<float, 3> PhysicsWorld::chassisCenterOfMassWorld() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::RVec3 com = bodyInterface.GetCenterOfMassPosition(impl_->chassis_body_id);
    return {static_cast<float>(com.GetX()), static_cast<float>(com.GetY()), static_cast<float>(com.GetZ())};
}

std::array<float, 3> PhysicsWorld::chassisCenterOfMassLocal() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::RefConst<JPH::Shape> shape = bodyInterface.GetShape(impl_->chassis_body_id);
    if (!shape) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::Vec3 com = shape->GetCenterOfMass();
    return {com.GetX(), com.GetY(), com.GetZ()};
}

std::array<float, 6> PhysicsWorld::chassisWorldBoundsMinMax() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::AABox box = bodyInterface.GetTransformedShape(impl_->chassis_body_id).GetWorldSpaceBounds();
    return {
        box.mMin.GetX(), box.mMin.GetY(), box.mMin.GetZ(),
        box.mMax.GetX(), box.mMax.GetY(), box.mMax.GetZ()
    };
}

float PhysicsWorld::chassisMassKg() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return 0.0f;
    }
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), impl_->chassis_body_id);
    if (!lock.Succeeded()) {
        return 0.0f;
    }
    const JPH::MotionProperties* mp = lock.GetBody().GetMotionProperties();
    const float invMass = mp ? mp->GetInverseMass() : 0.0f;
    return (invMass > 0.0f) ? (1.0f / invMass) : 0.0f;
}

std::array<float, 3> PhysicsWorld::chassisPrincipalInertia() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), impl_->chassis_body_id);
    if (!lock.Succeeded()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::MotionProperties* mp = lock.GetBody().GetMotionProperties();
    if (!mp) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::Vec3 invI = mp->GetInverseInertiaDiagonal();
    return {
        invI.GetX() > 0.0f ? (1.0f / invI.GetX()) : 0.0f,
        invI.GetY() > 0.0f ? (1.0f / invI.GetY()) : 0.0f,
        invI.GetZ() > 0.0f ? (1.0f / invI.GetZ()) : 0.0f
    };
}

bool PhysicsWorld::isChassisActive() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return false;
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    return bodyInterface.IsActive(impl_->chassis_body_id);
}

void PhysicsWorld::setTireTrackSystem(offroad::world::TireTrackSystem* trackSystem) noexcept {
    if (impl_) {
        impl_->tire_track_system = trackSystem;
    }
}

void PhysicsWorld::setWaterPhysicsConfig(const WaterPhysicsConfig& config) noexcept {
    if (impl_) {
        impl_->water_config = config;
    }
}

const WaterPhysicsConfig& PhysicsWorld::waterPhysicsConfig() const noexcept {
    static const WaterPhysicsConfig kDefault{};
    return impl_ ? impl_->water_config : kDefault;
}

WaterInteractionSample PhysicsWorld::waterInteractionSample() const noexcept {
    return impl_ ? impl_->water_interaction : WaterInteractionSample{};
}

void PhysicsWorld::setLagoonIceSystem(offroad::world::LagoonIceSystem* iceSystem) noexcept {
    if (!impl_) {
        return;
    }
    impl_->ice_system = iceSystem;
    impl_->wheel_on_ice.fill(false);
    impl_->has_pending_ice_break = false;
    if (iceSystem && impl_->physics_system && impl_->ice_support_pad_ids[0].IsInvalid()) {
        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        for (std::size_t i = 0; i < 5; ++i) {
            const JPH::Vec3 halfExtents = (i < 4)
                ? JPH::Vec3(0.55f, 0.05f, 0.55f)
                : JPH::Vec3(1.60f, 0.05f, 2.40f);
            auto* box = new JPH::BoxShapeSettings(halfExtents);
            JPH::BodyCreationSettings bs(
                box,
                JPH::RVec3(0.0, -1000.0, 0.0),
                JPH::Quat::sIdentity(),
                JPH::EMotionType::Static,
                Layers::NON_MOVING
            );
            bs.mFriction = 0.22f;
            bs.mRestitution = 0.0f;
            if (const JPH::Body* b = bodyInterface.CreateBody(bs)) {
                impl_->ice_support_pad_ids[i] = b->GetID();
                impl_->ice_pad_parked[i] = true;
                bodyInterface.AddBody(b->GetID(), JPH::EActivation::DontActivate);
            }
        }
        impl_->physics_system->OptimizeBroadPhase();
    }
}

void PhysicsWorld::setSnowAccumulationSystem(offroad::world::SnowAccumulationSystem* snowSystem) noexcept {
    if (impl_) {
        impl_->snow_system = snowSystem;
        impl_->wheel_snow_depth_m.fill(0.0f);
        impl_->wheel_snow_compaction.fill(0.0f);
        impl_->wheel_snow_wetness.fill(0.0f);
        impl_->last_force_budget = ForceBudgetTelemetry{};
        impl_->wheel_longitudinal_force_n.fill(0.0f);
        impl_->wheel_has_last_snow_carve.fill(false);
        impl_->snow_actively_plowing = false;
        impl_->snow_reverse_plowing = false;
        impl_->snow_underbody_stuck = false;
        impl_->snow_bumper_pile_m3 = 0.0f;
        impl_->snow_bumper_cutting_m = 0.0f;
        impl_->snow_spray_speed_mps = 0.0f;
    }
}

bool PhysicsWorld::isWheelOnIce(std::size_t wheelIndex) const noexcept {
    if (!impl_ || wheelIndex >= 4) {
        return false;
    }
    return impl_->wheel_on_ice[wheelIndex];
}

float PhysicsWorld::iceEntrapment() const noexcept {
    return impl_ ? impl_->ice_entrapment : 0.0f;
}

bool PhysicsWorld::consumeIceBreakImpulseXZ(std::array<float, 2>& outXZ) noexcept {
    if (!impl_ || !impl_->has_pending_ice_break) {
        return false;
    }
    outXZ = impl_->pending_ice_break_xz;
    impl_->has_pending_ice_break = false;
    return true;
}

std::array<offroad::world::WheelContactSample, 4> PhysicsWorld::wheelContactSamples() const noexcept {
    std::array<offroad::world::WheelContactSample, 4> samples{};
    if (!impl_ || !impl_->physics_system || !impl_->vehicle_constraint || impl_->chassis_body_id.IsInvalid()) {
        return samples;
    }

    if (impl_->totalWheelCount() != 4) {
        return samples;
    }

    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const float vehicleSpeedMps = bodyInterface.GetLinearVelocity(impl_->chassis_body_id).Length();
    const bool brakeActive = impl_->current_brake_input > 0.05f;
    const bool handbrakeActive = impl_->current_hand_brake_input > 0.05f;

    for (std::size_t i = 0; i < 4; ++i) {
        const JPH::Wheel* w = impl_->getWheelPtr(i);
        const auto* wv = impl_->is_tracked ? nullptr : static_cast<const JPH::WheelWV*>(w);
        offroad::world::WheelContactSample& s = samples[i];
        s.wheel_width_m = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->wheels[i].width
            : 0.260f;
        s.tread_profile_id = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->tread_profile_id
            : 0u;
        s.normal_load_n = impl_->last_wheel_forces[i];
        s.longitudinal_slip = wv ? wv->mLongitudinalSlip : 0.0f;
        s.lateral_slip_deg = wv ? JPH::RadiansToDegrees(wv->mLateralSlip) : 0.0f;
        s.angular_velocity_rad_s = w->GetAngularVelocity();
        s.wheel_radius_m = impl_->wheel_radii[i];
        s.brake_active = brakeActive;
        s.handbrake_active = (i >= 2) ? handbrakeActive : false;
        s.vehicle_speed_mps = vehicleSpeedMps;
        s.has_contact = w->HasContact();
        if (s.has_contact) {
            const JPH::RVec3 cp = w->GetContactPosition();
            const JPH::Vec3 cn = w->GetContactNormal();
            const JPH::Vec3 clong = w->GetContactLongitudinal();
            const JPH::Vec3 clat = w->GetContactLateral().NormalizedOr(JPH::Vec3(1.0f, 0.0f, 0.0f));
            const JPH::Vec3 ptVel = bodyInterface.GetPointVelocity(impl_->getWheelBodyID(i), cp);
            s.contact_longitudinal_speed_mps = ptVel.Dot(clong);
            s.has_contact_longitudinal_speed = true;
            const JPH::RVec3 hubPos = impl_->getWheelWorldTransform(i).GetTranslation();
            const JPH::Vec3 offset(cp - hubPos);
            const JPH::RVec3 centerContactPos =
                cp - JPH::RVec3(clat * offset.Dot(clat));
            s.contact_pos = {
                static_cast<float>(centerContactPos.GetX()),
                static_cast<float>(centerContactPos.GetY()),
                static_cast<float>(centerContactPos.GetZ())
            };
            s.contact_normal = {cn.GetX(), cn.GetY(), cn.GetZ()};
            s.contact_longitudinal = {clong.GetX(), clong.GetY(), clong.GetZ()};
            s.contact_lateral = {clat.GetX(), clat.GetY(), clat.GetZ()};
            s.sand_factor = offroad::world::getSandFactor(s.contact_pos[0], s.contact_pos[2]);
            s.dig_intensity = std::clamp(impl_->wheel_dig_rate_mps[i] / 0.10f, 0.0f, 1.5f);
            s.wheel_sinkage_m = impl_->wheel_own_sinkage_m[i];
        }
    }

    return samples;
}

float PhysicsWorld::accumulatorSeconds() const noexcept {
    return impl_ ? impl_->accumulator : 0.0f;
}

const PhysicsConfig& PhysicsWorld::config() const noexcept {
    static const PhysicsConfig kDefault{};
    return impl_ ? impl_->config : kDefault;
}

std::optional<std::size_t> PhysicsWorld::createDestructibleTree(
    const DestructibleTreeConfig& config,
    std::string& error
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create destructible tree: PhysicsWorld is not initialized.";
        return std::nullopt;
    }
    return impl_->tree_system.createTree(*impl_->physics_system, config, error);
}

void PhysicsWorld::clearDestructibleTrees() noexcept {
    if (!impl_) {
        return;
    }
    impl_->destroyDestructibleTrees();
    if (impl_->physics_system) {
        impl_->physics_system->OptimizeBroadPhase();
    }
}

std::size_t PhysicsWorld::destructibleTreeCount() const noexcept {
    return impl_ ? impl_->tree_system.count() : 0;
}

std::vector<DestructibleTreePose> PhysicsWorld::destructibleTreePoses() const {
    if (!impl_) {
        return {};
    }
    return impl_->tree_system.poses();
}

std::vector<TreeUprootEvent> PhysicsWorld::consumeTreeUprootEvents() {
    if (!impl_) {
        return {};
    }
    return impl_->tree_system.consumeUprootEvents();
}

std::vector<TreeImpactLeafBurstEvent> PhysicsWorld::consumeTreeImpactLeafBurstEvents() {
    if (!impl_) {
        return {};
    }
    return impl_->tree_system.consumeLeafBurstEvents();
}

std::array<float, 3> PhysicsWorld::lastWheelDriveForceXZ() const noexcept {
    if (!impl_) {
        return {0.0f, 0.0f, 0.0f};
    }
    return {
        impl_->smoothed_drive_force_xz.GetX(),
        0.0f,
        impl_->smoothed_drive_force_xz.GetZ()
    };
}

} // namespace offroad::physics
