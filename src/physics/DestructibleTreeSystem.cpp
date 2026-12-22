#include "physics/DestructibleTreeSystem.hpp"
#include "physics/JoltLayers.hpp"

#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace offroad::physics {

JPH::Quat DestructibleTreeSystem::computeTiltRotation(
    float yawRad,
    const std::array<float, 3>& bendAxisXZ,
    float bendAngleRad
) noexcept {
    const JPH::Quat yawQ = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), yawRad);
    if (std::abs(bendAngleRad) <= 1.0e-6f) {
        return yawQ.Normalized();
    }
    JPH::Vec3 axis(bendAxisXZ[0], 0.0f, bendAxisXZ[2]);
    if (axis.LengthSq() <= 1.0e-8f) {
        axis = JPH::Vec3::sAxisX();
    } else {
        axis = axis.Normalized();
    }
    return (JPH::Quat::sRotation(axis, bendAngleRad) * yawQ).Normalized();
}

std::optional<std::size_t> DestructibleTreeSystem::createTree(
    JPH::PhysicsSystem& physicsSystem,
    const DestructibleTreeConfig& config,
    std::string& error
) {
    if (!std::isfinite(config.mass_kg) || config.mass_kg <= 0.0f) {
        error = "Cannot create destructible tree: mass_kg must be finite and > 0.";
        return std::nullopt;
    }
    JPH::RefConst<JPH::Shape> baseShape;
    if (!buildJoltShapeFromColliders(config.colliders, false, baseShape, error)) {
        return std::nullopt;
    }
    const JPH::Vec3 innerCom = baseShape->GetCenterOfMass();
    const JPH::Vec3 targetCom(0.0f, config.com_height_m, 0.0f);
    JPH::OffsetCenterOfMassShapeSettings comSettings(targetCom - innerCom, baseShape.GetPtr());
    comSettings.SetEmbedded();
    const JPH::ShapeSettings::ShapeResult comRes = comSettings.Create();
    if (comRes.HasError()) {
        error = std::string("Jolt tree CoM shape creation failed: ") + comRes.GetError().c_str();
        return std::nullopt;
    }

    DestructibleTreeRecord rec{};
    rec.config = config;
    rec.shape = comRes.Get();
    const std::size_t idx = trees_.size();
    trees_.push_back(std::move(rec));
    if (!attachBodyToWorld(physicsSystem, trees_[idx], idx, error)) {
        trees_.pop_back();
        return std::nullopt;
    }
    physicsSystem.OptimizeBroadPhase();
    error.clear();
    return idx;
}

bool DestructibleTreeSystem::attachBodyToWorld(
    JPH::PhysicsSystem& physicsSystem,
    DestructibleTreeRecord& rec,
    std::size_t treeIndex,
    std::string& error
) {
    if (!rec.shape) {
        error = "Cannot attach destructible tree body: missing PhysicsSystem or shape.";
        return false;
    }
    JPH::BodyInterface& bodyInterface = physicsSystem.GetBodyInterface();
    if (!rec.body_id.IsInvalid()) {
        bodyInterface.RemoveBody(rec.body_id);
        bodyInterface.DestroyBody(rec.body_id);
        rec.body_id = JPH::BodyID();
    }
    const JPH::Quat initRot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), rec.config.yaw_rad).Normalized();
    JPH::BodyCreationSettings bodySettings(
        rec.shape,
        JPH::RVec3(rec.config.world_position[0], rec.config.world_position[1], rec.config.world_position[2]),
        initRot,
        JPH::EMotionType::Static,
        Layers::NON_MOVING
    );
    bodySettings.mAllowDynamicOrKinematic = true;
    bodySettings.mFriction = rec.config.friction;
    bodySettings.mRestitution = rec.config.restitution;
    bodySettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bodySettings.mMassPropertiesOverride.mMass = rec.config.mass_kg;
    bodySettings.mUserData = kUserDataTreeBase + static_cast<JPH::uint64>(treeIndex);

    const JPH::Body* body = bodyInterface.CreateBody(bodySettings);
    if (!body) {
        error = "Jolt CreateBody failed for destructible tree.";
        return false;
    }
    rec.body_id = body->GetID();
    bodyInterface.AddBody(rec.body_id, JPH::EActivation::DontActivate);
    rec.state = DestructibleTreeState::Standing;
    rec.root_integrity = 1.0f;
    rec.bend_angle_rad = 0.0f;
    rec.bend_angular_vel_rad_s = 0.0f;
    rec.permanent_lean_rad = 0.0f;
    rec.bend_axis_xz = {1.0f, 0.0f, 0.0f};
    rec.last_push_dir_xz = {0.0f, 0.0f, -1.0f};
    rec.tip_linear_vel_xz = {0.0f, 0.0f, 0.0f};
    rec.state_timer_s = 0.0f;
    rec.fade_alpha = 1.0f;
    rec.sink_offset_m = 0.0f;
    rec.active_push_contact = false;
    rec.downed_pos = rec.config.world_position;
    rec.downed_rot = initRot;
    rec.current_pos = rec.config.world_position;
    rec.current_rot = initRot;
    return true;
}

bool DestructibleTreeSystem::reattachAllBodies(
    JPH::PhysicsSystem& physicsSystem,
    std::string& error
) {
    for (std::size_t i = 0; i < trees_.size(); ++i) {
        if (!attachBodyToWorld(physicsSystem, trees_[i], i, error)) {
            return false;
        }
    }
    return true;
}

void DestructibleTreeSystem::destroyAll(JPH::PhysicsSystem* physicsSystem) noexcept {
    pending_uproot_events_.clear();
    pending_leaf_bursts_.clear();
    if (!physicsSystem || trees_.empty()) {
        trees_.clear();
        return;
    }
    JPH::BodyInterface& bodyInterface = physicsSystem->GetBodyInterface();
    for (auto& rec : trees_) {
        if (!rec.body_id.IsInvalid()) {
            bodyInterface.RemoveBody(rec.body_id);
            bodyInterface.DestroyBody(rec.body_id);
            rec.body_id = JPH::BodyID();
        }
    }
    trees_.clear();
}

void DestructibleTreeSystem::uprootToDynamic(
    JPH::PhysicsSystem* physicsSystem,
    const JPH::BodyID& chassisBodyId,
    float chassisMassKg,
    float frontBumperBottomY,
    DestructibleTreeRecord& rec,
    std::size_t treeIndex,
    const std::array<float, 3>& pushDirXZ,
    float impactImpulseNs,
    bool instantImpact
) noexcept {
    if (!physicsSystem || rec.body_id.IsInvalid()) {
        return;
    }
    if (rec.state != DestructibleTreeState::Standing &&
        rec.state != DestructibleTreeState::Bending) {
        return;
    }

    JPH::Vec3 pDir(pushDirXZ[0], 0.0f, pushDirXZ[2]);
    if (pDir.LengthSq() <= 1.0e-6f) {
        pDir = JPH::Vec3(0.0f, 0.0f, -1.0f);
    } else {
        pDir = pDir.Normalized();
    }
    const std::array<float, 3> axisXZ{pDir.GetZ(), 0.0f, -pDir.GetX()};
    rec.bend_axis_xz = axisXZ;
    rec.last_push_dir_xz = {pDir.GetX(), 0.0f, pDir.GetZ()};
    rec.root_integrity = 0.0f;
    rec.state = DestructibleTreeState::Falling;
    rec.state_timer_s = 0.0f;
    rec.active_push_contact = false;

    const JPH::Quat curRot = computeTiltRotation(rec.config.yaw_rad, axisXZ, rec.bend_angle_rad);
    rec.current_pos = rec.config.world_position;
    rec.current_rot = curRot;

    const float tipSpeed = std::clamp(1.75f + impactImpulseNs / 7500.0f, 1.75f, 4.2f);
    const float pushSpeed = std::clamp(0.85f + impactImpulseNs / (rec.config.mass_kg * 7.5f), 0.85f, 5.5f);
    rec.bend_angular_vel_rad_s = std::max(rec.bend_angular_vel_rad_s, tipSpeed);
    rec.tip_linear_vel_xz = {pDir.GetX() * pushSpeed, 0.0f, pDir.GetZ() * pushSpeed};

    // Immediately disable vehicle collision on Falling so the vehicle never wedges or bounces on the fallen trunk.
    JPH::BodyInterface& bodyInterface = physicsSystem->GetBodyInterface();
    bodyInterface.SetObjectLayer(rec.body_id, Layers::NO_COLLISION);
    bodyInterface.SetMotionType(rec.body_id, JPH::EMotionType::Static, JPH::EActivation::DontActivate);

    float impactSpeedMps = 0.0f;
    if (!chassisBodyId.IsInvalid()) {
        const JPH::Vec3 chVel = bodyInterface.GetLinearVelocity(chassisBodyId);
        const float horizSpeed = std::hypot(chVel.GetX(), chVel.GetZ());
        impactSpeedMps = std::max(0.0f, chVel.GetX() * pDir.GetX() + chVel.GetZ() * pDir.GetZ());
        if (instantImpact && horizSpeed > 0.15f && impactSpeedMps > 0.10f) {
            const float vDirX = chVel.GetX() / horizSpeed;
            const float vDirZ = chVel.GetZ() / horizSpeed;
            const float incomingMomentum = std::max(100.0f, chassisMassKg) * impactSpeedMps;
            const float massFrac = rec.config.mass_kg / (rec.config.mass_kg + std::max(100.0f, chassisMassKg));
            const float maxResistImp = std::min(
                incomingMomentum * 0.15f,
                incomingMomentum * massFrac * 1.25f
            );
            const float breakImp = std::min(
                std::min(impactImpulseNs * 0.50f, rec.config.uproot_impulse_ns * 0.48f),
                maxResistImp
            );
            if (breakImp > 1.0f) {
                bodyInterface.AddImpulse(
                    chassisBodyId,
                    JPH::Vec3(-vDirX * breakImp, 0.0f, -vDirZ * breakImp)
                );
            }
        }
    }

    const JPH::Vec3 crownOffset = curRot * JPH::Vec3(0.0f, rec.config.crown_height_m, 0.0f);
    TreeUprootEvent uprootEv{};
    uprootEv.tree_index = treeIndex;
    uprootEv.base_position = rec.config.world_position;
    uprootEv.crown_position = {
        rec.config.world_position[0] + crownOffset.GetX(),
        rec.config.world_position[1] + crownOffset.GetY(),
        rec.config.world_position[2] + crownOffset.GetZ()
    };
    uprootEv.push_dir_xz = {pDir.GetX(), 0.0f, pDir.GetZ()};
    uprootEv.yaw_rad = rec.config.yaw_rad;
    uprootEv.initial_bend_angle_rad = rec.bend_angle_rad;
    uprootEv.initial_tip_angular_vel_rad_s = rec.bend_angular_vel_rad_s;
    uprootEv.impact_impulse_ns = impactImpulseNs;
    uprootEv.uproot_impulse_ns = rec.config.uproot_impulse_ns;
    uprootEv.impact_height_local_m = std::clamp(frontBumperBottomY + 0.30f, 0.35f, 1.25f);
    uprootEv.impact_speed_mps = impactSpeedMps;
    uprootEv.instant_impact = instantImpact;
    pending_uproot_events_.push_back(uprootEv);

    if (rec.leaf_burst_cooldown_s <= 0.0f && (impactSpeedMps >= 1.2f || impactImpulseNs >= 800.0f)) {
        TreeImpactLeafBurstEvent burstEv{};
        burstEv.tree_index = treeIndex;
        burstEv.push_dir_xz = {pDir.GetX(), 0.0f, pDir.GetZ()};
        burstEv.impact_speed_mps = std::max(impactSpeedMps, impactImpulseNs / std::max(1.0f, chassisMassKg * 0.45f));
        burstEv.horiz_impulse_ns = impactImpulseNs;
        pending_leaf_bursts_.push_back(burstEv);
        rec.leaf_burst_cooldown_s = 0.55f;
    }
}

bool DestructibleTreeSystem::stepContactsAndStates(
    JPH::PhysicsSystem& physicsSystem,
    const JPH::BodyID& chassisBodyId,
    float chassisMassKg,
    float frontBumperBottomY,
    const JPH::Vec3& smoothedDriveForceXZ,
    const std::vector<TreeContactEvent>& contactEvents,
    float dt
) noexcept {
    bool treeContactOrUprootThisStep = false;
    JPH::BodyInterface& treeBodyInterface = physicsSystem.GetBodyInterface();

    for (const auto& ev : contactEvents) {
        if (ev.tree_index >= trees_.size()) {
            continue;
        }
        treeContactOrUprootThisStep = true;
        auto& rec = trees_[ev.tree_index];
        if (rec.state != DestructibleTreeState::Standing &&
            rec.state != DestructibleTreeState::Bending) {
            continue;
        }
        const std::array<float, 3> axisXZ{ev.push_dir_xz[2], 0.0f, -ev.push_dir_xz[0]};
        if (ev.instant_uproot) {
            uprootToDynamic(&physicsSystem, chassisBodyId, chassisMassKg, frontBumperBottomY,
                            rec, ev.tree_index, ev.push_dir_xz, ev.horiz_impulse_ns, true);
            continue;
        }
        rec.active_push_contact = true;
        rec.last_push_dir_xz = ev.push_dir_xz;
        rec.bend_axis_xz = axisXZ;

        if (ev.is_added && ev.horiz_impulse_ns > 80.0f) {
            if (rec.leaf_burst_cooldown_s <= 0.0f &&
                (ev.rel_vel_into_tree >= 1.2f || ev.horiz_impulse_ns >= 800.0f)) {
                TreeImpactLeafBurstEvent burstEv{};
                burstEv.tree_index = ev.tree_index;
                burstEv.push_dir_xz = ev.push_dir_xz;
                burstEv.impact_speed_mps = std::max(
                    std::max(0.0f, ev.rel_vel_into_tree),
                    ev.horiz_impulse_ns / std::max(1.0f, chassisMassKg * 0.45f)
                );
                burstEv.horiz_impulse_ns = ev.horiz_impulse_ns;
                pending_leaf_bursts_.push_back(burstEv);
                rec.leaf_burst_cooldown_s = 0.55f;
            }
            if (rec.state == DestructibleTreeState::Standing) {
                rec.state = DestructibleTreeState::Bending;
                rec.state_timer_s = 0.0f;
                treeBodyInterface.SetObjectLayer(rec.body_id, Layers::MOVING);
                treeBodyInterface.SetMotionType(rec.body_id, JPH::EMotionType::Kinematic, JPH::EActivation::Activate);
            }
            if (ev.horiz_impulse_ns >= rec.config.min_bend_impulse_ns) {
                const float span = std::max(100.0f, rec.config.uproot_impulse_ns - rec.config.min_bend_impulse_ns);
                const float dmg = std::clamp((ev.horiz_impulse_ns - rec.config.min_bend_impulse_ns) / span, 0.0f, 1.0f);
                rec.root_integrity = std::max(0.0f, rec.root_integrity - dmg);
                rec.permanent_lean_rad = (1.0f - rec.root_integrity) * 0.22f;
                rec.bend_angular_vel_rad_s += 1.4f + dmg * 4.2f;
                if (rec.root_integrity <= 0.0f) {
                    uprootToDynamic(&physicsSystem, chassisBodyId, chassisMassKg, frontBumperBottomY,
                                    rec, ev.tree_index, ev.push_dir_xz, ev.horiz_impulse_ns, true);
                }
            } else {
                const float bumpRatio = ev.horiz_impulse_ns / std::max(1.0f, rec.config.min_bend_impulse_ns);
                rec.bend_angular_vel_rad_s += std::clamp(bumpRatio * 0.85f, 0.12f, 0.85f);
            }
        } else if (!ev.is_added && rec.state == DestructibleTreeState::Standing) {
            rec.state = DestructibleTreeState::Bending;
            rec.state_timer_s = 0.0f;
            treeBodyInterface.SetObjectLayer(rec.body_id, Layers::MOVING);
            treeBodyInterface.SetMotionType(rec.body_id, JPH::EMotionType::Kinematic, JPH::EActivation::Activate);
        }
    }

    const JPH::Vec3 chassisVel = !chassisBodyId.IsInvalid()
        ? treeBodyInterface.GetLinearVelocity(chassisBodyId)
        : JPH::Vec3::sZero();

    for (std::size_t idx = 0; idx < trees_.size(); ++idx) {
        auto& rec = trees_[idx];
        if (rec.leaf_burst_cooldown_s > 0.0f) {
            rec.leaf_burst_cooldown_s = std::max(0.0f, rec.leaf_burst_cooldown_s - dt);
        }
        switch (rec.state) {
            case DestructibleTreeState::Standing:
                break;
            case DestructibleTreeState::Bending: {
                float targetAngle = rec.permanent_lean_rad;
                float springK = 52.0f;
                float dampC = 9.5f;
                if (rec.active_push_contact) {
                    const float pX = rec.last_push_dir_xz[0];
                    const float pZ = rec.last_push_dir_xz[2];
                    const float drivePushN = std::max(
                        0.0f,
                        smoothedDriveForceXZ.GetX() * pX + smoothedDriveForceXZ.GetZ() * pZ
                    );
                    const float vToward = std::max(0.0f, chassisVel.GetX() * pX + chassisVel.GetZ() * pZ);
                    const float pushForceN = drivePushN + vToward * chassisMassKg * 1.5f;
                    if (pushForceN > rec.config.root_yield_force_n) {
                        const float excess = (pushForceN - rec.config.root_yield_force_n) /
                            std::max(1.0f, rec.config.root_yield_force_n);
                        const float damageRate = 0.22f + 0.48f * excess;
                        rec.root_integrity = std::max(0.0f, rec.root_integrity - damageRate * dt);
                        rec.permanent_lean_rad = (1.0f - rec.root_integrity) * 0.22f;
                        targetAngle = std::min(0.58f, rec.permanent_lean_rad + 0.12f + 0.32f * (1.0f - rec.root_integrity));
                        springK = 28.0f;
                        dampC = 7.5f;
                    } else {
                        const float flexRatio = std::clamp(
                            pushForceN / std::max(1.0f, rec.config.root_yield_force_n),
                            0.0f,
                            1.0f
                        );
                        targetAngle = rec.permanent_lean_rad + flexRatio * 0.045f;
                    }
                }

                const float accel = springK * (targetAngle - rec.bend_angle_rad) - dampC * rec.bend_angular_vel_rad_s;
                rec.bend_angular_vel_rad_s += accel * dt;
                if (rec.active_push_contact && rec.bend_angular_vel_rad_s < 0.0f) {
                    rec.bend_angular_vel_rad_s = 0.0f;
                }
                rec.bend_angle_rad = std::clamp(rec.bend_angle_rad + rec.bend_angular_vel_rad_s * dt, -0.10f, 0.65f);
                rec.current_rot = computeTiltRotation(
                    rec.config.yaw_rad,
                    rec.bend_axis_xz,
                    rec.bend_angle_rad
                );

                if (rec.root_integrity <= 0.0f || rec.bend_angle_rad >= 0.54f) {
                    uprootToDynamic(&physicsSystem, chassisBodyId, chassisMassKg, frontBumperBottomY,
                                    rec, idx, rec.last_push_dir_xz, 1500.0f, false);
                    treeContactOrUprootThisStep = true;
                } else if (!rec.active_push_contact &&
                           std::abs(rec.bend_angle_rad - rec.permanent_lean_rad) < 0.002f &&
                           std::abs(rec.bend_angular_vel_rad_s) < 0.02f) {
                    rec.bend_angle_rad = rec.permanent_lean_rad;
                    rec.bend_angular_vel_rad_s = 0.0f;
                    rec.current_rot = computeTiltRotation(
                        rec.config.yaw_rad,
                        rec.bend_axis_xz,
                        rec.bend_angle_rad
                    );
                    rec.state = DestructibleTreeState::Standing;
                    treeBodyInterface.SetPositionAndRotation(
                        rec.body_id,
                        JPH::RVec3(rec.config.world_position[0], rec.config.world_position[1], rec.config.world_position[2]),
                        rec.current_rot,
                        JPH::EActivation::DontActivate
                    );
                    treeBodyInterface.SetObjectLayer(rec.body_id, Layers::NON_MOVING);
                    treeBodyInterface.SetMotionType(rec.body_id, JPH::EMotionType::Static, JPH::EActivation::DontActivate);
                }
                break;
            }
            case DestructibleTreeState::Falling: {
                rec.state_timer_s += dt;
                const float slideDamp = std::exp(-3.4f * dt);
                rec.current_pos[0] += rec.tip_linear_vel_xz[0] * dt;
                rec.current_pos[2] += rec.tip_linear_vel_xz[2] * dt;
                rec.tip_linear_vel_xz[0] *= slideDamp;
                rec.tip_linear_vel_xz[2] *= slideDamp;
                const float gravAccel = (9.81f / 1.80f) * std::sin(std::clamp(rec.bend_angle_rad, 0.16f, 1.50f));
                rec.bend_angular_vel_rad_s += gravAccel * dt;
                rec.bend_angle_rad = std::min(1.50f, rec.bend_angle_rad + rec.bend_angular_vel_rad_s * dt);
                rec.current_rot = computeTiltRotation(
                    rec.config.yaw_rad,
                    rec.bend_axis_xz,
                    rec.bend_angle_rad
                );
                if (rec.bend_angle_rad >= 1.48f || rec.state_timer_s >= 1.8f) {
                    rec.state = DestructibleTreeState::Downed;
                    rec.state_timer_s = 0.0f;
                    rec.bend_angular_vel_rad_s = 0.0f;
                }
                break;
            }
            case DestructibleTreeState::Downed: {
                rec.state_timer_s += dt;
                if (rec.state_timer_s >= 4.5f) {
                    rec.state = DestructibleTreeState::Despawning;
                    rec.state_timer_s = 0.0f;
                    rec.downed_pos = rec.current_pos;
                    rec.downed_rot = rec.current_rot;
                }
                break;
            }
            case DestructibleTreeState::Despawning: {
                constexpr float kDespawnDurationSec = 2.5f;
                constexpr float kMaxSinkMeters = 0.45f;
                rec.state_timer_s += dt;
                const float t = std::clamp(rec.state_timer_s / kDespawnDurationSec, 0.0f, 1.0f);
                rec.fade_alpha = 1.0f - t;
                rec.sink_offset_m = t * kMaxSinkMeters;
                rec.current_pos = {
                    rec.downed_pos[0],
                    rec.downed_pos[1] - rec.sink_offset_m,
                    rec.downed_pos[2]
                };
                rec.current_rot = rec.downed_rot;
                if (rec.state_timer_s >= kDespawnDurationSec) {
                    rec.state = DestructibleTreeState::Removed;
                    rec.fade_alpha = 0.0f;
                    if (!rec.body_id.IsInvalid()) {
                        treeBodyInterface.RemoveBody(rec.body_id);
                        treeBodyInterface.DestroyBody(rec.body_id);
                        rec.body_id = JPH::BodyID();
                    }
                }
                break;
            }
            case DestructibleTreeState::Removed:
                break;
        }
    }

    return treeContactOrUprootThisStep;
}

void DestructibleTreeSystem::clearPendingEvents() noexcept {
    pending_uproot_events_.clear();
    pending_leaf_bursts_.clear();
}

std::vector<DestructibleTreePose> DestructibleTreeSystem::poses() const {
    std::vector<DestructibleTreePose> out;
    out.reserve(trees_.size());
    for (const auto& rec : trees_) {
        DestructibleTreePose pose{};
        pose.state = rec.state;
        pose.root_integrity = rec.root_integrity;
        pose.bend_angle_rad = rec.bend_angle_rad;
        pose.bend_angular_vel_rad_s = rec.bend_angular_vel_rad_s;
        pose.permanent_lean_rad = rec.permanent_lean_rad;
        pose.fade_alpha = rec.fade_alpha;
        pose.sink_offset_m = rec.sink_offset_m;
        pose.has_collision_body = !rec.body_id.IsInvalid();
        pose.collision_enabled = !rec.body_id.IsInvalid() &&
            (rec.state == DestructibleTreeState::Standing ||
             rec.state == DestructibleTreeState::Bending);
        pose.last_push_dir_xz = rec.last_push_dir_xz;
        pose.world_position = rec.current_pos;
        const JPH::RMat44 mat = JPH::RMat44::sRotationTranslation(
            rec.current_rot,
            JPH::RVec3(rec.current_pos[0], rec.current_pos[1], rec.current_pos[2])
        );
        pose.model_matrix = toColumnMajorArray(mat);
        out.push_back(pose);
    }
    return out;
}

std::vector<TreeUprootEvent> DestructibleTreeSystem::consumeUprootEvents() {
    std::vector<TreeUprootEvent> events;
    events.swap(pending_uproot_events_);
    return events;
}

std::vector<TreeImpactLeafBurstEvent> DestructibleTreeSystem::consumeLeafBurstEvents() {
    std::vector<TreeImpactLeafBurstEvent> events;
    events.swap(pending_leaf_bursts_);
    return events;
}

} // namespace offroad::physics
