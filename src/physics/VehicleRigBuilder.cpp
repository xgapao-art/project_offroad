#include "physics/VehicleRigBuilder.hpp"
#include "physics/JoltLayers.hpp"

#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Vehicle/TrackedVehicleController.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace offroad::physics {

namespace {

[[nodiscard]]
bool validateSuspensionConfig(const VehicleSuspensionConfig& config, std::string& error) {
    for (std::size_t i = 0; i < config.wheels.size(); ++i) {
        const auto& w = config.wheels[i];
        if (!std::isfinite(w.radius) || w.radius <= 0.0f ||
            !std::isfinite(w.width) || w.width <= 0.0f) {
            error = "Cannot create suspended vehicle: wheel radius and width must be > 0.";
            return false;
        }
        if (!std::isfinite(w.suspension_min_length) || !std::isfinite(w.suspension_max_length) ||
            w.suspension_min_length < 0.0f || w.suspension_max_length <= w.suspension_min_length) {
            error = "Cannot create suspended vehicle: invalid suspension travel range.";
            return false;
        }
        if (!std::isfinite(w.spring_frequency_hz) || w.spring_frequency_hz <= 0.0f ||
            !std::isfinite(w.spring_damping_ratio) || w.spring_damping_ratio < 0.0f) {
            error = "Cannot create suspended vehicle: invalid spring frequency or damping.";
            return false;
        }
        if (!std::isfinite(w.max_steer_angle_deg) || w.max_steer_angle_deg < 0.0f ||
            w.max_steer_angle_deg > 70.0f) {
            error = "Cannot create suspended vehicle: invalid max steer angle.";
            return false;
        }
        if (!std::isfinite(w.max_brake_torque_nm) || w.max_brake_torque_nm < 0.0f ||
            !std::isfinite(w.max_hand_brake_torque_nm) || w.max_hand_brake_torque_nm < 0.0f) {
            error = "Cannot create suspended vehicle: invalid brake torque.";
            return false;
        }
    }
    if (!std::isfinite(config.steering_rise_rate_per_sec) || config.steering_rise_rate_per_sec <= 0.0f ||
        !std::isfinite(config.steering_return_rate_per_sec) || config.steering_return_rate_per_sec <= 0.0f) {
        error = "Cannot create suspended vehicle: invalid steering rate.";
        return false;
    }
    if (!std::isfinite(config.pre_simulation_move_speed_mps) || config.pre_simulation_move_speed_mps <= 0.0f ||
        !std::isfinite(config.pre_simulation_yaw_speed_deg_per_sec) || config.pre_simulation_yaw_speed_deg_per_sec <= 0.0f) {
        error = "Cannot create suspended vehicle: invalid pre-simulation move or yaw speed.";
        return false;
    }
    if (!std::isfinite(config.rolling_resistance_coeff) || config.rolling_resistance_coeff < 0.0f ||
        !std::isfinite(config.rolling_resistance_blend_speed_mps) || config.rolling_resistance_blend_speed_mps <= 0.0f) {
        error = "Cannot create suspended vehicle: invalid rolling resistance configuration.";
        return false;
    }
    if (!std::isfinite(config.front_anti_roll_bar_stiffness_nm) || config.front_anti_roll_bar_stiffness_nm < 0.0f ||
        !std::isfinite(config.rear_anti_roll_bar_stiffness_nm) || config.rear_anti_roll_bar_stiffness_nm < 0.0f) {
        error = "Cannot create suspended vehicle: invalid anti-roll bar stiffness.";
        return false;
    }
    return true;
}

[[nodiscard]]
JPH::WheelSettingsWV* buildWheelSettings(const VehicleSuspensionConfig& config, std::size_t i) {
    const auto& wc = config.wheels[i];
    auto* wheel = new JPH::WheelSettingsWV();
    wheel->mPosition = JPH::Vec3(
        wc.attachment_position[0],
        wc.attachment_position[1],
        wc.attachment_position[2]
    );
    wheel->mSuspensionDirection = JPH::Vec3(0.0f, -1.0f, 0.0f);
    wheel->mSteeringAxis = JPH::Vec3(0.0f, 1.0f, 0.0f);
    wheel->mWheelUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
    wheel->mWheelForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
    wheel->mSuspensionMinLength = wc.suspension_min_length;
    wheel->mSuspensionMaxLength = wc.suspension_max_length;
    wheel->mSuspensionSpring = JPH::SpringSettings(
        JPH::ESpringMode::FrequencyAndDamping,
        wc.spring_frequency_hz,
        wc.spring_damping_ratio
    );
    wheel->mRadius = wc.radius;
    wheel->mWidth = wc.width;
    wheel->mMaxSteerAngle = config.is_articulated ? 0.0f : JPH::DegreesToRadians(wc.max_steer_angle_deg);
    wheel->mMaxBrakeTorque = wc.max_brake_torque_nm;
    wheel->mMaxHandBrakeTorque = wc.max_hand_brake_torque_nm;
    // Realistic rotational inertia for heavy off-road wheels prevents single-step spin spikes/reversals
    wheel->mInertia = std::max(0.5f, config.wheel_inertia);
    wheel->mAngularDamping = 0.5f;

    // Progressive off-road longitudinal friction curve (X = slip ratio, Y = friction).
    wheel->mLongitudinalFriction.Clear();
    wheel->mLongitudinalFriction.Reserve(4);
    wheel->mLongitudinalFriction.AddPoint(0.0f, 0.0f);
    wheel->mLongitudinalFriction.AddPoint(0.10f, 0.90f);
    wheel->mLongitudinalFriction.AddPoint(0.28f, 0.74f);
    wheel->mLongitudinalFriction.AddPoint(0.80f, 0.58f);

    // Progressive off-road lateral friction curve (X = slip angle in degrees, Y = friction).
    wheel->mLateralFriction.Clear();
    wheel->mLateralFriction.Reserve(4);
    wheel->mLateralFriction.AddPoint(0.0f, 0.0f);
    if (i < 2) {
        wheel->mLateralFriction.AddPoint(7.5f, 0.78f);
        wheel->mLateralFriction.AddPoint(16.0f, 0.66f);
        wheel->mLateralFriction.AddPoint(35.0f, 0.50f);
    } else {
        wheel->mLateralFriction.AddPoint(7.0f, 0.76f);
        wheel->mLateralFriction.AddPoint(15.0f, 0.62f);
        wheel->mLateralFriction.AddPoint(35.0f, 0.46f);
    }
    return wheel;
}

} // namespace

bool buildChassisBody(
    JPH::PhysicsSystem& physicsSystem,
    const ChassisBodyConfig& config,
    JPH::BodyID& outChassisBodyId,
    ChassisBodyConfig& outChassisConfig,
    std::string& error
) {
    JPH::BodyInterface& bodyInterface = physicsSystem.GetBodyInterface();

    JPH::RefConst<JPH::Shape> finalShape;
    if (!config.colliders.empty()) {
        JPH::RefConst<JPH::Shape> compoundOrSingle;
        if (!buildJoltShapeFromColliders(config.colliders, false, compoundOrSingle, error)) {
            return false;
        }
        const JPH::Vec3 innerCom = compoundOrSingle->GetCenterOfMass();
        const JPH::Vec3 targetCom(0.0f, config.com_offset_y, 0.0f);
        JPH::OffsetCenterOfMassShapeSettings comSettings(targetCom - innerCom, compoundOrSingle.GetPtr());
        comSettings.SetEmbedded();
        const JPH::ShapeSettings::ShapeResult comResult = comSettings.Create();
        if (comResult.HasError()) {
            error = std::string("Jolt chassis CoM shape creation failed: ") + comResult.GetError().c_str();
            return false;
        }
        finalShape = comResult.Get();
    } else {
        auto* boxSettings = new JPH::BoxShapeSettings(
            JPH::Vec3(config.half_extents[0], config.half_extents[1], config.half_extents[2])
        );
        auto* translatedSettings = new JPH::RotatedTranslatedShapeSettings(
            JPH::Vec3(0.0f, config.center_offset_y, 0.0f),
            JPH::Quat::sIdentity(),
            boxSettings
        );
        JPH::OffsetCenterOfMassShapeSettings shapeSettings(
            JPH::Vec3(0.0f, config.com_offset_y - config.center_offset_y, 0.0f),
            translatedSettings
        );
        shapeSettings.SetEmbedded();

        const JPH::ShapeSettings::ShapeResult shapeResult = shapeSettings.Create();
        if (shapeResult.HasError()) {
            error = std::string("Jolt chassis shape creation failed: ") + shapeResult.GetError().c_str();
            return false;
        }
        finalShape = shapeResult.Get();
    }

    JPH::BodyCreationSettings bodySettings(
        finalShape,
        JPH::RVec3(config.initial_position[0], config.initial_position[1], config.initial_position[2]),
        JPH::Quat::sIdentity(),
        JPH::EMotionType::Dynamic,
        Layers::MOVING
    );
    bodySettings.mFriction = config.friction;
    bodySettings.mRestitution = config.restitution;
    bodySettings.mLinearDamping = 0.14f;
    bodySettings.mAngularDamping = 0.25f;
    bodySettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bodySettings.mMassPropertiesOverride.mMass = config.mass_kg;
    bodySettings.mUserData = kUserDataChassis;

    const JPH::Body* chassisBody = bodyInterface.CreateBody(bodySettings);
    if (!chassisBody) {
        error = "Jolt CreateBody failed for vehicle chassis.";
        return false;
    }

    outChassisBodyId = chassisBody->GetID();
    outChassisConfig = config;
    bodyInterface.AddBody(outChassisBodyId, JPH::EActivation::Activate);
    physicsSystem.OptimizeBroadPhase();

    error.clear();
    return true;
}

bool buildTrackedVehicleRig(
    JPH::PhysicsSystem& physicsSystem,
    const VehicleSuspensionConfig& config,
    const VehicleRigRuntimeState& runtime,
    VehicleRigBuildResult& outResult,
    std::string& error
) {
    JPH::VehicleConstraintSettings tvSettings;
    tvSettings.mUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
    tvSettings.mForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
    tvSettings.mMaxPitchRollAngle = JPH::JPH_PI;
    tvSettings.mWheels.reserve(12);
    for (std::size_t i = 0; i < 12; ++i) {
        const auto& wc = config.wheels[0];
        auto* wtv = new JPH::WheelSettingsTV();
        wtv->mPosition = JPH::Vec3(
            config.track_wheel_positions[i][0],
            config.track_wheel_positions[i][1],
            config.track_wheel_positions[i][2]
        );
        wtv->mSuspensionDirection = JPH::Vec3(0.0f, -1.0f, 0.0f);
        wtv->mSteeringAxis = JPH::Vec3(0.0f, 1.0f, 0.0f);
        wtv->mWheelUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
        wtv->mWheelForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
        wtv->mSuspensionMinLength = wc.suspension_min_length;
        wtv->mSuspensionMaxLength = wc.suspension_max_length;
        wtv->mSuspensionSpring = JPH::SpringSettings(
            JPH::ESpringMode::FrequencyAndDamping,
            wc.spring_frequency_hz,
            wc.spring_damping_ratio
        );
        wtv->mRadius = wc.radius;
        wtv->mWidth = config.track_width_m;
        wtv->mLongitudinalFriction = 0.95f;
        wtv->mLateralFriction = 0.70f;
        tvSettings.mWheels.push_back(wtv);
    }

    auto* tvCtrl = new JPH::TrackedVehicleControllerSettings();
    tvCtrl->mEngine.mMaxTorque = config.engine_max_torque_nm;
    tvCtrl->mEngine.mMinRPM = config.engine_min_rpm;
    tvCtrl->mEngine.mMaxRPM = config.engine_max_rpm;
    tvCtrl->mEngine.mInertia = 3.0f;
    tvCtrl->mEngine.mNormalizedTorque.Clear();
    tvCtrl->mEngine.mNormalizedTorque.AddPoint(0.0f, 0.80f);
    tvCtrl->mEngine.mNormalizedTorque.AddPoint(0.45f, 1.0f);
    tvCtrl->mEngine.mNormalizedTorque.AddPoint(1.0f, 0.82f);

    tvCtrl->mTransmission.mMode = JPH::ETransmissionMode::Auto;
    tvCtrl->mTransmission.mGearRatios = {
        config.base_first_gear_ratio,
        config.forward_gear_ratios[1],
        config.forward_gear_ratios[2],
        config.forward_gear_ratios[3],
        config.forward_gear_ratios[4]
    };
    tvCtrl->mTransmission.mReverseGearRatios = { config.base_reverse_gear_ratio };
    tvCtrl->mTransmission.mSwitchTime = 0.25f;
    tvCtrl->mTransmission.mClutchReleaseTime = 0.20f;
    tvCtrl->mTransmission.mSwitchLatency = 0.40f;
    tvCtrl->mTransmission.mShiftUpRPM = config.shift_up_rpm;
    tvCtrl->mTransmission.mShiftDownRPM = config.shift_down_rpm;
    tvCtrl->mTransmission.mClutchStrength = 45.0f;

    for (int side = 0; side < 2; ++side) {
        auto& track = tvCtrl->mTracks[side];
        const JPH::uint base = static_cast<JPH::uint>(side * 6);
        track.mDrivenWheel = base;
        track.mWheels = { base, base + 1, base + 2, base + 3, base + 4, base + 5 };
        track.mInertia = 180.0f;
        track.mAngularDamping = 0.15f;
        track.mMaxBrakeTorque = config.wheels[0].max_brake_torque_nm;
        track.mDifferentialRatio = 4.5f;
    }
    tvSettings.mController = tvCtrl;

    JPH::VehicleConstraint* constraint = nullptr;
    {
        JPH::BodyLockWrite bodyLock(
            physicsSystem.GetBodyLockInterface(),
            outResult.chassis_body_id
        );
        if (!bodyLock.Succeeded()) {
            error = "Failed to lock chassis body when creating TrackedVehicleController.";
            return false;
        }
        constraint = new JPH::VehicleConstraint(bodyLock.GetBody(), tvSettings);
    }
    auto* collisionTester = new JPH::VehicleCollisionTesterCastCylinder(Layers::MOVING);
    collisionTester->SetBodyFilter(runtime.wheel_body_filter);
    constraint->SetVehicleCollisionTester(collisionTester);

    outResult.vehicle_collision_tester = collisionTester;
    outResult.vehicle_constraint = constraint;
    outResult.is_tracked = true;
    outResult.track_wheel_radius_m = config.wheels[0].radius;
    outResult.track_gauge_half_x_m = config.track_gauge_half_x_m;
    outResult.track_width_m = config.track_width_m;
    outResult.track_contact_length_m = config.track_contact_length_m;

    physicsSystem.AddConstraint(constraint);
    physicsSystem.AddStepListener(constraint);

    outResult.prev_wheel_lengths.fill(0.0f);
    outResult.has_prev_wheel_lengths = false;
    outResult.chassis_config = config.chassis;
    for (std::size_t i = 0; i < 4; ++i) {
        outResult.wheel_radii[i] = config.wheels[i].radius;
        outResult.wheel_base_attachment_y[i] = config.wheels[i].attachment_position[1];
        outResult.wheel_base_damping_ratio[i] = config.wheels[i].spring_damping_ratio;
        outResult.wheel_base_max_steer_rad[i] = 0.0f;
    }

    error.clear();
    return true;
}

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
) {
    constexpr float kOpenDiffSlip = std::numeric_limits<float>::max();

    JPH::VehicleConstraintSettings rearVehicleSettings;
    rearVehicleSettings.mUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
    rearVehicleSettings.mForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
    rearVehicleSettings.mMaxPitchRollAngle = JPH::JPH_PI;
    rearVehicleSettings.mWheels.reserve(2);
    // Scale rear frequency for actual articulated load split and lever arm so all 4 wheels
    // settle level (~0.40 m length, ~45-52% comp) with zero tire-to-fender clipping.
    auto* wheelRL = buildWheelSettings(config, 2);
    auto* wheelRR = buildWheelSettings(config, 3);
    wheelRL->mSuspensionSpring.mFrequency *= 1.80f;
    wheelRR->mSuspensionSpring.mFrequency *= 1.80f;
    rearVehicleSettings.mWheels.push_back(wheelRL);
    rearVehicleSettings.mWheels.push_back(wheelRR);
    if (config.rear_anti_roll_bar_stiffness_nm > 0.0f) {
        JPH::VehicleAntiRollBar rearBar;
        rearBar.mLeftWheel = 0;
        rearBar.mRightWheel = 1;
        rearBar.mStiffness = config.rear_anti_roll_bar_stiffness_nm;
        rearVehicleSettings.mAntiRollBars.push_back(rearBar);
    }
    auto* rearCtrlSettings = new JPH::WheeledVehicleControllerSettings();
    rearCtrlSettings->mEngine.mMaxTorque = config.engine_max_torque_nm; // 2H RWD default
    rearCtrlSettings->mEngine.mMinRPM = config.engine_min_rpm;
    rearCtrlSettings->mEngine.mMaxRPM = config.engine_max_rpm;
    rearCtrlSettings->mEngine.mInertia = 1.0f;
    rearCtrlSettings->mEngine.mNormalizedTorque = frontControllerSettings.mEngine.mNormalizedTorque;
    rearCtrlSettings->mTransmission = frontControllerSettings.mTransmission;
    rearCtrlSettings->mTransmission.mClutchStrength = 60.0f;
    rearCtrlSettings->mDifferentials.resize(1);
    rearCtrlSettings->mDifferentials[0].mLeftWheel = 0;
    rearCtrlSettings->mDifferentials[0].mRightWheel = 1;
    rearCtrlSettings->mDifferentials[0].mDifferentialRatio = diffRatio;
    rearCtrlSettings->mDifferentials[0].mLeftRightSplit = 0.5f;
    rearCtrlSettings->mDifferentials[0].mLimitedSlipRatio = kOpenDiffSlip;
    rearCtrlSettings->mDifferentials[0].mEngineTorqueRatio = 1.0f;
    rearCtrlSettings->mDifferentialLimitedSlipRatio = kOpenDiffSlip;
    rearVehicleSettings.mController = rearCtrlSettings;

    JPH::VehicleConstraint* rearConstraint = nullptr;
    {
        JPH::BodyLockWrite bodyLock(
            physicsSystem.GetBodyLockInterface(),
            rearChassisBodyId
        );
        if (!bodyLock.Succeeded()) {
            error = "Failed to lock rear chassis body when creating rear VehicleConstraint.";
            return false;
        }
        rearConstraint = new JPH::VehicleConstraint(bodyLock.GetBody(), rearVehicleSettings);
    }
    rearConstraint->SetVehicleCollisionTester(collisionTester);
    if (auto* frontCtrl = static_cast<JPH::WheeledVehicleController*>(frontConstraint->GetController())) {
        const auto sharedTireCb = frontCtrl->GetTireMaxImpulseCallback();
        if (auto* rearCtrl = static_cast<JPH::WheeledVehicleController*>(rearConstraint->GetController())) {
            rearCtrl->SetTireMaxImpulseCallback(
                [sharedTireCb](
                    JPH::uint inWheelIndex,
                    float& outLong,
                    float& outLat,
                    float inSusp,
                    float inLongFric,
                    float inLatFric,
                    float inLongSlip,
                    float inLatSlip,
                    float inDt
                ) {
                    sharedTireCb(inWheelIndex + 2u, outLong, outLat, inSusp, inLongFric, inLatFric, inLongSlip, inLatSlip, inDt);
                }
            );
        }
    }
    rearConstraint->SetPreStepCallback(
        [runtime](JPH::VehicleConstraint& vc, const JPH::PhysicsStepListenerContext& /*ctx*/) {
            if (!runtime.wheel_frozen || !runtime.wheel_locked_angle_rad) return;
            auto& wheels = vc.GetWheels();
            for (std::size_t wi = 0; wi < 2 && wi < wheels.size(); ++wi) {
                if (!(*runtime.wheel_frozen)[wi + 2]) continue;
                wheels[wi]->SetAngularVelocity(0.0f);
                wheels[wi]->SetRotationAngle((*runtime.wheel_locked_angle_rad)[wi + 2]);
            }
        }
    );
    rearConstraint->SetPostStepCallback(
        [runtime](JPH::VehicleConstraint& vc, const JPH::PhysicsStepListenerContext& ctx) {
            if (!runtime.wheel_frozen || !runtime.wheel_locked_angle_rad ||
                !runtime.diff_locks_enabled || !runtime.four_wheel_drive_enabled ||
                !runtime.vehicle_constraint || !runtime.last_substep_drive_force_xz) {
                return;
            }
            const auto& frozen = *runtime.wheel_frozen;
            const auto& lockedAngle = *runtime.wheel_locked_angle_rad;
            const bool diffLocks = *runtime.diff_locks_enabled;
            const bool fourWD = *runtime.four_wheel_drive_enabled;
            const JPH::Ref<JPH::VehicleConstraint>& frontVc = *runtime.vehicle_constraint;

            auto& rWheels = vc.GetWheels();
            int frozenCount = 0;
            for (std::size_t wi = 0; wi < 2 && wi < rWheels.size(); ++wi) {
                if (!frozen[wi + 2]) continue;
                ++frozenCount;
                rWheels[wi]->SetAngularVelocity(0.0f);
                rWheels[wi]->SetRotationAngle(lockedAngle[wi + 2]);
                static_cast<JPH::WheelWV*>(rWheels[wi])->mBrakeImpulse = 1.0f;
            }
            if (frozen[0]) ++frozenCount;
            if (frozen[1]) ++frozenCount;

            // Hard-spool 4-wheel sync across front & rear articulated bodies in 4H+LOCK / 4L+LOCK
            if (frontVc && rWheels.size() == 2 &&
                frontVc->GetWheels().size() == 2 &&
                ctx.mDeltaTime > 0.0f && frozenCount == 0 &&
                diffLocks && fourWD) {
                auto& fWheels = frontVc->GetWheels();
                const float commonOmega = 0.25f * (
                    fWheels[0]->GetAngularVelocity() + fWheels[1]->GetAngularVelocity() +
                    rWheels[0]->GetAngularVelocity() + rWheels[1]->GetAngularVelocity()
                );
                fWheels[0]->SetAngularVelocity(commonOmega);
                fWheels[1]->SetAngularVelocity(commonOmega);
                rWheels[0]->SetAngularVelocity(commonOmega);
                rWheels[1]->SetAngularVelocity(commonOmega);
            } else if (diffLocks && rWheels.size() == 2 &&
                       !frozen[2] && !frozen[3]) {
                const float avg = 0.5f * (rWheels[0]->GetAngularVelocity() + rWheels[1]->GetAngularVelocity());
                rWheels[0]->SetAngularVelocity(avg);
                rWheels[1]->SetAngularVelocity(avg);
            }

            // Combine front + rear wheel longitudinal forces for F3 force budget
            if (ctx.mDeltaTime > 0.0f) {
                JPH::Vec3 totalDriveXZ = JPH::Vec3::sZero();
                const float subDt = std::max(1.0e-4f, ctx.mDeltaTime);
                if (frontVc) {
                    for (const JPH::Wheel* w : frontVc->GetWheels()) {
                        if (w && w->HasContact()) {
                            const float fN = w->GetLongitudinalLambda() / subDt;
                            const JPH::Vec3 ld = w->GetContactLongitudinal();
                            totalDriveXZ += JPH::Vec3(ld.GetX(), 0.0f, ld.GetZ()) * fN;
                        }
                    }
                }
                for (const JPH::Wheel* w : rWheels) {
                    if (w && w->HasContact()) {
                        const float fN = w->GetLongitudinalLambda() / subDt;
                        const JPH::Vec3 ld = w->GetContactLongitudinal();
                        totalDriveXZ += JPH::Vec3(ld.GetX(), 0.0f, ld.GetZ()) * fN;
                    }
                }
                *runtime.last_substep_drive_force_xz = totalDriveXZ;
            }
        }
    );
    outRearConstraint = rearConstraint;
    physicsSystem.AddConstraint(rearConstraint);
    physicsSystem.AddStepListener(rearConstraint);

    error.clear();
    return true;
}

bool buildWheeledVehicleRig(
    JPH::PhysicsSystem& physicsSystem,
    const VehicleSuspensionConfig& config,
    const VehicleRigRuntimeState& runtime,
    VehicleRigBuildResult& outResult,
    std::string& error
) {
    JPH::VehicleConstraintSettings vehicleSettings;
    vehicleSettings.mUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
    vehicleSettings.mForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
    vehicleSettings.mMaxPitchRollAngle = JPH::JPH_PI;

    const std::size_t frontWheelCount = config.is_articulated ? 2u : config.wheels.size();
    vehicleSettings.mWheels.reserve(frontWheelCount);
    for (std::size_t i = 0; i < frontWheelCount; ++i) {
        vehicleSettings.mWheels.push_back(buildWheelSettings(config, i));
    }

    if (config.front_anti_roll_bar_stiffness_nm > 0.0f) {
        JPH::VehicleAntiRollBar frontBar;
        frontBar.mLeftWheel = 0;
        frontBar.mRightWheel = 1;
        frontBar.mStiffness = config.front_anti_roll_bar_stiffness_nm;
        vehicleSettings.mAntiRollBars.push_back(frontBar);
    }
    if (!config.is_articulated && config.rear_anti_roll_bar_stiffness_nm > 0.0f) {
        JPH::VehicleAntiRollBar rearBar;
        rearBar.mLeftWheel = 2;
        rearBar.mRightWheel = 3;
        rearBar.mStiffness = config.rear_anti_roll_bar_stiffness_nm;
        vehicleSettings.mAntiRollBars.push_back(rearBar);
    }

    auto* controllerSettings = new JPH::WheeledVehicleControllerSettings();
    controllerSettings->mEngine.mMaxTorque = config.engine_max_torque_nm;
    controllerSettings->mEngine.mMinRPM = config.engine_min_rpm;
    controllerSettings->mEngine.mMaxRPM = config.engine_max_rpm;
    if (config.chassis.mass_kg > 5000.0f) {
        controllerSettings->mEngine.mInertia = 2.0f;
    }
    controllerSettings->mEngine.mNormalizedTorque.Clear();
    const float lowEndTorqueFactor = (config.engine_max_torque_nm > 600.0f) ? 0.85f : 0.55f;
    const float highEndTorqueFactor = (config.engine_max_torque_nm > 600.0f) ? 0.85f : 0.70f;
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(0.0f, lowEndTorqueFactor);
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(0.45f, 1.0f);
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(1.0f, highEndTorqueFactor);
    controllerSettings->mTransmission.mMode = JPH::ETransmissionMode::Auto;
    controllerSettings->mTransmission.mGearRatios = {
        config.base_first_gear_ratio,
        config.forward_gear_ratios[1],
        config.forward_gear_ratios[2],
        config.forward_gear_ratios[3],
        config.forward_gear_ratios[4]
    };
    controllerSettings->mTransmission.mReverseGearRatios = { config.base_reverse_gear_ratio };
    controllerSettings->mTransmission.mSwitchTime = 0.25f;
    controllerSettings->mTransmission.mClutchReleaseTime = 0.20f;
    controllerSettings->mTransmission.mSwitchLatency = 0.40f;
    controllerSettings->mTransmission.mShiftUpRPM = config.shift_up_rpm;
    controllerSettings->mTransmission.mShiftDownRPM = config.shift_down_rpm;
    controllerSettings->mTransmission.mClutchStrength =
        (config.engine_max_torque_nm > 600.0f)
            ? 120.0f
            : (10.0f * std::clamp(config.engine_max_torque_nm / 360.0f, 1.0f, 4.0f));
    // Default 2H RWD with open front & rear differentials
    constexpr float kOpenDiffSlip = std::numeric_limits<float>::max();
    // Heavy vehicles already bake final_drive_ratio into gear ratios; avoid Jolt's 3.42x default multiplier.
    const float diffRatio = (config.chassis.mass_kg > 5000.0f) ? 1.0f : 3.42f;
    if (config.is_articulated) {
        controllerSettings->mEngine.mInertia = 1.0f;
        controllerSettings->mEngine.mMaxTorque = 0.0f; // 2H RWD default: rear axle drives
        controllerSettings->mTransmission.mClutchStrength = 60.0f;
        controllerSettings->mDifferentials.resize(1);
        controllerSettings->mDifferentials[0].mLeftWheel = 0;
        controllerSettings->mDifferentials[0].mRightWheel = 1;
        controllerSettings->mDifferentials[0].mDifferentialRatio = diffRatio;
        controllerSettings->mDifferentials[0].mLeftRightSplit = 0.5f;
        controllerSettings->mDifferentials[0].mLimitedSlipRatio = kOpenDiffSlip;
        controllerSettings->mDifferentials[0].mEngineTorqueRatio = 1.0f; // Jolt requires sum == 1.0; 2H disconnects clutch/gear
        controllerSettings->mDifferentialLimitedSlipRatio = kOpenDiffSlip;
    } else {
        controllerSettings->mDifferentials.resize(2);
        controllerSettings->mDifferentials[0].mLeftWheel = 0;
        controllerSettings->mDifferentials[0].mRightWheel = 1;
        controllerSettings->mDifferentials[0].mDifferentialRatio = diffRatio;
        controllerSettings->mDifferentials[0].mLeftRightSplit = 0.5f;
        controllerSettings->mDifferentials[0].mLimitedSlipRatio = kOpenDiffSlip;
        controllerSettings->mDifferentials[0].mEngineTorqueRatio = 0.0f;
        controllerSettings->mDifferentials[1].mLeftWheel = 2;
        controllerSettings->mDifferentials[1].mRightWheel = 3;
        controllerSettings->mDifferentials[1].mDifferentialRatio = diffRatio;
        controllerSettings->mDifferentials[1].mLeftRightSplit = 0.5f;
        controllerSettings->mDifferentials[1].mLimitedSlipRatio = kOpenDiffSlip;
        controllerSettings->mDifferentials[1].mEngineTorqueRatio = 1.0f;
        controllerSettings->mDifferentialLimitedSlipRatio = kOpenDiffSlip;
    }
    vehicleSettings.mController = controllerSettings;

    JPH::VehicleConstraint* constraint = nullptr;
    {
        JPH::BodyLockWrite bodyLock(
            physicsSystem.GetBodyLockInterface(),
            outResult.chassis_body_id
        );
        if (!bodyLock.Succeeded()) {
            error = "Failed to lock chassis body when creating VehicleConstraint.";
            return false;
        }
        constraint = new JPH::VehicleConstraint(bodyLock.GetBody(), vehicleSettings);
    }
    auto* collisionTester = new JPH::VehicleCollisionTesterCastCylinder(Layers::MOVING);
    collisionTester->SetBodyFilter(runtime.wheel_body_filter);
    constraint->SetVehicleCollisionTester(collisionTester);
    if (auto* wvController = static_cast<JPH::WheeledVehicleController*>(constraint->GetController())) {
        wvController->SetTireMaxImpulseCallback(
            [runtime](
                JPH::uint inWheelIndex,
                float& outLongitudinalImpulse,
                float& outLateralImpulse,
                float inSuspensionImpulse,
                float inLongitudinalFriction,
                float inLateralFriction,
                float inLongitudinalSlip,
                float /*inLateralSlip*/,
                float /*inDeltaTime*/
            ) {
                const float sand = (runtime.wheel_sand_factor && inWheelIndex < 4) ? (*runtime.wheel_sand_factor)[inWheelIndex] : 0.0f;
                const bool frozen = (runtime.wheel_frozen && inWheelIndex < 4) ? (*runtime.wheel_frozen)[inWheelIndex] : false;
                if (frozen) {
                    // Wheel is encased in solid ice: zero tire-ground constraint impulse so
                    // Jolt keeps the wheel locked without bottom-contact kicks.
                    outLongitudinalImpulse = 0.0f;
                    outLateralImpulse = 0.0f;
                    return;
                }
                const bool onIce = (runtime.wheel_on_ice && inWheelIndex < 4) ? (*runtime.wheel_on_ice)[inWheelIndex] : false;
                const float snowDepth = (runtime.wheel_snow_depth_m && inWheelIndex < 4) ? (*runtime.wheel_snow_depth_m)[inWheelIndex] : 0.0f;
                const float snowComp = (runtime.wheel_snow_compaction && inWheelIndex < 4) ? (*runtime.wheel_snow_compaction)[inWheelIndex] : 0.0f;
                const float snowWet = (runtime.wheel_snow_wetness && inWheelIndex < 4) ? (*runtime.wheel_snow_wetness)[inWheelIndex] : 0.0f;

                if (onIce && snowDepth <= 0.008f) {
                    // Low tire-to-ice friction for realistic sliding/drifting on bare frozen lagoon
                    outLongitudinalImpulse = 0.19f * inSuspensionImpulse;
                    outLateralImpulse = 0.17f * inSuspensionImpulse;
                    return;
                }
                const float absSlip = std::isfinite(inLongitudinalSlip) ? std::abs(inLongitudinalSlip) : 0.0f;
                // Smooth, continuous sand traction curve across slip (no threshold cutoffs or zero-slip launch hole)
                const float sandLongCurve = 0.85f - 0.13f * (absSlip / (absSlip + 0.85f));
                const float longGripMul = 1.0f + sand * (sandLongCurve - 1.0f);
                const float latGripMul = 1.0f - 0.22f * sand;
                const float wheelRadius = (runtime.wheel_radii && inWheelIndex < 4) ? (*runtime.wheel_radii)[inWheelIndex] : 0.389f;
                const float sandFloor = (wheelRadius > 0.55f) ? 0.86f : 0.42f;
                const float effectiveLongFriction = std::max(inLongitudinalFriction, sand * sandFloor);
                float baseLongImpulse = effectiveLongFriction * inSuspensionImpulse * longGripMul;
                float baseLatImpulse = inLateralFriction * inSuspensionImpulse * latGripMul;
                if (onIce) {
                    baseLongImpulse = 0.19f * inSuspensionImpulse;
                    baseLatImpulse = 0.17f * inSuspensionImpulse;
                }

                if (snowDepth > 0.004f) {
                    const float snowCover = std::clamp(snowDepth / 0.030f, 0.0f, 1.0f);
                    // Deep fresh powder loses shear strength dramatically compared to shallow snow;
                    // packed ruts polish slicker; wet slush is most slippery.
                    const float deepSnowFactor = std::clamp((snowDepth - 0.35f) / 1.15f, 0.0f, 1.0f);
                    const float powderLong = 0.62f - 0.28f * deepSnowFactor; // 0.62 shallow -> 0.34 at >= 1.5 m
                    const float packedLong = 0.38f - 0.12f * deepSnowFactor;
                    const float snowLongMu = std::max(
                        0.22f,
                        (powderLong + (packedLong - powderLong) * snowComp) * (1.0f - 0.32f * snowWet)
                    );
                    const float powderLat = 0.58f - 0.22f * deepSnowFactor;
                    const float packedLat = 0.34f - 0.10f * deepSnowFactor;
                    const float snowLatMu = std::max(
                        0.20f,
                        (powderLat + (packedLat - powderLat) * snowComp) * (1.0f - 0.34f * snowWet)
                    );
                    const float snowLongImpulse = snowLongMu * inSuspensionImpulse;
                    const float snowLatImpulse = snowLatMu * inSuspensionImpulse;
                    const float bellyUnload = (runtime.wheel_belly_unload && inWheelIndex < 4)
                        ? std::clamp((*runtime.wheel_belly_unload)[inWheelIndex], 0.0f, 0.90f)
                        : 0.0f;
                    const float tractionRemain = 1.0f - bellyUnload;
                    outLongitudinalImpulse = (baseLongImpulse + (snowLongImpulse - baseLongImpulse) * snowCover) * tractionRemain;
                    outLateralImpulse = (baseLatImpulse + (snowLatImpulse - baseLatImpulse) * snowCover) * tractionRemain;
                    return;
                }

                outLongitudinalImpulse = baseLongImpulse;
                outLateralImpulse = baseLatImpulse;
            }
        );

        constraint->SetPostCollideCallback(
            [runtime](JPH::VehicleConstraint& vc, const JPH::PhysicsStepListenerContext& /*ctx*/) {
                if (!runtime.wheel_frozen || !runtime.wheel_locked_steer_rad || !runtime.wheel_locked_angle_rad) {
                    return;
                }
                const auto& frozen = *runtime.wheel_frozen;
                const auto& lockedSteer = *runtime.wheel_locked_steer_rad;
                const auto& lockedAngle = *runtime.wheel_locked_angle_rad;
                auto& wheels = vc.GetWheels();
                const bool frontLocked = frozen[0] || frozen[1];
                for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
                    if (wi < 2 && frontLocked) {
                        wheels[wi]->SetSteerAngle(lockedSteer[wi]);
                    }
                    if (!frozen[wi]) {
                        continue;
                    }
                    wheels[wi]->SetAngularVelocity(0.0f);
                    wheels[wi]->SetRotationAngle(lockedAngle[wi]);
                }
            }
        );

        constraint->SetPostStepCallback(
            [runtime](JPH::VehicleConstraint& vc, const JPH::PhysicsStepListenerContext& ctx) {
                if (!runtime.wheel_frozen || !runtime.wheel_locked_steer_rad ||
                    !runtime.wheel_locked_angle_rad || !runtime.chassis_mass_kg ||
                    !runtime.diff_locks_enabled || !runtime.four_wheel_drive_enabled ||
                    !runtime.low_range_enabled || !runtime.current_forward_input ||
                    !runtime.last_substep_drive_force_xz) {
                    return;
                }
                const auto& frozen = *runtime.wheel_frozen;
                const auto& lockedSteer = *runtime.wheel_locked_steer_rad;
                const auto& lockedAngle = *runtime.wheel_locked_angle_rad;
                const bool diffLocks = *runtime.diff_locks_enabled;
                const bool fourWD = *runtime.four_wheel_drive_enabled;
                const bool lowRange = *runtime.low_range_enabled;
                const float forwardInput = *runtime.current_forward_input;
                const float chassisMassKg = *runtime.chassis_mass_kg;

                auto& wheels = vc.GetWheels();
                const bool frontLocked = frozen[0] || frozen[1];
                int frozenCount = 0;
                for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
                    if (wi < 2 && frontLocked) {
                        wheels[wi]->SetSteerAngle(lockedSteer[wi]);
                    }
                    if (!frozen[wi]) {
                        continue;
                    }
                    ++frozenCount;
                    wheels[wi]->SetAngularVelocity(0.0f);
                    wheels[wi]->SetRotationAngle(lockedAngle[wi]);
                    // Keep the wheel on Jolt's locked-brake constraint branch so ground slip never restarts spin.
                    static_cast<JPH::WheelWV*>(wheels[wi])->mBrakeImpulse = 1.0f;
                }

                // Mechanical shaft coupling for locked axle differentials and locked 4H/4L center transfer case
                // (prevents single unloaded wheels from spiking above redline and alternating spin).
                if (wheels.size() == 4 && ctx.mDeltaTime > 0.0f) {
                    const bool hardSpool = (chassisMassKg > 5000.0f);
                    if (diffLocks && fourWD && frozenCount == 0 && hardSpool) {
                        const float commonOmega = 0.25f * (
                            wheels[0]->GetAngularVelocity() + wheels[1]->GetAngularVelocity() +
                            wheels[2]->GetAngularVelocity() + wheels[3]->GetAngularVelocity()
                        );
                        for (std::size_t wi = 0; wi < 4; ++wi) {
                            wheels[wi]->SetAngularVelocity(commonOmega);
                        }
                    } else {
                        const float axleTau = hardSpool ? 0.008f : 0.025f;
                        const float centerTau = (hardSpool && diffLocks) ? 0.012f : 0.045f;
                        if (diffLocks) {
                            const float axleAlpha = 1.0f - std::exp(-ctx.mDeltaTime / axleTau);
                            for (std::size_t axle = 0; axle < 2; ++axle) {
                                const std::size_t wiL = axle * 2;
                                const std::size_t wiR = axle * 2 + 1;
                                if (!frozen[wiL] && !frozen[wiR]) {
                                    const float wL = wheels[wiL]->GetAngularVelocity();
                                    const float wR = wheels[wiR]->GetAngularVelocity();
                                    const float avg = 0.5f * (wL + wR);
                                    wheels[wiL]->SetAngularVelocity(wL + (avg - wL) * axleAlpha);
                                    wheels[wiR]->SetAngularVelocity(wR + (avg - wR) * axleAlpha);
                                }
                            }
                        }
                        if (fourWD && frozenCount == 0) {
                            const float centerAlpha = 1.0f - std::exp(-ctx.mDeltaTime / centerTau);
                            const float w0 = wheels[0]->GetAngularVelocity();
                            const float w1 = wheels[1]->GetAngularVelocity();
                            const float w2 = wheels[2]->GetAngularVelocity();
                            const float w3 = wheels[3]->GetAngularVelocity();
                            const float frontAvg = 0.5f * (w0 + w1);
                            const float rearAvg = 0.5f * (w2 + w3);
                            const float shift = 0.5f * (rearAvg - frontAvg) * centerAlpha;
                            wheels[0]->SetAngularVelocity(w0 + shift);
                            wheels[1]->SetAngularVelocity(w1 + shift);
                            wheels[2]->SetAngularVelocity(w2 - shift);
                            wheels[3]->SetAngularVelocity(w3 - shift);
                        }
                    }
                }

                if (frozenCount > 0) {
                    if (auto* wvc = static_cast<JPH::WheeledVehicleController*>(vc.GetController())) {
                        auto& engine = wvc->GetEngine();
                        const int gear = wvc->GetTransmission().GetCurrentGear();
                        const float throttle = std::abs(forwardInput);
                        if (gear != 0 && throttle > 0.01f) {
                            const float stallTargetRpm = lowRange
                                ? (960.0f + throttle * 270.0f)
                                : (940.0f + throttle * 210.0f);
                            const float fraction = static_cast<float>(frozenCount) / 4.0f;
                            const float maxAllowedRpm = stallTargetRpm + (1.0f - fraction) * (engine.mMaxRPM - stallTargetRpm);
                            const float alpha = 1.0f - std::exp(-std::max(0.0f, ctx.mDeltaTime) / 0.08f);
                            const float curRpm = engine.GetCurrentRPM();
                            float boggedRpm = curRpm + (stallTargetRpm - curRpm) * (alpha * fraction);
                            if (frozenCount == 4) {
                                boggedRpm = std::min(boggedRpm, stallTargetRpm + 25.0f);
                            } else {
                                boggedRpm = std::min(boggedRpm, maxAllowedRpm);
                            }
                            engine.SetCurrentRPM(boggedRpm);
                        } else if (gear == 0 && throttle > 0.01f && frozenCount == 4) {
                            engine.SetCurrentRPM(std::min(engine.GetCurrentRPM(), 1250.0f));
                        }
                    }
                }
                if (wheels.size() == 4 && ctx.mDeltaTime > 0.0f) {
                    JPH::Vec3 wheelDriveForceXZ = JPH::Vec3::sZero();
                    const float subDt = std::max(1.0e-4f, ctx.mDeltaTime);
                    for (const JPH::Wheel* w : wheels) {
                        if (w && w->HasContact()) {
                            const float fN = w->GetLongitudinalLambda() / subDt;
                            const JPH::Vec3 ld = w->GetContactLongitudinal();
                            wheelDriveForceXZ += JPH::Vec3(ld.GetX(), 0.0f, ld.GetZ()) * fN;
                        }
                    }
                    *runtime.last_substep_drive_force_xz = wheelDriveForceXZ;
                }
            }
        );
    }

    outResult.vehicle_collision_tester = collisionTester;
    outResult.vehicle_constraint = constraint;

    physicsSystem.AddConstraint(constraint);
    physicsSystem.AddStepListener(constraint);

    if (config.is_articulated) {
        if (!buildArticulatedRearRig(
                physicsSystem,
                config,
                runtime,
                outResult.rear_chassis_body_id,
                constraint,
                collisionTester,
                *controllerSettings,
                diffRatio,
                outResult.rear_vehicle_constraint,
                error)) {
            return false;
        }
    }

    outResult.prev_wheel_lengths.fill(0.0f);
    outResult.has_prev_wheel_lengths = false;
    outResult.chassis_config = config.chassis;
    for (std::size_t i = 0; i < 4; ++i) {
        outResult.wheel_radii[i] = config.wheels[i].radius;
        outResult.wheel_base_attachment_y[i] = config.wheels[i].attachment_position[1];
        outResult.wheel_base_damping_ratio[i] = config.wheels[i].spring_damping_ratio;
        outResult.wheel_base_max_steer_rad[i] = JPH::DegreesToRadians(config.wheels[i].max_steer_angle_deg);
    }
    const auto& wheels = constraint->GetWheels();
    for (std::size_t i = 0; i < 4 && i < wheels.size(); ++i) {
        outResult.prev_wheel_lengths[i] = wheels[i]->GetSuspensionLength();
    }
    outResult.has_prev_wheel_lengths = (wheels.size() == 4);

    error.clear();
    return true;
}

bool buildSuspendedVehicleRig(
    JPH::PhysicsSystem& physicsSystem,
    const VehicleSuspensionConfig& config,
    const VehicleRigRuntimeState& runtime,
    const std::function<void()>& destroyExistingVehicle,
    VehicleRigBuildResult& outResult,
    bool& outDidDestroyExisting,
    std::string& error
) {
    outDidDestroyExisting = false;
    if (!validateSuspensionConfig(config, error)) {
        return false;
    }

    if (config.is_tracked) {
        if (config.chassis.half_extents[0] <= 0.0f ||
            config.chassis.half_extents[1] <= 0.0f ||
            config.chassis.half_extents[2] <= 0.0f) {
            error = "Cannot create chassis body: half_extents must all be > 0.";
            return false;
        }
        if (!std::isfinite(config.chassis.mass_kg) || config.chassis.mass_kg <= 0.0f) {
            error = "Cannot create chassis body: mass_kg must be finite and > 0.";
            return false;
        }
        if (destroyExistingVehicle) {
            destroyExistingVehicle();
            outDidDestroyExisting = true;
        }
        if (!buildChassisBody(physicsSystem, config.chassis, outResult.chassis_body_id, outResult.chassis_config, error)) {
            return false;
        }
        return buildTrackedVehicleRig(physicsSystem, config, runtime, outResult, error);
    }

    if (config.is_articulated) {
        if (destroyExistingVehicle) {
            destroyExistingVehicle();
            outDidDestroyExisting = true;
        }
        JPH::BodyInterface& bodyInterface = physicsSystem.GetBodyInterface();
        std::vector<offroad::assets::AssetColliderPart> frontColliders;
        std::vector<offroad::assets::AssetColliderPart> rearColliders;
        for (const auto& part : config.chassis.colliders) {
            if (part.node_name.find("Rear") != std::string::npos) {
                rearColliders.push_back(part);
            } else {
                frontColliders.push_back(part);
            }
        }
        if (frontColliders.empty() || rearColliders.empty()) {
            error = "Cannot create articulated vehicle: GLB colliders must contain front and rear parts.";
            return false;
        }
        auto makeBodyShape = [&](const std::vector<offroad::assets::AssetColliderPart>& parts,
                                 float comY,
                                 JPH::RefConst<JPH::Shape>& outShape) -> bool {
            JPH::RefConst<JPH::Shape> compound;
            if (!buildJoltShapeFromColliders(parts, false, compound, error)) {
                return false;
            }
            const JPH::Vec3 innerCom = compound->GetCenterOfMass();
            const JPH::Vec3 targetCom(innerCom.GetX(), comY, innerCom.GetZ());
            JPH::OffsetCenterOfMassShapeSettings comSettings(targetCom - innerCom, compound.GetPtr());
            comSettings.SetEmbedded();
            const JPH::ShapeSettings::ShapeResult res = comSettings.Create();
            if (res.HasError()) {
                error = std::string("Jolt articulated CoM shape creation failed: ") + res.GetError().c_str();
                return false;
            }
            outShape = res.Get();
            return true;
        };
        JPH::RefConst<JPH::Shape> frontShape;
        JPH::RefConst<JPH::Shape> rearShape;
        if (!makeBodyShape(frontColliders, config.chassis.com_offset_y, frontShape) ||
            !makeBodyShape(rearColliders, config.chassis.com_offset_y, rearShape)) {
            return false;
        }

        // Disable self-collision between Front and Rear articulated bodies via GroupFilterTable
        auto* groupFilter = new JPH::GroupFilterTable(2);
        groupFilter->DisableCollision(0, 1);
        outResult.articulation_group_filter = groupFilter;

        const JPH::RVec3 initPos(
            config.chassis.initial_position[0],
            config.chassis.initial_position[1],
            config.chassis.initial_position[2]
        );
        const float frontMass = config.chassis.mass_kg * 0.60f;
        const float rearMass = config.chassis.mass_kg * 0.40f;

        JPH::BodyCreationSettings frontSettings(
            frontShape, initPos, JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic, Layers::MOVING
        );
        frontSettings.mFriction = config.chassis.friction;
        frontSettings.mRestitution = config.chassis.restitution;
        frontSettings.mLinearDamping = 0.14f;
        frontSettings.mAngularDamping = 0.25f;
        frontSettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        frontSettings.mMassPropertiesOverride.mMass = frontMass;
        frontSettings.mCollisionGroup = JPH::CollisionGroup(groupFilter, 1u, 0u);
        frontSettings.mUserData = kUserDataChassis;

        JPH::BodyCreationSettings rearSettings(
            rearShape, initPos, JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic, Layers::MOVING
        );
        rearSettings.mFriction = config.chassis.friction;
        rearSettings.mRestitution = config.chassis.restitution;
        rearSettings.mLinearDamping = 0.14f;
        rearSettings.mAngularDamping = 0.25f;
        rearSettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        rearSettings.mMassPropertiesOverride.mMass = rearMass;
        rearSettings.mCollisionGroup = JPH::CollisionGroup(groupFilter, 1u, 1u);
        rearSettings.mUserData = kUserDataChassis;

        JPH::Body* frontBody = bodyInterface.CreateBody(frontSettings);
        JPH::Body* rearBody = bodyInterface.CreateBody(rearSettings);
        if (!frontBody || !rearBody) {
            error = "Jolt CreateBody failed for articulated vehicle bodies.";
            if (frontBody) bodyInterface.DestroyBody(frontBody->GetID());
            if (rearBody) bodyInterface.DestroyBody(rearBody->GetID());
            return false;
        }
        outResult.chassis_body_id = frontBody->GetID();
        outResult.rear_chassis_body_id = rearBody->GetID();
        outResult.chassis_config = config.chassis;
        outResult.is_articulated = true;
        outResult.max_articulation_steer_rad = JPH::DegreesToRadians(std::max(1.0f, config.max_articulation_steer_deg));
        outResult.max_articulation_roll_rad = JPH::DegreesToRadians(std::max(1.0f, config.max_articulation_roll_deg));
        outResult.articulation_hinge_y_m = config.hinge_y_m;
        bodyInterface.AddBody(outResult.chassis_body_id, JPH::EActivation::Activate);
        bodyInterface.AddBody(outResult.rear_chassis_body_id, JPH::EActivation::Activate);

        // Two-axis central articulation hinge at (0, hinge_y_m, 0):
        //   Translations X, Y, Z: Fixed
        //   RotationX (around mAxisX = (0, 0, -1) forward): longitudinal roll twist ±16 deg
        //   RotationY (around mAxisY = (0, 1, 0) up): hydraulic steering yaw ±35 deg
        //   RotationZ (around mAxisX x mAxisY = (1, 0, 0) right): pitch Fixed
        JPH::SixDOFConstraintSettings jointSettings;
        jointSettings.mSpace = JPH::EConstraintSpace::WorldSpace;
        jointSettings.mPosition1 = initPos + JPH::Vec3(0.0f, config.hinge_y_m, 0.0f);
        jointSettings.mPosition2 = jointSettings.mPosition1;
        jointSettings.mAxisX1 = JPH::Vec3(0.0f, 0.0f, -1.0f);
        jointSettings.mAxisY1 = JPH::Vec3(0.0f, 1.0f, 0.0f);
        jointSettings.mAxisX2 = JPH::Vec3(0.0f, 0.0f, -1.0f);
        jointSettings.mAxisY2 = JPH::Vec3(0.0f, 1.0f, 0.0f);
        jointSettings.mSwingType = JPH::ESwingType::Cone;
        jointSettings.MakeFixedAxis(JPH::SixDOFConstraintSettings::EAxis::TranslationX);
        jointSettings.MakeFixedAxis(JPH::SixDOFConstraintSettings::EAxis::TranslationY);
        jointSettings.MakeFixedAxis(JPH::SixDOFConstraintSettings::EAxis::TranslationZ);
        jointSettings.SetLimitedAxis(
            JPH::SixDOFConstraintSettings::EAxis::RotationX,
            -outResult.max_articulation_roll_rad,
            outResult.max_articulation_roll_rad
        );
        jointSettings.SetLimitedAxis(
            JPH::SixDOFConstraintSettings::EAxis::RotationY,
            -outResult.max_articulation_steer_rad,
            outResult.max_articulation_steer_rad
        );
        jointSettings.MakeFixedAxis(JPH::SixDOFConstraintSettings::EAxis::RotationZ);
        // Gentle roll centering spring so flat ground stays level while bumps twist freely
        jointSettings.mMotorSettings[JPH::SixDOFConstraintSettings::EAxis::RotationX] =
            JPH::MotorSettings(0.9f, 0.85f);
        // Stiff, critically damped hydraulic steering cylinder on yaw axis
        jointSettings.mMotorSettings[JPH::SixDOFConstraintSettings::EAxis::RotationY] =
            JPH::MotorSettings(6.0f, 1.0f);

        auto* joint = static_cast<JPH::SixDOFConstraint*>(jointSettings.Create(*frontBody, *rearBody));
        if (!joint) {
            error = "Failed to create Jolt SixDOFConstraint for articulated vehicle.";
            return false;
        }
        joint->SetMotorState(JPH::SixDOFConstraintSettings::EAxis::RotationX, JPH::EMotorState::Position);
        joint->SetMotorState(JPH::SixDOFConstraintSettings::EAxis::RotationY, JPH::EMotorState::Position);
        joint->SetTargetOrientationCS(JPH::Quat::sIdentity());
        outResult.articulation_constraint = joint;
        physicsSystem.AddConstraint(joint);
        physicsSystem.OptimizeBroadPhase();
    } else {
        if (config.chassis.half_extents[0] <= 0.0f ||
            config.chassis.half_extents[1] <= 0.0f ||
            config.chassis.half_extents[2] <= 0.0f) {
            error = "Cannot create chassis body: half_extents must all be > 0.";
            return false;
        }
        if (!std::isfinite(config.chassis.mass_kg) || config.chassis.mass_kg <= 0.0f) {
            error = "Cannot create chassis body: mass_kg must be finite and > 0.";
            return false;
        }
        if (destroyExistingVehicle) {
            destroyExistingVehicle();
            outDidDestroyExisting = true;
        }
        if (!buildChassisBody(physicsSystem, config.chassis, outResult.chassis_body_id, outResult.chassis_config, error)) {
            return false;
        }
    }

    return buildWheeledVehicleRig(physicsSystem, config, runtime, outResult, error);
}

} // namespace offroad::physics
