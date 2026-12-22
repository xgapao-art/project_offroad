#include "physics/VehicleDriveAndTelemetry.hpp"
#include "physics/JoltLayers.hpp"

#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Vehicle/TrackedVehicleController.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>

#include <algorithm>
#include <cmath>

namespace offroad::physics {

void applyVehicleDriveInput(const VehicleDriveInputContext& ctx, float dt) {
    if (!ctx.physics_system || !ctx.vehicle_constraint || !ctx.current_steering_input ||
        !ctx.current_forward_input || !ctx.current_brake_input || !ctx.current_hand_brake_input ||
        !ctx.track_low_gear_hold || !ctx.track_ratio || !ctx.wheel_frozen ||
        !ctx.wheel_ice_entrapment || !ctx.damage_state) {
        return;
    }
        const float current = (*ctx.current_steering_input);
        const float target = ctx.target_steering_input;
        const bool frontLocked = (*ctx.wheel_frozen)[0] || (*ctx.wheel_frozen)[1];
        const float frontIceEntrapment = std::max((*ctx.wheel_ice_entrapment)[0], (*ctx.wheel_ice_entrapment)[1]);
        const float steerMobility = frontLocked
            ? 0.0f
            : std::clamp(1.0f - frontIceEntrapment, 0.0f, 1.0f);
        float next = current;
        if (steerMobility <= 0.0f) {
            next = current;
        } else if (current * target < 0.0f) {
            const float effReturnRate = ctx.steering_return_rate_per_sec * steerMobility;
            const float effRiseRate = ctx.steering_rise_rate_per_sec * steerMobility;
            const float timeToZero = std::abs(current) / effReturnRate;
            if (dt <= timeToZero) {
                const float step = effReturnRate * dt;
                next = current + (current > 0.0f ? -step : step);
            } else {
                const float remDt = dt - timeToZero;
                const float maxRise = effRiseRate * remDt;
                next = (target > 0.0f) ? std::min(target, maxRise) : std::max(target, -maxRise);
            }
        } else {
            const bool isReturning = std::abs(target) < std::abs(current);
            const float rate = (isReturning
                ? ctx.steering_return_rate_per_sec
                : ctx.steering_rise_rate_per_sec) * steerMobility;
            const float maxDelta = rate * dt;
            const float diff = target - current;
            if (std::abs(diff) <= maxDelta) {
                next = target;
            } else {
                next = current + (diff > 0.0f ? maxDelta : -maxDelta);
            }
        }
        (*ctx.current_steering_input) = std::clamp(next, -1.0f, 1.0f);

        // Compute speed-sensitive steering scale and signed forward speed for drive/brake logic.
        float chassisSpeedMps = 0.0f;
        float signedForwardSpeedMps = 0.0f;
        if (!ctx.chassis_body_id.IsInvalid()) {
            JPH::BodyInterface& bodyInterface = ctx.physics_system->GetBodyInterface();
            if (std::abs(ctx.target_drive_input) > 0.0f) {
                bodyInterface.ActivateBody(ctx.chassis_body_id);
            }
            const JPH::Vec3 vel = bodyInterface.GetLinearVelocity(ctx.chassis_body_id);
            const JPH::Quat rot = bodyInterface.GetRotation(ctx.chassis_body_id);
            const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
            chassisSpeedMps = vel.Length();
            signedForwardSpeedMps = vel.Dot(fwd);
        }

        float speedSteerScale = 1.0f;
        if (ctx.steering_high_speed_mps > ctx.steering_full_authority_speed_mps &&
            chassisSpeedMps > ctx.steering_full_authority_speed_mps) {
            const float t = std::clamp(
                (chassisSpeedMps - ctx.steering_full_authority_speed_mps) /
                    (ctx.steering_high_speed_mps - ctx.steering_full_authority_speed_mps),
                0.0f,
                1.0f
            );
            const float smoothT = t * t * (3.0f - 2.0f * t);
            speedSteerScale = 1.0f - smoothT * (1.0f - ctx.steering_high_speed_scale);
        }
        const float effectiveRightInput = (*ctx.current_steering_input) * speedSteerScale;

        // Resolve desired throttle and brake from drive target and current motion direction.
        float desiredForward = 0.0f;
        float desiredBrake = 0.0f;
        if (ctx.target_drive_input > 0.0f) {
            if (signedForwardSpeedMps < -ctx.direction_switch_speed_threshold_mps) {
                desiredBrake = 1.0f;
            } else {
                desiredForward = ctx.target_drive_input;
            }
        } else if (ctx.target_drive_input < 0.0f) {
            if (signedForwardSpeedMps > ctx.direction_switch_speed_threshold_mps) {
                desiredBrake = 1.0f;
            } else {
                desiredForward = ctx.target_drive_input * ctx.reverse_throttle_scale;
            }
        }

        auto moveToward = [](float val, float tgt, float maxStep) noexcept {
            const float diff = tgt - val;
            return (std::abs(diff) <= maxStep) ? tgt : (val + (diff > 0.0f ? maxStep : -maxStep));
        };
        const float throttleRate = (std::abs(desiredForward) > std::abs((*ctx.current_forward_input)))
            ? ctx.throttle_rise_rate_per_sec
            : ctx.throttle_release_rate_per_sec;
        (*ctx.current_forward_input) = std::clamp(
            moveToward((*ctx.current_forward_input), desiredForward, throttleRate * dt),
            -1.0f,
            1.0f
        );
        (*ctx.current_brake_input) = std::clamp(
            moveToward((*ctx.current_brake_input), desiredBrake, ctx.brake_rate_per_sec * dt),
            0.0f,
            1.0f
        );
        (*ctx.current_hand_brake_input) = ctx.target_hand_brake_input;

        if (ctx.is_tracked) {
            if (auto* tv = static_cast<JPH::TrackedVehicleController*>(
                    ctx.vehicle_constraint->GetController())) {
                float tvForward = (*ctx.current_forward_input);
                float tvBrake = std::max((*ctx.current_brake_input), (*ctx.current_hand_brake_input));
                float leftRatio = 1.0f;
                float rightRatio = 1.0f;
                const float steer = effectiveRightInput; // -1 = left, +1 = right
                const float absSteer = std::abs(steer);
                if (absSteer > 0.01f) {
                    if (std::abs(tvForward) <= 0.05f && tvBrake < 0.5f) {
                        // Neutral / pivot turn in place: counter-rotate left and right tracks
                        tvForward = std::min(1.0f, absSteer * 0.70f);
                        leftRatio = (steer < 0.0f) ? -1.0f : 1.0f;
                        rightRatio = -leftRatio;
                    } else {
                        // Differential turn while moving (never pass exact 0.0f per Jolt assert)
                        const float inner = std::max(0.15f, 1.0f - absSteer * 1.15f);
                        if (steer < 0.0f) {
                            leftRatio = inner;
                            rightRatio = 1.0f;
                        } else {
                            leftRatio = 1.0f;
                            rightRatio = inner;
                        }
                    }
                }
                if (std::abs(tvForward) > 0.01f || absSteer > 0.01f) {
                    ctx.physics_system->GetBodyInterface().ActivateBody(ctx.chassis_body_id);
                }
                auto& trans = tv->GetTransmission();
                const bool wantsForward = tvForward > 0.05f && tvBrake < 0.5f;
                const bool wantsReverse = tvForward < -0.05f && tvBrake < 0.5f;
                const bool heavySnowPlow = ctx.snow_actively_plowing && ctx.snow_bumper_cutting_m > 0.08f;
                if (wantsForward || wantsReverse) {
                    if (chassisSpeedMps < 0.60f || ctx.low_range_enabled || heavySnowPlow) {
                        (*ctx.track_low_gear_hold) = true;
                    } else if (chassisSpeedMps > 1.50f) {
                        (*ctx.track_low_gear_hold) = false;
                    }
                } else {
                    (*ctx.track_low_gear_hold) = false;
                }
                if ((*ctx.track_low_gear_hold) && (wantsForward || wantsReverse)) {
                    // Hold gear 1 / R with clutch locked when blocked, in L1, or plowing heavy snow
                    // (with 0.60 <-> 1.50 m/s hysteresis) so auto-transmission doesn't cycle 1 <-> 2.
                    trans.mMode = JPH::ETransmissionMode::Manual;
                    trans.Set(wantsReverse ? -1 : 1, 1.0f);
                } else {
                    trans.mMode = JPH::ETransmissionMode::Auto;
                }
                (*ctx.track_ratio) = {leftRatio, rightRatio};
                if (ctx.ice_entrapment >= 0.99f) {
                    // Vehicle is frozen solid in ice: lock tracks and prevent engine creep.
                    tv->GetTracks()[0].mAngularVelocity = 0.0f;
                    tv->GetTracks()[1].mAngularVelocity = 0.0f;
                    tv->SetDriverInput(0.0f, 1.0f, 1.0f, 1.0f);
                } else {
                if (ctx.damage_state->engine_disabled) {
                    tv->SetDriverInput(0.0f, 0.0f, 0.0f, 1.0f);
                } else {
                    tv->SetDriverInput(tvForward, leftRatio, rightRatio, tvBrake);
                }
                }
            }
        } else if (auto* controller = static_cast<JPH::WheeledVehicleController*>(
                ctx.vehicle_constraint->GetController())) {
            float effectiveBrake = ctx.damage_state->front_wheels_jammed
                ? 1.0f
                : (ctx.damage_state->engine_disabled
                    ? std::max((*ctx.current_brake_input), 0.85f)
                    : (*ctx.current_brake_input));
            if (std::abs(desiredForward) < 1.0e-3f &&
                std::abs((*ctx.current_forward_input)) < 1.0e-3f &&
                !ctx.chassis_body_id.IsInvalid()) {
                const float chassisSpeed =
                    ctx.physics_system->GetBodyInterface().GetLinearVelocity(ctx.chassis_body_id).Length();
                const float holdSpeedThresh = (ctx.low_range_enabled && ctx.target_hand_brake_input < 0.5f) ? 1.0f : 0.12f;
                if (chassisSpeed < holdSpeedThresh) {
                    // Standstill / low-range engine-braking hold prevents roll-back on steep dunes
                    effectiveBrake = std::max(effectiveBrake, (ctx.low_range_enabled && ctx.target_hand_brake_input < 0.5f) ? 1.0f : 0.35f);
                }
            }
            float effectiveForward = ctx.damage_state->engine_disabled ? 0.0f : (*ctx.current_forward_input);
            if (ctx.low_range_enabled) {
                // Smooth progressive pedal curve only (no threshold slip cutoff that oscillates torque)
                const float absFwd = std::abs(effectiveForward);
                if (absFwd > 1.0e-4f) {
                    const float sign = (effectiveForward >= 0.0f) ? 1.0f : -1.0f;
                    effectiveForward = sign * std::pow(absFwd, 1.45f);
                }
            }
            if (ctx.is_articulated && ctx.articulation_constraint) {
                // Hydraulic articulation steering drives yaw around +Y; front/rear wheels have 0 knuckle steer.
                const float targetYaw = effectiveRightInput * ctx.max_articulation_steer_rad;
                ctx.articulation_constraint->SetTargetOrientationCS(
                    JPH::Quat::sRotation(JPH::Vec3::sAxisY(), targetYaw)
                );
                // Explicitly wake both articulated bodies whenever steering is requested or the hinge
                // has not yet reached its target angle, so Jolt sleep never locks stationary steering.
                bool needsWake = std::abs(ctx.target_steering_input) > 0.01f ||
                    std::abs(effectiveRightInput) > 0.01f;
                if (!needsWake && !ctx.chassis_body_id.IsInvalid() && !ctx.rear_chassis_body_id.IsInvalid()) {
                    const JPH::BodyInterface& biRead = ctx.physics_system->GetBodyInterface();
                    const JPH::Quat fRot = biRead.GetRotation(ctx.chassis_body_id).Normalized();
                    const JPH::Quat rRot = biRead.GetRotation(ctx.rear_chassis_body_id).Normalized();
                    const JPH::Vec3 fRel = (fRot.Conjugated() * rRot) * JPH::Vec3(0.0f, 0.0f, -1.0f);
                    const float curYaw = std::atan2(fRel.GetX(), -fRel.GetZ());
                    if (std::abs(curYaw - targetYaw) > 0.01f) {
                        needsWake = true;
                    }
                }
                if (needsWake) {
                    JPH::BodyInterface& bodyInterface = ctx.physics_system->GetBodyInterface();
                    if (!ctx.chassis_body_id.IsInvalid()) {
                        bodyInterface.ActivateBody(ctx.chassis_body_id);
                    }
                    if (!ctx.rear_chassis_body_id.IsInvalid()) {
                        bodyInterface.ActivateBody(ctx.rear_chassis_body_id);
                    }
                }
                const float frontForward = ctx.four_wheel_drive_enabled ? effectiveForward : 0.0f;
                if (!ctx.four_wheel_drive_enabled) {
                    // Keep front transmission in neutral with disconnected clutch in 2H so Jolt's
                    // idle-RPM engine constraint never drags the front axle forward.
                    controller->GetTransmission().Set(0, 0.0f);
                }
                controller->SetDriverInput(
                    frontForward,
                    0.0f,
                    effectiveBrake,
                    (*ctx.current_hand_brake_input)
                );
                if (ctx.rear_vehicle_constraint) {
                    if (auto* rearCtrl = static_cast<JPH::WheeledVehicleController*>(
                            ctx.rear_vehicle_constraint->GetController())) {
                        rearCtrl->SetDriverInput(
                            effectiveForward,
                            0.0f,
                            effectiveBrake,
                            (*ctx.current_hand_brake_input)
                        );
                    }
                }
            } else {
                const float frontToeBias =
                    (ctx.damage_state->wheels[0].bent_toe_rad + ctx.damage_state->wheels[1].bent_toe_rad) * 0.55f;
                const float biasedRightInput = std::clamp(effectiveRightInput + frontToeBias, -1.0f, 1.0f);
                controller->SetDriverInput(
                    effectiveForward,
                    biasedRightInput,
                    effectiveBrake,
                    (*ctx.current_hand_brake_input)
                );
            }
        }
}

void updatePostStepDriveMetrics(const PostStepDriveMetricsContext& ctx, float dt) {
    if (!ctx.physics_system || !ctx.initial_vehicle_config || !ctx.prev_chassis_vel ||
        !ctx.last_lateral_accel_mps2 || !ctx.prev_wheel_lengths ||
        !ctx.last_wheel_velocities || !ctx.last_wheel_forces ||
        !ctx.track_linear_vel_mps || !ctx.track_scroll_dist_m ||
        !ctx.track_wheel_lengths || !ctx.track_wheel_forces ||
        !ctx.track_corner_indices) {
        return;
    }
    if (!ctx.chassis_body_id.IsInvalid() && ctx.has_prev_chassis_vel) {
        const JPH::BodyInterface& bodyInterface = ctx.physics_system->GetBodyInterface();
        const JPH::Vec3 curVel = bodyInterface.GetLinearVelocity(ctx.chassis_body_id);
        const JPH::Quat rot = bodyInterface.GetRotation(ctx.chassis_body_id);
        const JPH::Vec3 right = rot * JPH::Vec3(1.0f, 0.0f, 0.0f);
        (*ctx.last_lateral_accel_mps2) = ((curVel - (*ctx.prev_chassis_vel)) / dt).Dot(right);
    }

    if (ctx.vehicle_constraint) {
        const std::size_t wheelTotal = ctx.wheel_count;
        if (wheelTotal == 4) {
            for (std::size_t i = 0; i < 4; ++i) {
                const JPH::Wheel* w = ctx.wheels[i];
                if (!w) continue;
                const float curLen = w->GetSuspensionLength();
                (*ctx.last_wheel_velocities)[i] = ctx.has_prev_wheel_lengths
                    ? (curLen - (*ctx.prev_wheel_lengths)[i]) / dt
                    : 0.0f;
                constexpr int kCollisionSteps = 2;
                const float substepDt = dt / static_cast<float>(kCollisionSteps);
                (*ctx.last_wheel_forces)[i] = w->HasContact()
                    ? (w->GetSuspensionLambda() / substepDt)
                    : 0.0f;
            }
        }
        if (ctx.is_tracked) {
            if (const auto* tv = static_cast<const JPH::TrackedVehicleController*>(
                    ctx.vehicle_constraint->GetController())) {
                const auto& tracks = tv->GetTracks();
                for (int s = 0; s < 2; ++s) {
                    const float linVel = tracks[s].mAngularVelocity * ctx.track_wheel_radius_m;
                    (*ctx.track_linear_vel_mps)[s] = std::isfinite(linVel) ? linVel : 0.0f;
                    (*ctx.track_scroll_dist_m)[s] += (*ctx.track_linear_vel_mps)[s] * dt;
                }
            }
            const auto& tvWheels = ctx.vehicle_constraint->GetWheels();
            constexpr int kCollisionSteps = 2;
            const float substepDt = dt / static_cast<float>(kCollisionSteps);
            for (std::size_t wi = 0; wi < 12 && wi < tvWheels.size(); ++wi) {
                const JPH::Wheel* w = tvWheels[wi];
                (*ctx.track_wheel_lengths)[wi] = w->GetSuspensionLength();
                (*ctx.track_wheel_forces)[wi] = w->HasContact()
                    ? (w->GetSuspensionLambda() / substepDt)
                    : 0.0f;
            }
            for (std::size_t ci = 0; ci < 4; ++ci) {
                const std::size_t wi = (*ctx.track_corner_indices)[ci];
                (*ctx.last_wheel_forces)[ci] = (*ctx.track_wheel_forces)[wi];
            }
        }
        if (!ctx.is_tracked && !ctx.low_range_enabled && ctx.current_forward_input > 0.25f &&
            !ctx.chassis_body_id.IsInvalid()) {
            const JPH::Vec3 curVel = ctx.physics_system->GetBodyInterface().GetLinearVelocity(ctx.chassis_body_id);
            const float curGroundSpeed = std::hypot(curVel.GetX(), curVel.GetZ());
            if (auto* wvc = static_cast<JPH::WheeledVehicleController*>(
                    ctx.vehicle_constraint->GetController())) {
                auto& trans = wvc->GetTransmission();
                const float shiftDownRpm = (*ctx.initial_vehicle_config).has_value()
                    ? (*ctx.initial_vehicle_config)->shift_down_rpm
                    : 1400.0f;
                if (trans.mMode == JPH::ETransmissionMode::Auto &&
                    trans.GetCurrentGear() > 1 &&
                    (curGroundSpeed < 1.35f ||
                     (curGroundSpeed < 2.20f && wvc->GetEngine().GetCurrentRPM() < shiftDownRpm * 1.15f))) {
                    trans.Set(1, 1.0f);
                }
            }
        }
    }
}

VehicleTelemetry buildVehicleTelemetry(const VehicleTelemetryContext& ctx) noexcept {
    VehicleTelemetry out{};
    if (!ctx.physics_system || ctx.chassis_body_id.IsInvalid() ||
        !ctx.vehicle_constraint || !ctx.last_wheel_velocities ||
        !ctx.last_wheel_forces || !ctx.wheel_sand_factor || !ctx.wheel_snow_depth_m ||
        !ctx.wheel_sinkage_m || !ctx.wheel_dig_rate_mps || !ctx.wheel_belly_unload ||
        !ctx.wheel_longitudinal_force_n || !ctx.wheel_frozen ||
        !ctx.track_linear_vel_mps || !ctx.track_scroll_dist_m || !ctx.track_ratio ||
        !ctx.track_wheel_forces || !ctx.snow_corner_left_world ||
        !ctx.snow_corner_right_world || !ctx.snow_spray_dir_left_xz ||
        !ctx.snow_spray_dir_right_xz || !ctx.last_force_budget || !ctx.damage_state) {
        return out;
    }

    if (ctx.wheel_count != 4) {
        return out;
    }

    static constexpr std::array<const char*, 4> kWheelLabels{"FL", "FR", "RL", "RR"};
    for (std::size_t i = 0; i < 4; ++i) {
        const JPH::Wheel* w = ctx.wheels[i];
        if (!w) return out;
        const auto* wv = ctx.is_tracked ? nullptr : static_cast<const JPH::WheelWV*>(w);
        const JPH::WheelSettings* ws = w->GetSettings();
        const float len = w->GetSuspensionLength();
        const float maxLen = ws->mSuspensionMaxLength;
        const float minLen = ws->mSuspensionMinLength;
        const float travel = maxLen - minLen;
        const float compNorm = (travel > 1e-6f)
            ? std::clamp((maxLen - len) / travel, 0.0f, 1.0f)
            : 0.0f;

        WheelTelemetry& wt = out.wheels[i];
        wt.label = kWheelLabels[i];
        wt.suspension_length_m = len;
        wt.compression_norm = compNorm;
        wt.suspension_velocity_mps = (*ctx.last_wheel_velocities)[i];
        wt.spring_force_n = (*ctx.last_wheel_forces)[i];
        wt.steer_angle_deg = JPH::RadiansToDegrees(w->GetSteerAngle());
        wt.angular_velocity_rad_s = w->GetAngularVelocity();
        wt.longitudinal_slip = wv ? wv->mLongitudinalSlip : 0.0f;
        wt.lateral_slip_deg = wv ? JPH::RadiansToDegrees(wv->mLateralSlip) : 0.0f;
        wt.sand_factor = (*ctx.wheel_sand_factor)[i];
        wt.snow_depth_m = (*ctx.wheel_snow_depth_m)[i];
        wt.wheel_sinkage_m = (*ctx.wheel_sinkage_m)[i];
        wt.wheel_dig_rate_mps = (*ctx.wheel_dig_rate_mps)[i];
        wt.wheel_belly_unload = (*ctx.wheel_belly_unload)[i];
        wt.longitudinal_force_n = (*ctx.wheel_longitudinal_force_n)[i];
        wt.has_contact = w->HasContact();
        wt.frozen_in_ice = (*ctx.wheel_frozen)[i];
        if (wt.has_contact) {
            const JPH::RVec3 cp = w->GetContactPosition();
            const JPH::Vec3 cn = w->GetContactNormal();
            const JPH::Vec3 clong = w->GetContactLongitudinal();
            const JPH::Vec3 clat = w->GetContactLateral();
            wt.contact_point_world = {
                static_cast<float>(cp.GetX()),
                static_cast<float>(cp.GetY()),
                static_cast<float>(cp.GetZ())
            };
            wt.contact_normal_world = {cn.GetX(), cn.GetY(), cn.GetZ()};
            wt.contact_longitudinal_world = {clong.GetX(), clong.GetY(), clong.GetZ()};
            wt.contact_lateral_world = {clat.GetX(), clat.GetY(), clat.GetZ()};
        }
    }

    const JPH::BodyInterface& bodyInterface = ctx.physics_system->GetBodyInterface();
    const JPH::Vec3 vel = bodyInterface.GetLinearVelocity(ctx.chassis_body_id);
    const JPH::Vec3 angVel = bodyInterface.GetAngularVelocity(ctx.chassis_body_id);
    const JPH::Quat rot = bodyInterface.GetRotation(ctx.chassis_body_id);
    const JPH::RVec3 comWorld = bodyInterface.GetCenterOfMassPosition(ctx.chassis_body_id);

    // Vehicle local convention: forward = -Z, up = +Y, right = +X.
    const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
    const JPH::Vec3 right = rot * JPH::Vec3(1.0f, 0.0f, 0.0f);
    constexpr float kRadToDeg = 180.0f / 3.14159265358979323846f;
    constexpr float kGravity = 9.81f;

    out.steering_input = ctx.current_steering_input;
    out.throttle_input = std::abs(ctx.current_forward_input);
    out.brake_input = ctx.current_brake_input;
    out.hand_brake_input = ctx.current_hand_brake_input;
    if (ctx.is_tracked) {
        if (const auto* tv = static_cast<const JPH::TrackedVehicleController*>(
                ctx.vehicle_constraint->GetController())) {
            out.current_gear = tv->GetTransmission().GetCurrentGear();
            out.engine_rpm = tv->GetEngine().GetCurrentRPM();
        }
        out.is_tracked = true;
        out.track_wheel_count = 12;
        out.track_linear_vel_mps = (*ctx.track_linear_vel_mps);
        out.track_scroll_dist_m = (*ctx.track_scroll_dist_m);
        out.track_ratio = (*ctx.track_ratio);
        const auto& tvWheels = ctx.vehicle_constraint->GetWheels();
        for (std::size_t wi = 0; wi < 12 && wi < tvWheels.size(); ++wi) {
            const JPH::Wheel* w = tvWheels[wi];
            const JPH::WheelSettings* ws = w->GetSettings();
            const float len = w->GetSuspensionLength();
            const float travel = ws->mSuspensionMaxLength - ws->mSuspensionMinLength;
            out.track_wheel_length_m[wi] = len;
            out.track_wheel_compression[wi] = (travel > 1e-6f)
                ? std::clamp((ws->mSuspensionMaxLength - len) / travel, 0.0f, 1.0f)
                : 0.0f;
            out.track_wheel_force_n[wi] = (*ctx.track_wheel_forces)[wi];
            out.track_wheel_contact[wi] = w->HasContact();
        }
    } else if (const auto* controller = static_cast<const JPH::WheeledVehicleController*>(
            ctx.vehicle_constraint->GetController())) {
        out.current_gear = controller->GetTransmission().GetCurrentGear();
        out.engine_rpm = controller->GetEngine().GetCurrentRPM();
    }
    if (ctx.is_articulated && !ctx.four_wheel_drive_enabled && ctx.rear_vehicle_constraint) {
        if (const auto* rearCtrl = static_cast<const JPH::WheeledVehicleController*>(
                ctx.rear_vehicle_constraint->GetController())) {
            out.current_gear = rearCtrl->GetTransmission().GetCurrentGear();
            out.engine_rpm = rearCtrl->GetEngine().GetCurrentRPM();
        }
    }
    if ((*ctx.damage_state).engine_disabled) {
        out.engine_rpm = 0.0f;
    }
    out.brake_lights_on = (out.brake_input > 0.05f) || (out.hand_brake_input > 0.5f);
    out.reverse_lights_on = (out.current_gear < 0);
    out.low_range_enabled = ctx.low_range_enabled;
    out.four_wheel_drive_enabled = ctx.four_wheel_drive_enabled;
    out.diff_locks_enabled = ctx.diff_locks_enabled;
    out.chassis_speed_mps = vel.Length();
    out.chassis_vertical_velocity_mps = vel.GetY();
    out.chassis_pitch_deg = std::asin(std::clamp(fwd.GetY(), -1.0f, 1.0f)) * kRadToDeg;
    out.chassis_roll_deg = std::asin(std::clamp(-right.GetY(), -1.0f, 1.0f)) * kRadToDeg;
    out.roll_angular_velocity_deg_s = angVel.Dot(fwd) * kRadToDeg;
    out.lateral_acceleration_mps2 = ctx.last_lateral_accel_mps2;
    out.lateral_acceleration_g = ctx.last_lateral_accel_mps2 / kGravity;
    out.actively_plowing_snow = ctx.snow_actively_plowing;
    out.reverse_plowing_snow = ctx.snow_reverse_plowing;
    out.underbody_stuck_in_snow = ctx.snow_underbody_stuck;
    out.bumper_snow_pile_m3 = ctx.snow_bumper_pile_m3;
    out.bumper_cutting_depth_m = ctx.snow_bumper_cutting_m;
    out.bumper_spray_speed_mps = ctx.snow_spray_speed_mps;
    out.bumper_corner_left_world = (*ctx.snow_corner_left_world);
    out.bumper_corner_right_world = (*ctx.snow_corner_right_world);
    out.bumper_spray_dir_left_xz = (*ctx.snow_spray_dir_left_xz);
    out.bumper_spray_dir_right_xz = (*ctx.snow_spray_dir_right_xz);

    double contactYSum = 0.0;
    int contactCount = 0;
    for (const auto& wt : out.wheels) {
        if (wt.has_contact) {
            contactYSum += static_cast<double>(wt.contact_point_world[1]);
            ++contactCount;
        }
    }
    if (contactCount > 0) {
        const double avgContactY = contactYSum / static_cast<double>(contactCount);
        out.com_height_above_ground_m = static_cast<float>(static_cast<double>(comWorld.GetY()) - avgContactY);
        out.com_height_valid = true;
    }

    out.terrain_slope = computeTerrainSlopeFromContacts(
        out.wheels,
        {fwd.GetX(), fwd.GetY(), fwd.GetZ()}
    );
    out.force_budget = (*ctx.last_force_budget);
    out.damage = (*ctx.damage_state);
    out.is_articulated = ctx.is_articulated;
    if (ctx.is_articulated && !ctx.rear_chassis_body_id.IsInvalid()) {
        const JPH::BodyInterface& bi = ctx.physics_system->GetBodyInterface();
        const JPH::Quat frontRot = bi.GetRotation(ctx.chassis_body_id).Normalized();
        const JPH::Quat rearRot = bi.GetRotation(ctx.rear_chassis_body_id).Normalized();
        out.rear_frame_world_matrix = toColumnMajorArray(bi.GetWorldTransform(ctx.rear_chassis_body_id));
        const JPH::Quat qRel = frontRot.Conjugated() * rearRot;
        const JPH::Vec3 fRel = qRel * JPH::Vec3(0.0f, 0.0f, -1.0f);
        const JPH::Vec3 uRel = qRel * JPH::Vec3(0.0f, 1.0f, 0.0f);
        out.articulation_yaw_deg = JPH::RadiansToDegrees(std::atan2(fRel.GetX(), -fRel.GetZ()));
        out.articulation_roll_deg = JPH::RadiansToDegrees(std::atan2(uRel.GetX(), uRel.GetY()));
    } else {
        out.rear_frame_world_matrix = toColumnMajorArray(
            ctx.physics_system->GetBodyInterface().GetWorldTransform(ctx.chassis_body_id)
        );
    }
    out.valid = true;
    return out;
}

TerrainSlopeEstimate computeTerrainSlopeFromContacts(
    const std::array<WheelTelemetry, 4>& wheels,
    const std::array<float, 3>& chassisForwardWorld
) noexcept {
    TerrainSlopeEstimate estimate{};
    const float hx = chassisForwardWorld[0];
    const float hz = chassisForwardWorld[2];
    const float hLen = std::sqrt(hx * hx + hz * hz);
    if (!std::isfinite(hLen) || hLen < 1e-4f) {
        return estimate;
    }

    const float fx = hx / hLen;
    const float fz = hz / hLen;
    // Right vector in XZ plane perpendicular to heading forward (fx, 0, fz).
    const float rx = -fz;
    const float rz = fx;
    constexpr float kRadToDeg = 180.0f / 3.14159265358979323846f;

    auto averagePair = [&](std::size_t a, std::size_t b, std::array<float, 3>& avgOut) -> bool {
        std::array<float, 3> sum{0.0f, 0.0f, 0.0f};
        int count = 0;
        for (const std::size_t idx : {a, b}) {
            if (wheels[idx].has_contact) {
                sum[0] += wheels[idx].contact_normal_world[0];
                sum[1] += wheels[idx].contact_normal_world[1];
                sum[2] += wheels[idx].contact_normal_world[2];
                ++count;
            }
        }
        if (count == 0) {
            return false;
        }
        const float inv = 1.0f / static_cast<float>(count);
        avgOut = {sum[0] * inv, sum[1] * inv, sum[2] * inv};
        return true;
    };

    std::array<float, 3> avgFront{};
    std::array<float, 3> avgRear{};
    if (averagePair(0, 1, avgFront) && averagePair(2, 3, avgRear)) {
        const float nx = 0.5f * (avgFront[0] + avgRear[0]);
        const float ny = 0.5f * (avgFront[1] + avgRear[1]);
        const float nz = 0.5f * (avgFront[2] + avgRear[2]);
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-4f && ny > 1e-4f) {
            const float dotFwd = (nx * fx + nz * fz) / len;
            estimate.longitudinal_deg = std::atan2(-dotFwd, ny / len) * kRadToDeg;
            estimate.longitudinal_valid = true;
        }
    }

    std::array<float, 3> avgLeft{};
    std::array<float, 3> avgRight{};
    if (averagePair(0, 2, avgLeft) && averagePair(1, 3, avgRight)) {
        const float nx = 0.5f * (avgLeft[0] + avgRight[0]);
        const float ny = 0.5f * (avgLeft[1] + avgRight[1]);
        const float nz = 0.5f * (avgLeft[2] + avgRight[2]);
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-4f && ny > 1e-4f) {
            const float dotRight = (nx * rx + nz * rz) / len;
            estimate.lateral_deg = std::atan2(dotRight, ny / len) * kRadToDeg;
            estimate.lateral_valid = true;
        }
    }

    return estimate;
}

} // namespace offroad::physics
