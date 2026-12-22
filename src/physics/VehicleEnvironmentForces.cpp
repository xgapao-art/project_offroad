#include "physics/VehicleEnvironmentForces.hpp"

#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainData.hpp"

#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Vehicle/TrackedVehicleController.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>

#include <algorithm>
#include <cmath>

namespace offroad::physics {

namespace {

constexpr float kBaseFirstGearRatio = 3.50f;
constexpr float kLowRangeRatio = 4.0f;

} // namespace

void applyWaterBuoyancyAndDrag(const WaterBuoyancyContext& ctx, float dt) {
    if (!ctx.physics_system || !ctx.water_config || !ctx.chassis_config ||
        !ctx.wheel_radii || !ctx.wheel_on_ice || !ctx.prev_wheel_lengths ||
        !ctx.last_force_budget || !ctx.water_interaction) {
        return;
    }
    const WaterPhysicsConfig& wc = *ctx.water_config;
    if (wc.enabled && !ctx.chassis_body_id.IsInvalid()) {
        const bool validWaterCfg =
            std::isfinite(wc.water_level_y) &&
            std::isfinite(wc.world_min_x) && std::isfinite(wc.world_min_z) &&
            std::isfinite(wc.world_size_x) && std::isfinite(wc.world_size_z) &&
            wc.world_size_x > 0.0f && wc.world_size_z > 0.0f &&
            std::isfinite(wc.max_buoyancy_weight_fraction) && wc.max_buoyancy_weight_fraction >= 0.0f &&
            std::isfinite(wc.buoyancy_scale) && wc.buoyancy_scale >= 0.0f &&
            std::isfinite(wc.linear_drag) && wc.linear_drag >= 0.0f &&
            std::isfinite(wc.quadratic_drag) && wc.quadratic_drag >= 0.0f &&
            std::isfinite(wc.angular_drag) && wc.angular_drag >= 0.0f &&
            std::isfinite(wc.wheel_drag) && wc.wheel_drag >= 0.0f &&
            std::isfinite(wc.max_buoyancy_accel) && wc.max_buoyancy_accel > 0.0f;

        if (validWaterCfg) {
            // Gather wheel world positions BEFORE acquiring BodyLockWrite on chassis_body_id.
            // When a wheel has bent camber/toe damage, getWheelWorldTransform() queries
            // GetBodyInterface().GetRotation(ownerBody), which takes a shared body lock and
            // would deadlock (EDEADLK -> SIGABRT) if called while waterLock is held.
            const std::array<JPH::RVec3, 4>& wheelWorldPos = ctx.wheel_world_pos;
            const std::size_t wheelTotal = ctx.has_vehicle_constraint ? ctx.wheel_count : 0u;

            JPH::BodyLockWrite waterLock(ctx.physics_system->GetBodyLockInterface(), ctx.chassis_body_id);
            if (!waterLock.Succeeded()) {
                // Body no longer valid
            } else {
            JPH::Body& chassisBody = waterLock.GetBody();
            const bool canApplyWaterForce = chassisBody.IsDynamic() && chassisBody.IsActive();
            const JPH::RVec3 rootPos = chassisBody.GetPosition();
            const JPH::Quat rootRot = chassisBody.GetRotation().Normalized();
            const JPH::Vec3 chassisVel = chassisBody.GetLinearVelocity();
            const JPH::Vec3 chassisOmega = chassisBody.GetAngularVelocity();

            auto inWaterDomain = [&](float x, float z) noexcept -> bool {
                if (x < wc.world_min_x || x > wc.world_min_x + wc.world_size_x ||
                    z < wc.world_min_z || z > wc.world_min_z + wc.world_size_z) {
                    return false;
                }
                if (ctx.terrain_data && *ctx.terrain_data) {
                    const float bedY = (*ctx.terrain_data)->sampleHeight(x, z);
                    if (!std::isfinite(bedY) || wc.water_level_y <= bedY) {
                        return false;
                    }
                }
                return true;
            };

            const float hx = ctx.chassis_config->half_extents[0];
            const float hy = ctx.chassis_config->half_extents[1];
            const float hz = ctx.chassis_config->half_extents[2];
            const float cellHalfX = hx / 3.0f;
            const float cellHalfY = hy / 2.0f;
            const float cellHalfZ = hz / 3.0f;
            const float cellMass = ctx.chassis_mass_kg / 18.0f;
            const float maxCellBuoyancyForce = cellMass * wc.max_buoyancy_accel;
            constexpr float kGravity = 9.81f;
            const float waterMassScale = std::clamp(ctx.chassis_mass_kg / 1900.0f, 0.5f, 8.0f);
            const float vehicleWeightN = ctx.chassis_mass_kg * kGravity;
            const float maxTotalBuoyancyN =
                vehicleWeightN * std::clamp(wc.max_buoyancy_weight_fraction, 0.0f, 1.0f) * wc.buoyancy_scale;
            const float chassisCellMaxBuoyancyN = (maxTotalBuoyancyN * 0.78f) / 18.0f;
            const float wheelMaxBuoyancyN = (maxTotalBuoyancyN * 0.22f) / 4.0f;
            float totalBuoyancyForceN = 0.0f;

            float subSum = 0.0f;
            for (int ix = 0; ix < 3; ++ix) {
                for (int iy = 0; iy < 2; ++iy) {
                    for (int iz = 0; iz < 3; ++iz) {
                        const JPH::Vec3 localPt(
                            static_cast<float>(ix - 1) * (2.0f * cellHalfX),
                            ctx.chassis_config->center_offset_y + (static_cast<float>(iy) - 0.5f) * hy,
                            static_cast<float>(iz - 1) * (2.0f * cellHalfZ)
                        );
                        const JPH::RVec3 worldPt = rootPos + JPH::RVec3(rootRot * localPt);
                        const float px = static_cast<float>(worldPt.GetX());
                        const float py = static_cast<float>(worldPt.GetY());
                        const float pz = static_cast<float>(worldPt.GetZ());
                        if (!inWaterDomain(px, pz)) {
                            continue;
                        }
                        if (ctx.ice_system &&
                            ctx.ice_system->sampleAt(px, pz).supportsLoadKg(ctx.chassis_mass_kg)) {
                            continue;
                        }
                        const float sub = std::clamp(
                            (wc.water_level_y - (py - cellHalfY)) / (2.0f * cellHalfY),
                            0.0f,
                            1.0f
                        );
                        if (sub <= 0.0f) {
                            continue;
                        }
                        subSum += sub;

                        const float buoyMag = std::min(
                            chassisCellMaxBuoyancyN * sub,
                            maxCellBuoyancyForce
                        );
                        totalBuoyancyForceN += buoyMag;
                        const JPH::Vec3 ptVel = chassisBody.GetPointVelocity(worldPt);
                        const float ptSpeed = ptVel.Length();
                        JPH::Vec3 dragForce = JPH::Vec3::sZero();
                        if (ptSpeed > 1.0e-4f && std::isfinite(ptSpeed)) {
                            const float rawDrag = sub * waterMassScale * ((wc.linear_drag / 18.0f) + (wc.quadratic_drag / 18.0f) * ptSpeed);
                            const float maxAntiRev = (0.85f * cellMass * ptSpeed) / dt;
                            const float clampedDrag = std::min(rawDrag * ptSpeed, maxAntiRev);
                            dragForce = ptVel * (-clampedDrag / ptSpeed);

                            // Extra vertical hydrodynamic heave damping to quickly settle buoyancy bounce
                            const float vy = ptVel.GetY();
                            const float absVy = std::abs(vy);
                            if (absVy > 1.0e-4f) {
                                const float heaveDrag = sub * waterMassScale * (wc.linear_drag / 18.0f) * 2.8f * absVy;
                                const float maxHeaveAntiRev = (0.85f * cellMass * absVy) / dt;
                                const float clampedHeave = std::min(heaveDrag, maxHeaveAntiRev);
                                dragForce += JPH::Vec3(0.0f, (vy > 0.0f ? -clampedHeave : clampedHeave), 0.0f);
                            }
                        }

                        const JPH::Vec3 totalCellForce = JPH::Vec3(0.0f, buoyMag, 0.0f) + dragForce;
                        ctx.last_force_budget->water_drag_n += dragForce.Length();
                        if (canApplyWaterForce) {
                            chassisBody.AddForce(totalCellForce, worldPt);
                        }
                    }
                }
            }

            const float avgSub = subSum / 18.0f;
            if (avgSub > 0.0f && canApplyWaterForce) {
                const JPH::Vec3 angDragTorque = chassisOmega * (-wc.angular_drag * waterMassScale * avgSub);
                chassisBody.AddTorque(angDragTorque);
            }

            WaterInteractionSample sample{};
            sample.valid = true;
            sample.chassis_center_xz = {
                static_cast<float>(rootPos.GetX()),
                static_cast<float>(rootPos.GetZ())
            };
            sample.chassis_submersion = avgSub;
            sample.chassis_speed_mps = std::isfinite(chassisVel.Length()) ? chassisVel.Length() : 0.0f;

            if (ctx.has_vehicle_constraint) {
                const std::array<JPH::Wheel*, 4>& wheels = ctx.wheels;
                const float wheelMassShare = ctx.chassis_mass_kg / 4.0f;
                for (std::size_t wi = 0; wi < 4 && wi < wheelTotal; ++wi) {
                    const JPH::RVec3 wPos = wheelWorldPos[wi];
                    const float wx = static_cast<float>(wPos.GetX());
                    const float wy = static_cast<float>(wPos.GetY());
                    const float wz = static_cast<float>(wPos.GetZ());
                    const float radius = (*ctx.wheel_radii)[wi];

                    sample.wheels[wi].world_pos = {wx, wy, wz};
                    if (!(*ctx.wheel_on_ice)[wi] && inWaterDomain(wx, wz) && radius > 0.0f) {
                        const float treadDepthM = wc.water_level_y - (wy - radius);
                        const float subW = std::clamp(treadDepthM / (2.0f * radius), 0.0f, 1.0f);
                        const float treadT = std::clamp(
                            (treadDepthM - 0.005f) / std::max(0.05f, 0.30f * radius),
                            0.0f,
                            1.0f
                        );
                        const float treadSmooth = treadT * treadT * (3.0f - 2.0f * treadT);
                        sample.wheels[wi].submersion = (subW > 0.0f) ? std::max(subW, 0.80f * treadSmooth) : 0.0f;
                        const JPH::Vec3 wVel = chassisBody.GetPointVelocity(wPos);
                        const float wSpeed = wVel.Length();
                        const float horizSpeed = std::hypot(wVel.GetX(), wVel.GetZ());
                        const float spinSpeed = std::abs(wheels[wi]->GetAngularVelocity()) * radius;
                        float slip = 0.0f;
                        if (!ctx.is_tracked) {
                            const auto* wv = static_cast<const JPH::WheelWV*>(wheels[wi]);
                            slip = std::isfinite(wv->mLongitudinalSlip) ? std::abs(wv->mLongitudinalSlip) : 0.0f;
                        }
                        const float curSuspLen = wheels[wi]->GetSuspensionLength();
                        const float suspSpeed = ctx.has_prev_wheel_lengths
                            ? std::abs((curSuspLen - (*ctx.prev_wheel_lengths)[wi]) / dt)
                            : 0.0f;
                        const float rawSpinDiff = std::max(0.0f, spinSpeed - horizSpeed);
                        const float spinDeadzone = (horizSpeed < 0.15f) ? 0.45f : 0.15f;
                        const float filteredSpinDiff = std::max(0.0f, rawSpinDiff - spinDeadzone);
                        const float filteredSlip = (horizSpeed < 0.15f && spinSpeed < spinDeadzone) ? 0.0f : slip;
                        const float slipWaveSpeed = filteredSpinDiff + std::min(filteredSlip, 3.0f) * 1.5f;
                        const float vertY = std::abs(wVel.GetY());
                        const float filteredVertY = (vertY > 0.06f) ? vertY : 0.0f;
                        const float filteredSusp = (suspSpeed > 0.06f) ? suspSpeed : 0.0f;
                        const float splashWaveSpeed = filteredVertY * 1.4f + filteredSusp * 1.2f;
                        const float filteredHoriz = (horizSpeed > 0.05f) ? horizSpeed : 0.0f;
                        const float effectiveWaveSpeed = std::isfinite(filteredHoriz + slipWaveSpeed + splashWaveSpeed)
                            ? (filteredHoriz + slipWaveSpeed * 0.85f + splashWaveSpeed)
                            : 0.0f;
                        sample.wheels[wi].velocity_xz = {wVel.GetX(), wVel.GetZ()};
                        sample.wheels[wi].speed_mps = (subW > 0.0f) ? effectiveWaveSpeed : horizSpeed;
                        if (subW > 0.0f) {
                            const float wheelBuoyMag = wheelMaxBuoyancyN * subW;
                            totalBuoyancyForceN += wheelBuoyMag;
                            JPH::Vec3 fWheel(0.0f, wheelBuoyMag, 0.0f);
                            if (wSpeed > 1.0e-4f && std::isfinite(wSpeed)) {
                                const float rawWheelDrag = subW * wc.wheel_drag * waterMassScale * (1.0f + 0.5f * wSpeed);
                                const float maxWheelAntiRev = (0.85f * wheelMassShare * wSpeed) / dt;
                                const float clampedWheelDrag = std::min(rawWheelDrag * wSpeed, maxWheelAntiRev);
                                fWheel += wVel * (-clampedWheelDrag / wSpeed);
                                ctx.last_force_budget->water_drag_n += clampedWheelDrag;
                            }
                            if (canApplyWaterForce) {
                                chassisBody.AddForce(fWheel, wPos);
                            }
                        }
                    }
                }
            }
            sample.total_buoyancy_force_n = totalBuoyancyForceN;
            *ctx.water_interaction = sample;
            }
        }
    }
}

void updateLagoonIceSupportAndEntrapment(const LagoonIceContext& ctx, float dt) {
    if (!ctx.physics_system || !ctx.water_config || !ctx.wheel_radii ||
        !ctx.ice_support_pad_ids || !ctx.ice_pad_parked || !ctx.wheel_on_ice ||
        !ctx.wheel_submerged || !ctx.wheel_frozen || !ctx.wheel_ice_entrapment ||
        !ctx.wheel_locked_steer_rad || !ctx.wheel_locked_angle_rad ||
        !ctx.chassis_submerged || !ctx.ice_entrapment ||
        !ctx.has_pending_ice_break || !ctx.pending_ice_break_xz ||
        !ctx.initial_vehicle_config) {
        return;
    }
    // Update Lagoon Ice support pads, weak-ice fracture, freeze-in entrapment, and low-grip wheel flags before Jolt step
    if (ctx.ice_system && (*ctx.water_config).enabled &&
        ctx.vehicle_constraint && !ctx.chassis_body_id.IsInvalid()) {
        JPH::BodyInterface& bodyInterface = ctx.physics_system->GetBodyInterface();
        JPH::RVec3 rootPos = JPH::RVec3::sZero();
        JPH::Quat rootRot = JPH::Quat::sIdentity();
        bodyInterface.GetPositionAndRotation(ctx.chassis_body_id, rootPos, rootRot);
        rootRot = rootRot.Normalized();
        const JPH::Vec3 chassisVel = bodyInterface.GetLinearVelocity(ctx.chassis_body_id);
        const float groundSpeed = std::hypot(chassisVel.GetX(), chassisVel.GetZ());
        const JPH::Vec3 fwd = rootRot * JPH::Vec3(0.0f, 0.0f, -1.0f);
        const float iceSurfaceY = (*ctx.water_config).water_level_y;

        const std::size_t wheelTotal = ctx.wheel_count;
        const std::array<JPH::Wheel*, 4>& wheels = ctx.wheels;
        bool anyWheelOnIce = false;
        bool brokeAnyIceThisStep = false;
        std::array<float, 4> wheelIceThickM{0.0f, 0.0f, 0.0f, 0.0f};
        std::array<std::array<float, 2>, 4> wheelXZ{};

        for (std::size_t wi = 0; wi < 4 && wi < wheelTotal; ++wi) {
            const bool wasOnIce = (*ctx.wheel_on_ice)[wi];
            const JPH::Wheel* iceW = ctx.wheels[wi];
            const JPH::Vec3 ap = iceW->GetSettings()->mPosition;
            JPH::RVec3 bPos = rootPos;
            JPH::Quat bRot = rootRot;
            if (ctx.is_articulated && wi >= 2 && !ctx.rear_chassis_body_id.IsInvalid()) {
                bodyInterface.GetPositionAndRotation(ctx.rear_chassis_body_id, bPos, bRot);
            }
            const JPH::RVec3 wAttach = bPos + JPH::RVec3(bRot * ap);
            const float wx = static_cast<float>(wAttach.GetX());
            const float wz = static_cast<float>(wAttach.GetZ());
            wheelXZ[wi] = {wx, wz};
            const float wheelOffsetY = ctx.is_tracked
                ? std::max(0.15f, iceW->GetSuspensionLength())
                : 0.29f;
            const float wy = static_cast<float>(wAttach.GetY()) - (*ctx.wheel_radii)[wi] - wheelOffsetY;
            const auto iceSample = ctx.ice_system->sampleAt(wx, wz);

            const bool loadBearingIce = iceSample.supportsLoadKg(ctx.chassis_mass_kg);
            const float sinkToleranceM = (ctx.is_tracked && loadBearingIce) ? 0.35f : 0.04f;
            const bool currentlySubmerged = !wasOnIce && iceSample.in_domain &&
                (iceSample.water_depth_m > 0.01f) && (wy < iceSurfaceY - sinkToleranceM);

            if (!currentlySubmerged && loadBearingIce) {
                (*ctx.wheel_on_ice)[wi] = true;
                (*ctx.wheel_submerged)[wi] = false;
                anyWheelOnIce = true;
                const float ratio = iceSample.capacity_kg / std::max(1.0f, ctx.chassis_mass_kg);
                // Pre-failure deflection (sag up to 4 cm) as floating ice approaches 1.0x capacity
                const float sag = (!iceSample.grounded && ratio < 1.20f)
                    ? (0.04f * std::clamp(1.0f - (ratio - 1.0f) / 0.20f, 0.0f, 1.0f))
                    : 0.0f;
                if (!(*ctx.ice_support_pad_ids)[wi].IsInvalid()) {
                    bodyInterface.SetPosition(
                        (*ctx.ice_support_pad_ids)[wi],
                        JPH::RVec3(wx, iceSurfaceY - 0.05f - sag, wz),
                        JPH::EActivation::DontActivate
                    );
                    (*ctx.ice_pad_parked)[wi] = false;
                }
            } else {
                (*ctx.wheel_on_ice)[wi] = false;
                (*ctx.wheel_submerged)[wi] = currentlySubmerged;
                if (!(*ctx.ice_support_pad_ids)[wi].IsInvalid() && !(*ctx.ice_pad_parked)[wi]) {
                    bodyInterface.SetPosition(
                        (*ctx.ice_support_pad_ids)[wi],
                        JPH::RVec3(0.0, -1000.0, 0.0),
                        JPH::EActivation::DontActivate
                    );
                    (*ctx.ice_pad_parked)[wi] = true;
                }
                if (wasOnIce) {
                    brokeAnyIceThisStep = true;
                }
                const bool movingIntoIce = currentlySubmerged && groundSpeed > 0.35f;
                if ((!currentlySubmerged || movingIntoIce) &&
                    iceSample.in_domain &&
                    (movingIntoIce || (iceSample.intact_mask > 0.25f && iceSample.thickness_m > 0.004f &&
                        (wasOnIce || wy <= iceSurfaceY + 0.25f)))) {
                    if (ctx.ice_system->fractureDisc(
                            wx, wz, 0.90f, fwd.GetX(), fwd.GetZ(), groundSpeed, ctx.chassis_mass_kg)) {
                        if (ctx.snow_system) {
                            ctx.snow_system->clearSnowDisc(wx, wz, 1.05f);
                        }
                        (*ctx.has_pending_ice_break) = true;
                        (*ctx.pending_ice_break_xz) = {wx, wz};
                        brokeAnyIceThisStep = true;
                    }
                }
                if (currentlySubmerged) {
                    // Record any remaining unbroken ice around the submerged wheel (stationary freeze-in or load-bearing edge)
                    const auto postWheelSample = movingIntoIce
                        ? ctx.ice_system->sampleAt(wx, wz)
                        : iceSample;
                    if (postWheelSample.intact_mask > 0.20f) {
                        wheelIceThickM[wi] = postWheelSample.thickness_m;
                    }
                }
            }
        }

        const float cx = static_cast<float>(rootPos.GetX());
        const float cz = static_cast<float>(rootPos.GetZ());
        const auto centerSample = ctx.ice_system->sampleAt(cx, cz);
        const bool centerSubmerged = !anyWheelOnIce && centerSample.in_domain &&
            (centerSample.water_depth_m > 0.01f) && (static_cast<float>(rootPos.GetY()) + 0.30f < iceSurfaceY - 0.02f);
        (*ctx.chassis_submerged) = centerSubmerged;

        // Front bumper fracture check (plus rear bumper check for long tracked hulls like MT-LB
        // so both ends fracture and spawn visible shards around the break-through perimeter).
        const float hullHalfZ = (*ctx.initial_vehicle_config).has_value()
            ? std::max(1.5f, (*ctx.initial_vehicle_config)->chassis.half_extents[2])
            : 1.95f;
        const float bumperDiscR = ctx.is_tracked ? 1.45f : 1.05f;
        if (!centerSubmerged || groundSpeed > 0.35f) {
            const int endCount = ctx.is_tracked ? 2 : 1;
            for (int ei = 0; ei < endCount; ++ei) {
                const float endSign = (ei == 0) ? -1.0f : 1.0f;
                const float zOff = ctx.is_tracked ? (endSign * hullHalfZ) : -1.95f;
                const JPH::RVec3 bumperWorld = rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, 0.40f, zOff));
                if (static_cast<float>(bumperWorld.GetY()) <= iceSurfaceY + 0.35f) {
                    const float bx = static_cast<float>(bumperWorld.GetX());
                    const float bz = static_cast<float>(bumperWorld.GetZ());
                    if (ctx.ice_system->fractureDisc(
                            bx, bz, bumperDiscR, fwd.GetX() * (-endSign), fwd.GetZ() * (-endSign), groundSpeed, ctx.chassis_mass_kg)) {
                        if (ctx.snow_system) {
                            ctx.snow_system->clearSnowDisc(bx, bz, bumperDiscR + 0.15f);
                        }
                        (*ctx.has_pending_ice_break) = true;
                        (*ctx.pending_ice_break_xz) = {bx, bz};
                        brokeAnyIceThisStep = true;
                    }
                }
            }
        }

        float centerSubmergedThickM = 0.0f;
        if (!(*ctx.ice_support_pad_ids)[4].IsInvalid()) {
            if (anyWheelOnIce && centerSample.supportsLoadKg(ctx.chassis_mass_kg)) {
                const float ratio = centerSample.capacity_kg / std::max(1.0f, ctx.chassis_mass_kg);
                const float centerSag = (!centerSample.grounded && ratio < 1.20f)
                    ? (0.04f * std::clamp(1.0f - (ratio - 1.0f) / 0.20f, 0.0f, 1.0f))
                    : 0.0f;
                const float fwdYawLen = std::hypot(fwd.GetX(), fwd.GetZ());
                const float flatYaw = (fwdYawLen > 1.0e-4f) ? std::atan2(-fwd.GetX(), -fwd.GetZ()) : 0.0f;
                const JPH::Quat flatIceRot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), flatYaw);
                bodyInterface.SetPositionAndRotation(
                    (*ctx.ice_support_pad_ids)[4],
                    JPH::RVec3(cx, iceSurfaceY - 0.05f - centerSag, cz),
                    flatIceRot,
                    JPH::EActivation::DontActivate
                );
                (*ctx.ice_pad_parked)[4] = false;
            } else {
                if (!(*ctx.ice_pad_parked)[4]) {
                    bodyInterface.SetPosition(
                        (*ctx.ice_support_pad_ids)[4],
                        JPH::RVec3(0.0, -1000.0, 0.0),
                        JPH::EActivation::DontActivate
                    );
                    (*ctx.ice_pad_parked)[4] = true;
                }
                const bool movingCenterIntoIce = centerSubmerged && groundSpeed > 0.35f;
                if ((!centerSubmerged || movingCenterIntoIce) &&
                    centerSample.in_domain &&
                    (movingCenterIntoIce || (centerSample.intact_mask > 0.25f &&
                        centerSample.thickness_m > 0.004f &&
                        static_cast<float>(rootPos.GetY()) <= iceSurfaceY + 0.20f))) {
                    if (ctx.ice_system->fractureDisc(
                            cx, cz, 1.15f, fwd.GetX(), fwd.GetZ(), groundSpeed, ctx.chassis_mass_kg)) {
                        if (ctx.snow_system) {
                            ctx.snow_system->clearSnowDisc(cx, cz, 1.30f);
                        }
                        (*ctx.has_pending_ice_break) = true;
                        (*ctx.pending_ice_break_xz) = {cx, cz};
                        brokeAnyIceThisStep = true;
                    }
                }
                if (centerSubmerged) {
                    const auto postCenterSample = movingCenterIntoIce
                        ? ctx.ice_system->sampleAt(cx, cz)
                        : centerSample;
                    if (postCenterSample.intact_mask > 0.20f) {
                        centerSubmergedThickM = postCenterSample.thickness_m;
                    }
                }
            }
        }

        // Progressive per-wheel freeze-in, steering lock, & shear break-free threshold
        const bool anySubmerged = (*ctx.chassis_submerged) ||
            (*ctx.wheel_submerged)[0] || (*ctx.wheel_submerged)[1] ||
            (*ctx.wheel_submerged)[2] || (*ctx.wheel_submerged)[3];
        const bool wasEntrapped = (*ctx.ice_entrapment) > 0.01f;
        const bool wasAnyFrozen = (*ctx.wheel_frozen)[0] || (*ctx.wheel_frozen)[1] ||
            (*ctx.wheel_frozen)[2] || (*ctx.wheel_frozen)[3];
        const bool wasFrontLocked = (*ctx.wheel_frozen)[0] || (*ctx.wheel_frozen)[1];

        float maxEngTorque = 360.0f;
        const float baseFirstRatio = (*ctx.initial_vehicle_config).has_value()
            ? (*ctx.initial_vehicle_config)->base_first_gear_ratio
            : kBaseFirstGearRatio;
        float gearRatioAbs = baseFirstRatio;
        if (!ctx.is_tracked) {
        if (auto* wvc = static_cast<JPH::WheeledVehicleController*>(
                ctx.vehicle_constraint->GetController())) {
            maxEngTorque = wvc->GetEngine().mMaxTorque;
            const float curRatio = std::abs(wvc->GetTransmission().GetCurrentRatio());
            const float effectiveLowRange = std::min(
                kLowRangeRatio,
                38.0f / std::max(std::abs(baseFirstRatio), 1.0f)
            );
            const float intendedFirstRatio = ctx.low_range_enabled
                ? (baseFirstRatio * effectiveLowRange)
                : baseFirstRatio;
            gearRatioAbs = (curRatio > 0.1f)
                ? curRatio
                : ((std::abs(ctx.current_forward_input) > 0.05f || std::abs(ctx.target_drive_input) > 0.05f)
                    ? intendedFirstRatio
                    : 0.0f);
        }
        }
        const float tractiveForceN = (std::abs(ctx.current_forward_input) * maxEngTorque * gearRatioAbs) /
            std::max(0.20f, (*ctx.wheel_radii)[0]);
        const float momentumForceN = (groundSpeed > 0.25f)
            ? (groundSpeed * ctx.chassis_mass_kg * 2.5f)
            : 0.0f;
        const float availableShearForceN = tractiveForceN + momentumForceN;

        constexpr float kFreezeLockMaxSpeedMps = 0.55f;
        const bool vehicleMoving = groundSpeed >= kFreezeLockMaxSpeedMps;
        if (anySubmerged && groundSpeed > 0.35f) {
            // Moving vehicle disturbs open/broken water around its hull and wheels, preventing instant refreeze behind it.
            ctx.ice_system->disturbWake(cx, cz, 2.5f, 2.5f);
        }

        float activeMaxThickM = centerSubmergedThickM;
        for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
            const bool wasFrozenW = (*ctx.wheel_frozen)[wi];
            const float hM = wheelIceThickM[wi];
            if ((*ctx.wheel_submerged)[wi] && hM > 0.015f) {
                const float hCm = hM * 100.0f;
                const float wheelBreakForceN = 180.0f * hCm * hCm;
                if (availableShearForceN > wheelBreakForceN) {
                    if (ctx.ice_system->fractureDisc(
                            wheelXZ[wi][0], wheelXZ[wi][1], 1.10f, fwd.GetX(), fwd.GetZ(), groundSpeed, 1.0e9f)) {
                        (*ctx.has_pending_ice_break) = true;
                        (*ctx.pending_ice_break_xz) = {wheelXZ[wi][0], wheelXZ[wi][1]};
                    }
                    (*ctx.wheel_frozen)[wi] = false;
                    (*ctx.wheel_ice_entrapment)[wi] = 0.0f;
                    brokeAnyIceThisStep = true;
                } else {
                    const float rawWheelEnt = std::clamp((hM - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
                    const float targetWheelEnt = vehicleMoving
                        ? (rawWheelEnt * std::clamp(1.0f - (groundSpeed - kFreezeLockMaxSpeedMps) / 3.2f, 0.25f, 1.0f))
                        : rawWheelEnt;
                    const float rampRate = vehicleMoving ? 0.85f : 1.50f;
                    const float curEnt = (*ctx.wheel_ice_entrapment)[wi];
                    if (curEnt < targetWheelEnt) {
                        (*ctx.wheel_ice_entrapment)[wi] = std::min(targetWheelEnt, curEnt + rampRate * dt);
                    } else {
                        (*ctx.wheel_ice_entrapment)[wi] = std::max(targetWheelEnt, curEnt - 2.20f * dt);
                    }

                    const float wheelRimSpeed = std::abs(wheels[wi]->GetAngularVelocity()) * (*ctx.wheel_radii)[wi];
                    const bool wheelSettled = !vehicleMoving && (wheelRimSpeed < 0.85f);
                    if (hM >= 0.020f && wheelSettled && (*ctx.wheel_ice_entrapment)[wi] >= 0.45f) {
                        (*ctx.wheel_frozen)[wi] = true;
                        if (!wasFrozenW) {
                            (*ctx.wheel_locked_angle_rad)[wi] = wheels[wi]->GetRotationAngle();
                        }
                    } else {
                        (*ctx.wheel_frozen)[wi] = false;
                    }
                    activeMaxThickM = std::max(activeMaxThickM, hM);
                }
            } else {
                (*ctx.wheel_frozen)[wi] = false;
                (*ctx.wheel_ice_entrapment)[wi] = std::max(0.0f, (*ctx.wheel_ice_entrapment)[wi] - 3.0f * dt);
            }
        }

        const bool anyWheelFrozen = (*ctx.wheel_frozen)[0] || (*ctx.wheel_frozen)[1] ||
            (*ctx.wheel_frozen)[2] || (*ctx.wheel_frozen)[3];
        if (!anyWheelFrozen && (*ctx.chassis_submerged) && centerSubmergedThickM > 0.015f) {
            const float hCm = centerSubmergedThickM * 100.0f;
            const float chassisBreakForceN = 180.0f * hCm * hCm;
            if (availableShearForceN > chassisBreakForceN) {
                if (ctx.ice_system->fractureDisc(
                        cx, cz, 1.35f, fwd.GetX(), fwd.GetZ(), groundSpeed, 1.0e9f)) {
                    (*ctx.has_pending_ice_break) = true;
                    (*ctx.pending_ice_break_xz) = {cx, cz};
                }
                activeMaxThickM = 0.0f;
                brokeAnyIceThisStep = true;
            }
        }

        float targetGlobalEnt = 0.0f;
        if (anySubmerged && activeMaxThickM > 0.005f) {
            const float rawGlobalEnt = std::clamp((activeMaxThickM - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
            targetGlobalEnt = vehicleMoving
                ? (rawGlobalEnt * std::clamp(1.0f - (groundSpeed - kFreezeLockMaxSpeedMps) / 3.2f, 0.25f, 1.0f))
                : rawGlobalEnt;
        }
        const float globalRampRate = vehicleMoving ? 0.85f : 1.50f;
        if ((*ctx.ice_entrapment) < targetGlobalEnt) {
            (*ctx.ice_entrapment) = std::min(targetGlobalEnt, (*ctx.ice_entrapment) + globalRampRate * dt);
        } else {
            (*ctx.ice_entrapment) = std::max(targetGlobalEnt, (*ctx.ice_entrapment) - 2.50f * dt);
        }

        // Apply progressive hydrodynamic + slush plowing drag while moving through freezing ice
        if (anySubmerged && (*ctx.ice_entrapment) > 0.01f && groundSpeed > 0.05f) {
            const float entNow = (*ctx.ice_entrapment);
            const float slushLinCoeff = 1100.0f + 4800.0f * entNow;
            const float slushQuadCoeff = 350.0f + 1100.0f * entNow;
            const float rawDragMag = slushLinCoeff * groundSpeed + slushQuadCoeff * groundSpeed * groundSpeed;
            const float maxStepDrag = (0.35f * ctx.chassis_mass_kg * groundSpeed) / dt;
            const float dragMag = std::min(rawDragMag, maxStepDrag);
            const JPH::Vec3 horizDir(chassisVel.GetX() / groundSpeed, 0.0f, chassisVel.GetZ() / groundSpeed);
            bodyInterface.AddForce(
                ctx.chassis_body_id,
                horizDir * (-dragMag),
                rootPos,
                JPH::EActivation::DontActivate
            );
        }

        const bool isFrontLocked = (*ctx.wheel_frozen)[0] || (*ctx.wheel_frozen)[1];
        if (!wasFrontLocked && isFrontLocked && wheels.size() >= 2) {
            (*ctx.wheel_locked_steer_rad)[0] = wheels[0]->GetSteerAngle();
            (*ctx.wheel_locked_steer_rad)[1] = wheels[1]->GetSteerAngle();
        }
        for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
            if (wi < 2 && isFrontLocked) {
                wheels[wi]->SetSteerAngle((*ctx.wheel_locked_steer_rad)[wi]);
            }
            if ((*ctx.wheel_frozen)[wi]) {
                wheels[wi]->SetAngularVelocity(0.0f);
                wheels[wi]->SetRotationAngle((*ctx.wheel_locked_angle_rad)[wi]);
            }
        }
        if ((*ctx.ice_entrapment) >= 0.99f) {
            // Hard-lock horizontal chassis motion and yaw for both wheeled and tracked vehicles
            // when fully frozen in ice (100%); thawing above 0 C or scene reset releases it.
            const JPH::Vec3 curLin = bodyInterface.GetLinearVelocity(ctx.chassis_body_id);
            bodyInterface.SetLinearVelocity(ctx.chassis_body_id, JPH::Vec3(0.0f, curLin.GetY(), 0.0f));
            const JPH::Vec3 curAng = bodyInterface.GetAngularVelocity(ctx.chassis_body_id);
            bodyInterface.SetAngularVelocity(ctx.chassis_body_id, JPH::Vec3(curAng.GetX(), 0.0f, curAng.GetZ()));
            if (ctx.is_tracked && ctx.vehicle_constraint) {
                if (auto* tv = static_cast<JPH::TrackedVehicleController*>(
                        ctx.vehicle_constraint->GetController())) {
                    tv->GetTracks()[0].mAngularVelocity = 0.0f;
                    tv->GetTracks()[1].mAngularVelocity = 0.0f;
                }
            }
        }

        if (brokeAnyIceThisStep || (*ctx.ice_entrapment) > 0.01f || wasEntrapped ||
            anyWheelFrozen || wasAnyFrozen) {
            bodyInterface.ActivateBody(ctx.chassis_body_id);
        }
    } else {
        (*ctx.wheel_frozen).fill(false);
        (*ctx.wheel_ice_entrapment).fill(0.0f);
    }
}

void updateSnowPlowAndBellyDrag(const SnowPlowContext& ctx, float dt) {
    if (!ctx.physics_system || !ctx.chassis_config || !ctx.initial_vehicle_config ||
        !ctx.wheel_radii || !ctx.wheel_snow_depth_m || !ctx.wheel_belly_unload ||
        !ctx.snow_actively_plowing || !ctx.snow_reverse_plowing ||
        !ctx.snow_underbody_stuck || !ctx.snow_bumper_pile_m3 ||
        !ctx.snow_bumper_cutting_m || !ctx.snow_spray_speed_mps ||
        !ctx.snow_corner_left_world || !ctx.snow_corner_right_world ||
        !ctx.snow_spray_dir_left_xz || !ctx.snow_spray_dir_right_xz ||
        !ctx.tracked_plow_drag_smooth_n || !ctx.last_force_budget) {
        return;
    }
    // Bumper snow plowing, underbody high-centering drag, and passability limits (no vertical levitation!)
    if (ctx.snow_system && ctx.vehicle_constraint && !ctx.chassis_body_id.IsInvalid()) {
        JPH::BodyInterface& bodyInterface = ctx.physics_system->GetBodyInterface();
        JPH::RVec3 rootPos = JPH::RVec3::sZero();
        JPH::Quat rootRot = JPH::Quat::sIdentity();
        bodyInterface.GetPositionAndRotation(ctx.chassis_body_id, rootPos, rootRot);
        rootRot = rootRot.Normalized();
        const JPH::Vec3 chassisVel = bodyInterface.GetLinearVelocity(ctx.chassis_body_id);
        const JPH::Vec3 chassisAngVel = bodyInterface.GetAngularVelocity(ctx.chassis_body_id);
        const float yawRate = chassisAngVel.GetY();
        const float groundSpeed = std::hypot(chassisVel.GetX(), chassisVel.GetZ());

        const JPH::Vec3 fwdVec = rootRot * JPH::Vec3(0.0f, 0.0f, -1.0f);
        float fwdLen = std::hypot(fwdVec.GetX(), fwdVec.GetZ());
        const float fwdX = (fwdLen > 1.0e-4f) ? (fwdVec.GetX() / fwdLen) : 0.0f;
        const float fwdZ = (fwdLen > 1.0e-4f) ? (fwdVec.GetZ() / fwdLen) : -1.0f;
        const float rightX = -fwdZ;
        const float rightZ = fwdX;

        const float signedFwdSpeed = chassisVel.GetX() * fwdX + chassisVel.GetZ() * fwdZ;
        const bool reverseMode = (signedFwdSpeed < -0.05f);
        const bool hasRearArticulated = ctx.is_articulated && !ctx.rear_chassis_body_id.IsInvalid();
        JPH::RVec3 rearPos = rootPos;
        JPH::Quat rearRot = rootRot;
        float rfX = fwdX;
        float rfZ = fwdZ;
        float plowSpeedMps = groundSpeed;
        if (hasRearArticulated) {
            bodyInterface.GetPositionAndRotation(ctx.rear_chassis_body_id, rearPos, rearRot);
            rearRot = rearRot.Normalized();
            const JPH::Vec3 rFwd = rearRot * JPH::Vec3(0.0f, 0.0f, -1.0f);
            const float rfLen = std::hypot(rFwd.GetX(), rFwd.GetZ());
            if (rfLen > 1.0e-4f) {
                rfX = rFwd.GetX() / rfLen;
                rfZ = rFwd.GetZ() / rfLen;
            }
            if (reverseMode) {
                const JPH::Vec3 rearVel = bodyInterface.GetLinearVelocity(ctx.rear_chassis_body_id);
                plowSpeedMps = std::hypot(rearVel.GetX(), rearVel.GetZ());
            }
        }

        // On articulated vehicles (K-700), reversing plows with the actual articulated rear frame
        // rather than projecting the front body backward (which swings >2 m sideways at ±35° steer).
        const bool useRearBodyForPlow = hasRearArticulated && reverseMode;
        const float travelDirX = reverseMode ? (useRearBodyForPlow ? -rfX : -fwdX) : fwdX;
        const float travelDirZ = reverseMode ? (useRearBodyForPlow ? -rfZ : -fwdZ) : fwdZ;
        const float activeRightX = useRearBodyForPlow ? -rfZ : rightX;
        const float activeRightZ = useRearBodyForPlow ? rfX : rightZ;

        const auto& cfg = (*ctx.chassis_config);
        const float activeZLocal = reverseMode ? cfg.rear_bumper_z_offset_m : -cfg.front_bumper_z_offset_m;
        const float activeBumperBottom = reverseMode ? cfg.rear_bumper_bottom_y : cfg.front_bumper_bottom_y;
        float activeHalfWidth = (reverseMode && cfg.rear_bumper_half_width_m > 0.0f)
            ? cfg.rear_bumper_half_width_m
            : cfg.bumper_half_width_m;
        if (useRearBodyForPlow && (*ctx.initial_vehicle_config).has_value()) {
            // Keep K-700 reverse plow width aligned between rear tires (matching forward quality)
            // instead of carving a 2.48 m+ wide flat-bottomed basin.
            const float rearInnerTrackHalfW = std::max(
                0.70f,
                std::abs((*ctx.initial_vehicle_config)->wheels[2].attachment_position[0]) -
                    (*ctx.initial_vehicle_config)->wheels[2].width * 0.12f
            );
            activeHalfWidth = std::min(activeHalfWidth, std::max(cfg.bumper_half_width_m, rearInnerTrackHalfW));
        }
        const JPH::RVec3 activeBumperWorld = useRearBodyForPlow
            ? (rearPos + JPH::RVec3(rearRot * JPH::Vec3(0.0f, activeBumperBottom, activeZLocal)))
            : (rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, activeBumperBottom, activeZLocal)));
        const float bx = static_cast<float>(activeBumperWorld.GetX());
        const float bz = static_cast<float>(activeBumperWorld.GetZ());

        const float wheelScale = std::clamp((*ctx.wheel_radii)[0] / 0.389f, 0.7f, 2.5f);
        const float massRatio = std::clamp(ctx.chassis_mass_kg / 1900.0f, 0.5f, 8.0f);
        const float maxPassCutM = ctx.is_tracked ? 2.0f : (0.30f * wheelScale);
        const float leadingProbeXPre = bx + travelDirX * 0.35f;
        const float leadingProbeZPre = bz + travelDirZ * 0.35f;
        const auto leadingPre = ctx.snow_system->sampleAt(leadingProbeXPre, leadingProbeZPre, ctx.ice_system);
        const float preWallAboveBumperM = leadingPre.on_open_water
            ? 0.0f
            : std::max(0.0f, leadingPre.effective_depth_m - activeBumperBottom);
        const bool wheeledStalledAtWall = !ctx.is_tracked && massRatio < 2.0f &&
            (*ctx.snow_underbody_stuck) &&
            groundSpeed < 0.25f &&
            preWallAboveBumperM > (0.45f * wheelScale);

        offroad::world::BumperPlowResult plowRes{};
        offroad::world::BumperPlowResult pivotRes{};
        const float hullHalfW = cfg.half_extents[0];
        const float hullHalfL = cfg.half_extents[2];
        const float pivotCornerSpeed = std::abs(yawRate) * std::hypot(hullHalfW, hullHalfL);
        const bool isTrackedPivot = ctx.is_tracked && groundSpeed < 0.80f && std::abs(yawRate) > 0.15f;
        if (ctx.snow_system->depthMeters() > 0.004f) {
            if (isTrackedPivot) {
                pivotRes = ctx.snow_system->sweepPivotHullSnow(
                    static_cast<float>(rootPos.GetX()),
                    static_cast<float>(rootPos.GetZ()),
                    fwdX,
                    fwdZ,
                    hullHalfW,
                    hullHalfL,
                    cfg.underbody_clearance_m,
                    chassisVel.GetX(),
                    chassisVel.GetZ(),
                    yawRate,
                    dt
                );
                plowRes = pivotRes;
            } else if (!wheeledStalledAtWall) {
                // For tracked vehicles (MT-LB: outer track edge ±1.425 m, hull ±1.430 m), clear slightly
                // beyond the outer track/hull edge so side berms start cleanly outside the track strip.
                const float bumperPlowHalfW = ctx.is_tracked
                    ? std::max(activeHalfWidth, cfg.half_extents[0] + 0.22f)
                    : activeHalfWidth;
                plowRes = ctx.snow_system->pushSnowBumper(
                    bx,
                    bz,
                    travelDirX,
                    travelDirZ,
                    bumperPlowHalfW,
                    activeBumperBottom,
                    plowSpeedMps,
                    reverseMode,
                    dt,
                    maxPassCutM
                );
            } else {
                plowRes.pile_volume_m3 = (*ctx.snow_bumper_pile_m3);
                plowRes.cutting_depth_m = preWallAboveBumperM;
                plowRes.actively_plowing = true;
            }
        } else {
            ctx.snow_system->resetPlowState();
        }

        const float cx = static_cast<float>(rootPos.GetX());
        const float cz = static_cast<float>(rootPos.GetZ());
        const auto centerSnow = ctx.snow_system->sampleAt(cx, cz, ctx.ice_system);
        // Flatten the trailing center snow ridge between left/right tire tracks down to underbody
        // clearance AFTER sampling centerSnow so belly high-centering physics remain intact.
        // Keep the active hull footprint clear even when STUCK/BELLY at very low crawl speed so
        // uncarved snow never closes back over the vehicle as a flat lid.
        if (ctx.snow_system->depthMeters() > 0.004f && (ctx.is_tracked || (groundSpeed > 0.05f && !wheeledStalledAtWall))) {
            if (hasRearArticulated) {
                // Keep flattened underbody strip strictly between the wheel track centers (never wider than tires).
                const float bellyHalfW = std::max(
                    0.75f,
                    std::abs((*ctx.initial_vehicle_config)->wheels[0].attachment_position[0]) -
                        (*ctx.initial_vehicle_config)->wheels[0].width * 0.18f
                );
                // Use live wheel-ground clearance capped safely at underbody_clearance_m so the
                // flattened center strip always sits visibly beneath the axles, frame, and hitch.
                const float frontClearance = std::clamp(cfg.underbody_clearance_m, 0.25f, cfg.underbody_clearance_m);
                const JPH::RVec3 fCenter = rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, 0.0f, -1.55f));
                ctx.snow_system->flattenUnderbodySnow(
                    static_cast<float>(fCenter.GetX()),
                    static_cast<float>(fCenter.GetZ()),
                    fwdX,
                    fwdZ,
                    bellyHalfW,
                    1.75f,
                    frontClearance
                );
                // Sweep the central articulation hinge gap so no spike protrudes even at ±35 deg yaw
                ctx.snow_system->flattenUnderbodySnow(
                    static_cast<float>(rootPos.GetX()),
                    static_cast<float>(rootPos.GetZ()),
                    fwdX,
                    fwdZ,
                    bellyHalfW,
                    1.05f,
                    frontClearance
                );
                const JPH::RVec3 rCenter = rearPos + JPH::RVec3(rearRot * JPH::Vec3(0.0f, 0.0f, 1.55f));
                ctx.snow_system->flattenUnderbodySnow(
                    static_cast<float>(rCenter.GetX()),
                    static_cast<float>(rCenter.GetZ()),
                    rfX,
                    rfZ,
                    bellyHalfW,
                    1.75f,
                    frontClearance
                );
            } else if (ctx.is_tracked) {
                // Flat-bottomed full-hull trench spanning past both outer track edges (±1.425 m)
                // and slightly past bow/stern so no flat snow wall cuts across the hull in deep snow.
                const float trackedBellyHalfW = std::max(1.58f, cfg.half_extents[0] + 0.18f);
                const float trackedBellyHalfL = cfg.half_extents[2] * 1.04f;
                ctx.snow_system->flattenUnderbodySnow(
                    static_cast<float>(rootPos.GetX()),
                    static_cast<float>(rootPos.GetZ()),
                    fwdX,
                    fwdZ,
                    trackedBellyHalfW,
                    trackedBellyHalfL,
                    cfg.underbody_clearance_m,
                    true
                );
            } else {
                const float bellyHalfW = std::max(0.55f, cfg.bumper_half_width_m * 0.85f);
                const float trailZ = reverseMode ? -1.15f : 1.15f;
                const JPH::RVec3 tCenter = rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, 0.0f, trailZ));
                ctx.snow_system->flattenUnderbodySnow(
                    static_cast<float>(tCenter.GetX()),
                    static_cast<float>(tCenter.GetZ()),
                    fwdX,
                    fwdZ,
                    bellyHalfW,
                    0.85f,
                    cfg.underbody_clearance_m
                );
            }
        }
        const float snowWet = centerSnow.wetness;
        const float heavySnowCompBonus = 0.22f * std::max(0.0f, wheelScale - 1.0f);
        const float effBellyClearance = std::max(
            0.20f,
            cfg.underbody_clearance_m + 0.11f + heavySnowCompBonus - 0.14f * snowWet
        );

        // Compute belly snow load/drag from ambient/partially-cleared snow wall above underbody clearance
        // (do not let flattenUnderbodySnow zero out belly drag when plowing through >1 m virgin snow!).
        const float avgWheelSnow = 0.25f * (
            (*ctx.wheel_snow_depth_m)[0] + (*ctx.wheel_snow_depth_m)[1] +
            (*ctx.wheel_snow_depth_m)[2] + (*ctx.wheel_snow_depth_m)[3]
        );
        const float centerAmbientSnow = centerSnow.on_open_water
            ? 0.0f
            : (centerSnow.global_depth_m * std::clamp(1.0f - centerSnow.cleared_factor / 0.55f, 0.0f, 1.0f));
        const float underbellySnow = centerSnow.on_open_water
            ? 0.0f
            : std::max({centerSnow.effective_depth_m, centerAmbientSnow, avgWheelSnow});
        const float bellyExcess = std::max(0.0f, underbellySnow - effBellyClearance);
        const float scaledBellyExcess = bellyExcess * (1.0f + 1.45f * snowWet);
        const float bellyUnloadRamp = 0.16f * (1.0f + 0.65f * std::max(0.0f, wheelScale - 1.0f));
        const float maxBellyUnload = (massRatio > 2.0f) ? 0.74f : 0.92f;

        // High-centering traction unloading: above passability limit (~0.50 m dry for Defender, ~0.85+ m dry for K-700),
        // packed snow beneath the skidplate supports weight and reduces tire bite.
        const float bellyUnload = (ctx.snow_system->depthMeters() > 0.004f && !centerSnow.on_open_water)
            ? std::clamp((scaledBellyExcess - 0.08f) / bellyUnloadRamp, 0.0f, maxBellyUnload)
            : 0.0f;
        for (std::size_t wi = 0; wi < 4; ++wi) {
            const float wBellyEx = std::max(0.0f, (*ctx.wheel_snow_depth_m)[wi] - effBellyClearance) * (1.0f + 1.45f * snowWet);
            const float wUnload = std::clamp((wBellyEx - 0.08f) / bellyUnloadRamp, 0.0f, maxBellyUnload);
            (*ctx.wheel_belly_unload)[wi] = std::max(bellyUnload, wUnload);
        }

        const bool stuckNow = (bellyUnload >= 0.72f) ||
            (plowRes.pile_volume_m3 > (0.50f * std::sqrt(massRatio)) && groundSpeed < 0.25f &&
             std::abs(ctx.current_forward_input) > 0.20f);
        (*ctx.snow_actively_plowing) = plowRes.actively_plowing;
        (*ctx.snow_reverse_plowing) = reverseMode && plowRes.actively_plowing;
        (*ctx.snow_bumper_pile_m3) = plowRes.pile_volume_m3;
        (*ctx.snow_bumper_cutting_m) = plowRes.cutting_depth_m;
        (*ctx.snow_underbody_stuck) = stuckNow;
        (*ctx.snow_spray_speed_mps) = isTrackedPivot
            ? std::max(groundSpeed, pivotCornerSpeed * 0.65f)
            : groundSpeed;

        const float hw = activeHalfWidth;
        const float bumperY = static_cast<float>(activeBumperWorld.GetY()) + 0.10f;
        (*ctx.snow_corner_left_world) = {bx - activeRightX * hw, bumperY, bz - activeRightZ * hw};
        (*ctx.snow_corner_right_world) = {bx + activeRightX * hw, bumperY, bz + activeRightZ * hw};
        (*ctx.snow_spray_dir_left_xz) = {-activeRightX * 0.92f + travelDirX * 0.38f, 0.0f, -activeRightZ * 0.92f + travelDirZ * 0.38f};
        (*ctx.snow_spray_dir_right_xz) = {activeRightX * 0.92f + travelDirX * 0.38f, 0.0f, activeRightZ * 0.92f + travelDirZ * 0.38f};

        // Horizontal belly + bumper plow drag strictly when moving (for impassable light-wheeled walls,
        // keep full static wall resistance as v -> 0 and prevent forward creep).
        const bool deepWallStop = !ctx.is_tracked && massRatio < 2.0f && preWallAboveBumperM > (0.35f * wheelScale);
        if (!centerSnow.on_open_water && ctx.snow_system->depthMeters() > 0.004f &&
            (groundSpeed >= 0.05f || deepWallStop)) {
            const float speedRamp = deepWallStop
                ? 1.0f
                : std::clamp((groundSpeed - 0.05f) / 0.14f, 0.0f, 1.0f);
            const float dragMassScale = std::sqrt(massRatio);
            const float effectiveBellyExcess = deepWallStop
                ? std::max(scaledBellyExcess, std::max(0.0f, preWallAboveBumperM) * (1.0f + 1.45f * snowWet) * 0.55f)
                : scaledBellyExcess;
            const float bellyDragN = std::clamp(effectiveBellyExcess / 0.18f, 0.0f, 8.0f) * 3600.0f * dragMassScale;
            const float leadingProbeX = bx + travelDirX * 0.35f;
            const float leadingProbeZ = bz + travelDirZ * 0.35f;
            float leadingDepthM = 0.0f;
            bool leadingOpenWater = false;
            if (ctx.is_tracked) {
                float depthSum = 0.0f;
                for (float latFrac : {-0.75f, 0.0f, 0.75f}) {
                    const auto s = ctx.snow_system->sampleAt(
                        leadingProbeX + rightX * (hw * latFrac),
                        leadingProbeZ + rightZ * (hw * latFrac),
                        ctx.ice_system
                    );
                    if (s.on_open_water) {
                        leadingOpenWater = true;
                    } else {
                        depthSum += s.effective_depth_m;
                    }
                }
                leadingDepthM = depthSum / 3.0f;
            } else {
                const auto leadingSnow = ctx.snow_system->sampleAt(
                    leadingProbeX,
                    leadingProbeZ,
                    ctx.ice_system
                );
                leadingOpenWater = leadingSnow.on_open_water;
                leadingDepthM = leadingSnow.effective_depth_m;
            }
            // Use actual remaining snow height at the active leading edge (direction-independent):
            // full drag when entering untouched deep snow, near zero inside any cleared track.
            const float snowWallAboveBumperM = leadingOpenWater
                ? 0.0f
                : std::max(0.0f, leadingDepthM - activeBumperBottom);
            const float wallExcessM = (!ctx.is_tracked && massRatio < 2.0f)
                ? std::max(0.0f, snowWallAboveBumperM - 0.40f * wheelScale)
                : 0.0f;
            const float plowWallScale = 1.0f + snowWallAboveBumperM * 1.40f + wallExcessM * wallExcessM * 8.0f;
            const float rawPlowDragN = (
                plowRes.cutting_depth_m * (3400.0f + 3600.0f * snowWet) +
                plowRes.pile_volume_m3 * (4200.0f + 3800.0f * snowWet)) * dragMassScale * plowWallScale;
            float plowDragN = rawPlowDragN;
            if (ctx.is_tracked) {
                const float smoothAlpha = 1.0f - std::exp(-dt / 0.25f);
                (*ctx.tracked_plow_drag_smooth_n) += (rawPlowDragN - (*ctx.tracked_plow_drag_smooth_n)) * smoothAlpha;
                plowDragN = (*ctx.tracked_plow_drag_smooth_n);
            }
            const float rawDragN = (bellyDragN + plowDragN) * speedRamp;
            if (rawDragN > 1.0f) {
                const float reportedDragN = deepWallStop
                    ? rawDragN
                    : std::min(rawDragN, (0.65f * ctx.chassis_mass_kg * groundSpeed) / dt);
                const float totalRaw = bellyDragN + plowDragN;
                if (totalRaw > 1.0e-4f) {
                    ctx.last_force_budget->belly_drag_n += reportedDragN * (bellyDragN / totalRaw);
                    ctx.last_force_budget->plow_drag_n += reportedDragN * (plowDragN / totalRaw);
                }
                if (groundSpeed >= 0.002f) {
                    const float maxStepForceN = (deepWallStop ? 0.95f : 0.65f) * (ctx.chassis_mass_kg * groundSpeed) / dt;
                    const float clampedDragN = std::min(rawDragN, maxStepForceN);
                    const JPH::Vec3 horizDir(chassisVel.GetX() / groundSpeed, 0.0f, chassisVel.GetZ() / groundSpeed);
                    const float dragPosY = ctx.is_tracked
                        ? (static_cast<float>(rootPos.GetY()) + cfg.underbody_clearance_m * 0.65f)
                        : ((plowDragN > bellyDragN) ? bumperY : (static_cast<float>(rootPos.GetY()) + cfg.underbody_clearance_m));
                    const JPH::RVec3 forcePos = (plowDragN > bellyDragN)
                        ? JPH::RVec3(bx, dragPosY, bz)
                        : JPH::RVec3(cx, dragPosY, cz);
                    bodyInterface.AddForce(
                        ctx.chassis_body_id,
                        horizDir * (-clampedDragN),
                        forcePos,
                        JPH::EActivation::DontActivate
                    );
                }
            }
            // Hard wall hold when a light wheeled vehicle is already stalled against an impassable deep snow wall:
            // cancel velocity into the wall while keeping vertical suspension and reverse back-out free.
            if (wheeledStalledAtWall && std::abs(ctx.current_forward_input) > 0.05f) {
                const float vIntoWall = chassisVel.GetX() * travelDirX + chassisVel.GetZ() * travelDirZ;
                if (vIntoWall > 0.0f) {
                    bodyInterface.SetLinearVelocity(
                        ctx.chassis_body_id,
                        JPH::Vec3(
                            chassisVel.GetX() - travelDirX * vIntoWall,
                            chassisVel.GetY(),
                            chassisVel.GetZ() - travelDirZ * vIntoWall
                        )
                    );
                }
            }
        } else if (ctx.is_tracked) {
            (*ctx.tracked_plow_drag_smooth_n) = 0.0f;
        }
    } else {
        (*ctx.tracked_plow_drag_smooth_n) = 0.0f;
        (*ctx.wheel_belly_unload).fill(0.0f);
        (*ctx.snow_actively_plowing) = false;
        (*ctx.snow_reverse_plowing) = false;
        (*ctx.snow_underbody_stuck) = false;
        (*ctx.snow_bumper_pile_m3) = 0.0f;
        (*ctx.snow_bumper_cutting_m) = 0.0f;
        (*ctx.snow_spray_speed_mps) = 0.0f;
    }
}

void applyPostStepIceDamping(const PostStepIceDampingContext& ctx, float dt) {
    if (!ctx.physics_system || !ctx.wheel_frozen || !ctx.wheel_submerged ||
        !ctx.wheel_locked_steer_rad || !ctx.wheel_locked_angle_rad ||
        !ctx.wheel_base_max_steer_rad || !ctx.current_steering_input) {
        return;
    }
    const bool anyWheelFrozenPost = (*ctx.wheel_frozen)[0] || (*ctx.wheel_frozen)[1] ||
        (*ctx.wheel_frozen)[2] || (*ctx.wheel_frozen)[3];
    if ((ctx.ice_entrapment > 0.01f || anyWheelFrozenPost) && !ctx.chassis_body_id.IsInvalid()) {
        JPH::BodyInterface& bodyInterface = ctx.physics_system->GetBodyInterface();
        const float ent = ctx.ice_entrapment;
        const bool allWheelsFrozen = (*ctx.wheel_frozen)[0] && (*ctx.wheel_frozen)[1] &&
            (*ctx.wheel_frozen)[2] && (*ctx.wheel_frozen)[3];
        const JPH::Vec3 postVel = bodyInterface.GetLinearVelocity(ctx.chassis_body_id);
        const float postGroundSpeed = std::hypot(postVel.GetX(), postVel.GetZ());
        if ((ent >= 0.75f || allWheelsFrozen) && postGroundSpeed < 0.45f) {
            bodyInterface.SetLinearVelocity(ctx.chassis_body_id, JPH::Vec3::sZero());
            bodyInterface.SetAngularVelocity(ctx.chassis_body_id, JPH::Vec3::sZero());
        } else {
            const float dampRate = (postGroundSpeed >= 0.45f) ? (ent * 1.8f) : (ent * 12.0f);
            const float damp = std::exp(-dampRate * dt);
            bodyInterface.SetLinearVelocity(
                ctx.chassis_body_id,
                postVel * damp
            );
            bodyInterface.SetAngularVelocity(
                ctx.chassis_body_id,
                bodyInterface.GetAngularVelocity(ctx.chassis_body_id) * damp
            );
        }
        if (ctx.vehicle_constraint) {
            const auto& wheels = ctx.vehicle_constraint->GetWheels();
            const bool frontLocked = (*ctx.wheel_frozen)[0] || (*ctx.wheel_frozen)[1];
            const float wheelDamp = std::exp(-ent * 5.0f * dt);
            for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
                if (wi < 2 && frontLocked) {
                    wheels[wi]->SetSteerAngle((*ctx.wheel_locked_steer_rad)[wi]);
                }
                if ((*ctx.wheel_frozen)[wi]) {
                    wheels[wi]->SetAngularVelocity(0.0f);
                    wheels[wi]->SetRotationAngle((*ctx.wheel_locked_angle_rad)[wi]);
                } else if (ent > 0.01f && ((*ctx.wheel_submerged)[wi] || ent >= 0.50f)) {
                    wheels[wi]->SetAngularVelocity(wheels[wi]->GetAngularVelocity() * wheelDamp);
                }
            }
            if (frontLocked && (*ctx.wheel_base_max_steer_rad)[0] > 1.0e-4f) {
                const float avgLockedSteer = 0.5f * ((*ctx.wheel_locked_steer_rad)[0] + (*ctx.wheel_locked_steer_rad)[1]);
                (*ctx.current_steering_input) = std::clamp(
                    -avgLockedSteer / (*ctx.wheel_base_max_steer_rad)[0],
                    -1.0f,
                    1.0f
                );
            }
        }
    }
}

} // namespace offroad::physics
