#include "physics/WheelTerrainInteraction.hpp"

#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/TireTrackSystem.hpp"

#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace offroad::physics {

void updateWheelTerrainInteraction(const WheelTerrainInteractionContext& ctx, float dt) {
    if (!ctx.physics_system || !ctx.prev_wheel_lengths || !ctx.has_prev_wheel_lengths ||
        !ctx.last_wheel_forces || !ctx.wheel_radii || !ctx.wheel_base_attachment_y ||
        !ctx.wheel_base_damping_ratio || !ctx.wheel_sand_factor || !ctx.wheel_snow_depth_m ||
        !ctx.wheel_snow_compaction || !ctx.wheel_snow_wetness || !ctx.wheel_has_last_snow_carve ||
        !ctx.wheel_last_snow_carve_xz || !ctx.wheel_extra_sinkage_m || !ctx.wheel_own_sinkage_m ||
        !ctx.wheel_sinkage_m || !ctx.wheel_dig_rate_mps || !ctx.last_force_budget) {
        return;
    }
        const std::size_t wheelTotal = ctx.wheel_count;
        if (wheelTotal == 4) {
            const std::array<JPH::Wheel*, 4>& wheelPtrs = ctx.wheels;
            const auto& wheels = wheelPtrs;
            for (std::size_t i = 0; i < 4; ++i) {
                (*ctx.prev_wheel_lengths)[i] = wheels[i]->GetSuspensionLength();
            }
            (*ctx.has_prev_wheel_lengths) = true;

            if (!ctx.is_tracked && ctx.rolling_resistance_coeff > 0.0f && !ctx.chassis_body_id.IsInvalid()) {
                std::size_t contactCount = 0;
                for (std::size_t i = 0; i < 4; ++i) {
                    if (wheels[i]->HasContact() && (*ctx.last_wheel_forces)[i] > 0.0f) {
                        ++contactCount;
                    }
                }
                if (contactCount > 0) {
                    JPH::BodyInterface& bodyInterface = ctx.physics_system->GetBodyInterface();
                    const float maxWheelImpulsePerContact =
                        ctx.chassis_mass_kg / static_cast<float>(contactCount);
                    for (std::size_t i = 0; i < 4; ++i) {
                        const JPH::Wheel* w = wheels[i];
                        const auto* wv = static_cast<const JPH::WheelWV*>(w);
                        const float normalForceN = (*ctx.last_wheel_forces)[i];
                        // Slow exponential filter (tau = 0.28 s) prevents support-height changes from exciting suspension bounce
                        const float sinkSmoothAlpha = 1.0f - std::exp(-dt / 0.28f);
                        if (!w->HasContact()) {
                            (*ctx.wheel_sand_factor)[i] = 0.0f;
                            (*ctx.wheel_snow_depth_m)[i] = 0.0f;
                            (*ctx.wheel_snow_compaction)[i] = 0.0f;
                            (*ctx.wheel_snow_wetness)[i] = 0.0f;
                            (*ctx.wheel_has_last_snow_carve)[i] = false;
                            (*ctx.wheel_dig_rate_mps)[i] = 0.0f;
                            (*ctx.wheel_extra_sinkage_m)[i] = std::max(0.0f, (*ctx.wheel_extra_sinkage_m)[i] - 0.25f * dt);
                            (*ctx.wheel_own_sinkage_m)[i] = std::max(0.0f, (*ctx.wheel_own_sinkage_m)[i] - 0.25f * dt);
                            (*ctx.wheel_sinkage_m)[i] += ((*ctx.wheel_own_sinkage_m)[i] - (*ctx.wheel_sinkage_m)[i]) * sinkSmoothAlpha;
                            auto* wsMut = const_cast<JPH::WheelSettings*>(w->GetSettings());
                            wsMut->mPosition.SetY((*ctx.wheel_base_attachment_y)[i] + (*ctx.wheel_sinkage_m)[i]);
                            wsMut->mSuspensionSpring.mDamping = (*ctx.wheel_base_damping_ratio)[i];
                            continue;
                        }
                        const JPH::RVec3 cp = w->GetContactPosition();
                        const float cpX = static_cast<float>(cp.GetX());
                        const float cpZ = static_cast<float>(cp.GetZ());
                        const float sandFactor = offroad::world::getSandFactor(cpX, cpZ);
                        (*ctx.wheel_sand_factor)[i] = sandFactor;

                        offroad::world::SnowSample snowSample{};
                        if (ctx.snow_system) {
                            snowSample = ctx.snow_system->sampleAt(cpX, cpZ, ctx.ice_system);
                        }
                        // Preserve ambient depth strictly on untouched cells; drop cleanly to actual
                        // remaining effective_depth_m once a cell is substantially cleared (>= 0.55).
                        const float untouchedWheel = snowSample.on_open_water
                            ? 0.0f
                            : std::clamp(1.0f - snowSample.cleared_factor / 0.55f, 0.0f, 1.0f);
                        const float ambientSnowAtWheel = snowSample.global_depth_m * untouchedWheel;
                        (*ctx.wheel_snow_depth_m)[i] = std::max(snowSample.effective_depth_m, ambientSnowAtWheel);
                        (*ctx.wheel_snow_compaction)[i] = snowSample.compacted_ratio;
                        (*ctx.wheel_snow_wetness)[i] = snowSample.wetness;

                        const JPH::Vec3 longDir = w->GetContactLongitudinal();
                        const JPH::Vec3 ptVel = bodyInterface.GetPointVelocity(ctx.chassis_body_id, cp);
                        const float vLong = ptVel.Dot(longDir);
                        const float absVLong = std::abs(vLong);
                        const float groundSpeed = std::hypot(ptVel.GetX(), ptVel.GetZ());

                        // Average rut depth across tire contact patch (center + front/rear edges) to avoid cell-edge jitter
                        float existingRutDepth = 0.0f;
                        if (ctx.tire_track_system) {
                            const float patchHalfLen = 0.18f;
                            const float lx = longDir.GetX() * patchHalfLen;
                            const float lz = longDir.GetZ() * patchHalfLen;
                            const float dC = ctx.tire_track_system->sampleRutDepth(cpX, cpZ);
                            const float dF = ctx.tire_track_system->sampleRutDepth(cpX + lx, cpZ + lz);
                            const float dB = ctx.tire_track_system->sampleRutDepth(cpX - lx, cpZ - lz);
                            existingRutDepth = dC * 0.50f + (dF + dB) * 0.25f;
                        }

                        const float wheelWidth = std::max(0.20f, w->GetSettings()->mWidth);
                        const float flotationScale = std::clamp(0.26f / wheelWidth, 0.45f, 1.0f);
                        const float maxSandSink = 0.32f * flotationScale;
                        const float maxExtraSandSink = std::max(0.05f, maxSandSink - 0.03f);
                        if (sandFactor > 0.25f) {
                            const float baseSink = 0.03f * sandFactor * (0.50f + 0.50f * flotationScale);
                            const float slip = std::isfinite(wv->mLongitudinalSlip) ? std::abs(wv->mLongitudinalSlip) : 0.0f;
                            const float rimSpeed = std::abs(w->GetAngularVelocity()) * (*ctx.wheel_radii)[i];
                            const float spinExcess = std::max(0.0f, rimSpeed - groundSpeed);
                            if (groundSpeed < 1.5f && (slip > 0.35f || spinExcess > 1.2f) && rimSpeed > 0.6f) {
                                // Spinning in place digs progressively down to maxSandSink (scaled by tire flotation area)
                                const float speedAtten = 1.0f - (groundSpeed / 1.5f) * 0.40f;
                                const float digRate = (0.075f + 0.028f * std::min(spinExcess, 6.0f)) *
                                    sandFactor * speedAtten * (flotationScale * flotationScale);
                                (*ctx.wheel_extra_sinkage_m)[i] = std::min(maxExtraSandSink, (*ctx.wheel_extra_sinkage_m)[i] + digRate * dt);
                                (*ctx.wheel_dig_rate_mps)[i] = digRate;
                            } else if (groundSpeed >= 0.25f && slip <= 0.35f) {
                                // Climbing out of the dug rut proportionally to actual horizontal distance traveled
                                const float recover = (groundSpeed * dt) * 0.18f;
                                (*ctx.wheel_extra_sinkage_m)[i] = std::max(0.0f, (*ctx.wheel_extra_sinkage_m)[i] - recover);
                                (*ctx.wheel_dig_rate_mps)[i] = 0.0f;
                            } else {
                                (*ctx.wheel_dig_rate_mps)[i] = 0.0f;
                            }
                            (*ctx.wheel_own_sinkage_m)[i] = std::min(maxSandSink, baseSink + (*ctx.wheel_extra_sinkage_m)[i]);
                        } else {
                            (*ctx.wheel_dig_rate_mps)[i] = 0.0f;
                            (*ctx.wheel_extra_sinkage_m)[i] = std::max(0.0f, (*ctx.wheel_extra_sinkage_m)[i] - 0.25f * dt);
                            (*ctx.wheel_own_sinkage_m)[i] = std::max(0.0f, (*ctx.wheel_own_sinkage_m)[i] - 0.25f * dt);
                        }
                        // Smoothly filter effective support drop (tau = 0.28 s) for sand/dirt ruts (tires sit physically on ground inside raised visual snow)
                        const float targetEffectiveSinkage = std::min(
                            maxSandSink,
                            std::max((*ctx.wheel_own_sinkage_m)[i], existingRutDepth)
                        );
                        (*ctx.wheel_sinkage_m)[i] += (targetEffectiveSinkage - (*ctx.wheel_sinkage_m)[i]) * sinkSmoothAlpha;
                        // Shift Jolt suspension attachment up by wheel_sinkage_m and boost damping in sand
                        {
                            auto* wsMut = const_cast<JPH::WheelSettings*>(w->GetSettings());
                            wsMut->mPosition.SetY((*ctx.wheel_base_attachment_y)[i] + (*ctx.wheel_sinkage_m)[i]);
                            wsMut->mSuspensionSpring.mDamping = (*ctx.wheel_base_damping_ratio)[i] + 0.37f * sandFactor;
                        }

                        if (normalForceN <= 0.0f) {
                            continue;
                        }

                        // Compacted existing ruts have lower rolling resistance than plowing fresh loose sand
                        const bool activelyDigging = (*ctx.wheel_dig_rate_mps)[i] > 0.005f;
                        const float rutCompactionRelief = (!activelyDigging && existingRutDepth > 0.02f)
                            ? (std::clamp(existingRutDepth / 0.12f, 0.0f, 1.0f) * 0.45f)
                            : 0.0f;
                        const float sandDragScale = flotationScale * flotationScale;
                        const float sandDrag = sandFactor * sandDragScale * (
                            0.07f * (1.0f - rutCompactionRelief) +
                            0.65f * ((*ctx.wheel_sinkage_m)[i] / std::max(0.10f, maxSandSink))
                        );
                        // Deep snow plowing resistance scales with loose un-cleared snow depth relative to wheel radius & wetness
                        const float wheelSnowScale = std::max(0.28f, 0.72f * (*ctx.wheel_radii)[i]);
                        const float snowDepthNorm = std::clamp(snowSample.effective_depth_m / wheelSnowScale, 0.0f, 1.8f);
                        const float snowDrag = snowDepthNorm * (0.09f + 0.16f * snowSample.wetness);

                        // Smooth sand & snow rolling/plowing resistance purely opposing actual wheel angular velocity,
                        // zeroed cleanly when stationary (< 0.05 m/s / rad/s) to prevent static vertical jitter.
                        const float wheelOmega = w->GetAngularVelocity();
                        const float absWheelOmega = std::abs(wheelOmega);
                        const float omegaRamp = std::clamp(absWheelOmega / 4.0f, 0.0f, 1.0f);
                        const float snowMovingWeight = (absWheelOmega > 0.05f || groundSpeed > 0.05f) ? 1.0f : 0.0f;
                        const float combinedWheelDrag = sandDrag + snowDrag * snowMovingWeight;
                        if (combinedWheelDrag > 0.0f && absWheelOmega > 0.05f) {
                            const float wheelInertia = std::max(wv->GetSettings()->mInertia, 0.5f);
                            float resistTorque = combinedWheelDrag * normalForceN * (*ctx.wheel_radii)[i] * omegaRamp;
                            const float maxNoStopTorque = (0.35f * absWheelOmega * wheelInertia) / dt;
                            resistTorque = std::min(resistTorque, maxNoStopTorque);
                            const float omegaSign = (wheelOmega > 0.0f) ? 1.0f : -1.0f;
                            const_cast<JPH::WheelWV*>(wv)->ApplyTorque(-omegaSign * resistTorque, dt);
                        }

                        const bool lightWheeledStalled = !ctx.is_tracked &&
                            ctx.chassis_mass_kg < 3800.0f &&
                            ctx.snow_underbody_stuck &&
                            groundSpeed < 0.12f;
                        if (ctx.snow_system && snowSample.global_depth_m > 0.004f &&
                            !snowSample.on_open_water &&
                            (groundSpeed > 0.12f || (!lightWheeledStalled && absWheelOmega > 0.80f))) {
                            const bool hasPrev = (*ctx.wheel_has_last_snow_carve)[i];
                            const float dxCarve = cpX - (*ctx.wheel_last_snow_carve_xz)[i][0];
                            const float dzCarve = cpZ - (*ctx.wheel_last_snow_carve_xz)[i][1];
                            const float distSq = dxCarve * dxCarve + dzCarve * dzCarve;
                            if (!hasPrev || distSq >= (0.05f * 0.05f) ||
                                (!lightWheeledStalled && absWheelOmega > 1.5f && snowSample.cleared_factor < 0.70f)) {
                                if (hasPrev) {
                                    ctx.snow_system->carveWheelRutSegment(
                                        (*ctx.wheel_last_snow_carve_xz)[i][0],
                                        (*ctx.wheel_last_snow_carve_xz)[i][1],
                                        cpX,
                                        cpZ,
                                        (*ctx.wheel_radii)[i],
                                        w->GetSettings()->mWidth,
                                        normalForceN / 9.81f
                                    );
                                } else {
                                    ctx.snow_system->carveWheelRut(
                                        cpX,
                                        cpZ,
                                        (*ctx.wheel_radii)[i],
                                        w->GetSettings()->mWidth,
                                        normalForceN / 9.81f
                                    );
                                }
                                (*ctx.wheel_last_snow_carve_xz)[i] = {cpX, cpZ};
                                (*ctx.wheel_has_last_snow_carve)[i] = true;
                            }
                        }

                        if (absVLong <= 1e-4f) {
                            continue;
                        }
                        const float speedRatio = std::clamp(
                            absVLong / ctx.rolling_resistance_blend_speed_mps,
                            0.0f,
                            1.0f
                        );

                        // Lateral rut-wall guiding force: strictly 0.0 N when stationary (groundSpeed <= 0.35 m/s)
                        if (existingRutDepth > 0.03f && ctx.tire_track_system && groundSpeed > 0.35f) {
                            const auto gradXZ = ctx.tire_track_system->sampleRutGradientXZ(cpX, cpZ);
                            const JPH::Vec3 latDir = w->GetContactLateral().NormalizedOr(JPH::Vec3(1.0f, 0.0f, 0.0f));
                            const float latGrad = gradXZ[0] * latDir.GetX() + gradXZ[1] * latDir.GetZ();
                            const float steerEscape = 1.0f - 0.78f * std::abs(ctx.current_steering_input);
                            const float rutDepthWeight = std::clamp((existingRutDepth - 0.03f) / 0.12f, 0.0f, 1.0f);
                            const float moveScale = std::clamp(groundSpeed / 1.5f, 0.0f, 1.0f);
                            const float guideForceMag = std::clamp(latGrad * 2400.0f, -1350.0f, 1350.0f) *
                                rutDepthWeight * steerEscape * moveScale;
                            if (std::abs(guideForceMag) > 1.0f) {
                                ctx.last_force_budget->rut_wall_drag_n += std::abs(guideForceMag);
                                bodyInterface.AddForce(
                                    ctx.chassis_body_id,
                                    latDir * guideForceMag,
                                    cp,
                                    JPH::EActivation::DontActivate
                                );
                            }
                        }

                        // Base chassis rolling resistance + gentle moving-chassis sand/snow plowing drag (smoothly zeroed near rest)
                        const float sandChassisMoveScale = std::clamp(absVLong / 0.8f, 0.0f, 1.0f) * omegaRamp;
                        const float snowChassisMoveScale = (absVLong > 0.05f)
                            ? std::clamp((absVLong - 0.05f) / 0.5f, 0.0f, 1.0f)
                            : 0.0f;
                        float rrForceMag = (ctx.rolling_resistance_coeff * speedRatio +
                                            0.35f * sandDrag * sandChassisMoveScale +
                                            0.48f * snowDrag * snowChassisMoveScale) * normalForceN;
                        const float maxAntiReversalForce = (0.45f * maxWheelImpulsePerContact * absVLong) / dt;
                        rrForceMag = std::min(rrForceMag, maxAntiReversalForce);
                        if (sandFactor > 0.01f) {
                            ctx.last_force_budget->sand_rolling_drag_n += rrForceMag;
                        }
                        const JPH::Vec3 rrForce = longDir * (vLong > 0.0f ? -rrForceMag : rrForceMag);
                        bodyInterface.AddForce(
                            ctx.chassis_body_id,
                            rrForce,
                            cp,
                            JPH::EActivation::DontActivate
                        );
                    }
                }
            }
        }
}

void updateTireTracksAndPivotFill(
    const TireTrackUpdateContext& ctx,
    const std::array<offroad::world::WheelContactSample, 4>& wheelSamples
) {
    if (!ctx.physics_system || !ctx.initial_vehicle_config || !ctx.track_ratio ||
        !ctx.track_wheel_forces || !ctx.tracked_strip_has_anchor ||
        !ctx.tracked_strip_anchor_pos || !ctx.tracked_strip_anchor_lat) {
        return;
    }
    if (ctx.tire_track_system) {
        // Always run the original TireTrackSystem::update() path for all vehicles so MT-LB
        // keeps identical crisp straight-line transverse grouser marks.
        ctx.tire_track_system->update(wheelSamples);

        // Only fill interior track stations (1..7) when MT-LB is genuinely pivoting in place.
        if (ctx.is_tracked && ctx.vehicle_constraint && ctx.vehicle_constraint->GetWheels().size() >= 12) {
            const auto& tvWheels = ctx.vehicle_constraint->GetWheels();
            const std::uint8_t profId = (*ctx.initial_vehicle_config).has_value()
                ? (*ctx.initial_vehicle_config)->tread_profile_id
                : 2u;
            const float trackWidthM = std::max(0.18f, ctx.track_width_m);
            const JPH::BodyInterface& bi = ctx.physics_system->GetBodyInterface();
            const JPH::Vec3 cVel = bi.GetLinearVelocity(ctx.chassis_body_id);
            const float chassisHorizSpeed = std::hypot(cVel.GetX(), cVel.GetZ());
            const float absYawRate = std::abs(bi.GetAngularVelocity(ctx.chassis_body_id).GetY());
            const bool oppositeTracks = ((*ctx.track_ratio)[0] * (*ctx.track_ratio)[1]) < -0.1f;
            const bool allowPivotFill = oppositeTracks || (absYawRate > 0.18f && chassisHorizSpeed < 1.2f);

            for (std::size_t side = 0; side < 2; ++side) {
                const JPH::Wheel* wFront = tvWheels[side * 6];
                const JPH::Wheel* wRear = tvWheels[side * 6 + 5];
                if (!wFront->HasContact() || !wRear->HasContact()) {
                    for (std::size_t st = 0; st < TireTrackUpdateContext::kTrackedStripSamplesPerSide; ++st) {
                        (*ctx.tracked_strip_has_anchor)[side * TireTrackUpdateContext::kTrackedStripSamplesPerSide + st] = false;
                    }
                    continue;
                }
                const JPH::RVec3 pFront = wFront->GetContactPosition();
                const JPH::RVec3 pRear = wRear->GetContactPosition();
                const JPH::Vec3 cn = wFront->GetContactNormal();
                const JPH::Vec3 clat = wFront->GetContactLateral().NormalizedOr(JPH::Vec3(1.0f, 0.0f, 0.0f));
                float loadSum = 0.0f;
                for (std::size_t k = 0; k < 6; ++k) {
                    if (tvWheels[side * 6 + k]->HasContact()) {
                        loadSum += (*ctx.track_wheel_forces)[side * 6 + k];
                    }
                }
                const float baseComp = std::clamp(0.55f + 0.35f * ((loadSum / 6.0f) / 10000.0f), 0.55f, 0.95f);

                for (std::size_t st = 1; st + 1 < TireTrackUpdateContext::kTrackedStripSamplesPerSide; ++st) {
                    const std::size_t slot = side * TireTrackUpdateContext::kTrackedStripSamplesPerSide + st;
                    const float frac = static_cast<float>(st) / static_cast<float>(TireTrackUpdateContext::kTrackedStripSamplesPerSide - 1);
                    const JPH::RVec3 curP = pFront + (pRear - pFront) * frac;
                    const std::array<float, 3> curPos{
                        static_cast<float>(curP.GetX()),
                        static_cast<float>(curP.GetY()),
                        static_cast<float>(curP.GetZ())
                    };
                    const std::array<float, 3> curLat{clat.GetX(), clat.GetY(), clat.GetZ()};
                    if (!(*ctx.tracked_strip_has_anchor)[slot] || !allowPivotFill) {
                        (*ctx.tracked_strip_has_anchor)[slot] = true;
                        (*ctx.tracked_strip_anchor_pos)[slot] = curPos;
                        (*ctx.tracked_strip_anchor_lat)[slot] = curLat;
                        continue;
                    }
                    const auto& ancPos = (*ctx.tracked_strip_anchor_pos)[slot];
                    const float dx = curPos[0] - ancPos[0];
                    const float dy = curPos[1] - ancPos[1];
                    const float dz = curPos[2] - ancPos[2];
                    if (std::sqrt(dx * dx + dy * dy + dz * dz) < 0.08f) {
                        continue;
                    }

                    offroad::world::TireTrackSegment seg{};
                    seg.start_pos = ancPos;
                    seg.end_pos = curPos;
                    seg.start_lateral = (*ctx.tracked_strip_anchor_lat)[slot];
                    seg.end_lateral = curLat;
                    seg.contact_normal = {cn.GetX(), cn.GetY(), cn.GetZ()};
                    seg.width_m = trackWidthM * 1.08f;
                    seg.base_wheel_width_m = trackWidthM;
                    seg.compaction_intensity = baseComp;
                    seg.slip_intensity = 0.45f;
                    seg.wheel_index = static_cast<std::uint8_t>(side * 2);
                    seg.tread_profile_id = profId;
                    const float sandF = offroad::world::getSandFactor(
                        0.5f * (seg.start_pos[0] + seg.end_pos[0]),
                        0.5f * (seg.start_pos[2] + seg.end_pos[2])
                    );
                    ctx.tire_track_system->stampDirectSegment(seg, sandF);

                    (*ctx.tracked_strip_anchor_pos)[slot] = curPos;
                    (*ctx.tracked_strip_anchor_lat)[slot] = curLat;
                }
            }
        }
    }
}

} // namespace offroad::physics
