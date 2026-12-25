#include "physics/QuadWalkerController.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kGravity = 9.81f;

// Diagonal trot pairing: FL(0)+RR(3) vs FR(1)+RL(2).
constexpr std::array<float, 4> kLegPhaseOffset{0.0f, 0.5f, 0.5f, 0.0f};

using Vec3 = std::array<float, 3>;
using Mat4 = std::array<float, 16>;

Vec3 add3(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vec3 sub3(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Vec3 scale3(const Vec3& a, float s) noexcept {
    return {a[0] * s, a[1] * s, a[2] * s};
}

float dot3(const Vec3& a, const Vec3& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

float len3(const Vec3& a) noexcept {
    return std::sqrt(dot3(a, a));
}

Vec3 normalize3(const Vec3& a, const Vec3& fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const float l = len3(a);
    if (l > 1.0e-5f) {
        return {a[0] / l, a[1] / l, a[2] / l};
    }
    return fallback;
}

Vec3 transformPoint(const Mat4& m, const Vec3& p) noexcept {
    return {
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]
    };
}

Vec3 transformDir(const Mat4& m, const Vec3& d) noexcept {
    return {
        m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
        m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
        m[2] * d[0] + m[6] * d[1] + m[10] * d[2]
    };
}

// Inverse of an orthonormal rigid transform matrix.
Vec3 inverseTransformPoint(const Mat4& m, const Vec3& p) noexcept {
    const Vec3 d{p[0] - m[12], p[1] - m[13], p[2] - m[14]};
    return {
        m[0] * d[0] + m[1] * d[1] + m[2] * d[2],
        m[4] * d[0] + m[5] * d[1] + m[6] * d[2],
        m[8] * d[0] + m[9] * d[1] + m[10] * d[2]
    };
}

Mat4 mulMat4(const Mat4& a, const Mat4& b) noexcept {
    Mat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            r[static_cast<std::size_t>(col * 4 + row)] =
                a[static_cast<std::size_t>(0 * 4 + row)] * b[static_cast<std::size_t>(col * 4 + 0)] +
                a[static_cast<std::size_t>(1 * 4 + row)] * b[static_cast<std::size_t>(col * 4 + 1)] +
                a[static_cast<std::size_t>(2 * 4 + row)] * b[static_cast<std::size_t>(col * 4 + 2)] +
                a[static_cast<std::size_t>(3 * 4 + row)] * b[static_cast<std::size_t>(col * 4 + 3)];
        }
    }
    return r;
}

Mat4 makeTranslation(const Vec3& t) noexcept {
    return {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        t[0], t[1], t[2], 1.0f
    };
}

Mat4 makeRotX(float angleRad) noexcept {
    const float c = std::cos(angleRad);
    const float s = std::sin(angleRad);
    return {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, c,    s,    0.0f,
        0.0f, -s,   c,    0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
}

Mat4 makeRotZ(float angleRad) noexcept {
    const float c = std::cos(angleRad);
    const float s = std::sin(angleRad);
    return {
        c,    s,    0.0f, 0.0f,
        -s,   c,    0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
}

Mat4 makeBasisMatrix(const Vec3& xAxis, const Vec3& yAxis, const Vec3& zAxis, const Vec3& pos) noexcept {
    return {
        xAxis[0], xAxis[1], xAxis[2], 0.0f,
        yAxis[0], yAxis[1], yAxis[2], 0.0f,
        zAxis[0], zAxis[1], zAxis[2], 0.0f,
        pos[0],   pos[1],   pos[2],   1.0f
    };
}

Vec3 nominalFootLocalOffsetInHip(const QuadWalkerGeometry& geom, std::size_t legIndex) noexcept {
    const Vec3& u = geom.upper_local_offsets[legIndex];
    const Vec3& l = geom.lower_local_offsets[legIndex];
    const Vec3& f = geom.foot_local_offsets[legIndex];
    return {
        u[0] + l[0] + f[0],
        u[1] + l[1] + f[1] - geom.ankle_to_sole_m,
        u[2] + l[2] + f[2]
    };
}

} // namespace

void QuadWalkerController::reset(const Mat4& chassisWorldMatrix) {
    gait_phase_ = 0.0f;
    forward_speed_mps_ = 0.0f;
    dirt_state_ = QuadWalkerDirtState{};
    initialized_ = true;

    const Mat4 chassisNodeWorld = mulMat4(chassisWorldMatrix, makeTranslation({0.0f, geom_.chassis_center_y, 0.0f}));
    for (std::size_t i = 0; i < 4; ++i) {
        const Vec3 hipPos = transformPoint(chassisNodeWorld, geom_.hip_local_offsets[i]);
        const Vec3 nomOff = nominalFootLocalOffsetInHip(geom_, i);
        const Vec3 footWorld = add3(hipPos, transformDir(chassisNodeWorld, nomOff));

        legs_[i] = QuadWalkerLegState{};
        legs_[i].grounded = true;
        legs_[i].was_grounded = true;
        legs_[i].swinging = false;
        legs_[i].suspension_length_m = geom_.chassis_center_y + geom_.hip_local_offsets[i][1];
        legs_[i].foot_world_sole = footWorld;
        legs_[i].prev_foot_world_sole = footWorld;
        const Vec3 fwd = normalize3(transformDir(chassisNodeWorld, {0.0f, 0.0f, -1.0f}), {0.0f, 0.0f, -1.0f});
        const float flen = std::hypot(fwd[0], fwd[2]);
        if (flen > 1.0e-4f) {
            legs_[i].foot_forward_xz = {fwd[0] / flen, fwd[2] / flen};
            legs_[i].foot_right_xz = {-legs_[i].foot_forward_xz[1], legs_[i].foot_forward_xz[0]};
        }
        legs_[i].swing_start_sole = footWorld;
        legs_[i].swing_target_sole = footWorld;
        legs_[i].stance_anchor_sole = footWorld;
        legs_[i].phase = kLegPhaseOffset[i];
        legs_[i].anchor_drift_m = 0.0f;
        legs_[i].contact_point_world = footWorld;
        legs_[i].ground_normal = {0.0f, 1.0f, 0.0f};
        const Vec3 ankleInHip{
            nomOff[0],
            nomOff[1] + geom_.ankle_to_sole_m,
            nomOff[2]
        };
        legs_[i].ik = solveLegIk(geom_, i, ankleInHip);
    }
    const auto resetMats = computeLegWorldMatrices(chassisWorldMatrix);
    for (std::size_t i = 0; i < 4; ++i) {
        legs_[i].knee_world_y = resetMats[i].lower[13];
        legs_[i].hip_world_y = resetMats[i].upper[13];
    }
}

QuadWalkerLegIkAngles QuadWalkerController::solveLegIk(
    const QuadWalkerGeometry& geom,
    std::size_t legIndex,
    const Vec3& ankleTargetInHipSpace
) noexcept {
    QuadWalkerLegIkAngles out{};
    const float side = geom.side_sign[legIndex];
    const float kneeSign = geom.knee_bend_sign[legIndex];
    const float L1 = geom.upper_len_m;
    const float L2 = geom.lower_len_m;

    // 1. Hip roll/abduction around local +Z to absorb lateral offset from rest X = side * abduct_len.
    const float lateralDelta = ankleTargetInHipSpace[0] - side * geom.abduct_len_m;
    const float downMag = std::max(0.25f, -ankleTargetInHipSpace[1]);
    // Rotating (0, -downMag) by +phi around Z gives (+downMag * sin(phi), -downMag * cos(phi)).
    out.hip_abduction_rad = std::clamp(std::atan2(lateralDelta, downMag), -0.55f, 0.55f);

    // Transform target into rotated hip frame and subtract upper pivot offset.
    const float cPhi = std::cos(-out.hip_abduction_rad);
    const float sPhi = std::sin(-out.hip_abduction_rad);
    const float yRot = ankleTargetInHipSpace[0] * sPhi + ankleTargetInHipSpace[1] * cPhi;
    const float zRot = ankleTargetInHipSpace[2];

    // 2. Analytical 2-bone IK in the YZ sagittal plane.
    // Right-handed makeRotX(a): (0, -L, 0) -> (0, -L*cos(a), -L*sin(a)) => a = atan2(-z, -y).
    const float minReach = std::abs(L1 - L2) + 0.08f;
    const float maxReach = L1 + L2 - 0.02f;
    const float rawDist = std::hypot(yRot, zRot);
    const float d = std::clamp(rawDist, minReach, maxReach);
    out.target_distance_m = d;
    out.clamped = (rawDist < minReach || rawDist > maxReach);

    const float beta = std::atan2(-zRot, -yRot);
    const float cosGamma = std::clamp((L1 * L1 + d * d - L2 * L2) / (2.0f * L1 * d), -1.0f, 1.0f);
    const float gamma = std::acos(cosGamma);
    const float cosKnee = std::clamp((L1 * L1 + L2 * L2 - d * d) / (2.0f * L1 * L2), -1.0f, 1.0f);
    const float kneeBend = kPi - std::acos(cosKnee);

    // Front (kneeSign = +1): knee bends forward (-Z, +a), so upper = beta + gamma, lower = upper - kneeBend.
    // Rear  (kneeSign = -1): knee bends backward (+Z, -a), so upper = beta - gamma, lower = upper + kneeBend.
    out.upper_pitch_rad = beta + kneeSign * gamma;
    out.lower_pitch_world_rad = out.upper_pitch_rad - kneeSign * kneeBend;

    // Rest pose angles derived directly from GLB local offsets.
    const Vec3& lOff = geom.lower_local_offsets[legIndex];
    const Vec3& fOff = geom.foot_local_offsets[legIndex];
    const float upperRestAngle = std::atan2(-lOff[2], -lOff[1]);
    const float lowerRestAngle = std::atan2(-fOff[2], -fOff[1]);

    out.upper_delta_rad = out.upper_pitch_rad - upperRestAngle;
    const float lowerTotalDelta = out.lower_pitch_world_rad - lowerRestAngle;
    out.lower_delta_rad = lowerTotalDelta - out.upper_delta_rad;
    return out;
}

std::array<QuadWalkerLegWorldMatrices, 4> QuadWalkerController::computeLegWorldMatrices(
    const Mat4& chassisWorldMatrix
) const noexcept {
    std::array<QuadWalkerLegWorldMatrices, 4> result{};
    const Mat4 chassisNodeWorld = mulMat4(chassisWorldMatrix, makeTranslation({0.0f, geom_.chassis_center_y, 0.0f}));
    const Vec3 chassisFwd = normalize3(transformDir(chassisNodeWorld, {0.0f, 0.0f, -1.0f}), {0.0f, 0.0f, -1.0f});

    for (std::size_t i = 0; i < 4; ++i) {
        const auto& leg = legs_[i];
        const Mat4 hipWorld = mulMat4(
            mulMat4(chassisNodeWorld, makeTranslation(geom_.hip_local_offsets[i])),
            makeRotZ(leg.ik.hip_abduction_rad)
        );
        const Mat4 upperWorld = mulMat4(
            mulMat4(hipWorld, makeTranslation(geom_.upper_local_offsets[i])),
            makeRotX(leg.ik.upper_delta_rad)
        );
        const Mat4 lowerWorld = mulMat4(
            mulMat4(upperWorld, makeTranslation(geom_.lower_local_offsets[i])),
            makeRotX(leg.ik.lower_delta_rad)
        );
        const Vec3 ankleWorld = transformPoint(lowerWorld, geom_.foot_local_offsets[i]);

        // Keep foot pad roughly level with ground normal when grounded, or chassis-level when swinging.
        const Vec3 targetUp = leg.grounded
            ? normalize3(leg.ground_normal, {0.0f, 1.0f, 0.0f})
            : normalize3(transformDir(chassisNodeWorld, {0.0f, 1.0f, 0.0f}), {0.0f, 1.0f, 0.0f});
        const Vec3 footRight = normalize3(cross3(chassisFwd, targetUp), {1.0f, 0.0f, 0.0f});
        const Vec3 footBack = normalize3(cross3(footRight, targetUp), {0.0f, 0.0f, 1.0f});
        const Mat4 footWorld = makeBasisMatrix(footRight, targetUp, footBack, ankleWorld);

        result[i].hip = hipWorld;
        result[i].upper = upperWorld;
        result[i].lower = lowerWorld;
        result[i].foot = footWorld;
    }

    return result;
}

QuadWalkerStepOutput QuadWalkerController::step(
    const QuadWalkerStepInput& input,
    const RaycastFn& raycast
) {
    if (!initialized_) {
        reset(input.chassis_world_matrix);
    }

    QuadWalkerStepOutput out{};
    const float dt = std::max(1.0e-4f, input.dt);
    const Mat4& rootMat = input.chassis_world_matrix;
    const Mat4 chassisNodeWorld = mulMat4(rootMat, makeTranslation({0.0f, geom_.chassis_center_y, 0.0f}));

    const Vec3 chassisRight = normalize3(transformDir(rootMat, {1.0f, 0.0f, 0.0f}), {1.0f, 0.0f, 0.0f});
    const Vec3 chassisUp = normalize3(transformDir(rootMat, {0.0f, 1.0f, 0.0f}), {0.0f, 1.0f, 0.0f});
    const Vec3 chassisFwd = normalize3(transformDir(rootMat, {0.0f, 0.0f, -1.0f}), {0.0f, 0.0f, -1.0f});

    // Flattened horizontal forward/right for drive & gait velocity.
    const Vec3 flatFwd = normalize3({chassisFwd[0], 0.0f, chassisFwd[2]}, {0.0f, 0.0f, -1.0f});
    const Vec3 flatRight = normalize3({chassisRight[0], 0.0f, chassisRight[2]}, {1.0f, 0.0f, 0.0f});

    const float vFwd = dot3(input.linear_velocity_world, flatFwd);
    const float vRight = dot3(input.linear_velocity_world, flatRight);
    const float horizSpeed = std::hypot(vFwd, vRight);
    forward_speed_mps_ = vFwd;

    const float targetHipHeight = geom_.chassis_center_y + geom_.hip_local_offsets[0][1]; // 1.48 m
    constexpr float kRayStartLift = 0.45f;
    constexpr float kRayLength = 2.65f;

    // Suspension spring-damper tuning (~1.85 Hz natural frequency, zeta = 0.88).
    const float legMass = std::max(100.0f, input.mass_kg * 0.25f);
    const float omega = kTwoPi * 1.85f;
    const float kSpring = legMass * omega * omega;
    const float cDamper = 2.0f * 0.88f * std::sqrt(kSpring * legMass);
    const float maxLegForce = input.mass_kg * kGravity * 0.85f;

    Vec3 avgNormal{0.0f, 0.0f, 0.0f};
    std::array<QuadWalkerRaycastHit, 4> hipHits{};

    for (std::size_t i = 0; i < 4; ++i) {
        const Vec3 hipPos = transformPoint(chassisNodeWorld, geom_.hip_local_offsets[i]);
        out.hip_world_positions[i] = hipPos;

        const Vec3 rayOrigin = add3(hipPos, {0.0f, kRayStartLift, 0.0f});
        const Vec3 rayDirAndLen{0.0f, -kRayLength, 0.0f};
        const QuadWalkerRaycastHit hit = raycast ? raycast(rayOrigin, rayDirAndLen) : QuadWalkerRaycastHit{};
        hipHits[i] = hit;

        if (hit.hit) {
            const float distHipToGround = hit.distance_m - kRayStartLift;
            legs_[i].suspension_length_m = std::clamp(distHipToGround, 0.35f, 2.05f);
            legs_[i].contact_point_world = hit.position;
            legs_[i].ground_normal = normalize3(hit.normal, {0.0f, 1.0f, 0.0f});

            if (distHipToGround < 2.05f) {
                ++out.grounded_leg_count;
                const float compression = targetHipHeight - distHipToGround;
                legs_[i].compression_norm = std::clamp(0.5f + compression * 0.8f, 0.0f, 1.0f);

                // Point velocity at hip = v_lin + omega x (hip - com).
                const Vec3 comPos = transformPoint(rootMat, {0.0f, geom_.chassis_center_y, 0.0f});
                const Vec3 rArm = sub3(hipPos, comPos);
                const Vec3 hipVel = add3(input.linear_velocity_world, cross3(input.angular_velocity_world, rArm));
                const float velY = hipVel[1];

                const float fMag = std::clamp(compression * kSpring - velY * cDamper, 0.0f, maxLegForce);
                legs_[i].spring_force_n = fMag;
                out.hip_forces_world[i] = {0.0f, fMag, 0.0f};
                avgNormal = add3(avgNormal, legs_[i].ground_normal);
            } else {
                legs_[i].compression_norm = 0.0f;
                legs_[i].spring_force_n = 0.0f;
                out.hip_forces_world[i] = {0.0f, 0.0f, 0.0f};
            }
        } else {
            legs_[i].suspension_length_m = 2.05f;
            legs_[i].compression_norm = 0.0f;
            legs_[i].spring_force_n = 0.0f;
            out.hip_forces_world[i] = {0.0f, 0.0f, 0.0f};
        }
    }

    const float groundedFrac = static_cast<float>(out.grounded_leg_count) * 0.25f;

    // Upright pitch/roll alignment toward averaged terrain normal (gentle clamp).
    if (out.grounded_leg_count > 0) {
        Vec3 targetUp = normalize3(avgNormal, {0.0f, 1.0f, 0.0f});
        // Gently limit target tilt so steep rock edges don't flip the walker.
        targetUp = normalize3(add3(scale3(targetUp, 0.85f), {0.0f, 0.15f, 0.0f}), {0.0f, 1.0f, 0.0f});
        const Vec3 tiltErr = cross3(chassisUp, targetUp);
        const float kOrient = input.mass_kg * 18.0f * groundedFrac;
        const float cOrient = input.mass_kg * 6.5f * groundedFrac;
        const Vec3 angHoriz = sub3(input.angular_velocity_world, scale3(chassisUp, dot3(input.angular_velocity_world, chassisUp)));
        out.stabilization_torque_world = sub3(scale3(tiltErr, kOrient), scale3(angHoriz, cOrient));
    }

    // Drive & steering velocity controller (W/A/S/D).
    const float effectiveDrive = (input.hand_brake_input > 0.1f) ? 0.0f : input.drive_input;
    const float effectiveSteer = (input.hand_brake_input > 0.1f) ? 0.0f : input.steer_input;
    const float maxFwdSpeed = 4.0f;
    const float maxRevSpeed = 2.6f;
    const float targetFwdSpeed = (effectiveDrive >= 0.0f)
        ? effectiveDrive * maxFwdSpeed
        : effectiveDrive * maxRevSpeed;
    const float targetYawRate = -effectiveSteer * 1.15f; // +steer = right turn = -Y yaw

    if (groundedFrac > 0.0f) {
        const float driveGain = (std::abs(effectiveDrive) < 0.05f) ? 5.5f : 3.6f;
        const float fwdErr = targetFwdSpeed - vFwd;
        const float latErr = -vRight;
        const float maxDriveForce = input.mass_kg * 9.5f * groundedFrac;
        const float fFwd = std::clamp(fwdErr * input.mass_kg * driveGain * groundedFrac, -maxDriveForce, maxDriveForce);
        const float fLat = std::clamp(latErr * input.mass_kg * 6.0f * groundedFrac, -maxDriveForce, maxDriveForce);
        out.drive_force_world = add3(scale3(flatFwd, fFwd), scale3(flatRight, fLat));

        const float yawVel = input.angular_velocity_world[1];
        const float yawErr = targetYawRate - yawVel;
        const float maxYawTorque = input.mass_kg * 12.0f * groundedFrac;
        const float tYaw = std::clamp(yawErr * input.mass_kg * 6.5f * groundedFrac, -maxYawTorque, maxYawTorque);
        out.yaw_torque_world = {0.0f, tYaw, 0.0f};
    }

    // Procedural diagonal trot gait generator.
    const float motionMetric = std::max(horizSpeed, std::abs(input.angular_velocity_world[1]) * 1.6f);
    const bool wantsStepping =
        (out.grounded_leg_count > 0) &&
        (motionMetric > 0.18f || std::abs(effectiveDrive) > 0.05f || std::abs(effectiveSteer) > 0.05f);

    const float stepFreqHz = std::clamp(1.25f + motionMetric * 0.25f, 1.25f, 2.25f);
    const float stepHeightM = std::clamp(0.22f + motionMetric * 0.025f, 0.22f, 0.32f);
    const float stanceDurationSec = 0.5f / stepFreqHz;
    const float strideScaleEst = std::clamp(0.42f * stanceDurationSec, 0.10f, 0.22f);

    if (wantsStepping) {
        gait_phase_ = std::fmod(gait_phase_ + stepFreqHz * dt, 1.0f);
    }

    last_diag_.valid = true;
    last_diag_.gait_freq_hz = wantsStepping ? stepFreqHz : 0.0f;
    last_diag_.stride_length_m = wantsStepping ? (horizSpeed * strideScaleEst * 2.0f) : 0.0f;
    last_diag_.step_height_m = wantsStepping ? stepHeightM : 0.0f;
    last_diag_.grounded_leg_count = out.grounded_leg_count;
    last_diag_.horiz_speed_mps = horizSpeed;

    for (std::size_t i = 0; i < 4; ++i) {
        const Vec3 hipPos = out.hip_world_positions[i];
        const Vec3 nomOff = nominalFootLocalOffsetInHip(geom_, i);
        const Vec3 nomFootWorldXZ = add3(hipPos, transformDir(chassisNodeWorld, nomOff));

        // Raycast under the nominal foot position so targets sit cleanly on terrain.
        auto sampleFootGround = [&](const Vec3& approxPos) -> Vec3 {
            if (!raycast) {
                return {approxPos[0], approxPos[1], approxPos[2]};
            }
            const QuadWalkerRaycastHit h = raycast(
                {approxPos[0], hipPos[1] + 0.55f, approxPos[2]},
                {0.0f, -2.85f, 0.0f}
            );
            if (h.hit) {
                legs_[i].ground_normal = normalize3(h.normal, {0.0f, 1.0f, 0.0f});
                return h.position;
            }
            return {approxPos[0], hipPos[1] - targetHipHeight, approxPos[2]};
        };

        const float legPhase = std::fmod(gait_phase_ + kLegPhaseOffset[i], 1.0f);
        const bool shouldSwing = wantsStepping && (legPhase >= 0.5f);
        legs_[i].phase = legPhase;

        legs_[i].was_grounded = legs_[i].grounded;
        legs_[i].prev_foot_world_sole = legs_[i].foot_world_sole;
        legs_[i].foot_forward_xz = {flatFwd[0], flatFwd[2]};
        legs_[i].foot_right_xz = {flatRight[0], flatRight[2]};

        if (shouldSwing) {
            const float s = std::clamp((legPhase - 0.5f) * 2.0f, 0.0f, 1.0f);
            // Predict landing target ahead of nominal stance point based on chassis velocity + yaw.
            const Vec3 rArm = sub3(nomFootWorldXZ, transformPoint(rootMat, {0.0f, 0.0f, 0.0f}));
            const Vec3 footVel = add3(
                {input.linear_velocity_world[0], 0.0f, input.linear_velocity_world[2]},
                cross3({0.0f, input.angular_velocity_world[1], 0.0f}, rArm)
            );
            const float strideScale = std::clamp(0.42f * stanceDurationSec, 0.10f, 0.22f);
            const Vec3 predicted = add3(nomFootWorldXZ, scale3(footVel, strideScale));
            const Vec3 landingGround = sampleFootGround(predicted);

            if (!legs_[i].swinging) {
                legs_[i].swinging = true;
                legs_[i].swing_start_sole = legs_[i].foot_world_sole;
            }
            legs_[i].grounded = false;
            legs_[i].swing_progress = s;
            legs_[i].swing_target_sole = landingGround;

            const float arcY = 4.0f * s * (1.0f - s) * stepHeightM;
            legs_[i].foot_world_sole = {
                legs_[i].swing_start_sole[0] + (landingGround[0] - legs_[i].swing_start_sole[0]) * s,
                legs_[i].swing_start_sole[1] + (landingGround[1] - legs_[i].swing_start_sole[1]) * s + arcY,
                legs_[i].swing_start_sole[2] + (landingGround[2] - legs_[i].swing_start_sole[2]) * s
            };
        } else {
            if (legs_[i].swinging) {
                legs_[i].swinging = false;
                legs_[i].swing_progress = 0.0f;
                legs_[i].foot_world_sole = sampleFootGround(legs_[i].swing_target_sole);
                legs_[i].stance_anchor_sole = legs_[i].foot_world_sole;
                legs_[i].anchor_drift_m = 0.0f;
            } else if (!wantsStepping) {
                // Smoothly pull feet back toward nominal stance when idle.
                const Vec3 restGround = sampleFootGround(nomFootWorldXZ);
                const float blend = std::min(1.0f, 6.0f * dt);
                legs_[i].foot_world_sole = add3(
                    legs_[i].foot_world_sole,
                    scale3(sub3(restGround, legs_[i].foot_world_sole), blend)
                );
                legs_[i].stance_anchor_sole = legs_[i].foot_world_sole;
                legs_[i].anchor_drift_m = 0.0f;
            } else {
                // Keep planted foot strictly anchored in world XZ (only updating Y to terrain height).
                const Vec3 gPos = sampleFootGround(legs_[i].stance_anchor_sole);
                legs_[i].stance_anchor_sole[1] = gPos[1];
                legs_[i].foot_world_sole = legs_[i].stance_anchor_sole;
            }
            legs_[i].grounded = hipHits[i].hit && (legs_[i].compression_norm > 0.0f || out.grounded_leg_count > 0);
        }

        // Convert world sole position -> hip-space ankle target and solve 2-bone IK.
        const Vec3 ankleWorld = add3(legs_[i].foot_world_sole, {0.0f, geom_.ankle_to_sole_m, 0.0f});
        const Mat4 hipRestWorld = mulMat4(chassisNodeWorld, makeTranslation(geom_.hip_local_offsets[i]));
        const Vec3 ankleInHip = inverseTransformPoint(hipRestWorld, ankleWorld);
        legs_[i].ik = solveLegIk(geom_, i, ankleInHip);
    }

    // Measure honest anchor drift & exact IK-solved sole positions via forward kinematics.
    const auto solvedMats = computeLegWorldMatrices(rootMat);
    for (std::size_t i = 0; i < 4; ++i) {
        legs_[i].knee_world_y = solvedMats[i].lower[13];
        legs_[i].hip_world_y = solvedMats[i].upper[13];
        const Vec3 solvedAnkleWorld{solvedMats[i].foot[12], solvedMats[i].foot[13], solvedMats[i].foot[14]};
        const Vec3 solvedSoleWorld{
            solvedAnkleWorld[0],
            solvedAnkleWorld[1] - geom_.ankle_to_sole_m,
            solvedAnkleWorld[2]
        };
        if (legs_[i].grounded && !legs_[i].swinging) {
            legs_[i].anchor_drift_m = std::hypot(
                solvedSoleWorld[0] - legs_[i].stance_anchor_sole[0],
                solvedSoleWorld[2] - legs_[i].stance_anchor_sole[2]
            );
        } else {
            legs_[i].anchor_drift_m = 0.0f;
        }
        // Keep foot_world_sole and emitted foot events aligned with the exact IK-solved sole.
        const bool isTouchdown = legs_[i].grounded && !legs_[i].was_grounded;
        const bool isLiftoff = !legs_[i].grounded && legs_[i].was_grounded;
        const Vec3 footDelta = sub3(solvedSoleWorld, legs_[i].prev_foot_world_sole);
        const float footDeltaXZ = std::hypot(footDelta[0], footDelta[2]);
        legs_[i].foot_vertical_vel_mps = footDelta[1] / dt;
        legs_[i].foot_horiz_speed_mps = footDeltaXZ / dt;
        const bool isSlipSmear =
            legs_[i].grounded && legs_[i].was_grounded &&
            (footDeltaXZ >= geom_.slip_smear_threshold_m) &&
            wantsStepping;
        if ((isTouchdown || isLiftoff || isSlipSmear) && out.foot_event_count < out.foot_events.size()) {
            QuadWalkerFootEvent ev{};
            ev.leg_index = static_cast<std::uint8_t>(i);
            ev.is_touchdown = isTouchdown;
            ev.is_liftoff = isLiftoff;
            ev.is_slip_smear = isSlipSmear;
            ev.foot_sole_world = solvedSoleWorld;
            ev.prev_sole_world = legs_[i].prev_foot_world_sole;
            ev.foot_forward_xz = legs_[i].foot_forward_xz;
            ev.foot_right_xz = legs_[i].foot_right_xz;
            ev.ground_normal = legs_[i].ground_normal;
            ev.vertical_vel_mps = legs_[i].foot_vertical_vel_mps;
            ev.horiz_speed_mps = legs_[i].foot_horiz_speed_mps;
            ev.spring_force_n = legs_[i].spring_force_n;
            out.foot_events[out.foot_event_count++] = ev;
        }

        const float maxTotalReach = std::max(0.01f, geom_.upper_len_m + geom_.lower_len_m);
        auto& ld = last_diag_.legs[i];
        ld.swinging = legs_[i].swinging;
        ld.grounded = legs_[i].grounded;
        ld.phase = legs_[i].phase;
        ld.anchor_drift_m = legs_[i].anchor_drift_m;
        ld.ik_reach_pct = std::clamp((legs_[i].ik.target_distance_m / maxTotalReach) * 100.0f, 0.0f, 100.0f);
    }

    return out;
}

float QuadWalkerController::computeBentLegWaterlineHeightM(
    float waterLevelY,
    float soleWorldY,
    float kneeWorldY,
    float hipWorldY,
    float horizSpeedMps,
    const QuadWalkerGeometry& geom
) noexcept {
    if (waterLevelY <= soleWorldY) {
        return 0.0f;
    }
    const float ankleLocalY = geom.ankle_to_sole_m;                        // 0.1400 m
    const float kneeLocalY = ankleLocalY - geom.foot_local_offsets[0][1];  // 1.119272 m
    const float hipLocalY = kneeLocalY - geom.lower_local_offsets[0][1];   // 1.480000 m

    const float ankleWorldY = soleWorldY + ankleLocalY;
    float localH = 0.0f;
    if (waterLevelY <= ankleWorldY) {
        localH = std::clamp(waterLevelY - soleWorldY, 0.0f, ankleLocalY);
    } else {
        const float effectiveKneeY = std::max(ankleWorldY + 0.05f, kneeWorldY);
        if (waterLevelY <= effectiveKneeY) {
            const float t = (waterLevelY - ankleWorldY) / (effectiveKneeY - ankleWorldY);
            localH = ankleLocalY + t * (kneeLocalY - ankleLocalY);
        } else {
            const float effectiveHipY = std::max(effectiveKneeY + 0.05f, hipWorldY);
            if (waterLevelY <= effectiveHipY) {
                const float t = (waterLevelY - effectiveKneeY) / (effectiveHipY - effectiveKneeY);
                localH = kneeLocalY + t * (hipLocalY - kneeLocalY);
            } else {
                localH = hipLocalY + (waterLevelY - effectiveHipY);
            }
        }
        // When water reaches the bottom of the upper leg / knee joint while striding,
        // wading splashes wet/wash slightly higher up the nearly-horizontal upper thigh.
        if (waterLevelY > effectiveKneeY - 0.12f && horizSpeedMps > 0.10f) {
            const float kneeTouch = std::clamp((waterLevelY - (effectiveKneeY - 0.12f)) / 0.20f, 0.0f, 1.0f);
            const float speedFactor = std::clamp(horizSpeedMps / 2.2f, 0.0f, 1.0f);
            localH += 0.14f * kneeTouch * speedFactor;
        }
    }
    return std::clamp(localH, 0.0f, 1.72f);
}

void QuadWalkerController::updateDirt(const QuadWalkerDirtInput& input) noexcept {
    const float dt = std::clamp(input.dt, 0.0f, 0.10f);
    if (dt <= 0.0f) {
        return;
    }

    // Per-segment buildup weights: [hip, upper, lower, foot]
    constexpr std::array<float, 4> kSegWeight{0.23f, 0.52f, 0.72f, 1.00f};
    constexpr float kTouchdownGain = 0.068f;   // ~0.38x of 0.18f for gradual realistic buildup
    constexpr float kSlipGainPerSec = 0.090f;  // ~0.38x of 0.24f
    constexpr float kSpeedGainPerSec = 0.014f; // ~0.40x of 0.035f
    constexpr float kFootWashRatePerSec = 0.95f;
    constexpr float kWetAddRatePerSec = 2.40f;

    // Match VehicleSurfaceCoatSystem evaporation curve exactly (0.04/s baseline at 10 C).
    const float airTempC = input.air_temperature_c;
    const float tempDryScale = std::clamp(
        0.25f + 0.75f * ((airTempC + 10.0f) / 20.0f) + std::max(0.0f, airTempC - 10.0f) * 0.045f,
        0.15f,
        3.0f
    );
    const float dryRate = 0.04f * tempDryScale;
    const float rainWet = std::clamp(input.rain_intensity, 0.0f, 1.0f);
    const float dryStep = dryRate * dt * std::max(0.15f, 1.0f - rainWet * 0.85f);

    const float speedScale = (input.horiz_speed_mps > 0.05f)
        ? std::clamp(input.horiz_speed_mps / 3.5f, 0.0f, 1.25f)
        : 0.0f;

    float sumFootDirt = 0.0f;
    float sumFootSand = 0.0f;

    for (std::size_t li = 0; li < 4; ++li) {
        const float subM = std::max(0.0f, input.water_submersion_m[li]);
        if (subM > 0.01f) {
            const float clampedSub = std::min(subM, 1.72f);
            // If a previous wade has already dried and the lower leg re-soiled on dry land,
            // a new shallower dip establishes a fresh waterline at the new depth.
            const auto& footPrev = dirt_state_.legs[li][3];
            if (clampedSub < dirt_state_.leg_washed_height_m[li] &&
                footPrev.wetness < 0.05f &&
                (footPrev.dirt + footPrev.sand) > 0.12f) {
                dirt_state_.leg_washed_height_m[li] = clampedSub;
            } else {
                dirt_state_.leg_washed_height_m[li] = std::max(
                    dirt_state_.leg_washed_height_m[li],
                    clampedSub
                );
            }
        }
        const float sandF = std::clamp(input.sand_factor[li], 0.0f, 1.0f);
        const float snowM = std::max(0.0f, input.snow_depth_m[li]);
        const bool canSoil = !input.on_solid_ice[li] && (subM <= 0.01f) && (snowM <= 0.04f);

        float baseAdd = 0.0f;
        if (canSoil) {
            if (input.touchdown_event[li]) {
                baseAdd += kTouchdownGain;
            }
            if (input.slip_event[li]) {
                baseAdd += kSlipGainPerSec * dt;
            }
            if (speedScale > 0.0f && legs_[li].grounded) {
                baseAdd += kSpeedGainPerSec * speedScale * dt;
            }
        }
        const float dirtAdd = baseAdd * (1.0f - sandF);
        const float sandAdd = baseAdd * sandF;

        // Track unwashed upper-leg dirt/sand separately so shallow/medium wading
        // permanently washes below leg_washed_height_m without wiping above it;
        // once water actually reaches the upper leg (>0.95 m), wash it proportionally.
        dirt_state_.leg_unwashed_dirt[li] = std::clamp(dirt_state_.leg_unwashed_dirt[li] + dirtAdd, 0.0f, 1.0f);
        dirt_state_.leg_unwashed_sand[li] = std::clamp(dirt_state_.leg_unwashed_sand[li] + sandAdd, 0.0f, 1.0f);
        if (subM > 0.95f) {
            const float upperRamp = std::clamp((subM - 0.95f) / 0.40f, 0.25f, 1.0f);
            const float upperWash = 0.75f * upperRamp * dt;
            dirt_state_.leg_unwashed_dirt[li] = std::max(0.0f, dirt_state_.leg_unwashed_dirt[li] - upperWash);
            dirt_state_.leg_unwashed_sand[li] = std::max(0.0f, dirt_state_.leg_unwashed_sand[li] - upperWash);
        } else if (input.rain_intensity > 0.01f) {
            const float rainWash = 0.08f * input.rain_intensity * dt;
            dirt_state_.leg_unwashed_dirt[li] = std::max(0.0f, dirt_state_.leg_unwashed_dirt[li] - rainWash);
            dirt_state_.leg_unwashed_sand[li] = std::max(0.0f, dirt_state_.leg_unwashed_sand[li] - rainWash);
        }

        for (std::size_t si = 0; si < 4; ++si) {
            auto& seg = dirt_state_.legs[li][si];
            const float w = kSegWeight[si];
            seg.dirt = std::clamp(seg.dirt + dirtAdd * w, 0.0f, 1.0f);
            seg.sand = std::clamp(seg.sand + sandAdd * w, 0.0f, 1.0f);

            // Waterline-limited scalar wash-off per segment:
            //   foot (si=3): washes when submerged (>0.01m) — represents washed-zone dirt/sand
            //   lower (si=2): scalar only washes when deeply submerged (>0.85m)
            //   upper (si=1): washes when >0.95m, hip (si=0): washes when >1.20m
            const float segSubThreshold =
                (si == 3) ? 0.01f : ((si == 2) ? 0.85f : ((si == 1) ? 0.95f : 1.20f));
            const float segWashRate = (si == 3) ? kFootWashRatePerSec : ((si == 2) ? 0.70f : ((si == 1) ? 0.75f : 0.55f));
            float wash = 0.0f;
            if (subM > segSubThreshold) {
                const float subRamp = std::clamp((subM - segSubThreshold) / 0.25f, 0.35f, 1.0f);
                wash = segWashRate * subRamp * dt;
            } else if (input.rain_intensity > 0.01f) {
                wash = 0.08f * input.rain_intensity * dt;
            }
            if (subM > 0.01f) {
                const float wetRamp = std::clamp(subM / 0.20f, 0.45f, 1.0f);
                seg.wetness = std::clamp(seg.wetness + kWetAddRatePerSec * wetRamp * dt, 0.0f, 1.0f);
            } else if (input.rain_intensity > 0.01f) {
                seg.wetness = std::clamp(seg.wetness + 0.22f * input.rain_intensity * dt, 0.0f, 1.0f);
            } else {
                // Match VehicleSurfaceCoatSystem drying: temperature/rain-scaled baseline dryStep
                // plus moving airflow/stride bonus (analogous to wheel rollingDry = angSpeed * 0.12f * dt).
                const float movingDryStep = (!input.on_solid_ice[li] && input.horiz_speed_mps > 0.10f)
                    ? (input.horiz_speed_mps * 0.12f * dt)
                    : 0.0f;
                seg.wetness = std::max(0.0f, seg.wetness - dryStep - movingDryStep);
            }
            if (wash > 0.0f) {
                seg.dirt = std::max(0.0f, seg.dirt - wash);
                seg.sand = std::max(0.0f, seg.sand - wash);
            }
        }

        const auto& footSeg = dirt_state_.legs[li][3];
        // Once completely dry and freshly re-soiled to match the unwashed upper zone,
        // collapse leg_washed_height_m seamlessly with zero visual jump.
        if (subM <= 0.01f &&
            dirt_state_.leg_washed_height_m[li] > 0.0f &&
            footSeg.wetness <= 0.01f &&
            footSeg.dirt >= dirt_state_.leg_unwashed_dirt[li] - 0.01f &&
            footSeg.sand >= dirt_state_.leg_unwashed_sand[li] - 0.01f) {
            dirt_state_.leg_washed_height_m[li] = 0.0f;
        }
        sumFootDirt += footSeg.dirt;
        sumFootSand += footSeg.sand;
        last_diag_.legs[li].dirt_amount = std::clamp(footSeg.dirt + footSeg.sand, 0.0f, 1.0f);
    }

    // Chassis lower belly/skirts/bumpers vs. upper armor/roof rack (separate waterline wash-off!).
    const float avgFootDirt = sumFootDirt * 0.25f;
    const float avgFootSand = sumFootSand * 0.25f;
    const float bellySubM = std::max(0.0f, input.chassis_belly_submersion_m);
    const float upperSubM = std::max(0.0f, input.chassis_upper_submersion_m);

    auto& chLow = dirt_state_.chassis_lower;
    auto& chUp = dirt_state_.chassis_upper;
    if (speedScale > 0.0f) {
        if (bellySubM <= 0.02f) {
            chLow.dirt = std::clamp(chLow.dirt + 0.026f * avgFootDirt * speedScale * dt, 0.0f, 0.78f);
            chLow.sand = std::clamp(chLow.sand + 0.026f * avgFootSand * speedScale * dt, 0.0f, 0.78f);
        }
        if (upperSubM <= 0.02f) {
            // Very light dust only on upper armor/roof rack.
            chUp.dirt = std::clamp(chUp.dirt + 0.004f * avgFootDirt * speedScale * dt, 0.0f, 0.22f);
            chUp.sand = std::clamp(chUp.sand + 0.004f * avgFootSand * speedScale * dt, 0.0f, 0.22f);
        }
    }

    // Lower belly washes smoothly when water reaches belly height.
    if (bellySubM > 0.02f) {
        const float ramp = std::clamp(bellySubM / 0.25f, 0.25f, 1.0f);
        const float chWash = 0.55f * ramp * dt;
        chLow.dirt = std::max(0.0f, chLow.dirt - chWash);
        chLow.sand = std::max(0.0f, chLow.sand - chWash);
        chLow.wetness = std::clamp(chLow.wetness + 1.4f * ramp * dt, 0.0f, 1.0f);
    } else if (input.rain_intensity > 0.01f) {
        const float rWash = 0.06f * input.rain_intensity * dt;
        chLow.dirt = std::max(0.0f, chLow.dirt - rWash);
        chLow.sand = std::max(0.0f, chLow.sand - rWash);
        chLow.wetness = std::clamp(chLow.wetness + 0.20f * input.rain_intensity * dt, 0.0f, 1.0f);
    } else {
        chLow.wetness = std::max(0.0f, chLow.wetness - dryStep);
    }

    // Upper hull & roof rack do NOT wash off when water only reaches the belly!
    if (upperSubM > 0.05f) {
        const float ramp = std::clamp((upperSubM - 0.05f) / 0.25f, 0.25f, 1.0f);
        const float uWash = 0.50f * ramp * dt;
        chUp.dirt = std::max(0.0f, chUp.dirt - uWash);
        chUp.sand = std::max(0.0f, chUp.sand - uWash);
        chUp.wetness = std::clamp(chUp.wetness + 1.2f * ramp * dt, 0.0f, 1.0f);
    } else if (input.rain_intensity > 0.01f) {
        const float rWash = 0.08f * input.rain_intensity * dt;
        chUp.dirt = std::max(0.0f, chUp.dirt - rWash);
        chUp.sand = std::max(0.0f, chUp.sand - rWash);
        chUp.wetness = std::clamp(chUp.wetness + 0.22f * input.rain_intensity * dt, 0.0f, 1.0f);
    } else {
        chUp.wetness = std::max(0.0f, chUp.wetness - dryStep);
    }

    dirt_state_.chassis.dirt = std::clamp(0.75f * chLow.dirt + 0.25f * chUp.dirt, 0.0f, 1.0f);
    dirt_state_.chassis.sand = std::clamp(0.75f * chLow.sand + 0.25f * chUp.sand, 0.0f, 1.0f);
    dirt_state_.chassis.wetness = std::max(chLow.wetness, chUp.wetness);

    last_diag_.chassis_dirt = std::clamp(dirt_state_.chassis.dirt + dirt_state_.chassis.sand, 0.0f, 1.0f);
    last_diag_.dirt_state = dirt_state_;
}

} // namespace offroad::physics
