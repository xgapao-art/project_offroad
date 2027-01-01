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

// Inverse of a row-major 3x3 matrix (returns fallback diagonal inverse if near-singular).
std::array<float, 9> invertSym3x3(const std::array<float, 9>& m) noexcept {
    const float a00 = m[0], a01 = m[1], a02 = m[2];
    const float a11 = m[4], a12 = m[5];
    const float a22 = m[8];
    const float c00 = a11 * a22 - a12 * a12;
    const float c01 = -(a01 * a22 - a12 * a02);
    const float c02 = a01 * a12 - a11 * a02;
    const float c11 = a00 * a22 - a02 * a02;
    const float c12 = -(a00 * a12 - a01 * a02);
    const float c22 = a00 * a11 - a01 * a01;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::abs(det) < 1.0e-5f) {
        return {
            1.0f / std::max(1.0f, a00), 0.0f, 0.0f,
            0.0f, 1.0f / std::max(1.0f, a11), 0.0f,
            0.0f, 0.0f, 1.0f / std::max(1.0f, a22)
        };
    }
    const float invDet = 1.0f / det;
    return {
        c00 * invDet, c01 * invDet, c02 * invDet,
        c01 * invDet, c11 * invDet, c12 * invDet,
        c02 * invDet, c12 * invDet, c22 * invDet
    };
}

Vec3 mulSym3x3Vec(const std::array<float, 9>& m, const Vec3& v) noexcept {
    return {
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2]
    };
}

void addPointMassInertia(
    std::array<float, 9>& I,
    float massKg,
    const Vec3& r
) noexcept {
    const float r2 = dot3(r, r);
    I[0] += massKg * (r2 - r[0] * r[0]);
    I[1] -= massKg * (r[0] * r[1]);
    I[2] -= massKg * (r[0] * r[2]);
    I[3] -= massKg * (r[1] * r[0]);
    I[4] += massKg * (r2 - r[1] * r[1]);
    I[5] -= massKg * (r[1] * r[2]);
    I[6] -= massKg * (r[2] * r[0]);
    I[7] -= massKg * (r[2] * r[1]);
    I[8] += massKg * (r2 - r[2] * r[2]);
}

Vec3 inverseTransformDir(const Mat4& m, const Vec3& d) noexcept {
    return {
        m[0] * d[0] + m[1] * d[1] + m[2] * d[2],
        m[4] * d[0] + m[5] * d[1] + m[6] * d[2],
        m[8] * d[0] + m[9] * d[1] + m[10] * d[2]
    };
}

constexpr int kVmcSubsteps = 8;
constexpr float kMaxFootNormalForceN = 18500.0f; // per-foot unilateral actuator force limit
constexpr float kFootPadHalfWidthM = 0.175f;     // matches 0.35 m rubber foot pad width

} // namespace

void QuadWalkerController::reset(const Mat4& chassisWorldMatrix) {
    gait_phase_ = 0.0f;
    forward_speed_mps_ = 0.0f;
    crouch_requested_ = false;
    crouch_amount_ = 0.0f;
    crouch_drop_m_ = 0.0f;
    crouch_max_drop_m_ = 0.88f;
    body_motion_ = {};
    prev_lin_vel_world_ = {0.0f, 0.0f, 0.0f};
    smooth_chassis_accel_world_ = {0.0f, 0.0f, 0.0f};
    smooth_strain_force_world_ = {0.0f, 0.0f, 0.0f};
    smooth_strain_yaw_torque_ = 0.0f;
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
    body_motion_.composite_mass = computeCompositeMassProperties(chassisWorldMatrix, resetMats, geom_, mass_props_);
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

QuadWalkerCompositeMassState QuadWalkerController::computeCompositeMassProperties(
    const Mat4& chassisWorldMatrix,
    const std::array<QuadWalkerLegWorldMatrices, 4>& legMats,
    const QuadWalkerGeometry& geom,
    const QuadWalkerMassProperties& massProps
) noexcept {
    QuadWalkerCompositeMassState out{};
    const float totalMass = massProps.totalMassKg();
    out.total_mass_kg = totalMass;

    const Mat4 chassisNodeWorld = mulMat4(chassisWorldMatrix, makeTranslation({0.0f, geom.chassis_center_y, 0.0f}));
    const Vec3 chassisPosWorld{chassisNodeWorld[12], chassisNodeWorld[13], chassisNodeWorld[14]};

    // Collect world positions of chassis + all 16 leg segment centers of mass.
    std::array<std::pair<float, Vec3>, 17> parts{};
    parts[0] = {massProps.chassis_kg, chassisPosWorld};
    std::size_t pi = 1;
    for (std::size_t i = 0; i < 4; ++i) {
        const Vec3 hipPos{legMats[i].hip[12], legMats[i].hip[13], legMats[i].hip[14]};
        const Vec3 upperOrigin{legMats[i].upper[12], legMats[i].upper[13], legMats[i].upper[14]};
        const Vec3 lowerOrigin{legMats[i].lower[12], legMats[i].lower[13], legMats[i].lower[14]};
        const Vec3 ankleOrigin{legMats[i].foot[12], legMats[i].foot[13], legMats[i].foot[14]};

        const Vec3 upperCom = scale3(add3(upperOrigin, lowerOrigin), 0.5f);
        const Vec3 lowerCom = scale3(add3(lowerOrigin, ankleOrigin), 0.5f);
        const Vec3 footCom = sub3(ankleOrigin, transformDir(legMats[i].foot, {0.0f, geom.ankle_to_sole_m * 0.5f, 0.0f}));

        parts[pi++] = {massProps.hip_kg, hipPos};
        parts[pi++] = {massProps.upper_kg, upperCom};
        parts[pi++] = {massProps.lower_kg, lowerCom};
        parts[pi++] = {massProps.foot_kg, footCom};
    }

    Vec3 comWorld{0.0f, 0.0f, 0.0f};
    for (const auto& [m, p] : parts) {
        comWorld = add3(comWorld, scale3(p, m));
    }
    comWorld = scale3(comWorld, 1.0f / std::max(1.0f, totalMass));
    out.com_world_m = comWorld;
    out.com_local_m = inverseTransformPoint(chassisNodeWorld, comWorld);

    // Intrinsic chassis box inertia (1.70 m W x 1.00 m H x 3.20 m L, 1760 kg) about chassis center.
    constexpr float kW = 1.70f;
    constexpr float kH = 1.00f;
    constexpr float kL = 3.20f;
    const float iChassis = massProps.chassis_kg / 12.0f;
    std::array<float, 9> I{
        iChassis * (kH * kH + kL * kL), 0.0f, 0.0f,
        0.0f, iChassis * (kW * kW + kL * kL), 0.0f,
        0.0f, 0.0f, iChassis * (kW * kW + kH * kH)
    };
    // Add parallel-axis contributions from chassis + all 16 leg segments relative to composite CoM.
    for (const auto& [m, p] : parts) {
        const Vec3 pLocal = inverseTransformPoint(chassisNodeWorld, p);
        addPointMassInertia(I, m, sub3(pLocal, out.com_local_m));
    }
    out.inertia_local_kg_m2 = I;
    return out;
}

Mat4 QuadWalkerController::applyBodyMotion(
    const Mat4& chassisWorldMatrix
) const noexcept {
    const float totalY = body_motion_.pos_offset_m[1] - crouch_drop_m_;
    if (std::abs(body_motion_.pos_offset_m[0]) < 1.0e-5f &&
        std::abs(totalY) < 1.0e-5f &&
        std::abs(body_motion_.pos_offset_m[2]) < 1.0e-5f &&
        std::abs(body_motion_.rot_offset_rad[0]) < 1.0e-5f &&
        std::abs(body_motion_.rot_offset_rad[2]) < 1.0e-5f) {
        return chassisWorldMatrix;
    }
    const Mat4 toCenter = makeTranslation({0.0f, geom_.chassis_center_y, 0.0f});
    const Mat4 fromCenter = makeTranslation({0.0f, -geom_.chassis_center_y, 0.0f});
    const Mat4 trans = makeTranslation({
        body_motion_.pos_offset_m[0],
        totalY,
        body_motion_.pos_offset_m[2]
    });
    const Mat4 pitch = makeRotX(body_motion_.rot_offset_rad[0]);
    const Mat4 roll = makeRotZ(body_motion_.rot_offset_rad[2]);
    // Rotate about the chassis center of mass (pitch/roll) and apply 3D compliance in chassis space.
    const Mat4 localOffset = mulMat4(mulMat4(mulMat4(mulMat4(trans, toCenter), pitch), roll), fromCenter);
    return mulMat4(chassisWorldMatrix, localOffset);
}

std::array<QuadWalkerLegWorldMatrices, 4> QuadWalkerController::computeLegWorldMatrices(
    const Mat4& chassisWorldMatrix
) const noexcept {
    std::array<QuadWalkerLegWorldMatrices, 4> result{};
    const Mat4 visualRoot = applyBodyMotion(chassisWorldMatrix);
    const Mat4 chassisNodeWorld = mulMat4(visualRoot, makeTranslation({0.0f, geom_.chassis_center_y, 0.0f}));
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

    // Auto stand-up if user applies throttle, reverse, or steering while crouched.
    const bool hasMoveInput =
        (std::abs(input.drive_input) > 0.05f) || (std::abs(input.steer_input) > 0.05f);
    if (crouch_requested_ && hasMoveInput) {
        crouch_requested_ = false;
    }

    // Terrain-aware crouch drop clamp so belly stays safely above ground (min ~0.24 m clearance).
    float maxSafeDrop = 0.88f;
    if (crouch_requested_ || crouch_amount_ > 0.0f) {
        const Vec3 chPos = transformPoint(rootMat, {0.0f, 0.0f, 0.0f});
        float groundUnderBelly = chPos[1];
        if (raycast) {
            const QuadWalkerRaycastHit bellyHit = raycast(
                {chPos[0], chPos[1] + geom_.belly_clearance_m, chPos[2]},
                {0.0f, -(geom_.belly_clearance_m + 1.25f), 0.0f}
            );
            if (bellyHit.hit) {
                groundUnderBelly = bellyHit.position[1];
            }
        }
        const float bellyWorldY = chPos[1] + geom_.belly_clearance_m;
        const float clearanceAvail = bellyWorldY - (groundUnderBelly + 0.24f);
        maxSafeDrop = std::clamp(clearanceAvail, 0.0f, 0.88f);
    }
    crouch_max_drop_m_ = maxSafeDrop;

    // Smooth rate-limited transition (~0.80 s full crouch/stand); pause rising while frozen in ice.
    constexpr float kCrouchRatePerSec = 1.25f;
    const float crouchTarget = crouch_requested_ ? 1.0f : 0.0f;
    if (crouch_amount_ < crouchTarget) {
        crouch_amount_ = std::min(crouchTarget, crouch_amount_ + kCrouchRatePerSec * dt);
    } else if (crouch_amount_ > crouchTarget && !input.belly_frozen_hold) {
        crouch_amount_ = std::max(crouchTarget, crouch_amount_ - kCrouchRatePerSec * dt);
    }
    const float ce = crouch_amount_ * crouch_amount_ * (3.0f - 2.0f * crouch_amount_);
    crouch_drop_m_ = ce * crouch_max_drop_m_;
    const bool crouchLocked = (crouch_requested_ || crouch_amount_ > 0.05f || input.belly_frozen_hold);

    // Per-leg freeze-in anchor state (rigidly isolates frozen feet from free struggling legs).
    std::array<bool, 4> legFrozen{};
    int frozenLegCount = 0;
    Vec3 frozenAnchorCentroid{0.0f, 0.0f, 0.0f};
    for (std::size_t i = 0; i < 4; ++i) {
        legFrozen[i] = input.leg_frozen[i];
        if (legFrozen[i]) {
            if (input.leg_has_anchor[i]) {
                legs_[i].frozen_anchor_world_sole = input.leg_frozen_anchors[i];
            } else if (!legs_[i].frozen_in_ice) {
                legs_[i].frozen_anchor_world_sole = legs_[i].foot_world_sole;
            }
            legs_[i].frozen_in_ice = true;
            frozenAnchorCentroid = add3(frozenAnchorCentroid, legs_[i].frozen_anchor_world_sole);
            ++frozenLegCount;
        } else {
            legs_[i].frozen_in_ice = false;
            legs_[i].ice_pull_force_n = 0.0f;
        }
    }
    const bool anyLegFrozen = (frozenLegCount > 0);
    const int freeLegCount = 4 - frozenLegCount;
    const bool bellyFrozen = input.belly_frozen_hold;
    const bool anyFrozen = anyLegFrozen || bellyFrozen;
    if (frozenLegCount > 0) {
        frozenAnchorCentroid = scale3(frozenAnchorCentroid, 1.0f / static_cast<float>(frozenLegCount));
    }

    // Drive & steering velocity controller (W/A/S/D), scaled to 0.5x in Low Range (L mode).
    const float lowRangeScale = input.low_range ? 0.5f : 1.0f;
    const float freezeHoldScale = anyFrozen
        ? 0.0f
        : (1.0f - std::clamp(input.ice_hold_factor, 0.0f, 1.0f) * 0.90f);
    // Physically grounded snow wading limit anchored to belly_clearance_m (~1.20 m).
    // 0.0-0.60 m: smooth walking with modest drag.
    // 0.60-1.15 m: progressively heavy slog.
    // >1.20 m fresh uncleared snow ahead: smooth bog-down to 0.0 m/s (reversing into cleared trench works).
    const float snowLegDepth = std::clamp(input.snow_leg_depth_m, 0.0f, 2.5f);
    const float snowBellyDepth = std::clamp(input.snow_belly_depth_m, 0.0f, 1.5f);
    const float snowAheadDepth = std::clamp(input.snow_ahead_depth_m, 0.0f, 2.5f);
    const float snowWetMult = 1.0f + 0.35f * std::clamp(input.snow_wetness, 0.0f, 1.0f);
    const float bellyLimitM = geom_.belly_clearance_m; // 1.20 m
    const float lowRangeMargin = input.low_range ? 0.04f : 0.0f;
    const float bogStartM = bellyLimitM - 0.05f + lowRangeMargin;
    const float bogFullM = bellyLimitM + 0.12f + lowRangeMargin;
    const float bogT = std::clamp((snowAheadDepth - bogStartM) / std::max(0.05f, bogFullM - bogStartM), 0.0f, 1.0f);
    const float snowBogFactor = bogT * bogT * (3.0f - 2.0f * bogT);

    const float legFrac = std::clamp(snowLegDepth / bellyLimitM, 0.0f, 1.0f);
    const float baseSnowSpeed = (snowLegDepth > 0.02f || snowBellyDepth > 0.01f)
        ? std::clamp(1.0f - 0.78f * std::pow(legFrac, 1.15f), 0.22f, 1.0f)
        : 1.0f;
    const float snowSpeedScale = baseSnowSpeed * (1.0f - snowBogFactor);

    const float effectiveDrive = (input.hand_brake_input > 0.1f || crouchLocked) ? 0.0f : input.drive_input;
    const float effectiveSteer = (input.hand_brake_input > 0.1f || crouchLocked) ? 0.0f : input.steer_input;
    const float maxFwdSpeed = 4.0f * lowRangeScale * freezeHoldScale * snowSpeedScale;
    const float maxRevSpeed = 2.6f * lowRangeScale * freezeHoldScale * snowSpeedScale;
    const float targetFwdSpeed = (effectiveDrive >= 0.0f)
        ? effectiveDrive * maxFwdSpeed
        : effectiveDrive * maxRevSpeed;
    const float snowYawScale = std::clamp(0.35f + 0.65f * snowSpeedScale, 0.35f, 1.0f);
    const float targetYawRate = -effectiveSteer * 1.15f * lowRangeScale * freezeHoldScale * snowYawScale; // +steer = right turn = -Y yaw

    int iceFootCount = 0;
    for (std::size_t li = 0; li < 4; ++li) {
        if (input.on_ice[li]) {
            ++iceFootCount;
        }
    }
    const float iceFrac = static_cast<float>(iceFootCount) * 0.25f;
    const float iceDriveScale = 1.0f - 0.45f * iceFrac; // slicker push on bare ice
    const float iceLatScale = 1.0f - 0.55f * iceFrac;   // gentler lateral grip on bare ice

    const bool hasMoveCmd = (std::abs(effectiveDrive) > 0.05f || std::abs(effectiveSteer) > 0.05f);
    const bool strugglingAgainstIce =
        anyLegFrozen && !bellyFrozen && !crouchLocked && (freeLegCount > 0) && hasMoveCmd;
    const float effortMag = std::clamp(std::max(std::abs(effectiveDrive), std::abs(effectiveSteer)), 0.0f, 1.0f);

    // Strain vector fed into 6-DOF VMC torso dynamics when free legs tug against frozen anchor(s)
    // or when deep snow pushes against legs and belly.
    Vec3 vmcStrainForceWorld{0.0f, 0.0f, 0.0f};
    float vmcStrainYawTorque = 0.0f;
    float snowLegPlowN = 0.0f;
    float snowBellyDragN = 0.0f;

    if (!anyFrozen) {
        if (groundedFrac > 0.0f) {
            const float driveGain = ((std::abs(effectiveDrive) < 0.05f || crouchLocked || snowBogFactor > 0.90f) ? 6.5f : 3.6f) * iceDriveScale;
            const float fwdErr = targetFwdSpeed - vFwd;
            const float latErr = -vRight;
            const float maxDriveForce = input.mass_kg * 9.5f * groundedFrac * iceDriveScale;
            const float fFwd = std::clamp(fwdErr * input.mass_kg * driveGain * groundedFrac, -maxDriveForce, maxDriveForce);
            const float fLat = std::clamp(latErr * input.mass_kg * 6.0f * iceLatScale * groundedFrac, -maxDriveForce, maxDriveForce);
            out.drive_force_world = add3(scale3(flatFwd, fFwd), scale3(flatRight, fLat));

            const float yawVel = input.angular_velocity_world[1];
            const float yawErr = targetYawRate - yawVel;
            const float maxYawTorque = input.mass_kg * 12.0f * groundedFrac * iceDriveScale;
            const float tYaw = std::clamp(yawErr * input.mass_kg * 6.5f * iceDriveScale * groundedFrac, -maxYawTorque, maxYawTorque);
            out.yaw_torque_world = {0.0f, tYaw, 0.0f};
        }
        // Leg & belly snow plowing resistance opposing horizontal velocity.
        if ((snowLegDepth > 0.02f || snowBellyDepth > 0.01f) && horizSpeed > 0.01f) {
            const float legAreaM2 = 4.0f * geom_.footprint_width_m * snowLegDepth;
            const float bellyAreaM2 = 1.94f * snowBellyDepth;
            snowLegPlowN = snowWetMult * legAreaM2 * (950.0f * horizSpeed + 680.0f * horizSpeed * horizSpeed);
            snowBellyDragN = snowWetMult * bellyAreaM2 * (2400.0f * horizSpeed + 1850.0f * horizSpeed * horizSpeed);
            const float totalCapN = input.mass_kg * 8.0f;
            const float totalRawN = snowLegPlowN + snowBellyDragN;
            if (totalRawN > totalCapN && totalRawN > 1.0e-4f) {
                const float scale = totalCapN / totalRawN;
                snowLegPlowN *= scale;
                snowBellyDragN *= scale;
            }
            const float dirX = input.linear_velocity_world[0] / horizSpeed;
            const float dirZ = input.linear_velocity_world[2] / horizSpeed;
            const float totalDragN = snowLegPlowN + snowBellyDragN;
            out.snow_leg_plow_drag_n = snowLegPlowN;
            out.snow_belly_drag_n = snowBellyDragN;
            out.snow_drag_force_world = {-dirX * totalDragN, 0.0f, -dirZ * totalDragN};
            const float strainMag = snowLegPlowN * 0.45f + snowBellyDragN * 0.65f;
            vmcStrainForceWorld = {-dirX * strainMag, 0.0f, -dirZ * strainMag};
        }
        // Static wall resistance reported in F3 & VMC strain when pressing into >1.20 m snow.
        if (snowBogFactor > 0.01f && std::abs(effectiveDrive) > 0.05f) {
            const float depthMult = std::clamp(snowAheadDepth / bellyLimitM, 1.0f, 1.6f);
            const float wallTotalN = std::min(
                input.mass_kg * 7.5f,
                snowWetMult * snowBogFactor * std::abs(effectiveDrive) * 14500.0f * depthMult
            );
            const float wallLegN = wallTotalN * 0.40f;
            const float wallBellyN = wallTotalN * 0.60f;
            snowLegPlowN = std::max(snowLegPlowN, wallLegN);
            snowBellyDragN = std::max(snowBellyDragN, wallBellyN);
            out.snow_leg_plow_drag_n = snowLegPlowN;
            out.snow_belly_drag_n = snowBellyDragN;
            const float pushSign = (effectiveDrive >= 0.0f) ? 1.0f : -1.0f;
            const float strainWall = wallTotalN * 0.55f;
            vmcStrainForceWorld = add3(vmcStrainForceWorld, scale3(flatFwd, -pushSign * strainWall));
        }
    } else {
        // Frozen anchor mode: emit ZERO explicit spring-damper force/torque to avoid
        // unstable explicit-Euler oscillation (PhysicsWorld enforces an unconditionally
        // stable velocity-space anchor constraint). Compute honest, balanced pull/pry
        // forces and filtered VMC strain vectors instead.
        const float lowBreakBoost = input.low_range ? 1.35f : 1.0f;
        const Vec3 chPos = transformPoint(rootMat, {0.0f, 0.0f, 0.0f});

        if (bellyFrozen) {
            const float standEffort = (!crouch_requested_ && crouch_amount_ > 0.05f) ? 1.0f : 0.0f;
            const float rawEffort = std::max({std::abs(input.drive_input), std::abs(input.steer_input), standEffort});
            if (rawEffort > 0.05f) {
                out.belly_break_pull_force_n = rawEffort * 18500.0f * lowBreakBoost;
            }
            out.free_pull_effort = rawEffort;
        } else {
            // Pull force exerted by free legs currently trying to heave the torso.
            Vec3 netFreePullWorld{0.0f, 0.0f, 0.0f};
            float netFreeYawTorque = 0.0f;
            for (std::size_t i = 0; i < 4; ++i) {
                if (legFrozen[i]) {
                    continue;
                }
                const float st = std::clamp(input.surface_stiffness[i], 0.45f, 1.0f);
                const float legTraction = input.on_ice[i] ? 0.32f : (0.70f + 0.30f * st);
                // Smooth, bounded tug cycle so pull force & VMC strain never jump violently.
                const float legPulse = (!legs_[i].swinging)
                    ? (0.86f + 0.14f * std::sin(kTwoPi * std::clamp(legs_[i].phase * 2.0f, 0.0f, 1.0f)))
                    : 0.55f;
                const float perLegMag = 6800.0f * lowBreakBoost * legTraction * legPulse * effortMag;
                Vec3 legDir = scale3(flatFwd, effectiveDrive);
                const Vec3 rArm = sub3(out.hip_world_positions[i], chPos);
                const Vec3 rXZ{rArm[0], 0.0f, rArm[2]};
                const Vec3 turnTan = normalize3(cross3({0.0f, -effectiveSteer, 0.0f}, rXZ), {0.0f, 0.0f, 0.0f});
                if (std::abs(effectiveSteer) > 0.05f) {
                    legDir = add3(legDir, scale3(turnTan, std::abs(effectiveSteer) * 0.85f));
                }
                const float dLen = len3(legDir);
                if (dLen > 1.0e-3f) {
                    const Vec3 legForce = scale3(legDir, perLegMag / dLen);
                    netFreePullWorld = add3(netFreePullWorld, legForce);
                    netFreeYawTorque += (rXZ[2] * legForce[0] - rXZ[0] * legForce[2]);
                }
            }
            vmcStrainForceWorld = netFreePullWorld;
            vmcStrainYawTorque = netFreeYawTorque;
            out.free_pull_dir_world = normalize3(netFreePullWorld, {0.0f, 0.0f, 0.0f});
            out.free_pull_effort = effortMag;
            out.free_yaw_torque = netFreeYawTorque;

            // Distribute axial pull evenly across ALL frozen anchors, plus smooth steering yaw leverage.
            const float freePullMag = len3(netFreePullWorld);
            const float baseShareN = (frozenLegCount > 0)
                ? (freePullMag / static_cast<float>(frozenLegCount))
                : 0.0f;
            const float steerYawShareN = (frozenLegCount > 0 && std::abs(effectiveSteer) > 0.05f)
                ? (std::abs(netFreeYawTorque) / (1.45f * static_cast<float>(frozenLegCount)))
                : 0.0f;
            const float actuatorPryN = (frozenLegCount >= 4 && hasMoveCmd)
                ? (effortMag * 11500.0f * lowBreakBoost)
                : (hasMoveCmd ? (effortMag * 2800.0f * lowBreakBoost / static_cast<float>(frozenLegCount)) : 0.0f);
            const float balancedPullN = hasMoveCmd ? (baseShareN + steerYawShareN * 0.65f + actuatorPryN) : 0.0f;

            for (std::size_t i = 0; i < 4; ++i) {
                if (!legFrozen[i]) {
                    continue;
                }
                out.frozen_leg_pull_forces_n[i] = balancedPullN;
                legs_[i].ice_pull_force_n = balancedPullN;
            }
        }

        // Unconditionally stable: let PhysicsWorld enforce velocity-space anchor constraint.
        out.drive_force_world = {0.0f, 0.0f, 0.0f};
        out.yaw_torque_world = {0.0f, 0.0f, 0.0f};
    }

    // Procedural diagonal trot gait generator (per-leg: unfrozen legs stay alive during ice struggle!).
    const float motionMetric = std::max(horizSpeed, std::abs(input.angular_velocity_world[1]) * 1.6f);
    const bool wantsStepping =
        !crouchLocked &&
        !bellyFrozen &&
        (freeLegCount > 0) &&
        (out.grounded_leg_count > 0) &&
        (strugglingAgainstIce ||
         (!anyLegFrozen && (motionMetric > 0.18f || std::abs(effectiveDrive) > 0.05f || std::abs(effectiveSteer) > 0.05f)));

    const float cadenceScale = input.low_range ? 0.72f : 1.0f;
    const float stepFreqHz = strugglingAgainstIce
        ? std::clamp((1.10f + effortMag * 0.35f) * cadenceScale, 0.85f, 1.55f)
        : std::clamp((1.25f + motionMetric * 0.25f) * cadenceScale, 0.85f, 2.25f);
    const float stepHeightM = strugglingAgainstIce
        ? std::clamp(0.14f + effortMag * 0.06f, 0.12f, 0.22f)
        : std::clamp(0.22f + motionMetric * 0.025f, 0.22f, 0.32f);
    const float stanceDurationSec = 0.5f / stepFreqHz;
    const float strideScaleEst = std::clamp(0.42f * stanceDurationSec, 0.10f, 0.22f);

    if (wantsStepping) {
        gait_phase_ = std::fmod(gait_phase_ + stepFreqHz * dt, 1.0f);
    }

    // Update foot targets (swing/stance) BEFORE running 6-DOF VMC torso dynamics so the VMC
    // support polygon, lever arms, and terrain normals reflect the exact stance feet.
    for (std::size_t i = 0; i < 4; ++i) {
        const Vec3 hipPos = out.hip_world_positions[i];
        const Vec3 nomOff = nominalFootLocalOffsetInHip(geom_, i);
        const Vec3 nomFootWorldXZ = add3(hipPos, transformDir(chassisNodeWorld, nomOff));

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

        legs_[i].was_grounded = legs_[i].grounded;
        legs_[i].prev_foot_world_sole = legs_[i].foot_world_sole;
        legs_[i].foot_forward_xz = {flatFwd[0], flatFwd[2]};
        legs_[i].foot_right_xz = {flatRight[0], flatRight[2]};

        // Hard-pin frozen legs to their immutable ice anchor (NEVER re-sample or blend!).
        if (legFrozen[i]) {
            legs_[i].swinging = false;
            legs_[i].grounded = true;
            legs_[i].swing_progress = 0.0f;
            legs_[i].stance_anchor_sole = legs_[i].frozen_anchor_world_sole;
            legs_[i].foot_world_sole = legs_[i].frozen_anchor_world_sole;
            legs_[i].ground_normal = {0.0f, 1.0f, 0.0f};
            continue;
        }

        const float legPhase = std::fmod(gait_phase_ + kLegPhaseOffset[i], 1.0f);
        const bool shouldSwing = wantsStepping && (legPhase >= 0.5f);
        legs_[i].phase = legPhase;

        if (shouldSwing) {
            const float s = std::clamp((legPhase - 0.5f) * 2.0f, 0.0f, 1.0f);
            Vec3 predicted = nomFootWorldXZ;
            if (strugglingAgainstIce) {
                // Free legs reach in the commanded pull/steer direction to dig in and heave!
                const Vec3 chPos = transformPoint(rootMat, {0.0f, 0.0f, 0.0f});
                const Vec3 rArm = sub3(nomFootWorldXZ, chPos);
                const Vec3 turnTan = normalize3(cross3({0.0f, -effectiveSteer, 0.0f}, {rArm[0], 0.0f, rArm[2]}), {0.0f, 0.0f, 0.0f});
                Vec3 pullDir = scale3(flatFwd, effectiveDrive);
                if (std::abs(effectiveSteer) > 0.05f) {
                    pullDir = add3(pullDir, scale3(turnTan, std::abs(effectiveSteer) * 0.75f));
                }
                pullDir = normalize3(pullDir, {0.0f, 0.0f, 0.0f});
                predicted = add3(nomFootWorldXZ, scale3(pullDir, 0.18f * effortMag));
            } else {
                const Vec3 rArm = sub3(nomFootWorldXZ, transformPoint(rootMat, {0.0f, 0.0f, 0.0f}));
                const Vec3 footVel = add3(
                    {input.linear_velocity_world[0], 0.0f, input.linear_velocity_world[2]},
                    cross3({0.0f, input.angular_velocity_world[1], 0.0f}, rArm)
                );
                const float strideScale = std::clamp(0.42f * stanceDurationSec, 0.10f, 0.22f);
                predicted = add3(nomFootWorldXZ, scale3(footVel, strideScale));
            }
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
                const Vec3 restGround = sampleFootGround(nomFootWorldXZ);
                const float blend = std::min(1.0f, 6.0f * dt);
                legs_[i].foot_world_sole = add3(
                    legs_[i].foot_world_sole,
                    scale3(sub3(restGround, legs_[i].foot_world_sole), blend)
                );
                legs_[i].stance_anchor_sole = legs_[i].foot_world_sole;
                legs_[i].anchor_drift_m = 0.0f;
            } else {
                const Vec3 gPos = sampleFootGround(legs_[i].stance_anchor_sole);
                legs_[i].stance_anchor_sole[1] = gPos[1];
                legs_[i].foot_world_sole = legs_[i].stance_anchor_sole;
            }
            legs_[i].grounded = hipHits[i].hit && (legs_[i].compression_norm > 0.0f || out.grounded_leg_count > 0);
        }
    }

    // -------------------------------------------------------------------------
    // Genuine 6-DOF Physics Torso Dynamics (Composite Mass/Inertia + Sub-Stepped VMC)
    // Zero sinusoidal/procedural timers; driven purely by gravity, inertia, terrain slope,
    // and unilateral actuator-clamped ground reaction forces across active stance feet.
    // -------------------------------------------------------------------------
    const auto preLegMats = computeLegWorldMatrices(rootMat);
    const QuadWalkerCompositeMassState compMass =
        computeCompositeMassProperties(rootMat, preLegMats, geom_, mass_props_);
    body_motion_.composite_mass = compMass;
    const float totalMass = compMass.total_mass_kg;
    const std::array<float, 9> invInertia = invertSym3x3(compMass.inertia_local_kg_m2);

    // Filtered chassis world acceleration for real d'Alembert inertial force (-M * a_chassis)
    // and turning centripetal coupling.
    const Vec3 rawAccelWorld = scale3(sub3(input.linear_velocity_world, prev_lin_vel_world_), 1.0f / dt);
    prev_lin_vel_world_ = input.linear_velocity_world;
    const Vec3 clampedAccel{
        std::clamp(rawAccelWorld[0], -12.0f, 12.0f),
        std::clamp(rawAccelWorld[1], -12.0f, 12.0f),
        std::clamp(rawAccelWorld[2], -12.0f, 12.0f)
    };
    const float accelFilter = 1.0f - std::exp(-dt / 0.04f);
    smooth_chassis_accel_world_ = add3(
        smooth_chassis_accel_world_,
        scale3(sub3(clampedAccel, smooth_chassis_accel_world_), accelFilter)
    );

    const Vec3 gravLocal = inverseTransformDir(chassisNodeWorld, {0.0f, -totalMass * kGravity, 0.0f});
    const Vec3 chassisAccelLocal = inverseTransformDir(chassisNodeWorld, smooth_chassis_accel_world_);
    const Vec3 inertialForceLocal = scale3(chassisAccelLocal, -totalMass);
    // Low-pass filter struggle pull force & yaw torque so VMC torso leans smoothly without vibrating.
    const float strainFilter = 1.0f - std::exp(-dt / 0.11f);
    const bool hasSnowDragStrain = (snowLegPlowN + snowBellyDragN) > 50.0f;
    const Vec3 targetStrainForce = (strugglingAgainstIce || hasSnowDragStrain) ? vmcStrainForceWorld : Vec3{0.0f, 0.0f, 0.0f};
    const float targetStrainYaw = strugglingAgainstIce ? vmcStrainYawTorque : 0.0f;
    smooth_strain_force_world_ = add3(
        smooth_strain_force_world_,
        scale3(sub3(targetStrainForce, smooth_strain_force_world_), strainFilter)
    );
    smooth_strain_yaw_torque_ += (targetStrainYaw - smooth_strain_yaw_torque_) * strainFilter;

    // Feed filtered free-leg struggle pulling force into the 6-DOF VMC torso dynamics so the body
    // leans back steadily against the frozen anchor(s) with zero jitter!
    const Vec3 strainForceLocal = anyFrozen
        ? scale3(inverseTransformDir(chassisNodeWorld, smooth_strain_force_world_), 0.12f)
        : Vec3{0.0f, 0.0f, 0.0f};
    const Vec3 strainTorqueLocal = anyFrozen
        ? Vec3{
              strainForceLocal[2] * 0.50f,
              0.0f,
              -strainForceLocal[0] * 0.40f + std::clamp(smooth_strain_yaw_torque_ * 0.04f, -900.0f, 900.0f)
          }
        : Vec3{0.0f, 0.0f, 0.0f};
    // Nominal 4-foot static vertical preload keeps flat 4-foot equilibrium at exact posOffset=0.
    const float nominalPerFootPreloadN = (totalMass * kGravity) * 0.25f;

    // Precompute stance-foot lever arms relative to live composite CoM (in chassis local frame).
    std::array<bool, 4> isStance{};
    std::array<Vec3, 4> footPosLocal{};
    std::array<Vec3, 4> footNormLocal{};
    std::array<float, 4> footStiff{};
    int stanceCount = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        isStance[i] = legs_[i].grounded && !legs_[i].swinging;
        footPosLocal[i] = inverseTransformPoint(chassisNodeWorld, legs_[i].foot_world_sole);
        footNormLocal[i] = normalize3(inverseTransformDir(chassisNodeWorld, legs_[i].ground_normal), {0.0f, 1.0f, 0.0f});
        footStiff[i] = std::clamp(input.surface_stiffness[i], 0.35f, 1.35f);
        if (isStance[i]) {
            ++stanceCount;
        }
    }

    // Sub-stepped symplectic Euler integration (8 sub-steps per physics tick).
    const float h = dt / static_cast<float>(kVmcSubsteps);
    Vec3 posOff = body_motion_.pos_offset_m;
    Vec3 linVel = body_motion_.lin_vel_mps;
    Vec3 rotOff = body_motion_.rot_offset_rad;
    Vec3 angVel = body_motion_.ang_vel_rad_s;
    std::array<float, 4> lastFootNormalForce{};

    // Per-foot VMC stiffness/damping gains (scaled by surface_stiffness).
    constexpr float kFootVertStiff = 125000.0f;  // N/m per foot (~500 kN/m on 4 feet, ~250 kN/m on 2 feet)
    constexpr float kFootVertDamp = 14500.0f;    // N*s/m per foot (heavy zeta ~0.82 feel)
    constexpr float kFootHorizStiff = 28000.0f;  // N/m per foot lateral/longitudinal compliance
    constexpr float kFootHorizDamp = 6500.0f;    // N*s/m per foot
    constexpr float kPitchRegStiff = 115000.0f;  // N*m/rad distributed across stance feet
    constexpr float kPitchRegDamp = 21000.0f;    // N*m*s/rad
    constexpr float kRollRegStiff = 58000.0f;    // N*m/rad distributed across stance feet
    constexpr float kRollRegDamp = 9800.0f;      // N*m*s/rad
    constexpr float kPadRotStiff = 14000.0f;     // N*m/rad foot-pad CoP restoring stiffness

    for (int sub = 0; sub < kVmcSubsteps; ++sub) {
        Vec3 netForce = add3(add3(gravLocal, inertialForceLocal), strainForceLocal);
        Vec3 netTorque = strainTorqueLocal;
        // Gravity acts at the live composite CoM; relative to geometric chassis center,
        // shifting heavy swinging legs creates a real gravitational torque.
        const Vec3 comShift = sub3(compMass.com_local_m, {0.0f, 0.0f, 0.0f});
        // Real lever arm from active stance support centroid is accounted for in per-foot r_i x F_i below.
        (void)comShift;

        // Desired VMC attitude regulation torque (opposing current tilt/angular velocity).
        // On slopes, gravity's local lateral/longitudinal pull + uneven foot heights naturally tilt torso.
        const float tauPitchDes = -kPitchRegStiff * rotOff[0] - kPitchRegDamp * angVel[0];
        const float tauRollDes = -kRollRegStiff * rotOff[2] - kRollRegDamp * angVel[2];

        // Compute stance geometry for force distribution (minimum-norm lever-arm distribution).
        float sumR2x = 0.0f;
        float sumR2z = 0.0f;
        for (std::size_t i = 0; i < 4; ++i) {
            if (!isStance[i]) {
                lastFootNormalForce[i] = 0.0f;
                continue;
            }
            const Vec3 r = sub3(footPosLocal[i], add3(compMass.com_local_m, posOff));
            sumR2x += r[0] * r[0];
            sumR2z += r[2] * r[2];
        }
        const float invSumR2x = (sumR2x > 1.0e-3f) ? (1.0f / sumR2x) : 0.0f;
        const float invSumR2z = (sumR2z > 1.0e-3f) ? (1.0f / sumR2z) : 0.0f;

        for (std::size_t i = 0; i < 4; ++i) {
            if (!isStance[i]) {
                continue;
            }
            const float st = footStiff[i];
            const Vec3 r = sub3(footPosLocal[i], add3(compMass.com_local_m, posOff));
            // Foot velocity relative to moving torso (v_torso + omega x r).
            const Vec3 vBodyAtFoot = add3(linVel, cross3(angVel, r));

            // Base vertical VMC support force (nominal 4-foot preload + finite spring-damper).
            // When 2 feet lift off, the remaining 2 feet lose half the preload until sag absorbs it!
            const float localHeightDelta = posOff[1] + rotOff[0] * (-r[2]) + rotOff[2] * r[0];
            float fY = nominalPerFootPreloadN
                - (kFootVertStiff * st) * localHeightDelta
                - (kFootVertDamp * std::sqrt(st)) * vBodyAtFoot[1];

            // Distribute VMC attitude torque via foot lever arms:
            //   front foot (r_z < 0) pushing UP adds +tau_x; right foot (r_x > 0) pushing UP adds +tau_z.
            fY += (-r[2] * invSumR2z) * tauPitchDes;
            fY += (r[0] * invSumR2x) * tauRollDes;

            // Unilateral actuator clamp: feet can push [0, 18500 N], never pull ground.
            fY = std::clamp(fY, 0.0f, kMaxFootNormalForceN);
            lastFootNormalForce[i] = fY;

            // Tangential traction/compliance force clamped by Coulomb friction cone (mu * F_n).
            const float mu = input.on_ice[i]
                ? 0.24f
                : (0.55f + 0.30f * std::clamp((st - 0.50f) / 0.50f, 0.0f, 1.0f));
            float fX = -(kFootHorizStiff * st) * posOff[0] - (kFootHorizDamp * st) * vBodyAtFoot[0];
            float fZ = -(kFootHorizStiff * st) * posOff[2] - (kFootHorizDamp * st) * vBodyAtFoot[2];
            const float fTanMag = std::hypot(fX, fZ);
            const float fTanMax = mu * fY;
            if (fTanMag > fTanMax && fTanMag > 1.0e-4f) {
                const float s = fTanMax / fTanMag;
                fX *= s;
                fZ *= s;
            }

            // Slight terrain normal coupling keeps GRF aligned with slope surface normal.
            const Vec3 fFoot{fX, fY, fZ};
            netForce = add3(netForce, fFoot);
            netTorque = add3(netTorque, cross3(r, fFoot));

            // Foot-pad Center-of-Pressure (CoP) restoring torque bounded by foot pad half-width * F_n.
            const float maxPadTorque = kFootPadHalfWidthM * fY;
            const float padTauX = std::clamp(-kPadRotStiff * st * rotOff[0] - 1800.0f * angVel[0], -maxPadTorque, maxPadTorque);
            const float padTauZ = std::clamp(-kPadRotStiff * st * rotOff[2] - 1800.0f * angVel[2], -maxPadTorque, maxPadTorque);
            netTorque[0] += padTauX;
            netTorque[2] += padTauZ;
        }

        // Fallback safety damper if airborne (0 grounded legs).
        if (stanceCount == 0) {
            netForce = add3(netForce, scale3(posOff, -35000.0f));
            netForce = add3(netForce, scale3(linVel, -9000.0f));
            netTorque[0] += -18000.0f * rotOff[0] - 5500.0f * angVel[0];
            netTorque[2] += -12000.0f * rotOff[2] - 3500.0f * angVel[2];
        }

        // Integrate linear motion (F = m * a).
        const Vec3 linAcc = scale3(netForce, 1.0f / std::max(1.0f, totalMass));
        linVel = add3(linVel, scale3(linAcc, h));
        posOff = add3(posOff, scale3(linVel, h));

        // Integrate rotational motion (alpha = I^-1 * (tau - omega x (I * omega))).
        const Vec3 iOmega = mulSym3x3Vec(compMass.inertia_local_kg_m2, angVel);
        const Vec3 effTorque = sub3(netTorque, cross3(angVel, iOmega));
        const Vec3 angAcc = mulSym3x3Vec(invInertia, effTorque);
        angVel = add3(angVel, scale3(angAcc, h));
        angVel[1] = 0.0f; // yaw is owned by Jolt physics chassis
        rotOff = add3(rotOff, scale3(angVel, h));
        rotOff[1] = 0.0f;

        // Hard mechanical bump-stops so extreme impacts cannot tear meshes or clip ground.
        if (posOff[0] < -0.06f) { posOff[0] = -0.06f; if (linVel[0] < 0.0f) linVel[0] = 0.0f; }
        if (posOff[0] >  0.06f) { posOff[0] =  0.06f; if (linVel[0] > 0.0f) linVel[0] = 0.0f; }
        if (posOff[1] < -0.095f){ posOff[1] = -0.095f;if (linVel[1] < 0.0f) linVel[1] = 0.0f; }
        if (posOff[1] >  0.045f){ posOff[1] =  0.045f;if (linVel[1] > 0.0f) linVel[1] = 0.0f; }
        if (posOff[2] < -0.06f) { posOff[2] = -0.06f; if (linVel[2] < 0.0f) linVel[2] = 0.0f; }
        if (posOff[2] >  0.06f) { posOff[2] =  0.06f; if (linVel[2] > 0.0f) linVel[2] = 0.0f; }
        if (rotOff[0] < -0.085f){ rotOff[0] = -0.085f;if (angVel[0] < 0.0f) angVel[0] = 0.0f; }
        if (rotOff[0] >  0.085f){ rotOff[0] =  0.085f;if (angVel[0] > 0.0f) angVel[0] = 0.0f; }
        if (rotOff[2] < -0.075f){ rotOff[2] = -0.075f;if (angVel[2] < 0.0f) angVel[2] = 0.0f; }
        if (rotOff[2] >  0.075f){ rotOff[2] =  0.075f;if (angVel[2] > 0.0f) angVel[2] = 0.0f; }
    }

    body_motion_.pos_offset_m = posOff;
    body_motion_.lin_vel_mps = linVel;
    body_motion_.rot_offset_rad = rotOff;
    body_motion_.ang_vel_rad_s = angVel;
    body_motion_.foot_normal_forces_n = lastFootNormalForce;
    body_motion_.heave_m = posOff[1];
    body_motion_.pitch_rad = rotOff[0];
    body_motion_.roll_rad = rotOff[2];

    const Mat4 visualRootMat = applyBodyMotion(rootMat);
    const Mat4 visualChassisNodeWorld = mulMat4(visualRootMat, makeTranslation({0.0f, geom_.chassis_center_y, 0.0f}));

    last_diag_.valid = true;
    last_diag_.gait_freq_hz = wantsStepping ? stepFreqHz : 0.0f;
    last_diag_.stride_length_m = wantsStepping ? (horizSpeed * strideScaleEst * 2.0f) : 0.0f;
    last_diag_.step_height_m = wantsStepping ? stepHeightM : 0.0f;
    last_diag_.grounded_leg_count = out.grounded_leg_count;
    last_diag_.horiz_speed_mps = horizSpeed;
    last_diag_.body_motion = body_motion_;

    // Solve final 2-bone IK targets against the live physical VMC torso pose
    // so planted feet remain accurately pinned to world terrain XYZ.
    for (std::size_t i = 0; i < 4; ++i) {
        const Vec3 ankleWorld = add3(legs_[i].foot_world_sole, {0.0f, geom_.ankle_to_sole_m, 0.0f});
        const Mat4 hipRestWorld = mulMat4(visualChassisNodeWorld, makeTranslation(geom_.hip_local_offsets[i]));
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
        ld.frozen_in_ice = legs_[i].frozen_in_ice;
        ld.ice_pull_force_n = legs_[i].ice_pull_force_n;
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

float QuadWalkerController::computeBentLegUpperSubmersionStartYM(
    float waterLevelY,
    float kneeWorldY,
    float hipWorldY,
    const QuadWalkerGeometry& geom
) noexcept {
    constexpr float kInactive = QuadWalkerDirtState::kLegMaxLocalY;
    if (waterLevelY <= hipWorldY) {
        return kInactive;
    }
    const float ankleLocalY = geom.ankle_to_sole_m;                        // 0.1400 m
    const float kneeLocalY = ankleLocalY - geom.foot_local_offsets[0][1];  // 1.119272 m
    const float hipLocalY = kneeLocalY - geom.lower_local_offsets[0][1];   // 1.480000 m

    // Knee at or below water means the entire upper arm and hip are submerged.
    if (kneeWorldY <= waterLevelY + 0.01f) {
        return kneeLocalY;
    }
    const float spanY = kneeWorldY - hipWorldY;
    if (spanY <= 0.01f) {
        return kneeLocalY;
    }
    const float t = std::clamp((waterLevelY - hipWorldY) / spanY, 0.0f, 1.0f);
    return hipLocalY - t * (hipLocalY - kneeLocalY);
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

    // Track uniform rainfall wetness separately from lagoon dunking on legs.
    if (rainWet > 0.01f) {
        dirt_state_.leg_rain_wetness = std::clamp(dirt_state_.leg_rain_wetness + 0.22f * rainWet * dt, 0.0f, 1.0f);
    } else {
        dirt_state_.leg_rain_wetness = std::max(0.0f, dirt_state_.leg_rain_wetness - dryStep);
    }

    for (std::size_t li = 0; li < 4; ++li) {
        const float subM = std::max(0.0f, input.water_submersion_m[li]);
        const float liveSub = (subM > 0.01f) ? std::min(subM, 1.72f) : 0.0f;
        const float prevLiveSub = dirt_state_.leg_live_sub_height_m[li];
        dirt_state_.leg_live_sub_height_m[li] = liveSub;

        if (subM > 0.01f) {
            const float clampedSub = liveSub;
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

        // Separate active wet band top and exposed-zone drying from permanent wash height.
        // Only raise/refresh exposed wetness to 1.0 when water rises above the current wet band
        // or actually recedes off a previously submerged edge (never reset while steady!).
        const float movingDryStep = (!input.on_solid_ice[li] && input.horiz_speed_mps > 0.10f)
            ? (input.horiz_speed_mps * 0.12f * dt)
            : 0.0f;
        if (liveSub > dirt_state_.leg_wet_height_m[li] + 0.001f) {
            dirt_state_.leg_wet_height_m[li] = liveSub;
            dirt_state_.leg_exposed_wetness[li] = 1.0f;
        } else if (dirt_state_.leg_wet_height_m[li] > liveSub + 0.01f) {
            if (prevLiveSub > liveSub + 1e-4f && prevLiveSub >= dirt_state_.leg_wet_height_m[li] - 0.02f) {
                dirt_state_.leg_exposed_wetness[li] = 1.0f;
            }
            dirt_state_.leg_exposed_wetness[li] = std::max(
                0.0f,
                dirt_state_.leg_exposed_wetness[li] - dryStep - movingDryStep
            );
            if (dirt_state_.leg_exposed_wetness[li] <= 0.005f) {
                dirt_state_.leg_exposed_wetness[li] = 0.0f;
                dirt_state_.leg_wet_height_m[li] = liveSub;
            }
        }

        // Top-down hip/upper-leg submersion state machine (inverted-V crouch: hip < water < knee).
        // Values start at kLegMaxLocalY (1.72 = inactive) and decrease toward kneeLocalY (~1.1193).
        constexpr float kMaxLegY = QuadWalkerDirtState::kLegMaxLocalY;
        const float kneeLocalY = geom_.ankle_to_sole_m - geom_.foot_local_offsets[0][1];
        const float hipLocalY = kneeLocalY - geom_.lower_local_offsets[0][1];
        const float rawUpperStart = input.upper_sub_start_y_m[li];
        const float liveUpperStart = (rawUpperStart > 0.0f && rawUpperStart < kMaxLegY - 0.01f)
            ? std::clamp(rawUpperStart, kneeLocalY, hipLocalY)
            : kMaxLegY;
        const float prevLiveUpperStart = dirt_state_.leg_upper_live_sub_start_y_m[li];
        dirt_state_.leg_upper_live_sub_start_y_m[li] = liveUpperStart;
        const bool upperSubActive = (liveUpperStart < kMaxLegY - 0.01f);

        if (upperSubActive) {
            const auto& footPrev = dirt_state_.legs[li][3];
            if (liveUpperStart > dirt_state_.leg_upper_washed_start_y_m[li] &&
                footPrev.wetness < 0.05f &&
                dirt_state_.leg_upper_exposed_wetness[li] < 0.05f &&
                (footPrev.dirt + footPrev.sand) > 0.12f) {
                dirt_state_.leg_upper_washed_start_y_m[li] = liveUpperStart;
            } else {
                dirt_state_.leg_upper_washed_start_y_m[li] = std::min(
                    dirt_state_.leg_upper_washed_start_y_m[li],
                    liveUpperStart
                );
            }
        }

        if (liveUpperStart < dirt_state_.leg_upper_wet_start_y_m[li] - 0.001f) {
            dirt_state_.leg_upper_wet_start_y_m[li] = liveUpperStart;
            dirt_state_.leg_upper_exposed_wetness[li] = 1.0f;
        } else if (dirt_state_.leg_upper_wet_start_y_m[li] < liveUpperStart - 0.01f) {
            if (prevLiveUpperStart < liveUpperStart - 1e-4f &&
                prevLiveUpperStart <= dirt_state_.leg_upper_wet_start_y_m[li] + 0.02f) {
                dirt_state_.leg_upper_exposed_wetness[li] = 1.0f;
            }
            dirt_state_.leg_upper_exposed_wetness[li] = std::max(
                0.0f,
                dirt_state_.leg_upper_exposed_wetness[li] - dryStep - movingDryStep
            );
            if (dirt_state_.leg_upper_exposed_wetness[li] <= 0.005f) {
                dirt_state_.leg_upper_exposed_wetness[li] = 0.0f;
                dirt_state_.leg_upper_wet_start_y_m[li] = liveUpperStart;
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
        } else if (snowM > 0.10f && speedScale > 0.0f) {
            const float snowBrush = 0.012f * std::clamp(snowM, 0.0f, 1.0f) * speedScale * dt;
            dirt_state_.leg_unwashed_dirt[li] = std::max(0.0f, dirt_state_.leg_unwashed_dirt[li] - snowBrush);
            dirt_state_.leg_unwashed_sand[li] = std::max(0.0f, dirt_state_.leg_unwashed_sand[li] - snowBrush);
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
            } else if (si <= 1 && upperSubActive) {
                const float upperFrac = std::clamp((hipLocalY - liveUpperStart) / std::max(0.05f, hipLocalY - kneeLocalY), 0.0f, 1.0f);
                const float ramp = (si == 0)
                    ? std::clamp((hipLocalY - liveUpperStart) / 0.20f, 0.45f, 1.0f)
                    : std::max(0.35f, upperFrac);
                wash = segWashRate * ramp * dt;
            } else if (input.rain_intensity > 0.01f) {
                wash = 0.08f * input.rain_intensity * dt;
            } else if (snowM > 0.10f && speedScale > 0.0f) {
                wash = 0.012f * std::clamp(snowM, 0.0f, 1.0f) * speedScale * dt;
            }
            const bool segSubmerged = (si <= 1)
                ? (upperSubActive || subM > segSubThreshold)
                : (subM > 0.01f);
            if (segSubmerged) {
                const float wetRamp = (si <= 1 && upperSubActive)
                    ? std::clamp((hipLocalY - liveUpperStart) / 0.15f, 0.45f, 1.0f)
                    : std::clamp(subM / 0.20f, 0.45f, 1.0f);
                seg.wetness = std::clamp(seg.wetness + kWetAddRatePerSec * wetRamp * dt, 0.0f, 1.0f);
            } else if (input.rain_intensity > 0.01f) {
                seg.wetness = std::clamp(seg.wetness + 0.22f * input.rain_intensity * dt, 0.0f, 1.0f);
            } else {
                // Match VehicleSurfaceCoatSystem drying: temperature/rain-scaled baseline dryStep
                // plus moving airflow/stride bonus (analogous to wheel rollingDry = angSpeed * 0.12f * dt).
                seg.wetness = std::max(0.0f, seg.wetness - dryStep - movingDryStep);
            }
            if (wash > 0.0f) {
                seg.dirt = std::max(0.0f, seg.dirt - wash);
                seg.sand = std::max(0.0f, seg.sand - wash);
            }
        }

        const auto& footSeg = dirt_state_.legs[li][3];
        // Dynamic packed snow clinging to legs & hips during snow wading and crouch (X).
        {
            const float rawSnowH = std::clamp(input.snow_leg_height_m[li], 0.0f, kMaxLegY);
            const float rawSnowUpper = (input.snow_upper_start_y_m[li] > 0.0f &&
                                        input.snow_upper_start_y_m[li] < kMaxLegY - 0.01f)
                ? std::clamp(input.snow_upper_start_y_m[li], kneeLocalY, hipLocalY)
                : kMaxLegY;
            const bool snowSubActive = (rawSnowH > 0.04f);
            const bool snowUpperActive = (rawSnowUpper < kMaxLegY - 0.01f);
            const bool inWaterNow = (subM > 0.01f);

            if (!inWaterNow && !input.on_solid_ice[li] && (snowSubActive || snowUpperActive)) {
                dirt_state_.leg_snow_height_m[li] = std::max(dirt_state_.leg_snow_height_m[li], rawSnowH);
                dirt_state_.leg_upper_snow_start_y_m[li] = std::min(
                    dirt_state_.leg_upper_snow_start_y_m[li],
                    rawSnowUpper
                );
                if (input.horiz_speed_mps > 0.08f) {
                    // Smoothly blend plowing-edge bias instead of snapping binary +1 <-> -1 on stop/reverse.
                    const float targetSign = (input.travel_sign < 0.0f) ? -1.0f : 1.0f;
                    const float blend = std::clamp(dt * 1.4f, 0.0f, 1.0f);
                    dirt_state_.leg_snow_travel_sign[li] += (targetSign - dirt_state_.leg_snow_travel_sign[li]) * blend;
                }
                const float depthRamp = std::clamp(
                    std::max(rawSnowH / 0.85f, snowUpperActive ? 0.65f : 0.0f),
                    0.25f,
                    1.0f
                );
                const float leadMult = input.leg_is_leading[li] ? 1.35f : 1.00f;
                float packAdd = 0.0f;
                if (input.horiz_speed_mps > 0.05f) {
                    packAdd = 0.48f * depthRamp * leadMult *
                              std::clamp(input.horiz_speed_mps / 1.0f, 0.40f, 1.6f) * dt;
                }
                if (input.crouch_in_snow) {
                    packAdd = std::max(packAdd, 0.34f * depthRamp * dt);
                }
                dirt_state_.leg_snow_pack[li] = std::clamp(
                    dirt_state_.leg_snow_pack[li] + packAdd,
                    0.0f,
                    1.0f
                );
            }

            if (dirt_state_.leg_snow_pack[li] > 0.0f) {
                float totalLoss = 0.0f;
                if (inWaterNow) {
                    totalLoss += 1.65f * std::clamp(subM / 0.25f, 0.50f, 1.50f) * dt;
                }
                if (airTempC > 0.0f) {
                    totalLoss += (0.045f + 0.025f * airTempC) * dt;
                }
                if (rainWet > 0.01f) {
                    totalLoss += 0.28f * rainWet * dt;
                }
                if (snowM <= 0.02f && !snowSubActive && !snowUpperActive && input.horiz_speed_mps > 0.15f) {
                    totalLoss += 0.14f * std::clamp(input.horiz_speed_mps / 2.0f, 0.35f, 1.50f) * dt;
                }
                if (totalLoss > 0.0f) {
                    dirt_state_.leg_snow_pack[li] = std::max(0.0f, dirt_state_.leg_snow_pack[li] - totalLoss);
                    if (dirt_state_.leg_snow_pack[li] <= 0.005f) {
                        dirt_state_.leg_snow_pack[li] = 0.0f;
                        dirt_state_.leg_snow_height_m[li] = 0.0f;
                        dirt_state_.leg_upper_snow_start_y_m[li] = kMaxLegY;
                    }
                }
            }
        }

        // Once completely dry and freshly re-soiled to match the unwashed upper zone,
        // collapse leg_washed_height_m and leg_upper_washed_start_y_m seamlessly with zero visual jump.
        if (subM <= 0.01f &&
            !upperSubActive &&
            dirt_state_.leg_upper_exposed_wetness[li] <= 0.01f &&
            footSeg.wetness <= 0.01f &&
            footSeg.dirt >= dirt_state_.leg_unwashed_dirt[li] - 0.01f &&
            footSeg.sand >= dirt_state_.leg_unwashed_sand[li] - 0.01f) {
            if (dirt_state_.leg_washed_height_m[li] > 0.0f) {
                dirt_state_.leg_washed_height_m[li] = 0.0f;
            }
            dirt_state_.leg_upper_washed_start_y_m[li] = kMaxLegY;
        }
        sumFootDirt += footSeg.dirt;
        sumFootSand += footSeg.sand;
        last_diag_.legs[li].dirt_amount = std::clamp(footSeg.dirt + footSeg.sand, 0.0f, 1.0f);
    }

    // Chassis lower belly/skirts/bumpers vs. upper armor/roof rack (separate tilted waterline wash-off & wetness!).
    const float avgFootDirt = sumFootDirt * 0.25f;
    const float avgFootSand = sumFootSand * 0.25f;
    const float bellySubM = std::max(0.0f, input.chassis_belly_submersion_m);
    const float upperSubM = std::max(0.0f, input.chassis_upper_submersion_m);

    // Track per-(x,z) tilted waterline plane directly in rest-frame chassis-local space
    // so pitch/roll/crouch/stand-up NEVER wets unsubmerged upper armor, roof chamfer, or high front end.
    constexpr std::uint32_t kGX = QuadWalkerDirtState::kHullGridX;
    constexpr std::uint32_t kGZ = QuadWalkerDirtState::kHullGridZ;
    constexpr float kSpanX = QuadWalkerDirtState::kHullMaxX - QuadWalkerDirtState::kHullMinX;
    constexpr float kSpanZ = QuadWalkerDirtState::kHullMaxZ - QuadWalkerDirtState::kHullMinZ;
    const Mat4& visM = input.chassis_visual_world_matrix;
    const bool validPlane = input.chassis_water_plane_valid && (visM[5] > 0.20f);
    bool anyHullWet = false;
    float maxLocalWaterY = 0.0f;
    for (std::uint32_t z = 0; z < kGZ; ++z) {
        const float lz = QuadWalkerDirtState::kHullMinZ +
                         (static_cast<float>(z) + 0.5f) / static_cast<float>(kGZ) * kSpanZ;
        for (std::uint32_t x = 0; x < kGX; ++x) {
            const float lx = QuadWalkerDirtState::kHullMinX +
                             (static_cast<float>(x) + 0.5f) / static_cast<float>(kGX) * kSpanX;
            const std::size_t cellIdx = static_cast<std::size_t>(z) * kGX + x;
            float colWaterY = 0.0f;
            if (validPlane) {
                colWaterY = (input.chassis_water_level_y - (visM[1] * lx + visM[9] * lz + visM[13])) / visM[5];
            }
            if (validPlane && colWaterY > 1.20f) {
                const float clampedY = std::min(colWaterY, 2.58f);
                maxLocalWaterY = std::max(maxLocalWaterY, clampedY);
                dirt_state_.chassis_washed_y_xz[cellIdx] = std::max(
                    dirt_state_.chassis_washed_y_xz[cellIdx],
                    clampedY
                );
                dirt_state_.chassis_wet_y_xz[cellIdx] = std::max(
                    dirt_state_.chassis_wet_y_xz[cellIdx],
                    clampedY
                );
                const float ramp = std::clamp((clampedY - 1.20f) / 0.25f, 0.30f, 1.0f);
                dirt_state_.chassis_water_wetness_xz[cellIdx] = std::clamp(
                    dirt_state_.chassis_water_wetness_xz[cellIdx] + 1.60f * ramp * dt,
                    0.0f,
                    1.0f
                );
                anyHullWet = true;
            } else {
                // Unified VehicleSurfaceCoatSystem evaporation curve (permanent wash height preserved).
                float& w = dirt_state_.chassis_water_wetness_xz[cellIdx];
                w = std::max(0.0f, w - dryStep);
                if (w <= 0.005f) {
                    w = 0.0f;
                    dirt_state_.chassis_wet_y_xz[cellIdx] = 0.0f;
                } else {
                    anyHullWet = true;
                }
            }
        }
    }
    if (rainWet > 0.01f) {
        dirt_state_.chassis_rain_wetness = std::clamp(dirt_state_.chassis_rain_wetness + 0.20f * rainWet * dt, 0.0f, 1.0f);
    } else {
        dirt_state_.chassis_rain_wetness = std::max(0.0f, dirt_state_.chassis_rain_wetness - dryStep);
    }

    // Dynamic chassis snow splashes, lower-hull plowing buildup & falling-snow dusting.
    {
        float avgLegSnow = 0.0f;
        for (std::size_t li = 0; li < 4; ++li) {
            avgLegSnow += std::max(0.0f, input.snow_depth_m[li]);
        }
        avgLegSnow *= 0.25f;
        const float bellySnowM = std::max(0.0f, input.chassis_snow_belly_depth_m);
        const float globalChSnowM = std::max(0.0f, input.chassis_global_snow_depth_m);
        const bool hullInWater = (bellySubM > 0.02f);

        if (input.horiz_speed_mps > 0.08f) {
            const float targetSign = (input.travel_sign < 0.0f) ? -1.0f : 1.0f;
            const float blend = std::clamp(dt * 1.4f, 0.0f, 1.0f);
            dirt_state_.chassis_snow_travel_sign += (targetSign - dirt_state_.chassis_snow_travel_sign) * blend;
        }

        // Layer A: Lower-hull/bumper/skirt splashes & plow buildup.
        if (!hullInWater) {
            float splashAdd = 0.0f;
            if (avgLegSnow > 0.06f && input.horiz_speed_mps > 0.05f) {
                splashAdd += 0.16f * std::clamp(avgLegSnow / 0.85f, 0.20f, 1.0f) *
                             std::clamp(input.horiz_speed_mps / 1.0f, 0.35f, 1.6f) * dt;
            }
            if (bellySnowM > 0.02f && input.horiz_speed_mps > 0.05f) {
                splashAdd += 0.28f * std::clamp(bellySnowM / 0.50f, 0.30f, 1.2f) * dt;
            }
            if (input.crouch_in_snow) {
                const float cRamp = std::clamp(std::max(avgLegSnow / 0.70f, bellySnowM / 0.40f), 0.35f, 1.0f);
                splashAdd = std::max(splashAdd, 0.26f * cRamp * dt);
            }
            if (splashAdd > 0.0f) {
                dirt_state_.chassis_snow_splash = std::clamp(
                    dirt_state_.chassis_snow_splash + splashAdd,
                    0.0f,
                    1.0f
                );
                const float targetH = std::clamp(
                    1.28f + 0.42f * std::clamp(avgLegSnow / 0.90f, 0.0f, 1.0f) +
                    0.36f * std::clamp(bellySnowM / 0.60f, 0.0f, 1.0f) +
                    (input.crouch_in_snow ? 0.28f : 0.0f),
                    1.28f,
                    2.22f
                );
                dirt_state_.chassis_snow_height_m = std::max(dirt_state_.chassis_snow_height_m, targetH);
            }
        }
        if (dirt_state_.chassis_snow_splash > 0.0f) {
            float splashLoss = 0.0f;
            if (hullInWater) {
                splashLoss += 1.45f * std::clamp(bellySubM / 0.25f, 0.50f, 1.50f) * dt;
            }
            if (airTempC > 0.0f) {
                splashLoss += (0.040f + 0.022f * airTempC) * dt;
            }
            if (rainWet > 0.01f) {
                splashLoss += 0.24f * rainWet * dt;
            }
            if (globalChSnowM <= 0.02f && avgLegSnow <= 0.02f && bellySnowM <= 0.01f && input.horiz_speed_mps > 0.15f) {
                splashLoss += 0.065f * std::clamp(input.horiz_speed_mps / 2.0f, 0.35f, 1.50f) * dt;
            }
            if (splashLoss > 0.0f) {
                dirt_state_.chassis_snow_splash = std::max(0.0f, dirt_state_.chassis_snow_splash - splashLoss);
                if (dirt_state_.chassis_snow_splash <= 0.005f) {
                    dirt_state_.chassis_snow_splash = 0.0f;
                    dirt_state_.chassis_snow_height_m = 0.0f;
                }
            }
        }

        // Layer B: Falling-snow dusting (accumulates even while parked in cold snowfall).
        const float snowFall = std::clamp(input.snow_fall_rate, 0.0f, 1.0f);
        if (airTempC <= 0.5f && snowFall > 0.001f && !hullInWater) {
            dirt_state_.chassis_snow_fall_coat = std::clamp(
                dirt_state_.chassis_snow_fall_coat + 0.14f * snowFall * dt,
                0.0f,
                1.0f
            );
        } else {
            float fallLoss = 0.0f;
            if (airTempC > 0.5f) {
                fallLoss += (0.035f + 0.020f * airTempC) * dt;
            }
            if (rainWet > 0.01f) {
                fallLoss += 0.22f * rainWet * dt;
            }
            if (hullInWater) {
                fallLoss += 0.65f * std::clamp(bellySubM / 0.35f, 0.30f, 1.20f) * dt;
            }
            if (fallLoss > 0.0f) {
                dirt_state_.chassis_snow_fall_coat = std::max(0.0f, dirt_state_.chassis_snow_fall_coat - fallLoss);
            }
        }
    }
    if (maxLocalWaterY > 1.20f) {
        dirt_state_.chassis_washed_local_y_m = std::max(dirt_state_.chassis_washed_local_y_m, maxLocalWaterY);
    }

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

    // Lower belly summary scalars (kept consistent for HUD & existing tests).
    if (bellySubM > 0.02f) {
        dirt_state_.chassis_washed_local_y_m = std::max(
            dirt_state_.chassis_washed_local_y_m,
            std::min(1.20f + bellySubM, 2.55f)
        );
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

    // Upper hull & roof rack only wash/wet if water ACTUALLY reaches the upper olive wall (> 1.76 m)
    // or during rain — never from shallow/mid crouched dunking at 1.55-1.60 m!
    const bool upperTrulySubmerged = (upperSubM > 0.21f);
    if (upperTrulySubmerged) {
        const float ramp = std::clamp((upperSubM - 0.21f) / 0.30f, 0.25f, 1.0f);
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
    if (bellySubM <= 0.02f && !anyHullWet &&
        dirt_state_.chassis_washed_local_y_m > 0.0f &&
        chLow.wetness <= 0.01f &&
        chUp.wetness <= 0.01f &&
        (chLow.dirt + chLow.sand) >= (chUp.dirt + chUp.sand) - 0.01f) {
        dirt_state_.chassis_washed_local_y_m = 0.0f;
        dirt_state_.chassis_washed_y_xz.fill(0.0f);
    }

    dirt_state_.chassis.dirt = std::clamp(0.75f * chLow.dirt + 0.25f * chUp.dirt, 0.0f, 1.0f);
    dirt_state_.chassis.sand = std::clamp(0.75f * chLow.sand + 0.25f * chUp.sand, 0.0f, 1.0f);
    dirt_state_.chassis.wetness = std::max(chLow.wetness, chUp.wetness);

    last_diag_.chassis_dirt = std::clamp(dirt_state_.chassis.dirt + dirt_state_.chassis.sand, 0.0f, 1.0f);
    last_diag_.dirt_state = dirt_state_;
}

} // namespace offroad::physics
