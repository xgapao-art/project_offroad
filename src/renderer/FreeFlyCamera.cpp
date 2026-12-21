#include "renderer/FreeFlyCamera.hpp"

#include "renderer/StaticMeshMath.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::renderer {

namespace {

constexpr float kMaxPitchRadians = 1.55334303f; // ~89 degrees

std::array<float, 3> normalizeOrFallback(
    const std::array<float, 3>& v,
    const std::array<float, 3>& fallback
) noexcept {
    const float lenSq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (!std::isfinite(lenSq) || lenSq <= 1e-12f) {
        return fallback;
    }
    const float invLen = 1.0f / std::sqrt(lenSq);
    return {v[0] * invLen, v[1] * invLen, v[2] * invLen};
}

std::array<float, 3> crossVec3(
    const std::array<float, 3>& a,
    const std::array<float, 3>& b
) noexcept {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

} // namespace

FreeFlyCamera FreeFlyCamera::fromLookAt(
    const std::array<float, 3>& position,
    const std::array<float, 3>& target,
    const std::array<float, 3>& worldUp,
    const FreeFlyCameraConfig& config
) noexcept {
    const std::array<float, 3> safeUp = normalizeOrFallback(worldUp, {0.0f, 1.0f, 0.0f});
    const std::array<float, 3> dir = normalizeOrFallback(
        {target[0] - position[0], target[1] - position[1], target[2] - position[2]},
        {0.0f, 0.0f, -1.0f}
    );

    const float pitch = std::clamp(
        std::asin(std::clamp(dir[1], -1.0f, 1.0f)),
        -kMaxPitchRadians,
        kMaxPitchRadians
    );
    const float yaw = std::atan2(dir[2], dir[0]);

    return FreeFlyCamera(position, yaw, pitch, safeUp, config);
}

FreeFlyCamera::FreeFlyCamera(
    const std::array<float, 3>& position,
    float yaw,
    float pitch,
    const std::array<float, 3>& worldUp,
    const FreeFlyCameraConfig& config
) noexcept
    : position_(position)
    , yaw_(yaw)
    , pitch_(std::clamp(pitch, -kMaxPitchRadians, kMaxPitchRadians))
    , world_up_(worldUp)
    , config_(config) {
    updateBasis();
}

void FreeFlyCamera::update(const FreeFlyCameraInput& input, float deltaSeconds) noexcept {
    if (std::isfinite(input.look_delta_x) && std::isfinite(input.look_delta_y) &&
        (input.look_delta_x != 0.0f || input.look_delta_y != 0.0f)) {
        yaw_ += input.look_delta_x * config_.look_sensitivity;
        pitch_ = std::clamp(
            pitch_ - input.look_delta_y * config_.look_sensitivity,
            -kMaxPitchRadians,
            kMaxPitchRadians
        );
        updateBasis();
    }

    if (!std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        return;
    }

    const float clampedDt = (config_.max_delta_seconds > 0.0f)
        ? std::min(deltaSeconds, config_.max_delta_seconds)
        : deltaSeconds;

    const float forwardInput =
        (input.move_forward ? 1.0f : 0.0f) - (input.move_backward ? 1.0f : 0.0f);
    const float strafeInput =
        (input.strafe_right ? 1.0f : 0.0f) - (input.strafe_left ? 1.0f : 0.0f);

    if (forwardInput == 0.0f && strafeInput == 0.0f) {
        return;
    }

    const std::array<float, 3> moveDir = normalizeOrFallback(
        {
            forward_[0] * forwardInput + right_[0] * strafeInput,
            forward_[1] * forwardInput + right_[1] * strafeInput,
            forward_[2] * forwardInput + right_[2] * strafeInput
        },
        {0.0f, 0.0f, 0.0f}
    );

    const float speed = config_.move_speed *
                        (input.speed_boost ? config_.boost_multiplier : 1.0f);
    const float distance = speed * clampedDt;

    position_[0] += moveDir[0] * distance;
    position_[1] += moveDir[1] * distance;
    position_[2] += moveDir[2] * distance;
}

void FreeFlyCamera::dolly(float forwardDistance, float minHeightY) noexcept {
    if (!std::isfinite(forwardDistance) || forwardDistance == 0.0f) {
        return;
    }
    position_[0] += forward_[0] * forwardDistance;
    position_[1] += forward_[1] * forwardDistance;
    position_[2] += forward_[2] * forwardDistance;
    if (std::isfinite(minHeightY)) {
        position_[1] = std::max(position_[1], minHeightY);
    }
}

void FreeFlyCamera::updateBasis() noexcept {
    const float cosPitch = std::cos(pitch_);
    forward_ = normalizeOrFallback(
        {
            cosPitch * std::cos(yaw_),
            std::sin(pitch_),
            cosPitch * std::sin(yaw_)
        },
        {0.0f, 0.0f, -1.0f}
    );
    right_ = normalizeOrFallback(crossVec3(forward_, world_up_), {1.0f, 0.0f, 0.0f});
}

std::array<float, 16> FreeFlyCamera::viewMatrix() const noexcept {
    const std::array<float, 3> target{
        position_[0] + forward_[0],
        position_[1] + forward_[1],
        position_[2] + forward_[2]
    };
    return lookAt(position_, target, world_up_);
}

const std::array<float, 3>& FreeFlyCamera::position() const noexcept {
    return position_;
}

float FreeFlyCamera::yaw() const noexcept {
    return yaw_;
}

float FreeFlyCamera::pitch() const noexcept {
    return pitch_;
}

const std::array<float, 3>& FreeFlyCamera::forward() const noexcept {
    return forward_;
}

const std::array<float, 3>& FreeFlyCamera::right() const noexcept {
    return right_;
}

const std::array<float, 3>& FreeFlyCamera::worldUp() const noexcept {
    return world_up_;
}

SceneCameraController::SceneCameraController(
    const FreeFlyCamera& initialFreeFly,
    const ThirdPersonCameraConfig& thirdPersonConfig
) noexcept
    : initial_free_fly_(initialFreeFly)
    , free_fly_(initialFreeFly)
    , tp_config_(thirdPersonConfig)
    , tp_position_(initialFreeFly.position())
    , tp_target_({
        initialFreeFly.position()[0] + initialFreeFly.forward()[0] * thirdPersonConfig.follow_distance,
        initialFreeFly.position()[1] + initialFreeFly.forward()[1] * thirdPersonConfig.follow_distance,
        initialFreeFly.position()[2] + initialFreeFly.forward()[2] * thirdPersonConfig.follow_distance
    }) {}

void SceneCameraController::toggleMode() noexcept {
    switch (mode_) {
        case CameraMode::FreeFly:     setMode(CameraMode::FollowClose); break;
        case CameraMode::FollowClose: setMode(CameraMode::FollowFar);   break;
        case CameraMode::FollowFar:   setMode(CameraMode::SideLeft);    break;
        case CameraMode::SideLeft:    setMode(CameraMode::TopDown);     break;
        case CameraMode::TopDown:     setMode(CameraMode::FreeFly);     break;
    }
}

void SceneCameraController::setThirdPersonConfig(const ThirdPersonCameraConfig& config) noexcept {
    tp_config_ = config;
}

void SceneCameraController::setMode(CameraMode mode) noexcept {
    if (mode_ == mode) {
        return;
    }
    const bool wasFreeFly = (mode_ == CameraMode::FreeFly);
    const bool toFreeFly = (mode == CameraMode::FreeFly);
    if (wasFreeFly && !toFreeFly) {
        // Seed vehicle-camera pose from current FreeFly pose for a smooth transition.
        tp_position_ = free_fly_.position();
        tp_target_ = {
            free_fly_.position()[0] + free_fly_.forward()[0] * tp_config_.follow_distance,
            free_fly_.position()[1] + free_fly_.forward()[1] * tp_config_.follow_distance,
            free_fly_.position()[2] + free_fly_.forward()[2] * tp_config_.follow_distance
        };
    } else if (!wasFreeFly && toFreeFly) {
        // Preserve current vehicle-camera pose when returning to FreeFlyCamera.
        free_fly_ = FreeFlyCamera::fromLookAt(
            tp_position_,
            tp_target_,
            free_fly_.worldUp()
        );
    }
    mode_ = mode;
}

void SceneCameraController::setFreeFlyLookAt(
    const std::array<float, 3>& position,
    const std::array<float, 3>& target
) noexcept {
    mode_ = CameraMode::FreeFly;
    free_fly_ = FreeFlyCamera::fromLookAt(position, target, free_fly_.worldUp());
}

void SceneCameraController::reset() noexcept {
    mode_ = CameraMode::FreeFly;
    free_fly_ = initial_free_fly_;
    tp_position_ = initial_free_fly_.position();
    tp_target_ = {
        initial_free_fly_.position()[0] + initial_free_fly_.forward()[0] * tp_config_.follow_distance,
        initial_free_fly_.position()[1] + initial_free_fly_.forward()[1] * tp_config_.follow_distance,
        initial_free_fly_.position()[2] + initial_free_fly_.forward()[2] * tp_config_.follow_distance
    };
    tp_heading_fwd_ = {0.0f, 0.0f, -1.0f};
    reverse_view_active_ = false;
    reverse_pending_timer_ = 0.0f;
    reverse_pending_target_ = false;
    reverse_orbit_angle_rad_ = 0.0f;
    zoom_scale_ = 1.0f;
}

void SceneCameraController::update(
    const FreeFlyCameraInput& freeFlyInput,
    const std::array<float, 3>& vehiclePosition,
    const std::array<float, 3>& vehicleForwardWorld,
    float deltaSeconds,
    const CameraVehicleMotion& motion
) noexcept {
    const float zoomDy = std::isfinite(freeFlyInput.zoom_delta_y) ? freeFlyInput.zoom_delta_y : 0.0f;
    if (mode_ == CameraMode::FreeFly) {
        free_fly_.update(freeFlyInput, deltaSeconds);
        if (zoomDy != 0.0f) {
            constexpr float kFreeFlyZoomMetersPerPx = 0.08f;
            // Drag up (dy < 0) -> dolly forward (zoom in); drag down (dy > 0) -> dolly backward.
            const float dollyDist = -zoomDy * kFreeFlyZoomMetersPerPx;
            float minY = -1.0e9f;
            if (motion.sample_terrain_height) {
                const auto& p = free_fly_.position();
                const auto& f = free_fly_.forward();
                const float g = motion.sample_terrain_height(
                    p[0] + f[0] * dollyDist,
                    p[2] + f[2] * dollyDist,
                    motion.terrain_user_data
                );
                if (std::isfinite(g)) {
                    minY = g + tp_config_.min_ground_clearance;
                }
            }
            free_fly_.dolly(dollyDist, minY);
        }
        return;
    }

    if (zoomDy != 0.0f) {
        constexpr float kOrbitZoomSensitivity = 0.004f;
        zoom_scale_ = std::clamp(
            zoom_scale_ * std::exp(zoomDy * kOrbitZoomSensitivity),
            tp_config_.min_zoom_scale,
            tp_config_.max_zoom_scale
        );
    }

    // Horizontal heading (ignore pitch/roll bumps).
    const std::array<float, 3> headingFwd = normalizeOrFallback(
        {vehicleForwardWorld[0], 0.0f, vehicleForwardWorld[2]},
        tp_heading_fwd_
    );
    tp_heading_fwd_ = headingFwd;
    // Left flank vector in right-handed Y-up: up x forward = (0,1,0) x (fx,0,fz) = (fz, 0, -fx).
    const std::array<float, 3> headingLeft{headingFwd[2], 0.0f, -headingFwd[0]};

    if (!std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        return;
    }
    const float clampedDt = (tp_config_.max_delta_seconds > 0.0f)
        ? std::min(deltaSeconds, tp_config_.max_delta_seconds)
        : deltaSeconds;

    // Reverse auto-flip hysteresis for FollowClose / FollowFar:
    // - Reverse trigger: reverse gear engaged (immediate) OR sustained v_fwd < -0.50 m/s for >= 0.20 s.
    // - Forward trigger: not in reverse gear AND (forward gear engaged OR sustained v_fwd > +0.50 m/s for >= 0.20 s).
    // - Inside the [-0.50, +0.50] m/s neutral deadband, hold previous side to avoid jitter.
    constexpr float kReverseSpeedThreshMps = 0.50f;
    constexpr float kReverseHoldSeconds = 0.20f;
    bool targetReverse = reverse_view_active_;
    bool immediateFlip = false;
    if (motion.reverse_gear_active) {
        targetReverse = true;
        immediateFlip = true;
    } else if (motion.signed_forward_speed_mps < -kReverseSpeedThreshMps) {
        targetReverse = true;
    } else if (motion.forward_gear_active) {
        targetReverse = false;
        immediateFlip = true;
    } else if (motion.signed_forward_speed_mps > kReverseSpeedThreshMps) {
        targetReverse = false;
    }

    if (targetReverse != reverse_view_active_) {
        if (immediateFlip) {
            reverse_view_active_ = targetReverse;
            reverse_pending_timer_ = 0.0f;
            reverse_pending_target_ = targetReverse;
        } else {
            if (reverse_pending_target_ != targetReverse) {
                reverse_pending_target_ = targetReverse;
                reverse_pending_timer_ = 0.0f;
            }
            reverse_pending_timer_ += clampedDt;
            if (reverse_pending_timer_ >= kReverseHoldSeconds) {
                reverse_view_active_ = targetReverse;
                reverse_pending_timer_ = 0.0f;
            }
        }
    } else {
        reverse_pending_timer_ = 0.0f;
        reverse_pending_target_ = reverse_view_active_;
    }

    // Smoothly arc around the vehicle's side (0 = behind, pi = in front looking backward)
    // so the camera never slices straight through the cab on reversal.
    constexpr float kPi = 3.14159265358979323846f;
    const float desiredOrbit = reverse_view_active_ ? kPi : 0.0f;
    const float orbitAlpha = 1.0f - std::exp(-5.0f * clampedDt);
    reverse_orbit_angle_rad_ += (desiredOrbit - reverse_orbit_angle_rad_) * orbitAlpha;

    std::array<float, 3> desiredPos = tp_position_;
    std::array<float, 3> desiredTarget{
        vehiclePosition[0],
        vehiclePosition[1] + tp_config_.target_height_offset,
        vehiclePosition[2]
    };

    if (mode_ == CameraMode::FollowClose || mode_ == CameraMode::FollowFar) {
        const float baseDist = (mode_ == CameraMode::FollowFar)
            ? (tp_config_.follow_distance * tp_config_.far_distance_mult)
            : tp_config_.follow_distance;
        const float baseHeight = (mode_ == CameraMode::FollowFar)
            ? (tp_config_.follow_height * tp_config_.far_height_mult)
            : tp_config_.follow_height;
        const float dist = std::max(tp_config_.min_vehicle_clearance_m, baseDist * zoom_scale_);
        const float height = std::max(tp_config_.min_ground_clearance, baseHeight * zoom_scale_);
        const float ca = std::cos(reverse_orbit_angle_rad_);
        const float sa = std::sin(reverse_orbit_angle_rad_);
        // At 0 rad: -headingFwd (behind); at pi/2: +headingLeft (arcs around side); at pi: +headingFwd (front).
        desiredPos = {
            vehiclePosition[0] + (-headingFwd[0] * ca + headingLeft[0] * sa) * dist,
            vehiclePosition[1] + height,
            vehiclePosition[2] + (-headingFwd[2] * ca + headingLeft[2] * sa) * dist
        };
    } else if (mode_ == CameraMode::SideLeft) {
        const float sideDist = std::max(tp_config_.min_side_clearance_m, tp_config_.side_distance * zoom_scale_);
        const float sideHeightScale = 1.0f + (zoom_scale_ - 1.0f) * 0.35f;
        const float sideHeight = std::max(tp_config_.min_ground_clearance, tp_config_.side_height * sideHeightScale);
        desiredPos = {
            vehiclePosition[0] + headingLeft[0] * sideDist,
            vehiclePosition[1] + sideHeight,
            vehiclePosition[2] + headingLeft[2] * sideDist
        };
        desiredTarget = {
            vehiclePosition[0],
            vehiclePosition[1] + tp_config_.target_height_offset,
            vehiclePosition[2]
        };
    } else if (mode_ == CameraMode::TopDown) {
        const float minTopH = std::max(8.0f, tp_config_.min_vehicle_clearance_m + 3.0f);
        const float topH = std::max(minTopH, tp_config_.top_down_height * zoom_scale_);
        desiredPos = {
            vehiclePosition[0],
            vehiclePosition[1] + topH,
            vehiclePosition[2]
        };
        desiredTarget = {
            vehiclePosition[0],
            vehiclePosition[1],
            vehiclePosition[2]
        };
    }

    if (motion.sample_terrain_height) {
        const float groundAtDesired = motion.sample_terrain_height(
            desiredPos[0],
            desiredPos[2],
            motion.terrain_user_data
        );
        if (std::isfinite(groundAtDesired)) {
            desiredPos[1] = std::max(desiredPos[1], groundAtDesired + tp_config_.min_ground_clearance);
        }
    }

    const float posAlpha = 1.0f - std::exp(-tp_config_.position_smoothing_hz * clampedDt);
    const float tgtAlpha = 1.0f - std::exp(-tp_config_.target_smoothing_hz * clampedDt);
    for (std::size_t i = 0; i < 3; ++i) {
        tp_position_[i] += (desiredPos[i] - tp_position_[i]) * posAlpha;
        tp_target_[i] += (desiredTarget[i] - tp_target_[i]) * tgtAlpha;
    }

    if (motion.sample_terrain_height) {
        const float groundAtCam = motion.sample_terrain_height(
            tp_position_[0],
            tp_position_[2],
            motion.terrain_user_data
        );
        if (std::isfinite(groundAtCam)) {
            tp_position_[1] = std::max(tp_position_[1], groundAtCam + tp_config_.min_ground_clearance);
        }
    }
}

CameraMode SceneCameraController::mode() const noexcept {
    return mode_;
}

const char* SceneCameraController::modeLabel() const noexcept {
    switch (mode_) {
        case CameraMode::FreeFly:     return "FREE FLY";
        case CameraMode::FollowClose: return "FOLLOW";
        case CameraMode::FollowFar:   return "FOLLOW FAR";
        case CameraMode::SideLeft:    return "SIDE LEFT";
        case CameraMode::TopDown:     return "TOP-DOWN";
    }
    return "FREE FLY";
}

bool SceneCameraController::isReverseViewActive() const noexcept {
    return reverse_view_active_;
}

float SceneCameraController::zoomScale() const noexcept {
    return zoom_scale_;
}

std::array<float, 16> SceneCameraController::viewMatrix() const noexcept {
    if (mode_ == CameraMode::FreeFly) {
        return free_fly_.viewMatrix();
    }
    if (mode_ == CameraMode::TopDown) {
        // Horizontal vehicle heading as up vector keeps lookAt strictly orthogonal (zero gimbal lock).
        return lookAt(tp_position_, tp_target_, tp_heading_fwd_);
    }
    return lookAt(tp_position_, tp_target_, free_fly_.worldUp());
}

std::array<float, 3> SceneCameraController::position() const noexcept {
    return (mode_ == CameraMode::FreeFly) ? free_fly_.position() : tp_position_;
}

std::array<float, 3> SceneCameraController::target() const noexcept {
    if (mode_ == CameraMode::FreeFly) {
        return {
            free_fly_.position()[0] + free_fly_.forward()[0],
            free_fly_.position()[1] + free_fly_.forward()[1],
            free_fly_.position()[2] + free_fly_.forward()[2]
        };
    }
    return tp_target_;
}

const ThirdPersonCameraConfig& SceneCameraController::thirdPersonConfig() const noexcept {
    return tp_config_;
}

} // namespace offroad::renderer
