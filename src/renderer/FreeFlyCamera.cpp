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
    setMode(mode_ == CameraMode::FreeFly ? CameraMode::ThirdPerson : CameraMode::FreeFly);
}

void SceneCameraController::setThirdPersonConfig(const ThirdPersonCameraConfig& config) noexcept {
    tp_config_ = config;
}

void SceneCameraController::setMode(CameraMode mode) noexcept {
    if (mode_ == mode) {
        return;
    }
    if (mode == CameraMode::ThirdPerson) {
        // Seed third-person pose from current FreeFly pose for a smooth transition.
        tp_position_ = free_fly_.position();
        tp_target_ = {
            free_fly_.position()[0] + free_fly_.forward()[0] * tp_config_.follow_distance,
            free_fly_.position()[1] + free_fly_.forward()[1] * tp_config_.follow_distance,
            free_fly_.position()[2] + free_fly_.forward()[2] * tp_config_.follow_distance
        };
    } else {
        // Preserve current third-person pose when returning to FreeFlyCamera.
        free_fly_ = FreeFlyCamera::fromLookAt(
            tp_position_,
            tp_target_,
            free_fly_.worldUp()
        );
    }
    mode_ = mode;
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
}

void SceneCameraController::update(
    const FreeFlyCameraInput& freeFlyInput,
    const std::array<float, 3>& vehiclePosition,
    const std::array<float, 3>& vehicleForwardWorld,
    float deltaSeconds
) noexcept {
    if (mode_ == CameraMode::FreeFly) {
        free_fly_.update(freeFlyInput, deltaSeconds);
        return;
    }

    // ThirdPerson mode: follow horizontal vehicle heading smoothly (ignore pitch/roll bumps).
    const std::array<float, 3> headingFwd = normalizeOrFallback(
        {vehicleForwardWorld[0], 0.0f, vehicleForwardWorld[2]},
        {0.0f, 0.0f, -1.0f}
    );
    const std::array<float, 3> desiredPos{
        vehiclePosition[0] - headingFwd[0] * tp_config_.follow_distance,
        vehiclePosition[1] + tp_config_.follow_height,
        vehiclePosition[2] - headingFwd[2] * tp_config_.follow_distance
    };
    const std::array<float, 3> desiredTarget{
        vehiclePosition[0],
        vehiclePosition[1] + tp_config_.target_height_offset,
        vehiclePosition[2]
    };

    if (!std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        return;
    }
    const float clampedDt = (tp_config_.max_delta_seconds > 0.0f)
        ? std::min(deltaSeconds, tp_config_.max_delta_seconds)
        : deltaSeconds;

    const float posAlpha = 1.0f - std::exp(-tp_config_.position_smoothing_hz * clampedDt);
    const float tgtAlpha = 1.0f - std::exp(-tp_config_.target_smoothing_hz * clampedDt);
    for (std::size_t i = 0; i < 3; ++i) {
        tp_position_[i] += (desiredPos[i] - tp_position_[i]) * posAlpha;
        tp_target_[i] += (desiredTarget[i] - tp_target_[i]) * tgtAlpha;
    }
}

CameraMode SceneCameraController::mode() const noexcept {
    return mode_;
}

const char* SceneCameraController::modeLabel() const noexcept {
    return (mode_ == CameraMode::ThirdPerson) ? "FOLLOW" : "FREE-FLY";
}

std::array<float, 16> SceneCameraController::viewMatrix() const noexcept {
    if (mode_ == CameraMode::FreeFly) {
        return free_fly_.viewMatrix();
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
