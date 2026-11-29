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

} // namespace offroad::renderer
