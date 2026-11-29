#pragma once

#include <array>

namespace offroad::renderer {

struct FreeFlyCameraInput {
    bool move_forward = false;
    bool move_backward = false;
    bool strafe_left = false;
    bool strafe_right = false;
    bool speed_boost = false;
    float look_delta_x = 0.0f;
    float look_delta_y = 0.0f;
};

struct FreeFlyCameraConfig {
    float move_speed = 25.0f;
    float boost_multiplier = 3.0f;
    float look_sensitivity = 0.0025f;
    float max_delta_seconds = 0.1f;
};

class FreeFlyCamera {
public:
    [[nodiscard]]
    static FreeFlyCamera fromLookAt(
        const std::array<float, 3>& position,
        const std::array<float, 3>& target,
        const std::array<float, 3>& worldUp = {0.0f, 1.0f, 0.0f},
        const FreeFlyCameraConfig& config = {}
    ) noexcept;

    void update(const FreeFlyCameraInput& input, float deltaSeconds) noexcept;

    [[nodiscard]]
    std::array<float, 16> viewMatrix() const noexcept;

    [[nodiscard]]
    const std::array<float, 3>& position() const noexcept;

    [[nodiscard]]
    float yaw() const noexcept;

    [[nodiscard]]
    float pitch() const noexcept;

    [[nodiscard]]
    const std::array<float, 3>& forward() const noexcept;

    [[nodiscard]]
    const std::array<float, 3>& right() const noexcept;

    [[nodiscard]]
    const std::array<float, 3>& worldUp() const noexcept;

private:
    FreeFlyCamera(
        const std::array<float, 3>& position,
        float yaw,
        float pitch,
        const std::array<float, 3>& worldUp,
        const FreeFlyCameraConfig& config
    ) noexcept;

    void updateBasis() noexcept;

    std::array<float, 3> position_{0.0f, 0.0f, 0.0f};
    float yaw_ = 0.0f;
    float pitch_ = 0.0f;
    std::array<float, 3> forward_{0.0f, 0.0f, -1.0f};
    std::array<float, 3> right_{1.0f, 0.0f, 0.0f};
    std::array<float, 3> world_up_{0.0f, 1.0f, 0.0f};
    FreeFlyCameraConfig config_{};
};

} // namespace offroad::renderer
