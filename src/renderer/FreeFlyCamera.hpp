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
    float zoom_delta_y = 0.0f;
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
    void dolly(float forwardDistance, float minHeightY = -1.0e9f) noexcept;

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

enum class CameraMode {
    FreeFly,
    FollowClose,
    FollowFar,
    SideLeft,
    TopDown
};

struct ThirdPersonCameraConfig {
    float follow_distance = 9.5f;
    float follow_height = 3.2f;
    float target_height_offset = 1.1f;
    float far_distance_mult = 1.85f;
    float far_height_mult = 2.15f;
    float side_distance = 10.0f;
    float side_height = 2.2f;
    float top_down_height = 30.0f;
    float min_ground_clearance = 1.15f;
    float min_vehicle_clearance_m = 4.2f;
    float min_side_clearance_m = 3.2f;
    float min_zoom_scale = 0.40f;
    float max_zoom_scale = 2.60f;
    float position_smoothing_hz = 6.0f;
    float target_smoothing_hz = 10.0f;
    float max_delta_seconds = 0.1f;
};

struct CameraVehicleMotion {
    float signed_forward_speed_mps = 0.0f;
    bool reverse_gear_active = false;
    bool forward_gear_active = false;
    float (*sample_terrain_height)(float x, float z, void* user_data) = nullptr;
    void* terrain_user_data = nullptr;
};

/// Coordinates FreeFly and smoothed vehicle camera modes with seamless transitions.
class SceneCameraController {
public:
    explicit SceneCameraController(
        const FreeFlyCamera& initialFreeFly,
        const ThirdPersonCameraConfig& thirdPersonConfig = {}
    ) noexcept;

    void toggleMode() noexcept;
    void setMode(CameraMode mode) noexcept;
    void setFreeFlyLookAt(
        const std::array<float, 3>& position,
        const std::array<float, 3>& target
    ) noexcept;
    void setThirdPersonConfig(const ThirdPersonCameraConfig& config) noexcept;
    void reset() noexcept;

    void update(
        const FreeFlyCameraInput& freeFlyInput,
        const std::array<float, 3>& vehiclePosition,
        const std::array<float, 3>& vehicleForwardWorld,
        float deltaSeconds,
        const CameraVehicleMotion& motion = {}
    ) noexcept;

    [[nodiscard]] CameraMode mode() const noexcept;
    [[nodiscard]] const char* modeLabel() const noexcept;
    [[nodiscard]] bool isReverseViewActive() const noexcept;
    [[nodiscard]] float zoomScale() const noexcept;
    [[nodiscard]] std::array<float, 16> viewMatrix() const noexcept;
    [[nodiscard]] std::array<float, 3> position() const noexcept;
    [[nodiscard]] std::array<float, 3> target() const noexcept;
    [[nodiscard]] const ThirdPersonCameraConfig& thirdPersonConfig() const noexcept;

private:
    FreeFlyCamera initial_free_fly_;
    FreeFlyCamera free_fly_;
    ThirdPersonCameraConfig tp_config_{};
    CameraMode mode_ = CameraMode::FreeFly;
    std::array<float, 3> tp_position_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> tp_target_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> tp_heading_fwd_{0.0f, 0.0f, -1.0f};
    bool reverse_view_active_ = false;
    float reverse_pending_timer_ = 0.0f;
    bool reverse_pending_target_ = false;
    float reverse_orbit_angle_rad_ = 0.0f;
    float zoom_scale_ = 1.0f;
};

} // namespace offroad::renderer
