#pragma once

#include "platform/Window.hpp"
#include "renderer/FreeFlyCamera.hpp"

#include <array>
#include <optional>

namespace offroad::app {

struct RawToggleSnapshot {
    bool escape_key = false;
    bool pause_toggle = false;
    bool controls_overlay_toggle = false;
    bool diagnostic_overlay_toggle = false;
    bool placement_mode_toggle = false;
    bool camera_mode_toggle = false;
    bool frame_pacing_diag_toggle = false;
    bool handbrake_toggle = false;
    bool four_wheel_drive_toggle = false;
    bool diff_lock_toggle = false;
    bool crouch_toggle = false;
    bool vehicle_recover = false;
    bool vehicle_switch = false;
    bool scene_reset = false;
    std::optional<int> precipitation_key{};
};

struct InputToggleActions {
    bool benchmark_abort = false;
    bool escape_key = false;
    bool toggle_pause = false;
    bool toggle_controls_overlay = false;
    bool toggle_diagnostic_overlay = false;
    bool toggle_placement_mode = false;
    bool toggle_camera_mode = false;
    bool toggle_frame_pacing_diag = false;
    bool toggle_handbrake = false;
    bool toggle_four_wheel_drive = false;
    bool toggle_diff_lock = false;
    bool toggle_crouch = false;
    bool recover_vehicle = false;
    bool switch_vehicle = false;
    bool reset_scene = false;
    std::optional<int> precipitation_key{};
};

struct RawContinuousSnapshot {
    bool window_focused = false;
    bool has_keyboard_state = false;

    bool key_w = false;
    bool key_s = false;
    bool key_a = false;
    bool key_d = false;
    bool key_up = false;
    bool key_down = false;
    bool key_left = false;
    bool key_right = false;
    bool key_lshift = false;
    bool key_rshift = false;
    bool mod_shift = false;
    bool key_kp_plus = false;
    bool key_kp_minus = false;
    bool key_kp_1 = false;
    bool key_kp_2 = false;
    bool key_kp_3 = false;
    bool key_kp_4 = false;
    bool key_kp_6 = false;
    bool key_kp_7 = false;
    bool key_kp_8 = false;
    bool key_kp_9 = false;

    bool lmb_mouse_look_active = false;
    bool rmb_mouse_zoom_active = false;
    float mouse_delta_x = 0.0f;
    float mouse_delta_y = 0.0f;
    float mouse_zoom_delta_y = 0.0f;
};

struct InputContinuousActions {
    offroad::renderer::FreeFlyCameraInput camera_input{};
    bool detach_to_free_fly = false;
    bool toggle_low_range = false;
    bool temp_increase_held = false;
    bool temp_decrease_held = false;
    bool update_temperature_active = false;
    float steering_target = 0.0f;
    float drive_target = 0.0f;
    std::array<float, 3> placement_move_dir{0.0f, 0.0f, 0.0f};
    float placement_yaw_dir = 0.0f;
};

/// Centralizes gameplay hotkey consumption, benchmark suppression, driving axes,
/// Shift rising-edge low-range toggle, LMB drag-to-Free-Fly detachment, and RMB zoom state.
class InputController {
public:
    static constexpr float kLmbDetachThresholdPx = 4.0f;

    /// Resets edge-triggered & drag-accumulation state (e.g. on scene reset).
    void reset() noexcept;

    /// Drains one-shot gameplay toggle flags from `Window`.
    [[nodiscard]] static RawToggleSnapshot captureWindowToggles(offroad::platform::Window& window) noexcept;

    /// Captures live keyboard, mouse delta, and focus state from `Window` and SDL3.
    [[nodiscard]] static RawContinuousSnapshot captureWindowContinuous(offroad::platform::Window& window) noexcept;

    /// Translates raw one-shot toggles into gameplay actions (suppressing manual toggles during benchmarks).
    [[nodiscard]] InputToggleActions processToggles(
        const RawToggleSnapshot& raw,
        bool benchmarkActive
    ) const noexcept;

    /// Translates continuous keyboard/mouse state into driving, camera, placement, and temperature actions.
    [[nodiscard]] InputContinuousActions processContinuous(
        const RawContinuousSnapshot& raw,
        bool benchmarkActive,
        offroad::renderer::CameraMode currentCameraMode
    ) noexcept;

    /// Convenience wrapper capturing & processing toggles directly from `Window`.
    [[nodiscard]] InputToggleActions pollWindowToggles(
        offroad::platform::Window& window,
        bool benchmarkActive
    ) const noexcept;

    /// Convenience wrapper capturing & processing continuous input directly from `Window`.
    [[nodiscard]] InputContinuousActions pollWindowContinuous(
        offroad::platform::Window& window,
        bool benchmarkActive,
        offroad::renderer::CameraMode currentCameraMode
    ) noexcept;

private:
    bool prev_shift_down_ = false;
    bool was_lmb_mouse_look_down_ = false;
    float lmb_drag_accum_px_ = 0.0f;
    bool was_rmb_zoom_down_ = false;
};

} // namespace offroad::app
