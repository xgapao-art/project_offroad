#include "app/InputController.hpp"

#include <SDL3/SDL.h>

#include <cmath>

namespace offroad::app {

void InputController::reset() noexcept {
    prev_shift_down_ = false;
    was_lmb_mouse_look_down_ = false;
    lmb_drag_accum_px_ = 0.0f;
    was_rmb_zoom_down_ = false;
}

RawToggleSnapshot InputController::captureWindowToggles(offroad::platform::Window& window) noexcept {
    RawToggleSnapshot raw{};
    raw.escape_key = window.consumeEscapeKeyRequested();
    raw.pause_toggle = window.consumePauseToggleRequested();
    raw.controls_overlay_toggle = window.consumeControlsOverlayToggleRequested();
    raw.diagnostic_overlay_toggle = window.consumeDiagnosticOverlayToggleRequested();
    raw.placement_mode_toggle = window.consumePlacementModeToggleRequested();
    raw.camera_mode_toggle = window.consumeCameraModeToggleRequested();
    raw.frame_pacing_diag_toggle = window.consumeFramePacingDiagToggleRequested();
    raw.handbrake_toggle = window.consumeHandbrakeToggleRequested();
    raw.four_wheel_drive_toggle = window.consumeFourWheelDriveToggleRequested();
    raw.diff_lock_toggle = window.consumeDiffLockToggleRequested();
    raw.crouch_toggle = window.consumeCrouchToggleRequested();
    raw.vehicle_recover = window.consumeVehicleRecoverRequested();
    raw.vehicle_switch = window.consumeVehicleSwitchRequested();
    raw.scene_reset = window.consumeSceneResetRequested();
    raw.precipitation_key = window.consumePrecipitationKeyRequested();
    return raw;
}

RawContinuousSnapshot InputController::captureWindowContinuous(offroad::platform::Window& window) noexcept {
    RawContinuousSnapshot raw{};
    const auto [mouseDeltaX, mouseDeltaY] = window.consumeMouseDelta();
    raw.mouse_delta_x = mouseDeltaX;
    raw.mouse_delta_y = mouseDeltaY;
    raw.mouse_zoom_delta_y = window.consumeMouseZoomDeltaY();
    raw.window_focused = window.isFocused();
    raw.lmb_mouse_look_active = window.isMouseLookActive();
    raw.rmb_mouse_zoom_active = window.isMouseZoomActive();

    if (raw.window_focused) {
        const bool* keys = SDL_GetKeyboardState(nullptr);
        if (keys) {
            raw.has_keyboard_state = true;
            raw.key_w = keys[SDL_SCANCODE_W];
            raw.key_s = keys[SDL_SCANCODE_S];
            raw.key_a = keys[SDL_SCANCODE_A];
            raw.key_d = keys[SDL_SCANCODE_D];
            raw.key_up = keys[SDL_SCANCODE_UP];
            raw.key_down = keys[SDL_SCANCODE_DOWN];
            raw.key_left = keys[SDL_SCANCODE_LEFT];
            raw.key_right = keys[SDL_SCANCODE_RIGHT];
            raw.key_lshift = keys[SDL_SCANCODE_LSHIFT];
            raw.key_rshift = keys[SDL_SCANCODE_RSHIFT];
            raw.mod_shift = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
            raw.key_kp_plus = keys[SDL_SCANCODE_KP_PLUS];
            raw.key_kp_minus = keys[SDL_SCANCODE_KP_MINUS];
            raw.key_kp_1 = keys[SDL_SCANCODE_KP_1];
            raw.key_kp_2 = keys[SDL_SCANCODE_KP_2];
            raw.key_kp_3 = keys[SDL_SCANCODE_KP_3];
            raw.key_kp_4 = keys[SDL_SCANCODE_KP_4];
            raw.key_kp_6 = keys[SDL_SCANCODE_KP_6];
            raw.key_kp_7 = keys[SDL_SCANCODE_KP_7];
            raw.key_kp_8 = keys[SDL_SCANCODE_KP_8];
            raw.key_kp_9 = keys[SDL_SCANCODE_KP_9];
        }
    }
    return raw;
}

InputToggleActions InputController::processToggles(
    const RawToggleSnapshot& raw,
    bool benchmarkActive
) const noexcept {
    InputToggleActions actions{};
    if (benchmarkActive) {
        actions.benchmark_abort = raw.escape_key;
        return actions;
    }

    actions.escape_key = raw.escape_key;
    actions.toggle_pause = raw.pause_toggle;
    actions.toggle_controls_overlay = raw.controls_overlay_toggle;
    actions.toggle_diagnostic_overlay = raw.diagnostic_overlay_toggle;
    actions.toggle_placement_mode = raw.placement_mode_toggle;
    actions.toggle_camera_mode = raw.camera_mode_toggle;
    actions.toggle_frame_pacing_diag = raw.frame_pacing_diag_toggle;
    actions.toggle_handbrake = raw.handbrake_toggle;
    actions.toggle_four_wheel_drive = raw.four_wheel_drive_toggle;
    actions.toggle_diff_lock = raw.diff_lock_toggle;
    actions.toggle_crouch = raw.crouch_toggle;
    actions.recover_vehicle = raw.vehicle_recover;
    actions.switch_vehicle = raw.vehicle_switch;
    actions.reset_scene = raw.scene_reset;
    actions.precipitation_key = raw.precipitation_key;
    return actions;
}

InputContinuousActions InputController::processContinuous(
    const RawContinuousSnapshot& raw,
    bool benchmarkActive,
    offroad::renderer::CameraMode currentCameraMode
) noexcept {
    InputContinuousActions out{};
    if (benchmarkActive) {
        return out;
    }

    if (!raw.window_focused) {
        lmb_drag_accum_px_ = 0.0f;
        was_lmb_mouse_look_down_ = false;
        was_rmb_zoom_down_ = false;
        out.update_temperature_active = false;
        return out;
    }

    if (raw.has_keyboard_state) {
        out.update_temperature_active = true;
        out.temp_increase_held = raw.key_kp_plus;
        out.temp_decrease_held = raw.key_kp_minus;

        const bool freeFlyActive = (currentCameraMode == offroad::renderer::CameraMode::FreeFly);
        if (freeFlyActive) {
            out.camera_input.move_forward = raw.key_up;
            out.camera_input.move_backward = raw.key_down;
            out.camera_input.strafe_left = raw.key_left;
            out.camera_input.strafe_right = raw.key_right;
            out.camera_input.speed_boost = raw.key_lshift;
        }
        const bool freeFlyCameraMoving = freeFlyActive &&
            (out.camera_input.move_forward || out.camera_input.move_backward ||
             out.camera_input.strafe_left || out.camera_input.strafe_right);
        const bool shiftDown = raw.key_lshift || raw.key_rshift || raw.mod_shift;
        if (shiftDown && !prev_shift_down_ && !freeFlyCameraMoving) {
            out.toggle_low_range = true;
        }
        prev_shift_down_ = shiftDown;

        out.steering_target = (raw.key_d ? 1.0f : 0.0f) - (raw.key_a ? 1.0f : 0.0f);
        out.drive_target = (raw.key_w ? 1.0f : 0.0f) - (raw.key_s ? 1.0f : 0.0f);

        out.placement_move_dir[0] = (raw.key_kp_6 ? 1.0f : 0.0f) - (raw.key_kp_4 ? 1.0f : 0.0f);
        out.placement_move_dir[1] = (raw.key_kp_7 ? 1.0f : 0.0f) - (raw.key_kp_9 ? 1.0f : 0.0f);
        out.placement_move_dir[2] = (raw.key_kp_2 ? 1.0f : 0.0f) - (raw.key_kp_8 ? 1.0f : 0.0f);
        out.placement_yaw_dir = (raw.key_kp_1 ? 1.0f : 0.0f) - (raw.key_kp_3 ? 1.0f : 0.0f);
    }

    if (raw.lmb_mouse_look_active) {
        if (!was_lmb_mouse_look_down_) {
            lmb_drag_accum_px_ = 0.0f;
        }
        if (currentCameraMode != offroad::renderer::CameraMode::FreeFly) {
            lmb_drag_accum_px_ += std::hypot(raw.mouse_delta_x, raw.mouse_delta_y);
            if (lmb_drag_accum_px_ >= kLmbDetachThresholdPx) {
                out.detach_to_free_fly = true;
                lmb_drag_accum_px_ = 0.0f;
                out.camera_input.look_delta_x = 0.0f;
                out.camera_input.look_delta_y = 0.0f;
            }
        } else {
            out.camera_input.look_delta_x = raw.mouse_delta_x;
            out.camera_input.look_delta_y = raw.mouse_delta_y;
        }
    } else {
        lmb_drag_accum_px_ = 0.0f;
    }
    was_lmb_mouse_look_down_ = raw.lmb_mouse_look_active;

    if (raw.rmb_mouse_zoom_active) {
        if (was_rmb_zoom_down_) {
            out.camera_input.zoom_delta_y = raw.mouse_zoom_delta_y;
        }
    }
    was_rmb_zoom_down_ = raw.rmb_mouse_zoom_active;

    return out;
}

InputToggleActions InputController::pollWindowToggles(
    offroad::platform::Window& window,
    bool benchmarkActive
) const noexcept {
    return processToggles(captureWindowToggles(window), benchmarkActive);
}

InputContinuousActions InputController::pollWindowContinuous(
    offroad::platform::Window& window,
    bool benchmarkActive,
    offroad::renderer::CameraMode currentCameraMode
) noexcept {
    return processContinuous(captureWindowContinuous(window), benchmarkActive, currentCameraMode);
}

} // namespace offroad::app
