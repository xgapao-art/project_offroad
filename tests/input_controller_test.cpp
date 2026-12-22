#include "app/InputController.hpp"

#include <cmath>
#include <iostream>

namespace {

using offroad::app::InputController;
using offroad::app::RawContinuousSnapshot;
using offroad::app::RawToggleSnapshot;
using offroad::renderer::CameraMode;

int gFailures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++gFailures;
    }
}

} // namespace

int main() {
    InputController ctrl;

    // 1. Toggle dispatch in normal mode vs. benchmark mode suppression
    {
        RawToggleSnapshot raw{};
        raw.escape_key = true;
        raw.pause_toggle = true;
        raw.diagnostic_overlay_toggle = true;
        raw.camera_mode_toggle = true;
        raw.vehicle_switch = true;
        raw.scene_reset = true;
        raw.precipitation_key = 3;

        const auto normal = ctrl.processToggles(raw, false);
        check(!normal.benchmark_abort, "ESC does not set benchmark_abort outside benchmark");
        check(normal.toggle_pause && normal.toggle_diagnostic_overlay &&
              normal.toggle_camera_mode && normal.switch_vehicle && normal.reset_scene,
              "normal mode forwards gameplay toggle flags");
        check(normal.precipitation_key.has_value() && *normal.precipitation_key == 3,
              "normal mode forwards precipitation key");

        const auto bench = ctrl.processToggles(raw, true);
        check(bench.benchmark_abort, "ESC sets benchmark_abort during benchmark");
        check(!bench.toggle_pause && !bench.toggle_diagnostic_overlay &&
              !bench.toggle_camera_mode && !bench.switch_vehicle && !bench.reset_scene &&
              !bench.precipitation_key.has_value(),
              "benchmark mode suppresses all manual gameplay toggles");
    }

    // 2. Drive axes, Shift rising-edge low-range toggle, and reset()
    {
        RawContinuousSnapshot raw{};
        raw.window_focused = true;
        raw.has_keyboard_state = true;
        raw.key_w = true;
        raw.key_a = true;
        raw.key_lshift = true;
        raw.key_kp_plus = true;

        const auto a1 = ctrl.processContinuous(raw, false, CameraMode::FollowClose);
        check(std::abs(a1.drive_target - 1.0f) < 1.0e-6f, "W yields drive_target +1");
        check(std::abs(a1.steering_target - (-1.0f)) < 1.0e-6f, "A yields steering_target -1");
        check(a1.toggle_low_range, "Shift rising edge triggers low-range toggle");
        check(a1.update_temperature_active && a1.temp_increase_held && !a1.temp_decrease_held,
              "KP+ forwards temperature increase");

        // Holding Shift on subsequent frame does NOT re-trigger low-range
        const auto a2 = ctrl.processContinuous(raw, false, CameraMode::FollowClose);
        check(!a2.toggle_low_range, "holding Shift does not re-trigger low-range");

        // reset() clears prev_shift_down so a fresh press triggers again
        ctrl.reset();
        const auto a3 = ctrl.processContinuous(raw, false, CameraMode::FollowClose);
        check(a3.toggle_low_range, "reset() clears shift edge state");

        // Shift while moving Free-Fly camera does NOT toggle low-range (speed boost instead)
        ctrl.reset();
        RawContinuousSnapshot flyRaw = raw;
        flyRaw.key_up = true;
        const auto aFly = ctrl.processContinuous(flyRaw, false, CameraMode::FreeFly);
        check(aFly.camera_input.move_forward && aFly.camera_input.speed_boost,
              "FreeFly arrow + LShift drives camera boost");
        check(!aFly.toggle_low_range, "Shift during FreeFly movement suppresses low-range toggle");
    }

    // 3. LMB drag-to-Free-Fly threshold and RMB zoom first-frame jump suppression
    {
        ctrl.reset();
        RawContinuousSnapshot raw{};
        raw.window_focused = true;
        raw.has_keyboard_state = true;
        raw.lmb_mouse_look_active = true;
        raw.mouse_delta_x = 2.0f;
        raw.mouse_delta_y = 0.0f;

        // First 2 px drag (< 4 px threshold): does not detach
        const auto d1 = ctrl.processContinuous(raw, false, CameraMode::FollowClose);
        check(!d1.detach_to_free_fly, "LMB drag < 4 px does not detach FollowClose");

        // Second 2.5 px drag (cumulative 4.5 px >= 4 px): detaches with zero look spike
        raw.mouse_delta_x = 2.5f;
        const auto d2 = ctrl.processContinuous(raw, false, CameraMode::FollowClose);
        check(d2.detach_to_free_fly, "LMB drag >= 4 px detaches to FreeFly");
        check(d2.camera_input.look_delta_x == 0.0f && d2.camera_input.look_delta_y == 0.0f,
              "handoff frame suppresses look spike");

        // Now in FreeFly, subsequent LMB motion passes through directly
        raw.mouse_delta_x = 5.0f;
        raw.mouse_delta_y = -3.0f;
        const auto d3 = ctrl.processContinuous(raw, false, CameraMode::FreeFly);
        check(!d3.detach_to_free_fly, "already in FreeFly does not re-trigger detach");
        check(std::abs(d3.camera_input.look_delta_x - 5.0f) < 1.0e-6f &&
              std::abs(d3.camera_input.look_delta_y - (-3.0f)) < 1.0e-6f,
              "FreeFly passes LMB mouse look deltas");

        // RMB zoom skips first frame on button-down, then forwards dy
        raw.lmb_mouse_look_active = false;
        raw.rmb_mouse_zoom_active = true;
        raw.mouse_zoom_delta_y = 12.0f;
        const auto z1 = ctrl.processContinuous(raw, false, CameraMode::FollowClose);
        check(z1.camera_input.zoom_delta_y == 0.0f, "RMB first frame suppresses zoom jump");
        const auto z2 = ctrl.processContinuous(raw, false, CameraMode::FollowClose);
        check(std::abs(z2.camera_input.zoom_delta_y - 12.0f) < 1.0e-6f,
              "RMB subsequent frames pass zoom_delta_y");

        // Unfocused window resets drag/zoom state cleanly
        raw.window_focused = false;
        const auto un = ctrl.processContinuous(raw, false, CameraMode::FollowClose);
        check(!un.update_temperature_active && un.camera_input.zoom_delta_y == 0.0f,
              "unfocused window zeros continuous outputs");
    }

    if (gFailures == 0) {
        std::cout << "ALL INPUT CONTROLLER TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " INPUT CONTROLLER TEST(S) FAILED\n";
    return 1;
}
