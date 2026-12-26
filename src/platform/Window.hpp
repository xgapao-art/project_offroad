#pragma once

#include "core/Config.hpp"

#include <optional>
#include <string>
#include <utility>
#include <vector>

struct SDL_Window;
union SDL_Event;

namespace offroad::platform {

enum class WindowMode {
    Windowed,
    Fullscreen,
    Borderless
};

[[nodiscard]]
const char* toString(WindowMode mode) noexcept;

struct WindowDiagnostics {
    std::string title;
    int requested_width = 0;
    int requested_height = 0;
    int actual_width = 0;
    int actual_height = 0;
    int pixel_width = 0;
    int pixel_height = 0;
    int requested_monitor = 0;
    unsigned int display_id = 0;
    std::string display_name;
    std::string video_driver;
    WindowMode mode = WindowMode::Windowed;
};

class Window {
public:
    [[nodiscard]]
    static std::optional<Window> create(
        const offroad::core::DisplayConfig& config,
        std::string& error,
        std::vector<std::string>& warnings
    );

    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    Window(Window&& other) noexcept;
    Window& operator=(Window&& other) noexcept;

    void waitAndProcessEvents();
    void waitEventsTimeout(int timeoutMs);
    void pollEvents();

    using RawEventCallback = void (*)(const SDL_Event& event, void* userData);
    void setRawEventCallback(RawEventCallback callback, void* userData) noexcept;
    void setSuppressGameplayInput(bool suppress) noexcept;

    [[nodiscard]]
    bool shouldClose() const noexcept;

    [[nodiscard]]
    bool isMinimized() const noexcept;

    [[nodiscard]]
    bool consumeFramebufferResized() noexcept;

    [[nodiscard]]
    bool consumePauseToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeControlsOverlayToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeDiagnosticOverlayToggleRequested() noexcept;

    [[nodiscard]]
    bool consumePlacementModeToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeSceneResetRequested() noexcept;

    [[nodiscard]]
    bool consumeVehicleRecoverRequested() noexcept;

    [[nodiscard]]
    bool consumeCameraModeToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeHandbrakeToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeFourWheelDriveToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeDiffLockToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeCrouchToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeFramePacingDiagToggleRequested() noexcept;

    [[nodiscard]]
    bool consumeVehicleSwitchRequested() noexcept;

    [[nodiscard]]
    bool consumeEscapeKeyRequested() noexcept;

    /// Returns 0..4 for SDL_SCANCODE_1..5 (Auto levels 0-4), 5 for SDL_SCANCODE_6 (Hail mode).
    [[nodiscard]]
    std::optional<int> consumePrecipitationKeyRequested() noexcept;

    [[nodiscard]]
    bool isFocused() const noexcept;

    [[nodiscard]]
    bool isMouseLookActive() const noexcept;

    [[nodiscard]]
    bool isMouseZoomActive() const noexcept;

    [[nodiscard]]
    std::pair<float, float> consumeMouseDelta() noexcept;

    [[nodiscard]]
    float consumeMouseZoomDeltaY() noexcept;

    [[nodiscard]]
    std::pair<int, int> drawableSize() const noexcept;

    [[nodiscard]]
    const std::string& lastError() const noexcept;

    [[nodiscard]]
    WindowDiagnostics diagnostics() const;

    [[nodiscard]]
    bool applyDisplayConfig(
        const offroad::core::DisplayConfig& config,
        std::string& error
    );

    [[nodiscard]]
    SDL_Window* nativeHandle() const noexcept;

private:
    Window(
        SDL_Window* window,
        bool owns_video_subsystem,
        std::string video_driver,
        WindowMode mode,
        int requested_width,
        int requested_height,
        int requested_monitor
    ) noexcept;

    void release() noexcept;
    void setMouseLookActive(bool active) noexcept;
    void setMouseZoomActive(bool active) noexcept;
    void processEvent(const SDL_Event& event);

    SDL_Window* window_ = nullptr;
    bool owns_video_subsystem_ = false;
    bool should_close_ = false;
    bool minimized_ = false;
    bool framebuffer_resized_ = false;
    bool pause_toggle_requested_ = false;
    bool controls_overlay_toggle_requested_ = false;
    bool diagnostic_overlay_toggle_requested_ = false;
    bool placement_mode_toggle_requested_ = false;
    bool scene_reset_requested_ = false;
    bool vehicle_recover_requested_ = false;
    bool camera_mode_toggle_requested_ = false;
    bool handbrake_toggle_requested_ = false;
    bool four_wheel_drive_toggle_requested_ = false;
    bool diff_lock_toggle_requested_ = false;
    bool crouch_toggle_requested_ = false;
    bool frame_pacing_diag_toggle_requested_ = false;
    bool vehicle_switch_requested_ = false;
    bool escape_key_requested_ = false;
    std::optional<int> precipitation_key_requested_{};
    bool focused_ = true;
    bool mouse_look_active_ = false;
    bool mouse_zoom_active_ = false;
    float mouse_delta_x_ = 0.0f;
    float mouse_delta_y_ = 0.0f;
    float mouse_zoom_delta_y_ = 0.0f;
    bool suppress_gameplay_input_ = false;
    RawEventCallback raw_event_callback_ = nullptr;
    void* raw_event_user_data_ = nullptr;
    std::string last_error_;
    std::string video_driver_;
    WindowMode mode_ = WindowMode::Windowed;
    int requested_width_ = 0;
    int requested_height_ = 0;
    int requested_monitor_ = 0;
};

} // namespace offroad::platform
