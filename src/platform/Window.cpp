#include "platform/Window.hpp"

#include <SDL3/SDL.h>

#include <memory>
#include <string_view>
#include <utility>

namespace offroad::platform {

namespace {

constexpr const char* kWindowTitle = "Project Offroad";

struct SdlVideoInitGuard {
    bool active = false;

    ~SdlVideoInitGuard() {
        if (active) {
            SDL_QuitSubSystem(SDL_INIT_VIDEO);
        }
    }

    bool releaseOwnership() noexcept {
        const bool wasActive = active;
        active = false;
        return wasActive;
    }
};

SDL_DisplayID selectDisplay(
    int requestedMonitor,
    std::vector<std::string>& warnings
) {
    int count = 0;
    std::unique_ptr<SDL_DisplayID[], decltype(&SDL_free)> displays(
        SDL_GetDisplays(&count),
        &SDL_free
    );

    if (!displays || count <= 0) {
        warnings.emplace_back(
            std::string("Failed to enumerate displays (") + SDL_GetError() +
            "); falling back to primary display."
        );
        return SDL_GetPrimaryDisplay();
    }

    if (requestedMonitor >= 0 && requestedMonitor < count) {
        return displays[requestedMonitor];
    }

    warnings.emplace_back(
        "Configured monitor index " + std::to_string(requestedMonitor) +
        " is unavailable (detected " + std::to_string(count) +
        " display(s)); falling back to primary display."
    );

    const SDL_DisplayID primary = SDL_GetPrimaryDisplay();
    if (primary != 0) {
        return primary;
    }

    return displays[0];
}

} // namespace

const char* toString(WindowMode mode) noexcept {
    switch (mode) {
        case WindowMode::Windowed: return "windowed";
        case WindowMode::Fullscreen: return "fullscreen";
        case WindowMode::Borderless: return "borderless";
    }
    return "windowed";
}

std::optional<Window> Window::create(
    const offroad::core::DisplayConfig& config,
    std::string& error,
    std::vector<std::string>& warnings
) {
    SdlVideoInitGuard videoGuard;
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        error = std::string("SDL_InitSubSystem(SDL_INIT_VIDEO) failed: ") + SDL_GetError();
        return std::nullopt;
    }
    videoGuard.active = true;

    WindowMode mode = WindowMode::Windowed;
    if (config.fullscreen && config.borderless) {
        warnings.emplace_back(
            "Both 'fullscreen' and 'borderless' are enabled; fullscreen takes precedence."
        );
        mode = WindowMode::Fullscreen;
    } else if (config.fullscreen) {
        mode = WindowMode::Fullscreen;
    } else if (config.borderless) {
        mode = WindowMode::Borderless;
    }

    const SDL_DisplayID targetDisplay = selectDisplay(config.monitor, warnings);

    const SDL_PropertiesID props = SDL_CreateProperties();
    if (props == 0) {
        error = std::string("SDL_CreateProperties failed: ") + SDL_GetError();
        return std::nullopt;
    }

    struct PropertiesGuard {
        SDL_PropertiesID id = 0;
        ~PropertiesGuard() {
            if (id != 0) {
                SDL_DestroyProperties(id);
            }
        }
    } propsGuard{props};

    auto setProperty = [&error](bool ok, const char* name) -> bool {
        if (!ok) {
            error = std::string("Failed to set window property '") + name + "': " + SDL_GetError();
            return false;
        }
        return true;
    };

    if (!setProperty(SDL_SetStringProperty(props, SDL_PROP_WINDOW_CREATE_TITLE_STRING, kWindowTitle),
                     SDL_PROP_WINDOW_CREATE_TITLE_STRING) ||
        !setProperty(SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, config.width),
                     SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER) ||
        !setProperty(SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, config.height),
                     SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER) ||
        !setProperty(SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_VULKAN_BOOLEAN, true),
                     SDL_PROP_WINDOW_CREATE_VULKAN_BOOLEAN) ||
        !setProperty(SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_RESIZABLE_BOOLEAN,
                                            mode != WindowMode::Fullscreen),
                     SDL_PROP_WINDOW_CREATE_RESIZABLE_BOOLEAN) ||
        !setProperty(SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_FULLSCREEN_BOOLEAN,
                                            mode == WindowMode::Fullscreen),
                     SDL_PROP_WINDOW_CREATE_FULLSCREEN_BOOLEAN) ||
        !setProperty(SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_BORDERLESS_BOOLEAN,
                                            mode == WindowMode::Borderless),
                     SDL_PROP_WINDOW_CREATE_BORDERLESS_BOOLEAN)) {
        return std::nullopt;
    }

    if (mode == WindowMode::Fullscreen && targetDisplay != 0) {
        if (!setProperty(SDL_SetNumberProperty(
                             props,
                             SDL_PROP_WINDOW_CREATE_X_NUMBER,
                             static_cast<Sint64>(SDL_WINDOWPOS_CENTERED_DISPLAY(targetDisplay))),
                         SDL_PROP_WINDOW_CREATE_X_NUMBER) ||
            !setProperty(SDL_SetNumberProperty(
                             props,
                             SDL_PROP_WINDOW_CREATE_Y_NUMBER,
                             static_cast<Sint64>(SDL_WINDOWPOS_CENTERED_DISPLAY(targetDisplay))),
                         SDL_PROP_WINDOW_CREATE_Y_NUMBER)) {
            return std::nullopt;
        }
    }

    const char* rawVideoDriver = SDL_GetCurrentVideoDriver();
    std::string videoDriver = rawVideoDriver ? rawVideoDriver : "";

    if (mode == WindowMode::Borderless && videoDriver == "wayland") {
        warnings.emplace_back(
            "Borderless window on Wayland with SDL_WINDOW_VULKAN may remain invisible "
            "until a Vulkan swapchain presents its first frame."
        );
    }

    SDL_Window* rawWindow = SDL_CreateWindowWithProperties(props);
    if (!rawWindow) {
        error = std::string("SDL_CreateWindowWithProperties failed: ") + SDL_GetError();
        return std::nullopt;
    }

    return Window(
        rawWindow,
        videoGuard.releaseOwnership(),
        std::move(videoDriver),
        mode,
        config.width,
        config.height,
        config.monitor
    );
}

Window::Window(
    SDL_Window* window,
    bool owns_video_subsystem,
    std::string video_driver,
    WindowMode mode,
    int requested_width,
    int requested_height,
    int requested_monitor
) noexcept
    : window_(window)
    , owns_video_subsystem_(owns_video_subsystem)
    , video_driver_(std::move(video_driver))
    , mode_(mode)
    , requested_width_(requested_width)
    , requested_height_(requested_height)
    , requested_monitor_(requested_monitor) {
    if (window_) {
        focused_ = (SDL_GetWindowFlags(window_) & SDL_WINDOW_INPUT_FOCUS) != 0;
    }
}

Window::~Window() {
    release();
}

Window::Window(Window&& other) noexcept
    : window_(std::exchange(other.window_, nullptr))
    , owns_video_subsystem_(std::exchange(other.owns_video_subsystem_, false))
    , should_close_(std::exchange(other.should_close_, false))
    , minimized_(std::exchange(other.minimized_, false))
    , framebuffer_resized_(std::exchange(other.framebuffer_resized_, false))
    , pause_toggle_requested_(std::exchange(other.pause_toggle_requested_, false))
    , controls_overlay_toggle_requested_(std::exchange(other.controls_overlay_toggle_requested_, false))
    , diagnostic_overlay_toggle_requested_(std::exchange(other.diagnostic_overlay_toggle_requested_, false))
    , placement_mode_toggle_requested_(std::exchange(other.placement_mode_toggle_requested_, false))
    , scene_reset_requested_(std::exchange(other.scene_reset_requested_, false))
    , vehicle_recover_requested_(std::exchange(other.vehicle_recover_requested_, false))
    , camera_mode_toggle_requested_(std::exchange(other.camera_mode_toggle_requested_, false))
    , handbrake_toggle_requested_(std::exchange(other.handbrake_toggle_requested_, false))
    , four_wheel_drive_toggle_requested_(std::exchange(other.four_wheel_drive_toggle_requested_, false))
    , diff_lock_toggle_requested_(std::exchange(other.diff_lock_toggle_requested_, false))
    , crouch_toggle_requested_(std::exchange(other.crouch_toggle_requested_, false))
    , frame_pacing_diag_toggle_requested_(std::exchange(other.frame_pacing_diag_toggle_requested_, false))
    , vehicle_switch_requested_(std::exchange(other.vehicle_switch_requested_, false))
    , escape_key_requested_(std::exchange(other.escape_key_requested_, false))
    , precipitation_key_requested_(std::exchange(other.precipitation_key_requested_, std::nullopt))
    , focused_(std::exchange(other.focused_, false))
    , mouse_look_active_(std::exchange(other.mouse_look_active_, false))
    , mouse_zoom_active_(std::exchange(other.mouse_zoom_active_, false))
    , mouse_delta_x_(std::exchange(other.mouse_delta_x_, 0.0f))
    , mouse_delta_y_(std::exchange(other.mouse_delta_y_, 0.0f))
    , mouse_zoom_delta_y_(std::exchange(other.mouse_zoom_delta_y_, 0.0f))
    , last_error_(std::move(other.last_error_))
    , video_driver_(std::move(other.video_driver_))
    , mode_(other.mode_)
    , requested_width_(other.requested_width_)
    , requested_height_(other.requested_height_)
    , requested_monitor_(other.requested_monitor_) {}

Window& Window::operator=(Window&& other) noexcept {
    if (this != &other) {
        release();
        window_ = std::exchange(other.window_, nullptr);
        owns_video_subsystem_ = std::exchange(other.owns_video_subsystem_, false);
        should_close_ = std::exchange(other.should_close_, false);
        minimized_ = std::exchange(other.minimized_, false);
        framebuffer_resized_ = std::exchange(other.framebuffer_resized_, false);
        pause_toggle_requested_ = std::exchange(other.pause_toggle_requested_, false);
        controls_overlay_toggle_requested_ = std::exchange(other.controls_overlay_toggle_requested_, false);
        diagnostic_overlay_toggle_requested_ = std::exchange(other.diagnostic_overlay_toggle_requested_, false);
        placement_mode_toggle_requested_ = std::exchange(other.placement_mode_toggle_requested_, false);
        scene_reset_requested_ = std::exchange(other.scene_reset_requested_, false);
        vehicle_recover_requested_ = std::exchange(other.vehicle_recover_requested_, false);
        camera_mode_toggle_requested_ = std::exchange(other.camera_mode_toggle_requested_, false);
        handbrake_toggle_requested_ = std::exchange(other.handbrake_toggle_requested_, false);
        four_wheel_drive_toggle_requested_ = std::exchange(other.four_wheel_drive_toggle_requested_, false);
        diff_lock_toggle_requested_ = std::exchange(other.diff_lock_toggle_requested_, false);
        crouch_toggle_requested_ = std::exchange(other.crouch_toggle_requested_, false);
        vehicle_switch_requested_ = std::exchange(other.vehicle_switch_requested_, false);
        escape_key_requested_ = std::exchange(other.escape_key_requested_, false);
        frame_pacing_diag_toggle_requested_ = std::exchange(other.frame_pacing_diag_toggle_requested_, false);
        precipitation_key_requested_ = std::exchange(other.precipitation_key_requested_, std::nullopt);
        focused_ = std::exchange(other.focused_, false);
        mouse_look_active_ = std::exchange(other.mouse_look_active_, false);
        mouse_zoom_active_ = std::exchange(other.mouse_zoom_active_, false);
        mouse_delta_x_ = std::exchange(other.mouse_delta_x_, 0.0f);
        mouse_delta_y_ = std::exchange(other.mouse_delta_y_, 0.0f);
        mouse_zoom_delta_y_ = std::exchange(other.mouse_zoom_delta_y_, 0.0f);
        last_error_ = std::move(other.last_error_);
        video_driver_ = std::move(other.video_driver_);
        mode_ = other.mode_;
        requested_width_ = other.requested_width_;
        requested_height_ = other.requested_height_;
        requested_monitor_ = other.requested_monitor_;
    }
    return *this;
}

void Window::release() noexcept {
    setMouseLookActive(false);
    if (window_) {
        SDL_DestroyWindow(window_);
        window_ = nullptr;
    }
    if (owns_video_subsystem_) {
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        owns_video_subsystem_ = false;
    }
}

void Window::setMouseLookActive(bool active) noexcept {
    if (mouse_look_active_ == active) {
        return;
    }
    mouse_look_active_ = active;
    mouse_delta_x_ = 0.0f;
    mouse_delta_y_ = 0.0f;
    if (window_) {
        SDL_SetWindowRelativeMouseMode(window_, mouse_look_active_ || mouse_zoom_active_);
    }
}

void Window::setMouseZoomActive(bool active) noexcept {
    if (mouse_zoom_active_ == active) {
        return;
    }
    mouse_zoom_active_ = active;
    mouse_zoom_delta_y_ = 0.0f;
    if (window_) {
        SDL_SetWindowRelativeMouseMode(window_, mouse_look_active_ || mouse_zoom_active_);
    }
}

void Window::processEvent(const SDL_Event& event) {
    const SDL_WindowID windowId = window_ ? SDL_GetWindowID(window_) : 0;
    if (raw_event_callback_ != nullptr) {
        raw_event_callback_(event, raw_event_user_data_);
    }
    if (suppress_gameplay_input_ &&
        (event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_KEY_UP ||
         event.type == SDL_EVENT_MOUSE_BUTTON_DOWN || event.type == SDL_EVENT_MOUSE_BUTTON_UP ||
         event.type == SDL_EVENT_MOUSE_MOTION || event.type == SDL_EVENT_MOUSE_WHEEL)) {
        if (event.type == SDL_EVENT_KEY_DOWN &&
            event.key.key == SDLK_F4 && (event.key.mod & SDL_KMOD_ALT) != 0) {
            should_close_ = true;
        }
        return;
    }

    switch (event.type) {
        case SDL_EVENT_QUIT:
            should_close_ = true;
            break;
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            if (event.window.windowID == windowId) {
                should_close_ = true;
            }
            break;
        case SDL_EVENT_WINDOW_MINIMIZED:
            if (event.window.windowID == windowId) {
                minimized_ = true;
                setMouseLookActive(false);
                setMouseZoomActive(false);
            }
            break;
        case SDL_EVENT_WINDOW_FOCUS_GAINED:
            if (event.window.windowID == windowId) {
                focused_ = true;
            }
            break;
        case SDL_EVENT_WINDOW_FOCUS_LOST:
            if (event.window.windowID == windowId) {
                focused_ = false;
                setMouseLookActive(false);
                setMouseZoomActive(false);
            }
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            if (event.button.windowID == windowId && focused_) {
                if (event.button.button == SDL_BUTTON_LEFT) {
                    setMouseLookActive(true);
                } else if (event.button.button == SDL_BUTTON_RIGHT) {
                    setMouseZoomActive(true);
                }
            }
            break;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (event.button.windowID == windowId) {
                if (event.button.button == SDL_BUTTON_LEFT) {
                    setMouseLookActive(false);
                } else if (event.button.button == SDL_BUTTON_RIGHT) {
                    setMouseZoomActive(false);
                }
            }
            break;
        case SDL_EVENT_MOUSE_MOTION:
            if (event.motion.windowID == windowId && focused_) {
                if (mouse_look_active_) {
                    mouse_delta_x_ += event.motion.xrel;
                    mouse_delta_y_ += event.motion.yrel;
                }
                if (mouse_zoom_active_) {
                    mouse_zoom_delta_y_ += event.motion.yrel;
                }
            }
            break;
        case SDL_EVENT_WINDOW_RESTORED:
            if (event.window.windowID == windowId) {
                minimized_ = false;
                framebuffer_resized_ = true;
            }
            break;
        case SDL_EVENT_WINDOW_RESIZED:
        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
            if (event.window.windowID == windowId) {
                const auto [w, h] = drawableSize();
                if (w > 0 && h > 0) {
                    minimized_ = false;
                }
                framebuffer_resized_ = true;
            }
            break;
        case SDL_EVENT_KEY_DOWN:
            if (event.key.windowID == windowId) {
                if (event.key.key == SDLK_F4 &&
                    (event.key.mod & SDL_KMOD_ALT) != 0) {
                    should_close_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_ESCAPE) {
                    escape_key_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_P) {
                    pause_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_F1) {
                    controls_overlay_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_F3) {
                    diagnostic_overlay_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_F4 &&
                           (event.key.mod & SDL_KMOD_ALT) == 0) {
                    placement_mode_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_R &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    scene_reset_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_BACKSPACE &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    vehicle_recover_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_C &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    camera_mode_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_SPACE &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    handbrake_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_E &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    four_wheel_drive_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_Q &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    diff_lock_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_X &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    crouch_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_V &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    vehicle_switch_requested_ = true;
                } else if (!event.key.repeat &&
                           event.key.scancode == SDL_SCANCODE_F8) {
                    frame_pacing_diag_toggle_requested_ = true;
                } else if (!event.key.repeat &&
                           (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
                           !SDL_TextInputActive(window_)) {
                    if (event.key.scancode >= SDL_SCANCODE_1 && event.key.scancode <= SDL_SCANCODE_5) {
                        precipitation_key_requested_ =
                            static_cast<int>(event.key.scancode - SDL_SCANCODE_1);
                    } else if (event.key.scancode == SDL_SCANCODE_6) {
                        precipitation_key_requested_ = 5;
                    }
                }
            }
            break;
        default:
            break;
    }
}

void Window::setRawEventCallback(RawEventCallback callback, void* userData) noexcept {
    raw_event_callback_ = callback;
    raw_event_user_data_ = userData;
}

void Window::setSuppressGameplayInput(bool suppress) noexcept {
    suppress_gameplay_input_ = suppress;
    if (suppress) {
        setMouseLookActive(false);
        setMouseZoomActive(false);
        mouse_delta_x_ = 0.0f;
        mouse_delta_y_ = 0.0f;
        mouse_zoom_delta_y_ = 0.0f;
    }
}

void Window::waitAndProcessEvents() {
    if (!window_ || should_close_) {
        return;
    }

    SDL_Event event{};
    if (!SDL_WaitEvent(&event)) {
        last_error_ = std::string("SDL_WaitEvent failed: ") + SDL_GetError();
        should_close_ = true;
        return;
    }
    processEvent(event);

    while (!should_close_ && SDL_PollEvent(&event)) {
        processEvent(event);
    }
}

void Window::pollEvents() {
    if (!window_ || should_close_) {
        return;
    }

    SDL_Event event{};
    while (!should_close_ && SDL_PollEvent(&event)) {
        processEvent(event);
    }
}

void Window::waitEventsTimeout(int timeoutMs) {
    if (!window_ || should_close_) {
        return;
    }

    SDL_Event event{};
    if (SDL_WaitEventTimeout(&event, timeoutMs)) {
        processEvent(event);
        while (!should_close_ && SDL_PollEvent(&event)) {
            processEvent(event);
        }
    }
}

bool Window::shouldClose() const noexcept {
    return should_close_;
}

bool Window::isMinimized() const noexcept {
    if (minimized_) {
        return true;
    }
    const auto [w, h] = drawableSize();
    return w <= 0 || h <= 0;
}

bool Window::consumeFramebufferResized() noexcept {
    return std::exchange(framebuffer_resized_, false);
}

bool Window::consumePauseToggleRequested() noexcept {
    return std::exchange(pause_toggle_requested_, false);
}

bool Window::consumeControlsOverlayToggleRequested() noexcept {
    return std::exchange(controls_overlay_toggle_requested_, false);
}

bool Window::consumeDiagnosticOverlayToggleRequested() noexcept {
    return std::exchange(diagnostic_overlay_toggle_requested_, false);
}

bool Window::consumePlacementModeToggleRequested() noexcept {
    return std::exchange(placement_mode_toggle_requested_, false);
}

bool Window::consumeSceneResetRequested() noexcept {
    return std::exchange(scene_reset_requested_, false);
}

bool Window::consumeVehicleRecoverRequested() noexcept {
    return std::exchange(vehicle_recover_requested_, false);
}

bool Window::consumeCameraModeToggleRequested() noexcept {
    return std::exchange(camera_mode_toggle_requested_, false);
}

bool Window::consumeHandbrakeToggleRequested() noexcept {
    return std::exchange(handbrake_toggle_requested_, false);
}

bool Window::consumeFourWheelDriveToggleRequested() noexcept {
    return std::exchange(four_wheel_drive_toggle_requested_, false);
}

bool Window::consumeDiffLockToggleRequested() noexcept {
    return std::exchange(diff_lock_toggle_requested_, false);
}

bool Window::consumeCrouchToggleRequested() noexcept {
    return std::exchange(crouch_toggle_requested_, false);
}

bool Window::consumeFramePacingDiagToggleRequested() noexcept {
    return std::exchange(frame_pacing_diag_toggle_requested_, false);
}

bool Window::consumeVehicleSwitchRequested() noexcept {
    return std::exchange(vehicle_switch_requested_, false);
}

bool Window::consumeEscapeKeyRequested() noexcept {
    return std::exchange(escape_key_requested_, false);
}

std::optional<int> Window::consumePrecipitationKeyRequested() noexcept {
    return std::exchange(precipitation_key_requested_, std::nullopt);
}

bool Window::isFocused() const noexcept {
    return focused_;
}

bool Window::isMouseLookActive() const noexcept {
    return mouse_look_active_;
}

bool Window::isMouseZoomActive() const noexcept {
    return mouse_zoom_active_;
}

std::pair<float, float> Window::consumeMouseDelta() noexcept {
    return {
        std::exchange(mouse_delta_x_, 0.0f),
        std::exchange(mouse_delta_y_, 0.0f)
    };
}

float Window::consumeMouseZoomDeltaY() noexcept {
    return std::exchange(mouse_zoom_delta_y_, 0.0f);
}

std::pair<int, int> Window::drawableSize() const noexcept {
    if (!window_) {
        return {0, 0};
    }
    int width = 0;
    int height = 0;
    if (!SDL_GetWindowSizeInPixels(window_, &width, &height)) {
        return {0, 0};
    }
    return {width, height};
}

const std::string& Window::lastError() const noexcept {
    return last_error_;
}

WindowDiagnostics Window::diagnostics() const {
    WindowDiagnostics info;
    info.title = kWindowTitle;
    info.requested_width = requested_width_;
    info.requested_height = requested_height_;
    info.requested_monitor = requested_monitor_;
    info.video_driver = video_driver_;
    info.mode = mode_;

    if (!window_) {
        return info;
    }

    if (const char* title = SDL_GetWindowTitle(window_)) {
        info.title = title;
    }

    SDL_GetWindowSize(window_, &info.actual_width, &info.actual_height);
    SDL_GetWindowSizeInPixels(window_, &info.pixel_width, &info.pixel_height);

    const SDL_DisplayID displayId = SDL_GetDisplayForWindow(window_);
    info.display_id = static_cast<unsigned int>(displayId);
    if (displayId != 0) {
        if (const char* name = SDL_GetDisplayName(displayId)) {
            info.display_name = name;
        }
    }

    return info;
}

bool Window::applyDisplayConfig(
    const offroad::core::DisplayConfig& config,
    std::string& error
) {
    if (!window_) {
        error = "Cannot apply display config: window is null.";
        return false;
    }

    const int targetW = std::max(320, config.width);
    const int targetH = std::max(240, config.height);

    if (config.fullscreen) {
        if (!SDL_SetWindowFullscreen(window_, true)) {
            error = std::string("SDL_SetWindowFullscreen(true) failed: ") + SDL_GetError();
            return false;
        }
        SDL_SyncWindow(window_);
        mode_ = WindowMode::Fullscreen;
    } else {
        if (!SDL_SetWindowFullscreen(window_, false)) {
            error = std::string("SDL_SetWindowFullscreen(false) failed: ") + SDL_GetError();
            return false;
        }
        if ((SDL_GetWindowFlags(window_) & SDL_WINDOW_MAXIMIZED) != 0) {
            SDL_RestoreWindow(window_);
        }
        SDL_SetWindowBordered(window_, !config.borderless);
        SDL_SetWindowSize(window_, targetW, targetH);
        SDL_SetWindowPosition(window_, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
        SDL_SyncWindow(window_);
        mode_ = config.borderless ? WindowMode::Borderless : WindowMode::Windowed;
    }

    requested_width_ = targetW;
    requested_height_ = targetH;
    framebuffer_resized_ = true;
    error.clear();
    return true;
}

SDL_Window* Window::nativeHandle() const noexcept {
    return window_;
}

} // namespace offroad::platform
