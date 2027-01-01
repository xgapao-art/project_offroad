#pragma once

#include <array>
#include <cstdint>

namespace offroad::audio {

enum class WalkerSurfaceType : std::uint8_t {
    FirmGround = 0,
    Ice = 1,
    Snow = 2,
    MudSand = 3,
    Water = 4
};

/// Compact POD per-leg state fed into QuadWalkerAudioSynth.
struct WalkerLegTelemetry {
    bool swinging = false;
    bool grounded = true;
    bool frozen_in_ice = false;
    float phase = 0.0f;            // [0, 1)
    float ice_pull_force_n = 0.0f; // instantaneous pull/pry force on frozen anchor
    float water_submersion_m = 0.0f;
};

/// Compact POD one-shot footstep / slip / lift-off event forwarded from the
/// single main-thread consumeWalkerFootEvents() drain into the lock-free queue.
struct WalkerFootEventTelemetry {
    std::uint8_t leg_index = 0; // 0=FL, 1=FR, 2=RL, 3=RR
    bool is_touchdown = false;
    bool is_liftoff = false;
    bool is_slip_smear = false;
    WalkerSurfaceType surface = WalkerSurfaceType::FirmGround;
    float impact_speed_mps = 0.0f;
    float horiz_speed_mps = 0.0f;
    float spring_force_n = 0.0f;
    float snow_depth_m = 0.0f;
    float water_depth_m = 0.0f;
};

/// Compact POD snapshot consumed by QuadWalkerAudioSynth.
struct WalkerAudioTelemetry {
    float horiz_speed_mps = 0.0f;
    float gait_freq_hz = 0.0f;
    float drive_input = 0.0f;       // [-1, +1]
    float crouch_amount = 0.0f;     // [0 = standing, 1 = crouched]
    float crouch_velocity = 0.0f;   // d(crouch_amount)/dt (+ crouching, - standing)
    bool low_range = false;
    bool belly_frozen_in_ice = false;
    float ice_entrapment = 0.0f;    // [0, 1]
    float snow_plow_drag_n = 0.0f;
    float snow_belly_drag_n = 0.0f;
    std::array<WalkerLegTelemetry, 4> legs{};
};

/// Compact POD simulation snapshot consumed by the synthetic diesel engine DSP
/// (and optionally QuadWalkerAudioSynth when is_walker is true).
/// Throttle represents driver pedal demand [0, 1], whereas acoustic_load
/// represents the estimated mechanical/combustion load [0, 1] on the engine.
struct AudioTelemetry {
    float engine_rpm = 900.0f;
    float throttle = 0.0f;
    float acoustic_load = 0.0f;
    int gear = 0;
    bool engine_running = true;
    bool paused = false;
    float master_gain = 1.0f;
    bool valid = true;

    bool is_walker = false;
    WalkerAudioTelemetry walker{};

    /// World-space distance in meters from active camera to active vehicle/walker chassis.
    /// Defaults to 0.0f so existing callers/tests stay at full volume.
    float listener_distance = 0.0f;
};

} // namespace offroad::audio
