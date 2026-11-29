#pragma once

namespace offroad::audio {

/// Compact POD simulation snapshot consumed by the synthetic diesel engine DSP.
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
};

} // namespace offroad::audio
