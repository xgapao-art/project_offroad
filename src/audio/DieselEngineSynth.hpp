#pragma once

#include "audio/AudioTelemetry.hpp"

#include <cstddef>
#include <cstdint>

namespace offroad::audio {

/// Tunable parameters for the synthetic four-stroke diesel engine DSP.
/// Initial defaults target a 4-cylinder diesel (900 RPM idle, 4500 RPM max).
struct DieselEngineConfig {
    std::uint32_t cylinder_count = 4;
    float min_rpm = 600.0f;
    float idle_rpm = 900.0f;
    float max_rpm = 4500.0f;

    float rpm_smoothing_hz = 18.0f;
    float load_smoothing_hz = 12.0f;
    float throttle_smoothing_hz = 16.0f;
    float gain_smoothing_hz = 22.0f;

    float combustion_level = 0.46f;
    float knock_level = 0.26f;
    float exhaust_level = 0.34f;

    float knock_hp_cutoff_hz = 1100.0f;
    float knock_lp_cutoff_hz = 3400.0f;
    float knock_decay_seconds = 0.0065f;

    float exhaust_base_cutoff_hz = 135.0f;
    float exhaust_rpm_cutoff_span_hz = 320.0f;
    float exhaust_load_cutoff_span_hz = 190.0f;

    /// Safety ceiling for output samples (guaranteed finite within [-max_output_amplitude, +max_output_amplitude]).
    float max_output_amplitude = 0.95f;
};

/// Pure C++, deterministic, hardware-independent synthetic diesel engine generator.
class DieselEngineSynth {
public:
    explicit DieselEngineSynth(DieselEngineConfig config = {});

    /// Four-stroke firing frequency: cylinderCount * rpm / 120.0.
    [[nodiscard]]
    static float computeFiringFrequencyHz(std::uint32_t cylinderCount, float rpm) noexcept;

    void reset() noexcept;
    void setTelemetry(const AudioTelemetry& telemetry) noexcept;

    /// Generates `frameCount` interleaved stereo float32 samples at `sampleRate` Hz.
    void process(
        float* outInterleavedStereo,
        std::size_t frameCount,
        std::uint32_t sampleRate
    ) noexcept;

    [[nodiscard]] const DieselEngineConfig& config() const noexcept;
    [[nodiscard]] float smoothedRpm() const noexcept;
    [[nodiscard]] float smoothedLoad() const noexcept;
    [[nodiscard]] float smoothedGain() const noexcept;
    [[nodiscard]] double phase() const noexcept;

private:
    DieselEngineConfig config_{};
    AudioTelemetry target_{};

    float smoothed_rpm_ = 900.0f;
    float smoothed_throttle_ = 0.0f;
    float smoothed_load_ = 0.0f;
    float smoothed_gain_ = 0.0f;

    double phase_ = 0.0;
    double sub_phase_ = 0.0;

    float knock_env_ = 0.0f;
    float knock_amp_jitter_ = 1.0f;
    float knock_bp_hp_prev_in_ = 0.0f;
    float knock_bp_hp_state_ = 0.0f;
    float knock_bp_lp_state_ = 0.0f;

    float exhaust_lp_state_ = 0.0f;
    float dc_prev_in_ = 0.0f;
    float dc_state_ = 0.0f;

    std::uint32_t prng_state_ = 0x13572468u;
};

} // namespace offroad::audio
