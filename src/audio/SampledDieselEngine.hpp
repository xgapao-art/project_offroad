#pragma once

#include "audio/AudioClipLoader.hpp"
#include "audio/AudioTelemetry.hpp"

#include <cstddef>
#include <cstdint>

namespace offroad::audio {

struct SampledDieselConfig {
    float min_rpm = 600.0f;
    float idle_rpm = 900.0f;
    float shift_rpm = 3400.0f;
    float max_rpm = 4500.0f;

    float idle_loop_crossfade_seconds = 0.085f;
    float sustained_loop_crossfade_seconds = 0.085f;
    float accel_attack_seconds = 0.080f;
    float accel_release_seconds = 0.400f;
    float accel_end_fade_seconds = 0.250f;

    float rpm_smoothing_hz = 14.0f;
    float throttle_smoothing_hz = 16.0f;
    float load_smoothing_hz = 12.0f;
    float gain_smoothing_hz = 22.0f;
    float rate_smoothing_hz = 14.0f;

    float max_output_amplitude = 0.95f;
};

/// Real-time safe, deterministic three-layer sampled diesel engine player.
/// Layer A: continuous idle loop with equal-power loop crossfading.
/// Layer B: acceleration transient clip on initial throttle demand (non-looping).
/// Layer C: continuous sustained-load loop taking over smoothly for prolonged throttle.
class SampledDieselEngine {
public:
    explicit SampledDieselEngine(
        const AudioClipBuffer* idleClip = nullptr,
        const AudioClipBuffer* accelClip = nullptr,
        SampledDieselConfig config = {},
        const AudioClipBuffer* sustainedClip = nullptr
    ) noexcept;

    void setClips(
        const AudioClipBuffer* idleClip,
        const AudioClipBuffer* accelClip,
        const AudioClipBuffer* sustainedClip = nullptr
    ) noexcept;

    void reset() noexcept;
    void setTelemetry(const AudioTelemetry& telemetry) noexcept;

    void process(
        float* outInterleavedStereo,
        std::size_t frameCount,
        std::uint32_t sampleRate
    ) noexcept;

    [[nodiscard]] bool hasValidIdleClip() const noexcept;
    [[nodiscard]] bool hasValidAccelClip() const noexcept;
    [[nodiscard]] bool hasValidSustainedClip() const noexcept;
    [[nodiscard]] const SampledDieselConfig& config() const noexcept;
    [[nodiscard]] float smoothedRpm() const noexcept;
    [[nodiscard]] float accelEnvelope() const noexcept;
    [[nodiscard]] float sustainedEnvelope() const noexcept;
    [[nodiscard]] float smoothedGain() const noexcept;
    [[nodiscard]] double idlePositionFrames() const noexcept;
    [[nodiscard]] double accelPositionFrames() const noexcept;
    [[nodiscard]] double sustainedPositionFrames() const noexcept;
    [[nodiscard]] bool accelFinished() const noexcept;

private:
    const AudioClipBuffer* idle_clip_ = nullptr;
    const AudioClipBuffer* accel_clip_ = nullptr;
    const AudioClipBuffer* sustained_clip_ = nullptr;
    SampledDieselConfig config_{};
    AudioTelemetry target_{};

    float smoothed_rpm_ = 900.0f;
    float smoothed_throttle_ = 0.0f;
    float smoothed_load_ = 0.0f;
    float smoothed_gain_ = 0.0f;
    float smoothed_idle_rate_ = 1.0f;
    float smoothed_accel_rate_ = 1.0f;
    float smoothed_sustained_rate_ = 1.0f;
    float accel_env_ = 0.0f;
    float sustained_env_ = 0.0f;

    double idle_pos_ = 0.0;
    double accel_pos_ = 0.0;
    double sustained_pos_ = 0.0;
    bool accel_finished_ = false;
};

} // namespace offroad::audio
