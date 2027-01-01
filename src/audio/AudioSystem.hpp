#pragma once

#include "audio/AudioClipLoader.hpp"
#include "audio/AudioTelemetry.hpp"
#include "audio/DieselEngineSynth.hpp"
#include "audio/QuadWalkerAudioSynth.hpp"
#include "audio/SampledDieselEngine.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace offroad::audio {

enum class EngineAudioMode {
    SampledWithSynthFallback,
    SynthOnly
};

struct EngineAudioClipsPaths {
    /// Approved primary continuous idle loop (diesel_candidate03_loop_81p5-87s.wav).
    std::filesystem::path idle_main_wav;
    /// Approved alternative idle clip loaded/verified for future comparison only.
    std::filesystem::path idle_alt_wav;
    /// Approved acceleration transient layer (drive2_acceleration_candidate_09-16s.wav).
    std::filesystem::path accel_wav;
    /// Approved sustained-load loop for prolonged throttle (diesel_sustained_load_loop.wav).
    std::filesystem::path sustained_load_wav;
};

struct EngineClipSetLoadResult {
    bool use_sampled = false;
    std::optional<AudioClipBuffer> idle_main;
    std::optional<AudioClipBuffer> idle_alt;
    std::optional<AudioClipBuffer> accel;
    std::optional<AudioClipBuffer> sustained_load;
    std::string status_summary;
};

/// Loads and validates the engine WAV clip set offline on the main thread.
/// Never mixes partially loaded clips with the synthetic generator.
[[nodiscard]]
EngineClipSetLoadResult loadEngineClipSet(
    const EngineAudioClipsPaths& paths,
    EngineAudioMode mode,
    std::uint32_t targetSampleRate
);

struct AudioDistanceConfig {
    float ref_dist_m = 8.0f;
    float rolloff = 0.06f;
    float max_dist_m = 110.0f;
    float tail_fade_start_fraction = 0.75f;
    float near_cutoff_hz = 18000.0f;
    float far_cutoff_hz = 900.0f;
    float smoothing_tau_s = 0.030f;
};

/// Shared deterministic distance attenuator + 1-pole air-absorption low-pass filter
/// applied centrally after summing diesel and walker audio outputs.
class DistanceAttenuator {
public:
    explicit DistanceAttenuator(AudioDistanceConfig config = {}) noexcept;

    [[nodiscard]] static float computeTargetGain(
        float distanceM,
        const AudioDistanceConfig& config = {}
    ) noexcept;

    [[nodiscard]] static float computeTargetCutoffHz(
        float distanceM,
        const AudioDistanceConfig& config = {}
    ) noexcept;

    void reset() noexcept;
    void setDistance(float distanceM) noexcept;

    /// Processes interleaved stereo samples in place with smoothed gain and air-absorption LP.
    void process(
        float* interleavedStereo,
        std::size_t frameCount,
        std::uint32_t sampleRate
    ) noexcept;

    [[nodiscard]] float targetDistance() const noexcept { return target_distance_m_; }
    [[nodiscard]] float smoothedGain() const noexcept { return smoothed_gain_; }
    [[nodiscard]] float smoothedCutoffHz() const noexcept { return smoothed_cutoff_hz_; }
    [[nodiscard]] const AudioDistanceConfig& config() const noexcept { return config_; }

private:
    AudioDistanceConfig config_{};
    float target_distance_m_ = 0.0f;
    float smoothed_gain_ = 1.0f;
    float smoothed_cutoff_hz_ = 18000.0f;
    float lp_state_l_ = 0.0f;
    float lp_state_r_ = 0.0f;
    bool initialized_ = false;
};

struct AudioSystemConfig {
    EngineAudioMode mode = EngineAudioMode::SampledWithSynthFallback;
    EngineAudioClipsPaths clip_paths{};
    SampledDieselConfig sampled_config{};
    DieselEngineConfig engine_config{};
    std::uint32_t preferred_sample_rate = 48000;
    bool force_init_failure = false;
    bool start_muted = false;
};

/// RAII miniaudio playback backend owning the audio device, lock-free SPSC
/// telemetry transport, immutable decoded PCM buffers, and engine generators.
class AudioSystem {
public:
    [[nodiscard]]
    static std::optional<AudioSystem> create(
        const AudioSystemConfig& config,
        std::string& error
    );

    ~AudioSystem();

    AudioSystem(const AudioSystem&) = delete;
    AudioSystem& operator=(const AudioSystem&) = delete;

    AudioSystem(AudioSystem&& other) noexcept;
    AudioSystem& operator=(AudioSystem&& other) noexcept;

    /// Main-thread producer: publishes a telemetry snapshot to the audio callback.
    /// Returns false if the SPSC ring buffer is full (dropped) or device is inactive.
    bool publishTelemetry(const AudioTelemetry& telemetry) noexcept;

    /// Main-thread producer: publishes a one-shot quad_walker foot event to the audio callback.
    /// Uses a separate SPSC ring buffer so transient stomps are never dropped by drainLatest().
    bool publishWalkerFootEvent(const WalkerFootEventTelemetry& event) noexcept;

    [[nodiscard]] bool isInitialized() const noexcept;
    [[nodiscard]] bool isPlaying() const noexcept;
    [[nodiscard]] bool isUsingSampledEngine() const noexcept;
    [[nodiscard]] std::uint32_t sampleRate() const noexcept;
    [[nodiscard]] std::uint32_t channels() const noexcept;
    [[nodiscard]] std::string backendName() const;
    [[nodiscard]] const std::string& audioSourceSummary() const noexcept;
    [[nodiscard]] std::size_t droppedTelemetryCount() const noexcept;

private:
    struct Impl;
    explicit AudioSystem(std::unique_ptr<Impl> impl) noexcept;

    void shutdown() noexcept;

    std::unique_ptr<Impl> impl_;
};

} // namespace offroad::audio
