#pragma once

#include "audio/AudioClipLoader.hpp"
#include "audio/AudioTelemetry.hpp"
#include "audio/DieselEngineSynth.hpp"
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
