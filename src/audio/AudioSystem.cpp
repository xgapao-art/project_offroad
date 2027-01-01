#include "audio/AudioSystem.hpp"

#include "audio/SpscRingBuffer.hpp"

#include <miniaudio.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>

namespace offroad::audio {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

float sanitizeDistance(float d) noexcept {
    if (!std::isfinite(d) || d <= 0.0f) {
        return 0.0f;
    }
    return d;
}

float killDenormal(float v) noexcept {
    return (std::abs(v) < 1.0e-20f) ? 0.0f : v;
}

float onePoleCoeff(float cutoffHz, float sampleRate) noexcept {
    if (!std::isfinite(cutoffHz) || cutoffHz <= 0.0f || sampleRate <= 0.0f) {
        return 1.0f;
    }
    const float clampedHz = std::min(cutoffHz, sampleRate * 0.49f);
    return std::clamp(1.0f - std::exp(-kTwoPi * clampedHz / sampleRate), 0.0f, 1.0f);
}

} // namespace

DistanceAttenuator::DistanceAttenuator(AudioDistanceConfig config) noexcept
    : config_(config) {
    config_.ref_dist_m = std::max(0.0f, std::isfinite(config_.ref_dist_m) ? config_.ref_dist_m : 8.0f);
    config_.rolloff = std::max(0.0f, std::isfinite(config_.rolloff) ? config_.rolloff : 0.06f);
    config_.max_dist_m = std::max(
        config_.ref_dist_m + 1.0f,
        std::isfinite(config_.max_dist_m) ? config_.max_dist_m : 110.0f
    );
    config_.tail_fade_start_fraction = std::clamp(
        std::isfinite(config_.tail_fade_start_fraction) ? config_.tail_fade_start_fraction : 0.75f,
        0.0f,
        0.99f
    );
    config_.near_cutoff_hz = std::max(200.0f, std::isfinite(config_.near_cutoff_hz) ? config_.near_cutoff_hz : 18000.0f);
    config_.far_cutoff_hz = std::clamp(
        std::isfinite(config_.far_cutoff_hz) ? config_.far_cutoff_hz : 900.0f,
        100.0f,
        config_.near_cutoff_hz
    );
    config_.smoothing_tau_s = std::max(0.001f, std::isfinite(config_.smoothing_tau_s) ? config_.smoothing_tau_s : 0.030f);
    reset();
}

float DistanceAttenuator::computeTargetGain(float distanceM, const AudioDistanceConfig& config) noexcept {
    const float d = sanitizeDistance(distanceM);
    const float refDist = std::max(0.0f, std::isfinite(config.ref_dist_m) ? config.ref_dist_m : 8.0f);
    const float rolloff = std::max(0.0f, std::isfinite(config.rolloff) ? config.rolloff : 0.06f);
    const float maxDist = std::max(refDist + 1.0f, std::isfinite(config.max_dist_m) ? config.max_dist_m : 110.0f);
    const float fadeStartFrac = std::clamp(
        std::isfinite(config.tail_fade_start_fraction) ? config.tail_fade_start_fraction : 0.75f,
        0.0f,
        0.99f
    );

    if (d >= maxDist) {
        return 0.0f;
    }

    const float invDist = 1.0f / (1.0f + rolloff * std::max(0.0f, d - refDist));
    const float fadeStart = maxDist * fadeStartFrac;
    float tail = 1.0f;
    if (d > fadeStart) {
        const float span = std::max(1.0e-4f, maxDist - fadeStart);
        const float t = std::clamp((d - fadeStart) / span, 0.0f, 1.0f);
        const float smooth = t * t * (3.0f - 2.0f * t);
        tail = 1.0f - smooth;
    }
    return std::clamp(invDist * tail, 0.0f, 1.0f);
}

float DistanceAttenuator::computeTargetCutoffHz(float distanceM, const AudioDistanceConfig& config) noexcept {
    const float d = sanitizeDistance(distanceM);
    const float refDist = std::max(0.0f, std::isfinite(config.ref_dist_m) ? config.ref_dist_m : 8.0f);
    const float maxDist = std::max(refDist + 1.0f, std::isfinite(config.max_dist_m) ? config.max_dist_m : 110.0f);
    const float nearHz = std::max(200.0f, std::isfinite(config.near_cutoff_hz) ? config.near_cutoff_hz : 18000.0f);
    const float farHz = std::clamp(
        std::isfinite(config.far_cutoff_hz) ? config.far_cutoff_hz : 900.0f,
        100.0f,
        nearHz
    );

    const float norm = std::clamp((d - refDist) / (maxDist - refDist), 0.0f, 1.0f);
    return nearHz * std::pow(farHz / nearHz, norm);
}

void DistanceAttenuator::reset() noexcept {
    target_distance_m_ = 0.0f;
    smoothed_gain_ = 1.0f;
    smoothed_cutoff_hz_ = config_.near_cutoff_hz;
    lp_state_l_ = 0.0f;
    lp_state_r_ = 0.0f;
    initialized_ = false;
}

void DistanceAttenuator::setDistance(float distanceM) noexcept {
    target_distance_m_ = sanitizeDistance(distanceM);
}

void DistanceAttenuator::process(
    float* interleavedStereo,
    std::size_t frameCount,
    std::uint32_t sampleRate
) noexcept {
    if (interleavedStereo == nullptr || frameCount == 0 || sampleRate == 0) {
        return;
    }

    const float targetGain = computeTargetGain(target_distance_m_, config_);
    const float targetCutoffHz = computeTargetCutoffHz(target_distance_m_, config_);
    if (!initialized_) {
        smoothed_gain_ = targetGain;
        smoothed_cutoff_hz_ = targetCutoffHz;
        initialized_ = true;
    }

    const float sr = static_cast<float>(sampleRate);
    const float smoothCoeff = std::clamp(1.0f - std::exp(-1.0f / (config_.smoothing_tau_s * sr)), 0.0f, 1.0f);

    for (std::size_t i = 0; i < frameCount; ++i) {
        smoothed_gain_ += (targetGain - smoothed_gain_) * smoothCoeff;
        smoothed_cutoff_hz_ += (targetCutoffHz - smoothed_cutoff_hz_) * smoothCoeff;

        if (smoothed_gain_ < 1.0e-6f && targetGain == 0.0f) {
            smoothed_gain_ = 0.0f;
            lp_state_l_ = 0.0f;
            lp_state_r_ = 0.0f;
            interleavedStereo[i * 2 + 0] = 0.0f;
            interleavedStereo[i * 2 + 1] = 0.0f;
            continue;
        }

        const float lpCoeff = onePoleCoeff(smoothed_cutoff_hz_, sr);
        const float inL = std::isfinite(interleavedStereo[i * 2 + 0]) ? interleavedStereo[i * 2 + 0] : 0.0f;
        const float inR = std::isfinite(interleavedStereo[i * 2 + 1]) ? interleavedStereo[i * 2 + 1] : 0.0f;
        lp_state_l_ = killDenormal(lp_state_l_ + (inL - lp_state_l_) * lpCoeff);
        lp_state_r_ = killDenormal(lp_state_r_ + (inR - lp_state_r_) * lpCoeff);

        const float outL = lp_state_l_ * smoothed_gain_;
        const float outR = lp_state_r_ * smoothed_gain_;
        interleavedStereo[i * 2 + 0] = std::isfinite(outL) ? std::clamp(outL, -0.95f, 0.95f) : 0.0f;
        interleavedStereo[i * 2 + 1] = std::isfinite(outR) ? std::clamp(outR, -0.95f, 0.95f) : 0.0f;
    }
}

EngineClipSetLoadResult loadEngineClipSet(
    const EngineAudioClipsPaths& paths,
    EngineAudioMode mode,
    std::uint32_t targetSampleRate
) {
    EngineClipSetLoadResult result{};
    if (mode == EngineAudioMode::SynthOnly) {
        result.use_sampled = false;
        result.status_summary = "SynthOnly mode requested";
        return result;
    }

    if (paths.idle_main_wav.empty() || paths.accel_wav.empty()) {
        result.use_sampled = false;
        result.status_summary = "Synth fallback (required WAV clip paths not configured)";
        return result;
    }

    std::string errMain;
    auto idleMain = loadWavClipAsFloat32Stereo(paths.idle_main_wav, targetSampleRate, errMain);
    if (!idleMain.has_value() || !idleMain->isValid()) {
        result.use_sampled = false;
        result.status_summary = "Synth fallback (idle_main load failed: " + errMain + ")";
        return result;
    }

    std::string errAccel;
    auto accel = loadWavClipAsFloat32Stereo(paths.accel_wav, targetSampleRate, errAccel);
    if (!accel.has_value() || !accel->isValid()) {
        // Never keep partially loaded clips when falling back to synthetic engine.
        result.use_sampled = false;
        result.status_summary = "Synth fallback (accel load failed: " + errAccel + ")";
        return result;
    }

    result.idle_main = std::move(*idleMain);
    result.accel = std::move(*accel);
    result.use_sampled = true;

    std::string loadedNames = paths.idle_main_wav.filename().string() + ", " +
                              paths.accel_wav.filename().string();

    if (!paths.sustained_load_wav.empty()) {
        std::string errSust;
        auto sustained = loadWavClipAsFloat32Stereo(paths.sustained_load_wav, targetSampleRate, errSust);
        if (!sustained.has_value() || !sustained->isValid()) {
            result.idle_main.reset();
            result.accel.reset();
            result.use_sampled = false;
            result.status_summary = "Synth fallback (sustained_load load failed: " + errSust + ")";
            return result;
        }
        result.sustained_load = std::move(*sustained);
        loadedNames += ", " + paths.sustained_load_wav.filename().string();
    }

    if (!paths.idle_alt_wav.empty()) {
        std::string errAlt;
        auto idleAlt = loadWavClipAsFloat32Stereo(paths.idle_alt_wav, targetSampleRate, errAlt);
        if (idleAlt.has_value() && idleAlt->isValid()) {
            result.idle_alt = std::move(*idleAlt);
            loadedNames += ", " + paths.idle_alt_wav.filename().string() + " (alt idle verified)";
        } else {
            loadedNames += " (alt idle skipped: " + errAlt + ")";
        }
    }

    result.status_summary = "Sampled clips loaded: " + loadedNames;
    return result;
}

struct AudioSystem::Impl {
    static constexpr std::size_t kQueueCapacity = 16;
    static constexpr std::size_t kWalkerEventQueueCapacity = 32;
    static constexpr std::size_t kMixChunkFrames = 256;

    Impl(const SampledDieselConfig& sampledConfig, const DieselEngineConfig& engineConfig)
        : sampled_engine(nullptr, nullptr, sampledConfig)
        , synth(engineConfig) {}

    ma_device device{};
    bool device_initialized = false;
    bool device_started = false;

    std::optional<AudioClipBuffer> idle_main_clip;
    std::optional<AudioClipBuffer> idle_alt_clip;
    std::optional<AudioClipBuffer> accel_clip;
    std::optional<AudioClipBuffer> sustained_load_clip;
    bool use_sampled = false;
    std::string source_summary;

    SpscRingBuffer<AudioTelemetry, kQueueCapacity> telemetry_queue{};
    SpscRingBuffer<WalkerFootEventTelemetry, kWalkerEventQueueCapacity> walker_event_queue{};
    AudioTelemetry callback_telemetry{};
    SampledDieselEngine sampled_engine;
    DieselEngineSynth synth;
    QuadWalkerAudioSynth walker_synth{};
    DistanceAttenuator distance_attenuator{};
    std::array<float, kMixChunkFrames * 2> walker_mix_scratch{};
    std::atomic<std::size_t> dropped_count{0};

    static void dataCallback(
        ma_device* pDevice,
        void* pOutput,
        const void* pInput,
        ma_uint32 frameCount
    ) {
        (void)pInput;
        if (pDevice == nullptr || pOutput == nullptr || frameCount == 0 ||
            pDevice->pUserData == nullptr) {
            return;
        }

        auto* impl = static_cast<Impl*>(pDevice->pUserData);
        auto* out = static_cast<float*>(pOutput);

        if (pDevice->playback.channels != 2 || pDevice->sampleRate == 0) {
            std::fill_n(
                out,
                static_cast<std::size_t>(frameCount) * pDevice->playback.channels,
                0.0f
            );
            return;
        }

        if (impl->telemetry_queue.drainLatest(impl->callback_telemetry)) {
            impl->distance_attenuator.setDistance(impl->callback_telemetry.listener_distance);
            if (impl->callback_telemetry.is_walker) {
                AudioTelemetry mutedEngine = impl->callback_telemetry;
                mutedEngine.engine_running = false;
                mutedEngine.master_gain = 0.0f;
                if (impl->use_sampled) {
                    impl->sampled_engine.setTelemetry(mutedEngine);
                } else {
                    impl->synth.setTelemetry(mutedEngine);
                }
                impl->walker_synth.setTelemetry(impl->callback_telemetry);
            } else {
                if (impl->use_sampled) {
                    impl->sampled_engine.setTelemetry(impl->callback_telemetry);
                } else {
                    impl->synth.setTelemetry(impl->callback_telemetry);
                }
                AudioTelemetry mutedWalker{};
                mutedWalker.is_walker = false;
                mutedWalker.valid = false;
                mutedWalker.paused = true;
                mutedWalker.master_gain = 0.0f;
                impl->walker_synth.setTelemetry(mutedWalker);
            }
        }

        WalkerFootEventTelemetry ev{};
        while (impl->walker_event_queue.pop(ev)) {
            if (impl->callback_telemetry.is_walker) {
                impl->walker_synth.triggerFootEvent(ev);
            }
        }

        const std::size_t frames = static_cast<std::size_t>(frameCount);
        const std::uint32_t sr = static_cast<std::uint32_t>(pDevice->sampleRate);
        if (impl->use_sampled) {
            impl->sampled_engine.process(out, frames, sr);
        } else {
            impl->synth.process(out, frames, sr);
        }

        if (impl->callback_telemetry.is_walker || impl->walker_synth.smoothedGain() > 1.0e-5f) {
            std::size_t offset = 0;
            while (offset < frames) {
                const std::size_t chunk = std::min(kMixChunkFrames, frames - offset);
                impl->walker_synth.process(impl->walker_mix_scratch.data(), chunk, sr);
                const std::size_t sampleCount = chunk * 2;
                float* dst = out + offset * 2;
                for (std::size_t s = 0; s < sampleCount; ++s) {
                    dst[s] = std::clamp(dst[s] + impl->walker_mix_scratch[s], -0.95f, 0.95f);
                }
                offset += chunk;
            }
        }

        impl->distance_attenuator.process(out, frames, sr);
    }
};

std::optional<AudioSystem> AudioSystem::create(
    const AudioSystemConfig& config,
    std::string& error
) {
    error.clear();
    if (config.force_init_failure) {
        error = "AudioSystem initialization forced to fail by configuration.";
        return std::nullopt;
    }

    auto impl = std::make_unique<Impl>(config.sampled_config, config.engine_config);

    ma_device_config devConfig = ma_device_config_init(ma_device_type_playback);
    devConfig.playback.format = ma_format_f32;
    devConfig.playback.channels = 2;
    devConfig.sampleRate = config.preferred_sample_rate;
    devConfig.dataCallback = &Impl::dataCallback;
    devConfig.pUserData = impl.get();

    const ma_result initRes = ma_device_init(nullptr, &devConfig, &impl->device);
    if (initRes != MA_SUCCESS) {
        error = std::string("ma_device_init failed: ") + ma_result_description(initRes);
        return std::nullopt;
    }
    impl->device_initialized = true;

    // Decode & prepare PCM clips at the actual negotiated device sample rate
    // before starting the audio callback thread.
    auto clipSet = loadEngineClipSet(
        config.clip_paths,
        config.mode,
        static_cast<std::uint32_t>(impl->device.sampleRate)
    );
    impl->source_summary = std::move(clipSet.status_summary);
    impl->use_sampled = clipSet.use_sampled;
    if (impl->use_sampled) {
        impl->idle_main_clip = std::move(clipSet.idle_main);
        impl->idle_alt_clip = std::move(clipSet.idle_alt);
        impl->accel_clip = std::move(clipSet.accel);
        impl->sustained_load_clip = std::move(clipSet.sustained_load);
        impl->sampled_engine.setClips(
            &*impl->idle_main_clip,
            &*impl->accel_clip,
            impl->sustained_load_clip ? &*impl->sustained_load_clip : nullptr
        );
    }

    if (config.start_muted) {
        AudioTelemetry muted{};
        muted.valid = false;
        muted.engine_running = false;
        muted.paused = true;
        muted.master_gain = 0.0f;
        impl->callback_telemetry = muted;
        impl->sampled_engine.setTelemetry(muted);
        impl->synth.setTelemetry(muted);
        impl->walker_synth.setTelemetry(muted);
    }

    const ma_result startRes = ma_device_start(&impl->device);
    if (startRes != MA_SUCCESS) {
        error = std::string("ma_device_start failed: ") + ma_result_description(startRes);
        ma_device_uninit(&impl->device);
        impl->device_initialized = false;
        return std::nullopt;
    }
    impl->device_started = true;

    return AudioSystem(std::move(impl));
}

AudioSystem::AudioSystem(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

AudioSystem::~AudioSystem() {
    shutdown();
}

AudioSystem::AudioSystem(AudioSystem&& other) noexcept = default;

AudioSystem& AudioSystem::operator=(AudioSystem&& other) noexcept {
    if (this != &other) {
        shutdown();
        impl_ = std::move(other.impl_);
    }
    return *this;
}

void AudioSystem::shutdown() noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->device_started) {
        ma_device_stop(&impl_->device);
        impl_->device_started = false;
    }
    if (impl_->device_initialized) {
        // ma_device_uninit blocks until any active audio callback completes,
        // ensuring PCM clip buffers and engines outlive the callback.
        ma_device_uninit(&impl_->device);
        impl_->device_initialized = false;
    }
    impl_.reset();
}

bool AudioSystem::publishTelemetry(const AudioTelemetry& telemetry) noexcept {
    if (!impl_ || !impl_->device_started) {
        return false;
    }
    if (!impl_->telemetry_queue.push(telemetry)) {
        impl_->dropped_count.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

bool AudioSystem::publishWalkerFootEvent(const WalkerFootEventTelemetry& event) noexcept {
    if (!impl_ || !impl_->device_started) {
        return false;
    }
    if (!impl_->walker_event_queue.push(event)) {
        impl_->dropped_count.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

bool AudioSystem::isInitialized() const noexcept {
    return impl_ && impl_->device_initialized;
}

bool AudioSystem::isPlaying() const noexcept {
    return impl_ && impl_->device_started;
}

bool AudioSystem::isUsingSampledEngine() const noexcept {
    return impl_ && impl_->use_sampled;
}

std::uint32_t AudioSystem::sampleRate() const noexcept {
    return (impl_ && impl_->device_initialized) ? impl_->device.sampleRate : 0;
}

std::uint32_t AudioSystem::channels() const noexcept {
    return (impl_ && impl_->device_initialized) ? impl_->device.playback.channels : 0;
}

std::string AudioSystem::backendName() const {
    if (!impl_ || !impl_->device_initialized || !impl_->device.pContext) {
        return "none";
    }
    const char* name = ma_get_backend_name(impl_->device.pContext->backend);
    return name ? std::string(name) : std::string("unknown");
}

const std::string& AudioSystem::audioSourceSummary() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->source_summary : kEmpty;
}

std::size_t AudioSystem::droppedTelemetryCount() const noexcept {
    return impl_ ? impl_->dropped_count.load(std::memory_order_relaxed) : 0;
}

} // namespace offroad::audio
