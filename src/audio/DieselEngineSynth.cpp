#include "audio/DieselEngineSynth.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::audio {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kMaxMasterGain = 2.0f;

float sanitizeFinite(float value, float fallback) noexcept {
    return std::isfinite(value) ? value : fallback;
}

float killDenormal(float v) noexcept {
    return (std::abs(v) < 1.0e-20f) ? 0.0f : v;
}

float onePoleCoeff(float cutoffHz, float sampleRate) noexcept {
    if (cutoffHz <= 0.0f || sampleRate <= 0.0f) {
        return 1.0f;
    }
    const float x = -kTwoPi * cutoffHz / sampleRate;
    return std::clamp(1.0f - std::exp(x), 0.0f, 1.0f);
}

float nextUnitRandom(std::uint32_t& state) noexcept {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    // Map upper 24 bits to [-1, +1]
    const std::uint32_t u = state >> 8;
    return (static_cast<float>(u) * (1.0f / 8388607.5f)) - 1.0f;
}

} // namespace

DieselEngineSynth::DieselEngineSynth(DieselEngineConfig config)
    : config_(config) {
    if (config_.cylinder_count == 0) {
        config_.cylinder_count = 4;
    }
    config_.min_rpm = std::max(100.0f, sanitizeFinite(config_.min_rpm, 600.0f));
    config_.idle_rpm = std::max(config_.min_rpm, sanitizeFinite(config_.idle_rpm, 900.0f));
    config_.max_rpm = std::max(config_.idle_rpm, sanitizeFinite(config_.max_rpm, 4500.0f));
    config_.max_output_amplitude = std::clamp(
        sanitizeFinite(config_.max_output_amplitude, 0.95f),
        0.05f,
        1.0f
    );
    reset();
}

float DieselEngineSynth::computeFiringFrequencyHz(
    std::uint32_t cylinderCount,
    float rpm
) noexcept {
    if (cylinderCount == 0 || !std::isfinite(rpm) || rpm <= 0.0f) {
        return 0.0f;
    }
    return (static_cast<float>(cylinderCount) * rpm) / 120.0f;
}

void DieselEngineSynth::reset() noexcept {
    target_ = AudioTelemetry{};
    smoothed_rpm_ = config_.idle_rpm;
    smoothed_throttle_ = 0.0f;
    smoothed_load_ = 0.0f;
    smoothed_gain_ = 0.0f;
    phase_ = 0.0;
    sub_phase_ = 0.0;
    knock_env_ = 0.0f;
    knock_amp_jitter_ = 1.0f;
    knock_bp_hp_prev_in_ = 0.0f;
    knock_bp_hp_state_ = 0.0f;
    knock_bp_lp_state_ = 0.0f;
    exhaust_lp_state_ = 0.0f;
    dc_prev_in_ = 0.0f;
    dc_state_ = 0.0f;
    prng_state_ = 0x13572468u;
}

void DieselEngineSynth::setTelemetry(const AudioTelemetry& telemetry) noexcept {
    AudioTelemetry clean{};
    clean.valid = telemetry.valid;
    clean.engine_running = telemetry.engine_running;
    clean.paused = telemetry.paused;
    clean.gear = telemetry.gear;

    const float rawRpm = sanitizeFinite(telemetry.engine_rpm, 0.0f);
    if (rawRpm <= 0.0f) {
        clean.engine_rpm = 0.0f;
    } else {
        clean.engine_rpm = std::clamp(rawRpm, config_.min_rpm, config_.max_rpm);
    }

    clean.throttle = std::clamp(sanitizeFinite(telemetry.throttle, 0.0f), 0.0f, 1.0f);
    clean.acoustic_load = std::clamp(sanitizeFinite(telemetry.acoustic_load, 0.0f), 0.0f, 1.0f);
    clean.master_gain = std::clamp(sanitizeFinite(telemetry.master_gain, 0.0f), 0.0f, kMaxMasterGain);
    target_ = clean;
}

void DieselEngineSynth::process(
    float* outInterleavedStereo,
    std::size_t frameCount,
    std::uint32_t sampleRate
) noexcept {
    if (outInterleavedStereo == nullptr || frameCount == 0) {
        return;
    }
    if (sampleRate == 0) {
        std::fill_n(outInterleavedStereo, frameCount * 2, 0.0f);
        return;
    }

    const float sr = static_cast<float>(sampleRate);
    const double srDouble = static_cast<double>(sampleRate);

    const bool active = target_.valid && target_.engine_running && !target_.paused &&
                        target_.engine_rpm > 0.0f;
    const float targetRpm = active ? target_.engine_rpm : smoothed_rpm_;
    const float targetThrottle = active ? target_.throttle : 0.0f;
    const float targetLoad = active ? target_.acoustic_load : 0.0f;
    const float targetGain = active ? target_.master_gain : 0.0f;

    const float rpmCoeff = onePoleCoeff(config_.rpm_smoothing_hz, sr);
    const float throttleCoeff = onePoleCoeff(config_.throttle_smoothing_hz, sr);
    const float loadCoeff = onePoleCoeff(config_.load_smoothing_hz, sr);
    const float gainCoeff = onePoleCoeff(config_.gain_smoothing_hz, sr);
    const float knockHpCoeff = std::exp(-kTwoPi * config_.knock_hp_cutoff_hz / sr);
    const float knockLpCoeff = onePoleCoeff(config_.knock_lp_cutoff_hz, sr);
    const float knockDecayCoeff = std::exp(-1.0f / (std::max(0.001f, config_.knock_decay_seconds) * sr));
    const float dcBlockR = std::exp(-kTwoPi * 18.0f / sr);

    const float rpmSpan = std::max(1.0f, config_.max_rpm - config_.min_rpm);

    for (std::size_t i = 0; i < frameCount; ++i) {
        smoothed_rpm_ += (targetRpm - smoothed_rpm_) * rpmCoeff;
        smoothed_throttle_ += (targetThrottle - smoothed_throttle_) * throttleCoeff;
        smoothed_load_ += (targetLoad - smoothed_load_) * loadCoeff;
        smoothed_gain_ += (targetGain - smoothed_gain_) * gainCoeff;

        if (smoothed_gain_ < 1.0e-6f && targetGain == 0.0f) {
            smoothed_gain_ = 0.0f;
            outInterleavedStereo[i * 2 + 0] = 0.0f;
            outInterleavedStereo[i * 2 + 1] = 0.0f;
            continue;
        }

        const float firingHz = computeFiringFrequencyHz(config_.cylinder_count, smoothed_rpm_);
        const double prevPhase = phase_;
        phase_ += static_cast<double>(firingHz) / srDouble;
        if (phase_ >= 1.0) {
            phase_ -= std::floor(phase_);
        }
        sub_phase_ += static_cast<double>(firingHz * 0.5f) / srDouble;
        if (sub_phase_ >= 1.0) {
            sub_phase_ -= std::floor(sub_phase_);
        }

        // Trigger combustion-synchronized diesel knock impulse on firing wrap
        if (phase_ < prevPhase) {
            knock_env_ = 1.0f;
            knock_amp_jitter_ = 1.0f + 0.16f * nextUnitRandom(prng_state_);
        }

        const float p = static_cast<float>(phase_);
        const float sp = static_cast<float>(sub_phase_);
        const float rpmNorm = std::clamp((smoothed_rpm_ - config_.min_rpm) / rpmSpan, 0.0f, 1.0f);

        // Layer A: Asymmetric combustion pulse + midrange-present harmonics
        const float pulseRise = std::clamp(p / 0.10f, 0.0f, 1.0f);
        const float pulseDecay = std::exp(-4.8f * p);
        const float asymPulse = (pulseRise * pulseDecay) * 2.1f - 0.32f;
        const float h1 = std::sin(kTwoPi * p);
        const float h2 = std::sin(kTwoPi * 2.0f * p);
        const float h3 = std::sin(kTwoPi * 3.0f * p);
        const float h4 = std::sin(kTwoPi * 4.0f * p);
        const float subCycle = 0.06f * std::sin(kTwoPi * sp);
        const float combustion =
            (0.46f * asymPulse +
             0.22f * h1 +
             (0.24f + 0.14f * smoothed_load_) * h2 +
             (0.14f + 0.12f * smoothed_throttle_) * h3 +
             (0.06f + 0.06f * smoothed_load_) * h4 +
             subCycle) *
            config_.combustion_level;

        // Layer B: Mechanical diesel knock (damped impulse + brighter bandpass texture)
        const float noise = nextUnitRandom(prng_state_);
        knock_bp_hp_state_ = killDenormal(
            knockHpCoeff * (knock_bp_hp_state_ + noise - knock_bp_hp_prev_in_)
        );
        knock_bp_hp_prev_in_ = noise;
        knock_bp_lp_state_ = killDenormal(
            knock_bp_lp_state_ + (knock_bp_hp_state_ - knock_bp_lp_state_) * knockLpCoeff
        );
        const float knockResonance = std::sin(kPi * std::min(1.0f, p * 5.2f)) * knock_env_;
        const float knockScale = (0.70f + 0.30f * rpmNorm) * (1.0f - 0.20f * smoothed_load_);
        const float knock =
            (0.50f * knockResonance + 0.50f * knock_bp_lp_state_ * (0.28f + 0.72f * knock_env_)) *
            knock_amp_jitter_ * knockScale * config_.knock_level;
        knock_env_ = killDenormal(knock_env_ * knockDecayCoeff);

        // Layer C: Exhaust body (controlled low-end + midrange load saturation)
        const float exhaustCutoff =
            config_.exhaust_base_cutoff_hz +
            config_.exhaust_rpm_cutoff_span_hz * rpmNorm +
            config_.exhaust_load_cutoff_span_hz * smoothed_load_;
        const float exhaustCoeff = onePoleCoeff(exhaustCutoff, sr);
        const float exhaustRaw = 0.42f * h1 + 0.42f * h2 + 0.16f * h3 + 0.08f * subCycle;
        exhaust_lp_state_ = killDenormal(
            exhaust_lp_state_ + (exhaustRaw - exhaust_lp_state_) * exhaustCoeff
        );
        const float exhaustDrive = 1.20f + 1.55f * smoothed_load_ + 0.35f * smoothed_throttle_;
        const float exhaust =
            std::tanh(exhaust_lp_state_ * exhaustDrive) *
            (0.75f + 0.45f * smoothed_load_) *
            config_.exhaust_level;

        // Mix, DC-block, soft-limit, and guard output range
        const float mixed = (combustion + knock + exhaust) * smoothed_gain_;
        dc_state_ = killDenormal(mixed - dc_prev_in_ + dcBlockR * dc_state_);
        dc_prev_in_ = mixed;

        float sample = std::tanh(dc_state_);
        if (!std::isfinite(sample)) {
            sample = 0.0f;
        }
        sample = std::clamp(sample, -config_.max_output_amplitude, config_.max_output_amplitude);

        outInterleavedStereo[i * 2 + 0] = sample;
        outInterleavedStereo[i * 2 + 1] = sample;
    }
}

const DieselEngineConfig& DieselEngineSynth::config() const noexcept { return config_; }
float DieselEngineSynth::smoothedRpm() const noexcept { return smoothed_rpm_; }
float DieselEngineSynth::smoothedLoad() const noexcept { return smoothed_load_; }
float DieselEngineSynth::smoothedGain() const noexcept { return smoothed_gain_; }
double DieselEngineSynth::phase() const noexcept { return phase_; }

} // namespace offroad::audio
