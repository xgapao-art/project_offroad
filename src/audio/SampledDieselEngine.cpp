#include "audio/SampledDieselEngine.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::audio {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kHalfPi = 1.57079632679489661923f;
constexpr float kMaxMasterGain = 2.0f;

float sanitizeFinite(float value, float fallback) noexcept {
    return std::isfinite(value) ? value : fallback;
}

float killDenormal(float v) noexcept {
    return (std::abs(v) < 1.0e-20f) ? 0.0f : v;
}

float smoothstep01(float edge0, float edge1, float x) noexcept {
    if (edge1 <= edge0) {
        return (x >= edge1) ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float onePoleCoeff(float cutoffHz, float sampleRate) noexcept {
    if (cutoffHz <= 0.0f || sampleRate <= 0.0f) {
        return 1.0f;
    }
    const float x = -kTwoPi * cutoffHz / sampleRate;
    return std::clamp(1.0f - std::exp(x), 0.0f, 1.0f);
}

float timeConstantCoeff(float timeSeconds, float sampleRate) noexcept {
    if (timeSeconds <= 0.0f || sampleRate <= 0.0f) {
        return 1.0f;
    }
    return std::clamp(1.0f - std::exp(-1.0f / (timeSeconds * sampleRate)), 0.0f, 1.0f);
}

void sampleLinearStereo(
    const AudioClipBuffer& clip,
    double framePos,
    float& outL,
    float& outR
) noexcept {
    const std::size_t n = clip.frame_count;
    if (n == 0 || clip.samples.size() < n * 2) {
        outL = 0.0f;
        outR = 0.0f;
        return;
    }
    const double clamped = std::clamp(framePos, 0.0, static_cast<double>(n - 1));
    const std::size_t i0 = static_cast<std::size_t>(clamped);
    const std::size_t i1 = (i0 + 1 < n) ? (i0 + 1) : i0;
    const float frac = static_cast<float>(clamped - static_cast<double>(i0));

    const float l0 = clip.samples[i0 * 2 + 0];
    const float r0 = clip.samples[i0 * 2 + 1];
    const float l1 = clip.samples[i1 * 2 + 0];
    const float r1 = clip.samples[i1 * 2 + 1];

    outL = l0 + (l1 - l0) * frac;
    outR = r0 + (r1 - r0) * frac;
}

void sampleLoopCrossfadedStereo(
    const AudioClipBuffer& clip,
    double& pos,
    double rateRatio,
    std::size_t crossfadeFrames,
    float& outL,
    float& outR
) noexcept {
    const std::size_t total = clip.frame_count;
    const double loopStart = static_cast<double>(total - crossfadeFrames);

    sampleLinearStereo(clip, pos, outL, outR);
    if (crossfadeFrames > 0 && pos >= loopStart) {
        const double offsetInFade = pos - loopStart;
        const float t = std::clamp(
            static_cast<float>(offsetInFade / static_cast<double>(crossfadeFrames)),
            0.0f,
            1.0f
        );
        float headL = 0.0f;
        float headR = 0.0f;
        sampleLinearStereo(clip, offsetInFade, headL, headR);
        const float wTail = std::cos(t * kHalfPi);
        const float wHead = std::sin(t * kHalfPi);
        outL = outL * wTail + headL * wHead;
        outR = outR * wTail + headR * wHead;
    }

    pos += rateRatio;
    if (crossfadeFrames > 0 && pos >= static_cast<double>(total)) {
        pos -= loopStart;
    } else if (crossfadeFrames == 0 && pos >= static_cast<double>(total)) {
        pos -= static_cast<double>(total);
    }
}

std::size_t computeCrossfadeFrames(
    const AudioClipBuffer& clip,
    float crossfadeSeconds
) noexcept {
    if (clip.frame_count < 8) {
        return 0;
    }
    const std::size_t requested = static_cast<std::size_t>(
        std::max(1.0f, crossfadeSeconds * static_cast<float>(clip.sample_rate))
    );
    return std::min(requested, clip.frame_count / 4);
}

} // namespace

SampledDieselEngine::SampledDieselEngine(
    const AudioClipBuffer* idleClip,
    const AudioClipBuffer* accelClip,
    SampledDieselConfig config,
    const AudioClipBuffer* sustainedClip
) noexcept
    : idle_clip_(idleClip)
    , accel_clip_(accelClip)
    , sustained_clip_(sustainedClip)
    , config_(config) {
    config_.min_rpm = std::max(100.0f, sanitizeFinite(config_.min_rpm, 600.0f));
    config_.idle_rpm = std::max(config_.min_rpm, sanitizeFinite(config_.idle_rpm, 900.0f));
    config_.shift_rpm = std::max(config_.idle_rpm + 100.0f, sanitizeFinite(config_.shift_rpm, 3400.0f));
    config_.max_rpm = std::max(config_.shift_rpm, sanitizeFinite(config_.max_rpm, 4500.0f));
    config_.max_output_amplitude = std::clamp(
        sanitizeFinite(config_.max_output_amplitude, 0.95f),
        0.05f,
        1.0f
    );
    reset();
}

void SampledDieselEngine::setClips(
    const AudioClipBuffer* idleClip,
    const AudioClipBuffer* accelClip,
    const AudioClipBuffer* sustainedClip
) noexcept {
    idle_clip_ = idleClip;
    accel_clip_ = accelClip;
    sustained_clip_ = sustainedClip;
    idle_pos_ = 0.0;
    accel_pos_ = 0.0;
    sustained_pos_ = 0.0;
    accel_finished_ = false;
}

void SampledDieselEngine::reset() noexcept {
    target_ = AudioTelemetry{};
    smoothed_rpm_ = config_.idle_rpm;
    smoothed_throttle_ = 0.0f;
    smoothed_load_ = 0.0f;
    smoothed_gain_ = 0.0f;
    smoothed_idle_rate_ = 1.0f;
    smoothed_accel_rate_ = 1.0f;
    smoothed_sustained_rate_ = 1.0f;
    accel_env_ = 0.0f;
    sustained_env_ = 0.0f;
    idle_pos_ = 0.0;
    accel_pos_ = 0.0;
    sustained_pos_ = 0.0;
    accel_finished_ = false;
}

void SampledDieselEngine::setTelemetry(const AudioTelemetry& telemetry) noexcept {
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

void SampledDieselEngine::process(
    float* outInterleavedStereo,
    std::size_t frameCount,
    std::uint32_t sampleRate
) noexcept {
    if (outInterleavedStereo == nullptr || frameCount == 0) {
        return;
    }
    if (sampleRate == 0 || !hasValidIdleClip()) {
        std::fill_n(outInterleavedStereo, frameCount * 2, 0.0f);
        return;
    }

    const float sr = static_cast<float>(sampleRate);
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
    const float rateCoeff = onePoleCoeff(config_.rate_smoothing_hz, sr);
    const float attackCoeff = timeConstantCoeff(config_.accel_attack_seconds, sr);
    const float releaseCoeff = timeConstantCoeff(config_.accel_release_seconds, sr);

    const float rpmSpan = std::max(1.0f, config_.shift_rpm - config_.idle_rpm);

    const std::size_t idleCrossfade =
        computeCrossfadeFrames(*idle_clip_, config_.idle_loop_crossfade_seconds);

    const bool hasAccel = hasValidAccelClip();
    const std::size_t accelTotal = hasAccel ? accel_clip_->frame_count : 0;
    const std::size_t requestedEndFade = hasAccel
        ? static_cast<std::size_t>(
              std::max(1.0f, config_.accel_end_fade_seconds * static_cast<float>(accel_clip_->sample_rate))
          )
        : 0;
    const std::size_t accelEndFade = (hasAccel && accelTotal >= 8)
        ? std::min(requestedEndFade, accelTotal / 4)
        : 0;

    const bool hasSustained = hasValidSustainedClip();
    const std::size_t sustainedCrossfade = hasSustained
        ? computeCrossfadeFrames(*sustained_clip_, config_.sustained_loop_crossfade_seconds)
        : 0;

    const double idleSrRatio = static_cast<double>(idle_clip_->sample_rate) / static_cast<double>(sampleRate);
    const double accelSrRatio = hasAccel
        ? (static_cast<double>(accel_clip_->sample_rate) / static_cast<double>(sampleRate))
        : 1.0;
    const double sustainedSrRatio = hasSustained
        ? (static_cast<double>(sustained_clip_->sample_rate) / static_cast<double>(sampleRate))
        : 1.0;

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

        const float rpmNorm = std::clamp((smoothed_rpm_ - config_.idle_rpm) / rpmSpan, 0.0f, 1.0f);
        const float targetIdleRate = std::clamp(0.96f + 0.14f * rpmNorm, 0.92f, 1.12f);
        const float targetAccelRate = std::clamp(0.88f + 0.28f * rpmNorm, 0.85f, 1.20f);
        const float targetSustainedRate = std::clamp(0.90f + 0.24f * rpmNorm, 0.88f, 1.18f);
        smoothed_idle_rate_ += (targetIdleRate - smoothed_idle_rate_) * rateCoeff;
        smoothed_accel_rate_ += (targetAccelRate - smoothed_accel_rate_) * rateCoeff;
        smoothed_sustained_rate_ += (targetSustainedRate - smoothed_sustained_rate_) * rateCoeff;

        const float loadDemand = (hasAccel || hasSustained)
            ? std::clamp(smoothed_throttle_ * 0.72f + rpmNorm * 0.45f, 0.0f, 1.0f)
            : 0.0f;
        const float envCoeff = (loadDemand > accel_env_) ? attackCoeff : releaseCoeff;
        accel_env_ = killDenormal(accel_env_ + (loadDemand - accel_env_) * envCoeff);

        // Layer A: Continuous idle loop with equal-power crossfade
        float idleL = 0.0f;
        float idleR = 0.0f;
        sampleLoopCrossfadedStereo(
            *idle_clip_,
            idle_pos_,
            static_cast<double>(smoothed_idle_rate_) * idleSrRatio,
            idleCrossfade,
            idleL,
            idleR
        );

        // Layer B: Non-looping acceleration transient with click-free end fade
        float accelL = 0.0f;
        float accelR = 0.0f;
        float sustainBlend = 0.0f;
        if (hasAccel) {
            if (accel_env_ < 0.015f && loadDemand < 0.015f) {
                accel_pos_ = 0.0;
                accel_finished_ = false;
                sustainBlend = 0.0f;
            } else if (!accel_finished_ && accel_env_ > 0.005f) {
                sampleLinearStereo(*accel_clip_, accel_pos_, accelL, accelR);
                if (accelEndFade > 0) {
                    const double fadeStart = static_cast<double>(accelTotal - accelEndFade);
                    if (accel_pos_ >= fadeStart) {
                        const float u = std::clamp(
                            static_cast<float>((accel_pos_ - fadeStart) / static_cast<double>(accelEndFade)),
                            0.0f,
                            1.0f
                        );
                        const float endGain = std::cos(u * kHalfPi);
                        accelL *= endGain;
                        accelR *= endGain;
                    }
                }
                const float progress = static_cast<float>(
                    accel_pos_ / static_cast<double>(std::max<std::size_t>(1, accelTotal - 1))
                );
                sustainBlend = hasSustained ? smoothstep01(0.25f, 0.65f, progress) : 0.0f;

                accel_pos_ += static_cast<double>(smoothed_accel_rate_) * accelSrRatio;
                if (accel_pos_ >= static_cast<double>(accelTotal - 1)) {
                    accel_pos_ = static_cast<double>(accelTotal - 1);
                    accel_finished_ = true;
                }
            } else if (accel_finished_) {
                sustainBlend = hasSustained ? 1.0f : 0.0f;
            }
        } else if (hasSustained) {
            sustainBlend = 1.0f;
        }

        // Layer C: Sustained load loop for prolonged throttle
        float sustainedL = 0.0f;
        float sustainedR = 0.0f;
        const float sustainedTarget = hasSustained ? (loadDemand * sustainBlend) : 0.0f;
        const float sustCoeff = (sustainedTarget > sustained_env_) ? attackCoeff : releaseCoeff;
        sustained_env_ = killDenormal(sustained_env_ + (sustainedTarget - sustained_env_) * sustCoeff);

        if (hasSustained && sustained_env_ > 0.002f) {
            sampleLoopCrossfadedStereo(
                *sustained_clip_,
                sustained_pos_,
                static_cast<double>(smoothed_sustained_rate_) * sustainedSrRatio,
                sustainedCrossfade,
                sustainedL,
                sustainedR
            );
        } else if (hasSustained && sustained_env_ < 0.002f && loadDemand < 0.015f) {
            sustained_pos_ = 0.0;
        }

        const float activeLoadEnv = std::max(accel_env_, sustained_env_);
        const float idleGain = (1.0f - 0.55f * activeLoadEnv) * (0.85f + 0.15f * rpmNorm);
        const float loadGainScale = 0.65f + 0.35f * smoothed_load_;
        const float accelTransientGain = accel_env_ * (1.0f - 0.85f * sustainBlend) * loadGainScale;
        const float sustainedGain = sustained_env_ * loadGainScale;

        float outL = (idleL * idleGain + accelL * accelTransientGain + sustainedL * sustainedGain) *
                     smoothed_gain_;
        float outR = (idleR * idleGain + accelR * accelTransientGain + sustainedR * sustainedGain) *
                     smoothed_gain_;

        if (!std::isfinite(outL)) outL = 0.0f;
        if (!std::isfinite(outR)) outR = 0.0f;

        outInterleavedStereo[i * 2 + 0] =
            std::clamp(outL, -config_.max_output_amplitude, config_.max_output_amplitude);
        outInterleavedStereo[i * 2 + 1] =
            std::clamp(outR, -config_.max_output_amplitude, config_.max_output_amplitude);
    }
}

bool SampledDieselEngine::hasValidIdleClip() const noexcept {
    return idle_clip_ != nullptr && idle_clip_->isValid();
}

bool SampledDieselEngine::hasValidAccelClip() const noexcept {
    return accel_clip_ != nullptr && accel_clip_->isValid();
}

bool SampledDieselEngine::hasValidSustainedClip() const noexcept {
    return sustained_clip_ != nullptr && sustained_clip_->isValid();
}

const SampledDieselConfig& SampledDieselEngine::config() const noexcept { return config_; }
float SampledDieselEngine::smoothedRpm() const noexcept { return smoothed_rpm_; }
float SampledDieselEngine::accelEnvelope() const noexcept { return accel_env_; }
float SampledDieselEngine::sustainedEnvelope() const noexcept { return sustained_env_; }
float SampledDieselEngine::smoothedGain() const noexcept { return smoothed_gain_; }
double SampledDieselEngine::idlePositionFrames() const noexcept { return idle_pos_; }
double SampledDieselEngine::accelPositionFrames() const noexcept { return accel_pos_; }
double SampledDieselEngine::sustainedPositionFrames() const noexcept { return sustained_pos_; }
bool SampledDieselEngine::accelFinished() const noexcept { return accel_finished_; }

} // namespace offroad::audio
