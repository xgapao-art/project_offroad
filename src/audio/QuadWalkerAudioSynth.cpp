#include "audio/QuadWalkerAudioSynth.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::audio {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kHalfPi = 1.57079632679489661923f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kMaxMasterGain = 2.0f;

// Subtle per-leg pitch/formant offsets and stereo placement.
constexpr std::array<float, 4> kLegScale{0.95f, 1.04f, 0.90f, 1.07f};
constexpr std::array<float, 4> kLegPan{-0.32f, +0.32f, -0.38f, +0.38f};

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
    const std::uint32_t u = state >> 8;
    return (static_cast<float>(u) * (1.0f / 8388607.5f)) - 1.0f;
}

float nextZeroOneRandom(std::uint32_t& state) noexcept {
    return 0.5f + 0.5f * nextUnitRandom(state);
}

float wrappedPhase(double phase) noexcept {
    return static_cast<float>(phase - std::floor(phase));
}

void advancePhase(double& phase, float freqHz, double srDouble) noexcept {
    phase += static_cast<double>(freqHz) / srDouble;
    if (phase >= 1.0) {
        phase -= std::floor(phase);
    }
}

float bandpassNoise1Pole(
    float noise,
    float& hpPrev,
    float& hpState,
    float& lpState,
    float hpCoeff,
    float lpCoeff
) noexcept {
    hpState = killDenormal(hpCoeff * (hpState + noise - hpPrev));
    hpPrev = noise;
    lpState = killDenormal(lpState + (hpState - lpState) * lpCoeff);
    return lpState;
}

} // namespace

float QuadWalkerAudioSynth::TwoPoleLP::process(float x, float coeff) noexcept {
    s1 = killDenormal(s1 + (x - s1) * coeff);
    s2 = killDenormal(s2 + (s1 - s2) * coeff);
    return s2;
}

void QuadWalkerAudioSynth::TwoPoleLP::reset() noexcept {
    s1 = 0.0f;
    s2 = 0.0f;
}

QuadWalkerAudioSynth::QuadWalkerAudioSynth(QuadWalkerAudioConfig config)
    : config_(config) {
    config_.transformer_base_hz = std::clamp(
        sanitizeFinite(config_.transformer_base_hz, 50.0f), 30.0f, 120.0f);
    config_.max_output_amplitude = std::clamp(
        sanitizeFinite(config_.max_output_amplitude, 0.95f), 0.05f, 1.0f);
    reset();
}

void QuadWalkerAudioSynth::reset() noexcept {
    target_ = AudioTelemetry{};
    smoothed_gain_ = 0.0f;
    smoothed_load_ = 0.0f;
    smoothed_crouch_vel_ = 0.0f;
    prev_crouch_amount_ = 0.0f;
    prev_crouch_moving_ = false;
    crouch_lock_armed_ = false;
    stand_lock_armed_ = false;

    hum_phase_ = 0.0;
    tremor_phase_ = 0.0;
    hum_lp_state_ = 0.0f;
    lam_hp_prev_ = 0.0f;
    lam_hp_state_ = 0.0f;
    lam_lp_state_ = 0.0f;

    pump_am_phase_ = 0.0;
    crouch_hiss_env_ = 0.0f;
    crouch_hiss_hp_prev_ = 0.0f;
    crouch_hiss_hp_state_ = 0.0f;
    crouch_hiss_lp_ = 0.0f;
    crouch_pump_lp_ = 0.0f;
    crouch_lock_env_ = 0.0f;
    crouch_lock_phase_ = 0.0;
    crouch_lock_noise_env_ = 0.0f;
    crouch_lock_noise_lp_ = 0.0f;

    leg_bus_env_ = 0.0f;
    bus_warmth_lp_l_.reset();
    bus_warmth_lp_r_.reset();

    dc_prev_in_l_ = 0.0f;
    dc_state_l_ = 0.0f;
    dc_prev_in_r_ = 0.0f;
    dc_state_r_ = 0.0f;

    legs_ = {};
    prng_state_ = 0x9E3779B9u;
}

void QuadWalkerAudioSynth::setTelemetry(const AudioTelemetry& telemetry) noexcept {
    AudioTelemetry clean{};
    clean.valid = telemetry.valid;
    clean.is_walker = telemetry.is_walker;
    clean.engine_running = telemetry.engine_running;
    clean.paused = telemetry.paused;
    clean.master_gain = std::clamp(sanitizeFinite(telemetry.master_gain, 0.0f), 0.0f, kMaxMasterGain);

    clean.walker.horiz_speed_mps = std::clamp(
        sanitizeFinite(telemetry.walker.horiz_speed_mps, 0.0f), 0.0f, 30.0f);
    clean.walker.gait_freq_hz = std::clamp(
        sanitizeFinite(telemetry.walker.gait_freq_hz, 0.0f), 0.0f, 8.0f);
    clean.walker.drive_input = std::clamp(
        sanitizeFinite(telemetry.walker.drive_input, 0.0f), -1.0f, 1.0f);
    clean.walker.crouch_amount = std::clamp(
        sanitizeFinite(telemetry.walker.crouch_amount, 0.0f), 0.0f, 1.0f);
    clean.walker.crouch_velocity = std::clamp(
        sanitizeFinite(telemetry.walker.crouch_velocity, 0.0f), -4.0f, 4.0f);
    clean.walker.low_range = telemetry.walker.low_range;
    clean.walker.belly_frozen_in_ice = telemetry.walker.belly_frozen_in_ice;
    clean.walker.ice_entrapment = std::clamp(
        sanitizeFinite(telemetry.walker.ice_entrapment, 0.0f), 0.0f, 1.0f);
    clean.walker.snow_plow_drag_n = std::clamp(
        sanitizeFinite(telemetry.walker.snow_plow_drag_n, 0.0f), 0.0f, 60000.0f);
    clean.walker.snow_belly_drag_n = std::clamp(
        sanitizeFinite(telemetry.walker.snow_belly_drag_n, 0.0f), 0.0f, 60000.0f);

    for (std::size_t i = 0; i < 4; ++i) {
        const auto& src = telemetry.walker.legs[i];
        auto& dst = clean.walker.legs[i];
        dst.swinging = src.swinging;
        dst.grounded = src.grounded;
        dst.frozen_in_ice = src.frozen_in_ice;
        dst.phase = std::clamp(sanitizeFinite(src.phase, 0.0f), 0.0f, 1.0f);
        dst.ice_pull_force_n = std::clamp(
            sanitizeFinite(src.ice_pull_force_n, 0.0f), 0.0f, 80000.0f);
        dst.water_submersion_m = std::clamp(
            sanitizeFinite(src.water_submersion_m, 0.0f), 0.0f, 5.0f);
    }

    target_ = clean;
}

void QuadWalkerAudioSynth::triggerFootEvent(const WalkerFootEventTelemetry& ev) noexcept {
    if (ev.leg_index >= 4u) {
        return;
    }
    LegVoice& v = legs_[ev.leg_index];
    const float impactSpeed = std::clamp(std::abs(sanitizeFinite(ev.impact_speed_mps, 0.0f)), 0.0f, 12.0f);
    const float horizSpeed = std::clamp(std::abs(sanitizeFinite(ev.horiz_speed_mps, 0.0f)), 0.0f, 12.0f);
    const float springForce = std::clamp(sanitizeFinite(ev.spring_force_n, 0.0f), 0.0f, 40000.0f);
    const float walkerSpeed = target_.walker.horiz_speed_mps;

    // Gentle per-step randomization (+/-10% pitch & gain) so fast trotting rolls naturally.
    v.step_pitch_var = 0.90f + 0.20f * nextZeroOneRandom(prng_state_);
    v.step_gain_var = 0.90f + 0.20f * nextZeroOneRandom(prng_state_);

    // Smoothly soften rapid overlapping footsteps at fast cruise (14 km/h = ~3.9 m/s)
    // without flattening them.
    const float cruiseSoften = std::clamp(1.0f - (walkerSpeed - 2.0f) * 0.05f, 0.86f, 1.0f);

    if (ev.is_touchdown) {
        const float weightNorm = std::clamp(
            0.58f + 0.18f * impactSpeed + 0.000014f * springForce + 0.12f * target_.walker.crouch_amount,
            0.54f,
            1.15f
        ) * v.step_gain_var * cruiseSoften;

        v.stomp_impact = weightNorm;
        v.stomp_sub_env = 1.0f;
        v.stomp_sub_attack = 0.0f;
        v.stomp_sub_phase = 0.0;
        v.stomp_surface = ev.surface;
        v.knock_c_phase = 0.0;
        v.knock_m_phase = 0.0;
        v.ice_tap_phase = 0.0;
        v.surf_attack = 0.0f;
        v.surf_mod_phase = 0.0;
        v.bubbles = {};

        // Delayed subtle hydraulic knee settle (~90-115 ms after impact)
        v.settle_delay_sec = 0.090f + 0.008f * static_cast<float>(ev.leg_index);

        const float legPitch = kLegScale[ev.leg_index] * v.step_pitch_var;
        switch (ev.surface) {
        case WalkerSurfaceType::FirmGround:
            v.stomp_sub_freq = 84.0f * legPitch;
            v.stomp_sub_end_freq = 26.0f;
            v.stomp_sub_decay_sec = 0.145f;
            v.stomp_sub_gain = 1.00f;
            v.knock_env = 0.96f * weightNorm;
            v.ice_tap_env = 0.0f;
            v.surf_env = 0.65f * weightNorm;
            v.surf_attack_sec = 0.009f;
            v.surf_decay_sec = 0.075f;
            break;
        case WalkerSurfaceType::Ice:
            v.stomp_sub_freq = 82.0f * legPitch;
            v.stomp_sub_end_freq = 26.0f;
            v.stomp_sub_decay_sec = 0.135f;
            v.stomp_sub_gain = 0.92f;
            v.knock_env = 0.88f * weightNorm;
            v.ice_tap_env = 0.42f * weightNorm;
            v.surf_env = 0.42f * weightNorm;
            v.surf_attack_sec = 0.008f;
            v.surf_decay_sec = 0.060f;
            break;
        case WalkerSurfaceType::Snow:
            // Soft, dark, muffled crunch — clearly audible above idle hum, softer/darker than firm.
            v.stomp_sub_freq = 66.0f * legPitch;
            v.stomp_sub_end_freq = 24.0f;
            v.stomp_sub_decay_sec = 0.135f;
            v.stomp_sub_gain = 0.60f;
            v.knock_env = 0.0f;
            v.ice_tap_env = 0.0f;
            v.surf_env = 0.84f * weightNorm;
            v.surf_attack_sec = 0.026f; // gradual crush swell, never a sharp crack
            v.surf_decay_sec = 0.140f;
            break;
        case WalkerSurfaceType::MudSand:
            v.stomp_sub_freq = 72.0f * legPitch;
            v.stomp_sub_end_freq = 24.0f;
            v.stomp_sub_decay_sec = 0.140f;
            v.stomp_sub_gain = 0.78f;
            v.knock_env = 0.16f * weightNorm;
            v.ice_tap_env = 0.0f;
            v.surf_env = 0.72f * weightNorm;
            v.surf_attack_sec = 0.020f;
            v.surf_decay_sec = 0.130f;
            break;
        case WalkerSurfaceType::Water:
            // Muffled underwater thud + warm low-end slosh + 3 vivid rising bubbles.
            v.stomp_sub_freq = 72.0f * legPitch;
            v.stomp_sub_end_freq = 28.0f;
            v.stomp_sub_decay_sec = 0.150f;
            v.stomp_sub_gain = 0.64f;
            v.knock_env = 0.0f;
            v.ice_tap_env = 0.0f;
            v.surf_env = 0.86f * weightNorm;
            v.surf_attack_sec = 0.032f; // rounded displacement surge, NO static pop!
            v.surf_decay_sec = 0.220f;
            for (std::size_t bi = 0; bi < v.bubbles.size(); ++bi) {
                auto& b = v.bubbles[bi];
                b.active = true;
                b.delay_sec = 0.012f + 0.052f * static_cast<float>(bi) + 0.028f * nextZeroOneRandom(prng_state_);
                b.age_sec = 0.0f;
                b.duration_sec = 0.022f + 0.026f * nextZeroOneRandom(prng_state_);
                b.freq_start = 310.0f + 290.0f * nextZeroOneRandom(prng_state_);
                b.freq_end = std::min(1080.0f, b.freq_start * (1.45f + 0.45f * nextZeroOneRandom(prng_state_)));
                b.amp = (0.14f + 0.10f * nextZeroOneRandom(prng_state_)) * weightNorm;
                b.phase = 0.0;
            }
            break;
        }
    }

    // Smoothly soften lift-off pneumatics at cruising speed (down to ~28% floor instead of 0%).
    const bool anyFrozen = target_.walker.belly_frozen_in_ice ||
        target_.walker.legs[0].frozen_in_ice || target_.walker.legs[1].frozen_in_ice ||
        target_.walker.legs[2].frozen_in_ice || target_.walker.legs[3].frozen_in_ice;
    const float slowFactor = std::clamp(1.0f - (walkerSpeed / 3.8f) * 0.72f, 0.28f, 1.0f);
    if (ev.is_liftoff && !target_.walker.legs[ev.leg_index].frozen_in_ice) {
        const float hissAmt = std::max(slowFactor * 0.70f, anyFrozen ? 0.65f : 0.0f);
        v.clack_env = std::max(v.clack_env, 0.56f * hissAmt);
        v.clack_phase = 0.0;
        v.hiss_env = std::max(v.hiss_env, 0.46f * hissAmt);
    }

    if (ev.is_slip_smear && !target_.walker.legs[ev.leg_index].frozen_in_ice) {
        v.slip_env = std::max(v.slip_env, std::clamp(0.32f + horizSpeed * 0.10f, 0.32f, 0.72f));
    }
}

void QuadWalkerAudioSynth::process(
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
    const float dt = 1.0f / sr;

    const bool active = target_.valid && target_.is_walker && target_.engine_running && !target_.paused;
    const float targetGain = active ? target_.master_gain : 0.0f;

    bool anyLegFrozen = target_.walker.belly_frozen_in_ice;
    float totalIcePullN = 0.0f;
    int swingingCount = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& l = target_.walker.legs[i];
        anyLegFrozen = anyLegFrozen || l.frozen_in_ice;
        totalIcePullN += l.ice_pull_force_n;
        if (l.swinging && !l.frozen_in_ice) {
            ++swingingCount;
        }
    }

    const float speedNorm = std::clamp(target_.walker.horiz_speed_mps / 4.2f, 0.0f, 1.0f);
    const float slowHissGate = std::clamp(1.0f - (target_.walker.horiz_speed_mps / 3.8f) * 0.72f, 0.28f, 1.0f);
    const float driveNorm = std::abs(target_.walker.drive_input);
    const float crouchEffort = std::clamp(std::abs(target_.walker.crouch_velocity) * 1.15f, 0.0f, 1.0f);
    const float snowDragNorm = std::clamp(
        (target_.walker.snow_plow_drag_n + target_.walker.snow_belly_drag_n) / 14000.0f,
        0.0f,
        1.0f
    );
    const float iceStrainNorm = std::clamp(
        (totalIcePullN / 12000.0f) + (anyLegFrozen ? (0.40f * driveNorm) : 0.0f) +
            0.25f * target_.walker.ice_entrapment * driveNorm,
        0.0f,
        1.0f
    );
    const float lowRangeTorque = (target_.walker.low_range && driveNorm > 0.05f) ? 0.14f : 0.0f;
    const float targetLoad = active
        ? std::clamp(
              0.24f * speedNorm +
                  0.14f * (static_cast<float>(swingingCount) * 0.5f) +
                  0.14f * driveNorm +
                  0.45f * crouchEffort +
                  0.58f * snowDragNorm +
                  0.62f * iceStrainNorm +
                  lowRangeTorque,
              0.0f,
              1.0f
          )
        : 0.0f;

    if (active) {
        const bool crouchMoving = std::abs(target_.walker.crouch_velocity) > 0.08f;
        if (crouchMoving && !prev_crouch_moving_) {
            // Hydraulic dump hiss at start of crouch or stand transition (restored).
            crouch_hiss_env_ = std::max(crouch_hiss_env_, 0.90f);
        }
        prev_crouch_moving_ = crouchMoving;

        if (target_.walker.crouch_velocity > 0.08f) {
            crouch_lock_armed_ = true;
            stand_lock_armed_ = false;
        } else if (target_.walker.crouch_velocity < -0.08f) {
            stand_lock_armed_ = true;
            crouch_lock_armed_ = false;
        }

        if (crouch_lock_armed_ && target_.walker.crouch_amount >= 0.96f && prev_crouch_amount_ < 0.96f) {
            crouch_lock_env_ = 1.0f;
            crouch_lock_noise_env_ = 0.85f;
            crouch_lock_phase_ = 0.0;
            crouch_lock_armed_ = false;
        }
        if (stand_lock_armed_ && target_.walker.crouch_amount <= 0.04f && prev_crouch_amount_ > 0.04f) {
            crouch_lock_env_ = 0.80f;
            crouch_lock_noise_env_ = 0.65f;
            crouch_lock_phase_ = 0.0;
            stand_lock_armed_ = false;
        }
        prev_crouch_amount_ = target_.walker.crouch_amount;

        // Edge-detect leg swing start / direction reversal (unfrozen legs only).
        // Keep valve hiss softened (not muted) at cruising speed so 14 km/h stays articulated.
        for (std::size_t i = 0; i < 4; ++i) {
            const auto& lt = target_.walker.legs[i];
            LegVoice& lv = legs_[i];
            if (!lt.frozen_in_ice) {
                const bool startedSwing = lt.swinging && !lv.prev_swinging;
                const bool phaseWrap = lt.swinging && (lt.phase + 0.5f < lv.prev_phase);
                if (startedSwing || phaseWrap) {
                    const float ventScale = std::max(slowHissGate * 0.72f, (anyLegFrozen || snowDragNorm > 0.3f) ? 0.65f : 0.0f);
                    lv.clack_env = std::max(lv.clack_env, 0.44f + 0.36f * ventScale);
                    lv.clack_phase = 0.0;
                    lv.hiss_env = std::max(lv.hiss_env, 0.38f * ventScale);
                }
            }
            lv.prev_swinging = lt.swinging && !lt.frozen_in_ice;
            lv.prev_phase = lt.phase;
        }
    }

    const float gainCoeff = onePoleCoeff(config_.gain_smoothing_hz, sr);
    const float loadCoeff = onePoleCoeff(config_.load_smoothing_hz, sr);
    const float crouchVelCoeff = onePoleCoeff(10.0f, sr);
    const float legActSmooth = onePoleCoeff(22.0f, sr);
    const float dcBlockR = std::exp(-kTwoPi * 18.0f / sr);

    // Approved transformer hum coefficients (untouched)
    const float lamHpCoeff = std::exp(-kTwoPi * 1400.0f / sr);
    const float lamLpCoeff = onePoleCoeff(2800.0f, sr);

    // Balanced leg/crouch coefficients: clear mechanical presence without shrill hi-hat/static fizz.
    const float actHpCoeff = std::exp(-kTwoPi * 260.0f / sr);
    const float actLpCoeff = onePoleCoeff(1150.0f, sr);

    const float hissHpCoeff = std::exp(-kTwoPi * 520.0f / sr);
    const float hissLpCoeff = onePoleCoeff(1850.0f, sr);
    const float hissDecay = std::exp(-1.0f / (0.068f * sr));

    const float clackHpCoeff = std::exp(-kTwoPi * 130.0f / sr);
    const float clackLpCoeff = onePoleCoeff(920.0f, sr);
    const float clackDecay = std::exp(-1.0f / (0.022f * sr));

    const float knockHpCoeff = std::exp(-kTwoPi * 160.0f / sr);
    const float knockLpCoeff = onePoleCoeff(920.0f, sr);
    const float knockDecay = std::exp(-1.0f / (0.028f * sr));

    const float iceTapLpCoeff = onePoleCoeff(1450.0f, sr);
    const float iceTapDecay = std::exp(-1.0f / (0.024f * sr));

    const float settleDecay = std::exp(-1.0f / (0.048f * sr));
    const float settleLpCoeff = onePoleCoeff(620.0f, sr);

    const float slipDecay = std::exp(-1.0f / (0.110f * sr));
    const float slipHpCoeff = std::exp(-kTwoPi * 180.0f / sr);
    const float slipLpCoeff = onePoleCoeff(920.0f, sr);

    const float creakDecay = std::exp(-1.0f / (0.088f * sr));
    const float creakHpCoeff = std::exp(-kTwoPi * 160.0f / sr);
    const float creakLpCoeff = onePoleCoeff(780.0f, sr);

    // Restored crouch 1-pole filter/envelope coefficients
    const float crouchHissDecay = std::exp(-1.0f / (0.340f * sr));
    const float crouchPumpLpCoeff = onePoleCoeff(135.0f, sr);
    const float crouchLockDecay = std::exp(-1.0f / (0.125f * sr));
    const float crouchLockNoiseDecay = std::exp(-1.0f / (0.065f * sr));
    const float crouchLockNoiseLpCoeff = onePoleCoeff(780.0f, sr);

    const float busWarmthLpCoeff = onePoleCoeff(2500.0f, sr);
    const float busAtkCoeff = onePoleCoeff(55.0f, sr);
    const float busRelCoeff = onePoleCoeff(4.5f, sr);

    const float subAttackCoeff = 1.0f / std::max(1.0f, 0.005f * sr);

    for (std::size_t i = 0; i < frameCount; ++i) {
        smoothed_gain_ += (targetGain - smoothed_gain_) * gainCoeff;
        smoothed_load_ += (targetLoad - smoothed_load_) * loadCoeff;
        smoothed_crouch_vel_ += (target_.walker.crouch_velocity - smoothed_crouch_vel_) * crouchVelCoeff;

        if (smoothed_gain_ < 1.0e-6f && targetGain == 0.0f) {
            smoothed_gain_ = 0.0f;
            smoothed_load_ = 0.0f;
            smoothed_crouch_vel_ = 0.0f;
            leg_bus_env_ = 0.0f;
            for (auto& lv : legs_) {
                lv.stomp_sub_env = 0.0f;
                lv.knock_env = 0.0f;
                lv.ice_tap_env = 0.0f;
                lv.surf_env = 0.0f;
                lv.hiss_env = 0.0f;
                lv.clack_env = 0.0f;
                lv.settle_delay_sec = 0.0f;
                lv.settle_env = 0.0f;
                lv.slip_env = 0.0f;
                lv.creak_env = 0.0f;
                lv.actuator_activity = 0.0f;
                lv.strain_activity = 0.0f;
                lv.bubbles = {};
            }
            crouch_hiss_env_ = 0.0f;
            crouch_lock_env_ = 0.0f;
            crouch_lock_noise_env_ = 0.0f;
            bus_warmth_lp_l_.reset();
            bus_warmth_lp_r_.reset();
            outInterleavedStereo[i * 2 + 0] = 0.0f;
            outInterleavedStereo[i * 2 + 1] = 0.0f;
            continue;
        }

        // ------------------------------------------------------------------
        // Layer 1: Approved European Iron-Core Transformer Hum (KEPT INTACT)
        // ------------------------------------------------------------------
        advancePhase(tremor_phase_, 2.1f + 1.6f * smoothed_load_, srDouble);
        const float tremor = 1.0f + (0.04f + 0.09f * smoothed_load_) * std::sin(kTwoPi * wrappedPhase(tremor_phase_));

        const float humHz = config_.transformer_base_hz * (1.0f + 0.025f * smoothed_load_);
        advancePhase(hum_phase_, humHz, srDouble);
        const float hp = wrappedPhase(hum_phase_);
        const float humRaw =
            0.38f * std::sin(kTwoPi * hp) +
            (0.52f + 0.14f * smoothed_load_) * std::sin(kTwoPi * 2.0f * hp) +
            (0.28f + 0.12f * smoothed_load_) * std::sin(kTwoPi * 3.0f * hp) +
            (0.22f + 0.10f * smoothed_load_) * std::sin(kTwoPi * 4.0f * hp) +
            (0.13f + 0.09f * smoothed_load_) * std::sin(kTwoPi * 5.0f * hp) +
            (0.10f + 0.08f * smoothed_load_) * std::sin(kTwoPi * 6.0f * hp) +
            (0.06f + 0.06f * smoothed_load_) * std::sin(kTwoPi * 7.0f * hp) +
            (0.04f + 0.05f * smoothed_load_) * std::sin(kTwoPi * 8.0f * hp) +
            (0.03f + 0.04f * smoothed_load_) * std::sin(kTwoPi * 9.0f * hp);
        const float humDrive = 1.35f + 1.65f * smoothed_load_;
        const float humSat = std::tanh((humRaw + 0.12f * humRaw * humRaw) * humDrive);
        const float humCutoff = 480.0f + 470.0f * smoothed_load_;
        hum_lp_state_ = killDenormal(hum_lp_state_ + (humSat - hum_lp_state_) * onePoleCoeff(humCutoff, sr));

        const float lamNoise = bandpassNoise1Pole(
            nextUnitRandom(prng_state_), lam_hp_prev_, lam_hp_state_, lam_lp_state_, lamHpCoeff, lamLpCoeff);
        const float lamRattle = lamNoise * (0.045f + 0.075f * smoothed_load_) * (0.6f + 0.4f * std::abs(std::sin(kTwoPi * 2.0f * hp)));

        const float humGain = (config_.transformer_idle_level + config_.transformer_load_boost * smoothed_load_) * tremor;
        const float humL = (hum_lp_state_ + lamRattle) * humGain;
        const float humR = (hum_lp_state_ - lamRattle * 0.6f) * humGain;

        // ------------------------------------------------------------------
        // Layer 2: Dark, Heavy, Rounded Leg Voices (NO cymbal / NO TV static!)
        // ------------------------------------------------------------------
        float mechL = 0.0f;
        float mechR = 0.0f;

        for (std::size_t li = 0; li < 4; ++li) {
            const auto& lt = target_.walker.legs[li];
            LegVoice& lv = legs_[li];
            const float lScale = kLegScale[li] * lv.step_pitch_var;
            const float pan = kLegPan[li];
            const float gainL = std::sqrt(0.5f * (1.0f - pan));
            const float gainR = std::sqrt(0.5f * (1.0f + pan));

            const bool canActuate = active && !lt.frozen_in_ice;
            const float rawAct = (canActuate && lt.swinging)
                ? std::clamp(0.40f + 0.35f * speedNorm + 0.15f * driveNorm, 0.0f, 1.0f)
                : 0.0f;
            const float rawStrain = (canActuate && (anyLegFrozen || snowDragNorm > 0.25f) && driveNorm > 0.05f)
                ? std::clamp(0.35f * driveNorm + 0.55f * snowDragNorm + 0.45f * iceStrainNorm, 0.0f, 1.0f)
                : 0.0f;

            lv.actuator_activity += (rawAct - lv.actuator_activity) * legActSmooth;
            lv.strain_activity += (rawStrain - lv.strain_activity) * legActSmooth;

            float legMono = 0.0f;

            // Quiet dark hydraulic/gearbox whirr (240-820 Hz 2-pole LP + gear-tooth AM)
            if (lv.actuator_activity > 0.004f || lv.strain_activity > 0.004f) {
                const float toothHz = (16.0f + 20.0f * speedNorm - 5.0f * lv.strain_activity) * kLegScale[li];
                advancePhase(lv.gear_am_phase, std::max(9.0f, toothHz), srDouble);
                const float toothMod = 0.45f + 0.55f * std::pow(0.5f + 0.5f * std::sin(kTwoPi * wrappedPhase(lv.gear_am_phase)), 2.0f);

                const float an = nextUnitRandom(prng_state_);
                lv.act_hp_state = killDenormal(actHpCoeff * (lv.act_hp_state + an - lv.act_hp_prev));
                lv.act_hp_prev = an;
                const float actNoise = lv.act_lp.process(lv.act_hp_state, actLpCoeff);

                advancePhase(lv.micro_carrier_phase, (108.0f + 36.0f * speedNorm) * kLegScale[li], srDouble);
                const float microCarrier = std::sin(kTwoPi * wrappedPhase(lv.micro_carrier_phase)) * 0.12f;

                const float actAmp = std::clamp(lv.actuator_activity + 0.60f * lv.strain_activity, 0.0f, 1.1f);
                legMono += (actNoise * 1.15f + microCarrier) * toothMod * actAmp * config_.actuator_level * 0.58f;
            }

            // Periodic low resonant strain creaks (frozen ice / >1.2 m snow wall)
            if (lv.creak_cooldown_sec > 0.0f) {
                lv.creak_cooldown_sec -= dt;
            } else if (lv.strain_activity > 0.35f) {
                lv.creak_env = 0.65f * lv.strain_activity;
                lv.creak_phase = 0.0;
                lv.creak_cooldown_sec = 0.30f + 0.24f * nextZeroOneRandom(prng_state_);
            }
            if (lv.creak_env > 0.002f) {
                advancePhase(lv.creak_phase, 155.0f * kLegScale[li], srDouble);
                const float cn = nextUnitRandom(prng_state_);
                lv.creak_hp_state = killDenormal(creakHpCoeff * (lv.creak_hp_state + cn - lv.creak_hp_prev));
                lv.creak_hp_prev = cn;
                const float cNoise = lv.creak_lp.process(lv.creak_hp_state, creakLpCoeff);
                const float mod = 0.5f + 0.5f * std::sin(kTwoPi * wrappedPhase(lv.creak_phase));
                legMono += cNoise * mod * lv.creak_env * 0.16f;
                lv.creak_env = killDenormal(lv.creak_env * creakDecay);
            }

            // Heavily darkened, restrained valve hiss (slow steps / strain only; <1.15 kHz)
            if (lv.hiss_env > 0.001f) {
                const float hn = nextUnitRandom(prng_state_);
                lv.hiss_hp_state = killDenormal(hissHpCoeff * (lv.hiss_hp_state + hn - lv.hiss_hp_prev));
                lv.hiss_hp_prev = hn;
                const float hNoise = lv.hiss_lp.process(lv.hiss_hp_state, hissLpCoeff);
                legMono += hNoise * lv.hiss_env * config_.pneumatic_level * 0.45f;
                lv.hiss_env = killDenormal(lv.hiss_env * hissDecay);
            }

            // Dark low-mid mechanical relay knock (110-620 Hz 2-pole LP)
            if (lv.clack_env > 0.001f) {
                advancePhase(lv.clack_phase, 138.0f * lScale, srDouble);
                const float cn = nextUnitRandom(prng_state_);
                lv.clack_hp_state = killDenormal(clackHpCoeff * (lv.clack_hp_state + cn - lv.clack_hp_prev));
                lv.clack_hp_prev = cn;
                const float cNoise = lv.clack_lp.process(lv.clack_hp_state, clackLpCoeff);
                const float metal = std::sin(kTwoPi * wrappedPhase(lv.clack_phase)) * 0.45f + cNoise * 0.70f;
                legMono += metal * lv.clack_env * config_.pneumatic_level * 0.55f;
                lv.clack_env = killDenormal(lv.clack_env * clackDecay);
            }

            // Delayed dark hydraulic settle / knee crunch
            if (lv.settle_delay_sec > 0.0f) {
                lv.settle_delay_sec -= dt;
                if (lv.settle_delay_sec <= 0.0f) {
                    lv.settle_delay_sec = 0.0f;
                    lv.settle_env = 0.48f * std::max(0.5f, lv.stomp_impact);
                }
            }
            if (lv.settle_env > 0.001f) {
                const float sn = nextUnitRandom(prng_state_);
                legMono += lv.settle_lp.process(sn, settleLpCoeff) * lv.settle_env * config_.stomp_level * 0.32f;
                lv.settle_env = killDenormal(lv.settle_env * settleDecay);
            }

            // DARK, WEIGHTY, ROUNDED FOOTSTEP STOMP
            if (lv.stomp_sub_env > 0.001f || lv.knock_env > 0.001f ||
                lv.surf_env > 0.001f || lv.ice_tap_env > 0.001f) {
                // 1) Low-mid punch (82->25 Hz firm, 64->24 Hz snow, 70->28 Hz water)
                lv.stomp_sub_attack = std::min(1.0f, lv.stomp_sub_attack + subAttackCoeff);
                const float subAtkGain = std::sin(kHalfPi * lv.stomp_sub_attack);
                const float subDrop = std::exp(-1.0f / (0.032f * sr));
                const float subDecay = std::exp(-1.0f / (std::max(0.06f, lv.stomp_sub_decay_sec) * sr));
                lv.stomp_sub_freq = lv.stomp_sub_end_freq + (lv.stomp_sub_freq - lv.stomp_sub_end_freq) * subDrop;
                advancePhase(lv.stomp_sub_phase, lv.stomp_sub_freq, srDouble);
                const float sub = std::sin(kTwoPi * wrappedPhase(lv.stomp_sub_phase)) *
                    lv.stomp_sub_env * subAtkGain * lv.stomp_impact * lv.stomp_sub_gain;
                lv.stomp_sub_env = killDenormal(lv.stomp_sub_env * subDecay);

                // 2) Dark hollow mechanical joint knock (160-520 Hz, 2-pole LP, <50 ms — NO bright FM fizz!)
                float knock = 0.0f;
                if (lv.knock_env > 0.001f) {
                    advancePhase(lv.knock_c_phase, 195.0f * lScale, srDouble);
                    advancePhase(lv.knock_m_phase, 338.0f * lScale, srDouble);
                    const float hollowBody = std::sin(
                        kTwoPi * wrappedPhase(lv.knock_c_phase) +
                        0.42f * lv.knock_env * std::sin(kTwoPi * wrappedPhase(lv.knock_m_phase)));
                    const float kn = nextUnitRandom(prng_state_);
                    lv.knock_hp_state = killDenormal(knockHpCoeff * (lv.knock_hp_state + kn - lv.knock_hp_prev));
                    lv.knock_hp_prev = kn;
                    const float darkNoise = lv.knock_lp.process(lv.knock_hp_state, knockLpCoeff);
                    knock = (0.55f * hollowBody + 0.45f * darkNoise * 2.1f) * lv.knock_env * 0.44f;
                    lv.knock_env = killDenormal(lv.knock_env * knockDecay);
                }

                // 3) Subtle, dark ice tap (no sizzling fizz)
                float iceTap = 0.0f;
                if (lv.ice_tap_env > 0.001f) {
                    advancePhase(lv.ice_tap_phase, 760.0f * lScale, srDouble);
                    const float tapRaw = std::sin(kTwoPi * wrappedPhase(lv.ice_tap_phase));
                    iceTap = lv.ice_tap_lp.process(tapRaw, iceTapLpCoeff) * lv.ice_tap_env * 0.18f;
                    lv.ice_tap_env = killDenormal(lv.ice_tap_env * iceTapDecay);
                }

                // 4) Surface displacement / snow-crush / warm water slosh (2-pole LP + rounded swell!)
                float surf = 0.0f;
                if (lv.surf_env > 0.001f) {
                    const float atkInc = dt / std::max(0.004f, lv.surf_attack_sec);
                    lv.surf_attack = std::min(1.0f, lv.surf_attack + atkInc);
                    const float atkGain = std::sin(kHalfPi * lv.surf_attack);

                    float hpHz = 160.0f;
                    float lpHz = 950.0f;
                    float modAmt = 0.0f;
                    float modHz = 16.0f;
                    if (lv.stomp_surface == WalkerSurfaceType::Snow) {
                        hpHz = 180.0f;
                        lpHz = 950.0f;
                        modAmt = 0.30f; // soft granular crystal crush
                        modHz = 18.0f;
                    } else if (lv.stomp_surface == WalkerSurfaceType::Water) {
                        hpHz = 120.0f;
                        lpHz = 680.0f;
                        modAmt = 0.36f; // surging low-end water slosh
                        modHz = 7.5f;
                    } else if (lv.stomp_surface == WalkerSurfaceType::MudSand) {
                        hpHz = 130.0f;
                        lpHz = 680.0f;
                        modAmt = 0.25f;
                        modHz = 12.0f;
                    } else if (lv.stomp_surface == WalkerSurfaceType::Ice) {
                        hpHz = 210.0f;
                        lpHz = 1050.0f;
                    }

                    const float sn = nextUnitRandom(prng_state_);
                    const float sHpC = std::exp(-kTwoPi * hpHz / sr);
                    lv.surf_hp_state = killDenormal(sHpC * (lv.surf_hp_state + sn - lv.surf_hp_prev));
                    lv.surf_hp_prev = sn;
                    const float sFiltered = lv.surf_lp.process(lv.surf_hp_state, onePoleCoeff(lpHz, sr));

                    float mod = 1.0f;
                    if (modAmt > 0.0f) {
                        advancePhase(lv.surf_mod_phase, modHz * lv.step_pitch_var, srDouble);
                        mod = (1.0f - modAmt) + modAmt * (0.5f + 0.5f * std::sin(kTwoPi * wrappedPhase(lv.surf_mod_phase)));
                    }

                    surf = sFiltered * atkGain * mod * lv.surf_env * 1.15f;
                    if (lv.surf_attack >= 1.0f) {
                        lv.surf_env = killDenormal(lv.surf_env * std::exp(-1.0f / (std::max(0.03f, lv.surf_decay_sec) * sr)));
                    }
                }

                legMono += (sub + knock + iceTap + surf) * config_.stomp_level;
            }

            // Rising-pitch resonant water droplets / bubbles (what makes water sound wet, not static!)
            for (auto& b : lv.bubbles) {
                if (!b.active) {
                    continue;
                }
                if (b.delay_sec > 0.0f) {
                    b.delay_sec -= dt;
                    continue;
                }
                b.age_sec += dt;
                if (b.age_sec >= b.duration_sec) {
                    b.active = false;
                    continue;
                }
                const float u = b.age_sec / std::max(0.001f, b.duration_sec);
                const float freq = b.freq_start + (b.freq_end - b.freq_start) * (u * u);
                advancePhase(b.phase, freq, srDouble);
                const float env = std::sin(kPi * u);
                legMono += std::sin(kTwoPi * wrappedPhase(b.phase)) * env * env * b.amp * config_.stomp_level;
            }

            // Dark slip / smear scrape (modulated <760 Hz noise)
            if (lv.slip_env > 0.001f) {
                advancePhase(lv.slip_am_phase, 22.0f * lScale, srDouble);
                const float sln = nextUnitRandom(prng_state_);
                lv.slip_hp_state = killDenormal(slipHpCoeff * (lv.slip_hp_state + sln - lv.slip_hp_prev));
                lv.slip_hp_prev = sln;
                const float slNoise = lv.slip_lp.process(lv.slip_hp_state, slipLpCoeff);
                const float mod = 0.5f + 0.5f * std::sin(kTwoPi * wrappedPhase(lv.slip_am_phase));
                legMono += slNoise * mod * lv.slip_env * 0.24f;
                lv.slip_env = killDenormal(lv.slip_env * slipDecay);
            }

            mechL += legMono * gainL;
            mechR += legMono * gainR;
        }

        // Gentle non-transformer leg-bus warmth low-pass (-12 dB/oct above 2.5 kHz)
        // + loosened anti-stacking bus compression so footsteps cut clearly above the hum.
        mechL = bus_warmth_lp_l_.process(mechL, busWarmthLpCoeff);
        mechR = bus_warmth_lp_r_.process(mechR, busWarmthLpCoeff);
        const float busPeak = std::max(std::abs(mechL), std::abs(mechR));
        const float envCoeff = (busPeak > leg_bus_env_) ? busAtkCoeff : busRelCoeff;
        leg_bus_env_ = killDenormal(leg_bus_env_ + (busPeak - leg_bus_env_) * envCoeff);
        const float duck = (leg_bus_env_ > 0.58f) ? (1.0f / (1.0f + 1.15f * (leg_bus_env_ - 0.58f))) : 1.0f;
        mechL = std::tanh(mechL * duck * 0.92f) * 0.88f;
        mechR = std::tanh(mechR * duck * 0.92f) * 0.88f;

        // ------------------------------------------------------------------
        // Layer 3: Restored Heavy Industrial Hydraulic Crouch (X)
        // Routed directly around the leg-bus LP/compressor so its fluid hiss
        // and air dump remain vivid and unmasked.
        // ------------------------------------------------------------------
        float crouchMix = 0.0f;
        const float absCrouchVel = std::abs(smoothed_crouch_vel_);
        if (absCrouchVel > 0.02f) {
            const float cNorm = std::clamp(absCrouchVel * 1.1f, 0.0f, 1.0f);
            const bool down = smoothed_crouch_vel_ > 0.0f;

            // Filter cutoff shifts with hydraulic pressure (noise only, never a whistling tone).
            const float hissHpHz = down
                ? (700.0f + 500.0f * (1.0f - target_.walker.crouch_amount))
                : (500.0f + 400.0f * target_.walker.crouch_amount);
            const float hissLpHz = down
                ? (3600.0f - 1400.0f * target_.walker.crouch_amount)
                : (1800.0f + 1800.0f * (1.0f - target_.walker.crouch_amount));
            const float fluidHiss = bandpassNoise1Pole(
                nextUnitRandom(prng_state_),
                crouch_hiss_hp_prev_,
                crouch_hiss_hp_state_,
                crouch_hiss_lp_,
                std::exp(-kTwoPi * hissHpHz / sr),
                onePoleCoeff(hissLpHz, sr)
            );

            // Low gritty gear-pump rumble (filtered noise modulated at ~32-48 Hz)
            const float pumpHz = down ? 32.0f : 48.0f;
            advancePhase(pump_am_phase_, pumpHz, srDouble);
            const float pumpPulse = 0.35f + 0.65f * std::pow(0.5f + 0.5f * std::sin(kTwoPi * wrappedPhase(pump_am_phase_)), 3.0f);
            const float pn = nextUnitRandom(prng_state_);
            crouch_pump_lp_ = killDenormal(crouch_pump_lp_ + (pn - crouch_pump_lp_) * crouchPumpLpCoeff);

            crouchMix += (fluidHiss * 0.92f + crouch_pump_lp_ * pumpPulse * 1.45f) * cNorm * config_.crouch_level;
        }
        if (crouch_hiss_env_ > 0.001f) {
            const float h = bandpassNoise1Pole(
                nextUnitRandom(prng_state_),
                crouch_hiss_hp_prev_,
                crouch_hiss_hp_state_,
                crouch_hiss_lp_,
                std::exp(-kTwoPi * 950.0f / sr),
                onePoleCoeff(3800.0f, sr)
            );
            crouchMix += h * crouch_hiss_env_ * config_.crouch_level * 0.58f;
            crouch_hiss_env_ = killDenormal(crouch_hiss_env_ * crouchHissDecay);
        }
        if (crouch_lock_env_ > 0.001f || crouch_lock_noise_env_ > 0.001f) {
            advancePhase(crouch_lock_phase_, 56.0f, srDouble);
            const float lockThud = std::sin(kTwoPi * wrappedPhase(crouch_lock_phase_)) * crouch_lock_env_ * 0.95f;
            const float ln = nextUnitRandom(prng_state_);
            crouch_lock_noise_lp_ = killDenormal(crouch_lock_noise_lp_ + (ln - crouch_lock_noise_lp_) * crouchLockNoiseLpCoeff);
            crouchMix += (lockThud + crouch_lock_noise_lp_ * crouch_lock_noise_env_ * 0.8f) * config_.crouch_level * 1.15f;
            crouch_lock_env_ = killDenormal(crouch_lock_env_ * crouchLockDecay);
            crouch_lock_noise_env_ = killDenormal(crouch_lock_noise_env_ * crouchLockNoiseDecay);
        }

        // Combine lowered transformer hum, leg bus, and unchoked crouch mix.
        const float rawL = (humL + mechL + crouchMix) * smoothed_gain_;
        const float rawR = (humR + mechR + crouchMix) * smoothed_gain_;
        dc_state_l_ = killDenormal(rawL - dc_prev_in_l_ + dcBlockR * dc_state_l_);
        dc_prev_in_l_ = rawL;
        dc_state_r_ = killDenormal(rawR - dc_prev_in_r_ + dcBlockR * dc_state_r_);
        dc_prev_in_r_ = rawR;

        float outL = std::tanh(dc_state_l_);
        float outR = std::tanh(dc_state_r_);
        if (!std::isfinite(outL)) { outL = 0.0f; }
        if (!std::isfinite(outR)) { outR = 0.0f; }
        outInterleavedStereo[i * 2 + 0] = std::clamp(outL, -config_.max_output_amplitude, config_.max_output_amplitude);
        outInterleavedStereo[i * 2 + 1] = std::clamp(outR, -config_.max_output_amplitude, config_.max_output_amplitude);
    }
}

const QuadWalkerAudioConfig& QuadWalkerAudioSynth::config() const noexcept { return config_; }
float QuadWalkerAudioSynth::smoothedGain() const noexcept { return smoothed_gain_; }
float QuadWalkerAudioSynth::smoothedLoad() const noexcept { return smoothed_load_; }

} // namespace offroad::audio
