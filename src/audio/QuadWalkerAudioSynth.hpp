#pragma once

#include "audio/AudioTelemetry.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace offroad::audio {

/// Tunable parameters for the procedural quad_walker audio synthesizer.
/// Preserves the warm European iron-core transformer hum while rendering dark,
/// rounded, heavily low-passed mechanical footsteps, wet bubbling water sloshes,
/// soft muffled snow crunches, and weighty low-mid hydraulic crouch sweeps.
struct QuadWalkerAudioConfig {
    float transformer_base_hz = 50.0f;
    /// Calm idle target (~0.013-0.017 RMS, -8.8 dB vs prior 0.0415) so footsteps and crouch breathe.
    float transformer_idle_level = 0.032f;
    float transformer_load_boost = 0.045f;

    /// Subtle dark mechanical gear-whirr under footsteps.
    float actuator_level = 0.11f;
    /// Articulated pneumatic valve hiss (softened, not muted, at cruising speed).
    float pneumatic_level = 0.135f;
    /// Heavy, present footstep level (loosened bus compression for clear audibility).
    float stomp_level = 0.90f;
    /// Restored hydraulic crouch/stand ram + fluid hiss level.
    float crouch_level = 0.28f;

    float gain_smoothing_hz = 24.0f;
    float load_smoothing_hz = 8.0f;
    float max_output_amplitude = 0.95f;
};

/// Pure C++, deterministic, allocation-free procedural audio generator for quad_walker.
class QuadWalkerAudioSynth {
public:
    explicit QuadWalkerAudioSynth(QuadWalkerAudioConfig config = {});

    void reset() noexcept;
    void setTelemetry(const AudioTelemetry& telemetry) noexcept;
    void triggerFootEvent(const WalkerFootEventTelemetry& ev) noexcept;

    /// Generates `frameCount` interleaved stereo float32 samples at `sampleRate` Hz.
    void process(
        float* outInterleavedStereo,
        std::size_t frameCount,
        std::uint32_t sampleRate
    ) noexcept;

    [[nodiscard]] const QuadWalkerAudioConfig& config() const noexcept;
    [[nodiscard]] float smoothedGain() const noexcept;
    [[nodiscard]] float smoothedLoad() const noexcept;

private:
    struct TwoPoleLP {
        float s1 = 0.0f;
        float s2 = 0.0f;
        float process(float x, float coeff) noexcept;
        void reset() noexcept;
    };

    struct BubbleVoice {
        float delay_sec = 0.0f;
        float age_sec = 0.0f;
        float duration_sec = 0.0f;
        float freq_start = 360.0f;
        float freq_end = 680.0f;
        float amp = 0.0f;
        double phase = 0.0;
        bool active = false;
    };

    struct LegVoice {
        bool prev_swinging = false;
        float prev_phase = 0.0f;
        float actuator_activity = 0.0f;
        float strain_activity = 0.0f;

        // Per-step subtle variation (avoid robotic drum-machine repetition)
        float step_pitch_var = 1.0f;
        float step_gain_var = 1.0f;

        // Dark mechanical gear-tooth AM pulse + 2-pole filtered hydraulic whirr
        double gear_am_phase = 0.0;
        double micro_carrier_phase = 0.0;
        float act_hp_prev = 0.0f;
        float act_hp_state = 0.0f;
        TwoPoleLP act_lp{};

        // Dark, heavily attenuated valve hiss (slow steps / strain only)
        float hiss_env = 0.0f;
        float hiss_hp_prev = 0.0f;
        float hiss_hp_state = 0.0f;
        TwoPoleLP hiss_lp{};

        // Dark low-mid mechanical relay/joint knock
        float clack_env = 0.0f;
        float clack_hp_prev = 0.0f;
        float clack_hp_state = 0.0f;
        TwoPoleLP clack_lp{};
        double clack_phase = 0.0;

        // Rounded heavy footstep sub impact
        float stomp_sub_env = 0.0f;
        float stomp_sub_attack = 1.0f;
        float stomp_impact = 0.0f;
        double stomp_sub_phase = 0.0;
        float stomp_sub_freq = 82.0f;
        float stomp_sub_end_freq = 25.0f;
        float stomp_sub_decay_sec = 0.140f;
        float stomp_sub_gain = 0.85f;

        // Dark, steeply low-passed forged-steel joint knock (160-520 Hz, <60 ms)
        float knock_env = 0.0f;
        double knock_c_phase = 0.0;
        double knock_m_phase = 0.0;
        float knock_hp_prev = 0.0f;
        float knock_hp_state = 0.0f;
        TwoPoleLP knock_lp{};

        // Subtle brief ice brittle tap (heavily band-limited, no fizz)
        float ice_tap_env = 0.0f;
        double ice_tap_phase = 0.0;
        TwoPoleLP ice_tap_lp{};

        // Surface displacement / crunch / slosh noise with rounded attack swell
        float surf_env = 0.0f;
        float surf_attack = 1.0f;
        float surf_attack_sec = 0.012f;
        float surf_decay_sec = 0.080f;
        float surf_hp_prev = 0.0f;
        float surf_hp_state = 0.0f;
        TwoPoleLP surf_lp{};
        double surf_mod_phase = 0.0;
        WalkerSurfaceType stomp_surface = WalkerSurfaceType::FirmGround;

        // Rising-pitch resonant bubble/droplet texture for water steps
        std::array<BubbleVoice, 3> bubbles{};

        // Delayed dark hydraulic settle / servo-knee crunch
        float settle_delay_sec = 0.0f;
        float settle_env = 0.0f;
        TwoPoleLP settle_lp{};

        // Dark slip / smear scrape
        float slip_env = 0.0f;
        double slip_am_phase = 0.0;
        float slip_hp_prev = 0.0f;
        float slip_hp_state = 0.0f;
        TwoPoleLP slip_lp{};

        // Low resonant mechanical strain creak (frozen ice / >1.2 m snow)
        float creak_env = 0.0f;
        float creak_cooldown_sec = 0.0f;
        float creak_hp_prev = 0.0f;
        float creak_hp_state = 0.0f;
        TwoPoleLP creak_lp{};
        double creak_phase = 0.0;
    };

    QuadWalkerAudioConfig config_{};
    AudioTelemetry target_{};

    float smoothed_gain_ = 0.0f;
    float smoothed_load_ = 0.0f;
    float smoothed_crouch_vel_ = 0.0f;
    float prev_crouch_amount_ = 0.0f;
    bool prev_crouch_moving_ = false;
    bool crouch_lock_armed_ = false;
    bool stand_lock_armed_ = false;

    // Approved iron-core transformer hum state (kept intact)
    double hum_phase_ = 0.0;
    double tremor_phase_ = 0.0;
    float hum_lp_state_ = 0.0f;
    float lam_hp_prev_ = 0.0f;
    float lam_hp_state_ = 0.0f;
    float lam_lp_state_ = 0.0f;

    // Restored hydraulic crouch (X) state (1-pole fluid hiss + low gear-pump rumble)
    double pump_am_phase_ = 0.0;
    float crouch_hiss_env_ = 0.0f;
    float crouch_hiss_hp_prev_ = 0.0f;
    float crouch_hiss_hp_state_ = 0.0f;
    float crouch_hiss_lp_ = 0.0f;
    float crouch_pump_lp_ = 0.0f;
    float crouch_lock_env_ = 0.0f;
    double crouch_lock_phase_ = 0.0;
    float crouch_lock_noise_env_ = 0.0f;
    float crouch_lock_noise_lp_ = 0.0f;

    // Global non-transformer bus dynamics & warmth low-pass
    float leg_bus_env_ = 0.0f;
    TwoPoleLP bus_warmth_lp_l_{};
    TwoPoleLP bus_warmth_lp_r_{};

    // Output DC blockers
    float dc_prev_in_l_ = 0.0f;
    float dc_state_l_ = 0.0f;
    float dc_prev_in_r_ = 0.0f;
    float dc_state_r_ = 0.0f;

    std::array<LegVoice, 4> legs_{};
    std::uint32_t prng_state_ = 0x9E3779B9u;
};

} // namespace offroad::audio
