#include "audio/AudioSystem.hpp"
#include "audio/SpscRingBuffer.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

void testSpscSingleThreadAndOverflow() {
    offroad::audio::SpscRingBuffer<offroad::audio::AudioTelemetry, 4> q;
    offroad::audio::AudioTelemetry out{};
    out.engine_rpm = 1234.0f;

    check(q.emptyApprox(), "new SPSC queue is empty");
    check(!q.pop(out), "pop on empty queue returns false");
    check(!q.drainLatest(out), "drainLatest on empty queue returns false");
    check(out.engine_rpm == 1234.0f, "drainLatest on empty retains previous snapshot");

    for (int i = 1; i <= 4; ++i) {
        offroad::audio::AudioTelemetry t{};
        t.gear = i;
        t.engine_rpm = 900.0f + static_cast<float>(i) * 100.0f;
        check(q.push(t), "push succeeds while queue has capacity");
    }

    // Full buffer: deterministic overflow drops newest and returns false
    offroad::audio::AudioTelemetry overflow{};
    overflow.gear = 99;
    check(!q.push(overflow), "push on full queue returns false");

    // Pop 2, push 2 to test wraparound
    check(q.pop(out) && out.gear == 1, "FIFO pop 1");
    check(q.pop(out) && out.gear == 2, "FIFO pop 2");

    for (int i = 5; i <= 6; ++i) {
        offroad::audio::AudioTelemetry t{};
        t.gear = i;
        t.engine_rpm = 900.0f + static_cast<float>(i) * 100.0f;
        check(q.push(t), "push succeeds after wraparound");
    }

    // drainLatest should yield gear == 6
    check(q.drainLatest(out), "drainLatest returns true when items present");
    check(out.gear == 6 && std::abs(out.engine_rpm - 1500.0f) < 1e-4f,
          "drainLatest yields most recent snapshot after wraparound");
    check(q.emptyApprox(), "queue is empty after drainLatest");
}

void testSpscConcurrentIntegrity() {
    constexpr int kCount = 100000;
    offroad::audio::SpscRingBuffer<offroad::audio::AudioTelemetry, 16> q;
    std::atomic<bool> producerDone{false};

    std::thread producer([&]() {
        for (int i = 1; i <= kCount; ++i) {
            offroad::audio::AudioTelemetry t{};
            t.gear = i;
            t.engine_rpm = 900.0f + static_cast<float>(i) * 0.01f;
            t.throttle = static_cast<float>(i % 100) * 0.01f;
            while (!q.push(t)) {
                std::this_thread::yield();
            }
        }
        producerDone.store(true, std::memory_order_release);
    });

    int lastGear = 0;
    bool intact = true;
    offroad::audio::AudioTelemetry latest{};
    while (!producerDone.load(std::memory_order_acquire) || !q.emptyApprox()) {
        if (q.drainLatest(latest)) {
            if (latest.gear <= lastGear) {
                intact = false;
                break;
            }
            const float expectedRpm = 900.0f + static_cast<float>(latest.gear) * 0.01f;
            if (std::abs(latest.engine_rpm - expectedRpm) > 1e-4f) {
                intact = false;
                break;
            }
            lastGear = latest.gear;
        } else {
            std::this_thread::yield();
        }
    }

    producer.join();
    check(intact, "concurrent SPSC telemetry integrity preserved with zero torn reads");
    check(lastGear == kCount, "concurrent SPSC consumer reached final published snapshot");
}

void testAudioSystemLifecycle() {
    // 1. Explicit init failure test
    {
        offroad::audio::AudioSystemConfig badCfg{};
        badCfg.force_init_failure = true;
        std::string err;
        auto sys = offroad::audio::AudioSystem::create(badCfg, err);
        check(!sys.has_value(), "forced init failure returns nullopt");
        check(!err.empty(), "forced init failure populates error");
    }

    // 2. Repeated construction / destruction (graceful if no physical audio device)
    for (int iter = 0; iter < 2; ++iter) {
        std::string err;
        auto sys = offroad::audio::AudioSystem::create(offroad::audio::AudioSystemConfig{}, err);
        if (sys.has_value()) {
            check(sys->isInitialized(), "AudioSystem initialized");
            check(sys->isPlaying(), "AudioSystem playing");
            check(sys->channels() == 2, "AudioSystem stereo output");
            check(sys->sampleRate() > 0, "AudioSystem valid negotiated sample rate");

            offroad::audio::AudioTelemetry t{};
            t.engine_rpm = 1100.0f;
            t.throttle = 0.25f;
            t.acoustic_load = 0.30f;
            t.paused = true; // Keep silent during test
            check(sys->publishTelemetry(t), "publishTelemetry succeeds");

            // Test move construction
            auto moved = std::move(*sys);
            check(moved.isInitialized(), "moved AudioSystem remains initialized");
        } else {
            check(!err.empty(), "headless/no-device init failure reports error cleanly");
        }
    }
}

void testClipSetSelectionAndFallback(const std::filesystem::path& audioDir) {
    // 1. Missing required WAV triggers complete Synth fallback (never partial)
    {
        offroad::audio::EngineAudioClipsPaths badPaths{};
        badPaths.idle_main_wav = audioDir / "diesel_candidate03_loop_81p5-87s.wav";
        badPaths.accel_wav = "missing_accel_clip_stage2c.wav";
        const auto res = offroad::audio::loadEngineClipSet(
            badPaths,
            offroad::audio::EngineAudioMode::SampledWithSynthFallback,
            48000
        );
        check(!res.use_sampled, "missing accel WAV forces Synth fallback");
        check(!res.idle_main.has_value() && !res.accel.has_value(),
              "fallback discards partial clips");
        check(!res.status_summary.empty(), "fallback provides diagnostic summary");
    }

    // 2. SynthOnly mode skips WAV loading
    {
        offroad::audio::EngineAudioClipsPaths paths{};
        paths.idle_main_wav = audioDir / "diesel_candidate03_loop_81p5-87s.wav";
        paths.accel_wav = audioDir / "drive2_acceleration_candidate_09-16s.wav";
        const auto res = offroad::audio::loadEngineClipSet(
            paths,
            offroad::audio::EngineAudioMode::SynthOnly,
            48000
        );
        check(!res.use_sampled, "SynthOnly mode selects synthetic engine");
    }

    // 3. All three real WAV files load & validate cleanly
    if (std::filesystem::exists(audioDir)) {
        offroad::audio::EngineAudioClipsPaths realPaths{};
        realPaths.idle_main_wav = audioDir / "diesel_candidate03_loop_81p5-87s.wav";
        realPaths.idle_alt_wav = audioDir / "drive2_01_idle_0-6s.wav";
        realPaths.accel_wav = audioDir / "drive2_acceleration_candidate_09-16s.wav";
        realPaths.sustained_load_wav = audioDir / "diesel_sustained_load_loop.wav";
        const auto res = offroad::audio::loadEngineClipSet(
            realPaths,
            offroad::audio::EngineAudioMode::SampledWithSynthFallback,
            48000
        );
        check(res.use_sampled, "valid WAV set selects Sampled engine");
        check(res.idle_main.has_value() && res.idle_main->frame_count == 264000,
              "main idle WAV loaded (264000 frames)");
        check(res.idle_alt.has_value() && res.idle_alt->frame_count == 288000,
              "alt idle WAV loaded (288000 frames)");
        check(res.accel.has_value() && res.accel->frame_count == 336000,
              "accel WAV loaded (336000 frames)");
        check(res.sustained_load.has_value() && res.sustained_load->frame_count == 84000,
              "sustained load WAV loaded (84000 frames)");
    }
}

void testDistanceAttenuation() {
    using offroad::audio::AudioDistanceConfig;
    using offroad::audio::DistanceAttenuator;

    constexpr std::uint32_t kSr = 48000;
    constexpr std::size_t kFrames = 19200; // 0.4 s
    constexpr double kTwoPi = 6.28318530717958647692;
    const AudioDistanceConfig cfg{};

    // 1. Clamping & sanitization for invalid/negative/NaN/Inf inputs
    check(std::abs(DistanceAttenuator::computeTargetGain(0.0f, cfg) - 1.0f) < 1e-6f, "0m gain == 1.0");
    check(std::abs(DistanceAttenuator::computeTargetGain(5.0f, cfg) - 1.0f) < 1e-6f, "5m gain == 1.0");
    check(std::abs(DistanceAttenuator::computeTargetGain(8.0f, cfg) - 1.0f) < 1e-6f, "8m refDist gain == 1.0");
    check(std::abs(DistanceAttenuator::computeTargetGain(-15.0f, cfg) - 1.0f) < 1e-6f, "negative dist clamps to 0m");
    check(std::abs(DistanceAttenuator::computeTargetGain(std::numeric_limits<float>::quiet_NaN(), cfg) - 1.0f) < 1e-6f,
          "NaN dist clamps safely");
    check(std::abs(DistanceAttenuator::computeTargetGain(std::numeric_limits<float>::infinity(), cfg) - 1.0f) < 1e-6f,
          "Inf dist clamps safely");
    check(DistanceAttenuator::computeTargetGain(110.0f, cfg) == 0.0f, "maxDist gain == 0.0");
    check(DistanceAttenuator::computeTargetGain(250.0f, cfg) == 0.0f, ">maxDist gain == 0.0");

    // 2. Monotonicity & spectral air-absorption measurements at requested distances
    const float dists[] = {5.0f, 15.0f, 30.0f, 60.0f, 95.0f, 110.0f};
    float prevGain = 1.1f;
    float hfDropRatio5m = 1.0f;
    float hfDropRatio95m = 1.0f;

    auto measureTone = [](const std::vector<float>& buf, float freqHz) {
        const std::size_t frames = buf.size() / 2;
        const double k = 2.0 * std::cos(kTwoPi * static_cast<double>(freqHz) / static_cast<double>(kSr));
        double s1 = 0.0;
        double s2 = 0.0;
        for (std::size_t i = frames / 2; i < frames; ++i) {
            const double x = static_cast<double>(buf[i * 2 + 0]);
            const double s0 = x + k * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        const double p = std::max(0.0, s1 * s1 + s2 * s2 - k * s1 * s2);
        return static_cast<float>(std::sqrt(p) / static_cast<double>(frames / 2));
    };

    for (float d : dists) {
        const float g = DistanceAttenuator::computeTargetGain(d, cfg);
        const float cutoff = DistanceAttenuator::computeTargetCutoffHz(d, cfg);
        check(g <= prevGain + 1e-6f, "distance gain decreases monotonically");
        prevGain = g;

        DistanceAttenuator att{cfg};
        att.setDistance(d);
        std::vector<float> buf(kFrames * 2, 0.0f);
        for (std::size_t i = 0; i < kFrames; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(kSr);
            const float x = 0.35f * static_cast<float>(std::sin(kTwoPi * 100.0 * t)) +
                            0.35f * static_cast<float>(std::sin(kTwoPi * 4000.0 * t));
            buf[i * 2 + 0] = x;
            buf[i * 2 + 1] = x;
        }
        att.process(buf.data(), kFrames, kSr);

        bool finite = true;
        for (float s : buf) {
            if (!std::isfinite(s)) {
                finite = false;
                break;
            }
        }
        check(finite, "distance attenuator output finite");

        const float lf = measureTone(buf, 100.0f);
        const float hf = measureTone(buf, 4000.0f);
        const float hfOverLf = (lf > 1e-6f) ? (hf / lf) : 0.0f;
        if (d == 5.0f) {
            hfDropRatio5m = hfOverLf;
        } else if (d == 95.0f) {
            hfDropRatio95m = hfOverLf;
        } else if (d == 110.0f) {
            check(lf == 0.0f && hf == 0.0f, "110m reaches exact silence");
        }
        std::cout << "[DistanceAtten] d=" << d << "m gain=" << g
                  << " cutoffHz=" << cutoff << " lf100=" << lf
                  << " hf4k=" << hf << " hf/lf=" << hfOverLf << '\n';
    }
    check(hfDropRatio95m < hfDropRatio5m * 0.45f,
          "high frequencies attenuate substantially faster than bass at distance");

    // 3. Smooth ramping without clicks on abrupt camera zoom / teleport
    DistanceAttenuator ramp{cfg};
    ramp.setDistance(5.0f);
    std::vector<float> dc(2400 * 2, 0.5f);
    ramp.process(dc.data(), 2400, kSr);
    ramp.setDistance(110.0f);
    std::vector<float> stepBuf(12000 * 2, 0.5f);
    ramp.process(stepBuf.data(), 12000, kSr);
    float maxDelta = 0.0f;
    for (std::size_t i = 1; i < 12000; ++i) {
        maxDelta = std::max(maxDelta, std::abs(stepBuf[i * 2] - stepBuf[(i - 1) * 2]));
    }
    check(maxDelta < 0.01f, "abrupt distance jump ramps smoothly without clicks");
    check(std::abs(stepBuf.back()) < 0.005f, "ramp reaches silence after settling at maxDist");
}

} // namespace

int main(int argc, char** argv) {
    testSpscSingleThreadAndOverflow();
    testSpscConcurrentIntegrity();
    testAudioSystemLifecycle();
    testDistanceAttenuation();
    if (argc > 1) {
        testClipSetSelectionAndFallback(argv[1]);
    }

    if (gFailures == 0) {
        std::cout << "ALL AUDIO SYSTEM TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " AUDIO SYSTEM TEST(S) FAILED\n";
    return 1;
}
