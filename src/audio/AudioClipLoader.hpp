#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace offroad::audio {

/// Immutable stereo float32 PCM buffer decoded offline on the main thread.
struct AudioClipBuffer {
    std::vector<float> samples;
    std::size_t frame_count = 0;
    std::uint32_t sample_rate = 0;
    std::uint32_t channels = 0;

    [[nodiscard]] bool isValid() const noexcept {
        return channels == 2 &&
               sample_rate > 0 &&
               frame_count > 0 &&
               samples.size() == frame_count * 2;
    }
};

/// Decodes a WAV file into interleaved float32 stereo PCM at `targetSampleRate`.
/// Must only be called outside the real-time audio callback.
[[nodiscard]]
std::optional<AudioClipBuffer> loadWavClipAsFloat32Stereo(
    const std::filesystem::path& path,
    std::uint32_t targetSampleRate,
    std::string& error
);

} // namespace offroad::audio
