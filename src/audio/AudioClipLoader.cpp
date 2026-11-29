#include "audio/AudioClipLoader.hpp"

#include <miniaudio.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

namespace offroad::audio {
namespace {

struct MaPcmDeleter {
    void operator()(void* ptr) const noexcept {
        if (ptr != nullptr) {
            ma_free(ptr, nullptr);
        }
    }
};

} // namespace

std::optional<AudioClipBuffer> loadWavClipAsFloat32Stereo(
    const std::filesystem::path& path,
    std::uint32_t targetSampleRate,
    std::string& error
) {
    error.clear();
    if (path.empty()) {
        error = "Cannot load WAV clip: path is empty.";
        return std::nullopt;
    }
    if (targetSampleRate == 0) {
        error = "Cannot load WAV clip: targetSampleRate must be > 0.";
        return std::nullopt;
    }

    std::error_code fsErr;
    if (!std::filesystem::exists(path, fsErr) ||
        !std::filesystem::is_regular_file(path, fsErr)) {
        error = "WAV clip does not exist or is not a regular file: " + path.string();
        return std::nullopt;
    }

    ma_decoder_config decCfg = ma_decoder_config_init(
        ma_format_f32,
        2,
        static_cast<ma_uint32>(targetSampleRate)
    );

    ma_uint64 frameCount = 0;
    void* rawPcm = nullptr;
    const std::string pathStr = path.string();
    const ma_result res = ma_decode_file(pathStr.c_str(), &decCfg, &frameCount, &rawPcm);
    std::unique_ptr<void, MaPcmDeleter> pcmGuard(rawPcm);

    if (res != MA_SUCCESS) {
        error = "Failed to decode WAV clip '" + pathStr + "': " +
                ma_result_description(res);
        return std::nullopt;
    }

    if (rawPcm == nullptr || frameCount == 0) {
        error = "Decoded WAV clip is empty: " + pathStr;
        return std::nullopt;
    }

    if (frameCount > (std::numeric_limits<std::size_t>::max() / 2)) {
        error = "Decoded WAV clip exceeds addressable memory: " + pathStr;
        return std::nullopt;
    }

    const std::size_t frames = static_cast<std::size_t>(frameCount);
    const std::size_t sampleCount = frames * 2;
    const auto* floatData = static_cast<const float*>(rawPcm);

    for (std::size_t i = 0; i < sampleCount; ++i) {
        if (!std::isfinite(floatData[i])) {
            error = "Decoded WAV clip contains non-finite PCM values: " + pathStr;
            return std::nullopt;
        }
    }

    AudioClipBuffer clip{};
    clip.frame_count = frames;
    clip.sample_rate = targetSampleRate;
    clip.channels = 2;
    clip.samples.resize(sampleCount);
    std::memcpy(clip.samples.data(), floatData, sampleCount * sizeof(float));
    return clip;
}

} // namespace offroad::audio
