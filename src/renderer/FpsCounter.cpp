#include "renderer/FpsCounter.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::renderer {

void FpsCounter::recordFrame(TimePoint now) noexcept {
    if (!initialized_) {
        initialized_ = true;
        start_time_ = now;
        last_update_time_ = now;
    }

    const auto elapsedMs = std::max<std::int64_t>(
        0,
        std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count()
    );
    const std::int64_t currentBucketIdx = elapsedMs / kBucketDurationMs;
    const std::size_t slot = static_cast<std::size_t>(currentBucketIdx) % kBucketCount;

    if (buckets_[slot].index != currentBucketIdx) {
        buckets_[slot].index = currentBucketIdx;
        buckets_[slot].frames = 0;
    }
    ++buckets_[slot].frames;

    const auto sinceLastUpdateMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last_update_time_).count();
    if (sinceLastUpdateMs < kDisplayUpdateIntervalMs) {
        return;
    }

    const std::int64_t minValidBucket = currentBucketIdx - static_cast<std::int64_t>(kBucketCount) + 1;
    std::uint32_t totalFrames = 0;
    for (const auto& bucket : buckets_) {
        if (bucket.index >= minValidBucket && bucket.index <= currentBucketIdx) {
            totalFrames += bucket.frames;
        }
    }

    const double windowMs = static_cast<double>(std::clamp<std::int64_t>(
        elapsedMs,
        kDisplayUpdateIntervalMs,
        kBucketDurationMs * static_cast<std::int64_t>(kBucketCount)
    ));
    const double fpsEstimate = (static_cast<double>(totalFrames) * 1000.0) / windowMs;
    displayed_fps_ = static_cast<std::uint32_t>(std::lround(fpsEstimate));
    last_update_time_ = now;
    has_sample_ = true;
}

std::uint32_t FpsCounter::fps() const noexcept {
    return displayed_fps_;
}

bool FpsCounter::hasSample() const noexcept {
    return has_sample_;
}

void FpsCounter::reset() noexcept {
    buckets_.fill(Bucket{});
    start_time_ = TimePoint{};
    last_update_time_ = TimePoint{};
    displayed_fps_ = 0;
    initialized_ = false;
    has_sample_ = false;
}

} // namespace offroad::renderer
