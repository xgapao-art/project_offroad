#pragma once

#include <array>
#include <chrono>
#include <cstdint>

namespace offroad::renderer {

class FpsCounter {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    static constexpr std::int64_t kBucketDurationMs = 50;
    static constexpr std::size_t kBucketCount = 20; // 20 * 50ms = 1000ms rolling window
    static constexpr std::int64_t kDisplayUpdateIntervalMs = 250; // ~4 Hz display update

    void recordFrame(TimePoint now = Clock::now()) noexcept;

    [[nodiscard]]
    std::uint32_t fps() const noexcept;

    [[nodiscard]]
    bool hasSample() const noexcept;

    void reset() noexcept;

private:
    struct Bucket {
        std::int64_t index = -1;
        std::uint32_t frames = 0;
    };

    std::array<Bucket, kBucketCount> buckets_{};
    TimePoint start_time_{};
    TimePoint last_update_time_{};
    std::uint32_t displayed_fps_ = 0;
    bool initialized_ = false;
    bool has_sample_ = false;
};

} // namespace offroad::renderer
