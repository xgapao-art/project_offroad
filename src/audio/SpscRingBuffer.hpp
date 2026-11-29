#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>

namespace offroad::audio {

/// Lock-free single-producer / single-consumer fixed-capacity ring buffer.
/// Capacity must be a power of two >= 2.
///
/// Overflow policy: deterministic drop-newest (`push` returns false without
/// mutating any slot when full). The consumer may drain all queued entries via
/// `drainLatest` to obtain the most recent snapshot while retaining the prior
/// snapshot if the buffer is empty.
template <typename T, std::size_t Capacity>
class SpscRingBuffer {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "SpscRingBuffer Capacity must be a power of two >= 2.");
    static_assert(std::is_trivially_copyable_v<T>,
                  "SpscRingBuffer element type must be trivially copyable.");

public:
    static constexpr std::size_t kCapacity = Capacity;

    SpscRingBuffer() = default;
    SpscRingBuffer(const SpscRingBuffer&) = delete;
    SpscRingBuffer& operator=(const SpscRingBuffer&) = delete;

    /// Producer-only: enqueues `item`. Returns false if full (deterministic overflow).
    [[nodiscard]]
    bool push(const T& item) noexcept {
        const std::size_t w = write_index_.load(std::memory_order_relaxed);
        const std::size_t r = read_index_.load(std::memory_order_acquire);
        if ((w - r) >= Capacity) {
            return false;
        }
        buffer_[w & kMask] = item;
        write_index_.store(w + 1, std::memory_order_release);
        return true;
    }

    /// Consumer-only: dequeues one item into `out`. Returns false if empty.
    [[nodiscard]]
    bool pop(T& out) noexcept {
        const std::size_t r = read_index_.load(std::memory_order_relaxed);
        const std::size_t w = write_index_.load(std::memory_order_acquire);
        if (r == w) {
            return false;
        }
        out = buffer_[r & kMask];
        read_index_.store(r + 1, std::memory_order_release);
        return true;
    }

    /// Consumer-only: drains all available items, writing the most recent into `out`.
    /// Returns true if at least one item was consumed; leaves `out` untouched if empty.
    bool drainLatest(T& out) noexcept {
        bool consumed = false;
        T tmp{};
        while (pop(tmp)) {
            out = tmp;
            consumed = true;
        }
        return consumed;
    }

    [[nodiscard]]
    std::size_t sizeApprox() const noexcept {
        const std::size_t w = write_index_.load(std::memory_order_acquire);
        const std::size_t r = read_index_.load(std::memory_order_acquire);
        return w - r;
    }

    [[nodiscard]]
    bool emptyApprox() const noexcept {
        return sizeApprox() == 0;
    }

private:
    static constexpr std::size_t kMask = Capacity - 1;

    std::array<T, Capacity> buffer_{};
    alignas(64) std::atomic<std::size_t> write_index_{0};
    alignas(64) std::atomic<std::size_t> read_index_{0};
};

} // namespace offroad::audio
