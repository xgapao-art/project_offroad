#pragma once

#include "physics/PhysicsWorld.hpp"

#include <array>
#include <cstdint>

namespace offroad::physics {

struct PendingVehicleImpactEvent {
    std::array<float, 3> local_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> local_inward_dir{0.0f, 0.0f, 1.0f};
    float closing_speed_mps = 0.0f;
    float impulse_ns = 0.0f;
};

/// Pure CPU vehicle damage state tracker (impact slot ring buffer, zone aggregation,
/// tire deflation/bending, and frontal engine/wheel jam thresholds).
class VehicleDamageTracker {
public:
    void reset(VehicleDamageState& state) noexcept;

    void applyImpact(
        VehicleDamageState& state,
        const PendingVehicleImpactEvent& ev,
        float chassisMassKg,
        float chassisHalfExtentX,
        bool isTracked,
        const VehicleSuspensionConfig* initialVehicleConfig,
        const std::array<float, 4>& wheelRadii
    ) noexcept;

    [[nodiscard]]
    std::uint32_t nextSlot() const noexcept { return next_slot_; }

private:
    std::uint32_t next_slot_ = 0;
};

} // namespace offroad::physics
