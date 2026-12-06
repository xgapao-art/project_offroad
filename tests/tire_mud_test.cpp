#include "world/TireMudSystem.hpp"

#include <cmath>
#include <iostream>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

void testSteeredEjectionAndSuppression() {
    offroad::world::TireMudSystem sys;
    offroad::world::TireMudInput in{};
    in.valid = true;

    // Front-left wheel steered 35 deg to the right: longitudinal = (sin35, 0, -cos35)
    const float rad = 35.0f * (3.14159265f / 180.0f);
    const float sx = std::sin(rad);
    const float cz = std::cos(rad);
    auto& w0 = in.wheels[0];
    w0.has_contact = true;
    w0.submerged_in_water = false;
    w0.angular_velocity_rad_s = 18.0f; // rimSpeed ~ 7.0 m/s
    w0.longitudinal_slip = 0.6f;
    w0.contact_point_world = {-1.2f, 0.0f, -1.6f};
    w0.contact_longitudinal_world = {sx, 0.0f, -cz};
    w0.contact_lateral_world = {cz, 0.0f, sx};

    // Wheel 1: submerged in water -> must NOT emit
    auto& w1 = in.wheels[1];
    w1.has_contact = true;
    w1.submerged_in_water = true;
    w1.angular_velocity_rad_s = 25.0f;
    w1.contact_point_world = {1.2f, 0.0f, -1.6f};

    // Wheel 2: no contact -> must NOT emit
    auto& w2 = in.wheels[2];
    w2.has_contact = false;
    w2.angular_velocity_rad_s = 25.0f;

    // Wheel 3: below rim speed threshold -> must NOT emit
    auto& w3 = in.wheels[3];
    w3.has_contact = true;
    w3.angular_velocity_rad_s = 1.0f; // 0.389 m/s < 0.8 m/s
    w3.contact_point_world = {1.2f, 0.0f, 1.6f};

    for (int i = 0; i < 30; ++i) {
        sys.update(in, 1.0f / 60.0f);
    }

    check(sys.totalEmittedCount() > 0, "Active dry spinning wheel emits mud clods");
    float avgVx = 0.0f;
    float avgVz = 0.0f;
    std::size_t count = 0;
    for (const auto& p : sys.particles()) {
        if (!p.active) {
            continue;
        }
        // Only wheel 0 should have emitted, so all particles must be near x < 0
        check(p.pos[0] < 0.0f, "Submerged, airborne, and slow wheels do not emit clods");
        avgVx += p.vel[0];
        avgVz += p.vel[2];
        ++count;
    }
    check(count > 0, "Mud clods remain active during flight");
    // Steered ejectBack = -contact_longitudinal_world = (-sx, 0, +cz) -> negative X, positive Z
    check((avgVx / static_cast<float>(count)) < -0.5f &&
          (avgVz / static_cast<float>(count)) > 0.5f,
          "Ejection velocity follows steered wheel orientation (-longitudinal)");
}

void testAngularSpeedScalingAndChassisOBBCollision() {
    offroad::world::TireMudSystem slowSys;
    offroad::world::TireMudSystem fastSys;

    offroad::world::TireMudInput slowIn{};
    slowIn.wheels[0].has_contact = true;
    slowIn.wheels[0].angular_velocity_rad_s = 4.0f; // ~1.56 m/s
    slowIn.wheels[0].contact_point_world = {-1.1f, 0.0f, 1.5f};

    offroad::world::TireMudInput fastIn = slowIn;
    fastIn.wheels[0].angular_velocity_rad_s = 30.0f; // ~11.67 m/s
    fastIn.wheels[0].longitudinal_slip = 1.2f;

    for (int i = 0; i < 60; ++i) {
        slowSys.update(slowIn, 1.0f / 60.0f);
        fastSys.update(fastIn, 1.0f / 60.0f);
    }
    check(fastSys.totalEmittedCount() > slowSys.totalEmittedCount() * 2,
          "Higher wheel angular velocity and slip emits more mud clods");

    // Verify OBB collision pushes clods outside chassis body shell (no clipping inside)
    offroad::world::TireMudSystem obbSys;
    offroad::world::TireMudInput obbIn{};
    obbIn.wheels[0].has_contact = true;
    obbIn.wheels[0].angular_velocity_rad_s = 22.0f;
    // Place wheel right at chassis rear-center edge aimed into body
    obbIn.wheels[0].contact_point_world = {0.0f, 0.25f, 0.0f};
    obbIn.wheels[0].contact_longitudinal_world = {0.0f, 0.0f, -1.0f};

    const auto& cfg = obbSys.config();
    for (int i = 0; i < 60; ++i) {
        obbSys.update(obbIn, 1.0f / 60.0f);
        for (const auto& p : obbSys.particles()) {
            if (!p.active) {
                continue;
            }
            const float lx = std::abs(p.pos[0] - cfg.chassis_obb_offset_local[0]);
            const float ly = std::abs(p.pos[1] - cfg.chassis_obb_offset_local[1]);
            const float lz = std::abs(p.pos[2] - cfg.chassis_obb_offset_local[2]);
            const bool strictlyInsideOBB =
                (lx < cfg.chassis_half_extents[0] - 0.01f) &&
                (ly < cfg.chassis_half_extents[1] - 0.01f) &&
                (lz < cfg.chassis_half_extents[2] - 0.01f);
            check(!strictlyInsideOBB, "Mud clod never clips inside chassis OBB");
        }
    }
}

} // namespace

int main() {
    testSteeredEjectionAndSuppression();
    testAngularSpeedScalingAndChassisOBBCollision();

    if (gFailures != 0) {
        std::cerr << gFailures << " TIRE MUD TEST(S) FAILED\n";
        return 1;
    }
    std::cout << "All TireMudSystem tests passed.\n";
    return 0;
}
