#include "vehicle/VehicleRoster.hpp"

#include <cmath>
#include <iostream>
#include <string_view>

namespace {

using offroad::vehicle::VehicleKind;
using offroad::vehicle::VehicleRoster;

int gFailures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++gFailures;
    }
}

bool near(float a, float b, float eps = 1.0e-5f) {
    return std::abs(a - b) <= eps;
}

} // namespace

int main() {
    VehicleRoster roster;

    // 1. Catalog size and initial Defender 90 selection
    check(roster.size() == 4u, "roster contains all 4 vehicles");
    check(roster.activeIndex() == 0u, "initial active index is 0");
    check(roster.activeKind() == VehicleKind::Defender90, "initial active vehicle is Defender 90");
    check(std::string_view(roster.active().spec.id) == "defender90", "Defender 90 id matches");

    // 2. Spec-derived Defender 90 defaults match exact legacy hardcoded dimensions
    const auto& def = roster.active();
    check(near(def.spec.front_bumper_bottom_y, 0.360f), "Defender front_bumper_bottom_y == 0.360");
    check(near(def.chassis_half_extents_xz[0], 0.935f) && near(def.chassis_half_extents_xz[1], 2.020f),
          "Defender chassis_half_extents_xz == {0.935, 2.020}");
    check(near(def.collider_center_local[0], 0.0f) &&
          near(def.collider_center_local[1], 1.15f) &&
          near(def.collider_center_local[2], 0.0f),
          "Defender collider_center_local == {0, 1.15, 0}");
    check(near(def.collider_half_extents[0], 0.935f) &&
          near(def.collider_half_extents[1], 0.850f) &&
          near(def.collider_half_extents[2], 2.020f),
          "Defender collider_half_extents == {0.935, 0.850, 2.020}");
    check(near(def.wetness_min[0], -0.96f) && near(def.wetness_min[1], -0.03f) && near(def.wetness_min[2], -2.05f),
          "Defender wetness_min == {-0.96, -0.03, -2.05}");
    check(near(def.wetness_max[0], 0.96f) && near(def.wetness_max[1], 2.02f) && near(def.wetness_max[2], 2.12f),
          "Defender wetness_max == {0.96, 2.02, 2.12}");
    check(near(def.env_probe_height_offset, 2.15f), "Defender env_probe_height_offset == 2.15");
    check(near(def.wheel_radii[0], 0.389f) && near(def.wheel_widths[0], 0.260f),
          "Defender wheel radius/width == 0.389 / 0.260");

    // 3. Lookup by ID and selection
    check(roster.findIndexById("defender90") == std::optional<std::size_t>{0u}, "lookup defender90 -> 0");
    check(roster.findIndexById("k700") == std::optional<std::size_t>{1u}, "lookup k700 -> 1");
    check(roster.findIndexById("mtlb") == std::optional<std::size_t>{2u}, "lookup mtlb -> 2");
    check(roster.findIndexById("quad_walker") == std::optional<std::size_t>{3u}, "lookup quad_walker -> 3");
    check(!roster.findIndexById("unknown_tank").has_value(), "unknown id returns nullopt");

    check(roster.selectById("mtlb"), "selectById(mtlb) succeeds");
    check(roster.activeKind() == VehicleKind::MtLb && roster.active().spec.is_tracked,
          "MT-LB active and marked tracked");
    check(!roster.selectById("does_not_exist"), "unknown selectById returns false without changing active");
    check(roster.activeKind() == VehicleKind::MtLb, "active vehicle unchanged after failed selectById");
    check(!roster.selectByIndex(99u), "out-of-range selectByIndex returns false");

    // 4. Wrap-around cycling across all 4 vehicles
    check(roster.selectByIndex(0u), "selectByIndex(0) -> Defender 90");
    check(roster.cycleNext() == 1u && roster.activeKind() == VehicleKind::KirovetsK700 &&
          roster.active().spec.is_articulated,
          "cycle 0 -> 1 (Kirovets K-700 articulated)");
    check(roster.cycleNext() == 2u && roster.activeKind() == VehicleKind::MtLb &&
          roster.active().spec.is_tracked,
          "cycle 1 -> 2 (MT-LB tracked)");
    check(roster.cycleNext() == 3u && roster.activeKind() == VehicleKind::QuadWalker &&
          roster.active().spec.is_walker,
          "cycle 2 -> 3 (Quad Walker)");
    check(roster.cycleNext() == 0u && roster.activeKind() == VehicleKind::Defender90,
          "cycle 3 -> 0 wraps back to Defender 90");

    if (gFailures == 0) {
        std::cout << "ALL VEHICLE ROSTER TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " VEHICLE ROSTER TEST(S) FAILED\n";
    return 1;
}
