#pragma once

#include "assets/AssetModel.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace offroad::vehicle {

struct BakedWheelTreadMap {
    static constexpr std::uint32_t kWidth = 128;
    static constexpr std::uint32_t kHeight = 256;

    /// R8_UNORM heightmap: 0 = base carcass/recess, 255 = raised lug crest.
    /// U (x) = across tire width [0..1], V (y) = around tire circumference [0..1).
    std::vector<std::uint8_t> pixels;
    float outer_radius_m = 0.389f;
    float tread_width_m = 0.260f;
    float circumference_m = 2.44416f;
    bool used_texture_fallback = false;
};

/// Automatically bakes a radial tread-height map from a loaded vehicle's wheel mesh.
/// Uses 3D outer-tread geometry when sculpted lugs exist (rMax - rMin >= 0.004 m),
/// and falls back to the tire's embedded albedo/normal texture for smooth cylinders.
[[nodiscard]] BakedWheelTreadMap bakeWheelTreadHeightMap(
    const offroad::assets::Asset& asset,
    std::string_view wheelNodeName = "Wheel_FL"
);

} // namespace offroad::vehicle
