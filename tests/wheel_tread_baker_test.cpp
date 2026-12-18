#include "assets/GlbLoader.hpp"
#include "vehicle/VehicleSpec.hpp"
#include "vehicle/WheelTreadBaker.hpp"
#include "world/TireTrackSystem.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

int main() {
    using namespace offroad::assets;
    using namespace offroad::vehicle;
    using namespace offroad::world;

    const std::filesystem::path rootDir(OFFROAD_SOURCE_DIR);
    std::string err;
    const auto defAsset = loadAssetFromFile(rootDir / defender90Spec().asset_relative_path, err);
    assert(defAsset.has_value());
    const auto k700Asset = loadAssetFromFile(rootDir / kirovetsK700Spec().asset_relative_path, err);
    assert(k700Asset.has_value());

    const auto defMap = bakeWheelTreadHeightMap(*defAsset, "Wheel_FL");
    const auto k700Map = bakeWheelTreadHeightMap(*k700Asset, "Wheel_FL");

    assert(defMap.pixels.size() == BakedWheelTreadMap::kWidth * BakedWheelTreadMap::kHeight);
    assert(k700Map.pixels.size() == BakedWheelTreadMap::kWidth * BakedWheelTreadMap::kHeight);
    assert(std::isfinite(defMap.outer_radius_m) && std::isfinite(defMap.circumference_m) && std::isfinite(defMap.tread_width_m));
    assert(std::isfinite(k700Map.outer_radius_m) && std::isfinite(k700Map.circumference_m) && std::isfinite(k700Map.tread_width_m));

    // Defender 90 uses texture fallback (smooth cylinder), K-700 uses 3D geometry (5.7 cm lugs)
    assert(defMap.used_texture_fallback);
    assert(!k700Map.used_texture_fallback);
    assert(k700Map.tread_width_m > defMap.tread_width_m * 1.8f);
    assert(k700Map.circumference_m > defMap.circumference_m * 1.8f);

    auto stats = [](const BakedWheelTreadMap& m) {
        std::uint8_t mn = 255u;
        std::uint8_t mx = 0u;
        for (std::uint8_t p : m.pixels) {
            mn = std::min(mn, p);
            mx = std::max(mx, p);
        }
        return std::pair<float, float>{static_cast<float>(mn) / 255.0f, static_cast<float>(mx) / 255.0f};
    };
    const auto [defMin, defMax] = stats(defMap);
    const auto [kMin, kMax] = stats(k700Map);
    assert(defMax - defMin > 0.4f);
    assert(kMax - kMin > 0.4f);

    double absDiffSum = 0.0;
    for (std::size_t i = 0; i < defMap.pixels.size(); ++i) {
        absDiffSum += std::abs(static_cast<int>(defMap.pixels[i]) - static_cast<int>(k700Map.pixels[i])) / 255.0;
    }
    const double meanAbsDiff = absDiffSum / static_cast<double>(defMap.pixels.size());
    assert(meanAbsDiff > 0.15);

    // Verify TireTrackSystem preserves per-vehicle tread_profile_id and width_m across switches
    TireTrackSystem trackSys;
    auto makeStep = [](float z, std::uint8_t profileId, float widthM) {
        std::array<WheelContactSample, 4> s{};
        for (std::size_t w = 0; w < 4; ++w) {
            s[w].has_contact = true;
            s[w].contact_pos = {(w % 2 == 0) ? -0.8f : 0.8f, 0.0f, z};
            s[w].wheel_width_m = widthM;
            s[w].normal_load_n = 5000.0f;
            s[w].vehicle_speed_mps = 3.0f;
            s[w].tread_profile_id = profileId;
        }
        return s;
    };
    trackSys.update(makeStep(0.0f, 0u, 0.260f));
    trackSys.update(makeStep(-0.30f, 0u, 0.260f));
    const auto defSegs = trackSys.consumePendingSegments();
    assert(defSegs.size() == 4);
    for (const auto& seg : defSegs) {
        assert(seg.tread_profile_id == 0u);
        assert(std::abs(seg.base_wheel_width_m - 0.260f) < 1.0e-3f);
    }

    trackSys.update(makeStep(-0.60f, 1u, 0.580f));
    const auto k700Segs = trackSys.consumePendingSegments();
    assert(k700Segs.size() == 4);
    for (const auto& seg : k700Segs) {
        assert(seg.tread_profile_id == 1u);
        assert(std::abs(seg.base_wheel_width_m - 0.580f) < 1.0e-3f);
        assert(seg.width_m > defSegs[0].width_m * 1.8f);
    }

    std::cout << "WheelTreadBaker tests passed (def=[" << defMap.tread_width_m << "m, circ="
              << defMap.circumference_m << "m, fallback=" << defMap.used_texture_fallback
              << "], k700=[" << k700Map.tread_width_m << "m, circ=" << k700Map.circumference_m
              << "m, fallback=" << k700Map.used_texture_fallback
              << "], meanAbsDiff=" << meanAbsDiff << ").\n";
    return 0;
}
