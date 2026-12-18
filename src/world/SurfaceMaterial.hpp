#pragma once

#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainData.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace offroad::world {

/// Generic, surface-agnostic material descriptor for tire-kicked debris and clod fragments.
struct SurfaceMaterialSample {
    std::array<float, 3> base_color{0.19f, 0.14f, 0.09f};
    float color_jitter = 0.06f;
    float size_scale = 1.0f;
    float flatten_y = 1.0f;
    float air_drag = 0.45f;
    float bounce = 0.25f;
    float spawn_rate_scale = 1.0f;
    float roughness = 0.92f;
    float snow_powder_factor = 0.0f;
    float snow_wetness = 0.0f;
};

[[nodiscard]]
inline SurfaceMaterialSample blend(
    const SurfaceMaterialSample& a,
    const SurfaceMaterialSample& b,
    float t
) noexcept {
    const float w = std::isfinite(t) ? std::clamp(t, 0.0f, 1.0f) : 0.0f;
    const float inv = 1.0f - w;
    SurfaceMaterialSample out{};
    out.base_color = {
        a.base_color[0] * inv + b.base_color[0] * w,
        a.base_color[1] * inv + b.base_color[1] * w,
        a.base_color[2] * inv + b.base_color[2] * w
    };
    out.color_jitter = a.color_jitter * inv + b.color_jitter * w;
    out.size_scale = a.size_scale * inv + b.size_scale * w;
    out.flatten_y = a.flatten_y * inv + b.flatten_y * w;
    out.air_drag = a.air_drag * inv + b.air_drag * w;
    out.bounce = a.bounce * inv + b.bounce * w;
    out.spawn_rate_scale = a.spawn_rate_scale * inv + b.spawn_rate_scale * w;
    out.roughness = a.roughness * inv + b.roughness * w;
    out.snow_powder_factor = a.snow_powder_factor * inv + b.snow_powder_factor * w;
    out.snow_wetness = a.snow_wetness * inv + b.snow_wetness * w;
    return out;
}

/// Resolves the effective ground surface material at (x, z) by layering active terrain/ice systems.
[[nodiscard]]
inline SurfaceMaterialSample sampleGroundSurfaceAt(
    float x,
    float z,
    const TerrainData* terrain,
    bool onIce,
    const LagoonIceSystem* iceSystem = nullptr,
    const SnowAccumulationSystem* snowSystem = nullptr
) noexcept {
    const SurfaceMaterialSample soil{
        {0.19f, 0.14f, 0.09f},
        0.12f,
        1.0f,
        0.85f,
        0.45f,
        0.25f,
        1.0f,
        0.92f
    };
    const SurfaceMaterialSample sand{
        {0.76f, 0.65f, 0.45f},
        0.10f,
        0.65f,
        0.75f,
        1.25f,
        0.10f,
        1.35f,
        0.95f
    };
    const SurfaceMaterialSample ice{
        {0.84f, 0.90f, 0.96f},
        0.06f,
        0.72f,
        0.32f,
        0.22f,
        0.55f,
        0.90f,
        0.28f
    };

    // 1. Base terrain layer (soil vs. sand)
    SurfaceMaterialSample out = soil;
    if (terrain != nullptr) {
        const float sandFactor = evaluateSandFactor(x, z, terrain->config.sand_zone);
        out = blend(soil, sand, sandFactor);
    }

    // 2. Lagoon ice override when wheel is supported on ice or intact ice cover is present at (x, z)
    bool icePresent = onIce;
    if (!icePresent && iceSystem != nullptr) {
        const auto iceSample = iceSystem->sampleAt(x, z);
        icePresent = iceSample.in_domain && iceSample.thickness_m > 0.015f && iceSample.intact_mask > 0.5f;
    }
    if (icePresent) {
        out = ice;
    }

    // 3. Accumulated snow layer on top of ground/ice (naturally reverts to underlying soil/ice inside deep ruts)
    if (snowSystem != nullptr) {
        const auto snowSample = snowSystem->sampleAt(x, z, iceSystem);
        if (!snowSample.on_open_water && snowSample.effective_depth_m > 0.002f) {
            const SurfaceMaterialSample drySnow{
                {0.92f, 0.94f, 0.97f},
                0.04f,
                0.38f,
                0.78f,
                2.25f,
                0.0f,
                0.85f,
                0.88f,
                1.0f,
                0.0f
            };
            const SurfaceMaterialSample wetSlush{
                {0.74f, 0.77f, 0.82f},
                0.05f,
                0.68f,
                0.62f,
                1.25f,
                0.0f,
                0.95f,
                0.60f,
                1.0f,
                1.0f
            };
            const SurfaceMaterialSample snowMat = blend(drySnow, wetSlush, snowSample.wetness);
            float snowCover = std::clamp(snowSample.effective_depth_m / 0.035f, 0.0f, 1.0f);
            if (snowSample.compacted_ratio > 0.25f && snowSample.global_depth_m > 0.12f &&
                snowSample.effective_depth_m > 0.015f) {
                // Deep compacted snow ruts still kick up snow/slush instead of dark bare soil specks
                snowCover = std::max(snowCover, 0.88f);
            }
            out = blend(out, snowMat, snowCover);
        }
    }
    return out;
}

} // namespace offroad::world
