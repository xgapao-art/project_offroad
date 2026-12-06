#include "world/TerrainGenerator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace offroad::world {

namespace {

float smoothstep(float edge0, float edge1, float x) noexcept {
    if (edge0 >= edge1) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float boxMask(float x, float z, float minX, float maxX, float minZ, float maxZ, float feather) noexcept {
    const float mx = smoothstep(minX, minX + feather, x) *
                     (1.0f - smoothstep(maxX - feather, maxX, x));
    const float mz = smoothstep(minZ, minZ + feather, z) *
                     (1.0f - smoothstep(maxZ - feather, maxZ, z));
    return mx * mz;
}

std::uint32_t hash2D(std::int32_t ix, std::int32_t iz, std::uint32_t seed) noexcept {
    std::uint32_t h = seed ^ 0x9E3779B9u;
    h ^= static_cast<std::uint32_t>(ix) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h ^= static_cast<std::uint32_t>(iz) * 0x27D4EB2Fu;
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    return h ^ (h >> 13);
}

float valueNoise2D(float x, float z, std::uint32_t seed) noexcept {
    const float fx = std::floor(x);
    const float fz = std::floor(z);
    const std::int32_t ix = static_cast<std::int32_t>(fx);
    const std::int32_t iz = static_cast<std::int32_t>(fz);

    const float tx = x - fx;
    const float tz = z - fz;
    const float ux = tx * tx * (3.0f - 2.0f * tx);
    const float uz = tz * tz * (3.0f - 2.0f * tz);

    auto toUnit = [](std::uint32_t h) noexcept {
        return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x00FFFFFFu) * 2.0f - 1.0f;
    };

    const float v00 = toUnit(hash2D(ix, iz, seed));
    const float v10 = toUnit(hash2D(ix + 1, iz, seed));
    const float v01 = toUnit(hash2D(ix, iz + 1, seed));
    const float v11 = toUnit(hash2D(ix + 1, iz + 1, seed));

    const float vx0 = v00 + (v10 - v00) * ux;
    const float vx1 = v01 + (v11 - v01) * ux;
    return vx0 + (vx1 - vx0) * uz;
}

float evaluateHeight(float x, float z, const TerrainConfig& config) noexcept {
    // Central flat starting area (~25 m radius): strictly 0 inside 20 m, smooth blend to 28 m.
    const float distFromCenter = std::sqrt(x * x + z * z);
    const float centerExitMask = smoothstep(20.0f, 28.0f, distFromCenter);

    const float seedPhase = static_cast<float>(config.seed & 0xFFu) * 0.012f;

    // 1. Gentle waves (amplitude ~0.9 m) in the west sector, clear of the ditch.
    const float waveMask = boxMask(x, z, -95.0f, -24.0f, -15.0f, 42.0f, 10.0f);
    const float waveHeight = 0.90f * std::sin(x * 0.35f + seedPhase) * std::cos(z * 0.28f);

    // 2. Hill (~9 m high) in the north-east sector.
    const float hx = x - 55.0f;
    const float hz = z + 55.0f;
    const float hillHeight = 9.0f * std::exp(-(hx * hx + hz * hz) / (2.0f * 18.0f * 18.0f));

    // 3. Side slope (~20 degrees: tan(20 deg) ~= 0.36397) in the south-east sector.
    const float slopeMask = boxMask(x, z, 28.0f, 92.0f, 22.0f, 88.0f, 10.0f);
    constexpr float kSlopeTan20Deg = 0.36397023f;
    const float slopeHeight = (x - 40.0f) * kSlopeTan20Deg;

    // 4. Ditch (~1.75 m deep) along z = 60 m in the south-west/center-south sector.
    const float ditchMaskX = smoothstep(-80.0f, -68.0f, x) * (1.0f - smoothstep(-2.0f, 10.0f, x));
    const float dz = z - 60.0f;
    const float ditchHeight = -1.75f * std::exp(-(dz * dz) / (2.0f * 2.5f * 2.5f));

    // 5. Rocky / rough section in the north-west sector (deterministic seeded multi-octave noise).
    const float rockyMask = boxMask(x, z, -92.0f, -28.0f, -92.0f, -24.0f, 12.0f);
    const float rockyNoise =
        0.48f * valueNoise2D(x * 0.16f, z * 0.16f, config.seed) +
        0.24f * valueNoise2D(x * 0.38f, z * 0.38f, config.seed ^ 0x517CC1B7u) +
        0.10f * valueNoise2D(x * 0.80f, z * 0.80f, config.seed ^ 0xA3B19535u);

    // 6. Shallow wading lagoon basin driven by shared WaterLagoonConfig.
    float lagoonHeight = 0.0f;
    if (config.lagoon.enabled && config.lagoon.radius_m > 0.0f && config.lagoon.max_depth_below_zero_m > 0.0f) {
        const float lx = x - config.lagoon.center_x;
        const float lz = z - config.lagoon.center_z;
        const float distLagoon = std::sqrt(lx * lx + lz * lz);
        const float tLagoon = 1.0f - smoothstep(0.0f, config.lagoon.radius_m, distLagoon);
        lagoonHeight = -config.lagoon.max_depth_below_zero_m * tLagoon * tLagoon;
    }

    // 7. Wind-sculpted sand dunes & hollows in the dedicated sand zone.
    float sandDuneHeight = 0.0f;
    const float sandFactor = evaluateSandFactor(x, z, config.sand_zone);
    if (sandFactor > 0.0f) {
        const float phase1 = x * 0.145f + z * 0.095f + seedPhase;
        const float phase2 = x * 0.085f - z * 0.165f + seedPhase * 1.7f;
        const float ridge1 = 1.0f - std::abs(std::sin(phase1));
        const float ridge2 = 1.0f - std::abs(std::sin(phase2));
        const float macroDune = 2.15f * std::pow(ridge1, 1.35f) + 1.10f * std::pow(ridge2, 1.45f) - 0.85f;
        const float hollow = 0.55f * valueNoise2D(x * 0.08f, z * 0.08f, config.seed ^ 0x5A17D001u);
        sandDuneHeight = sandFactor * (macroDune + hollow);
    }

    const float rawHeight =
        waveMask * waveHeight +
        hillHeight +
        slopeMask * slopeHeight +
        ditchMaskX * ditchHeight +
        rockyMask * rockyNoise +
        lagoonHeight +
        sandDuneHeight;

    return centerExitMask * rawHeight;
}

} // namespace

std::optional<TerrainData> generateTestTerrain(
    const TerrainConfig& config,
    std::string& error
) {
    std::size_t totalSamples = 0;
    if (!validateTerrainConfig(config, totalSamples, error)) {
        return std::nullopt;
    }

    TerrainData terrain;
    terrain.config = config;
    terrain.heights.resize(totalSamples);

    for (std::uint32_t iz = 0; iz < config.sample_count_z; ++iz) {
        const float z = terrain.gridToWorldZ(iz);
        const std::size_t rowOffset =
            static_cast<std::size_t>(iz) * static_cast<std::size_t>(config.sample_count_x);
        for (std::uint32_t ix = 0; ix < config.sample_count_x; ++ix) {
            const float x = terrain.gridToWorldX(ix);
            terrain.heights[rowOffset + static_cast<std::size_t>(ix)] =
                evaluateHeight(x, z, config);
        }
    }

    error.clear();
    return terrain;
}

} // namespace offroad::world
