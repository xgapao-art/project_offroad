#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace offroad::world {

struct WaterLagoonConfig {
    bool enabled = true;
    float center_x = -18.0f;
    float center_z = 20.0f;
    float radius_m = 18.0f;
    float max_depth_below_zero_m = 1.35f;
    float water_level_y = -0.25f;
    float world_min_x = -50.0f;
    float world_min_z = -12.0f;
    float world_size_x = 64.0f;
    float world_size_z = 64.0f;
};

struct SandZoneConfig {
    bool enabled = true;
    float min_x = -23.0f;
    float max_x = 23.0f;
    float min_z = -78.0f;
    float max_z = -32.0f;
    float transition_m = 5.0f;
};

struct TerrainConfig {
    std::uint32_t sample_count_x = 401;
    std::uint32_t sample_count_z = 401;
    float cell_size = 0.5f;
    float origin_x = -100.0f;
    float origin_z = -100.0f;
    std::uint32_t seed = 1337;
    WaterLagoonConfig lagoon{};
    SandZoneConfig sand_zone{};
};

[[nodiscard]]
float evaluateSandFactor(float x, float z, const SandZoneConfig& zone) noexcept;

[[nodiscard]]
float getSandFactor(float x, float z) noexcept;

[[nodiscard]]
bool validateTerrainConfig(
    const TerrainConfig& config,
    std::size_t& outSampleCount,
    std::string& error
) noexcept;

struct TerrainData {
    TerrainConfig config{};
    std::vector<float> heights;

    [[nodiscard]]
    bool isValid() const noexcept;

    [[nodiscard]]
    float gridToWorldX(std::uint32_t ix) const noexcept;

    [[nodiscard]]
    float gridToWorldZ(std::uint32_t iz) const noexcept;

    [[nodiscard]]
    float heightAt(std::uint32_t ix, std::uint32_t iz) const noexcept;

    [[nodiscard]]
    float sampleHeight(float worldX, float worldZ) const noexcept;

    [[nodiscard]]
    std::array<float, 3> computeNormal(std::uint32_t ix, std::uint32_t iz) const noexcept;
};

} // namespace offroad::world
