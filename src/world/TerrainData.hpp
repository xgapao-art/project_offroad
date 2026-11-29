#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace offroad::world {

struct TerrainConfig {
    std::uint32_t sample_count_x = 401;
    std::uint32_t sample_count_z = 401;
    float cell_size = 0.5f;
    float origin_x = -100.0f;
    float origin_z = -100.0f;
    std::uint32_t seed = 1337;
};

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
