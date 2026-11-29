#include "world/TerrainData.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace offroad::world {

bool validateTerrainConfig(
    const TerrainConfig& config,
    std::size_t& outSampleCount,
    std::string& error
) noexcept {
    outSampleCount = 0;

    if (config.sample_count_x < 2 || config.sample_count_z < 2) {
        error = "TerrainConfig sample counts must both be >= 2.";
        return false;
    }

    if (!std::isfinite(config.cell_size) || config.cell_size <= 0.0f) {
        error = "TerrainConfig cell_size must be finite and > 0.";
        return false;
    }

    if (!std::isfinite(config.origin_x) || !std::isfinite(config.origin_z)) {
        error = "TerrainConfig origin_x and origin_z must be finite.";
        return false;
    }

    const std::size_t countX = static_cast<std::size_t>(config.sample_count_x);
    const std::size_t countZ = static_cast<std::size_t>(config.sample_count_z);
    if (countX > std::numeric_limits<std::size_t>::max() / countZ) {
        error = "TerrainConfig grid sample count overflows size_t.";
        return false;
    }

    const std::size_t total = countX * countZ;
    if (total > std::vector<float>{}.max_size()) {
        error = "TerrainConfig grid sample count exceeds std::vector<float>::max_size().";
        return false;
    }

    outSampleCount = total;
    return true;
}

bool TerrainData::isValid() const noexcept {
    std::size_t expectedCount = 0;
    std::string ignoredError;
    if (!validateTerrainConfig(config, expectedCount, ignoredError)) {
        return false;
    }
    return heights.size() == expectedCount;
}

float TerrainData::gridToWorldX(std::uint32_t ix) const noexcept {
    return config.origin_x + static_cast<float>(ix) * config.cell_size;
}

float TerrainData::gridToWorldZ(std::uint32_t iz) const noexcept {
    return config.origin_z + static_cast<float>(iz) * config.cell_size;
}

float TerrainData::heightAt(std::uint32_t ix, std::uint32_t iz) const noexcept {
    if (!isValid()) {
        return 0.0f;
    }
    const std::uint32_t cx = std::min(ix, config.sample_count_x - 1);
    const std::uint32_t cz = std::min(iz, config.sample_count_z - 1);
    const std::size_t idx =
        static_cast<std::size_t>(cz) * static_cast<std::size_t>(config.sample_count_x) +
        static_cast<std::size_t>(cx);
    return heights[idx];
}

float TerrainData::sampleHeight(float worldX, float worldZ) const noexcept {
    if (!isValid() || !std::isfinite(worldX) || !std::isfinite(worldZ)) {
        return 0.0f;
    }

    const float maxX = static_cast<float>(config.sample_count_x - 1);
    const float maxZ = static_cast<float>(config.sample_count_z - 1);

    const float gx = std::clamp((worldX - config.origin_x) / config.cell_size, 0.0f, maxX);
    const float gz = std::clamp((worldZ - config.origin_z) / config.cell_size, 0.0f, maxZ);

    const std::uint32_t x0 = static_cast<std::uint32_t>(std::floor(gx));
    const std::uint32_t z0 = static_cast<std::uint32_t>(std::floor(gz));
    const std::uint32_t x1 = std::min(x0 + 1, config.sample_count_x - 1);
    const std::uint32_t z1 = std::min(z0 + 1, config.sample_count_z - 1);

    const float tx = gx - static_cast<float>(x0);
    const float tz = gz - static_cast<float>(z0);

    const float h00 = heightAt(x0, z0);
    const float h10 = heightAt(x1, z0);
    const float h01 = heightAt(x0, z1);
    const float h11 = heightAt(x1, z1);

    const float hx0 = h00 + (h10 - h00) * tx;
    const float hx1 = h01 + (h11 - h01) * tx;
    return hx0 + (hx1 - hx0) * tz;
}

std::array<float, 3> TerrainData::computeNormal(
    std::uint32_t ix,
    std::uint32_t iz
) const noexcept {
    if (!isValid()) {
        return {0.0f, 1.0f, 0.0f};
    }

    const std::uint32_t maxX = config.sample_count_x - 1;
    const std::uint32_t maxZ = config.sample_count_z - 1;
    const std::uint32_t cx = std::min(ix, maxX);
    const std::uint32_t cz = std::min(iz, maxZ);

    float hL = 0.0f;
    float hR = 0.0f;
    float dx = config.cell_size;
    if (cx == 0) {
        hL = heightAt(0, cz);
        hR = heightAt(1, cz);
    } else if (cx == maxX) {
        hL = heightAt(cx - 1, cz);
        hR = heightAt(cx, cz);
    } else {
        hL = heightAt(cx - 1, cz);
        hR = heightAt(cx + 1, cz);
        dx = 2.0f * config.cell_size;
    }

    float hD = 0.0f;
    float hU = 0.0f;
    float dz = config.cell_size;
    if (cz == 0) {
        hD = heightAt(cx, 0);
        hU = heightAt(cx, 1);
    } else if (cz == maxZ) {
        hD = heightAt(cx, cz - 1);
        hU = heightAt(cx, cz);
    } else {
        hD = heightAt(cx, cz - 1);
        hU = heightAt(cx, cz + 1);
        dz = 2.0f * config.cell_size;
    }

    const float nx = (hL - hR) / dx;
    const float ny = 1.0f;
    const float nz = (hD - hU) / dz;
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len <= 0.0f || !std::isfinite(len)) {
        return {0.0f, 1.0f, 0.0f};
    }

    return {nx / len, ny / len, nz / len};
}

} // namespace offroad::world
