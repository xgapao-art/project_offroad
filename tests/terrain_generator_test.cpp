#include "world/TerrainData.hpp"
#include "world/TerrainGenerator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

using namespace offroad::world;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

bool approxEq(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void testConfigValidation() {
    std::string error;

    TerrainConfig badCountX;
    badCountX.sample_count_x = 1;
    CHECK(!generateTestTerrain(badCountX, error).has_value());
    CHECK(!error.empty());

    TerrainConfig badCountZ;
    badCountZ.sample_count_z = 0;
    CHECK(!generateTestTerrain(badCountZ, error).has_value());

    TerrainConfig badCell;
    badCell.cell_size = 0.0f;
    CHECK(!generateTestTerrain(badCell, error).has_value());

    TerrainConfig badOrigin;
    badOrigin.origin_x = std::numeric_limits<float>::infinity();
    CHECK(!generateTestTerrain(badOrigin, error).has_value());

    TerrainConfig overflowCfg;
    overflowCfg.sample_count_x = std::numeric_limits<std::uint32_t>::max();
    overflowCfg.sample_count_z = std::numeric_limits<std::uint32_t>::max();
    std::size_t outCount = 0;
    if constexpr (sizeof(std::size_t) == 8) {
        // On 64-bit, uint32_max^2 fits size_t, but exceeds vector<float>::max_size()
        CHECK(!validateTerrainConfig(overflowCfg, outCount, error));
    } else {
        CHECK(!validateTerrainConfig(overflowCfg, outCount, error));
    }

    // Mismatched heights vector size invalidates TerrainData
    TerrainData malformed;
    malformed.config = TerrainConfig{};
    malformed.heights.resize(10, 0.0f);
    CHECK(!malformed.isValid());
}

void testDefaultDimensionsMappingAndDeterminism() {
    std::string error = "stale";
    const TerrainConfig cfg{};
    const auto a = generateTestTerrain(cfg, error);
    CHECK(a.has_value());
    CHECK(error.empty());
    CHECK(a->isValid());
    CHECK(a->heights.size() == 401u * 401u);

    CHECK(approxEq(a->gridToWorldX(0), -100.0f));
    CHECK(approxEq(a->gridToWorldX(200), 0.0f));
    CHECK(approxEq(a->gridToWorldX(400), 100.0f));
    CHECK(approxEq(a->gridToWorldZ(0), -100.0f));
    CHECK(approxEq(a->gridToWorldZ(200), 0.0f));
    CHECK(approxEq(a->gridToWorldZ(400), 100.0f));

    const auto b = generateTestTerrain(cfg, error);
    CHECK(b.has_value());
    CHECK(a->heights == b->heights);

    TerrainConfig diffSeed = cfg;
    diffSeed.seed = 4242;
    const auto c = generateTestTerrain(diffSeed, error);
    CHECK(c.has_value());
    CHECK(a->heights != c->heights);
}

void testTerrainFeaturesAndFlatCenter() {
    std::string error;
    const auto terrain = generateTestTerrain(TerrainConfig{}, error);
    CHECK(terrain.has_value());

    // 1. Flat central starting area (~25 m radius; strictly 0 inside 20 m)
    for (float z = -18.0f; z <= 18.0f; z += 3.0f) {
        for (float x = -18.0f; x <= 18.0f; x += 3.0f) {
            if (x * x + z * z <= 19.0f * 19.0f) {
                CHECK(approxEq(terrain->sampleHeight(x, z), 0.0f, 1e-5f));
            }
        }
    }

    // 2. Hill around (55, -55), ~8-10 m high
    const float hillPeak = terrain->sampleHeight(55.0f, -55.0f);
    CHECK(hillPeak >= 8.0f && hillPeak <= 10.5f);

    // 3. Ditch along z = 60, x in [-65, -5], ~1.5-2 m deep
    const float ditchBottom = terrain->sampleHeight(-35.0f, 60.0f);
    CHECK(ditchBottom <= -1.4f && ditchBottom >= -2.1f);

    // 4. Side slope in SE sector (around x=60, z=55): ~18-22 degrees
    const float hLeft = terrain->sampleHeight(55.0f, 55.0f);
    const float hRight = terrain->sampleHeight(65.0f, 55.0f);
    const float slopeTan = (hRight - hLeft) / 10.0f;
    const float slopeDeg = std::atan(slopeTan) * (180.0f / 3.14159265f);
    CHECK(slopeDeg >= 17.5f && slopeDeg <= 22.5f);

    // 5. Gentle waves in W sector
    float minWave = std::numeric_limits<float>::max();
    float maxWave = std::numeric_limits<float>::lowest();
    for (float z = 0.0f; z <= 30.0f; z += 1.0f) {
        for (float x = -80.0f; x <= -40.0f; x += 1.0f) {
            const float h = terrain->sampleHeight(x, z);
            minWave = std::min(minWave, h);
            maxWave = std::max(maxWave, h);
        }
    }
    CHECK(maxWave >= 0.55f && maxWave <= 1.25f);
    CHECK(minWave <= -0.55f && minWave >= -1.25f);

    // 6. Rocky section in NW sector has non-zero variation
    float minRock = std::numeric_limits<float>::max();
    float maxRock = std::numeric_limits<float>::lowest();
    for (float z = -75.0f; z <= -40.0f; z += 1.5f) {
        for (float x = -75.0f; x <= -40.0f; x += 1.5f) {
            const float h = terrain->sampleHeight(x, z);
            minRock = std::min(minRock, h);
            maxRock = std::max(maxRock, h);
        }
    }
    CHECK((maxRock - minRock) >= 0.4f);
}

void testBilinearInterpolationNormalsAndBoundaries() {
    // Small synthetic ramp: h(x, z) = 2 * x + 4 * z
    TerrainData ramp;
    ramp.config.sample_count_x = 4;
    ramp.config.sample_count_z = 4;
    ramp.config.cell_size = 1.0f;
    ramp.config.origin_x = 0.0f;
    ramp.config.origin_z = 0.0f;
    ramp.heights.resize(16);
    for (std::uint32_t iz = 0; iz < 4; ++iz) {
        for (std::uint32_t ix = 0; ix < 4; ++ix) {
            ramp.heights[iz * 4 + ix] = 2.0f * static_cast<float>(ix) + 4.0f * static_cast<float>(iz);
        }
    }

    CHECK(ramp.isValid());
    CHECK(approxEq(ramp.sampleHeight(1.25f, 2.5f), 2.0f * 1.25f + 4.0f * 2.5f));

    // Boundary clamping
    CHECK(approxEq(ramp.sampleHeight(-10.0f, -10.0f), ramp.heightAt(0, 0)));
    CHECK(approxEq(ramp.sampleHeight(100.0f, 100.0f), ramp.heightAt(3, 3)));
    CHECK(approxEq(ramp.heightAt(999, 999), ramp.heightAt(3, 3)));

    // Normals on interior and all 4 edges/corners must be unit length and match (-2, 1, -4) normalized
    const float expectedLen = std::sqrt(4.0f + 1.0f + 16.0f);
    const float ex = -2.0f / expectedLen;
    const float ey = 1.0f / expectedLen;
    const float ez = -4.0f / expectedLen;

    for (std::uint32_t iz = 0; iz < 4; ++iz) {
        for (std::uint32_t ix = 0; ix < 4; ++ix) {
            const auto n = ramp.computeNormal(ix, iz);
            const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            CHECK(approxEq(len, 1.0f));
            CHECK(approxEq(n[0], ex));
            CHECK(approxEq(n[1], ey));
            CHECK(approxEq(n[2], ez));
        }
    }

    // Check all normals of generated terrain are unit length with positive Y
    std::string error;
    const auto terrain = generateTestTerrain(TerrainConfig{}, error);
    CHECK(terrain.has_value());
    for (std::uint32_t iz = 0; iz < terrain->config.sample_count_z; iz += 10) {
        for (std::uint32_t ix = 0; ix < terrain->config.sample_count_x; ix += 10) {
            const auto n = terrain->computeNormal(ix, iz);
            const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            CHECK(approxEq(len, 1.0f));
            CHECK(n[1] > 0.0f);
        }
    }
}

} // namespace

int main() {
    testConfigValidation();
    testDefaultDimensionsMappingAndDeterminism();
    testTerrainFeaturesAndFlatCenter();
    testBilinearInterpolationNormalsAndBoundaries();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All terrain generator tests passed.\n";
    return 0;
}
