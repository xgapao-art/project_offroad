#include "world/TerrainData.hpp"
#include "world/TerrainGenerator.hpp"
#include "world/TerrainMeshBuilder.hpp"

#include <cmath>
#include <cstddef>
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

float triangleCrossY(
    const offroad::assets::AssetVertex& a,
    const offroad::assets::AssetVertex& b,
    const offroad::assets::AssetVertex& c
) noexcept {
    const float ux = b.position[0] - a.position[0];
    const float uy = b.position[1] - a.position[1];
    const float uz = b.position[2] - a.position[2];

    const float vx = c.position[0] - a.position[0];
    const float vy = c.position[1] - a.position[1];
    const float vz = c.position[2] - a.position[2];

    // (b - a) x (c - a) Y component = uz * vx - ux * vz
    (void)uy;
    (void)vy;
    return uz * vx - ux * vz;
}

void testFullTerrainMeshCountsBoundsNormalsAndWinding() {
    std::string error = "stale";
    const auto terrain = generateTestTerrain(TerrainConfig{}, error);
    CHECK(terrain.has_value());

    const auto mesh = buildTerrainMesh(*terrain, error);
    CHECK(mesh.has_value());
    CHECK(error.empty());

    CHECK(mesh->vertices.size() == 160801u);
    CHECK(mesh->indices.size() == 960000u);
    CHECK(mesh->bounds.valid);
    CHECK(approxEq(mesh->bounds.min[0], -100.0f));
    CHECK(approxEq(mesh->bounds.max[0], 100.0f));
    CHECK(approxEq(mesh->bounds.min[2], -100.0f));
    CHECK(approxEq(mesh->bounds.max[2], 100.0f));
    CHECK(mesh->bounds.min[1] <= -1.4f);
    CHECK(mesh->bounds.max[1] >= 8.0f);

    // Check all indices in bounds and every triangle has +Y CCW winding
    for (std::size_t i = 0; i < mesh->indices.size(); i += 3) {
        const std::uint32_t i0 = mesh->indices[i];
        const std::uint32_t i1 = mesh->indices[i + 1];
        const std::uint32_t i2 = mesh->indices[i + 2];
        CHECK(i0 < mesh->vertices.size());
        CHECK(i1 < mesh->vertices.size());
        CHECK(i2 < mesh->vertices.size());
        CHECK(triangleCrossY(mesh->vertices[i0], mesh->vertices[i1], mesh->vertices[i2]) > 0.0f);
    }

    // Check all normals are finite, unit length, upward-facing, and UVs are in [0, 1]
    for (const auto& v : mesh->vertices) {
        const float len = std::sqrt(
            v.normal[0] * v.normal[0] +
            v.normal[1] * v.normal[1] +
            v.normal[2] * v.normal[2]
        );
        CHECK(std::isfinite(v.position[1]));
        CHECK(std::isfinite(len));
        CHECK(approxEq(len, 1.0f));
        CHECK(v.normal[1] > 0.0f);
        CHECK(v.texcoord0[0] >= 0.0f && v.texcoord0[0] <= 1.0f);
        CHECK(v.texcoord0[1] >= 0.0f && v.texcoord0[1] <= 1.0f);
    }
}

void testFlatAndSlopedGeometryAndRegionContinuity() {
    std::string error;
    const auto terrain = generateTestTerrain(TerrainConfig{}, error);
    CHECK(terrain.has_value());

    // Flat central region: quads [190..210) x [190..210) -> X/Z in [-5, +5]
    const auto flatMesh = buildTerrainMeshRegion(*terrain, {190, 190, 20, 20}, error);
    CHECK(flatMesh.has_value());
    CHECK(flatMesh->vertices.size() == 21u * 21u);
    CHECK(flatMesh->indices.size() == 20u * 20u * 6u);
    for (const auto& v : flatMesh->vertices) {
        CHECK(approxEq(v.position[1], 0.0f, 1e-5f));
        CHECK(approxEq(v.normal[0], 0.0f, 1e-5f));
        CHECK(approxEq(v.normal[1], 1.0f, 1e-5f));
        CHECK(approxEq(v.normal[2], 0.0f, 1e-5f));
    }

    // Adjacent regions must have identical positions, normals, and UVs on their shared edge
    const auto leftRegion = buildTerrainMeshRegion(*terrain, {100, 100, 50, 50}, error);
    const auto rightRegion = buildTerrainMeshRegion(*terrain, {150, 100, 50, 50}, error);
    CHECK(leftRegion.has_value());
    CHECK(rightRegion.has_value());

    for (std::uint32_t lz = 0; lz <= 50; ++lz) {
        const auto& leftEdgeV = leftRegion->vertices[static_cast<std::size_t>(lz) * 51 + 50];
        const auto& rightEdgeV = rightRegion->vertices[static_cast<std::size_t>(lz) * 51 + 0];
        for (int c = 0; c < 3; ++c) {
            CHECK(approxEq(leftEdgeV.position[c], rightEdgeV.position[c], 1e-6f));
            CHECK(approxEq(leftEdgeV.normal[c], rightEdgeV.normal[c], 1e-6f));
        }
        CHECK(approxEq(leftEdgeV.texcoord0[0], rightEdgeV.texcoord0[0], 1e-6f));
        CHECK(approxEq(leftEdgeV.texcoord0[1], rightEdgeV.texcoord0[1], 1e-6f));
    }

    // Sloped synthetic ramp verifies global coordinates & tilted normals
    TerrainData ramp;
    ramp.config = {5, 5, 1.0f, -2.0f, -2.0f, 0};
    ramp.heights.resize(25);
    for (std::uint32_t iz = 0; iz < 5; ++iz) {
        for (std::uint32_t ix = 0; ix < 5; ++ix) {
            ramp.heights[iz * 5 + ix] = static_cast<float>(ix) * 0.5f;
        }
    }
    const auto rampRegion = buildTerrainMeshRegion(ramp, {1, 1, 2, 2}, error);
    CHECK(rampRegion.has_value());
    CHECK(approxEq(rampRegion->vertices[0].position[0], -1.0f));
    CHECK(approxEq(rampRegion->vertices[0].position[1], 0.5f));
    CHECK(approxEq(rampRegion->vertices[0].position[2], -1.0f));
    CHECK(rampRegion->vertices[0].normal[0] < 0.0f);
    CHECK(rampRegion->vertices[0].normal[1] > 0.0f);
}

void testInvalidInputsRejected() {
    std::string error;

    TerrainData invalidTerrain;
    CHECK(!buildTerrainMesh(invalidTerrain, error).has_value());
    CHECK(!error.empty());

    const auto terrain = generateTestTerrain(TerrainConfig{10, 10, 1.0f, 0.0f, 0.0f, 1}, error);
    CHECK(terrain.has_value());

    CHECK(!buildTerrainMeshRegion(*terrain, {0, 0, 0, 5}, error).has_value());
    CHECK(!buildTerrainMeshRegion(*terrain, {0, 0, 5, 0}, error).has_value());
    CHECK(!buildTerrainMeshRegion(*terrain, {5, 0, 5, 5}, error).has_value()); // 5 + 5 > 9 quads
    CHECK(!buildTerrainMeshRegion(*terrain, {0, 8, 2, 2}, error).has_value()); // 8 + 2 > 9 quads
    CHECK(!buildTerrainMeshRegion(*terrain, {std::numeric_limits<std::uint32_t>::max(), 0, 1, 1}, error).has_value());

    TerrainData nonFinite = *terrain;
    nonFinite.heights[12] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!buildTerrainMesh(nonFinite, error).has_value());
    CHECK(!error.empty());
}

} // namespace

int main() {
    testFullTerrainMeshCountsBoundsNormalsAndWinding();
    testFlatAndSlopedGeometryAndRegionContinuity();
    testInvalidInputsRejected();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All terrain mesh builder tests passed.\n";
    return 0;
}
