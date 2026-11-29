#include "world/TerrainMeshBuilder.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace offroad::world {

namespace {

bool checkedAddU32(std::uint32_t a, std::uint32_t b, std::uint32_t& out) noexcept {
    if (a > std::numeric_limits<std::uint32_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool checkedMulSize(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

} // namespace

std::optional<TerrainMeshData> buildTerrainMesh(
    const TerrainData& terrain,
    std::string& error
) {
    if (!terrain.isValid()) {
        error = "Cannot build terrain mesh: TerrainData is invalid.";
        return std::nullopt;
    }

    const TerrainMeshRegion fullRegion{
        0,
        0,
        terrain.config.sample_count_x - 1,
        terrain.config.sample_count_z - 1
    };
    return buildTerrainMeshRegion(terrain, fullRegion, error);
}

std::optional<TerrainMeshData> buildTerrainMeshRegion(
    const TerrainData& terrain,
    const TerrainMeshRegion& region,
    std::string& error
) {
    if (!terrain.isValid()) {
        error = "Cannot build terrain mesh region: TerrainData is invalid.";
        return std::nullopt;
    }

    if (region.quad_count_x == 0 || region.quad_count_z == 0) {
        error = "Cannot build terrain mesh region: quad counts must be > 0.";
        return std::nullopt;
    }

    const std::uint32_t maxQuadsX = terrain.config.sample_count_x - 1;
    const std::uint32_t maxQuadsZ = terrain.config.sample_count_z - 1;

    std::uint32_t endQuadX = 0;
    std::uint32_t endQuadZ = 0;
    if (!checkedAddU32(region.start_x, region.quad_count_x, endQuadX) || endQuadX > maxQuadsX ||
        !checkedAddU32(region.start_z, region.quad_count_z, endQuadZ) || endQuadZ > maxQuadsZ) {
        error = "Cannot build terrain mesh region: region exceeds terrain grid bounds.";
        return std::nullopt;
    }

    const std::size_t vxCount = static_cast<std::size_t>(region.quad_count_x) + 1;
    const std::size_t vzCount = static_cast<std::size_t>(region.quad_count_z) + 1;

    std::size_t totalVertices = 0;
    if (!checkedMulSize(vxCount, vzCount, totalVertices) ||
        totalVertices > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
        totalVertices > std::vector<offroad::assets::AssetVertex>{}.max_size()) {
        error = "Cannot build terrain mesh region: vertex count exceeds uint32_t or container limits.";
        return std::nullopt;
    }

    std::size_t totalQuads = 0;
    std::size_t totalIndices = 0;
    if (!checkedMulSize(
            static_cast<std::size_t>(region.quad_count_x),
            static_cast<std::size_t>(region.quad_count_z),
            totalQuads
        ) ||
        !checkedMulSize(totalQuads, 6, totalIndices) ||
        totalIndices > std::vector<std::uint32_t>{}.max_size()) {
        error = "Cannot build terrain mesh region: index count overflows container limits.";
        return std::nullopt;
    }

    TerrainMeshData mesh;
    mesh.vertices.resize(totalVertices);
    mesh.indices.resize(totalIndices);
    mesh.bounds.valid = true;
    for (int c = 0; c < 3; ++c) {
        mesh.bounds.min[c] = std::numeric_limits<float>::max();
        mesh.bounds.max[c] = std::numeric_limits<float>::lowest();
    }

    const float invMaxX = 1.0f / static_cast<float>(maxQuadsX);
    const float invMaxZ = 1.0f / static_cast<float>(maxQuadsZ);

    for (std::uint32_t lz = 0; lz <= region.quad_count_z; ++lz) {
        const std::uint32_t gz = region.start_z + lz;
        const float worldZ = terrain.gridToWorldZ(gz);
        const float vCoord = static_cast<float>(gz) * invMaxZ;
        const std::size_t rowOffset = static_cast<std::size_t>(lz) * vxCount;

        for (std::uint32_t lx = 0; lx <= region.quad_count_x; ++lx) {
            const std::uint32_t gx = region.start_x + lx;
            const float worldX = terrain.gridToWorldX(gx);
            const float worldY = terrain.heightAt(gx, gz);
            if (!std::isfinite(worldY)) {
                error = "Cannot build terrain mesh region: encountered non-finite terrain height.";
                return std::nullopt;
            }

            const auto normal = terrain.computeNormal(gx, gz);
            auto& vtx = mesh.vertices[rowOffset + static_cast<std::size_t>(lx)];
            vtx.position[0] = worldX;
            vtx.position[1] = worldY;
            vtx.position[2] = worldZ;
            vtx.normal[0] = normal[0];
            vtx.normal[1] = normal[1];
            vtx.normal[2] = normal[2];
            vtx.texcoord0[0] = static_cast<float>(gx) * invMaxX;
            vtx.texcoord0[1] = vCoord;

            for (int c = 0; c < 3; ++c) {
                mesh.bounds.min[c] = std::min(mesh.bounds.min[c], vtx.position[c]);
                mesh.bounds.max[c] = std::max(mesh.bounds.max[c], vtx.position[c]);
            }
        }
    }

    std::size_t idxCursor = 0;
    for (std::uint32_t qz = 0; qz < region.quad_count_z; ++qz) {
        for (std::uint32_t qx = 0; qx < region.quad_count_x; ++qx) {
            const std::uint32_t v00 = static_cast<std::uint32_t>(
                static_cast<std::size_t>(qz) * vxCount + static_cast<std::size_t>(qx)
            );
            const std::uint32_t v10 = v00 + 1u;
            const std::uint32_t v01 = static_cast<std::uint32_t>(
                (static_cast<std::size_t>(qz) + 1) * vxCount + static_cast<std::size_t>(qx)
            );
            const std::uint32_t v11 = v01 + 1u;

            // CCW winding when viewed from +Y: (v01 - v00) x (v10 - v00) points toward +Y.
            mesh.indices[idxCursor++] = v00;
            mesh.indices[idxCursor++] = v01;
            mesh.indices[idxCursor++] = v10;

            mesh.indices[idxCursor++] = v10;
            mesh.indices[idxCursor++] = v01;
            mesh.indices[idxCursor++] = v11;
        }
    }

    error.clear();
    return mesh;
}

} // namespace offroad::world
