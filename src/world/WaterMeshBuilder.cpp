#include "world/WaterMeshBuilder.hpp"

#include <cmath>
#include <limits>

namespace offroad::world {

std::optional<WaterMeshData> buildWaterMesh(
    const TerrainData& terrain,
    const WaterLagoonConfig& config,
    std::uint32_t subdivisions,
    std::string& error
) {
    error.clear();

    if (!terrain.isValid()) {
        error = "Cannot build water mesh: TerrainData is invalid.";
        return std::nullopt;
    }
    if (subdivisions == 0) {
        error = "Cannot build water mesh: subdivisions must be > 0.";
        return std::nullopt;
    }
    if (!std::isfinite(config.world_min_x) || !std::isfinite(config.world_min_z) ||
        !std::isfinite(config.world_size_x) || !std::isfinite(config.world_size_z) ||
        config.world_size_x <= 0.0f || config.world_size_z <= 0.0f ||
        !std::isfinite(config.water_level_y)) {
        error = "Cannot build water mesh: WaterLagoonConfig bounds or water_level_y are invalid.";
        return std::nullopt;
    }

    const std::uint64_t vertsPerSide64 = static_cast<std::uint64_t>(subdivisions) + 1u;
    const std::uint64_t vertexCount64 = vertsPerSide64 * vertsPerSide64;
    const std::uint64_t indexCount64 =
        static_cast<std::uint64_t>(subdivisions) * static_cast<std::uint64_t>(subdivisions) * 6u;
    if (vertexCount64 > std::numeric_limits<std::uint32_t>::max() ||
        indexCount64 > std::numeric_limits<std::uint32_t>::max()) {
        error = "Cannot build water mesh: mesh size exceeds uint32_t limits.";
        return std::nullopt;
    }

    const std::uint32_t vertsPerSide = static_cast<std::uint32_t>(vertsPerSide64);
    WaterMeshData mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(vertexCount64));
    mesh.indices.reserve(static_cast<std::size_t>(indexCount64));

    const float invSub = 1.0f / static_cast<float>(subdivisions);
    for (std::uint32_t iz = 0; iz < vertsPerSide; ++iz) {
        const float tz = static_cast<float>(iz) * invSub;
        const float worldZ = config.world_min_z + tz * config.world_size_z;
        for (std::uint32_t ix = 0; ix < vertsPerSide; ++ix) {
            const float tx = static_cast<float>(ix) * invSub;
            const float worldX = config.world_min_x + tx * config.world_size_x;
            const float terrainY = terrain.sampleHeight(worldX, worldZ);
            if (!std::isfinite(terrainY)) {
                error = "Cannot build water mesh: encountered non-finite terrain height.";
                return std::nullopt;
            }
            mesh.vertices.push_back(WaterVertex{worldX, worldZ, terrainY});
        }
    }

    for (std::uint32_t iz = 0; iz < subdivisions; ++iz) {
        for (std::uint32_t ix = 0; ix < subdivisions; ++ix) {
            const std::uint32_t i00 = iz * vertsPerSide + ix;
            const std::uint32_t i10 = i00 + 1u;
            const std::uint32_t i01 = i00 + vertsPerSide;
            const std::uint32_t i11 = i01 + 1u;

            mesh.indices.push_back(i00);
            mesh.indices.push_back(i01);
            mesh.indices.push_back(i10);

            mesh.indices.push_back(i10);
            mesh.indices.push_back(i01);
            mesh.indices.push_back(i11);
        }
    }

    return mesh;
}

} // namespace offroad::world
