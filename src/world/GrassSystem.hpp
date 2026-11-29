#pragma once

#include "world/TerrainData.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace offroad::world {

inline constexpr std::size_t kGrassArchetypeCount = 4;

struct GrassConfig {
    float chunk_size_m = 20.0f;
    float density_per_sq_m = 6.5f;
    std::uint32_t seed = 4219u;
    float min_suitability = 0.22f;
    float min_normal_y = 0.84f;
    float min_scale = 0.82f;
    float max_scale = 1.22f;
    float lod0_max_dist_m = 25.0f;
    float lod1_max_dist_m = 60.0f;
    float lod2_max_dist_m = 100.0f;
    float lod2_density_scale = 0.35f;
};

struct GrassVertex {
    std::array<float, 3> position{0.0f, 0.0f, 0.0f};
    std::array<float, 3> normal{0.0f, 1.0f, 0.0f};
    float height_norm = 0.0f;
    float blade_seed = 0.0f;
};

static_assert(sizeof(GrassVertex) == 32);

struct GrassInstance {
    std::array<float, 3> world_pos{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
    float scale = 1.0f;
    float tint = 0.5f;
    float stiffness = 1.0f;
    float phase = 0.0f;
};

static_assert(sizeof(GrassInstance) == 32);

struct GrassLodRange {
    std::uint32_t first_index = 0;
    std::uint32_t index_count = 0;
    std::uint32_t triangle_count = 0;
};

struct GrassTuftMeshData {
    std::vector<GrassVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::array<std::array<GrassLodRange, 3>, kGrassArchetypeCount> archetype_lods{};
};

struct GrassArchetypeSlice {
    std::uint32_t first_instance = 0;
    std::uint32_t instance_count = 0;
};

struct GrassChunk {
    std::array<float, 3> bounds_min{0.0f, 0.0f, 0.0f};
    std::array<float, 3> bounds_max{0.0f, 0.0f, 0.0f};
    std::uint32_t first_instance = 0;
    std::uint32_t instance_count = 0;
    std::array<GrassArchetypeSlice, kGrassArchetypeCount> archetype_slices{};
};

struct GrassField {
    GrassConfig config{};
    std::vector<GrassInstance> instances;
    std::vector<GrassChunk> chunks;
};

struct GrassChunkDraw {
    std::uint32_t archetype = 0;
    std::uint32_t lod = 0;
    std::uint32_t first_instance = 0;
    std::uint32_t instance_count = 0;
};

struct GrassCullStats {
    std::uint32_t visible_chunks = 0;
    std::uint32_t visible_tufts = 0;
    std::uint32_t visible_triangles = 0;
    std::uint32_t lod0_chunks = 0;
    std::uint32_t lod1_chunks = 0;
    std::uint32_t lod2_chunks = 0;
};

/// Evaluates terrain vegetation suitability [0, 1] matching shaders/static_mesh.frag
/// (`vegZone`, `flatness`, and `gravelMask`).
[[nodiscard]] float evaluateTerrainGrassSuitability(
    float worldX,
    float worldZ,
    float normalY,
    const GrassConfig& config = {}
) noexcept;

/// Builds the shared multi-archetype, multi-LOD grass tuft meshes
/// (0=short compact, 1=medium spreading, 2=tall narrow, 3=extra-tall irregular).
[[nodiscard]] GrassTuftMeshData buildGrassTuftMeshes();

/// Deterministically generates chunked, naturally clustered grass instances across suitable terrain areas.
[[nodiscard]] GrassField generateGrassField(
    const TerrainData& terrain,
    const GrassConfig& config = {}
);

/// Performs CPU frustum culling and distance-based LOD selection over all chunks and archetypes.
void cullAndSelectGrassChunks(
    const GrassField& field,
    const GrassTuftMeshData& meshData,
    const std::array<float, 16>& viewProjColMajor,
    const std::array<float, 3>& cameraPos,
    std::vector<GrassChunkDraw>& outDraws,
    GrassCullStats& outStats
);

} // namespace offroad::world
