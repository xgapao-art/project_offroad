#include "world/GrassSystem.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace offroad::world {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

float fractf(float x) noexcept {
    return x - std::floor(x);
}

float smoothstepf(float edge0, float edge1, float x) noexcept {
    if (edge0 >= edge1) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Ported directly from shaders/static_mesh.frag (hash21 + valueNoise2D).
float shaderHash21(float px, float py) noexcept {
    float x = fractf(px * 0.1031f);
    float y = fractf(py * 0.1031f);
    float z = fractf(px * 0.1031f);
    const float d = x * (y + 33.33f) + y * (z + 33.33f) + z * (x + 33.33f);
    x += d;
    y += d;
    z += d;
    return fractf((x + y) * z);
}

float shaderValueNoise2D(float px, float py) noexcept {
    const float ix = std::floor(px);
    const float iy = std::floor(py);
    const float fx = px - ix;
    const float fy = py - iy;

    const float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    const float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);

    const float a = shaderHash21(ix, iy);
    const float b = shaderHash21(ix + 1.0f, iy);
    const float c = shaderHash21(ix, iy + 1.0f);
    const float d = shaderHash21(ix + 1.0f, iy + 1.0f);

    const float ab = a + (b - a) * ux;
    const float cd = c + (d - c) * ux;
    return ab + (cd - ab) * uy;
}

std::uint32_t hashCell(std::int32_t cx, std::int32_t cz, std::uint32_t seed) noexcept {
    std::uint32_t h = seed ^ 0x9E3779B9u;
    h ^= static_cast<std::uint32_t>(cx) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h ^= static_cast<std::uint32_t>(cz) * 0x27D4EB2Fu;
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    return h ^ (h >> 13);
}

float nextRand01(std::uint32_t& state) noexcept {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

std::array<float, 3> sampleTerrainNormal(const TerrainData& terrain, float worldX, float worldZ) noexcept {
    const float eps = std::max(0.1f, terrain.config.cell_size);
    const float hL = terrain.sampleHeight(worldX - eps, worldZ);
    const float hR = terrain.sampleHeight(worldX + eps, worldZ);
    const float hD = terrain.sampleHeight(worldX, worldZ - eps);
    const float hU = terrain.sampleHeight(worldX, worldZ + eps);
    const float nx = (hL - hR) / (2.0f * eps);
    const float ny = 1.0f;
    const float nz = (hD - hU) / (2.0f * eps);
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len <= 1.0e-5f || !std::isfinite(len)) {
        return {0.0f, 1.0f, 0.0f};
    }
    return {nx / len, ny / len, nz / len};
}

void appendBlade(
    std::vector<GrassVertex>& vertices,
    std::vector<std::uint32_t>& indices,
    float baseX,
    float baseZ,
    float angleRad,
    float widthM,
    float heightM,
    float leanM,
    int segments,
    float bladeSeed
) {
    const std::uint32_t baseVertex = static_cast<std::uint32_t>(vertices.size());
    const float dirX = std::cos(angleRad);
    const float dirZ = std::sin(angleRad);
    const float sideX = -dirZ;
    const float sideZ = dirX;

    for (int s = 0; s <= segments; ++s) {
        const float t = static_cast<float>(s) / static_cast<float>(segments);
        const float halfW = widthM * 0.5f * (1.0f - 0.90f * std::pow(t, 1.6f));
        const float curve = leanM * (t * t);
        const float centerX = baseX + dirX * curve;
        const float centerY = heightM * t;
        const float centerZ = baseZ + dirZ * curve;

        const float nx = dirX * 0.45f;
        const float ny = 0.89f;
        const float nz = dirZ * 0.45f;

        if (s < segments) {
            vertices.push_back(GrassVertex{
                {centerX - sideX * halfW, centerY, centerZ - sideZ * halfW},
                {nx, ny, nz},
                t,
                bladeSeed
            });
            vertices.push_back(GrassVertex{
                {centerX + sideX * halfW, centerY, centerZ + sideZ * halfW},
                {nx, ny, nz},
                t,
                bladeSeed
            });
        } else {
            vertices.push_back(GrassVertex{
                {centerX, centerY, centerZ},
                {nx, ny, nz},
                1.0f,
                bladeSeed
            });
        }
    }

    for (int s = 0; s < segments - 1; ++s) {
        const std::uint32_t row0 = baseVertex + static_cast<std::uint32_t>(s * 2);
        const std::uint32_t row1 = row0 + 2u;
        indices.push_back(row0);
        indices.push_back(row0 + 1u);
        indices.push_back(row1);

        indices.push_back(row0 + 1u);
        indices.push_back(row1 + 1u);
        indices.push_back(row1);
    }

    const std::uint32_t lastRow = baseVertex + static_cast<std::uint32_t>((segments - 1) * 2);
    const std::uint32_t tipIdx = lastRow + 2u;
    indices.push_back(lastRow);
    indices.push_back(lastRow + 1u);
    indices.push_back(tipIdx);
}

struct BladeSpec {
    float base_x = 0.0f;
    float base_z = 0.0f;
    float angle_rad = 0.0f;
    float width_m = 0.04f;
    float height_m = 0.30f;
    float lean_m = 0.06f;
    int segments = 3;
    float blade_seed = 0.0f;
};

GrassLodRange appendBladeGroup(
    std::vector<GrassVertex>& vertices,
    std::vector<std::uint32_t>& indices,
    const std::vector<BladeSpec>& blades
) {
    const std::uint32_t start = static_cast<std::uint32_t>(indices.size());
    for (const auto& b : blades) {
        appendBlade(
            vertices,
            indices,
            b.base_x,
            b.base_z,
            b.angle_rad,
            b.width_m,
            b.height_m,
            b.lean_m,
            b.segments,
            b.blade_seed
        );
    }
    const std::uint32_t count = static_cast<std::uint32_t>(indices.size()) - start;
    return GrassLodRange{start, count, count / 3u};
}

struct FrustumPlane {
    float a = 0.0f;
    float b = 0.0f;
    float c = 0.0f;
    float d = 0.0f;
};

std::array<FrustumPlane, 6> extractFrustumPlanes(const std::array<float, 16>& m) noexcept {
    auto row = [&](int r) -> std::array<float, 4> {
        return {m[0 * 4 + r], m[1 * 4 + r], m[2 * 4 + r], m[3 * 4 + r]};
    };
    const auto r0 = row(0);
    const auto r1 = row(1);
    const auto r2 = row(2);
    const auto r3 = row(3);

    auto makePlane = [](float a, float b, float c, float d) noexcept {
        const float len = std::sqrt(a * a + b * b + c * c);
        if (len <= 1.0e-6f) {
            return FrustumPlane{0.0f, 1.0f, 0.0f, 1.0f};
        }
        const float inv = 1.0f / len;
        return FrustumPlane{a * inv, b * inv, c * inv, d * inv};
    };

    return {{
        makePlane(r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]),
        makePlane(r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]),
        makePlane(r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]),
        makePlane(r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]),
        makePlane(r2[0],         r2[1],         r2[2],         r2[3]),
        makePlane(r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3])
    }};
}

bool aabbInFrustum(
    const std::array<FrustumPlane, 6>& planes,
    const std::array<float, 3>& bmin,
    const std::array<float, 3>& bmax
) noexcept {
    for (const auto& p : planes) {
        const float px = (p.a >= 0.0f) ? bmax[0] : bmin[0];
        const float py = (p.b >= 0.0f) ? bmax[1] : bmin[1];
        const float pz = (p.c >= 0.0f) ? bmax[2] : bmin[2];
        if (p.a * px + p.b * py + p.c * pz + p.d < 0.0f) {
            return false;
        }
    }
    return true;
}

float distanceToAabb(
    const std::array<float, 3>& pt,
    const std::array<float, 3>& bmin,
    const std::array<float, 3>& bmax
) noexcept {
    const float cx = std::clamp(pt[0], bmin[0], bmax[0]);
    const float cy = std::clamp(pt[1], bmin[1], bmax[1]);
    const float cz = std::clamp(pt[2], bmin[2], bmax[2]);
    const float dx = pt[0] - cx;
    const float dy = pt[1] - cy;
    const float dz = pt[2] - cz;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

float evaluateTerrainGrassSuitability(
    float worldX,
    float worldZ,
    float normalY,
    const GrassConfig& config
) noexcept {
    if (!std::isfinite(worldX) || !std::isfinite(worldZ) || !std::isfinite(normalY)) {
        return 0.0f;
    }
    if (normalY < config.min_normal_y) {
        return 0.0f;
    }

    auto mulRot1 = [](float x, float z) noexcept -> std::array<float, 2> {
        return {0.80f * x + 0.60f * z, -0.60f * x + 0.80f * z};
    };
    auto mulRot2 = [](float x, float z) noexcept -> std::array<float, 2> {
        return {0.60f * x - 0.80f * z, 0.80f * x + 0.60f * z};
    };

    const float warpMacroX = shaderValueNoise2D(worldX * 0.040f + 3.7f, worldZ * 0.040f + 9.2f) - 0.5f;
    const float warpMacroZ = shaderValueNoise2D(worldX * 0.040f + 11.4f, worldZ * 0.040f + 2.8f) - 0.5f;

    const auto r1w = mulRot1(worldX, worldZ);
    const float warpMedX = shaderValueNoise2D(r1w[0] * 0.24f + 5.1f, r1w[1] * 0.24f + 1.9f) - 0.5f;
    const float warpMedZ = shaderValueNoise2D(r1w[0] * 0.24f + 8.3f, r1w[1] * 0.24f + 6.4f) - 0.5f;

    const float pMacroX = worldX + warpMacroX * 3.8f;
    const float pMacroZ = worldZ + warpMacroZ * 3.8f;
    const float pMedX = worldX + warpMacroX * 3.0f + warpMedX * 0.9f;
    const float pMedZ = worldZ + warpMacroZ * 3.0f + warpMedZ * 0.9f;

    const float clampedNY = std::clamp(normalY, 0.0f, 1.0f);
    const float slopeAmount = smoothstepf(0.96f, 0.78f, clampedNY);
    const float flatness = smoothstepf(0.86f, 0.965f, clampedNY);

    const auto r1PMacro = mulRot1(pMacroX, pMacroZ);
    const auto r2PMed = mulRot2(pMedX, pMedZ);
    const float gravelZone = smoothstepf(
        0.46f,
        0.74f,
        shaderValueNoise2D(r1PMacro[0] * 0.060f + 19.1f, r1PMacro[1] * 0.060f + 4.3f)
    );
    const float gravelCluster = smoothstepf(
        0.38f,
        0.68f,
        shaderValueNoise2D(r2PMed[0] * 0.72f + 2.7f, r2PMed[1] * 0.72f + 13.5f)
    );
    const float gravelMask = std::clamp(gravelZone * gravelCluster + slopeAmount * 0.28f * gravelCluster, 0.0f, 1.0f);

    const auto r2PMacro = mulRot2(pMacroX, pMacroZ);
    const float vegZone = smoothstepf(
        0.54f,
        0.78f,
        shaderValueNoise2D(r2PMacro[0] * 0.085f + 31.2f, r2PMacro[1] * 0.085f + 7.9f)
    );

    return vegZone * flatness * (1.0f - gravelMask * 0.90f);
}

GrassTuftMeshData buildGrassTuftMeshes() {
    GrassTuftMeshData out;

    // Archetype 0: Compact short meadow tuft (0.14 - 0.30 m)
    out.archetype_lods[0][0] = appendBladeGroup(out.vertices, out.indices, {
        { 0.000f,  0.000f, 0.15f, 0.036f, 0.30f, 0.04f, 3, 0.12f},
        { 0.040f,  0.020f, 1.15f, 0.040f, 0.24f, 0.08f, 3, 0.31f},
        {-0.035f,  0.030f, 2.35f, 0.042f, 0.19f, 0.10f, 3, 0.52f},
        {-0.045f, -0.025f, 3.40f, 0.038f, 0.27f, 0.07f, 3, 0.68f},
        { 0.025f, -0.040f, 4.75f, 0.044f, 0.15f, 0.09f, 3, 0.84f},
        { 0.015f,  0.045f, 5.60f, 0.034f, 0.22f, 0.06f, 3, 0.95f},
    });
    out.archetype_lods[0][1] = appendBladeGroup(out.vertices, out.indices, {
        { 0.000f,  0.000f, 0.30f, 0.048f, 0.29f, 0.05f, 2, 0.18f},
        {-0.035f,  0.030f, 2.40f, 0.052f, 0.20f, 0.09f, 2, 0.54f},
        { 0.030f, -0.035f, 4.50f, 0.046f, 0.25f, 0.08f, 2, 0.82f},
    });
    out.archetype_lods[0][2] = appendBladeGroup(out.vertices, out.indices, {
        {0.0f, 0.0f, 0.2f,          0.13f, 0.28f, 0.03f, 1, 0.25f},
        {0.0f, 0.0f, 0.2f + kPi*0.5f, 0.12f, 0.21f, 0.04f, 1, 0.72f},
    });

    // Archetype 1: Wide spreading medium tuft (0.20 - 0.48 m)
    out.archetype_lods[1][0] = appendBladeGroup(out.vertices, out.indices, {
        { 0.005f, -0.005f, 0.45f, 0.044f, 0.48f, 0.09f, 4, 0.10f},
        { 0.055f,  0.015f, 1.35f, 0.048f, 0.36f, 0.14f, 4, 0.26f},
        { 0.020f,  0.060f, 2.15f, 0.042f, 0.28f, 0.15f, 4, 0.41f},
        {-0.050f,  0.035f, 3.05f, 0.050f, 0.42f, 0.12f, 4, 0.58f},
        {-0.060f, -0.030f, 4.00f, 0.044f, 0.21f, 0.13f, 4, 0.73f},
        { 0.010f, -0.055f, 4.95f, 0.046f, 0.39f, 0.11f, 4, 0.87f},
        {-0.020f,  0.010f, 5.85f, 0.038f, 0.31f, 0.08f, 4, 0.96f},
    });
    out.archetype_lods[1][1] = appendBladeGroup(out.vertices, out.indices, {
        { 0.000f,  0.000f, 0.50f, 0.056f, 0.47f, 0.10f, 2, 0.15f},
        {-0.045f,  0.035f, 2.75f, 0.060f, 0.34f, 0.14f, 2, 0.52f},
        { 0.040f, -0.040f, 4.80f, 0.054f, 0.24f, 0.12f, 2, 0.85f},
    });
    out.archetype_lods[1][2] = appendBladeGroup(out.vertices, out.indices, {
        {0.0f, 0.0f, 0.5f,          0.16f, 0.44f, 0.05f, 1, 0.20f},
        {0.0f, 0.0f, 0.5f + kPi*0.5f, 0.15f, 0.32f, 0.06f, 1, 0.78f},
    });

    // Archetype 2: Tall narrow wild grass tuft (0.28 - 0.76 m)
    out.archetype_lods[2][0] = appendBladeGroup(out.vertices, out.indices, {
        { 0.000f,  0.000f, 0.80f, 0.042f, 0.76f, 0.12f, 5, 0.14f},
        { 0.030f,  0.020f, 1.95f, 0.040f, 0.62f, 0.15f, 5, 0.32f},
        {-0.030f,  0.025f, 3.10f, 0.038f, 0.69f, 0.10f, 5, 0.49f},
        {-0.025f, -0.030f, 4.25f, 0.044f, 0.46f, 0.13f, 4, 0.67f},
        { 0.035f, -0.025f, 5.40f, 0.040f, 0.29f, 0.09f, 3, 0.83f},
        { 0.010f,  0.035f, 2.55f, 0.036f, 0.54f, 0.14f, 5, 0.94f},
    });
    out.archetype_lods[2][1] = appendBladeGroup(out.vertices, out.indices, {
        { 0.000f,  0.000f, 0.85f, 0.052f, 0.74f, 0.13f, 3, 0.18f},
        {-0.030f,  0.025f, 3.05f, 0.050f, 0.56f, 0.14f, 3, 0.55f},
        { 0.030f, -0.025f, 5.10f, 0.048f, 0.36f, 0.10f, 2, 0.86f},
    });
    out.archetype_lods[2][2] = appendBladeGroup(out.vertices, out.indices, {
        {0.0f, 0.0f, 0.8f,          0.14f, 0.70f, 0.06f, 1, 0.22f},
        {0.0f, 0.0f, 0.8f + kPi*0.5f, 0.13f, 0.52f, 0.05f, 1, 0.76f},
    });

    // Archetype 3: Extra-tall irregular reed/meadow tuft (0.30 - 1.08 m)
    out.archetype_lods[3][0] = appendBladeGroup(out.vertices, out.indices, {
        { 0.000f,  0.000f, 0.25f, 0.046f, 1.08f, 0.22f, 5, 0.11f},
        { 0.035f,  0.015f, 1.65f, 0.044f, 0.92f, 0.25f, 5, 0.29f},
        {-0.030f,  0.030f, 2.95f, 0.040f, 0.80f, 0.18f, 5, 0.47f},
        {-0.040f, -0.020f, 4.10f, 0.044f, 0.56f, 0.16f, 4, 0.64f},
        { 0.025f, -0.035f, 5.20f, 0.042f, 0.34f, 0.11f, 3, 0.81f},
        { 0.015f,  0.040f, 3.55f, 0.038f, 0.68f, 0.19f, 5, 0.91f},
        {-0.015f, -0.040f, 0.95f, 0.040f, 0.42f, 0.13f, 4, 0.97f},
    });
    out.archetype_lods[3][1] = appendBladeGroup(out.vertices, out.indices, {
        { 0.000f,  0.000f, 0.35f, 0.058f, 1.02f, 0.22f, 3, 0.16f},
        {-0.030f,  0.030f, 2.85f, 0.054f, 0.72f, 0.18f, 3, 0.53f},
        { 0.030f, -0.030f, 4.95f, 0.050f, 0.42f, 0.12f, 2, 0.84f},
    });
    out.archetype_lods[3][2] = appendBladeGroup(out.vertices, out.indices, {
        {0.0f, 0.0f, 0.3f,          0.15f, 0.95f, 0.10f, 1, 0.19f},
        {0.0f, 0.0f, 0.3f + kPi*0.5f, 0.14f, 0.66f, 0.08f, 1, 0.79f},
    });

    return out;
}

GrassField generateGrassField(const TerrainData& terrain, const GrassConfig& config) {
    GrassField field;
    field.config = config;
    if (!terrain.isValid() || config.chunk_size_m <= 0.0f || config.density_per_sq_m <= 0.0f) {
        return field;
    }

    const float worldMinX = terrain.config.origin_x;
    const float worldMinZ = terrain.config.origin_z;
    const float worldSizeX = static_cast<float>(terrain.config.sample_count_x - 1) * terrain.config.cell_size;
    const float worldSizeZ = static_cast<float>(terrain.config.sample_count_z - 1) * terrain.config.cell_size;
    const float worldMaxX = worldMinX + worldSizeX;
    const float worldMaxZ = worldMinZ + worldSizeZ;

    const std::uint32_t chunksX = std::max(1u, static_cast<std::uint32_t>(std::ceil(worldSizeX / config.chunk_size_m)));
    const std::uint32_t chunksZ = std::max(1u, static_cast<std::uint32_t>(std::ceil(worldSizeZ / config.chunk_size_m)));

    const float cellSpacing = 1.0f / std::sqrt(config.density_per_sq_m);
    const int cellsPerChunk = std::max(1, static_cast<int>(std::floor(config.chunk_size_m / cellSpacing)));
    const float actualStep = config.chunk_size_m / static_cast<float>(cellsPerChunk);

    field.chunks.reserve(static_cast<std::size_t>(chunksX) * static_cast<std::size_t>(chunksZ));

    std::array<std::vector<GrassInstance>, kGrassArchetypeCount> chunkBuckets;

    for (std::uint32_t cz = 0; cz < chunksZ; ++cz) {
        const float chunkMinZ = worldMinZ + static_cast<float>(cz) * config.chunk_size_m;
        const float chunkMaxZ = std::min(worldMaxZ, chunkMinZ + config.chunk_size_m);

        for (std::uint32_t cx = 0; cx < chunksX; ++cx) {
            const float chunkMinX = worldMinX + static_cast<float>(cx) * config.chunk_size_m;
            const float chunkMaxX = std::min(worldMaxX, chunkMinX + config.chunk_size_m);

            for (auto& bucket : chunkBuckets) {
                bucket.clear();
            }

            std::array<float, 3> bmin{
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max()
            };
            std::array<float, 3> bmax{
                std::numeric_limits<float>::lowest(),
                std::numeric_limits<float>::lowest(),
                std::numeric_limits<float>::lowest()
            };

            for (int lz = 0; lz < cellsPerChunk; ++lz) {
                for (int lx = 0; lx < cellsPerChunk; ++lx) {
                    const std::int32_t gx = static_cast<std::int32_t>(cx) * cellsPerChunk + lx;
                    const std::int32_t gz = static_cast<std::int32_t>(cz) * cellsPerChunk + lz;
                    std::uint32_t rng = hashCell(gx, gz, config.seed);

                    const float baseX = chunkMinX + static_cast<float>(lx) * actualStep;
                    const float baseZ = chunkMinZ + static_cast<float>(lz) * actualStep;
                    const float probeX = baseX + 0.5f * actualStep;
                    const float probeZ = baseZ + 0.5f * actualStep;

                    // Multi-scale meadow clumping: creates natural bare patches and dense clusters
                    const float clumpMacro = shaderValueNoise2D(probeX * 0.22f + 13.7f, probeZ * 0.22f + 5.1f);
                    const float clumpDetail = shaderValueNoise2D(probeX * 0.85f + 41.3f, probeZ * 0.85f + 19.9f);
                    const float clump = 0.62f * clumpMacro + 0.38f * clumpDetail;
                    if (clump < 0.28f) {
                        continue;
                    }

                    const int spawnCount = (clump > 0.72f && nextRand01(rng) < 0.55f) ? 2 : 1;
                    for (int s = 0; s < spawnCount; ++s) {
                        const float jitterX = nextRand01(rng);
                        const float jitterZ = nextRand01(rng);
                        const float wx = baseX + jitterX * actualStep;
                        const float wz = baseZ + jitterZ * actualStep;
                        if (wx >= chunkMaxX || wz >= chunkMaxZ) {
                            continue;
                        }
                        if (evaluateSandFactor(wx, wz, terrain.config.sand_zone) > 0.25f) {
                            continue;
                        }

                        const auto normal = sampleTerrainNormal(terrain, wx, wz);
                        const float suitability = evaluateTerrainGrassSuitability(wx, wz, normal[1], config);
                        if (suitability < config.min_suitability) {
                            continue;
                        }

                        const float densityChance = std::clamp(suitability * (0.65f + 0.70f * clump), 0.0f, 1.0f);
                        if (nextRand01(rng) > densityChance) {
                            continue;
                        }

                        // Height-class / archetype selection with spatial patchiness so tall grass clusters naturally
                        const float tallPatch = shaderValueNoise2D(wx * 0.14f + 7.3f, wz * 0.14f + 29.4f);
                        const float archRoll = std::clamp(nextRand01(rng) * 0.72f + tallPatch * 0.28f, 0.0f, 1.0f);
                        std::size_t archetype = 0;
                        float approxHeight = 0.30f;
                        if (archRoll < 0.30f) {
                            archetype = 0; // Short compact
                            approxHeight = 0.32f;
                        } else if (archRoll < 0.68f) {
                            archetype = 1; // Medium spreading
                            approxHeight = 0.50f;
                        } else if (archRoll < 0.91f) {
                            archetype = 2; // Tall narrow
                            approxHeight = 0.78f;
                        } else {
                            archetype = 3; // Extra-tall irregular
                            approxHeight = 1.12f;
                        }

                        const float wy = terrain.sampleHeight(wx, wz);
                        const float yaw = nextRand01(rng) * kTwoPi;
                        const float scale = (config.min_scale + nextRand01(rng) * (config.max_scale - config.min_scale)) *
                                            (0.85f + 0.15f * suitability);
                        const float tint = std::clamp(
                            nextRand01(rng) * 0.75f + (static_cast<float>(archetype) / 3.0f) * 0.25f,
                            0.0f,
                            1.0f
                        );
                        const float stiffness = (archetype >= 2)
                            ? (0.50f + 0.30f * nextRand01(rng)) // Taller grass bends more easily
                            : (0.70f + 0.30f * nextRand01(rng));
                        const float phase = nextRand01(rng) * kTwoPi;

                        chunkBuckets[archetype].push_back(GrassInstance{
                            {wx, wy, wz},
                            yaw,
                            scale,
                            tint,
                            stiffness,
                            phase
                        });

                        const float tuftPad = 0.32f * scale;
                        const float tuftHeight = approxHeight * scale;
                        bmin[0] = std::min(bmin[0], wx - tuftPad);
                        bmin[1] = std::min(bmin[1], wy);
                        bmin[2] = std::min(bmin[2], wz - tuftPad);
                        bmax[0] = std::max(bmax[0], wx + tuftPad);
                        bmax[1] = std::max(bmax[1], wy + tuftHeight);
                        bmax[2] = std::max(bmax[2], wz + tuftPad);
                    }
                }
            }

            const std::uint32_t chunkFirst = static_cast<std::uint32_t>(field.instances.size());
            GrassChunk chunk{};
            chunk.bounds_min = bmin;
            chunk.bounds_max = bmax;
            chunk.first_instance = chunkFirst;

            for (std::size_t a = 0; a < kGrassArchetypeCount; ++a) {
                const std::uint32_t sliceFirst = static_cast<std::uint32_t>(field.instances.size());
                const std::uint32_t sliceCount = static_cast<std::uint32_t>(chunkBuckets[a].size());
                chunk.archetype_slices[a] = GrassArchetypeSlice{sliceFirst, sliceCount};
                if (sliceCount > 0u) {
                    field.instances.insert(
                        field.instances.end(),
                        chunkBuckets[a].begin(),
                        chunkBuckets[a].end()
                    );
                }
            }

            chunk.instance_count = static_cast<std::uint32_t>(field.instances.size()) - chunkFirst;
            if (chunk.instance_count > 0u) {
                field.chunks.push_back(chunk);
            }
        }
    }

    return field;
}

void cullAndSelectGrassChunks(
    const GrassField& field,
    const GrassTuftMeshData& meshData,
    const std::array<float, 16>& viewProjColMajor,
    const std::array<float, 3>& cameraPos,
    std::vector<GrassChunkDraw>& outDraws,
    GrassCullStats& outStats
) {
    outDraws.clear();
    outStats = GrassCullStats{};

    if (field.chunks.empty() || field.instances.empty()) {
        return;
    }

    const auto planes = extractFrustumPlanes(viewProjColMajor);
    const GrassConfig& cfg = field.config;

    for (const auto& chunk : field.chunks) {
        if (chunk.instance_count == 0u) {
            continue;
        }
        const float dist = distanceToAabb(cameraPos, chunk.bounds_min, chunk.bounds_max);
        if (dist > cfg.lod2_max_dist_m) {
            continue;
        }
        if (!aabbInFrustum(planes, chunk.bounds_min, chunk.bounds_max)) {
            continue;
        }

        std::uint32_t lod = 0u;
        if (dist <= cfg.lod0_max_dist_m) {
            lod = 0u;
            ++outStats.lod0_chunks;
        } else if (dist <= cfg.lod1_max_dist_m) {
            lod = 1u;
            ++outStats.lod1_chunks;
        } else {
            lod = 2u;
            ++outStats.lod2_chunks;
        }

        ++outStats.visible_chunks;
        for (std::uint32_t a = 0; a < static_cast<std::uint32_t>(kGrassArchetypeCount); ++a) {
            const auto& slice = chunk.archetype_slices[a];
            if (slice.instance_count == 0u) {
                continue;
            }
            const std::uint32_t instCount = (lod == 2u)
                ? std::max(1u, static_cast<std::uint32_t>(
                      std::floor(static_cast<float>(slice.instance_count) * cfg.lod2_density_scale)))
                : slice.instance_count;

            outDraws.push_back(GrassChunkDraw{a, lod, slice.first_instance, instCount});
            outStats.visible_tufts += instCount;
            outStats.visible_triangles += instCount * meshData.archetype_lods[a][lod].triangle_count;
        }
    }
}

} // namespace offroad::world
