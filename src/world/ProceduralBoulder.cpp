#include "world/ProceduralBoulder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>

namespace offroad::world {
namespace {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3 normalize(const Vec3& v) noexcept {
    const float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len <= 1.0e-6f) {
        return {0.0f, 1.0f, 0.0f};
    }
    return {v.x / len, v.y / len, v.z / len};
}

Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

float hash3(int x, int y, int z, std::uint32_t seed) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 374761393u +
                      static_cast<std::uint32_t>(y) * 668265263u +
                      static_cast<std::uint32_t>(z) * 2147483647u +
                      seed * 1274126177u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x00FFFFFFu);
}

float smooth(float t) noexcept {
    return t * t * (3.0f - 2.0f * t);
}

float valueNoise3D(float x, float y, float z, std::uint32_t seed) noexcept {
    const int ix = static_cast<int>(std::floor(x));
    const int iy = static_cast<int>(std::floor(y));
    const int iz = static_cast<int>(std::floor(z));
    const float fx = smooth(x - static_cast<float>(ix));
    const float fy = smooth(y - static_cast<float>(iy));
    const float fz = smooth(z - static_cast<float>(iz));

    auto lerp = [](float a, float b, float t) noexcept { return a + (b - a) * t; };

    const float c000 = hash3(ix, iy, iz, seed);
    const float c100 = hash3(ix + 1, iy, iz, seed);
    const float c010 = hash3(ix, iy + 1, iz, seed);
    const float c110 = hash3(ix + 1, iy + 1, iz, seed);
    const float c001 = hash3(ix, iy, iz + 1, seed);
    const float c101 = hash3(ix + 1, iy, iz + 1, seed);
    const float c011 = hash3(ix, iy + 1, iz + 1, seed);
    const float c111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    const float x00 = lerp(c000, c100, fx);
    const float x10 = lerp(c010, c110, fx);
    const float x01 = lerp(c001, c101, fx);
    const float x11 = lerp(c011, c111, fx);
    return lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz);
}

float rockNoise(const Vec3& dir, std::uint32_t seed) noexcept {
    const float n1 = valueNoise3D(dir.x * 1.9f + 3.1f, dir.y * 2.2f + 1.7f, dir.z * 1.8f + 5.3f, seed);
    const float n2 = valueNoise3D(dir.x * 3.7f + 8.4f, dir.y * 3.4f + 2.9f, dir.z * 3.9f + 7.1f, seed + 17u);
    return (n1 * 0.68f + n2 * 0.32f) * 2.0f - 1.0f;
}

} // namespace

BoulderMeshData buildProceduralBoulderMesh(const BoulderConfig& config) noexcept {
    BoulderMeshData out{};

    const float phi = 0.5f * (1.0f + std::sqrt(5.0f));
    std::vector<Vec3> positions{
        normalize({-1.0f,  phi,  0.0f}),
        normalize({ 1.0f,  phi,  0.0f}),
        normalize({-1.0f, -phi,  0.0f}),
        normalize({ 1.0f, -phi,  0.0f}),
        normalize({ 0.0f, -1.0f,  phi}),
        normalize({ 0.0f,  1.0f,  phi}),
        normalize({ 0.0f, -1.0f, -phi}),
        normalize({ 0.0f,  1.0f, -phi}),
        normalize({ phi,  0.0f, -1.0f}),
        normalize({ phi,  0.0f,  1.0f}),
        normalize({-phi,  0.0f, -1.0f}),
        normalize({-phi,  0.0f,  1.0f})
    };

    // Counter-clockwise outward-facing icosahedron triangles
    std::vector<std::array<std::uint32_t, 3>> tris{
        {0, 11, 5},  {0, 5, 1},   {0, 1, 7},   {0, 7, 10},  {0, 10, 11},
        {1, 5, 9},   {5, 11, 4},  {11, 10, 2}, {10, 7, 6},  {7, 1, 8},
        {3, 9, 4},   {3, 4, 2},   {3, 2, 6},   {3, 6, 8},   {3, 8, 9},
        {4, 9, 5},   {2, 4, 11},  {6, 2, 10},  {8, 6, 7},   {9, 8, 1}
    };

    const std::uint32_t subdivs = std::min(config.subdivisions, 3u);
    for (std::uint32_t s = 0; s < subdivs; ++s) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> midpointCache;
        auto getMidpoint = [&](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
            const auto key = std::make_pair(std::min(a, b), std::max(a, b));
            const auto it = midpointCache.find(key);
            if (it != midpointCache.end()) {
                return it->second;
            }
            const Vec3 m = normalize({
                0.5f * (positions[a].x + positions[b].x),
                0.5f * (positions[a].y + positions[b].y),
                0.5f * (positions[a].z + positions[b].z)
            });
            const std::uint32_t idx = static_cast<std::uint32_t>(positions.size());
            positions.push_back(m);
            midpointCache.emplace(key, idx);
            return idx;
        };

        std::vector<std::array<std::uint32_t, 3>> nextTris;
        nextTris.reserve(tris.size() * 4u);
        for (const auto& t : tris) {
            const std::uint32_t ab = getMidpoint(t[0], t[1]);
            const std::uint32_t bc = getMidpoint(t[1], t[2]);
            const std::uint32_t ca = getMidpoint(t[2], t[0]);
            nextTris.push_back({t[0], ab, ca});
            nextTris.push_back({t[1], bc, ab});
            nextTris.push_back({t[2], ca, bc});
            nextTris.push_back({ab, bc, ca});
        }
        tris = std::move(nextTris);
    }

    // Displace vertices deterministically into an asymmetric rock with flattened bottom
    out.collision_vertices.reserve(positions.size());
    out.bounds.valid = true;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const Vec3 dir = positions[i];
        const float n = rockNoise(dir, config.seed);
        const float radialScale = std::max(0.55f, 1.0f + n * config.displacement_amp);
        Vec3 p{
            dir.x * config.radius_x * radialScale,
            dir.y * config.radius_y * radialScale,
            dir.z * config.radius_z * radialScale
        };
        if (p.y < config.bottom_flatten_y) {
            p.y = config.bottom_flatten_y + (p.y - config.bottom_flatten_y) * 0.12f;
        }
        positions[i] = p;
        out.collision_vertices.push_back({p.x, p.y, p.z});
        if (i == 0) {
            out.bounds.min[0] = p.x;
            out.bounds.min[1] = p.y;
            out.bounds.min[2] = p.z;
            out.bounds.max[0] = p.x;
            out.bounds.max[1] = p.y;
            out.bounds.max[2] = p.z;
        } else {
            out.bounds.min[0] = std::min(out.bounds.min[0], p.x);
            out.bounds.min[1] = std::min(out.bounds.min[1], p.y);
            out.bounds.min[2] = std::min(out.bounds.min[2], p.z);
            out.bounds.max[0] = std::max(out.bounds.max[0], p.x);
            out.bounds.max[1] = std::max(out.bounds.max[1], p.y);
            out.bounds.max[2] = std::max(out.bounds.max[2], p.z);
        }
    }

    // Build crisp faceted triangle list with flat face normals for believable rocky shading
    out.vertices.reserve(tris.size() * 3u);
    out.indices.reserve(tris.size() * 3u);
    for (const auto& t : tris) {
        const Vec3& p0 = positions[t[0]];
        const Vec3& p1 = positions[t[1]];
        const Vec3& p2 = positions[t[2]];
        const Vec3 e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
        const Vec3 e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
        Vec3 n = normalize(cross(e1, e2));
        // Ensure outward normal even if noise flipped a degenerate face
        const Vec3 c{(p0.x + p1.x + p2.x) / 3.0f, (p0.y + p1.y + p2.y) / 3.0f, (p0.z + p1.z + p2.z) / 3.0f};
        if (n.x * c.x + n.y * c.y + n.z * c.z < 0.0f) {
            n = {-n.x, -n.y, -n.z};
        }

        const std::uint32_t base = static_cast<std::uint32_t>(out.vertices.size());
        const Vec3 pts[3]{p0, p1, p2};
        for (int k = 0; k < 3; ++k) {
            assets::AssetVertex v{};
            v.position[0] = pts[k].x;
            v.position[1] = pts[k].y;
            v.position[2] = pts[k].z;
            v.normal[0] = n.x;
            v.normal[1] = n.y;
            v.normal[2] = n.z;
            v.tangent[0] = 1.0f;
            v.tangent[1] = 0.0f;
            v.tangent[2] = 0.0f;
            v.tangent[3] = 1.0f;
            v.texcoord0[0] = pts[k].x * 0.35f;
            v.texcoord0[1] = pts[k].z * 0.35f;
            out.vertices.push_back(v);
            out.indices.push_back(base + static_cast<std::uint32_t>(k));
        }
    }

    return out;
}

} // namespace offroad::world
