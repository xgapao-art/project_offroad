#include "world/DirtClodSystem.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>

namespace offroad::world {

namespace {

constexpr float kPi = 3.14159265358979323846f;

std::uint32_t nextU32(std::uint32_t& state) noexcept {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return state;
}

float nextFloat01(std::uint32_t& state) noexcept {
    return static_cast<float>(nextU32(state) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float nextRange(std::uint32_t& state, float lo, float hi) noexcept {
    return lo + (hi - lo) * nextFloat01(state);
}

float hash3(float x, float y, float z, std::uint32_t seed) noexcept {
    const float h = std::sin(x * 127.1f + y * 311.7f + z * 74.7f + static_cast<float>(seed) * 19.19f) * 43758.5453f;
    return h - std::floor(h);
}

float valueNoise3D(float x, float y, float z, std::uint32_t seed) noexcept {
    const float ix = std::floor(x);
    const float iy = std::floor(y);
    const float iz = std::floor(z);
    const float fx = x - ix;
    const float fy = y - iy;
    const float fz = z - iz;
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float uz = fz * fz * (3.0f - 2.0f * fz);

    auto sample = [&](float dx, float dy, float dz) noexcept {
        return hash3(ix + dx, iy + dy, iz + dz, seed);
    };

    const float c000 = sample(0.0f, 0.0f, 0.0f);
    const float c100 = sample(1.0f, 0.0f, 0.0f);
    const float c010 = sample(0.0f, 1.0f, 0.0f);
    const float c110 = sample(1.0f, 1.0f, 0.0f);
    const float c001 = sample(0.0f, 0.0f, 1.0f);
    const float c101 = sample(1.0f, 0.0f, 1.0f);
    const float c011 = sample(0.0f, 1.0f, 1.0f);
    const float c111 = sample(1.0f, 1.0f, 1.0f);

    const float x00 = c000 + (c100 - c000) * ux;
    const float x10 = c010 + (c110 - c010) * ux;
    const float x01 = c001 + (c101 - c001) * ux;
    const float x11 = c011 + (c111 - c011) * ux;
    const float y0 = x00 + (x10 - x00) * uy;
    const float y1 = x01 + (x11 - x01) * uy;
    return y0 + (y1 - y0) * uz;
}

std::array<float, 3> normalizeVec3(std::array<float, 3> v) noexcept {
    const float lenSq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (lenSq <= 1.0e-12f) {
        return {0.0f, 1.0f, 0.0f};
    }
    const float invLen = 1.0f / std::sqrt(lenSq);
    return {v[0] * invLen, v[1] * invLen, v[2] * invLen};
}

DirtClodMeshData generateSingleClodVariant(std::uint32_t variantIdx, std::uint32_t baseSeed) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<std::array<float, 3>> positions = {
        normalizeVec3({-1.0f,  t,  0.0f}),
        normalizeVec3({ 1.0f,  t,  0.0f}),
        normalizeVec3({-1.0f, -t,  0.0f}),
        normalizeVec3({ 1.0f, -t,  0.0f}),
        normalizeVec3({ 0.0f, -1.0f,  t}),
        normalizeVec3({ 0.0f,  1.0f,  t}),
        normalizeVec3({ 0.0f, -1.0f, -t}),
        normalizeVec3({ 0.0f,  1.0f, -t}),
        normalizeVec3({ t,  0.0f, -1.0f}),
        normalizeVec3({ t,  0.0f,  1.0f}),
        normalizeVec3({-t,  0.0f, -1.0f}),
        normalizeVec3({-t,  0.0f,  1.0f})
    };

    std::vector<std::array<std::uint32_t, 3>> tris = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
        {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
        {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
    };

    // Subdivide twice (162 vertices, 320 triangles) for detailed irregular mounds
    for (int sub = 0; sub < 2; ++sub) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> midpointCache;
        auto getMidpoint = [&](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
            const std::pair<std::uint32_t, std::uint32_t> key{std::min(a, b), std::max(a, b)};
            const auto it = midpointCache.find(key);
            if (it != midpointCache.end()) {
                return it->second;
            }
            const auto& pa = positions[a];
            const auto& pb = positions[b];
            const auto mid = normalizeVec3({
                (pa[0] + pb[0]) * 0.5f,
                (pa[1] + pb[1]) * 0.5f,
                (pa[2] + pb[2]) * 0.5f
            });
            const auto idx = static_cast<std::uint32_t>(positions.size());
            positions.push_back(mid);
            midpointCache.emplace(key, idx);
            return idx;
        };

        std::vector<std::array<std::uint32_t, 3>> subTris;
        subTris.reserve(tris.size() * 4);
        for (const auto& tri : tris) {
            const std::uint32_t ab = getMidpoint(tri[0], tri[1]);
            const std::uint32_t bc = getMidpoint(tri[1], tri[2]);
            const std::uint32_t ca = getMidpoint(tri[2], tri[0]);
            subTris.push_back({tri[0], ab, ca});
            subTris.push_back({tri[1], bc, ab});
            subTris.push_back({tri[2], ca, bc});
            subTris.push_back({ab, bc, ca});
        }
        tris = std::move(subTris);
    }

    const std::uint32_t vSeed = baseSeed + variantIdx * 7919u + 17u;
    const float peakOffX = (variantIdx == 0u) ? 0.22f : ((variantIdx == 1u) ? -0.28f : ((variantIdx == 2u) ? 0.18f : -0.20f));
    const float peakOffZ = (variantIdx == 0u) ? -0.18f : ((variantIdx == 1u) ? 0.20f : ((variantIdx == 2u) ? 0.26f : -0.24f));

    // Secondary fused sub-peaks for multi-lobe clods/mounds
    const std::array<std::array<float, 3>, 2> subPeaks = [&]() -> std::array<std::array<float, 3>, 2> {
        if (variantIdx == 1u) {
            return {{{0.48f, 0.55f, -0.30f}, {-0.35f, 0.40f, -0.45f}}};
        }
        if (variantIdx == 2u) {
            return {{{-0.52f, 0.50f, 0.22f}, {0.32f, 0.45f, 0.48f}}};
        }
        if (variantIdx == 3u) {
            return {{{0.40f, 0.58f, 0.35f}, {-0.45f, 0.48f, 0.28f}}};
        }
        return {{{-0.42f, 0.42f, 0.38f}, {0.38f, 0.35f, -0.40f}}};
    }();

    for (auto& p : positions) {
        const float origX = p[0];
        const float origY = p[1];
        const float origZ = p[2];

        // Multi-octave 3D noise (+/- 35-45% amplitude)
        const float n1 = valueNoise3D(origX * 1.9f, origY * 1.9f, origZ * 1.9f, vSeed);
        const float n2 = valueNoise3D(origX * 3.8f + 4.1f, origY * 3.8f - 2.3f, origZ * 3.8f + 1.7f, vSeed + 101u);
        const float n3 = valueNoise3D(origX * 7.2f - 1.9f, origY * 7.2f + 5.3f, origZ * 7.2f - 3.1f, vSeed + 313u);
        const float fbm = n1 * 0.55f + n2 * 0.30f + n3 * 0.15f;
        const float ridge = 1.0f - std::abs(2.0f * n2 - 1.0f);
        const float disp = 1.0f + (fbm - 0.5f) * 0.80f + (ridge - 0.5f) * 0.28f;

        if (origY < 0.0f) {
            // Flatten bottom hemisphere and widen irregular skirt/footing
            const float azim = std::atan2(origZ, origX);
            const float footNoise = valueNoise3D(std::cos(azim) * 2.2f, 0.0f, std::sin(azim) * 2.2f, vSeed + 503u);
            const float footSpread = 1.15f + 0.20f * footNoise;
            p[0] = origX * footSpread * disp;
            p[2] = origZ * footSpread * disp;
            p[1] = origY * 0.30f * (0.85f + 0.25f * n1);
        } else {
            // Asymmetric upper mound with off-center peak + fused smaller peaks
            const float upWeight = std::clamp(origY, 0.0f, 1.0f);
            float lobeBoost = 0.0f;
            for (const auto& sp : subPeaks) {
                const float dx = origX - sp[0];
                const float dy = origY - sp[1];
                const float dz = origZ - sp[2];
                const float dSq = dx * dx + dy * dy + dz * dz;
                lobeBoost += 0.34f * std::exp(-dSq * 4.2f);
            }
            const float r = disp + lobeBoost;
            p[0] = (origX + peakOffX * upWeight) * r;
            p[2] = (origZ + peakOffZ * upWeight) * r;
            p[1] = origY * r;
        }
    }

    // Semi-faceted normals: compute per-triangle face normals, then smooth-average only
    // adjacent faces within 35 degrees (cos(35 deg) ~= 0.81915) so clumps catch crisp light & shadow.
    constexpr float kCreaseCos = 0.819152f;
    std::vector<std::array<float, 3>> faceNormals(tris.size());
    std::vector<std::vector<std::size_t>> vertFaces(positions.size());
    for (std::size_t ti = 0; ti < tris.size(); ++ti) {
        const auto& tri = tris[ti];
        const auto& p0 = positions[tri[0]];
        const auto& p1 = positions[tri[1]];
        const auto& p2 = positions[tri[2]];
        const std::array<float, 3> e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const std::array<float, 3> e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        faceNormals[ti] = normalizeVec3({
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0]
        });
        vertFaces[tri[0]].push_back(ti);
        vertFaces[tri[1]].push_back(ti);
        vertFaces[tri[2]].push_back(ti);
    }

    DirtClodMeshData out;
    out.vertices.reserve(tris.size() * 3);
    out.indices.reserve(tris.size() * 3);
    for (std::size_t ti = 0; ti < tris.size(); ++ti) {
        const auto& tri = tris[ti];
        const auto& fn = faceNormals[ti];
        for (int corner = 0; corner < 3; ++corner) {
            const std::uint32_t vi = tri[static_cast<std::size_t>(corner)];
            std::array<float, 3> accum = fn;
            for (std::size_t adjTi : vertFaces[vi]) {
                if (adjTi == ti) continue;
                const auto& adjFn = faceNormals[adjTi];
                const float d = fn[0] * adjFn[0] + fn[1] * adjFn[1] + fn[2] * adjFn[2];
                if (d >= kCreaseCos) {
                    accum[0] += adjFn[0];
                    accum[1] += adjFn[1];
                    accum[2] += adjFn[2];
                }
            }
            const auto n = normalizeVec3(accum);
            offroad::assets::AssetVertex v{};
            v.position[0] = positions[vi][0];
            v.position[1] = positions[vi][1];
            v.position[2] = positions[vi][2];
            v.normal[0] = n[0];
            v.normal[1] = n[1];
            v.normal[2] = n[2];
            v.tangent[0] = 1.0f;
            v.tangent[1] = 0.0f;
            v.tangent[2] = 0.0f;
            v.tangent[3] = 1.0f;
            v.color0[0] = 1.0f;
            v.color0[1] = 1.0f;
            v.color0[2] = 1.0f;
            v.color0[3] = 1.0f;
            out.indices.push_back(static_cast<std::uint32_t>(out.vertices.size()));
            out.vertices.push_back(v);
        }
    }
    return out;
}

} // namespace

std::array<DirtClodMeshData, 4> buildProceduralDirtClodMeshes(std::uint32_t seed) {
    return {
        generateSingleClodVariant(0u, seed),
        generateSingleClodVariant(1u, seed),
        generateSingleClodVariant(2u, seed),
        generateSingleClodVariant(3u, seed)
    };
}

DirtClodSystem::DirtClodSystem(DirtClodConfig config) noexcept
    : config_(config),
      prng_state_(config.seed != 0u ? config.seed : 0x434C4F44u) {
    last_shatter_events_.reserve(16);
}

void DirtClodSystem::populate(const TerrainData& terrain, std::array<float, 2> avoidSpawnXZ) {
    clods_.clear();
    reset();
    if (!terrain.isValid() || config_.clod_count == 0) {
        return;
    }

    clods_.reserve(config_.clod_count);
    std::uint32_t placeRng = config_.seed ^ 0x9E3779B9u;
    if (placeRng == 0u) {
        placeRng = 0x9E3779B9u;
    }

    const float minWorldX = terrain.config.origin_x + 2.0f;
    const float maxWorldX = terrain.config.origin_x + static_cast<float>(terrain.config.sample_count_x - 1u) * terrain.config.cell_size - 2.0f;
    const float minWorldZ = terrain.config.origin_z + 2.0f;
    const float maxWorldZ = terrain.config.origin_z + static_cast<float>(terrain.config.sample_count_z - 1u) * terrain.config.cell_size - 2.0f;

    const float loX = std::max(minWorldX, -config_.placement_half_extent_m);
    const float hiX = std::min(maxWorldX, config_.placement_half_extent_m);
    const float loZ = std::max(minWorldZ, -config_.placement_half_extent_m);
    const float hiZ = std::min(maxWorldZ, config_.placement_half_extent_m);
    if (loX >= hiX || loZ >= hiZ) {
        return;
    }

    const bool hasLagoon = terrain.config.lagoon.enabled;
    const float waterLevel = terrain.config.lagoon.water_level_y;
    const float spawnClearSq = config_.spawn_clearance_m * config_.spawn_clearance_m;
    const float minSpacingSq = 0.65f * 0.65f;

    const std::size_t maxAttempts = config_.clod_count * 16;
    for (std::size_t attempt = 0; attempt < maxAttempts && clods_.size() < config_.clod_count; ++attempt) {
        const float x = nextRange(placeRng, loX, hiX);
        const float z = nextRange(placeRng, loZ, hiZ);

        const float dxSpawn = x - avoidSpawnXZ[0];
        const float dzSpawn = z - avoidSpawnXZ[1];
        if (dxSpawn * dxSpawn + dzSpawn * dzSpawn < spawnClearSq) {
            continue;
        }

        const float h = terrain.sampleHeight(x, z);
        if (hasLagoon && h <= waterLevel + config_.water_clearance_m) {
            continue;
        }
        if (evaluateSandFactor(x, z, terrain.config.sand_zone) > 0.25f) {
            continue;
        }

        bool tooClose = false;
        for (const auto& existing : clods_) {
            const float dx = existing.pos[0] - x;
            const float dz = existing.pos[2] - z;
            if (dx * dx + dz * dz < minSpacingSq) {
                tooClose = true;
                break;
            }
        }
        if (tooClose) {
            continue;
        }

        DirtClod clod{};
        const float radius = nextRange(placeRng, config_.min_radius_m, config_.max_radius_m);
        clod.radius_m = radius;
        // Embed flattened base slightly below terrain surface so skirt grows seamlessly from ground
        clod.pos = {x, h - radius * 0.05f, z};
        clod.scale = {
            radius * nextRange(placeRng, 0.75f, 1.55f),
            radius * nextRange(placeRng, 0.45f, 0.95f),
            radius * nextRange(placeRng, 0.75f, 1.55f)
        };
        const float eps = 0.25f;
        const float hx0 = terrain.sampleHeight(x - eps, z);
        const float hx1 = terrain.sampleHeight(x + eps, z);
        const float hz0 = terrain.sampleHeight(x, z - eps);
        const float hz1 = terrain.sampleHeight(x, z + eps);
        clod.up_normal = normalizeVec3({hx0 - hx1, 2.0f * eps, hz0 - hz1});
        clod.rotation_rad = {
            0.0f,
            nextRange(placeRng, 0.0f, 2.0f * kPi),
            0.0f
        };
        clod.mesh_variant = static_cast<std::uint8_t>(nextU32(placeRng) % kMeshVariantCount);

        // Color & roughness based on moisture proximity and seed
        const float moisture = hasLagoon
            ? std::clamp(1.0f - (h - (waterLevel + config_.water_clearance_m)) / 1.4f, 0.0f, 1.0f)
            : 0.15f;
        const float tint = nextFloat01(placeRng);
        // Damp loam near shores -> lighter dried clay / sandy loam on dry ground
        const float dryR = 0.19f + 0.09f * tint;
        const float dryG = 0.14f + 0.07f * tint;
        const float dryB = 0.09f + 0.05f * tint;
        const float wetR = 0.10f + 0.03f * tint;
        const float wetG = 0.075f + 0.025f * tint;
        const float wetB = 0.050f + 0.020f * tint;
        clod.color = {
            dryR + (wetR - dryR) * moisture,
            dryG + (wetG - dryG) * moisture,
            dryB + (wetB - dryB) * moisture
        };
        clod.roughness = std::clamp(0.95f - 0.06f * moisture - 0.02f * tint, 0.88f, 0.96f);
        clod.shattered = false;
        clods_.push_back(clod);
    }
}

void DirtClodSystem::reset() noexcept {
    for (auto& clod : clods_) {
        clod.shattered = false;
    }
    for (auto& frag : fragments_) {
        frag.active = false;
    }
    last_shatter_events_.clear();
    wheel_emit_accum_.fill(0.0f);
    active_fragment_count_ = 0;
    prng_state_ = (config_.seed != 0u) ? config_.seed : 0x434C4F44u;
}

void DirtClodSystem::update(const DirtClodUpdateInput& input, float deltaSeconds) noexcept {
    last_shatter_events_.clear();
    if (!input.valid || input.paused) {
        return;
    }
    const float dt = std::clamp(deltaSeconds, 0.0f, config_.max_delta_seconds);
    if (dt <= 0.0f) {
        return;
    }

    // 1. Check wheel collisions against intact clods
    const float hitRadiusSq = config_.wheel_hit_radius_m * config_.wheel_hit_radius_m;
    for (auto& clod : clods_) {
        if (clod.shattered) {
            continue;
        }
        for (std::size_t w = 0; w < 4; ++w) {
            const auto& wheel = input.wheels[w];
            if (!wheel.has_contact || (wheel.frozen_in_ice && std::abs(wheel.angular_velocity_rad_s) < 1.0e-2f)) {
                continue;
            }
            const float dx = clod.pos[0] - wheel.world_pos[0];
            const float dz = clod.pos[2] - wheel.world_pos[2];
            const float dy = std::abs(clod.pos[1] - wheel.world_pos[1]);
            if (dx * dx + dz * dz <= hitRadiusSq && dy <= 0.65f) {
                shatterClod(clod, w, wheel);
                break;
            }
        }
    }

    // 1b. Emit surface-driven debris from spinning wheels
    for (std::size_t w = 0; w < 4; ++w) {
        emitSurfaceDebris(w, input.wheels[w], dt);
    }

    // 2. Step ballistic fragments
    std::size_t activeNow = 0;
    for (auto& frag : fragments_) {
        if (!frag.active) {
            continue;
        }
        frag.age_sec += dt;
        if (frag.age_sec >= frag.max_lifetime_sec) {
            frag.active = false;
            continue;
        }

        const float dragFactor = std::max(0.0f, 1.0f - frag.air_drag * dt);
        frag.vel[1] -= config_.gravity_mps2 * dt;
        frag.vel[0] *= dragFactor;
        frag.vel[2] *= dragFactor;

        frag.pos[0] += frag.vel[0] * dt;
        frag.pos[1] += frag.vel[1] * dt;
        frag.pos[2] += frag.vel[2] * dt;

        frag.rotation_rad[0] += frag.angular_vel_rad_s[0] * dt;
        frag.rotation_rad[1] += frag.angular_vel_rad_s[1] * dt;
        frag.rotation_rad[2] += frag.angular_vel_rad_s[2] * dt;

        // Vehicle OBB collision: push fragment out along minimum penetration axis and bounce
        if (input.vehicle_obb.valid) {
            const auto& obb = input.vehicle_obb;
            const float fragRadius = std::max({frag.base_scale[0], frag.base_scale[1], frag.base_scale[2]}) *
                frag.current_scale_factor * 0.65f;
            const float dx = frag.pos[0] - obb.center[0];
            const float dy = frag.pos[1] - obb.center[1];
            const float dz = frag.pos[2] - obb.center[2];
            const float lx = dx * obb.axis_x[0] + dy * obb.axis_x[1] + dz * obb.axis_x[2];
            const float ly = dx * obb.axis_y[0] + dy * obb.axis_y[1] + dz * obb.axis_y[2];
            const float lz = dx * obb.axis_z[0] + dy * obb.axis_z[1] + dz * obb.axis_z[2];
            const float ex = obb.half_extents[0] + fragRadius;
            const float ey = obb.half_extents[1] + fragRadius;
            const float ez = obb.half_extents[2] + fragRadius;
            if (std::abs(lx) < ex && std::abs(ly) < ey && std::abs(lz) < ez) {
                const float px = ex - std::abs(lx);
                const float py = ey - std::abs(ly);
                const float pz = ez - std::abs(lz);
                std::array<float, 3> nLocal{0.0f, 0.0f, 0.0f};
                float minPen = px;
                if (px <= py && px <= pz) {
                    nLocal[0] = (lx >= 0.0f) ? 1.0f : -1.0f;
                    minPen = px;
                } else if (py <= pz) {
                    nLocal[1] = (ly >= 0.0f) ? 1.0f : -1.0f;
                    minPen = py;
                } else {
                    nLocal[2] = (lz >= 0.0f) ? 1.0f : -1.0f;
                    minPen = pz;
                }
                const std::array<float, 3> nWorld{
                    obb.axis_x[0] * nLocal[0] + obb.axis_y[0] * nLocal[1] + obb.axis_z[0] * nLocal[2],
                    obb.axis_x[1] * nLocal[0] + obb.axis_y[1] * nLocal[1] + obb.axis_z[1] * nLocal[2],
                    obb.axis_x[2] * nLocal[0] + obb.axis_y[2] * nLocal[1] + obb.axis_z[2] * nLocal[2]
                };
                const float pushDist = minPen + 1.0e-3f;
                frag.pos[0] += nWorld[0] * pushDist;
                frag.pos[1] += nWorld[1] * pushDist;
                frag.pos[2] += nWorld[2] * pushDist;

                const float rvx = frag.vel[0] - obb.linear_velocity[0];
                const float rvy = frag.vel[1] - obb.linear_velocity[1];
                const float rvz = frag.vel[2] - obb.linear_velocity[2];
                const float vn = rvx * nWorld[0] + rvy * nWorld[1] + rvz * nWorld[2];
                if (vn < 0.0f) {
                    const float vtx = rvx - nWorld[0] * vn;
                    const float vty = rvy - nWorld[1] * vn;
                    const float vtz = rvz - nWorld[2] * vn;
                    const float bounceScale = frag.bounce;
                    constexpr float kTanDamp = 0.72f;
                    frag.vel[0] = obb.linear_velocity[0] + vtx * kTanDamp - nWorld[0] * vn * bounceScale;
                    frag.vel[1] = obb.linear_velocity[1] + vty * kTanDamp - nWorld[1] * vn * bounceScale;
                    frag.vel[2] = obb.linear_velocity[2] + vtz * kTanDamp - nWorld[2] * vn * bounceScale;
                    frag.angular_vel_rad_s[0] *= 0.7f;
                    frag.angular_vel_rad_s[1] *= 0.7f;
                    frag.angular_vel_rad_s[2] *= 0.7f;
                }
            }
        }

        if (input.terrain != nullptr && input.terrain->isValid()) {
            const float groundY = input.terrain->sampleHeight(frag.pos[0], frag.pos[2]) + frag.base_scale[1] * 0.65f;
            if (frag.pos[1] <= groundY) {
                frag.pos[1] = groundY;
                if (frag.vel[1] < -0.5f) {
                    frag.vel[1] = -frag.vel[1] * frag.bounce;
                    frag.vel[0] *= 0.62f;
                    frag.vel[2] *= 0.62f;
                    frag.angular_vel_rad_s[0] *= 0.6f;
                    frag.angular_vel_rad_s[1] *= 0.6f;
                    frag.angular_vel_rad_s[2] *= 0.6f;
                } else {
                    frag.vel[1] = 0.0f;
                    const float rollDecay = std::max(0.0f, 1.0f - 5.0f * dt);
                    frag.vel[0] *= rollDecay;
                    frag.vel[2] *= rollDecay;
                    frag.angular_vel_rad_s[0] *= rollDecay;
                    frag.angular_vel_rad_s[1] *= rollDecay;
                    frag.angular_vel_rad_s[2] *= rollDecay;
                }
            }
        }

        const float remaining = frag.max_lifetime_sec - frag.age_sec;
        frag.current_scale_factor = (remaining < config_.fragment_shrink_sec)
            ? std::clamp(remaining / config_.fragment_shrink_sec, 0.0f, 1.0f)
            : 1.0f;
        ++activeNow;
    }
    active_fragment_count_ = activeNow;
}

void DirtClodSystem::shatterClod(
    DirtClod& clod,
    std::size_t wheelIndex,
    const DirtClodWheelInput& wheel
) noexcept {
    clod.shattered = true;
    if (last_shatter_events_.size() < 16) {
        last_shatter_events_.push_back(DirtClodShatterEvent{
            wheelIndex,
            clod.radius_m,
            clod.pos
        });
    }

    const std::size_t fragCount = 14u + (nextU32(prng_state_) % 11u); // 14..24 fragments
    for (std::size_t i = 0; i < fragCount; ++i) {
        spawnFragmentFromSurface(
            clod.pos,
            clod.radius_m * 0.75f,
            wheel,
            0.02f,
            0.06f,
            &clod.color,
            false
        );
    }
}

void DirtClodSystem::emitSurfaceDebris(
    std::size_t wheelIndex,
    const DirtClodWheelInput& wheel,
    float dt
) noexcept {
    if (wheelIndex >= 4 || !wheel.has_contact || wheel.frozen_in_ice) {
        if (wheelIndex < 4) {
            wheel_emit_accum_[wheelIndex] = 0.0f;
        }
        return;
    }
    const float angSpeed = std::abs(wheel.angular_velocity_rad_s);
    const float rateScale = std::max(0.0f, wheel.surface.spawn_rate_scale);
    if (angSpeed < 1.5f || rateScale <= 0.01f) {
        wheel_emit_accum_[wheelIndex] = 0.0f;
        return;
    }

    const float spinSpeed = angSpeed * 0.39f;
    const float horizSpeed = std::hypot(wheel.wheel_velocity_mps[0], wheel.wheel_velocity_mps[2]);
    const float slipActivity = std::max(0.0f, spinSpeed - horizSpeed * 0.85f) + 0.35f * spinSpeed;
    if (slipActivity <= 1.2f) {
        return;
    }

    wheel_emit_accum_[wheelIndex] += std::min(slipActivity * 3.5f, 24.0f) * rateScale * dt;
    while (wheel_emit_accum_[wheelIndex] >= 1.0f) {
        wheel_emit_accum_[wheelIndex] -= 1.0f;
        spawnFragmentFromSurface(
            wheel.world_pos,
            0.16f,
            wheel,
            0.018f,
            0.045f,
            nullptr,
            true
        );
    }
}

void DirtClodSystem::spawnFragmentFromSurface(
    const std::array<float, 3>& originPos,
    float scatterRadius,
    const DirtClodWheelInput& wheel,
    float baseScaleMin,
    float baseScaleMax,
    const std::array<float, 3>* overrideBaseColor,
    bool directionalTireEject
) noexcept {
    const auto fwd = normalizeVec3({wheel.longitudinal_world[0], 0.0f, wheel.longitudinal_world[2]});
    const float spinSign = (wheel.angular_velocity_rad_s >= 0.0f) ? 1.0f : -1.0f;
    const std::array<float, 3> ejectDir{-fwd[0] * spinSign, 0.0f, -fwd[2] * spinSign};
    const std::array<float, 3> latDir{fwd[2], 0.0f, -fwd[0]};

    constexpr float kWheelRadiusM = 0.39f;
    const float groundFwdVel = wheel.wheel_velocity_mps[0] * fwd[0] + wheel.wheel_velocity_mps[2] * fwd[2];
    const float tireRimVel = wheel.angular_velocity_rad_s * kWheelRadiusM;
    const float slipVel = tireRimVel - groundFwdVel;
    const float rawLaunchSpeed = std::max(std::abs(slipVel), 0.35f * std::abs(tireRimVel)) + 0.12f * std::abs(groundFwdVel);
    const float launchSpeed = std::clamp(rawLaunchSpeed * nextRange(prng_state_, 0.78f, 1.18f), 1.4f, 11.5f);

    const std::size_t slot = acquireFragmentSlot();
    auto& frag = fragments_[slot];
    frag.active = true;
    frag.age_sec = 0.0f;
    frag.max_lifetime_sec = nextRange(prng_state_, config_.min_fragment_lifetime_sec, config_.max_fragment_lifetime_sec);
    frag.current_scale_factor = 1.0f;
    frag.mesh_variant = static_cast<std::uint8_t>(nextU32(prng_state_) % kMeshVariantCount);

    const auto& srcColor = (overrideBaseColor != nullptr) ? *overrideBaseColor : wheel.surface.base_color;
    const float jitter = std::max(0.0f, wheel.surface.color_jitter);
    const float lumScale = 1.0f + ((jitter > 0.0f) ? nextRange(prng_state_, -jitter, jitter) : 0.0f);
    frag.color = {
        std::clamp(srcColor[0] * lumScale, 0.0f, 1.0f),
        std::clamp(srcColor[1] * lumScale, 0.0f, 1.0f),
        std::clamp(srcColor[2] * lumScale, 0.0f, 1.0f)
    };
    frag.roughness = std::clamp(wheel.surface.roughness, 0.05f, 1.0f);
    frag.air_drag = std::max(0.0f, wheel.surface.air_drag);
    frag.bounce = std::clamp(wheel.surface.bounce, 0.0f, 0.95f);

    const float sizeScale = std::clamp(wheel.surface.size_scale, 0.15f, 3.0f);
    const float flattenY = std::clamp(wheel.surface.flatten_y, 0.10f, 2.0f);
    const float sz = nextRange(prng_state_, baseScaleMin, baseScaleMax) * sizeScale;
    frag.base_scale = {
        sz * nextRange(prng_state_, 0.75f, 1.35f),
        sz * nextRange(prng_state_, 0.65f, 1.25f) * flattenY,
        sz * nextRange(prng_state_, 0.75f, 1.35f)
    };

    if (directionalTireEject) {
        const float rearOff = nextRange(prng_state_, 0.10f, 0.24f);
        const float latOff = nextRange(prng_state_, -0.09f, 0.09f);
        frag.pos = {
            originPos[0] + ejectDir[0] * rearOff + latDir[0] * latOff,
            originPos[1] + nextRange(prng_state_, 0.02f, 0.07f),
            originPos[2] + ejectDir[2] * rearOff + latDir[2] * latOff
        };
    } else {
        const float offAngle = nextRange(prng_state_, 0.0f, 2.0f * kPi);
        const float offR = scatterRadius * nextRange(prng_state_, 0.05f, 1.0f);
        frag.pos = {
            originPos[0] + std::cos(offAngle) * offR,
            originPos[1] + nextRange(prng_state_, 0.02f, 0.10f),
            originPos[2] + std::sin(offAngle) * offR
        };
    }

    const float maxConeRad = directionalTireEject ? 0.20f : 0.42f; // ~11.5 deg narrow rooster-tail cone
    const float yawJitterRad = nextRange(prng_state_, -maxConeRad, maxConeRad);
    const float cosYaw = std::cos(yawJitterRad);
    const float sinYaw = std::sin(yawJitterRad);
    const auto horizDir = normalizeVec3({
        ejectDir[0] * cosYaw + latDir[0] * sinYaw,
        0.0f,
        ejectDir[2] * cosYaw + latDir[2] * sinYaw
    });
    const float pitchRad = nextRange(prng_state_, 0.21f, 0.56f); // 12..32 deg upward loft
    const float horizSpeed = launchSpeed * std::cos(pitchRad);
    const float upSpeed = launchSpeed * std::sin(pitchRad);

    const float velCarry = directionalTireEject ? 0.10f : 0.20f;
    frag.vel = {
        horizDir[0] * horizSpeed + wheel.wheel_velocity_mps[0] * velCarry,
        upSpeed,
        horizDir[2] * horizSpeed + wheel.wheel_velocity_mps[2] * velCarry
    };

    frag.rotation_rad = {
        nextRange(prng_state_, 0.0f, 2.0f * kPi),
        nextRange(prng_state_, 0.0f, 2.0f * kPi),
        nextRange(prng_state_, 0.0f, 2.0f * kPi)
    };
    const float spinRate = std::clamp(launchSpeed * 1.8f, 2.0f, 18.0f);
    frag.angular_vel_rad_s = {
        nextRange(prng_state_, -spinRate, spinRate),
        nextRange(prng_state_, -spinRate, spinRate),
        nextRange(prng_state_, -spinRate, spinRate)
    };
}

std::size_t DirtClodSystem::acquireFragmentSlot() noexcept {
    std::size_t oldestIdx = 0;
    float maxAge = -1.0f;
    for (std::size_t i = 0; i < kMaxFragments; ++i) {
        if (!fragments_[i].active) {
            return i;
        }
        if (fragments_[i].age_sec > maxAge) {
            maxAge = fragments_[i].age_sec;
            oldestIdx = i;
        }
    }
    return oldestIdx;
}

const std::vector<DirtClod>& DirtClodSystem::clods() const noexcept {
    return clods_;
}

std::size_t DirtClodSystem::intactClodCount() const noexcept {
    std::size_t count = 0;
    for (const auto& c : clods_) {
        if (!c.shattered) {
            ++count;
        }
    }
    return count;
}

const std::array<DirtClodFragment, DirtClodSystem::kMaxFragments>& DirtClodSystem::fragments() const noexcept {
    return fragments_;
}

std::size_t DirtClodSystem::activeFragmentCount() const noexcept {
    return active_fragment_count_;
}

const std::vector<DirtClodShatterEvent>& DirtClodSystem::lastShatterEvents() const noexcept {
    return last_shatter_events_;
}

const DirtClodConfig& DirtClodSystem::config() const noexcept {
    return config_;
}

} // namespace offroad::world
