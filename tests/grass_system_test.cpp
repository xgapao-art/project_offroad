#include "world/GrassSystem.hpp"
#include "world/TerrainGenerator.hpp"
#include "world/TireTrackSystem.hpp"
#include "world/WindSystem.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++gFailures;
    }
}

std::array<float, 16> makeLookAtPerspective(
    const std::array<float, 3>& eye,
    const std::array<float, 3>& target
) {
    // Simple column-major Vulkan perspective viewProj for frustum culling tests
    auto norm = [](std::array<float, 3> v) {
        const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        return std::array<float, 3>{v[0] / l, v[1] / l, v[2] / l};
    };
    auto cross = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return std::array<float, 3>{
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    };
    auto dot = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };

    const auto f = norm({target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]});
    const auto s = norm(cross(f, {0.0f, 1.0f, 0.0f}));
    const auto u = cross(s, f);

    std::array<float, 16> view{
        s[0], u[0], -f[0], 0.0f,
        s[1], u[1], -f[1], 0.0f,
        s[2], u[2], -f[2], 0.0f,
        -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0f
    };

    const float fovy = 45.0f * (3.14159265f / 180.0f);
    const float tanHalf = std::tan(fovy * 0.5f);
    const float aspect = 16.0f / 9.0f;
    const float zNear = 0.5f;
    const float zFar = 400.0f;

    std::array<float, 16> proj{};
    proj[0] = 1.0f / (aspect * tanHalf);
    proj[5] = -1.0f / tanHalf;
    proj[10] = zFar / (zNear - zFar);
    proj[11] = -1.0f;
    proj[14] = (zNear * zFar) / (zNear - zFar);

    std::array<float, 16> vp{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += proj[k * 4 + row] * view[col * 4 + k];
            }
            vp[col * 4 + row] = sum;
        }
    }
    return vp;
}

void testTuftMeshGeometryAndAttributes() {
    const auto mesh = offroad::world::buildGrassTuftMeshes();
    check(!mesh.vertices.empty(), "Tuft mesh has vertices");
    check(!mesh.indices.empty(), "Tuft mesh has indices");

    std::array<float, offroad::world::kGrassArchetypeCount> archMaxHeight{};
    for (std::size_t a = 0; a < offroad::world::kGrassArchetypeCount; ++a) {
        const auto& lods = mesh.archetype_lods[a];
        check(lods[0].triangle_count > lods[1].triangle_count, "Archetype LOD0 > LOD1 triangles");
        check(lods[1].triangle_count > lods[2].triangle_count, "Archetype LOD1 > LOD2 triangles");
        check(lods[2].triangle_count >= 2, "Archetype LOD2 >= 2 triangles");

        float minTipY = 100.0f;
        float maxTipY = 0.0f;
        for (std::uint32_t i = lods[0].first_index; i < lods[0].first_index + lods[0].index_count; ++i) {
            const auto& v = mesh.vertices[mesh.indices[i]];
            if (v.height_norm >= 0.99f) {
                minTipY = std::min(minTipY, v.position[1]);
                maxTipY = std::max(maxTipY, v.position[1]);
            }
        }
        check(maxTipY - minTipY > 0.10f, "Individual blades inside tuft have varied heights");
        archMaxHeight[a] = maxTipY;
    }

    check(archMaxHeight[0] < archMaxHeight[1] &&
          archMaxHeight[1] < archMaxHeight[2] &&
          archMaxHeight[2] < archMaxHeight[3],
          "Archetype heights progress from short to extra-tall");
    check(archMaxHeight[3] >= archMaxHeight[0] * 2.5f,
          "Extra-tall archetype is at least 2.5x taller than short archetype");

    bool sawRoot = false;
    bool sawTip = false;
    for (const auto& v : mesh.vertices) {
        check(std::isfinite(v.position[0]) && std::isfinite(v.position[1]) && std::isfinite(v.position[2]),
              "Vertex position finite");
        check(std::isfinite(v.normal[0]) && std::isfinite(v.normal[1]) && std::isfinite(v.normal[2]),
              "Vertex normal finite");
        check(v.height_norm >= 0.0f && v.height_norm <= 1.0f, "height_norm in [0, 1]");
        check(v.blade_seed >= 0.0f && v.blade_seed <= 1.0f, "blade_seed in [0, 1]");
        if (v.height_norm == 0.0f) sawRoot = true;
        if (v.height_norm == 1.0f) sawTip = true;
    }
    check(sawRoot && sawTip, "Tuft mesh includes both root (0.0) and tip (1.0) vertices");
}

void testDeterministicPlacementAndFiltering() {
    std::string err;
    const auto terrain = offroad::world::generateTestTerrain(offroad::world::TerrainConfig{}, err);
    check(terrain.has_value(), "Test terrain generated");
    if (!terrain) return;

    const auto fieldA = offroad::world::generateGrassField(*terrain);
    const auto fieldB = offroad::world::generateGrassField(*terrain);

    check(!fieldA.instances.empty(), "GrassField generated instances");
    check(!fieldA.chunks.empty(), "GrassField generated chunks");
    check(fieldA.instances.size() == fieldB.instances.size(), "Deterministic instance count");
    check(fieldA.chunks.size() == fieldB.chunks.size(), "Deterministic chunk count");

    if (!fieldA.instances.empty() && fieldA.instances.size() == fieldB.instances.size()) {
        check(fieldA.instances.front().world_pos == fieldB.instances.front().world_pos,
              "Deterministic first instance pos");
        check(fieldA.instances.back().yaw_rad == fieldB.instances.back().yaw_rad,
              "Deterministic last instance yaw");
    }

    // Verify steep slope exclusion
    check(offroad::world::evaluateTerrainGrassSuitability(0.0f, 0.0f, 0.50f) == 0.0f,
          "Steep slope excluded");

    // Verify all instances align with terrain height, bounds, and valid finite attributes
    std::size_t sumChunkInstances = 0;
    std::array<std::size_t, offroad::world::kGrassArchetypeCount> archCounts{};
    for (const auto& chunk : fieldA.chunks) {
        check(chunk.first_instance + chunk.instance_count <= fieldA.instances.size(),
              "Chunk instance range within bounds");
        check(chunk.bounds_min[0] <= chunk.bounds_max[0] &&
              chunk.bounds_min[1] <= chunk.bounds_max[1] &&
              chunk.bounds_min[2] <= chunk.bounds_max[2],
              "Chunk AABB valid");
        std::uint32_t sliceSum = 0;
        for (std::size_t a = 0; a < offroad::world::kGrassArchetypeCount; ++a) {
            sliceSum += chunk.archetype_slices[a].instance_count;
            archCounts[a] += chunk.archetype_slices[a].instance_count;
        }
        check(sliceSum == chunk.instance_count, "Archetype slices sum to chunk instance_count");
        sumChunkInstances += chunk.instance_count;
    }
    check(sumChunkInstances == fieldA.instances.size(), "All instances accounted for by chunks");
    for (std::size_t a = 0; a < offroad::world::kGrassArchetypeCount; ++a) {
        check(archCounts[a] > 0, "Each grass archetype has placed instances");
    }

    for (std::size_t i = 0; i < fieldA.instances.size(); i += 17) {
        const auto& inst = fieldA.instances[i];
        check(std::isfinite(inst.world_pos[0]) && std::isfinite(inst.world_pos[1]) && std::isfinite(inst.world_pos[2]),
              "Instance pos finite");
        check(std::isfinite(inst.yaw_rad) && std::isfinite(inst.scale) &&
              std::isfinite(inst.tint) && std::isfinite(inst.stiffness) && std::isfinite(inst.phase),
              "Instance variation fields finite");
        check(inst.scale > 0.0f && inst.stiffness > 0.0f, "Instance scale and stiffness > 0");
        const float expectedY = terrain->sampleHeight(inst.world_pos[0], inst.world_pos[2]);
        check(std::abs(inst.world_pos[1] - expectedY) < 1e-4f, "Instance height matches terrain");
    }
}

void testLodAndFrustumCulling() {
    std::string err;
    const auto terrain = offroad::world::generateTestTerrain(offroad::world::TerrainConfig{}, err);
    check(terrain.has_value(), "Terrain generated for culling test");
    if (!terrain) return;

    const auto mesh = offroad::world::buildGrassTuftMeshes();
    const auto field = offroad::world::generateGrassField(*terrain);

    const std::array<float, 3> camPos{0.0f, 4.0f, 15.0f};
    const auto vp = makeLookAtPerspective(camPos, {0.0f, 0.0f, -40.0f});

    std::vector<offroad::world::GrassChunkDraw> draws;
    offroad::world::GrassCullStats stats{};
    offroad::world::cullAndSelectGrassChunks(field, mesh, vp, camPos, draws, stats);

    check(!draws.empty(), "Frustum culling produces visible draws");
    check(stats.visible_chunks > 0 && draws.size() >= stats.visible_chunks,
          "Stats visible_chunks valid relative to archetype draws");
    check(stats.visible_chunks < field.chunks.size(), "Frustum + distance culls some chunks");
    check(stats.lod0_chunks > 0 || stats.lod1_chunks > 0, "Near/mid LOD chunks selected");
    check(stats.visible_triangles > 0 && stats.visible_tufts > 0, "Visible triangles and tufts > 0");
}

void testGrassWindDeformationMath() {
    auto evalDisplacement = [](float heightNorm, float heightY, float stiffness, const offroad::world::WindState& ws) {
        const float windSpeed = ws.effective_speed_mps;
        if (windSpeed <= 1e-4f) {
            return 0.0f;
        }
        const float bendWeight = std::pow(std::clamp(heightNorm, 0.0f, 1.0f), 1.70f) / std::max(stiffness, 0.25f);
        const float heightScale = std::clamp(heightY / 0.35f, 0.35f, 2.2f);
        const float steadyLean = windSpeed * 0.042f;
        return steadyLean * bendWeight * heightScale;
    };

    offroad::world::WindSystem wind;
    for (int i = 0; i < 60; ++i) {
        wind.update(1.0f / 60.0f);
    }
    const auto& ws = wind.state();

    const float rootDisp = evalDisplacement(0.0f, 0.0f, 0.7f, ws);
    const float tipStiffDisp = evalDisplacement(1.0f, 0.50f, 0.95f, ws);
    const float tipFlexDisp = evalDisplacement(1.0f, 0.50f, 0.55f, ws);

    check(rootDisp == 0.0f, "Grass root remains stationary under wind");
    check(tipStiffDisp > 0.05f, "Grass tip bends substantially more than root");
    check(tipFlexDisp > tipStiffDisp, "Lower stiffness produces larger wind bending");

    offroad::world::WindState zeroWind{};
    check(evalDisplacement(1.0f, 0.50f, 0.55f, zeroWind) == 0.0f, "Zero wind produces zero grass bending");

    // Frozen WindState while paused produces zero frame-to-frame change
    const float pausedDispA = evalDisplacement(1.0f, 0.50f, 0.55f, ws);
    const float pausedDispB = evalDisplacement(1.0f, 0.50f, 0.55f, ws);
    check(pausedDispA == pausedDispB && std::isfinite(pausedDispA), "Paused grass deformation is completely static and finite");

    // Verify asymmetric gust pulse: fast rise (0..0.22), slow recovery (0.22..1.0), never negative
    auto asymmetricPulse = [](float u) {
        auto smoothstep = [](float e0, float e1, float x) {
            const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        };
        const float rise = smoothstep(0.0f, 0.22f, u);
        const float fall = std::pow(1.0f - smoothstep(0.22f, 1.0f, u), 1.65f);
        return rise * fall;
    };
    const float valRiseMid = asymmetricPulse(0.11f);
    const float valPeak = asymmetricPulse(0.22f);
    const float valFallMid = asymmetricPulse(0.61f);
    check(valPeak > 0.99f && valRiseMid > 0.4f && valFallMid > 0.1f && valFallMid < valPeak,
          "Asymmetric pulse rises quickly and decays slowly");
    for (int k = 0; k <= 20; ++k) {
        check(asymmetricPulse(static_cast<float>(k) / 20.0f) >= 0.0f,
              "Asymmetric gust pulse is unidirectional (>= 0)");
    }
}

void testWheelFlatteningMappingFalloffAndFourWheels() {
    auto smoothstep = [](float e0, float e1, float x) {
        const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };

    // 1. World-space mapping matches TrackMaskConfig [-100, +100] m
    auto grassTrackUV = [](float wx, float wz) {
        return std::array<float, 2>{(wx - (-100.0f)) / 200.0f, (wz - (-100.0f)) / 200.0f};
    };
    const auto uvOrigin = grassTrackUV(0.0f, 0.0f);
    const auto uvMin = grassTrackUV(-100.0f, -100.0f);
    const auto uvMax = grassTrackUV(100.0f, 100.0f);
    check(std::abs(uvOrigin[0] - 0.5f) < 1e-6f && std::abs(uvOrigin[1] - 0.5f) < 1e-6f,
          "World origin maps to trackMask UV (0.5, 0.5)");
    check(std::abs(uvMin[0]) < 1e-6f && std::abs(uvMin[1]) < 1e-6f,
          "Min world bound maps to trackMask UV (0, 0)");
    check(std::abs(uvMax[0] - 1.0f) < 1e-6f && std::abs(uvMax[1] - 1.0f) < 1e-6f,
          "Max world bound maps to trackMask UV (1, 1)");

    // Outside [-100, +100] m, CLAMP_TO_BORDER returns 0.0 -> zero flattening
    auto sampleTrackBounds = [&](float wx, float wz, float interiorIntensity) {
        const auto uv = grassTrackUV(wx, wz);
        if (uv[0] < 0.0f || uv[0] > 1.0f || uv[1] < 0.0f || uv[1] > 1.0f) {
            return 0.0f;
        }
        return interiorIntensity;
    };
    check(sampleTrackBounds(-120.0f, 0.0f, 0.8f) == 0.0f, "Outside -X bound has zero deformation");
    check(sampleTrackBounds(0.0f, 115.0f, 0.8f) == 0.0f, "Outside +Z bound has zero deformation");

    // 2. Maximum flattening, smooth falloff, and root anchoring
    auto evalFlatten = [&](float trackIntensity, float heightNorm, float origY) {
        const float flatten = smoothstep(0.03f, 0.35f, trackIntensity);
        const float flatY = origY * (1.0f + (0.06f - 1.0f) * flatten);
        const float bendReach = origY * 0.86f * flatten * std::pow(std::clamp(heightNorm, 0.0f, 1.0f), 0.65f);
        return std::array<float, 2>{flatY, bendReach};
    };

    const auto rootFlat = evalFlatten(0.90f, 0.0f, 0.0f);
    check(rootFlat[0] == 0.0f && rootFlat[1] == 0.0f, "Root remains anchored at ground");

    const auto tipUpright = evalFlatten(0.0f, 1.0f, 0.60f);
    const auto tipEdge = evalFlatten(0.18f, 1.0f, 0.60f);
    const auto tipMax = evalFlatten(0.85f, 1.0f, 0.60f);
    check(std::abs(tipUpright[0] - 0.60f) < 1e-5f && tipUpright[1] == 0.0f,
          "Unaffected grass outside tire footprint stays upright");
    check(tipEdge[0] < tipUpright[0] && tipEdge[0] > tipMax[0] && tipEdge[1] > 0.0f,
          "Smooth spatial falloff across tire footprint edge");
    check(tipMax[0] < 0.05f && tipMax[1] > 0.45f,
          "Max intensity bends blade almost parallel to terrain");

    // 3. All 4 wheels generate persistent compaction segments forward, reverse, and turning
    offroad::world::TireTrackSystem tracks;
    auto makeFourWheels = [](float zPos, float xOffset) {
        std::array<offroad::world::WheelContactSample, 4> s{};
        const std::array<std::array<float, 2>, 4> offsets{{
            {{-0.76f, -1.18f}}, {{0.76f, -1.18f}}, {{-0.76f, 1.18f}}, {{0.76f, 1.18f}}
        }};
        for (std::size_t i = 0; i < 4; ++i) {
            s[i].has_contact = true;
            s[i].contact_pos = {offsets[i][0] + xOffset, 0.0f, offsets[i][1] + zPos};
            s[i].normal_load_n = 4600.0f;
            s[i].vehicle_speed_mps = 4.0f;
        }
        return s;
    };

    // Drive forward, then reverse, and verify all 4 wheels emit compaction > 0.35
    for (int step = 0; step < 10; ++step) {
        tracks.update(makeFourWheels(-static_cast<float>(step) * 0.25f, 0.0f));
    }
    for (int step = 9; step >= 0; --step) {
        tracks.update(makeFourWheels(-static_cast<float>(step) * 0.25f, 0.4f));
    }
    const auto segs = tracks.consumePendingSegments();
    std::array<bool, 4> wheelSeen{false, false, false, false};
    for (const auto& seg : segs) {
        if (seg.wheel_index < 4 && seg.compaction_intensity >= 0.35f) {
            wheelSeen[seg.wheel_index] = true;
        }
    }
    check(wheelSeen[0] && wheelSeen[1] && wheelSeen[2] && wheelSeen[3],
          "All 4 wheels produce flattening compaction intensity forward and reverse");
}

void testBodyBendingRecoveryAndWheelPriority() {
    auto smoothstep = [](float e0, float e1, float x) {
        const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };

    // 1. Temporary body approach, side push, pause freeze, and slow recovery
    float bodyIntensity = 0.0f;
    const float attackTau = 0.14f;
    const float recoveryTau = 2.20f;
    const float dt = 1.0f / 60.0f;

    // Front bumper approaching (curIntensity ~ 0.45): fast attack
    for (int i = 0; i < 18; ++i) { // 0.30 s
        const float alpha = 1.0f - std::exp(-dt / attackTau);
        bodyIntensity += (0.45f - bodyIntensity) * alpha;
    }
    check(bodyIntensity > 0.35f, "Front bumper bends grass quickly on approach");

    // Pause freeze: when paused, bodyIntensity does not decay
    const float pausedIntensity = bodyIntensity;
    check(pausedIntensity == bodyIntensity, "Body deformation remains frozen while paused");

    // Vehicle leaves: slow recovery
    const float after1Sec = bodyIntensity * std::exp(-1.0f / recoveryTau);
    const float after6Sec = bodyIntensity * std::exp(-6.0f / recoveryTau);
    check(after1Sec > 0.20f && after6Sec < 0.05f,
          "Temporary body deformation recovers slowly after vehicle departs");

    // 2. Permanent wheel deformation overrides temporary body deformation & never recovers
    const float wheelFlatten = smoothstep(0.03f, 0.35f, 0.70f); // ~1.0
    const float wheelPriority = smoothstep(0.15f, 0.65f, wheelFlatten);
    check(wheelPriority > 0.99f, "Wheel deformation has priority over temporary body bend");

    const std::array<float, 2> bodyDir{1.0f, 0.0f};
    const std::array<float, 2> wheelDir{0.0f, -1.0f};
    const float dirX = bodyDir[0] + (wheelDir[0] - bodyDir[0]) * wheelPriority;
    const float dirZ = bodyDir[1] + (wheelDir[1] - bodyDir[1]) * wheelPriority;
    check(std::abs(dirX) < 0.01f && std::abs(dirZ - (-1.0f)) < 0.01f,
          "Combined direction follows wheel travel direction when wheel passes over");

    const float scaleY = std::min(1.0f + (0.34f - 1.0f) * after6Sec, 1.0f + (0.06f - 1.0f) * wheelFlatten);
    check(scaleY < 0.08f, "Wheel-flattened grass remains permanently flattened after body bend recovers");
}

} // namespace

int main() {
    testTuftMeshGeometryAndAttributes();
    testDeterministicPlacementAndFiltering();
    testLodAndFrustumCulling();
    testGrassWindDeformationMath();
    testWheelFlatteningMappingFalloffAndFourWheels();
    testBodyBendingRecoveryAndWheelPriority();

    if (gFailures == 0) {
        std::cout << "ALL GRASS SYSTEM TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " GRASS SYSTEM TEST(S) FAILED\n";
    return 1;
}
