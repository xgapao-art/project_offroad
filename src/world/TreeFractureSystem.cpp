#include "world/TreeFractureSystem.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace offroad::world {

namespace {

constexpr float kPi = 3.14159265358979323846f;

std::uint64_t splitMix64(std::uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand01(std::uint64_t& state) noexcept {
    return static_cast<float>(splitMix64(state) & 0xFFFFFFULL) / static_cast<float>(0x1000000ULL);
}

float randRange(std::uint64_t& state, float lo, float hi) noexcept {
    return lo + (hi - lo) * rand01(state);
}

std::array<float, 3> normalize3(std::array<float, 3> v, std::array<float, 3> fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const float lenSq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (lenSq <= 1.0e-12f || !std::isfinite(lenSq)) {
        return fallback;
    }
    const float inv = 1.0f / std::sqrt(lenSq);
    return {v[0] * inv, v[1] * inv, v[2] * inv};
}

std::array<float, 3> cross3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

float dot3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

struct ClipPlane {
    std::array<float, 3> point{0.0f, 0.0f, 0.0f};
    std::array<float, 3> normal{0.0f, 1.0f, 0.0f}; // Keep half-space dot(normal, p - point) >= 0
};

offroad::assets::AssetVertex lerpVertex(
    const offroad::assets::AssetVertex& a,
    const offroad::assets::AssetVertex& b,
    float t
) noexcept {
    offroad::assets::AssetVertex out{};
    for (int i = 0; i < 3; ++i) {
        out.position[i] = a.position[i] + (b.position[i] - a.position[i]) * t;
        out.normal[i] = a.normal[i] + (b.normal[i] - a.normal[i]) * t;
        out.tangent[i] = a.tangent[i] + (b.tangent[i] - a.tangent[i]) * t;
    }
    out.tangent[3] = a.tangent[3];
    const auto n = normalize3({out.normal[0], out.normal[1], out.normal[2]});
    out.normal[0] = n[0];
    out.normal[1] = n[1];
    out.normal[2] = n[2];
    for (int i = 0; i < 2; ++i) {
        out.texcoord0[i] = a.texcoord0[i] + (b.texcoord0[i] - a.texcoord0[i]) * t;
    }
    for (int i = 0; i < 4; ++i) {
        out.color0[i] = a.color0[i] + (b.color0[i] - a.color0[i]) * t;
    }
    return out;
}

struct CapEdge {
    std::array<float, 3> a;
    std::array<float, 3> b;
};

struct ClippedSubmeshResult {
    std::vector<offroad::assets::AssetVertex> vertices;
    std::vector<std::uint32_t> indices;
};

ClippedSubmeshResult clipSubmeshByPlanes(
    const TreeTemplateSubmesh& sub,
    std::span<const ClipPlane> planes,
    bool generateEndCaps
) {
    ClippedSubmeshResult out;
    struct Tri {
        offroad::assets::AssetVertex v[3];
    };

    std::vector<Tri> tris;
    tris.reserve(sub.indices.size() / 3);
    for (std::size_t i = 0; i + 2 < sub.indices.size(); i += 3) {
        const std::uint32_t i0 = sub.indices[i];
        const std::uint32_t i1 = sub.indices[i + 1];
        const std::uint32_t i2 = sub.indices[i + 2];
        if (i0 < sub.vertices.size() && i1 < sub.vertices.size() && i2 < sub.vertices.size()) {
            tris.push_back(Tri{{sub.vertices[i0], sub.vertices[i1], sub.vertices[i2]}});
        }
    }

    std::vector<std::vector<CapEdge>> capEdgesPerPlane(planes.size());
    std::vector<Tri> nextTris;
    std::vector<offroad::assets::AssetVertex> poly;
    poly.reserve(8);

    for (std::size_t pi = 0; pi < planes.size(); ++pi) {
        const ClipPlane& pl = planes[pi];
        nextTris.clear();
        for (const Tri& tri : tris) {
            poly.clear();
            std::array<float, 3> dists{};
            int insideCount = 0;
            for (int k = 0; k < 3; ++k) {
                const std::array<float, 3> rel{
                    tri.v[k].position[0] - pl.point[0],
                    tri.v[k].position[1] - pl.point[1],
                    tri.v[k].position[2] - pl.point[2]
                };
                dists[k] = dot3(pl.normal, rel);
                if (dists[k] >= 0.0f) {
                    ++insideCount;
                }
            }
            if (insideCount == 0) {
                continue;
            }
            if (insideCount == 3) {
                nextTris.push_back(tri);
                continue;
            }

            std::vector<std::array<float, 3>> cutPts;
            cutPts.reserve(2);
            for (int k = 0; k < 3; ++k) {
                const int nk = (k + 1) % 3;
                const float d0 = dists[k];
                const float d1 = dists[nk];
                const bool in0 = d0 >= 0.0f;
                const bool in1 = d1 >= 0.0f;
                if (in0) {
                    poly.push_back(tri.v[k]);
                }
                if (in0 != in1) {
                    const float denom = d0 - d1;
                    const float t = (std::abs(denom) > 1.0e-8f) ? std::clamp(d0 / denom, 0.0f, 1.0f) : 0.5f;
                    const auto mid = lerpVertex(tri.v[k], tri.v[nk], t);
                    poly.push_back(mid);
                    cutPts.push_back({mid.position[0], mid.position[1], mid.position[2]});
                }
            }
            if (poly.size() >= 3) {
                for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                    nextTris.push_back(Tri{{poly[0], poly[k], poly[k + 1]}});
                }
            }
            if (generateEndCaps && cutPts.size() == 2) {
                // Orient edge so cap normal faces -pl.normal (outward from kept half-space)
                const std::array<float, 3> edgeVec{
                    cutPts[1][0] - cutPts[0][0],
                    cutPts[1][1] - cutPts[0][1],
                    cutPts[1][2] - cutPts[0][2]
                };
                if (dot3(edgeVec, edgeVec) > 1.0e-10f) {
                    capEdgesPerPlane[pi].push_back(CapEdge{cutPts[0], cutPts[1]});
                }
            }
        }
        tris.swap(nextTris);
        if (tris.empty()) {
            break;
        }
    }

    if (tris.empty()) {
        return out;
    }

    out.vertices.reserve(tris.size() * 3 + 64);
    out.indices.reserve(tris.size() * 3 + 64);
    for (const Tri& t : tris) {
        const std::uint32_t base = static_cast<std::uint32_t>(out.vertices.size());
        out.vertices.push_back(t.v[0]);
        out.vertices.push_back(t.v[1]);
        out.vertices.push_back(t.v[2]);
        out.indices.push_back(base + 0);
        out.indices.push_back(base + 1);
        out.indices.push_back(base + 2);
    }

    if (generateEndCaps) {
        for (std::size_t pi = 0; pi < planes.size(); ++pi) {
            const auto& edges = capEdgesPerPlane[pi];
            if (edges.size() < 3) {
                continue;
            }
            std::array<float, 3> centroid{0.0f, 0.0f, 0.0f};
            for (const auto& e : edges) {
                centroid[0] += e.a[0] + e.b[0];
                centroid[1] += e.a[1] + e.b[1];
                centroid[2] += e.a[2] + e.b[2];
            }
            const float inv = 1.0f / static_cast<float>(edges.size() * 2);
            centroid[0] *= inv;
            centroid[1] *= inv;
            centroid[2] *= inv;

            const std::array<float, 3> capNormal{
                -planes[pi].normal[0],
                -planes[pi].normal[1],
                -planes[pi].normal[2]
            };
            const std::array<float, 3> refUp = (std::abs(capNormal[1]) < 0.9f)
                ? std::array<float, 3>{0.0f, 1.0f, 0.0f}
                : std::array<float, 3>{1.0f, 0.0f, 0.0f};
            const std::array<float, 3> capT = normalize3(cross3(refUp, capNormal), {1.0f, 0.0f, 0.0f});

            auto makeCapVert = [&](const std::array<float, 3>& p) noexcept {
                offroad::assets::AssetVertex v{};
                v.position[0] = p[0];
                v.position[1] = p[1];
                v.position[2] = p[2];
                v.normal[0] = capNormal[0];
                v.normal[1] = capNormal[1];
                v.normal[2] = capNormal[2];
                v.tangent[0] = capT[0];
                v.tangent[1] = capT[1];
                v.tangent[2] = capT[2];
                v.tangent[3] = 1.0f;
                v.texcoord0[0] = 0.5f;
                v.texcoord0[1] = 0.5f;
                // Lighter inner sapwood/heartwood tint
                v.color0[0] = 1.0f;
                v.color0[1] = 0.90f;
                v.color0[2] = 0.72f;
                v.color0[3] = 1.0f;
                return v;
            };

            const std::uint32_t centerIdx = static_cast<std::uint32_t>(out.vertices.size());
            out.vertices.push_back(makeCapVert(centroid));
            for (const auto& e : edges) {
                const std::array<float, 3> e0{e.a[0] - centroid[0], e.a[1] - centroid[1], e.a[2] - centroid[2]};
                const std::array<float, 3> e1{e.b[0] - centroid[0], e.b[1] - centroid[1], e.b[2] - centroid[2]};
                const auto triN = cross3(e0, e1);
                const bool flip = dot3(triN, capNormal) < 0.0f;
                const std::uint32_t ia = static_cast<std::uint32_t>(out.vertices.size());
                out.vertices.push_back(makeCapVert(e.a));
                const std::uint32_t ib = static_cast<std::uint32_t>(out.vertices.size());
                out.vertices.push_back(makeCapVert(e.b));
                out.indices.push_back(centerIdx);
                out.indices.push_back(flip ? ib : ia);
                out.indices.push_back(flip ? ia : ib);
            }
        }
    }

    return out;
}

ClipPlane makeTiltedHorizontalPlane(
    float cutY,
    const std::array<float, 3>& impactDirLocal,
    std::uint64_t& prng
) noexcept {
    // Tilt 18..38 degrees randomly around horizontal axes, lightly biased toward impact direction
    const float tiltAngle = randRange(prng, 0.31f, 0.66f);
    const float azim = randRange(prng, 0.0f, 2.0f * kPi);
    const std::array<float, 3> impH = normalize3({impactDirLocal[0], 0.0f, impactDirLocal[2]}, {0.0f, 0.0f, -1.0f});
    const float biasW = randRange(prng, 0.15f, 0.55f);
    const std::array<float, 3> tiltDirXZ = normalize3({
        std::cos(azim) + impH[0] * biasW,
        0.0f,
        std::sin(azim) + impH[2] * biasW
    });
    const float sinT = std::sin(tiltAngle);
    const float cosT = std::cos(tiltAngle);
    return ClipPlane{
        {0.0f, cutY, 0.0f},
        normalize3({tiltDirXZ[0] * sinT, cosT, tiltDirXZ[2] * sinT})
    };
}

std::array<float, 4> mulQuat(const std::array<float, 4>& a, const std::array<float, 4>& b) noexcept {
    return {
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
    };
}

std::array<float, 4> normalizeQuat(std::array<float, 4> q) noexcept {
    const float lenSq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (lenSq <= 1.0e-12f || !std::isfinite(lenSq)) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    const float inv = 1.0f / std::sqrt(lenSq);
    return {q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
}

std::array<float, 3> rotateVecByQuat(const std::array<float, 4>& q, const std::array<float, 3>& v) noexcept {
    const std::array<float, 3> u{q[0], q[1], q[2]};
    const float s = q[3];
    const float uv = dot3(u, v);
    const float uu = dot3(u, u);
    const auto c = cross3(u, v);
    return {
        2.0f * uv * u[0] + (s * s - uu) * v[0] + 2.0f * s * c[0],
        2.0f * uv * u[1] + (s * s - uu) * v[1] + 2.0f * s * c[1],
        2.0f * uv * u[2] + (s * s - uu) * v[2] + 2.0f * s * c[2]
    };
}

std::array<float, 4> extractQuatFromMatrix(const std::array<float, 16>& m) noexcept {
    const float m00 = m[0], m10 = m[1], m20 = m[2];
    const float m01 = m[4], m11 = m[5], m21 = m[6];
    const float m02 = m[8], m12 = m[9], m22 = m[10];
    const float tr = m00 + m11 + m22;
    std::array<float, 4> q{};
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = {(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s};
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = {0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s};
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = {(m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s};
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = {(m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s};
    }
    return normalizeQuat(q);
}

TreeFractureMeshOutput buildUnsplitFallback(std::span<const TreeTemplateSubmesh> templateSubmeshes) {
    TreeFractureMeshOutput out;
    out.fell_back_to_unsplit = true;
    TreeFracturePieceMesh single{};
    for (const auto& sub : templateSubmeshes) {
        const std::uint32_t vBase = static_cast<std::uint32_t>(out.vertices.size());
        const std::uint32_t iBase = static_cast<std::uint32_t>(out.indices.size());
        out.vertices.insert(out.vertices.end(), sub.vertices.begin(), sub.vertices.end());
        for (const std::uint32_t idx : sub.indices) {
            out.indices.push_back(vBase + idx);
        }
        TreeFractureSubDraw sd{};
        sd.template_prim_index = sub.template_prim_index;
        sd.index_offset = iBase;
        sd.index_count = static_cast<std::uint32_t>(sub.indices.size());
        sd.base_color = sub.base_color;
        sd.double_sided = sub.double_sided;
        single.subdraws.push_back(sd);
    }
    single.local_pivot = {0.0f, 1.35f, 0.0f};
    for (auto& v : out.vertices) {
        v.position[0] -= single.local_pivot[0];
        v.position[1] -= single.local_pivot[1];
        v.position[2] -= single.local_pivot[2];
    }
    single.ground_clearance_m = 0.22f;
    out.pieces.push_back(std::move(single));
    return out;
}

} // namespace

TreeFractureMeshOutput fractureTreeRandomly(
    std::span<const TreeTemplateSubmesh> templateSubmeshes,
    std::uint64_t seed,
    float impactHeightLocal,
    const std::array<float, 3>& impactDirLocal,
    float impactSpeedMps,
    std::size_t maxVertices,
    std::size_t maxIndices
) {
    if (templateSubmeshes.empty()) {
        return {};
    }

    std::uint64_t prng = (seed == 0) ? 0x5452454546524143ULL : seed;
    const float speedNorm = std::clamp(impactSpeedMps / 12.0f, 0.0f, 1.0f);

    // Choose 3..6 pieces biased subtly higher for faster/harder impacts
    int minPieces = (speedNorm > 0.55f) ? 4 : 3;
    int maxPieces = (speedNorm < 0.25f) ? 4 : 6;
    const int targetPieces = std::clamp(
        minPieces + static_cast<int>(std::floor(rand01(prng) * static_cast<float>(maxPieces - minPieces + 1))),
        3,
        6
    );

    const bool doCrownSplit = (targetPieces >= 4) && (rand01(prng) < (0.42f + 0.35f * speedNorm));
    const int horizontalSlices = doCrownSplit ? (targetPieces - 1) : targetPieces;
    const int cutCount = std::max(1, horizontalSlices - 1);

    // Generate sorted cut heights in [0.35, 3.55] with minimum spacing >= 0.35 m
    std::vector<float> cutHeights;
    cutHeights.reserve(static_cast<std::size_t>(cutCount));
    const float minY = 0.35f;
    const float maxY = 3.55f;
    const float span = (maxY - minY) / static_cast<float>(cutCount + 1);
    for (int ci = 0; ci < cutCount; ++ci) {
        float y = minY + span * static_cast<float>(ci + 1) + randRange(prng, -span * 0.32f, span * 0.32f);
        if (ci == 0) {
            // Bias first snap plane near bumper impact height
            const float impBias = std::clamp(impactHeightLocal, 0.40f, 1.25f);
            y = y * 0.45f + impBias * 0.55f + randRange(prng, -0.08f, 0.08f);
        }
        cutHeights.push_back(std::clamp(y, minY, maxY));
    }
    std::sort(cutHeights.begin(), cutHeights.end());
    for (std::size_t i = 1; i < cutHeights.size(); ++i) {
        if (cutHeights[i] < cutHeights[i - 1] + 0.35f) {
            cutHeights[i] = std::min(maxY, cutHeights[i - 1] + 0.35f);
        }
    }

    std::vector<ClipPlane> cutPlanes;
    cutPlanes.reserve(cutHeights.size());
    for (float cy : cutHeights) {
        cutPlanes.push_back(makeTiltedHorizontalPlane(cy, impactDirLocal, prng));
    }

    struct PieceRegion {
        std::vector<ClipPlane> planes;
    };
    std::vector<PieceRegion> regions;
    regions.reserve(static_cast<std::size_t>(targetPieces));

    for (int si = 0; si < horizontalSlices; ++si) {
        PieceRegion reg{};
        if (si > 0) {
            reg.planes.push_back(cutPlanes[static_cast<std::size_t>(si - 1)]);
        }
        if (si < cutCount) {
            ClipPlane top = cutPlanes[static_cast<std::size_t>(si)];
            top.normal = {-top.normal[0], -top.normal[1], -top.normal[2]};
            reg.planes.push_back(top);
        }
        if (doCrownSplit && si == horizontalSlices - 1) {
            // Split top crown diagonally along a tilted vertical-ish plane
            const float splitAzim = randRange(prng, 0.0f, 2.0f * kPi);
            const float tiltY = randRange(prng, -0.35f, 0.35f);
            const std::array<float, 3> nA = normalize3({std::cos(splitAzim), tiltY, std::sin(splitAzim)});
            const std::array<float, 3> nB{-nA[0], -nA[1], -nA[2]};
            const std::array<float, 3> splitPt{
                randRange(prng, -0.15f, 0.15f),
                cutHeights.back() + 0.5f,
                randRange(prng, -0.15f, 0.15f)
            };
            PieceRegion regB = reg;
            reg.planes.push_back(ClipPlane{splitPt, nA});
            regB.planes.push_back(ClipPlane{splitPt, nB});
            regions.push_back(std::move(reg));
            regions.push_back(std::move(regB));
        } else {
            regions.push_back(std::move(reg));
        }
    }

    TreeFractureMeshOutput result;
    for (float cy : cutHeights) {
        result.cut_positions_local.push_back({0.0f, cy, 0.0f});
    }

    for (const auto& reg : regions) {
        TreeFracturePieceMesh piece{};
        std::vector<offroad::assets::AssetVertex> pieceVerts;
        std::vector<std::uint32_t> pieceIndices;
        bool hasTrunk = false;
        bool hasCrown = false;

        for (const auto& sub : templateSubmeshes) {
            const ClippedSubmeshResult clipped = clipSubmeshByPlanes(sub, reg.planes, sub.is_trunk);
            if (clipped.indices.empty()) {
                continue;
            }
            if (sub.is_trunk) hasTrunk = true;
            else hasCrown = true;

            const std::uint32_t localVBase = static_cast<std::uint32_t>(pieceVerts.size());
            const std::uint32_t localIBase = static_cast<std::uint32_t>(pieceIndices.size());
            pieceVerts.insert(pieceVerts.end(), clipped.vertices.begin(), clipped.vertices.end());
            for (const std::uint32_t idx : clipped.indices) {
                pieceIndices.push_back(localVBase + idx);
            }
            TreeFractureSubDraw sd{};
            sd.template_prim_index = sub.template_prim_index;
            sd.index_offset = localIBase;
            sd.index_count = static_cast<std::uint32_t>(clipped.indices.size());
            sd.base_color = sub.base_color;
            sd.double_sided = sub.double_sided;
            piece.subdraws.push_back(sd);
        }

        if (pieceIndices.empty() || pieceVerts.empty()) {
            continue;
        }
        if (result.vertices.size() + pieceVerts.size() > maxVertices ||
            result.indices.size() + pieceIndices.size() > maxIndices) {
            // Exceeded pre-allocated GPU slot budget: clean safe fallback
            return buildUnsplitFallback(templateSubmeshes);
        }

        // Normalize piece around its bounding-box / centroid pivot for natural tumbling
        std::array<float, 3> bMin{1.0e9f, 1.0e9f, 1.0e9f};
        std::array<float, 3> bMax{-1.0e9f, -1.0e9f, -1.0e9f};
        std::array<double, 3> sum{0.0, 0.0, 0.0};
        for (const auto& v : pieceVerts) {
            for (int a = 0; a < 3; ++a) {
                bMin[a] = std::min(bMin[a], v.position[a]);
                bMax[a] = std::max(bMax[a], v.position[a]);
                sum[a] += static_cast<double>(v.position[a]);
            }
        }
        const float invN = 1.0f / static_cast<float>(pieceVerts.size());
        piece.local_pivot = {
            static_cast<float>(sum[0]) * invN,
            static_cast<float>(sum[1]) * invN,
            static_cast<float>(sum[2]) * invN
        };
        for (auto& v : pieceVerts) {
            v.position[0] -= piece.local_pivot[0];
            v.position[1] -= piece.local_pivot[1];
            v.position[2] -= piece.local_pivot[2];
        }

        const float minExtent = std::min({bMax[0] - bMin[0], bMax[1] - bMin[1], bMax[2] - bMin[2]});
        piece.ground_clearance_m = std::clamp(minExtent * 0.36f, 0.12f, 0.34f);
        piece.is_crown_only = hasCrown && !hasTrunk;
        piece.air_drag_per_sec = piece.is_crown_only ? 1.35f : 0.45f;

        const std::uint32_t globalVBase = static_cast<std::uint32_t>(result.vertices.size());
        const std::uint32_t globalIBase = static_cast<std::uint32_t>(result.indices.size());
        result.vertices.insert(result.vertices.end(), pieceVerts.begin(), pieceVerts.end());
        for (const std::uint32_t idx : pieceIndices) {
            result.indices.push_back(globalVBase + idx);
        }
        for (auto& sd : piece.subdraws) {
            sd.index_offset += globalIBase;
        }
        result.pieces.push_back(std::move(piece));
    }

    if (result.pieces.empty()) {
        return buildUnsplitFallback(templateSubmeshes);
    }
    return result;
}

void TreeFractureSystem::setTemplateSubmeshes(std::vector<TreeTemplateSubmesh> submeshes) {
    template_submeshes_ = std::move(submeshes);
}

void TreeFractureSystem::ensureTreeCapacity(std::size_t treeCount) {
    if (entries_.size() < treeCount) {
        entries_.resize(treeCount);
    }
}

void TreeFractureSystem::reset() noexcept {
    for (auto& e : entries_) {
        e = TreeBreakEntry{};
    }
}

void TreeFractureSystem::queueUproot(
    std::size_t treeIndex,
    std::uint64_t seed,
    const std::array<float, 3>& pushDirXZ,
    float yawRad,
    float impactHeightLocal,
    float impactSpeedMps,
    float impactImpulseNs,
    float uprootImpulseNs,
    float initialBendAngleRad,
    float initialTipAngularVelRadS
) {
    ensureTreeCapacity(treeIndex + 1);
    auto& e = entries_[treeIndex];
    if (e.pending_fracture || e.fractured) {
        return;
    }
    std::uint64_t prng = (seed == 0) ? (0x9E3779B97F4A7C15ULL ^ (treeIndex + 1)) : seed;
    e.pending_fracture = true;
    e.fractured = false;
    e.immediate_fracture = (impactImpulseNs >= 1.8f * std::max(1.0f, uprootImpulseNs));
    e.needs_gpu_upload = false;
    e.seed = prng;
    e.trigger_angle_rad = std::max(initialBendAngleRad + 0.08f, randRange(prng, 0.63f, 0.98f)); // ~36..56 deg
    e.trigger_timer_s = 0.0f;
    e.max_tip_delay_s = randRange(prng, 0.30f, 0.55f);
    e.impact_height_local_m = impactHeightLocal;
    e.impact_speed_mps = impactSpeedMps;
    e.initial_tip_ang_vel = std::max(1.5f, initialTipAngularVelRadS);
    e.yaw_rad = yawRad;
    e.push_dir_xz = normalize3({pushDirXZ[0], 0.0f, pushDirXZ[2]}, {0.0f, 0.0f, -1.0f});
    e.pieces.clear();
}

void TreeFractureSystem::update(
    float deltaSeconds,
    std::span<const TreePoseInput> treePoses,
    const TerrainData* terrain,
    const LagoonIceSystem* iceSystem,
    std::vector<TreeCutBurstRequest>& outBurstRequests
) {
    outBurstRequests.clear();
    const float dt = std::clamp(deltaSeconds, 0.0f, 0.05f);
    if (dt <= 0.0f) {
        return;
    }
    ensureTreeCapacity(treePoses.size());

    for (std::size_t ti = 0; ti < treePoses.size(); ++ti) {
        const auto& pose = treePoses[ti];
        auto& e = entries_[ti];

        if (pose.is_removed) {
            e.pending_fracture = false;
            e.fractured = false;
            e.needs_gpu_upload = false;
            e.pieces.clear();
            continue;
        }

        if (e.pending_fracture && !e.fractured) {
            e.trigger_timer_s += dt;
            const bool triggerNow = e.immediate_fracture ||
                (pose.bend_angle_rad >= e.trigger_angle_rad) ||
                (e.trigger_timer_s >= e.max_tip_delay_s) ||
                pose.is_downed;

            if (triggerNow && !template_submeshes_.empty()) {
                // Convert world push_dir_xz into tree-local space (undo base yaw)
                const float cY = std::cos(-e.yaw_rad);
                const float sY = std::sin(-e.yaw_rad);
                const std::array<float, 3> impactDirLocal{
                    e.push_dir_xz[0] * cY + e.push_dir_xz[2] * sY,
                    0.0f,
                    -e.push_dir_xz[0] * sY + e.push_dir_xz[2] * cY
                };

                e.gpu_mesh = fractureTreeRandomly(
                    template_submeshes_,
                    e.seed,
                    e.impact_height_local_m,
                    impactDirLocal,
                    e.impact_speed_mps,
                    kMaxVerticesPerSlot,
                    kMaxIndicesPerSlot
                );
                e.needs_gpu_upload = true;
                e.fractured = true;
                e.pending_fracture = false;

                const std::array<float, 4> treeRot = extractQuatFromMatrix(pose.model_matrix);
                const std::array<float, 3> treePos{
                    pose.model_matrix[12],
                    pose.model_matrix[13],
                    pose.model_matrix[14]
                };
                const std::array<float, 3> tipAxis{
                    e.push_dir_xz[2],
                    0.0f,
                    -e.push_dir_xz[0]
                };
                const float tipOmega = std::clamp(e.initial_tip_ang_vel + e.impact_speed_mps * 0.22f, 1.8f, 5.2f);
                const std::array<float, 3> treeAngVel{
                    tipAxis[0] * tipOmega,
                    0.0f,
                    tipAxis[2] * tipOmega
                };
                const std::array<float, 3> latXZ{-e.push_dir_xz[2], 0.0f, e.push_dir_xz[0]};

                std::uint64_t prng = e.seed ^ 0xA5A5A5A55A5A5A5AULL;
                e.pieces.reserve(e.gpu_mesh.pieces.size());
                for (const auto& pm : e.gpu_mesh.pieces) {
                    ActiveTreePiece p{};
                    p.subdraws = pm.subdraws;
                    const auto worldOffset = rotateVecByQuat(treeRot, pm.local_pivot);
                    p.pos = {
                        treePos[0] + worldOffset[0],
                        treePos[1] + worldOffset[1],
                        treePos[2] + worldOffset[2]
                    };
                    p.rot_quat = treeRot;

                    const auto vTangential = cross3(treeAngVel, worldOffset);
                    const float heightScale = std::clamp(pm.local_pivot[1] / 3.0f, 0.2f, 1.2f);
                    const float scatterMul = pm.is_crown_only ? 1.35f : 0.85f;
                    const float fwdKick = randRange(prng, 0.35f, 1.45f) * (0.6f + e.impact_speed_mps * 0.14f) * scatterMul;
                    const float latKick = randRange(prng, -1.25f, 1.25f) * (0.5f + e.impact_speed_mps * 0.10f) * scatterMul;
                    const float upKick = randRange(prng, 0.45f, 1.85f) * heightScale * scatterMul;

                    p.vel = {
                        vTangential[0] + e.push_dir_xz[0] * fwdKick + latXZ[0] * latKick,
                        vTangential[1] + upKick,
                        vTangential[2] + e.push_dir_xz[2] * fwdKick + latXZ[2] * latKick
                    };

                    const float spinMag = (1.5f + e.impact_speed_mps * 0.35f) * scatterMul;
                    p.ang_vel = {
                        treeAngVel[0] * 0.8f + randRange(prng, -spinMag, spinMag),
                        randRange(prng, -spinMag * 0.8f, spinMag * 0.8f),
                        treeAngVel[2] * 0.8f + randRange(prng, -spinMag, spinMag)
                    };
                    p.ground_clearance_m = pm.ground_clearance_m;
                    p.air_drag_per_sec = pm.air_drag_per_sec;
                    p.bounce = randRange(prng, 0.06f, 0.16f);
                    p.is_crown_only = pm.is_crown_only;
                    e.pieces.push_back(std::move(p));
                }

                // Emit burst particles at cut locations
                const auto crownWorldOff = rotateVecByQuat(treeRot, {0.0f, 2.7f, 0.0f});
                const std::array<float, 3> crownWorld{
                    treePos[0] + crownWorldOff[0],
                    treePos[1] + crownWorldOff[1],
                    treePos[2] + crownWorldOff[2]
                };
                for (std::size_t ci = 0; ci < e.gpu_mesh.cut_positions_local.size(); ++ci) {
                    const auto cutWorldOff = rotateVecByQuat(treeRot, e.gpu_mesh.cut_positions_local[ci]);
                    TreeCutBurstRequest req{};
                    req.tree_index = ti;
                    req.world_pos = {
                        treePos[0] + cutWorldOff[0],
                        treePos[1] + cutWorldOff[1],
                        treePos[2] + cutWorldOff[2]
                    };
                    req.crown_pos = crownWorld;
                    req.push_dir_xz = e.push_dir_xz;
                    req.impact_speed_mps = e.impact_speed_mps;
                    req.seed = e.seed + ci * 1315423911ULL;
                    outBurstRequests.push_back(req);
                }
            }
        }

        if (e.fractured && !pose.is_despawning) {
            for (auto& p : e.pieces) {
                const float airDamp = std::exp(-p.air_drag_per_sec * dt);
                p.vel[1] -= 9.81f * dt;
                p.vel[0] *= airDamp;
                p.vel[2] *= airDamp;

                p.pos[0] += p.vel[0] * dt;
                p.pos[1] += p.vel[1] * dt;
                p.pos[2] += p.vel[2] * dt;

                const float wx = p.ang_vel[0] * dt;
                const float wy = p.ang_vel[1] * dt;
                const float wz = p.ang_vel[2] * dt;
                const float wLen = std::sqrt(wx * wx + wy * wy + wz * wz);
                if (wLen > 1.0e-5f) {
                    const float half = 0.5f * wLen;
                    const float s = std::sin(half) / wLen;
                    const std::array<float, 4> dq{wx * s, wy * s, wz * s, std::cos(half)};
                    p.rot_quat = normalizeQuat(mulQuat(dq, p.rot_quat));
                }

                float floorY = (terrain && terrain->isValid())
                    ? terrain->sampleHeight(p.pos[0], p.pos[2])
                    : 0.0f;
                if (iceSystem) {
                    const auto iceS = iceSystem->sampleAt(p.pos[0], p.pos[2]);
                    if (iceS.in_domain && iceS.intact_mask > 0.5f && iceS.thickness_m > 0.015f) {
                        floorY = std::max(floorY, iceSystem->config().water_level_y);
                    }
                }
                const float minCenterY = floorY + p.ground_clearance_m;
                if (p.pos[1] <= minCenterY) {
                    p.pos[1] = minCenterY;
                    if (p.vel[1] < -0.65f) {
                        p.vel[1] = -p.vel[1] * p.bounce;
                    } else {
                        p.vel[1] = 0.0f;
                    }
                    const float groundLinDamp = std::exp(-9.0f * dt);
                    const float groundAngDamp = std::exp(-8.5f * dt);
                    p.vel[0] *= groundLinDamp;
                    p.vel[2] *= groundLinDamp;
                    p.ang_vel[0] *= groundAngDamp;
                    p.ang_vel[1] *= groundAngDamp;
                    p.ang_vel[2] *= groundAngDamp;
                }
            }
        }
    }
}

bool TreeFractureSystem::consumeNeedsGpuUpload(
    std::size_t treeIndex,
    const TreeFractureMeshOutput*& outMesh
) noexcept {
    if (treeIndex >= entries_.size() || !entries_[treeIndex].needs_gpu_upload) {
        outMesh = nullptr;
        return false;
    }
    entries_[treeIndex].needs_gpu_upload = false;
    outMesh = &entries_[treeIndex].gpu_mesh;
    return true;
}

bool TreeFractureSystem::isTreeFractured(std::size_t treeIndex) const noexcept {
    return treeIndex < entries_.size() && entries_[treeIndex].fractured;
}

const std::vector<ActiveTreePiece>* TreeFractureSystem::treePieces(std::size_t treeIndex) const noexcept {
    if (treeIndex >= entries_.size() || !entries_[treeIndex].fractured) {
        return nullptr;
    }
    return &entries_[treeIndex].pieces;
}

std::array<float, 16> TreeFractureSystem::composePieceMatrix(
    const ActiveTreePiece& piece,
    float sinkOffsetM
) noexcept {
    const float x = piece.rot_quat[0];
    const float y = piece.rot_quat[1];
    const float z = piece.rot_quat[2];
    const float w = piece.rot_quat[3];
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;

    return {
        1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy),        0.0f,
        2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx),        0.0f,
        2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy), 0.0f,
        piece.pos[0],            piece.pos[1] - sinkOffsetM, piece.pos[2],         1.0f
    };
}

} // namespace offroad::world
