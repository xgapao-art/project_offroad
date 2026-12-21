#include "world/ProceduralTreeMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace offroad::world {
namespace {

constexpr float kPi = 3.14159265359f;
constexpr float kTwoPi = 6.28318530718f;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3 operator+(const Vec3& a, const Vec3& b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
Vec3 operator-(const Vec3& a, const Vec3& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
Vec3 operator*(const Vec3& a, float s) noexcept {
    return {a.x * s, a.y * s, a.z * s};
}
float dot3(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
float length3(const Vec3& v) noexcept {
    return std::sqrt(dot3(v, v));
}
Vec3 normalizeOr(const Vec3& v, const Vec3& fallback) noexcept {
    const float len = length3(v);
    if (len <= 1.0e-5f || !std::isfinite(len)) {
        return fallback;
    }
    const float inv = 1.0f / len;
    return {v.x * inv, v.y * inv, v.z * inv};
}

std::uint32_t xorshift32(std::uint32_t& state) noexcept {
    if (state == 0u) {
        state = 0x9E3779B9u;
    }
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return state;
}

float rand01(std::uint32_t& state) noexcept {
    return static_cast<float>(xorshift32(state) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float randRange(std::uint32_t& state, float lo, float hi) noexcept {
    return lo + (hi - lo) * rand01(state);
}

float srgbChannelToLinear(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

std::array<float, 3> hexToLinearRgb(std::uint32_t hex) noexcept {
    const float r = static_cast<float>((hex >> 16u) & 0xFFu) / 255.0f;
    const float g = static_cast<float>((hex >> 8u) & 0xFFu) / 255.0f;
    const float b = static_cast<float>(hex & 0xFFu) / 255.0f;
    return {
        srgbChannelToLinear(r),
        srgbChannelToLinear(g),
        srgbChannelToLinear(b)
    };
}

void expandBounds(assets::BoundingBox& b, const Vec3& p) noexcept {
    if (!b.valid) {
        b.min[0] = b.max[0] = p.x;
        b.min[1] = b.max[1] = p.y;
        b.min[2] = b.max[2] = p.z;
        b.valid = true;
        return;
    }
    b.min[0] = std::min(b.min[0], p.x);
    b.min[1] = std::min(b.min[1], p.y);
    b.min[2] = std::min(b.min[2], p.z);
    b.max[0] = std::max(b.max[0], p.x);
    b.max[1] = std::max(b.max[1], p.y);
    b.max[2] = std::max(b.max[2], p.z);
}

struct OrthonormalBasis {
    Vec3 tangent;
    Vec3 side;
    Vec3 forward;
};

OrthonormalBasis makeBasisFromDir(const Vec3& dir) noexcept {
    const Vec3 t = normalizeOr(dir, {0.0f, 1.0f, 0.0f});
    const Vec3 ref = (std::abs(t.y) < 0.90f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
    const Vec3 s = normalizeOr(cross3(ref, t), {1.0f, 0.0f, 0.0f});
    const Vec3 f = normalizeOr(cross3(t, s), {0.0f, 0.0f, 1.0f});
    return {t, s, f};
}

struct AutumnPalette {
    const char* name;
    std::array<std::uint32_t, 4> hex_colors;
};

constexpr std::array<AutumnPalette, 4> kAutumnPalettes{{
    {"birch-yellow", {0xE8AE22u, 0xF2CA4Cu, 0xC98F1Eu, 0x8F8232u}},
    {"maple-orange", {0xDE761Cu, 0xC74A1Au, 0xE8A028u, 0x9C3916u}},
    {"oak-russet",   {0xA43822u, 0xBF5426u, 0xB26E2Cu, 0x786034u}},
    {"amber-olive",  {0xC98E28u, 0x787034u, 0xBA6224u, 0xD9AD40u}}
}};

void appendTaperedTube(
    std::vector<assets::AssetVertex>& outVerts,
    std::vector<std::uint32_t>& outIndices,
    assets::BoundingBox& bounds,
    const std::vector<Vec3>& points,
    const std::vector<float>& radii,
    std::uint32_t radialSegments,
    bool rootFlare,
    bool capTip,
    const std::array<float, 3>& barkDark,
    const std::array<float, 3>& barkLight,
    std::uint32_t& rng
) {
    if (points.size() < 2 || points.size() != radii.size()) {
        return;
    }
    const std::uint32_t segs = std::max<std::uint32_t>(4u, radialSegments);
    const std::uint32_t baseVertex = static_cast<std::uint32_t>(outVerts.size());
    const std::size_t ringCount = points.size();

    // Compute cumulative arc length and average radius for proportional, seamless cylindrical UVs
    std::vector<float> arcLengths(ringCount, 0.0f);
    float radiusSum = radii[0];
    for (std::size_t ri = 1; ri < ringCount; ++ri) {
        arcLengths[ri] = arcLengths[ri - 1] + length3(points[ri] - points[ri - 1]);
        radiusSum += radii[ri];
    }
    const float avgRadius = std::max(0.015f, radiusSum / static_cast<float>(ringCount));
    const float avgCircumference = kTwoPi * avgRadius;
    // Tile size in meters along circumference/height (~0.42 m per tile on trunk, proportionally tighter on twigs)
    const float tileWorldM = std::clamp(avgCircumference * 0.65f, 0.14f, 0.55f);
    const float uRepeats = static_cast<float>(std::max<int>(1, static_cast<int>(std::lround(avgCircumference / tileWorldM))));
    const float vScale = 1.0f / std::max(0.18f, tileWorldM * 1.45f);

    OrthonormalBasis basis = makeBasisFromDir(points[1] - points[0]);
    for (std::size_t ri = 0; ri < ringCount; ++ri) {
        const float vNorm = static_cast<float>(ri) / static_cast<float>(ringCount - 1);
        const float vCoord = arcLengths[ri] * vScale;
        Vec3 dir;
        if (ri == 0) {
            dir = points[1] - points[0];
        } else if (ri + 1 == ringCount) {
            dir = points[ri] - points[ri - 1];
        } else {
            dir = points[ri + 1] - points[ri - 1];
        }
        const Vec3 nextT = normalizeOr(dir, basis.tangent);
        // Parallel-transport frame to keep bark twists smooth with zero flipping
        const Vec3 projSide = basis.side - nextT * dot3(basis.side, nextT);
        basis.side = normalizeOr(projSide, makeBasisFromDir(nextT).side);
        basis.forward = normalizeOr(cross3(nextT, basis.side), {0.0f, 0.0f, 1.0f});
        basis.tangent = nextT;

        const float baseR = radii[ri];
        for (std::uint32_t si = 0; si <= segs; ++si) {
            const float uNorm = static_cast<float>(si) / static_cast<float>(segs);
            const float angle = uNorm * kTwoPi;
            const float ca = std::cos(angle);
            const float sa = std::sin(angle);
            Vec3 radialDir = normalizeOr(basis.side * ca + basis.forward * sa, {ca, 0.0f, sa});
            // True circumferential +U tangent so normal-mapped vertical bark ridges align along the branch axis
            Vec3 uTangent = normalizeOr(basis.side * (-sa) + basis.forward * ca, basis.side);
            float r = baseR;
            if (rootFlare && ri == 0) {
                // Subtle 4-lobe buttress root flare at y = 0
                const float lobe = 0.5f + 0.5f * std::cos(angle * 4.0f + 0.4f);
                r *= (1.28f + 0.24f * lobe);
            } else if (rootFlare && ri == 1) {
                r *= 1.06f;
            }
            const Vec3 pos = points[ri] + radialDir * r;
            expandBounds(bounds, pos);

            // Subtle neutral root-base AO & height tint that multiplies cleanly with the bark albedo texture
            (void)barkDark;
            (void)barkLight;
            const float rootAO = (rootFlare && ri == 0) ? 0.78f : ((rootFlare && ri == 1) ? 0.90f : 1.0f);
            const float heightShade = 0.92f + 0.08f * vNorm;
            const float vShade = std::clamp(rootAO * heightShade + (rand01(rng) - 0.5f) * 0.04f, 0.70f, 1.04f);
            assets::AssetVertex v{};
            v.position[0] = pos.x;
            v.position[1] = pos.y;
            v.position[2] = pos.z;
            v.normal[0] = radialDir.x;
            v.normal[1] = radialDir.y;
            v.normal[2] = radialDir.z;
            v.tangent[0] = uTangent.x;
            v.tangent[1] = uTangent.y;
            v.tangent[2] = uTangent.z;
            v.tangent[3] = 1.0f;
            v.texcoord0[0] = uNorm * uRepeats;
            v.texcoord0[1] = vCoord;
            v.color0[0] = vShade;
            v.color0[1] = vShade;
            v.color0[2] = vShade;
            v.color0[3] = 1.0f;
            outVerts.push_back(v);
        }
    }

    const std::uint32_t ringStride = segs + 1u;
    for (std::uint32_t ri = 0; ri + 1u < static_cast<std::uint32_t>(ringCount); ++ri) {
        const std::uint32_t rowA = baseVertex + ri * ringStride;
        const std::uint32_t rowB = rowA + ringStride;
        for (std::uint32_t si = 0; si < segs; ++si) {
            outIndices.push_back(rowA + si);
            outIndices.push_back(rowB + si);
            outIndices.push_back(rowA + si + 1u);
            outIndices.push_back(rowA + si + 1u);
            outIndices.push_back(rowB + si);
            outIndices.push_back(rowB + si + 1u);
        }
    }

    if (capTip) {
        const Vec3 tipPos = points.back();
        const std::uint32_t tipIdx = static_cast<std::uint32_t>(outVerts.size());
        assets::AssetVertex tv{};
        tv.position[0] = tipPos.x;
        tv.position[1] = tipPos.y;
        tv.position[2] = tipPos.z;
        tv.normal[0] = basis.tangent.x;
        tv.normal[1] = basis.tangent.y;
        tv.normal[2] = basis.tangent.z;
        tv.color0[0] = barkLight[0];
        tv.color0[1] = barkLight[1];
        tv.color0[2] = barkLight[2];
        tv.color0[3] = 1.0f;
        outVerts.push_back(tv);
        const std::uint32_t lastRow = baseVertex + static_cast<std::uint32_t>(ringCount - 1) * ringStride;
        for (std::uint32_t si = 0; si < segs; ++si) {
            outIndices.push_back(lastRow + si);
            outIndices.push_back(tipIdx);
            outIndices.push_back(lastRow + si + 1u);
        }
    }
}

void appendMapleLeaf(
    std::vector<assets::AssetVertex>& outVerts,
    std::vector<std::uint32_t>& outIndices,
    assets::BoundingBox& bounds,
    const Vec3& anchor,
    const Vec3& crownCenter,
    float leafSizeM,
    const std::array<float, 3>& baseLinearRgb,
    std::uint32_t& rng
) {
    // Low-poly 5-lobed palmate maple leaf: 1 center hub + 10 perimeter verts = 11 verts, 10 tris.
    // Normalized blade spans x in [-0.50, +0.50] (width = 1.0), y in [0.08, 1.00] (stem offset = 0.08).
    struct LeafPt {
        float u;
        float v;
        float w;
        float shade;
    };
    static constexpr std::array<LeafPt, 11> kMapleShape{{
        { 0.00f, 0.34f, -0.025f, 0.84f}, // 0: palm center (cupped slightly down)
        { 0.00f, 0.08f,  0.010f, 0.80f}, // 1: stem base notch
        { 0.38f, 0.16f,  0.055f, 0.96f}, // 2: lower-right lobe tip
        { 0.20f, 0.31f,  0.010f, 0.88f}, // 3: lower-right sinus
        { 0.50f, 0.57f,  0.090f, 1.08f}, // 4: mid-right main lobe tip
        { 0.20f, 0.62f,  0.012f, 0.90f}, // 5: upper-right sinus
        { 0.00f, 1.00f,  0.035f, 1.12f}, // 6: central apex lobe tip
        {-0.20f, 0.62f,  0.012f, 0.90f}, // 7: upper-left sinus
        {-0.50f, 0.57f,  0.090f, 1.08f}, // 8: mid-left main lobe tip
        {-0.20f, 0.31f,  0.010f, 0.88f}, // 9: lower-left sinus
        {-0.38f, 0.16f,  0.055f, 0.96f}  // 10: lower-left lobe tip
    }};

    const float yaw = rand01(rng) * kTwoPi;
    const float pitch = randRange(rng, 0.28f, 1.18f); // gentle natural droop
    const float roll = randRange(rng, -0.68f, 0.68f);
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float cr = std::cos(roll), sr = std::sin(roll);

    Vec3 right{cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr};
    Vec3 up{-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr};
    Vec3 faceN = normalizeOr(cross3(right, up), {0.0f, 1.0f, 0.0f});

    const Vec3 crownDir = normalizeOr(anchor - crownCenter, {0.0f, 1.0f, 0.0f});
    // Softly bias normal outward/upward toward crown exterior for natural backlit/side-lit shading
    const Vec3 softN = normalizeOr(faceN * 0.38f + crownDir * 0.44f + Vec3{0.0f, 0.30f, 0.0f}, {0.0f, 1.0f, 0.0f});
    const float curlScale = randRange(rng, 0.75f, 1.35f);
    const float droopAmt = randRange(rng, 0.06f, 0.16f);
    const float brightness = randRange(rng, 0.86f, 1.22f);
    const float stemOffset = leafSizeM * 0.08f;

    const std::uint32_t baseIdx = static_cast<std::uint32_t>(outVerts.size());
    for (std::size_t vi = 0; vi < kMapleShape.size(); ++vi) {
        const auto& pt = kMapleShape[vi];
        const float lx = pt.u * leafSizeM;
        const float ly = pt.v * leafSizeM + stemOffset;
        const float curlZ = (pt.w * curlScale - droopAmt * pt.v * pt.v) * leafSizeM;
        const Vec3 pos = anchor + right * lx + up * ly + faceN * curlZ;
        expandBounds(bounds, pos);

        assets::AssetVertex v{};
        v.position[0] = pos.x;
        v.position[1] = pos.y;
        v.position[2] = pos.z;
        v.normal[0] = softN.x;
        v.normal[1] = softN.y;
        v.normal[2] = softN.z;
        v.tangent[0] = right.x;
        v.tangent[1] = right.y;
        v.tangent[2] = right.z;
        v.tangent[3] = 1.0f;
        v.texcoord0[0] = pt.u + 0.5f;
        v.texcoord0[1] = pt.v;
        const float mul = brightness * pt.shade;
        v.color0[0] = std::clamp(baseLinearRgb[0] * mul, 0.0f, 1.0f);
        v.color0[1] = std::clamp(baseLinearRgb[1] * mul, 0.0f, 1.0f);
        v.color0[2] = std::clamp(baseLinearRgb[2] * mul, 0.0f, 1.0f);
        v.color0[3] = 1.0f;
        outVerts.push_back(v);
    }

    // 10-triangle palmate fan around center vertex 0
    for (std::uint32_t si = 0; si < 10u; ++si) {
        const std::uint32_t iA = 1u + si;
        const std::uint32_t iB = 1u + ((si + 1u) % 10u);
        outIndices.push_back(baseIdx + 0u);
        outIndices.push_back(baseIdx + iA);
        outIndices.push_back(baseIdx + iB);
    }
}

template <typename ColorPickerFn>
void appendMapleLeafSprig(
    std::vector<assets::AssetVertex>& outVerts,
    std::vector<std::uint32_t>& outIndices,
    assets::BoundingBox& bounds,
    const Vec3& center,
    const Vec3& crownCenter,
    int leafCount,
    float spreadRadiusM,
    ColorPickerFn&& pickColor,
    std::uint32_t& rng
) {
    for (int i = 0; i < leafCount; ++i) {
        const float theta = rand01(rng) * kTwoPi;
        const float phi = randRange(rng, -0.55f, 0.85f);
        const float r = spreadRadiusM * std::sqrt(rand01(rng));
        const Vec3 off{
            std::cos(theta) * std::cos(phi) * r,
            std::sin(phi) * r * 0.82f,
            std::sin(theta) * std::cos(phi) * r
        };
        const float leafSizeM = randRange(rng, 0.11f, 0.19f); // real-world maple leaf span
        appendMapleLeaf(
            outVerts,
            outIndices,
            bounds,
            center + off,
            crownCenter,
            leafSizeM,
            pickColor(),
            rng
        );
    }
}

} // namespace

namespace {

std::uint32_t hash2dPeriodic(int x, int y, int px, int py, std::uint32_t seed) noexcept {
    const int wx = ((x % px) + px) % px;
    const int wy = ((y % py) + py) % py;
    std::uint32_t h = static_cast<std::uint32_t>(wx) * 374761393u +
                      static_cast<std::uint32_t>(wy) * 668265263u +
                      seed * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

float periodicValueNoise(float u, float v, int px, int py, std::uint32_t seed) noexcept {
    const float fx = u * static_cast<float>(px);
    const float fy = v * static_cast<float>(py);
    const int ix = static_cast<int>(std::floor(fx));
    const int iy = static_cast<int>(std::floor(fy));
    float tx = fx - static_cast<float>(ix);
    float ty = fy - static_cast<float>(iy);
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);

    auto val = [&](int dx, int dy) noexcept -> float {
        return static_cast<float>(hash2dPeriodic(ix + dx, iy + dy, px, py, seed) & 0x00FFFFFFu) /
               static_cast<float>(0x01000000u);
    };
    const float n00 = val(0, 0);
    const float n10 = val(1, 0);
    const float n01 = val(0, 1);
    const float n11 = val(1, 1);
    const float nx0 = n00 + (n10 - n00) * tx;
    const float nx1 = n01 + (n11 - n01) * tx;
    return nx0 + (nx1 - nx0) * ty;
}

float periodicFbm(float u, float v, int basePx, int basePy, int octaves, std::uint32_t seed) noexcept {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    int px = basePx;
    int py = basePy;
    for (int oi = 0; oi < octaves; ++oi) {
        sum += amp * periodicValueNoise(u, v, px, py, seed + static_cast<std::uint32_t>(oi) * 97u);
        norm += amp;
        amp *= 0.5f;
        px *= 2;
        py *= 2;
    }
    return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

std::uint8_t toU8(float v) noexcept {
    return static_cast<std::uint8_t>(std::clamp(std::lround(v * 255.0f), 0L, 255L));
}

} // namespace

ProceduralBarkTextures buildProceduralMapleBarkTextures(
    std::uint32_t size,
    std::uint32_t seed
) {
    const std::uint32_t n = std::clamp<std::uint32_t>(size, 64u, 1024u);
    const std::size_t pixelCount = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    ProceduralBarkTextures out{};
    out.width = n;
    out.height = n;
    out.albedo_rgba.resize(pixelCount * 4u, 255u);
    out.normal_rgba.resize(pixelCount * 4u, 255u);
    out.metallic_roughness_rgba.resize(pixelCount * 4u, 255u);

    std::vector<float> heightField(pixelCount, 0.0f);
    const float invN = 1.0f / static_cast<float>(n);

    // 1. Build strictly seamless heightfield: wavy vertical maple bark ridges, deep furrows & micro-cracks
    for (std::uint32_t y = 0; y < n; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) * invN;
        for (std::uint32_t x = 0; x < n; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) * invN;

            // Low-frequency domain warp creates interlocking vertical bark plates
            const float warpU = (periodicFbm(u, v, 4, 2, 3, seed + 11u) - 0.5f) * 0.16f;
            const float warpV = (periodicFbm(u, v, 4, 4, 2, seed + 29u) - 0.5f) * 0.06f;
            const float wu = u + warpU;
            const float wv = v + warpV;

            // Anisotropic primary ridges (higher horizontal frequency than vertical)
            const float nPrimary = periodicFbm(wu, wv, 10, 3, 4, seed + 53u);
            const float ridged = 1.0f - std::abs(2.0f * nPrimary - 1.0f);
            const float plates = std::pow(std::clamp(ridged, 0.0f, 1.0f), 0.72f);

            // Secondary interlocking fissures
            const float nSec = periodicValueNoise(wu + 0.17f, wv, 22, 5, seed + 101u);
            const float fissure = 1.0f - std::abs(2.0f * nSec - 1.0f);

            // Fine vertical micro-grain & cracks
            const float grain = periodicFbm(u + warpU * 0.4f, v, 48, 12, 2, seed + 193u);
            const float h = std::clamp(0.56f * plates + 0.24f * fissure + 0.20f * grain, 0.0f, 1.0f);
            heightField[static_cast<std::size_t>(y) * n + x] = h;
        }
    }

    // sRGB palette endpoints: charcoal-brown fissures (#3F3730-#4D443B) -> grey/ash-brown ridges (#7A7064-#8F8476)
    const std::array<float, 3> creviceDark{0x3F / 255.0f, 0x37 / 255.0f, 0x30 / 255.0f};
    const std::array<float, 3> creviceMid{0x4D / 255.0f, 0x44 / 255.0f, 0x3B / 255.0f};
    const std::array<float, 3> ridgeMid{0x7A / 255.0f, 0x70 / 255.0f, 0x64 / 255.0f};
    const std::array<float, 3> ridgeLight{0x8F / 255.0f, 0x84 / 255.0f, 0x76 / 255.0f};
    const std::array<float, 3> lichenCol{0.56f, 0.58f, 0.50f};

    constexpr float kNormalStrength = 4.2f;

    // 2. Synthesize albedo (sRGB), matte roughness (UNORM), and tangent-space normal map (periodic wrap)
    for (std::uint32_t y = 0; y < n; ++y) {
        const std::uint32_t ym = (y + n - 1u) % n;
        const std::uint32_t yp = (y + 1u) % n;
        const float v = (static_cast<float>(y) + 0.5f) * invN;
        for (std::uint32_t x = 0; x < n; ++x) {
            const std::uint32_t xm = (x + n - 1u) % n;
            const std::uint32_t xp = (x + 1u) % n;
            const float u = (static_cast<float>(x) + 0.5f) * invN;
            const std::size_t idx = static_cast<std::size_t>(y) * n + x;
            const float h = heightField[idx];

            // Color ramp with subtle ridge warmth + crevice AO
            const float macroTone = periodicFbm(u, v, 4, 3, 2, seed + 251u);
            const std::array<float, 3> cLow{
                creviceDark[0] + (creviceMid[0] - creviceDark[0]) * macroTone,
                creviceDark[1] + (creviceMid[1] - creviceDark[1]) * macroTone,
                creviceDark[2] + (creviceMid[2] - creviceDark[2]) * macroTone
            };
            const std::array<float, 3> cHigh{
                ridgeMid[0] + (ridgeLight[0] - ridgeMid[0]) * macroTone,
                ridgeMid[1] + (ridgeLight[1] - ridgeMid[1]) * macroTone,
                ridgeMid[2] + (ridgeLight[2] - ridgeMid[2]) * macroTone
            };
            const float toneT = std::clamp((h - 0.14f) / 0.78f, 0.0f, 1.0f);
            float r = cLow[0] + (cHigh[0] - cLow[0]) * toneT;
            float g = cLow[1] + (cHigh[1] - cLow[1]) * toneT;
            float b = cLow[2] + (cHigh[2] - cLow[2]) * toneT;

            // Subtle lighter grey-olive lichen mottling on raised plates
            const float lichenNoise = periodicFbm(u + 0.31f, v + 0.47f, 6, 6, 3, seed + 307u);
            const float lichenMask = std::clamp((lichenNoise - 0.62f) * 3.0f, 0.0f, 1.0f) *
                                     std::clamp((h - 0.45f) * 2.2f, 0.0f, 1.0f) * 0.32f;
            r += (lichenCol[0] - r) * lichenMask;
            g += (lichenCol[1] - g) * lichenMask;
            b += (lichenCol[2] - b) * lichenMask;

            // Gentle baked groove AO
            const float ao = 0.74f + 0.26f * std::clamp(h * 1.15f, 0.0f, 1.0f);
            out.albedo_rgba[idx * 4u + 0u] = toU8(r * ao);
            out.albedo_rgba[idx * 4u + 1u] = toU8(g * ao);
            out.albedo_rgba[idx * 4u + 2u] = toU8(b * ao);
            out.albedo_rgba[idx * 4u + 3u] = 255u;

            // Matte bark roughness: 0.96 in deep crevices, 0.86 on worn outer ridges
            const float rough = 0.96f - 0.10f * toneT;
            out.metallic_roughness_rgba[idx * 4u + 0u] = 255u;
            out.metallic_roughness_rgba[idx * 4u + 1u] = toU8(rough);
            out.metallic_roughness_rgba[idx * 4u + 2u] = 0u;
            out.metallic_roughness_rgba[idx * 4u + 3u] = 255u;

            // Periodic central-difference normal map
            const float dX = (heightField[static_cast<std::size_t>(y) * n + xp] -
                              heightField[static_cast<std::size_t>(y) * n + xm]) * 0.5f * kNormalStrength;
            const float dY = (heightField[static_cast<std::size_t>(yp) * n + x] -
                              heightField[static_cast<std::size_t>(ym) * n + x]) * 0.5f * kNormalStrength;
            const Vec3 norm = normalizeOr({-dX, -dY, 1.0f}, {0.0f, 0.0f, 1.0f});
            out.normal_rgba[idx * 4u + 0u] = toU8(norm.x * 0.5f + 0.5f);
            out.normal_rgba[idx * 4u + 1u] = toU8(norm.y * 0.5f + 0.5f);
            out.normal_rgba[idx * 4u + 2u] = toU8(norm.z * 0.5f + 0.5f);
            out.normal_rgba[idx * 4u + 3u] = 255u;
        }
    }

    return out;
}

std::uint32_t makeTreeSeedFromPlacement(std::size_t treeIndex, float worldX, float worldZ) noexcept {
    std::uint32_t ix = 0u;
    std::uint32_t iz = 0u;
    const float qx = std::round(worldX * 100.0f);
    const float qz = std::round(worldZ * 100.0f);
    std::memcpy(&ix, &qx, sizeof(ix));
    std::memcpy(&iz, &qz, sizeof(iz));
    std::uint32_t h = static_cast<std::uint32_t>(treeIndex + 1u) * 0x9E3779B9u;
    h ^= ix * 0x85EBCA6Bu;
    h ^= iz * 0xC2B2AE35u;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    return (h == 0u) ? 1337u : h;
}

DeciduousTreeMeshData buildProceduralDeciduousTreeMesh(
    const DeciduousTreeConfig& config
) noexcept {
    DeciduousTreeMeshData out{};
    std::uint32_t rng = (config.seed == 0u) ? 1337u : config.seed;

    // Pick dominant autumn palette deterministically per tree
    out.palette_index = xorshift32(rng) % static_cast<std::uint32_t>(kAutumnPalettes.size());
    const auto& palette = kAutumnPalettes[out.palette_index];
    out.palette_name = palette.name;
    out.leaf_palette_linear.reserve(palette.hex_colors.size());
    for (std::uint32_t hx : palette.hex_colors) {
        out.leaf_palette_linear.push_back(hexToLinearRgb(hx));
    }

    // Realistic European/sugar maple matte grey-brown to warm ash-brown bark (#6B6258 - #84796C sRGB)
    const auto barkDark = hexToLinearRgb(0x6B6258u);
    const auto barkLight = hexToLinearRgb(0x84796Cu);

    const float totalHeight = randRange(rng, config.min_height_m, config.max_height_m);
    const float baseRadius = std::clamp(config.base_radius_m * randRange(rng, 0.90f, 1.12f), 0.16f, 0.30f);
    const float crownBaseY = totalHeight * randRange(rng, 0.28f, 0.36f);
    const float leanAngle = rand01(rng) * kTwoPi;
    const float leanMag = randRange(rng, 0.10f, 0.30f);
    const float bendX = std::cos(leanAngle) * leanMag;
    const float bendZ = std::sin(leanAngle) * leanMag;
    const float swayX = -std::sin(leanAngle) * randRange(rng, -0.18f, 0.18f);
    const float swayZ = std::cos(leanAngle) * randRange(rng, -0.18f, 0.18f);

    // 1. Gently curving tapered main trunk rising into the lower-mid crown (~56-66% of total height)
    const std::uint32_t trunkRings = std::max<std::uint32_t>(5u, config.trunk_height_segments);
    const float trunkTopY = totalHeight * randRange(rng, 0.56f, 0.66f);
    std::vector<Vec3> trunkPts;
    std::vector<float> trunkRadii;
    trunkPts.reserve(trunkRings + 1u);
    trunkRadii.reserve(trunkRings + 1u);
    for (std::uint32_t ri = 0; ri <= trunkRings; ++ri) {
        const float t = static_cast<float>(ri) / static_cast<float>(trunkRings);
        const float sCurve = std::sin(t * kPi) * 0.45f;
        const float x = bendX * (t * t) + swayX * sCurve;
        const float z = bendZ * (t * t) + swayZ * sCurve;
        const float y = trunkTopY * t;
        trunkPts.push_back({x, y, z});
        trunkRadii.push_back(baseRadius * (1.0f - 0.72f * std::pow(t, 0.85f)));
    }
    appendTaperedTube(
        out.bark_vertices,
        out.bark_indices,
        out.bounds,
        trunkPts,
        trunkRadii,
        config.trunk_radial_segments,
        true,
        true,
        barkDark,
        barkLight,
        rng
    );

    // Broad spherical/dome-like maple crown envelope
    const Vec3 crownCenter{
        bendX * 0.55f,
        totalHeight * 0.62f,
        bendZ * 0.55f
    };
    const float crownRX = totalHeight * randRange(rng, 0.42f, 0.50f);
    const float crownRY = totalHeight * randRange(rng, 0.35f, 0.41f);
    const float crownRZ = totalHeight * randRange(rng, 0.42f, 0.50f);

    // Gently pull a point toward the rounded oval crown shell while preserving organic asymmetry
    auto shapeToCrownEnvelope = [&](const Vec3& p, float targetShellMin, float targetShellMax) noexcept -> Vec3 {
        const float dx = (p.x - crownCenter.x) / crownRX;
        const float dy = (p.y - crownCenter.y) / crownRY;
        const float dz = (p.z - crownCenter.z) / crownRZ;
        const float ellDist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (ellDist < 1.0e-4f) {
            return p;
        }
        const float clamped = std::clamp(ellDist, targetShellMin, targetShellMax);
        const float blend = (ellDist > targetShellMax) ? 0.65f : 0.40f;
        const float targetR = ellDist + (clamped - ellDist) * blend;
        const float scale = targetR / ellDist;
        return {
            crownCenter.x + (p.x - crownCenter.x) * scale,
            std::max(crownBaseY * 0.90f, crownCenter.y + (p.y - crownCenter.y) * scale),
            crownCenter.z + (p.z - crownCenter.z) * scale
        };
    };

    auto pickClusterColor = [&]() noexcept -> std::array<float, 3> {
        const std::uint32_t pick = xorshift32(rng) % 100u;
        const std::size_t idx = (pick < 42u) ? 0u : ((pick < 70u) ? 1u : ((pick < 88u) ? 2u : 3u));
        return hexToLinearRgb(palette.hex_colors[idx]);
    };

    // Sample position along the curving trunk for limb attachment
    auto trunkPointAt = [&](float t) noexcept -> std::pair<Vec3, float> {
        t = std::clamp(t, 0.0f, 1.0f);
        const float sCurve = std::sin(t * kPi) * 0.45f;
        return {
            Vec3{bendX * (t * t) + swayX * sCurve, trunkTopY * t, bendZ * (t * t) + swayZ * sCurve},
            baseRadius * (1.0f - 0.72f * std::pow(t, 0.85f))
        };
    };

    // 2. 6-7 wide-spreading primary limbs (including 1-2 lower lateral scaffold limbs) forming a rounded maple dome
    const int limbCount = 6 + static_cast<int>(xorshift32(rng) % 2u); // 6..7
    const float baseAzimuthOffset = rand01(rng) * kTwoPi;
    const float fullnessFactor = randRange(rng, 0.86f, 1.12f) * std::clamp(totalHeight / 8.0f, 0.85f, 1.18f);

    auto recordAnchor = [&](const Vec3& p) {
        out.leaf_spawn_anchors.push_back({p.x, p.y, p.z});
    };

    for (int li = 0; li < limbCount; ++li) {
        const bool isLowerLateral = (li < 2);
        const float fracLi = static_cast<float>(li) / static_cast<float>(limbCount);
        const float minAttachT = std::clamp(crownBaseY / trunkTopY, 0.44f, 0.62f);
        const float attachT = std::clamp(
            minAttachT + fracLi * (0.96f - minAttachT) + randRange(rng, -0.04f, 0.04f),
            minAttachT,
            0.97f
        );
        const auto [startP, parentR] = trunkPointAt(attachT);
        const float azim = baseAzimuthOffset + static_cast<float>(li) * (kTwoPi / static_cast<float>(limbCount)) + randRange(rng, -0.32f, 0.32f);
        // Broader outward branching angles: lower laterals ~60-76 deg, upper primary limbs ~40-66 deg off vertical
        const float tilt = isLowerLateral
            ? randRange(rng, 1.05f, 1.32f)
            : randRange(rng, 0.70f, 1.15f);
        const float limbLen = totalHeight * (isLowerLateral ? randRange(rng, 0.36f, 0.46f) : randRange(rng, 0.34f, 0.45f));

        const Vec3 limbDir = normalizeOr(
            {std::cos(azim) * std::sin(tilt), std::cos(tilt), std::sin(azim) * std::sin(tilt)},
            {0.0f, 1.0f, 0.0f}
        );

        std::vector<Vec3> limbPts;
        std::vector<float> limbRadii;
        constexpr int kLimbSegs = 4;
        limbPts.reserve(kLimbSegs + 1);
        limbRadii.reserve(kLimbSegs + 1);
        const float limbBaseR = std::max(0.042f, parentR * randRange(rng, 0.54f, 0.70f));
        // Gentle outward arch with a slight upward tip curl to build a classic rounded dome
        const Vec3 archDrift{std::cos(azim) * 0.42f, 0.22f, std::sin(azim) * 0.42f};
        for (int si = 0; si <= kLimbSegs; ++si) {
            const float u = static_cast<float>(si) / static_cast<float>(kLimbSegs);
            Vec3 p = startP + limbDir * (limbLen * u) + archDrift * (u * u * 0.60f);
            if (si == kLimbSegs) {
                p = shapeToCrownEnvelope(p, 0.78f, 1.02f);
            }
            limbPts.push_back(p);
            limbRadii.push_back(limbBaseR * (1.0f - 0.72f * u));
        }
        appendTaperedTube(
            out.bark_vertices,
            out.bark_indices,
            out.bounds,
            limbPts,
            limbRadii,
            5u,
            false,
            true,
            barkDark,
            barkLight,
            rng
        );

        // Balanced foliage spray near primary limb tip (outer dome shell)
        const int tipLeaves = static_cast<int>(std::lround(randRange(rng, 22.0f, 32.0f) * fullnessFactor));
        appendMapleLeafSprig(
            out.foliage_vertices,
            out.foliage_indices,
            out.bounds,
            limbPts.back(),
            crownCenter,
            tipLeaves,
            randRange(rng, 0.46f, 0.66f),
            pickClusterColor,
            rng
        );
        recordAnchor(limbPts.back());

        // 3 secondary twigs fanning outward & slightly upward off each primary limb
        const int twigCount = 3;
        for (int wi = 0; wi < twigCount; ++wi) {
            const float uBranch = std::clamp(0.34f + 0.22f * static_cast<float>(wi) + randRange(rng, -0.05f, 0.05f), 0.28f, 0.88f);
            const float fIdx = uBranch * static_cast<float>(kLimbSegs);
            const std::size_t i0 = std::min<std::size_t>(static_cast<std::size_t>(fIdx), kLimbSegs - 1);
            const float frac = fIdx - static_cast<float>(i0);
            const Vec3 tStart = limbPts[i0] + (limbPts[i0 + 1] - limbPts[i0]) * frac;
            const float tParentR = limbRadii[i0] + (limbRadii[i0 + 1] - limbRadii[i0]) * frac;

            const float sideAz = azim + ((wi % 2 == 0) ? 1.0f : -1.0f) * randRange(rng, 0.62f, 1.42f);
            const float tTilt = randRange(rng, 0.56f, 1.24f);
            const float twigLen = limbLen * randRange(rng, 0.42f, 0.62f);
            const Vec3 twigDir = normalizeOr(
                {std::cos(sideAz) * std::sin(tTilt), std::cos(tTilt), std::sin(sideAz) * std::sin(tTilt)},
                {0.0f, 1.0f, 0.0f}
            );
            const Vec3 tMid = shapeToCrownEnvelope(
                tStart + twigDir * (twigLen * 0.52f) + Vec3{0.0f, 0.10f, 0.0f},
                0.55f,
                0.96f
            );
            const Vec3 tEnd = shapeToCrownEnvelope(
                tStart + twigDir * twigLen + Vec3{0.0f, 0.18f, 0.0f},
                0.76f,
                1.04f
            );
            std::vector<Vec3> twigPts{tStart, tMid, tEnd};
            std::vector<float> twigRadii{
                std::max(0.022f, tParentR * 0.65f),
                std::max(0.015f, tParentR * 0.40f),
                0.010f
            };
            appendTaperedTube(
                out.bark_vertices,
                out.bark_indices,
                out.bounds,
                twigPts,
                twigRadii,
                4u,
                false,
                true,
                barkDark,
                barkLight,
                rng
            );

            // Outer-shell & mid-branch maple-leaf sprays
            const int twigTipLeaves = static_cast<int>(std::lround(randRange(rng, 18.0f, 28.0f) * fullnessFactor));
            appendMapleLeafSprig(
                out.foliage_vertices,
                out.foliage_indices,
                out.bounds,
                twigPts.back(),
                crownCenter,
                twigTipLeaves,
                randRange(rng, 0.40f, 0.60f),
                pickClusterColor,
                rng
            );
            recordAnchor(twigPts.back());

            const int midLeaves = static_cast<int>(std::lround(randRange(rng, 12.0f, 18.0f) * fullnessFactor));
            appendMapleLeafSprig(
                out.foliage_vertices,
                out.foliage_indices,
                out.bounds,
                twigPts[1],
                crownCenter,
                midLeaves,
                randRange(rng, 0.34f, 0.50f),
                pickClusterColor,
                rng
            );

            // 2 fine tertiary twiglets branching outward to fill the rounded silhouette
            for (int ti = 0; ti < 2; ++ti) {
                const float subAz = sideAz + ((ti == 0) ? 1.0f : -1.0f) * randRange(rng, 0.65f, 1.35f);
                const float subTilt = randRange(rng, 0.52f, 1.26f);
                const float subLen = twigLen * randRange(rng, 0.44f, 0.64f);
                const Vec3 subDir = normalizeOr(
                    {std::cos(subAz) * std::sin(subTilt), std::cos(subTilt), std::sin(subAz) * std::sin(subTilt)},
                    {0.0f, 1.0f, 0.0f}
                );
                const Vec3 subStart = twigPts[1];
                const Vec3 subEnd = shapeToCrownEnvelope(
                    subStart + subDir * subLen + Vec3{0.0f, 0.08f, 0.0f},
                    0.74f,
                    1.04f
                );
                std::vector<Vec3> subPts{subStart, subEnd};
                std::vector<float> subRadii{std::max(0.012f, twigRadii[1] * 0.72f), 0.007f};
                appendTaperedTube(
                    out.bark_vertices,
                    out.bark_indices,
                    out.bounds,
                    subPts,
                    subRadii,
                    4u,
                    false,
                    true,
                    barkDark,
                    barkLight,
                    rng
                );

                const int subLeaves = static_cast<int>(std::lround(randRange(rng, 14.0f, 22.0f) * fullnessFactor));
                appendMapleLeafSprig(
                    out.foliage_vertices,
                    out.foliage_indices,
                    out.bounds,
                    subEnd,
                    crownCenter,
                    subLeaves,
                    randRange(rng, 0.34f, 0.50f),
                    pickClusterColor,
                    rng
                );
                recordAnchor(subEnd);
            }
        }
    }

    // 3. Upper dome crown leader & rounded cap (broad dome top, not a sharp point)
    const Vec3 leaderTop = shapeToCrownEnvelope(
        trunkPts.back() + Vec3{bendX * 0.15f, (totalHeight - trunkTopY) * 0.92f, bendZ * 0.15f},
        0.78f,
        0.98f
    );
    std::vector<Vec3> leaderPts{
        trunkPts.back(),
        trunkPts.back() + (leaderTop - trunkPts.back()) * 0.5f,
        leaderTop
    };
    std::vector<float> leaderRadii{
        trunkRadii.back(),
        trunkRadii.back() * 0.55f,
        0.016f
    };
    appendTaperedTube(
        out.bark_vertices,
        out.bark_indices,
        out.bounds,
        leaderPts,
        leaderRadii,
        4u,
        false,
        true,
        barkDark,
        barkLight,
        rng
    );
    appendMapleLeafSprig(
        out.foliage_vertices,
        out.foliage_indices,
        out.bounds,
        leaderTop,
        crownCenter,
        static_cast<int>(std::lround(randRange(rng, 30.0f, 44.0f) * fullnessFactor)),
        randRange(rng, 0.55f, 0.80f),
        pickClusterColor,
        rng
    );
    recordAnchor(leaderTop);
    appendMapleLeafSprig(
        out.foliage_vertices,
        out.foliage_indices,
        out.bounds,
        leaderPts[1],
        crownCenter,
        static_cast<int>(std::lround(randRange(rng, 24.0f, 34.0f) * fullnessFactor)),
        randRange(rng, 0.50f, 0.72f),
        pickClusterColor,
        rng
    );
    recordAnchor(leaderPts[1]);

    // 3-4 short arching upper cap shoots around the leader to round off the top of the dome
    const int capShoots = 3 + static_cast<int>(xorshift32(rng) % 2u);
    for (int ci = 0; ci < capShoots; ++ci) {
        const float capAz = baseAzimuthOffset + 0.55f + static_cast<float>(ci) * (kTwoPi / static_cast<float>(capShoots));
        const float capTilt = randRange(rng, 0.58f, 0.96f);
        const float capLen = totalHeight * randRange(rng, 0.22f, 0.30f);
        const Vec3 capDir = normalizeOr(
            {std::cos(capAz) * std::sin(capTilt), std::cos(capTilt), std::sin(capAz) * std::sin(capTilt)},
            {0.0f, 1.0f, 0.0f}
        );
        const Vec3 capEnd = shapeToCrownEnvelope(leaderPts[1] + capDir * capLen, 0.80f, 1.02f);
        appendTaperedTube(
            out.bark_vertices,
            out.bark_indices,
            out.bounds,
            {leaderPts[1], capEnd},
            {std::max(0.014f, leaderRadii[1] * 0.70f), 0.008f},
            4u,
            false,
            true,
            barkDark,
            barkLight,
            rng
        );
        appendMapleLeafSprig(
            out.foliage_vertices,
            out.foliage_indices,
            out.bounds,
            capEnd,
            crownCenter,
            static_cast<int>(std::lround(randRange(rng, 20.0f, 30.0f) * fullnessFactor)),
            randRange(rng, 0.44f, 0.64f),
            pickClusterColor,
            rng
        );
        recordAnchor(capEnd);
    }

    return out;
}

void FallingLeavesSystem::setTreeSources(std::vector<TreeLeafSource> sources) {
    sources_ = std::move(sources);
    tree_shake_accum_.assign(sources_.size(), 0.0f);
    tree_burst_suppress_s_.assign(sources_.size(), 0.0f);
}

void FallingLeavesSystem::reset() noexcept {
    for (auto& leaf : leaves_) {
        leaf = FallingLeaf{};
    }
    std::fill(tree_shake_accum_.begin(), tree_shake_accum_.end(), 0.0f);
    std::fill(tree_burst_suppress_s_.begin(), tree_burst_suppress_s_.end(), 0.0f);
    write_idx_ = 0u;
    active_count_ = 0u;
    spawn_accum_ = 0.0f;
    rng_ = 0x5EED1EA5u;
}

std::size_t FallingLeavesSystem::acquireLeafSlot() noexcept {
    // 1. Prefer any inactive slot.
    for (std::size_t i = 0u; i < kMaxLeaves; ++i) {
        const std::size_t idx = (write_idx_ + i) % kMaxLeaves;
        if (!leaves_[idx].active) {
            write_idx_ = (idx + 1u) % kMaxLeaves;
            return idx;
        }
    }
    // 2. Evict the furthest-along Fading leaf first so airborne burst/wind leaves stay intact.
    std::size_t bestFading = kMaxLeaves;
    float bestFadeProg = -1.0f;
    for (std::size_t i = 0u; i < kMaxLeaves; ++i) {
        if (leaves_[i].state == FallingLeafState::Fading && leaves_[i].fade_timer_s > bestFadeProg) {
            bestFadeProg = leaves_[i].fade_timer_s;
            bestFading = i;
        }
    }
    if (bestFading < kMaxLeaves) {
        write_idx_ = (bestFading + 1u) % kMaxLeaves;
        return bestFading;
    }
    // 3. Otherwise evict the oldest Resting leaf on the ground.
    std::size_t bestResting = kMaxLeaves;
    float bestRestProg = -1.0f;
    for (std::size_t i = 0u; i < kMaxLeaves; ++i) {
        if (leaves_[i].state == FallingLeafState::Resting && leaves_[i].rest_timer_s > bestRestProg) {
            bestRestProg = leaves_[i].rest_timer_s;
            bestResting = i;
        }
    }
    if (bestResting < kMaxLeaves) {
        write_idx_ = (bestResting + 1u) % kMaxLeaves;
        return bestResting;
    }
    // 4. Fallback: ring-buffer overwrite.
    const std::size_t idx = write_idx_;
    write_idx_ = (write_idx_ + 1u) % kMaxLeaves;
    return idx;
}

void FallingLeavesSystem::emitImpactBurst(
    std::size_t treeIndex,
    const std::array<float, 3>& pushDirXZ,
    float impactSpeedMps,
    const WindState& wind
) noexcept {
    if (treeIndex >= sources_.size()) {
        return;
    }
    const auto& src = sources_[treeIndex];
    if (src.local_anchors.empty() || src.palette_linear.empty()) {
        return;
    }
    const float speed = std::max(0.0f, std::isfinite(impactSpeedMps) ? impactSpeedMps : 0.0f);
    if (speed < 1.0f) {
        return;
    }
    // Smooth impact-speed -> burst count curve:
    // ~10-25 leaves at 2.0-3.5 m/s, ~50-80 at 5-8 m/s, capped cleanly at 100 at 10+ m/s.
    const float t = std::clamp((speed - 1.2f) / 8.8f, 0.0f, 1.0f);
    const float smooth = t * t * (3.0f - 2.0f * t);
    const int burstCount = static_cast<int>(std::lround(10.0f + smooth * 90.0f));
    const float impactScale = 0.45f + 0.95f * smooth;

    if (treeIndex < tree_burst_suppress_s_.size()) {
        tree_burst_suppress_s_[treeIndex] = 0.35f;
    }

    const float pLen = std::hypot(pushDirXZ[0], pushDirXZ[2]);
    const float pDirX = (pLen > 1.0e-4f) ? (pushDirXZ[0] / pLen) : 1.0f;
    const float pDirZ = (pLen > 1.0e-4f) ? (pushDirXZ[2] / pLen) : 0.0f;
    const float windVx = std::isfinite(wind.effective_velocity_mps[0]) ? wind.effective_velocity_mps[0] : 0.0f;
    const float windVz = std::isfinite(wind.effective_velocity_mps[2]) ? wind.effective_velocity_mps[2] : 0.0f;
    const float cy = std::cos(src.yaw_rad);
    const float sy = std::sin(src.yaw_rad);

    for (int bi = 0; bi < burstCount; ++bi) {
        const auto& loc = src.local_anchors[static_cast<std::size_t>(xorshift32(rng_)) % src.local_anchors.size()];
        const float wx = src.world_position[0] + loc[0] * cy + loc[2] * sy;
        const float wy = src.world_position[1] + loc[1];
        const float wz = src.world_position[2] - loc[0] * sy + loc[2] * cy;

        const float scatterAng = rand01(rng_) * kTwoPi;
        const float scatterSpd = randRange(rng_, 0.6f, 2.2f) * impactScale;
        const float pushSpd = randRange(rng_, 1.0f, 3.2f) * impactScale;

        FallingLeaf& leaf = leaves_[acquireLeafSlot()];
        leaf.active = true;
        leaf.state = FallingLeafState::Airborne;
        leaf.pos = {
            wx + randRange(rng_, -0.65f, 0.65f),
            wy + randRange(rng_, -0.45f, 0.45f),
            wz + randRange(rng_, -0.65f, 0.65f)
        };
        leaf.vel = {
            pDirX * pushSpd + std::cos(scatterAng) * scatterSpd + windVx * 0.25f,
            randRange(rng_, 0.35f, 1.85f) * impactScale,
            pDirZ * pushSpd + std::sin(scatterAng) * scatterSpd + windVz * 0.25f
        };
        leaf.rot_rad = {
            randRange(rng_, -0.9f, 0.9f),
            rand01(rng_) * kTwoPi,
            randRange(rng_, -0.9f, 0.9f)
        };
        leaf.ang_vel_rad_s = {
            randRange(rng_, -5.5f, 5.5f),
            randRange(rng_, -4.5f, 4.5f),
            randRange(rng_, -5.5f, 5.5f)
        };
        leaf.flutter_phase = rand01(rng_) * kTwoPi;
        leaf.flutter_freq = randRange(rng_, 2.6f, 4.8f);
        leaf.flutter_amp = randRange(rng_, 0.36f, 0.72f);
        leaf.scale_m = randRange(rng_, 0.11f, 0.19f);
        const auto& col = src.palette_linear[static_cast<std::size_t>(xorshift32(rng_)) % src.palette_linear.size()];
        const float bright = randRange(rng_, 0.88f, 1.20f);
        leaf.color_linear = {
            std::clamp(col[0] * bright, 0.0f, 1.0f),
            std::clamp(col[1] * bright, 0.0f, 1.0f),
            std::clamp(col[2] * bright, 0.0f, 1.0f)
        };
        leaf.rest_timer_s = 0.0f;
        leaf.rest_duration_s = randRange(rng_, 3.0f, 8.0f);
        leaf.fade_timer_s = 0.0f;
        leaf.fade_duration_s = 1.5f;
        leaf.scale_fade = 1.0f;
        leaf.terminal_fall_mps = randRange(rng_, 0.62f, 1.05f);
    }
}

void FallingLeavesSystem::emitMotionShed(
    std::size_t treeIndex,
    float bendAngularVelRadS,
    const std::array<float, 3>& pushDirXZ,
    float deltaSeconds,
    const WindState& wind
) noexcept {
    if (treeIndex >= sources_.size() || !std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f ||
        !std::isfinite(bendAngularVelRadS)) {
        return;
    }
    if (treeIndex < tree_burst_suppress_s_.size() && tree_burst_suppress_s_[treeIndex] > 0.0f) {
        return;
    }
    const auto& src = sources_[treeIndex];
    if (src.local_anchors.empty() || src.palette_linear.empty()) {
        return;
    }
    const float omega = std::abs(bendAngularVelRadS);
    constexpr float kDeadzoneRadS = 0.045f;
    if (omega <= kDeadzoneRadS) {
        return;
    }
    // Smooth capped shedding rate driven by trunk angular velocity (push or spring-back release).
    const float ex = omega - kDeadzoneRadS;
    const float ratePerSec = std::min(38.0f, ex * 26.0f + ex * ex * 18.0f);
    const float dt = std::min(deltaSeconds, 0.10f);
    if (treeIndex >= tree_shake_accum_.size()) {
        return;
    }
    tree_shake_accum_[treeIndex] += ratePerSec * dt;
    int spawns = static_cast<int>(tree_shake_accum_[treeIndex]);
    if (spawns <= 0) {
        return;
    }
    tree_shake_accum_[treeIndex] -= static_cast<float>(spawns);
    spawns = std::min(spawns, 5);

    // Follow actual canopy whip direction (+pushDir while flexing, -pushDir during spring-back).
    const float whipSign = (bendAngularVelRadS >= 0.0f) ? 1.0f : -1.0f;
    const float pLen = std::hypot(pushDirXZ[0], pushDirXZ[2]);
    const float wDirX = ((pLen > 1.0e-4f) ? (pushDirXZ[0] / pLen) : 1.0f) * whipSign;
    const float wDirZ = ((pLen > 1.0e-4f) ? (pushDirXZ[2] / pLen) : 0.0f) * whipSign;
    const float whipStrength = std::clamp(0.35f + omega * 0.85f, 0.35f, 1.35f);
    const float windVx = std::isfinite(wind.effective_velocity_mps[0]) ? wind.effective_velocity_mps[0] : 0.0f;
    const float windVz = std::isfinite(wind.effective_velocity_mps[2]) ? wind.effective_velocity_mps[2] : 0.0f;
    const float cy = std::cos(src.yaw_rad);
    const float sy = std::sin(src.yaw_rad);

    for (int si = 0; si < spawns; ++si) {
        const auto& loc = src.local_anchors[static_cast<std::size_t>(xorshift32(rng_)) % src.local_anchors.size()];
        const float wx = src.world_position[0] + loc[0] * cy + loc[2] * sy;
        const float wy = src.world_position[1] + loc[1];
        const float wz = src.world_position[2] - loc[0] * sy + loc[2] * cy;

        const float scatterAng = rand01(rng_) * kTwoPi;
        const float scatterSpd = randRange(rng_, 0.25f, 1.10f) * whipStrength;
        const float whipSpd = randRange(rng_, 0.50f, 1.60f) * whipStrength;

        FallingLeaf& leaf = leaves_[acquireLeafSlot()];
        leaf.active = true;
        leaf.state = FallingLeafState::Airborne;
        leaf.pos = {
            wx + randRange(rng_, -0.55f, 0.55f),
            wy + randRange(rng_, -0.40f, 0.40f),
            wz + randRange(rng_, -0.55f, 0.55f)
        };
        leaf.vel = {
            wDirX * whipSpd + std::cos(scatterAng) * scatterSpd + windVx * 0.30f,
            randRange(rng_, 0.15f, 0.95f) * whipStrength,
            wDirZ * whipSpd + std::sin(scatterAng) * scatterSpd + windVz * 0.30f
        };
        leaf.rot_rad = {
            randRange(rng_, -0.8f, 0.8f),
            rand01(rng_) * kTwoPi,
            randRange(rng_, -0.8f, 0.8f)
        };
        leaf.ang_vel_rad_s = {
            randRange(rng_, -4.4f, 4.4f),
            randRange(rng_, -3.6f, 3.6f),
            randRange(rng_, -4.4f, 4.4f)
        };
        leaf.flutter_phase = rand01(rng_) * kTwoPi;
        leaf.flutter_freq = randRange(rng_, 2.5f, 4.6f);
        leaf.flutter_amp = randRange(rng_, 0.34f, 0.70f);
        leaf.scale_m = randRange(rng_, 0.11f, 0.19f);
        const auto& col = src.palette_linear[static_cast<std::size_t>(xorshift32(rng_)) % src.palette_linear.size()];
        const float bright = randRange(rng_, 0.88f, 1.20f);
        leaf.color_linear = {
            std::clamp(col[0] * bright, 0.0f, 1.0f),
            std::clamp(col[1] * bright, 0.0f, 1.0f),
            std::clamp(col[2] * bright, 0.0f, 1.0f)
        };
        leaf.rest_timer_s = 0.0f;
        leaf.rest_duration_s = randRange(rng_, 3.0f, 8.0f);
        leaf.fade_timer_s = 0.0f;
        leaf.fade_duration_s = 1.5f;
        leaf.scale_fade = 1.0f;
        leaf.terminal_fall_mps = randRange(rng_, 0.62f, 1.05f);
    }
}

void FallingLeavesSystem::update(
    float deltaSeconds,
    const WindState& wind,
    std::span<const std::uint8_t> treeStandingMask,
    const TerrainData* terrain,
    const SnowAccumulationSystem* snowSystem,
    const LagoonIceSystem* iceSystem
) noexcept {
    if (!std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        return;
    }
    const float dt = std::min(deltaSeconds, 0.10f);
    for (float& s : tree_burst_suppress_s_) {
        if (s > 0.0f) {
            s = std::max(0.0f, s - dt);
        }
    }
    const float windSpeed = std::max(0.0f, std::isfinite(wind.effective_speed_mps) ? wind.effective_speed_mps : 0.0f);
    const float windVx = std::isfinite(wind.effective_velocity_mps[0]) ? wind.effective_velocity_mps[0] : 0.0f;
    const float windVz = std::isfinite(wind.effective_velocity_mps[2]) ? wind.effective_velocity_mps[2] : 0.0f;
    const float dirLen = std::hypot(wind.direction_xz[0], wind.direction_xz[1]);
    const float wDirX = (dirLen > 1.0e-4f) ? (wind.direction_xz[0] / dirLen) : 1.0f;
    const float wDirZ = (dirLen > 1.0e-4f) ? (wind.direction_xz[1] / dirLen) : 0.0f;
    const float perpX = -wDirZ;
    const float perpZ = wDirX;

    // 1. Spawn falling leaves periodically from standing tree canopy anchors.
    // Smoothly bounded wind response (smoothstep from 0.5 m/s to 12.0 m/s, capped at 16 leaves/s).
    if (!sources_.empty()) {
        const float wt = std::clamp((windSpeed - 0.5f) / 11.5f, 0.0f, 1.0f);
        const float smoothWind = wt * wt * (3.0f - 2.0f * wt);
        const float spawnRatePerSec = 1.6f + smoothWind * 14.4f;
        spawn_accum_ += spawnRatePerSec * dt;
        int spawns = static_cast<int>(spawn_accum_);
        if (spawns > 0) {
            spawn_accum_ -= static_cast<float>(spawns);
            spawns = std::min(spawns, 4);
            for (int si = 0; si < spawns; ++si) {
                const std::size_t treeIdx = static_cast<std::size_t>(xorshift32(rng_)) % sources_.size();
                if (treeIdx < treeStandingMask.size() && !treeStandingMask[treeIdx]) {
                    continue;
                }
                const auto& src = sources_[treeIdx];
                if (src.local_anchors.empty() || src.palette_linear.empty()) {
                    continue;
                }
                const auto& loc = src.local_anchors[static_cast<std::size_t>(xorshift32(rng_)) % src.local_anchors.size()];
                const float cy = std::cos(src.yaw_rad);
                const float sy = std::sin(src.yaw_rad);
                const float wx = src.world_position[0] + loc[0] * cy + loc[2] * sy;
                const float wy = src.world_position[1] + loc[1];
                const float wz = src.world_position[2] - loc[0] * sy + loc[2] * cy;

                FallingLeaf& leaf = leaves_[acquireLeafSlot()];

                leaf.active = true;
                leaf.state = FallingLeafState::Airborne;
                leaf.pos = {
                    wx + randRange(rng_, -0.25f, 0.25f),
                    wy + randRange(rng_, -0.15f, 0.15f),
                    wz + randRange(rng_, -0.25f, 0.25f)
                };
                leaf.vel = {
                    windVx * 0.35f + randRange(rng_, -0.20f, 0.20f),
                    randRange(rng_, -0.25f, 0.05f),
                    windVz * 0.35f + randRange(rng_, -0.20f, 0.20f)
                };
                leaf.rot_rad = {
                    randRange(rng_, -0.6f, 0.6f),
                    rand01(rng_) * kTwoPi,
                    randRange(rng_, -0.6f, 0.6f)
                };
                leaf.ang_vel_rad_s = {
                    randRange(rng_, -2.8f, 2.8f),
                    randRange(rng_, -2.4f, 2.4f),
                    randRange(rng_, -2.8f, 2.8f)
                };
                leaf.flutter_phase = rand01(rng_) * kTwoPi;
                leaf.flutter_freq = randRange(rng_, 2.4f, 4.4f);
                leaf.flutter_amp = randRange(rng_, 0.32f, 0.68f);
                leaf.scale_m = randRange(rng_, 0.11f, 0.19f);
                const auto& col = src.palette_linear[static_cast<std::size_t>(xorshift32(rng_)) % src.palette_linear.size()];
                const float bright = randRange(rng_, 0.88f, 1.18f);
                leaf.color_linear = {
                    std::clamp(col[0] * bright, 0.0f, 1.0f),
                    std::clamp(col[1] * bright, 0.0f, 1.0f),
                    std::clamp(col[2] * bright, 0.0f, 1.0f)
                };
                leaf.rest_timer_s = 0.0f;
                leaf.rest_duration_s = randRange(rng_, 3.0f, 8.0f);
                leaf.fade_timer_s = 0.0f;
                leaf.fade_duration_s = 1.5f;
                leaf.scale_fade = 1.0f;
                leaf.terminal_fall_mps = randRange(rng_, 0.62f, 1.05f);
            }
        }
    }

    auto sampleSurfaceY = [&](float x, float z) noexcept -> float {
        float y = (terrain && terrain->isValid()) ? terrain->sampleHeight(x, z) : 0.0f;
        if (snowSystem != nullptr) {
            const auto s = snowSystem->sampleAt(x, z, iceSystem);
            if (s.on_open_water && iceSystem != nullptr) {
                y = std::max(y, iceSystem->config().water_level_y);
            } else if (s.on_ice && iceSystem != nullptr) {
                y = std::max(y, iceSystem->config().water_level_y) + s.effective_depth_m;
            } else {
                y += s.effective_depth_m;
            }
        }
        return y;
    };

    // 2. Step airborne motion, landing alignment, resting, and fade-out.
    std::size_t live = 0u;
    const float dragAlpha = std::exp(-1.65f * dt);
    for (auto& leaf : leaves_) {
        if (!leaf.active) {
            continue;
        }
        if (leaf.state == FallingLeafState::Airborne) {
            leaf.flutter_phase += leaf.flutter_freq * dt;
            const float flutterLat = std::sin(leaf.flutter_phase) * leaf.flutter_amp;
            const float flutterUp = std::cos(leaf.flutter_phase * 2.0f) * 0.22f;

            // Approach wind drift horizontally + gentle gravity down to terminal fall speed
            const float targetVx = windVx * 0.92f + perpX * flutterLat;
            const float targetVz = windVz * 0.92f + perpZ * flutterLat;
            leaf.vel[0] = leaf.vel[0] * dragAlpha + targetVx * (1.0f - dragAlpha);
            leaf.vel[2] = leaf.vel[2] * dragAlpha + targetVz * (1.0f - dragAlpha);
            leaf.vel[1] += (-1.85f + flutterUp) * dt;
            leaf.vel[1] = std::max(leaf.vel[1], -leaf.terminal_fall_mps);

            leaf.pos[0] += leaf.vel[0] * dt;
            leaf.pos[1] += leaf.vel[1] * dt;
            leaf.pos[2] += leaf.vel[2] * dt;

            leaf.rot_rad[0] += (leaf.ang_vel_rad_s[0] + std::sin(leaf.flutter_phase) * 0.9f) * dt;
            leaf.rot_rad[1] += leaf.ang_vel_rad_s[1] * dt;
            leaf.rot_rad[2] += (leaf.ang_vel_rad_s[2] + std::cos(leaf.flutter_phase) * 0.8f) * dt;

            const float surfY = sampleSurfaceY(leaf.pos[0], leaf.pos[2]);
            if (leaf.pos[1] <= surfY + 0.018f) {
                leaf.pos[1] = surfY + 0.018f;
                leaf.vel = {0.0f, 0.0f, 0.0f};
                leaf.ang_vel_rad_s = {0.0f, 0.0f, 0.0f};
                // Align roughly flat to local terrain/snow slope
                constexpr float kEps = 0.25f;
                const float dHx = (sampleSurfaceY(leaf.pos[0] + kEps, leaf.pos[2]) -
                                   sampleSurfaceY(leaf.pos[0] - kEps, leaf.pos[2])) / (2.0f * kEps);
                const float dHz = (sampleSurfaceY(leaf.pos[0], leaf.pos[2] + kEps) -
                                   sampleSurfaceY(leaf.pos[0], leaf.pos[2] - kEps)) / (2.0f * kEps);
                const float cy = std::cos(leaf.rot_rad[1]);
                const float sy = std::sin(leaf.rot_rad[1]);
                const float localSlopeX = dHx * cy - dHz * sy;
                const float localSlopeZ = dHx * sy + dHz * cy;
                // Leaf lies flat when pitch ~ pi/2 around X (blade lies in XZ plane)
                leaf.rot_rad[0] = (kPi * 0.5f) - std::atan(localSlopeZ) + randRange(rng_, -0.08f, 0.08f);
                leaf.rot_rad[2] = std::atan(localSlopeX) + randRange(rng_, -0.08f, 0.08f);
                leaf.state = FallingLeafState::Resting;
                leaf.rest_timer_s = 0.0f;
            }
        } else if (leaf.state == FallingLeafState::Resting) {
            leaf.rest_timer_s += dt;
            if (leaf.rest_timer_s >= leaf.rest_duration_s) {
                leaf.state = FallingLeafState::Fading;
                leaf.fade_timer_s = 0.0f;
            }
        } else {
            leaf.fade_timer_s += dt;
            const float t = std::clamp(leaf.fade_timer_s / std::max(0.05f, leaf.fade_duration_s), 0.0f, 1.0f);
            leaf.scale_fade = 1.0f - t * t;
            if (t >= 1.0f) {
                leaf.active = false;
                leaf.scale_fade = 0.0f;
                continue;
            }
        }
        ++live;
    }
    active_count_ = live;
}

void FallingLeavesSystem::buildBatchedMesh(
    std::vector<assets::AssetVertex>& outVertices,
    std::vector<std::uint32_t>& outIndices
) const {
    outVertices.clear();
    outIndices.clear();
    if (active_count_ == 0u) {
        return;
    }
    outVertices.reserve(active_count_ * kVertsPerLeaf);
    outIndices.reserve(active_count_ * kIndicesPerLeaf);

    struct LeafPt {
        float u;
        float v;
        float w;
        float shade;
    };
    static constexpr std::array<LeafPt, 11> kMapleShape{{
        { 0.00f, 0.34f, -0.025f, 0.84f},
        { 0.00f, 0.08f,  0.010f, 0.80f},
        { 0.38f, 0.16f,  0.055f, 0.96f},
        { 0.20f, 0.31f,  0.010f, 0.88f},
        { 0.50f, 0.57f,  0.090f, 1.08f},
        { 0.20f, 0.62f,  0.012f, 0.90f},
        { 0.00f, 1.00f,  0.035f, 1.12f},
        {-0.20f, 0.62f,  0.012f, 0.90f},
        {-0.50f, 0.57f,  0.090f, 1.08f},
        {-0.20f, 0.31f,  0.010f, 0.88f},
        {-0.38f, 0.16f,  0.055f, 0.96f}
    }};

    for (const auto& leaf : leaves_) {
        if (!leaf.active || leaf.scale_fade <= 0.01f) {
            continue;
        }
        const float effSize = leaf.scale_m * leaf.scale_fade;
        const float cx = std::cos(leaf.rot_rad[0]), sx = std::sin(leaf.rot_rad[0]);
        const float cy = std::cos(leaf.rot_rad[1]), sy = std::sin(leaf.rot_rad[1]);
        const float cz = std::cos(leaf.rot_rad[2]), sz = std::sin(leaf.rot_rad[2]);
        // R = Ry * Rx * Rz
        const Vec3 right{
            cy * cz + sy * sx * sz,
            cx * sz,
            -sy * cz + cy * sx * sz
        };
        const Vec3 up{
            -cy * sz + sy * sx * cz,
            cx * cz,
            sy * sz + cy * sx * cz
        };
        const Vec3 faceN = normalizeOr(cross3(right, up), {0.0f, 1.0f, 0.0f});
        const Vec3 softN = (leaf.state == FallingLeafState::Airborne)
            ? normalizeOr(faceN * 0.65f + Vec3{0.0f, 0.35f, 0.0f}, {0.0f, 1.0f, 0.0f})
            : Vec3{0.0f, 1.0f, 0.0f};
        const Vec3 center{leaf.pos[0], leaf.pos[1], leaf.pos[2]};

        const std::uint32_t baseIdx = static_cast<std::uint32_t>(outVertices.size());
        for (const auto& pt : kMapleShape) {
            const float lx = pt.u * effSize;
            const float ly = (pt.v - 0.45f) * effSize;
            const float lz = pt.w * effSize;
            const Vec3 pos = center + right * lx + up * ly + faceN * lz;
            assets::AssetVertex v{};
            v.position[0] = pos.x;
            v.position[1] = pos.y;
            v.position[2] = pos.z;
            v.normal[0] = softN.x;
            v.normal[1] = softN.y;
            v.normal[2] = softN.z;
            v.tangent[0] = right.x;
            v.tangent[1] = right.y;
            v.tangent[2] = right.z;
            v.tangent[3] = 1.0f;
            v.texcoord0[0] = pt.u + 0.5f;
            v.texcoord0[1] = pt.v;
            v.color0[0] = std::clamp(leaf.color_linear[0] * pt.shade, 0.0f, 1.0f);
            v.color0[1] = std::clamp(leaf.color_linear[1] * pt.shade, 0.0f, 1.0f);
            v.color0[2] = std::clamp(leaf.color_linear[2] * pt.shade, 0.0f, 1.0f);
            v.color0[3] = 1.0f;
            outVertices.push_back(v);
        }
        for (std::uint32_t si = 0; si < 10u; ++si) {
            outIndices.push_back(baseIdx + 0u);
            outIndices.push_back(baseIdx + 1u + si);
            outIndices.push_back(baseIdx + 1u + ((si + 1u) % 10u));
        }
    }
}

} // namespace offroad::world
