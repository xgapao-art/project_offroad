#include "vehicle/WheelTreadBaker.hpp"

#include "renderer/MaterialTextureManager.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

namespace offroad::vehicle {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

struct DecodedRgba {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> pixels;
};

bool decodePngRgba(const std::vector<std::uint8_t>& bytes, DecodedRgba& out) {
    std::string ignoredError;
    return offroad::renderer::decodePngRgba8(
        bytes,
        out.width,
        out.height,
        out.pixels,
        ignoredError
    );
}

struct BandTri {
    std::array<float, 3> u{};
    std::array<float, 3> v{};
    std::array<float, 3> val{};
    std::array<float, 3> texU{};
    std::array<float, 3> texV{};
};

float sampleDecodedLuma(const DecodedRgba& img, float u, float v) noexcept {
    if (img.width == 0 || img.height == 0 || img.pixels.size() < static_cast<std::size_t>(img.width) * img.height * 4u) {
        return 0.5f;
    }
    const float fu = u - std::floor(u);
    const float fv = v - std::floor(v);
    const std::uint32_t ix = std::min(img.width - 1u, static_cast<std::uint32_t>(fu * static_cast<float>(img.width)));
    const std::uint32_t iy = std::min(img.height - 1u, static_cast<std::uint32_t>(fv * static_cast<float>(img.height)));
    const std::size_t off = (static_cast<std::size_t>(iy) * img.width + ix) * 4u;
    const float r = static_cast<float>(img.pixels[off + 0]) / 255.0f;
    const float g = static_cast<float>(img.pixels[off + 1]) / 255.0f;
    const float b = static_cast<float>(img.pixels[off + 2]) / 255.0f;
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

} // namespace

BakedWheelTreadMap bakeWheelTreadHeightMap(
    const offroad::assets::Asset& asset,
    std::string_view wheelNodeName
) {
    BakedWheelTreadMap out{};
    constexpr std::size_t kW = BakedWheelTreadMap::kWidth;
    constexpr std::size_t kH = BakedWheelTreadMap::kHeight;
    out.pixels.assign(kW * kH, 128u);

    const offroad::assets::AssetMesh* wheelMesh = nullptr;
    for (const auto& node : asset.nodes) {
        if (node.name == wheelNodeName && node.mesh_index.has_value() &&
            *node.mesh_index < asset.meshes.size()) {
            wheelMesh = &asset.meshes[*node.mesh_index];
            break;
        }
    }
    if (!wheelMesh || wheelMesh->primitives.empty()) {
        return out;
    }

    // Pick the tire primitive (largest outer radius, preferring Mat_Tire_* if present)
    const offroad::assets::AssetPrimitive* tirePrim = &wheelMesh->primitives[0];
    float bestScore = -1.0f;
    for (const auto& prim : wheelMesh->primitives) {
        if (prim.vertices.empty()) {
            continue;
        }
        float primRMax = 0.0f;
        for (const auto& v : prim.vertices) {
            primRMax = std::max(primRMax, std::hypot(v.position[1], v.position[2]));
        }
        float bonus = 0.0f;
        if (prim.material_index.has_value() && *prim.material_index < asset.materials.size()) {
            const auto& mName = asset.materials[*prim.material_index].name;
            if (mName.find("Tire") != std::string::npos || mName.find("tire") != std::string::npos) {
                bonus = 10.0f;
            }
        }
        if (primRMax + bonus > bestScore) {
            bestScore = primRMax + bonus;
            tirePrim = &prim;
        }
    }

    if (tirePrim->vertices.size() < 3 || tirePrim->indices.size() < 3) {
        return out;
    }

    float rMax = 0.0f;
    for (const auto& v : tirePrim->vertices) {
        rMax = std::max(rMax, std::hypot(v.position[1], v.position[2]));
    }
    if (rMax <= 0.05f) {
        return out;
    }

    float halfWidth = 0.0f;
    for (const auto& v : tirePrim->vertices) {
        const float r = std::hypot(v.position[1], v.position[2]);
        if (r >= rMax * 0.85f) {
            halfWidth = std::max(halfWidth, std::abs(v.position[0]));
        }
    }
    if (halfWidth <= 0.02f) {
        halfWidth = 0.13f;
    }

    out.outer_radius_m = rMax;
    out.tread_width_m = 2.0f * halfWidth;
    out.circumference_m = kTwoPi * rMax;

    // Collect outer tread-band triangles (excluding sidewall shoulders)
    const float bandMinR = rMax * 0.90f;
    float rMinBand = std::numeric_limits<float>::max();
    float rMaxBand = 0.0f;
    std::vector<BandTri> tris;
    tris.reserve(tirePrim->indices.size() / 3);

    for (std::size_t ii = 0; ii + 2 < tirePrim->indices.size(); ii += 3) {
        const std::uint32_t i0 = tirePrim->indices[ii + 0];
        const std::uint32_t i1 = tirePrim->indices[ii + 1];
        const std::uint32_t i2 = tirePrim->indices[ii + 2];
        if (i0 >= tirePrim->vertices.size() || i1 >= tirePrim->vertices.size() || i2 >= tirePrim->vertices.size()) {
            continue;
        }
        const std::array<const offroad::assets::AssetVertex*, 3> vs{
            &tirePrim->vertices[i0],
            &tirePrim->vertices[i1],
            &tirePrim->vertices[i2]
        };
        std::array<float, 3> rs{};
        bool allOuter = true;
        bool anyInsideWidth = false;
        for (int k = 0; k < 3; ++k) {
            rs[k] = std::hypot(vs[k]->position[1], vs[k]->position[2]);
            if (rs[k] < bandMinR) {
                allOuter = false;
            }
            if (std::abs(vs[k]->position[0]) <= halfWidth * 0.85f) {
                anyInsideWidth = true;
            }
        }
        if (!allOuter || !anyInsideWidth) {
            continue;
        }

        BandTri bt{};
        for (int k = 0; k < 3; ++k) {
            if (std::abs(vs[k]->position[0]) <= halfWidth * 0.85f) {
                rMinBand = std::min(rMinBand, rs[k]);
                rMaxBand = std::max(rMaxBand, rs[k]);
            }
            bt.u[k] = std::clamp(vs[k]->position[0] / (2.0f * halfWidth) + 0.5f, 0.0f, 1.0f);
            float theta = std::atan2(vs[k]->position[2], vs[k]->position[1]);
            if (theta < 0.0f) {
                theta += kTwoPi;
            }
            bt.v[k] = theta / kTwoPi;
            bt.val[k] = rs[k];
            bt.texU[k] = vs[k]->texcoord0[0];
            bt.texV[k] = vs[k]->texcoord0[1];
        }
        // Unwrap triangles crossing the v = 0 / 1 seam
        const float minV = std::min({bt.v[0], bt.v[1], bt.v[2]});
        const float maxV = std::max({bt.v[0], bt.v[1], bt.v[2]});
        if (maxV - minV > 0.5f) {
            for (int k = 0; k < 3; ++k) {
                if (bt.v[k] < 0.5f) {
                    bt.v[k] += 1.0f;
                }
            }
        }
        tris.push_back(bt);
    }

    if (tris.empty()) {
        return out;
    }

    const float reliefRange = rMaxBand - rMinBand;
    DecodedRgba fallbackImg{};
    bool hasFallbackImg = false;
    if (reliefRange < 0.004f && tirePrim->material_index.has_value() &&
        *tirePrim->material_index < asset.materials.size()) {
        const auto& mat = asset.materials[*tirePrim->material_index];
        if (mat.base_color_texture.has_value()) {
            const std::size_t ti = mat.base_color_texture->texture_index;
            if (ti < asset.textures.size() && asset.textures[ti].image_index.has_value()) {
                const std::size_t ii = *asset.textures[ti].image_index;
                if (ii < asset.images.size()) {
                    hasFallbackImg = decodePngRgba(asset.images[ii].encoded_bytes, fallbackImg);
                }
            }
        }
    }
    out.used_texture_fallback = (reliefRange < 0.004f);

    std::vector<float> heightBuf(kW * kH, -1.0f);
    std::vector<bool> covered(kW * kH, false);

    auto edgeFn = [](float ax, float ay, float bx, float by, float cx, float cy) noexcept {
        return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
    };

    for (const auto& bt : tris) {
        const float x0 = bt.u[0] * static_cast<float>(kW);
        const float y0 = bt.v[0] * static_cast<float>(kH);
        const float x1 = bt.u[1] * static_cast<float>(kW);
        const float y1 = bt.v[1] * static_cast<float>(kH);
        const float x2 = bt.u[2] * static_cast<float>(kW);
        const float y2 = bt.v[2] * static_cast<float>(kH);

        const float area = edgeFn(x0, y0, x1, y1, x2, y2);
        if (std::abs(area) < 1.0e-5f) {
            continue;
        }
        const float invArea = 1.0f / area;

        const int minX = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))) - 1);
        const int maxX = std::min(static_cast<int>(kW) - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))) + 1);
        const int minY = static_cast<int>(std::floor(std::min({y0, y1, y2}))) - 1;
        const int maxY = static_cast<int>(std::ceil(std::max({y0, y1, y2}))) + 1;

        for (int iy = minY; iy <= maxY; ++iy) {
            const float py = static_cast<float>(iy) + 0.5f;
            const int wy = ((iy % static_cast<int>(kH)) + static_cast<int>(kH)) % static_cast<int>(kH);
            for (int ix = minX; ix <= maxX; ++ix) {
                const float px = static_cast<float>(ix) + 0.5f;
                const float w0 = edgeFn(x1, y1, x2, y2, px, py) * invArea;
                const float w1 = edgeFn(x2, y2, x0, y0, px, py) * invArea;
                const float w2 = edgeFn(x0, y0, x1, y1, px, py) * invArea;
                if (w0 < -0.02f || w1 < -0.02f || w2 < -0.02f) {
                    continue;
                }
                const float b0 = std::max(0.0f, w0);
                const float b1 = std::max(0.0f, w1);
                const float b2 = std::max(0.0f, w2);
                const float bSum = b0 + b1 + b2;
                if (bSum <= 1.0e-5f) {
                    continue;
                }
                const float ib = 1.0f / bSum;
                float sampleVal = 0.0f;
                if (!out.used_texture_fallback) {
                    sampleVal = (b0 * bt.val[0] + b1 * bt.val[1] + b2 * bt.val[2]) * ib;
                } else if (hasFallbackImg) {
                    const float su = (b0 * bt.texU[0] + b1 * bt.texU[1] + b2 * bt.texU[2]) * ib;
                    const float sv = (b0 * bt.texV[0] + b1 * bt.texV[1] + b2 * bt.texV[2]) * ib;
                    sampleVal = sampleDecodedLuma(fallbackImg, su, sv);
                } else {
                    sampleVal = 0.5f;
                }
                const std::size_t idx = static_cast<std::size_t>(wy) * kW + static_cast<std::size_t>(ix);
                if (!covered[idx] || sampleVal > heightBuf[idx]) {
                    heightBuf[idx] = sampleVal;
                    covered[idx] = true;
                }
            }
        }
    }

    // Fill any tiny uncovered seam texels from covered neighbors
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> nextBuf = heightBuf;
        std::vector<bool> nextCov = covered;
        for (std::size_t y = 0; y < kH; ++y) {
            for (std::size_t x = 0; x < kW; ++x) {
                const std::size_t idx = y * kW + x;
                if (covered[idx]) {
                    continue;
                }
                float sum = 0.0f;
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const std::size_t ny = (y + kH + static_cast<std::size_t>(dy)) % kH;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nxI = static_cast<int>(x) + dx;
                        if (nxI < 0 || nxI >= static_cast<int>(kW)) {
                            continue;
                        }
                        const std::size_t nIdx = ny * kW + static_cast<std::size_t>(nxI);
                        if (covered[nIdx]) {
                            sum += heightBuf[nIdx];
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0) {
                    nextBuf[idx] = sum / static_cast<float>(cnt);
                    nextCov[idx] = true;
                }
            }
        }
        heightBuf.swap(nextBuf);
        covered.swap(nextCov);
    }

    float minV = std::numeric_limits<float>::max();
    float maxV = -std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < kW * kH; ++i) {
        if (covered[i]) {
            minV = std::min(minV, heightBuf[i]);
            maxV = std::max(maxV, heightBuf[i]);
        }
    }
    const float span = std::max(1.0e-5f, maxV - minV);
    for (std::size_t i = 0; i < kW * kH; ++i) {
        const float norm = covered[i] ? std::clamp((heightBuf[i] - minV) / span, 0.0f, 1.0f) : 0.0f;
        out.pixels[i] = static_cast<std::uint8_t>(std::lround(norm * 255.0f));
    }
    return out;
}

BakedWheelTreadMap bakeTrackedTreadHeightMap(
    const offroad::assets::Asset& asset,
    std::string_view trackNodeName
) {
    BakedWheelTreadMap out{};
    constexpr std::size_t kW = BakedWheelTreadMap::kWidth;
    constexpr std::size_t kH = BakedWheelTreadMap::kHeight;
    out.pixels.assign(kW * kH, 128u);
    out.outer_radius_m = 0.0f;

    const offroad::assets::AssetMesh* trackMesh = nullptr;
    for (const auto& node : asset.nodes) {
        if (node.name == trackNodeName && node.mesh_index.has_value() &&
            *node.mesh_index < asset.meshes.size()) {
            trackMesh = &asset.meshes[*node.mesh_index];
            break;
        }
    }
    if (!trackMesh || trackMesh->primitives.empty()) {
        return out;
    }

    const offroad::assets::AssetPrimitive* trackPrim = nullptr;
    for (const auto& prim : trackMesh->primitives) {
        if (prim.vertices.size() >= 3 && prim.indices.size() >= 3) {
            trackPrim = &prim;
            break;
        }
    }
    if (!trackPrim) {
        return out;
    }

    // Derive physical width (X span), ground-contact bottom Y, and UV V span directly from mesh.
    float minX = std::numeric_limits<float>::max();
    float maxX = -std::numeric_limits<float>::max();
    float minY = std::numeric_limits<float>::max();
    float minV = std::numeric_limits<float>::max();
    float maxV = -std::numeric_limits<float>::max();
    for (const auto& v : trackPrim->vertices) {
        minX = std::min(minX, v.position[0]);
        maxX = std::max(maxX, v.position[0]);
        minY = std::min(minY, v.position[1]);
        minV = std::min(minV, v.texcoord0[1]);
        maxV = std::max(maxV, v.texcoord0[1]);
    }
    const float widthM = maxX - minX;
    if (widthM > 0.05f) {
        out.tread_width_m = widthM;
    }

    // Derive dV/ds (UV repeats per meter) along the flat bottom ground-contact run.
    std::vector<float> dvPerM;
    const float bottomYThresh = minY + 0.05f;
    for (std::size_t t = 0; t + 2 < trackPrim->indices.size(); t += 3) {
        const std::uint32_t tri[3]{
            trackPrim->indices[t + 0],
            trackPrim->indices[t + 1],
            trackPrim->indices[t + 2]
        };
        for (int e = 0; e < 3; ++e) {
            const std::uint32_t i = tri[e];
            const std::uint32_t j = tri[(e + 1) % 3];
            if (i >= trackPrim->vertices.size() || j >= trackPrim->vertices.size()) {
                continue;
            }
            const auto& vi = trackPrim->vertices[i];
            const auto& vj = trackPrim->vertices[j];
            if (vi.position[1] <= bottomYThresh && vj.position[1] <= bottomYThresh) {
                const float ds = std::hypot(vj.position[1] - vi.position[1], vj.position[2] - vi.position[2]);
                const float dx = std::abs(vj.position[0] - vi.position[0]);
                if (ds > 0.01f && dx < 0.02f) {
                    const float rate = std::abs(vj.texcoord0[1] - vi.texcoord0[1]) / ds;
                    if (std::isfinite(rate) && rate > 0.05f) {
                        dvPerM.push_back(rate);
                    }
                }
            }
        }
    }
    if (!dvPerM.empty()) {
        std::nth_element(dvPerM.begin(), dvPerM.begin() + static_cast<std::ptrdiff_t>(dvPerM.size() / 2), dvPerM.end());
        const float medRate = dvPerM[dvPerM.size() / 2];
        out.uv_repeats_per_m = medRate;
        out.circumference_m = 1.0f / medRate;
        const float vSpan = maxV - minV;
        if (vSpan > 0.0f) {
            out.loop_perimeter_m = vSpan / medRate;
        }
    }

    // Prefer integrating embedded normal map along V (reconstructs true 3D grouser bar relief).
    DecodedRgba normImg{};
    DecodedRgba albedoImg{};
    bool hasNorm = false;
    bool hasAlbedo = false;
    if (trackPrim->material_index.has_value() && *trackPrim->material_index < asset.materials.size()) {
        const auto& mat = asset.materials[*trackPrim->material_index];
        if (mat.normal_texture.has_value()) {
            const std::size_t ti = mat.normal_texture->texture_index;
            if (ti < asset.textures.size() && asset.textures[ti].image_index.has_value()) {
                const std::size_t ii = *asset.textures[ti].image_index;
                if (ii < asset.images.size()) {
                    hasNorm = decodePngRgba(asset.images[ii].encoded_bytes, normImg);
                }
            }
        }
        if (!hasNorm && mat.base_color_texture.has_value()) {
            const std::size_t ti = mat.base_color_texture->texture_index;
            if (ti < asset.textures.size() && asset.textures[ti].image_index.has_value()) {
                const std::size_t ii = *asset.textures[ti].image_index;
                if (ii < asset.images.size()) {
                    hasAlbedo = decodePngRgba(asset.images[ii].encoded_bytes, albedoImg);
                }
            }
        }
    }

    if (hasNorm && normImg.width > 0 && normImg.height > 0) {
        out.used_texture_fallback = false;
        const std::uint32_t sw = normImg.width;
        const std::uint32_t sh = normImg.height;
        std::vector<float> heightField(kW * kH, 0.0f);
        std::vector<float> colSlope(kH, 0.0f);
        for (std::size_t x = 0; x < kW; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kW);
            const std::uint32_t ix = std::min(sw - 1u, static_cast<std::uint32_t>(u * static_cast<float>(sw)));
            float meanSlope = 0.0f;
            for (std::size_t y = 0; y < kH; ++y) {
                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kH);
                const std::uint32_t iy = std::min(sh - 1u, static_cast<std::uint32_t>(v * static_cast<float>(sh)));
                const std::size_t off = (static_cast<std::size_t>(iy) * sw + ix) * 4u;
                // dH/dV = -ny / max(nz, 0.25)
                const float ny = (static_cast<float>(normImg.pixels[off + 1]) / 255.0f) * 2.0f - 1.0f;
                const float nz = std::max(0.25f, (static_cast<float>(normImg.pixels[off + 2]) / 255.0f) * 2.0f - 1.0f);
                colSlope[y] = -ny / nz;
                meanSlope += colSlope[y];
            }
            meanSlope /= static_cast<float>(kH);
            // Integrate periodic slope along V (remove DC bias so y=0 wraps cleanly to y=kH).
            float accum = 0.0f;
            float meanH = 0.0f;
            for (std::size_t y = 0; y < kH; ++y) {
                accum += (colSlope[y] - meanSlope);
                heightField[y * kW + x] = accum;
                meanH += accum;
            }
            meanH /= static_cast<float>(kH);
            for (std::size_t y = 0; y < kH; ++y) {
                heightField[y * kW + x] -= meanH;
            }
        }
        float minH = std::numeric_limits<float>::max();
        float maxH = -std::numeric_limits<float>::max();
        for (float h : heightField) {
            minH = std::min(minH, h);
            maxH = std::max(maxH, h);
        }
        const float span = std::max(1.0e-5f, maxH - minH);
        for (std::size_t i = 0; i < kW * kH; ++i) {
            const float norm = std::clamp((heightField[i] - minH) / span, 0.0f, 1.0f);
            out.pixels[i] = static_cast<std::uint8_t>(std::lround(norm * 255.0f));
        }
        return out;
    }

    if (hasAlbedo && albedoImg.width > 0 && albedoImg.height > 0) {
        out.used_texture_fallback = true;
        std::vector<float> lumaField(kW * kH, 0.5f);
        float minL = std::numeric_limits<float>::max();
        float maxL = -std::numeric_limits<float>::max();
        for (std::size_t y = 0; y < kH; ++y) {
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kH);
            for (std::size_t x = 0; x < kW; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kW);
                const float l = sampleDecodedLuma(albedoImg, u, v);
                lumaField[y * kW + x] = l;
                minL = std::min(minL, l);
                maxL = std::max(maxL, l);
            }
        }
        const float span = std::max(1.0e-5f, maxL - minL);
        for (std::size_t i = 0; i < kW * kH; ++i) {
            const float norm = std::clamp((lumaField[i] - minL) / span, 0.0f, 1.0f);
            out.pixels[i] = static_cast<std::uint8_t>(std::lround(norm * 255.0f));
        }
    }
    return out;
}

} // namespace offroad::vehicle
