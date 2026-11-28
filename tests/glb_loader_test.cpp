#include "assets/AssetModel.hpp"
#include "assets/GlbLoader.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace offroad::assets;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

bool approxEq(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

void appendU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

template <typename T>
std::size_t appendAlignedBytes(std::vector<std::uint8_t>& bin, const T* data, std::size_t count) {
    while (bin.size() % 4 != 0) {
        bin.push_back(0);
    }
    const std::size_t offset = bin.size();
    const std::size_t bytes = count * sizeof(T);
    bin.resize(offset + bytes);
    if (bytes > 0) {
        std::memcpy(bin.data() + offset, data, bytes);
    }
    return offset;
}

std::vector<std::uint8_t> buildGlb(
    const std::string& jsonText,
    const std::vector<std::uint8_t>& binData
) {
    std::string paddedJson = jsonText;
    while (paddedJson.size() % 4 != 0) {
        paddedJson.push_back(' ');
    }

    std::vector<std::uint8_t> paddedBin = binData;
    while (paddedBin.size() % 4 != 0) {
        paddedBin.push_back(0);
    }

    const std::uint32_t totalLength = static_cast<std::uint32_t>(
        12 + 8 + paddedJson.size() + (paddedBin.empty() ? 0 : (8 + paddedBin.size()))
    );

    std::vector<std::uint8_t> glb;
    glb.reserve(totalLength);
    appendU32(glb, 0x46546C67u); // "glTF"
    appendU32(glb, 2u);
    appendU32(glb, totalLength);

    // JSON chunk
    appendU32(glb, static_cast<std::uint32_t>(paddedJson.size()));
    appendU32(glb, 0x4E4F534Au); // "JSON"
    glb.insert(glb.end(), paddedJson.begin(), paddedJson.end());

    // BIN chunk
    if (!paddedBin.empty()) {
        appendU32(glb, static_cast<std::uint32_t>(paddedBin.size()));
        appendU32(glb, 0x004E4942u); // "BIN\0"
        glb.insert(glb.end(), paddedBin.begin(), paddedBin.end());
    }

    return glb;
}

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(const std::string& name) {
        path = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void writeBinaryFile(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void writeTextFile(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void testValidGlbAttributesMaterialsAndLifetime() {
    std::vector<std::uint8_t> bin;
    const float positions[] = {
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f
    };
    const float normals[] = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f
    };
    const float tangents[] = {
        1.0f, 0.0f, 0.0f, 1.0f,
        1.0f, 0.0f, 0.0f, 1.0f,
        1.0f, 0.0f, 0.0f, -1.0f
    };
    const float uvs[] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        0.0f, 1.0f
    };
    const std::uint8_t colors[] = {
        255, 0, 0, 255,
        0, 255, 0, 255,
        0, 0, 255, 255
    };
    const std::uint16_t indices[] = {0, 1, 2};
    const std::uint8_t fakePng[] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};

    const auto posOff = appendAlignedBytes(bin, positions, 9);
    const auto normOff = appendAlignedBytes(bin, normals, 9);
    const auto tanOff = appendAlignedBytes(bin, tangents, 12);
    const auto uvOff = appendAlignedBytes(bin, uvs, 6);
    const auto colOff = appendAlignedBytes(bin, colors, 12);
    const auto idxOff = appendAlignedBytes(bin, indices, 3);
    const auto imgOff = appendAlignedBytes(bin, fakePng, 8);

    const std::string json = R"({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{
            "name": "Body",
            "mesh": 0,
            "translation": [1.0, 2.0, 3.0],
            "rotation": [0.0, 0.0, 0.0, 1.0],
            "scale": [2.0, 2.0, 2.0]
        }],
        "meshes": [{
            "name": "TriMesh",
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TANGENT": 2,
                    "TEXCOORD_0": 3,
                    "COLOR_0": 4
                },
                "indices": 5,
                "material": 0
            }]
        }],
        "materials": [{
            "name": "Paint",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.1, 0.1, 1.0],
                "metallicFactor": 0.25,
                "roughnessFactor": 0.4,
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 0}
            },
            "normalTexture": {"index": 0},
            "occlusionTexture": {"index": 0},
            "emissiveTexture": {"index": 0},
            "doubleSided": true
        }],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987}],
        "images": [{"name": "Albedo", "bufferView": 6, "mimeType": "image/png"}],
        "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": )" + std::to_string(posOff) + R"(, "byteLength": 36},
            {"buffer": 0, "byteOffset": )" + std::to_string(normOff) + R"(, "byteLength": 36},
            {"buffer": 0, "byteOffset": )" + std::to_string(tanOff) + R"(, "byteLength": 48},
            {"buffer": 0, "byteOffset": )" + std::to_string(uvOff) + R"(, "byteLength": 24},
            {"buffer": 0, "byteOffset": )" + std::to_string(colOff) + R"(, "byteLength": 12},
            {"buffer": 0, "byteOffset": )" + std::to_string(idxOff) + R"(, "byteLength": 6},
            {"buffer": 0, "byteOffset": )" + std::to_string(imgOff) + R"(, "byteLength": 8}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 4, "componentType": 5121, "normalized": true, "count": 3, "type": "VEC4"},
            {"bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ]
    })";

    std::optional<Asset> loaded;
    {
        auto glb = buildGlb(json, bin);
        std::string error = "stale";
        loaded = loadAssetFromMemory(glb, error);
        CHECK(loaded.has_value());
        CHECK(error.empty());
    } // `glb` destroyed here; verify owned data survives.

    CHECK(loaded->meshes.size() == 1);
    CHECK(loaded->meshes[0].name == "TriMesh");
    const auto& prim = loaded->meshes[0].primitives[0];
    CHECK(prim.topology == PrimitiveTopology::Triangles);
    CHECK(prim.has_normals);
    CHECK(prim.has_tangents);
    CHECK(prim.has_texcoords);
    CHECK(prim.has_colors);
    CHECK(prim.vertices.size() == 3);
    CHECK(prim.indices == std::vector<std::uint32_t>({0, 1, 2}));
    CHECK(approxEq(prim.vertices[1].position[0], 1.0f));
    CHECK(approxEq(prim.vertices[2].tangent[3], -1.0f));
    CHECK(approxEq(prim.vertices[0].color0[0], 1.0f));
    CHECK(approxEq(prim.vertices[1].color0[1], 1.0f));
    CHECK(prim.bounds.valid);
    CHECK(approxEq(prim.bounds.max[0], 1.0f));

    // Material color spaces
    CHECK(loaded->materials.size() == 1);
    const auto& mat = loaded->materials[0];
    CHECK(mat.double_sided);
    CHECK(mat.base_color_texture.has_value());
    CHECK(mat.base_color_texture->color_space == TextureColorSpace::Srgb);
    CHECK(mat.emissive_texture.has_value());
    CHECK(mat.emissive_texture->color_space == TextureColorSpace::Srgb);
    CHECK(mat.metallic_roughness_texture.has_value());
    CHECK(mat.metallic_roughness_texture->color_space == TextureColorSpace::Linear);
    CHECK(mat.normal_texture.has_value());
    CHECK(mat.normal_texture->color_space == TextureColorSpace::Linear);
    CHECK(mat.occlusion_texture.has_value());
    CHECK(mat.occlusion_texture->color_space == TextureColorSpace::Linear);

    // Embedded image bytes
    CHECK(loaded->images.size() == 1);
    CHECK(loaded->images[0].mime_type == "image/png");
    CHECK(loaded->images[0].encoded_bytes.size() == 8);
    CHECK(loaded->images[0].encoded_bytes[0] == 0x89);

    // Node transform & matrix
    CHECK(loaded->nodes.size() == 1);
    CHECK(std::holds_alternative<TrsTransform>(loaded->nodes[0].transform));
    const auto m = toLocalMatrix(loaded->nodes[0].transform);
    CHECK(approxEq(m[0], 2.0f));
    CHECK(approxEq(m[5], 2.0f));
    CHECK(approxEq(m[10], 2.0f));
    CHECK(approxEq(m[12], 1.0f));
    CHECK(approxEq(m[13], 2.0f));
    CHECK(approxEq(m[14], 3.0f));
}

void testIndexWidthsNonIndexedSparseAndTopology() {
    std::vector<std::uint8_t> bin;
    const float positions[] = {
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f
    };
    const std::uint8_t u8Idx[] = {2, 1, 0};
    const std::uint32_t u32Idx[] = {0, 2, 1};
    const std::uint16_t sparseIdx[] = {1};
    const float sparseVal[] = {5.0f, 6.0f, 7.0f};

    const auto posOff = appendAlignedBytes(bin, positions, 9);
    const auto u8Off = appendAlignedBytes(bin, u8Idx, 3);
    const auto u32Off = appendAlignedBytes(bin, u32Idx, 3);
    const auto spIdxOff = appendAlignedBytes(bin, sparseIdx, 1);
    const auto spValOff = appendAlignedBytes(bin, sparseVal, 3);

    const std::string json = R"({
        "asset": {"version": "2.0"},
        "meshes": [{
            "primitives": [
                {"attributes": {"POSITION": 0}, "indices": 1, "mode": 5},
                {"attributes": {"POSITION": 3}, "indices": 2, "mode": 1},
                {"attributes": {"POSITION": 0}}
            ]
        }],
        "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": )" + std::to_string(posOff) + R"(, "byteLength": 36},
            {"buffer": 0, "byteOffset": )" + std::to_string(u8Off) + R"(, "byteLength": 3},
            {"buffer": 0, "byteOffset": )" + std::to_string(u32Off) + R"(, "byteLength": 12},
            {"buffer": 0, "byteOffset": )" + std::to_string(spIdxOff) + R"(, "byteLength": 2},
            {"buffer": 0, "byteOffset": )" + std::to_string(spValOff) + R"(, "byteLength": 12}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5121, "count": 3, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"},
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "sparse": {
                    "count": 1,
                    "indices": {"bufferView": 3, "componentType": 5123},
                    "values": {"bufferView": 4}
                }
            }
        ]
    })";

    const auto glb = buildGlb(json, bin);
    std::string error;
    const auto asset = loadAssetFromMemory(glb, error);
    CHECK(asset.has_value());
    CHECK(asset->meshes[0].primitives.size() == 3);

    const auto& p0 = asset->meshes[0].primitives[0];
    CHECK(p0.topology == PrimitiveTopology::TriangleStrip);
    CHECK(p0.indices == std::vector<std::uint32_t>({2, 1, 0}));
    CHECK(!p0.has_normals);
    CHECK(!p0.has_tangents);
    CHECK(!p0.has_texcoords);
    CHECK(!p0.has_colors);

    const auto& p1 = asset->meshes[0].primitives[1];
    CHECK(p1.topology == PrimitiveTopology::Lines);
    CHECK(p1.indices == std::vector<std::uint32_t>({0, 2, 1}));
    CHECK(approxEq(p1.vertices[1].position[0], 5.0f));
    CHECK(approxEq(p1.vertices[1].position[1], 6.0f));
    CHECK(approxEq(p1.vertices[1].position[2], 7.0f));

    const auto& p2 = asset->meshes[0].primitives[2];
    CHECK(p2.topology == PrimitiveTopology::Triangles);
    CHECK(p2.indices == std::vector<std::uint32_t>({0, 1, 2}));
}

void testSceneSelectionAndHierarchy() {
    std::vector<std::uint8_t> bin;
    const float positions[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const auto posOff = appendAlignedBytes(bin, positions, 9);

    // 1. Explicit default scene = 1
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "scene": 1,
            "scenes": [
                {"nodes": [0]},
                {"nodes": [1]}
            ],
            "nodes": [
                {"name": "Scene0Root", "mesh": 0},
                {"name": "Scene1Root", "children": [2], "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 4,5,6,1]},
                {"name": "Child", "mesh": 0}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
            "bufferViews": [{"buffer": 0, "byteOffset": )" + std::to_string(posOff) + R"(, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}]
        })";
        std::string error;
        const auto asset = loadAssetFromMemory(buildGlb(json, bin), error);
        CHECK(asset.has_value());
        CHECK(asset->root_nodes == std::vector<std::size_t>({1}));
        CHECK(asset->nodes[2].parent == std::optional<std::size_t>(1));
        CHECK(std::holds_alternative<MatrixTransform>(asset->nodes[1].transform));
        CHECK(approxEq(toLocalMatrix(asset->nodes[1].transform)[12], 4.0f));
    }

    // 2. Multiple scenes, no default scene -> deterministic fallback to scene 0
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "scenes": [
                {"nodes": [0]},
                {"nodes": [1]}
            ],
            "nodes": [
                {"name": "Scene0Root"},
                {"name": "Scene1Root"}
            ]
        })";
        std::string error;
        const auto asset = loadAssetFromMemory(buildGlb(json, {}), error);
        CHECK(asset.has_value());
        CHECK(asset->root_nodes == std::vector<std::size_t>({0}));
    }

    // 3. No scenes -> fallback to parentless nodes
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "nodes": [
                {"name": "RootA", "children": [1]},
                {"name": "ChildA"},
                {"name": "RootB"}
            ]
        })";
        std::string error;
        const auto asset = loadAssetFromMemory(buildGlb(json, {}), error);
        CHECK(asset.has_value());
        CHECK(asset->root_nodes == std::vector<std::size_t>({0, 2}));
    }
}

void testMalformedInputsAndBounds() {
    std::string error;
    CHECK(!loadAssetFromMemory({}, error).has_value());
    CHECK(!loadAssetFromFile("/nonexistent_offroad_asset_12345.glb", error).has_value());

    // Bad magic
    const std::vector<std::uint8_t> badMagic = {0, 1, 2, 3, 2, 0, 0, 0, 12, 0, 0, 0};
    CHECK(!loadAssetFromMemory(badMagic, error).has_value());

    // Missing POSITION
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {}}]}]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(json, {}), error).has_value());
        CHECK(error.find("POSITION") != std::string::npos);
    }

    // Out-of-bounds index
    {
        std::vector<std::uint8_t> bin;
        const float positions[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        const std::uint16_t badIdx[] = {0, 1, 9};
        const auto posOff = appendAlignedBytes(bin, positions, 9);
        const auto idxOff = appendAlignedBytes(bin, badIdx, 3);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": )" + std::to_string(posOff) + R"(, "byteLength": 36},
                {"buffer": 0, "byteOffset": )" + std::to_string(idxOff) + R"(, "byteLength": 6}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(json, bin), error).has_value());
        CHECK(error.find("out-of-bounds") != std::string::npos);
    }
}

void testExternalResourcesAndPathContainment() {
    TempDirGuard dir("project_offroad_glb_test");
    const auto assetDir = dir.path / "asset";
    const auto outsideDir = dir.path / "outside";
    std::filesystem::create_directories(assetDir / "sub");
    std::filesystem::create_directories(outsideDir);

    std::vector<std::uint8_t> bin;
    const float positions[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    appendAlignedBytes(bin, positions, 9);
    writeBinaryFile(assetDir / "sub" / "mesh.bin", bin);
    writeBinaryFile(assetDir / "sub" / "tex.png", {0x89, 0x50, 0x4E, 0x47});
    writeBinaryFile(outsideDir / "secret.bin", bin);

    auto makeGltf = [](const std::string& bufUri, const std::string& imgUri) {
        return std::string(R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "images": [{"uri": ")") + imgUri + R"("}],
            "buffers": [{"uri": ")" + bufUri + R"(", "byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}]
        })";
    };

    // Valid relative paths
    {
        const auto gltfPath = assetDir / "valid.gltf";
        writeTextFile(gltfPath, makeGltf("sub/mesh.bin", "sub/tex.png"));
        std::string error;
        const auto asset = loadAssetFromFile(gltfPath, error);
        CHECK(asset.has_value());
        CHECK(asset->images.size() == 1);
        CHECK(asset->images[0].encoded_bytes.size() == 4);
    }

    // Missing external file
    {
        const auto gltfPath = assetDir / "missing.gltf";
        writeTextFile(gltfPath, makeGltf("sub/does_not_exist.bin", "sub/tex.png"));
        std::string error;
        CHECK(!loadAssetFromFile(gltfPath, error).has_value());
        CHECK(error.find("does_not_exist.bin") != std::string::npos);
    }

    // Traversal .. rejected
    {
        const auto gltfPath = assetDir / "traversal.gltf";
        writeTextFile(gltfPath, makeGltf("../outside/secret.bin", "sub/tex.png"));
        std::string error;
        CHECK(!loadAssetFromFile(gltfPath, error).has_value());
        CHECK(error.find("secret.bin") != std::string::npos);
    }

    // URI scheme rejected
    {
        const auto gltfPath = assetDir / "scheme.gltf";
        writeTextFile(gltfPath, makeGltf("file:///etc/passwd", "sub/tex.png"));
        std::string error;
        CHECK(!loadAssetFromFile(gltfPath, error).has_value());
    }

    // Symlink containment tests (graceful skip if symlinks are not permitted)
    std::error_code symEc;
    std::filesystem::create_symlink(assetDir / "sub" / "mesh.bin", assetDir / "inside_link.bin", symEc);
    if (!symEc) {
        const auto gltfInside = assetDir / "symlink_inside.gltf";
        writeTextFile(gltfInside, makeGltf("inside_link.bin", "sub/tex.png"));
        std::string error;
        const auto asset = loadAssetFromFile(gltfInside, error);
        CHECK(asset.has_value());

        std::filesystem::create_symlink(outsideDir / "secret.bin", assetDir / "escape_link.bin", symEc);
        if (!symEc) {
            const auto gltfOutside = assetDir / "symlink_outside.gltf";
            writeTextFile(gltfOutside, makeGltf("escape_link.bin", "sub/tex.png"));
            std::string escapeErr;
            CHECK(!loadAssetFromFile(gltfOutside, escapeErr).has_value());
            CHECK(escapeErr.find("escape_link.bin") != std::string::npos);
        }
    } else {
        std::cout << "Skipping symlink containment tests (" << symEc.message() << ").\n";
    }
}

std::string encodeBase64(const std::vector<std::uint8_t>& data) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    for (std::size_t i = 0; i < data.size(); i += 3) {
        const std::uint32_t b0 = data[i];
        const std::uint32_t b1 = (i + 1 < data.size()) ? data[i + 1] : 0u;
        const std::uint32_t b2 = (i + 2 < data.size()) ? data[i + 2] : 0u;
        const std::uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
        out.push_back((i + 1 < data.size()) ? kAlphabet[(triple >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < data.size()) ? kAlphabet[triple & 0x3Fu] : '=');
    }
    return out;
}

void testDataUrisAndSchemes() {
    std::vector<std::uint8_t> bin;
    const float positions[] = {0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f};
    appendAlignedBytes(bin, positions, 9);
    const std::string b64Bin = encodeBase64(bin);
    const std::vector<std::uint8_t> pngBytes = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    const std::string b64Png = encodeBase64(pngBytes);

    // 1. Valid base64 buffer + base64 image in-memory (no filesystem access)
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "images": [{"uri": "data:image/png;base64,)" + b64Png + R"("}],
            "buffers": [{"uri": "data:application/octet-stream;base64,)" + b64Bin + R"(", "byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}]
        })";
        const std::vector<std::uint8_t> jsonBytes(json.begin(), json.end());
        std::string error;
        const auto asset = loadAssetFromMemory(jsonBytes, error);
        CHECK(asset.has_value());
        CHECK(error.empty());
        CHECK(asset->meshes.size() == 1);
        CHECK(approxEq(asset->meshes[0].primitives[0].vertices[1].position[0], 2.0f));
        CHECK(asset->images.size() == 1);
        CHECK(asset->images[0].mime_type == "image/png");
        CHECK(asset->images[0].encoded_bytes == pngBytes);
    }

    // 2. Malformed base64 data URI rejected
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "images": [{"uri": "data:image/png;base64,!!!"}]
        })";
        const std::vector<std::uint8_t> jsonBytes(json.begin(), json.end());
        std::string error;
        CHECK(!loadAssetFromMemory(jsonBytes, error).has_value());
        CHECK(!error.empty());
    }

    // 3. Non-base64 percent-encoded data URI (rejected by fastgltf v1.0.1 with InvalidURI)
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "images": [{"uri": "data:image/png,%89PNG%0D%0A%1A%0A"}]
        })";
        const std::vector<std::uint8_t> jsonBytes(json.begin(), json.end());
        std::string error;
        CHECK(!loadAssetFromMemory(jsonBytes, error).has_value());
        CHECK(!error.empty());
    }

    // 4. Unsupported external URI scheme rejected
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "images": [{"uri": "https://example.com/tex.png"}]
        })";
        const std::vector<std::uint8_t> jsonBytes(json.begin(), json.end());
        std::string error;
        CHECK(!loadAssetFromMemory(jsonBytes, error).has_value());
        CHECK(!error.empty());
    }
}

void testNodeCyclesAndDeepHierarchy() {
    // 1. Three-node cycle: 0 -> 1 -> 2 -> 0
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "nodes": [
                {"children": [1]},
                {"children": [2]},
                {"children": [0]}
            ]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, {}), error).has_value());
        CHECK(!error.empty());
    }

    // 2. Direct self-reference: 0 -> 0
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "nodes": [{"children": [0]}]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, {}), error).has_value());
        CHECK(!error.empty());
    }

    // 3. Multiple parents: 0 -> 2 and 1 -> 2
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "nodes": [
                {"children": [2]},
                {"children": [2]},
                {}
            ]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, {}), error).has_value());
        CHECK(!error.empty());
    }

    // 4. Scene root that is also a child elsewhere
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [1]}],
            "nodes": [
                {"children": [1]},
                {}
            ]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, {}), error).has_value());
        CHECK(error.find("root node") != std::string::npos);
    }

    // 5. Invalid scene root reference
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [99]}],
            "nodes": [{}]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, {}), error).has_value());
        CHECK(error.find("out-of-range root node") != std::string::npos);
    }

    // 6. Valid deep hierarchy (2000 nodes)
    {
        std::string nodesJson = "[";
        constexpr std::size_t kDepth = 2000;
        for (std::size_t i = 0; i < kDepth; ++i) {
            if (i + 1 < kDepth) {
                nodesJson += "{\"children\":[" + std::to_string(i + 1) + "]},";
            } else {
                nodesJson += "{}";
            }
        }
        nodesJson += "]";
        const std::string json = R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":)" +
                                 nodesJson + "}";
        std::string error;
        const auto asset = loadAssetFromMemory(buildGlb(json, {}), error);
        CHECK(asset.has_value());
        CHECK(asset->nodes.size() == kDepth);
        CHECK(asset->root_nodes == std::vector<std::size_t>({0}));
    }
}

void testAccessorAndSparseValidation() {
    // 1. Positive test: valid non-zero byteOffset + valid byteStride (interleaved stride=16)
    {
        std::vector<std::uint8_t> bin(64, 0);
        const float p0[3] = {1.0f, 2.0f, 3.0f};
        const float p1[3] = {4.0f, 5.0f, 6.0f};
        const float p2[3] = {7.0f, 8.0f, 9.0f};
        std::memcpy(bin.data() + 4, p0, 12);
        std::memcpy(bin.data() + 20, p1, 12);
        std::memcpy(bin.data() + 36, p2, 12);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 64}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 64, "byteStride": 16}],
            "accessors": [{"bufferView": 0, "byteOffset": 4, "componentType": 5126, "count": 3, "type": "VEC3"}]
        })";
        std::string error;
        const auto asset = loadAssetFromMemory(buildGlb(json, bin), error);
        CHECK(asset.has_value());
        CHECK(approxEq(asset->meshes[0].primitives[0].vertices[2].position[2], 9.0f));
    }

    // 2. Accessor byteOffset + size exceeds bufferView
    {
        std::vector<std::uint8_t> bin(40, 0);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 40}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 40}],
            "accessors": [{"bufferView": 0, "byteOffset": 8, "componentType": 5126, "count": 3, "type": "VEC3"}]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, bin), error).has_value());
        CHECK(error.find("POSITION") != std::string::npos);
    }

    // 3. Invalid byteStride (< elementSize)
    {
        std::vector<std::uint8_t> bin(48, 0);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 48}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48, "byteStride": 8}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, bin), error).has_value());
        CHECK(error.find("byteStride") != std::string::npos);
    }

    // 4. Sparse indices not strictly increasing
    {
        std::vector<std::uint8_t> bin;
        const float basePos[9] = {};
        const std::uint16_t spIdx[2] = {2, 1};
        const float spVal[6] = {1, 1, 1, 2, 2, 2};
        const auto posOff = appendAlignedBytes(bin, basePos, 9);
        const auto spIdxOff = appendAlignedBytes(bin, spIdx, 2);
        const auto spValOff = appendAlignedBytes(bin, spVal, 6);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": )" + std::to_string(posOff) + R"(, "byteLength": 36},
                {"buffer": 0, "byteOffset": )" + std::to_string(spIdxOff) + R"(, "byteLength": 4},
                {"buffer": 0, "byteOffset": )" + std::to_string(spValOff) + R"(, "byteLength": 24}
            ],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "sparse": {"count": 2, "indices": {"bufferView": 1, "componentType": 5123}, "values": {"bufferView": 2}}
            }]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, bin), error).has_value());
        CHECK(error.find("strictly increasing") != std::string::npos);
    }

    // 5. Sparse index out of bounds (>= acc.count)
    {
        std::vector<std::uint8_t> bin;
        const float basePos[9] = {};
        const std::uint16_t spIdx[1] = {5};
        const float spVal[3] = {1, 1, 1};
        const auto posOff = appendAlignedBytes(bin, basePos, 9);
        const auto spIdxOff = appendAlignedBytes(bin, spIdx, 1);
        const auto spValOff = appendAlignedBytes(bin, spVal, 3);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": )" + std::to_string(posOff) + R"(, "byteLength": 36},
                {"buffer": 0, "byteOffset": )" + std::to_string(spIdxOff) + R"(, "byteLength": 2},
                {"buffer": 0, "byteOffset": )" + std::to_string(spValOff) + R"(, "byteLength": 12}
            ],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "sparse": {"count": 1, "indices": {"bufferView": 1, "componentType": 5123}, "values": {"bufferView": 2}}
            }]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, bin), error).has_value());
        CHECK(error.find("sparse index") != std::string::npos);
    }

    // 6. Invalid sparse index componentType (FLOAT 5126)
    {
        std::vector<std::uint8_t> bin(64, 0);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 64}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 4},
                {"buffer": 0, "byteOffset": 40, "byteLength": 12}
            ],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "sparse": {"count": 1, "indices": {"bufferView": 1, "componentType": 5126}, "values": {"bufferView": 2}}
            }]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(json, bin), error).has_value());
        CHECK(error.find("sparse accessor") != std::string::npos);
    }

    // 7. Invalid POSITION componentType (5123 UNSIGNED_SHORT) & invalid index componentType (5126 FLOAT)
    {
        std::vector<std::uint8_t> bin(64, 0);
        const std::string jsonBadPos = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 64}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 18}],
            "accessors": [{"bufferView": 0, "componentType": 5123, "count": 3, "type": "VEC3"}]
        })";
        std::string error;
        CHECK(!loadAssetFromMemory(buildGlb(jsonBadPos, bin), error).has_value());
        CHECK(error.find("POSITION") != std::string::npos);

        const std::string jsonBadIdx = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "buffers": [{"byteLength": 64}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 12}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "SCALAR"}
            ]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(jsonBadIdx, bin), error).has_value());
        CHECK(error.find("Indices accessor") != std::string::npos);
    }
}

void testUint32SafetyColorVec3AndTruncatedGlb() {
    // 1. uint32_t vertex count boundary helper (0..UINT32_MAX indices => up to UINT32_MAX + 1 vertices)
    CHECK(canRepresentVertexCountAsUint32Indices(0));
    CHECK(canRepresentVertexCountAsUint32Indices(std::numeric_limits<std::uint32_t>::max()));
    if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
        const std::size_t maxValidVertices =
            static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) + 1;
        CHECK(canRepresentVertexCountAsUint32Indices(maxValidVertices));
        CHECK(!canRepresentVertexCountAsUint32Indices(maxValidVertices + 1));
    }

    // 2. File read range boundary validation
    {
        std::size_t outSize = 0;
        std::string err;
        CHECK(validateFileReadRange(100, 25, outSize, err));
        CHECK(outSize == 75);

        CHECK(!validateFileReadRange(100, 101, outSize, err));
        CHECK(!err.empty());

        if constexpr (sizeof(std::uintmax_t) >= sizeof(std::streamoff)) {
            const std::uintmax_t huge = std::numeric_limits<std::uintmax_t>::max();
            CHECK(!validateFileReadRange(huge, 0, outSize, err));
            CHECK(!err.empty());

            // fileSize > streamoff::max(), even when byteOffset and remaining individually fit
            const std::uintmax_t overStreamOff =
                static_cast<std::uintmax_t>(std::numeric_limits<std::streamoff>::max()) + 10;
            CHECK(!validateFileReadRange(overStreamOff, 100, outSize, err));
            CHECK(!err.empty());
        }
    }

    // 2b. Accessor structural rules: count==0, sparse.count==0, no-bufferView byteOffset!=0, valid sparse-only
    {
        std::vector<std::uint8_t> bin;
        const std::uint16_t spIdx[] = {1};
        const float spVal[] = {3.0f, 4.0f, 5.0f};
        const auto spIdxOff = appendAlignedBytes(bin, spIdx, 1);
        const auto spValOff = appendAlignedBytes(bin, spVal, 3);
        std::string err;

        // count == 0 rejected
        const std::string zeroCountJson = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "accessors": [{"componentType": 5126, "count": 0, "type": "VEC3"}]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(zeroCountJson, {}), err).has_value());
        CHECK(err.find("count") != std::string::npos);

        // sparse.count == 0 rejected
        const std::string zeroSparseJson = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": )" + std::to_string(spIdxOff) + R"(, "byteLength": 2},
                {"buffer": 0, "byteOffset": )" + std::to_string(spValOff) + R"(, "byteLength": 12}
            ],
            "accessors": [{
                "componentType": 5126, "count": 3, "type": "VEC3",
                "sparse": {"count": 0, "indices": {"bufferView": 0, "componentType": 5123}, "values": {"bufferView": 1}}
            }]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(zeroSparseJson, bin), err).has_value());
        CHECK(err.find("sparse accessor count") != std::string::npos);

        // No bufferView with non-zero byteOffset rejected
        const std::string noBvOffsetJson = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "accessors": [{"byteOffset": 4, "componentType": 5126, "count": 3, "type": "VEC3"}]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(noBvOffsetJson, {}), err).has_value());
        CHECK(err.find("byteOffset") != std::string::npos);

        // Valid sparse-only accessor without a base bufferView (base elements are zero-initialized)
        const std::string validSparseOnlyJson = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": )" + std::to_string(spIdxOff) + R"(, "byteLength": 2},
                {"buffer": 0, "byteOffset": )" + std::to_string(spValOff) + R"(, "byteLength": 12}
            ],
            "accessors": [{
                "componentType": 5126, "count": 3, "type": "VEC3",
                "sparse": {"count": 1, "indices": {"bufferView": 0, "componentType": 5123}, "values": {"bufferView": 1}}
            }]
        })";
        const auto sparseOnlyAsset = loadAssetFromMemory(buildGlb(validSparseOnlyJson, bin), err);
        CHECK(sparseOnlyAsset.has_value());
        CHECK(approxEq(sparseOnlyAsset->meshes[0].primitives[0].vertices[0].position[0], 0.0f));
        CHECK(approxEq(sparseOnlyAsset->meshes[0].primitives[0].vertices[1].position[0], 3.0f));
        CHECK(approxEq(sparseOnlyAsset->meshes[0].primitives[0].vertices[1].position[1], 4.0f));
        CHECK(approxEq(sparseOnlyAsset->meshes[0].primitives[0].vertices[1].position[2], 5.0f));
    }

    // 3. Stride > 252, non-multiple-of-4 stride, combined offset misalignment, and index byteStride
    {
        std::vector<std::uint8_t> bin(512, 0);
        std::string err;

        // Index accessor with byteStride must be rejected
        const std::string idxStrideJson = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "buffers": [{"byteLength": 512}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 16, "byteStride": 4}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(idxStrideJson, bin), err).has_value());
        CHECK(err.find("byteStride") != std::string::npos);

        // Stride > 252 must be rejected
        const std::string bigStrideJson = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 512}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 512, "byteStride": 256}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3"}]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(bigStrideJson, bin), err).has_value());
        CHECK(err.find("byteStride") != std::string::npos);

        // Combined bufferView.byteOffset (2) + accessor.byteOffset (0) misaligned for FLOAT (4)
        const std::string misalignedJson = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 512}],
            "bufferViews": [{"buffer": 0, "byteOffset": 2, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3"}]
        })";
        CHECK(!loadAssetFromMemory(buildGlb(misalignedJson, bin), err).has_value());
        CHECK(err.find("aligned") != std::string::npos);
    }

    // 2. COLOR_0 VEC3 (alpha promoted to 1.0f)
    {
        std::vector<std::uint8_t> bin;
        const float pos[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        const float col[9] = {0.2f, 0.4f, 0.6f, 0.1f, 0.2f, 0.3f, 0.7f, 0.8f, 0.9f};
        const auto posOff = appendAlignedBytes(bin, pos, 9);
        const auto colOff = appendAlignedBytes(bin, col, 9);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}}]}],
            "buffers": [{"byteLength": )" + std::to_string(bin.size()) + R"(}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": )" + std::to_string(posOff) + R"(, "byteLength": 36},
                {"buffer": 0, "byteOffset": )" + std::to_string(colOff) + R"(, "byteLength": 36}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}
            ]
        })";
        std::string error;
        const auto asset = loadAssetFromMemory(buildGlb(json, bin), error);
        CHECK(asset.has_value());
        const auto& prim = asset->meshes[0].primitives[0];
        CHECK(prim.has_colors);
        CHECK(approxEq(prim.vertices[0].color0[0], 0.2f));
        CHECK(approxEq(prim.vertices[0].color0[3], 1.0f));
    }

    // 3. Truncated GLB chunk
    {
        auto glb = buildGlb(R"({"asset":{"version":"2.0"}})", {1, 2, 3, 4});
        glb.resize(glb.size() - 6);
        std::string error;
        CHECK(!loadAssetFromMemory(glb, error).has_value());
        CHECK(!error.empty());
    }
}

} // namespace

int main() {
    testValidGlbAttributesMaterialsAndLifetime();
    testIndexWidthsNonIndexedSparseAndTopology();
    testSceneSelectionAndHierarchy();
    testMalformedInputsAndBounds();
    testExternalResourcesAndPathContainment();
    testDataUrisAndSchemes();
    testNodeCyclesAndDeepHierarchy();
    testAccessorAndSparseValidation();
    testUint32SafetyColorVec3AndTruncatedGlb();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All GLB loader tests passed.\n";
    return 0;
}
