#include "assets/AssetReport.hpp"

#include <iostream>
#include <string>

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

void testReportSectionsAndDiagnostics() {
    Asset asset;
    asset.source_path = "vehicles/test_car.glb";

    AssetImage img;
    img.mime_type = "image/png";
    img.encoded_bytes = {1, 2, 3, 4, 5};
    asset.images.push_back(img);

    AssetTextureRef tex0;
    tex0.image_index = 0;
    AssetTextureRef tex1; // no image_index -> triggers diagnostic
    asset.textures.push_back(tex0);
    asset.textures.push_back(tex1);

    AssetMaterial mat;
    mat.name = "BodyPaint";
    mat.alpha_mode = AlphaMode::Mask;
    mat.alpha_cutoff = 0.35f;
    mat.double_sided = true;
    mat.base_color_texture = TextureBinding{0, TextureColorSpace::Srgb};
    mat.normal_texture = TextureBinding{0, TextureColorSpace::Linear};
    asset.materials.push_back(mat);

    AssetPrimitive prim;
    prim.topology = PrimitiveTopology::TriangleStrip;
    prim.vertices.resize(4);
    prim.indices = {0, 1, 2, 3};
    prim.material_index = 0;
    prim.bounds = {{-1.0f, 0.0f, -2.0f}, {1.0f, 1.5f, 2.0f}, true};
    // has_normals=false, has_tangents=false, has_texcoords=false -> triggers diagnostics

    AssetMesh mesh;
    mesh.primitives.push_back(prim); // unnamed mesh
    asset.meshes.push_back(mesh);

    AssetNode root;
    root.name = "Root";
    root.children = {1};
    root.transform = TrsTransform{};

    AssetNode child;
    child.parent = 0;
    child.mesh_index = 0;
    child.transform = MatrixTransform{};

    asset.nodes = {root, child};
    asset.root_nodes = {0};

    const std::string report = formatAssetReport(asset);
    CHECK(report.find("vehicles/test_car.glb") != std::string::npos);
    CHECK(report.find("mesh[0] <unnamed>") != std::string::npos);
    CHECK(report.find("topology=TriangleStrip") != std::string::npos);
    CHECK(report.find("vertices=4, indices=4") != std::string::npos);
    CHECK(report.find("bounds_min:") != std::string::npos);
    CHECK(report.find("BodyPaint") != std::string::npos);
    CHECK(report.find("color_space=sRGB") != std::string::npos);
    CHECK(report.find("color_space=Linear") != std::string::npos);
    CHECK(report.find("node[0] Root") != std::string::npos);
    CHECK(report.find("transform=Matrix") != std::string::npos);
    CHECK(report.find("mime=image/png | bytes=5") != std::string::npos);

    const auto diags = collectAssetDiagnostics(asset);
    CHECK(diags.size() == 5);
    CHECK(report.find("extracted_attributes:") != std::string::npos);
    CHECK(report.find("non-triangle topology") != std::string::npos);
    CHECK(report.find("has no extracted NORMAL attribute") != std::string::npos);
    CHECK(report.find("TANGENT is unavailable in the extracted representation") != std::string::npos);
    CHECK(report.find("TEXCOORD_0 is unavailable in the extracted representation") != std::string::npos);
    CHECK(report.find("current loader extracts only TEXCOORD_0") != std::string::npos);
    CHECK(report.find("has no image source") != std::string::npos);
}

void testHierarchyTruncation() {
    Asset asset;
    for (std::size_t i = 0; i < 10; ++i) {
        AssetNode n;
        n.name = "N" + std::to_string(i);
        if (i + 1 < 10) {
            n.children = {i + 1};
        }
        if (i > 0) {
            n.parent = i - 1;
        }
        asset.nodes.push_back(n);
    }
    asset.root_nodes = {0};

    AssetReportOptions opts;
    opts.max_hierarchy_nodes = 4;
    const std::string report = formatAssetReport(asset, opts);
    CHECK(report.find("node[0] N0") != std::string::npos);
    CHECK(report.find("node[3] N3") != std::string::npos);
    CHECK(report.find("node[4] N4") == std::string::npos);
    CHECK(report.find("truncated (displayed 4 of 10 nodes)") != std::string::npos);
}

} // namespace

int main() {
    testReportSectionsAndDiagnostics();
    testHierarchyTruncation();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All asset report tests passed.\n";
    return 0;
}
