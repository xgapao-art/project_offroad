#include "assets/GlbLoader.hpp"
#include "vehicle/VehicleHierarchy.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>

using namespace offroad::assets;
using namespace offroad::vehicle;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

bool approxEq(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void testRootAndWheelNodeTransformComposition() {
    Asset asset;

    AssetPrimitive tirePrim;
    tirePrim.bounds = {{-0.13f, -0.389f, -0.395f}, {0.13f, 0.389f, 0.375f}, true};

    AssetMesh wheelMesh;
    wheelMesh.name = "Mesh_Wheel_FL";
    wheelMesh.primitives.push_back(tirePrim);
    asset.meshes.push_back(wheelMesh);

    AssetNode wheelFl;
    wheelFl.name = "Wheel_FL";
    wheelFl.mesh_index = 0;
    TrsTransform trs;
    trs.translation = {-0.76f, 0.38f, -1.18f};
    wheelFl.transform = trs;

    asset.nodes.push_back(wheelFl);
    asset.root_nodes = {0};

    VehicleHierarchy hierarchy(asset);
    CHECK(hierarchy.findNodeIndex("Wheel_FL") == std::optional<std::size_t>(0));
    CHECK(!hierarchy.findNodeIndex("Missing").has_value());

    const auto minY = hierarchy.computeMainWheelsMinY();
    CHECK(minY.has_value());
    CHECK(approxEq(*minY, -0.009f));

    hierarchy.setRootPosition({6.0f, 0.009f, 4.0f});
    hierarchy.updateWorldTransforms();

    const auto& world = hierarchy.nodeWorldMatrix(0);
    CHECK(approxEq(world[12], 5.24f));
    CHECK(approxEq(world[13], 0.389f));
    CHECK(approxEq(world[14], 2.82f));
}

void testDefender90GlbHierarchyAndBounds() {
    const std::filesystem::path glbPath =
        std::filesystem::path(OFFROAD_SOURCE_DIR) / "assets" / "vehicles" / "defender90_prototype01.glb";
    std::string error;
    auto asset = loadAssetFromFile(glbPath, error);
    CHECK(asset.has_value());
    if (!asset) {
        std::cerr << "Load error: " << error << '\n';
        return;
    }

    VehicleHierarchy hierarchy(std::move(*asset));
    const float wheelMinY = hierarchy.computeMainWheelsMinY().value_or(0.0f);
    hierarchy.setRootPosition({6.0f, -wheelMinY, 4.0f});
    hierarchy.updateWorldTransforms();

    const auto& loaded = hierarchy.asset();
    for (std::size_t ni = 0; ni < loaded.nodes.size(); ++ni) {
        const auto& node = loaded.nodes[ni];
        const auto localMat = toLocalMatrix(node.transform);
        const auto& worldMat = hierarchy.nodeWorldMatrix(ni);
        if (!node.mesh_index.has_value()) {
            continue;
        }
        const auto& mesh = loaded.meshes[*node.mesh_index];
        for (std::size_t pi = 0; pi < mesh.primitives.size(); ++pi) {
            const auto& prim = mesh.primitives[pi];
            std::cout << "node=" << node.name
                      << " ni=" << ni
                      << " mi=" << *node.mesh_index
                      << " pi=" << pi
                      << " vtx=" << prim.vertices.size()
                      << " idx=" << prim.indices.size()
                      << " localT=[" << localMat[12] << "," << localMat[13] << "," << localMat[14] << "]"
                      << " worldT=[" << worldMat[12] << "," << worldMat[13] << "," << worldMat[14] << "]"
                      << " bmin=[" << prim.bounds.min[0] << "," << prim.bounds.min[1] << "," << prim.bounds.min[2] << "]"
                      << " bmax=[" << prim.bounds.max[0] << "," << prim.bounds.max[1] << "," << prim.bounds.max[2] << "]\n";
            for (const auto& v : prim.vertices) {
                CHECK(std::isfinite(v.position[0]) && std::isfinite(v.position[1]) && std::isfinite(v.position[2]));
                CHECK(std::fabs(v.position[0]) < 10.0f && std::fabs(v.position[1]) < 10.0f && std::fabs(v.position[2]) < 10.0f);
            }
            for (const auto idx : prim.indices) {
                CHECK(idx < prim.vertices.size());
            }
        }
    }
}

} // namespace

int main() {
    testRootAndWheelNodeTransformComposition();
    testDefender90GlbHierarchyAndBounds();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All VehicleHierarchy tests passed.\n";
    return 0;
}
