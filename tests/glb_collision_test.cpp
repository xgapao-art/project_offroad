#include "assets/GlbLoader.hpp"
#include "physics/PhysicsWorld.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <string>

int main() {
    using namespace offroad::assets;
    using namespace offroad::physics;

    const std::filesystem::path rootDir(OFFROAD_SOURCE_DIR);
    const auto defenderPath = rootDir / "assets" / "vehicles" / "defender90_prototype01.glb";
    const auto treePath = rootDir / "assets" / "vegetation" / "tree_conifer_lowpoly.glb";

    std::string err;
    const auto defender = loadAssetFromFile(defenderPath, err);
    assert(defender.has_value());

    std::size_t defenderVisualNodes = 0;
    std::size_t defenderColliderNodes = 0;
    std::size_t defenderSocketNodes = 0;
    for (const auto& node : defender->nodes) {
        if (node.isCollisionOnly()) {
            ++defenderColliderNodes;
        } else if (node.name.rfind("SOCKET_", 0) == 0) {
            ++defenderSocketNodes;
        } else {
            ++defenderVisualNodes;
        }
    }
    assert(defenderVisualNodes == 11);
    assert(defenderColliderNodes == 3);
    assert(defenderSocketNodes == 1);

    const auto defenderColliders = extractAssetColliders(*defender);
    assert(defenderColliders.size() == 3);
    for (const auto& part : defenderColliders) {
        assert(part.kind == ColliderShapeKind::ConvexHull);
        assert(part.bounds.valid);
    }
    assert(defenderColliders[0].node_name == "COL_CONVEX_LowerBody");
    assert(defenderColliders[0].bounds.min[1] >= 0.299f);
    assert(defenderColliders[1].node_name == "COL_CONVEX_Cabin");
    assert(defenderColliders[2].node_name == "COL_CONVEX_SpareWheel");

    const auto tree = loadAssetFromFile(treePath, err);
    assert(tree.has_value());

    std::size_t treeVisualNodes = 0;
    std::size_t treeColliderNodes = 0;
    for (const auto& node : tree->nodes) {
        if (node.isCollisionOnly()) {
            ++treeColliderNodes;
        } else {
            ++treeVisualNodes;
        }
    }
    assert(treeVisualNodes == 1);
    assert(treeColliderNodes == 1);

    const auto treeColliders = extractAssetColliders(*tree);
    assert(treeColliders.size() == 1);
    assert(treeColliders[0].node_name == "COL_CAPSULE_Trunk");
    assert(treeColliders[0].kind == ColliderShapeKind::Capsule);
    assert(treeColliders[0].bounds.valid);
    assert(treeColliders[0].bounds.max[1] >= 3.4f);

    PhysicsConfig pCfg{};
    auto world = PhysicsWorld::create(pCfg, err);
    assert(world.has_value());

    VehicleSuspensionConfig vCfg{};
    vCfg.chassis.initial_position = {0.0f, 5.0f, 0.0f};
    vCfg.chassis.colliders = defenderColliders;
    assert(world->createSuspendedVehicle(vCfg, err));

    const auto pos = world->chassisPosition();
    assert(std::abs(pos[0] - 0.0f) < 1.0e-4f);
    assert(std::abs(pos[1] - 5.0f) < 1.0e-4f);
    assert(std::abs(pos[2] - 0.0f) < 1.0e-4f);

    // Raycast checks verifying tapered compound vehicle silhouette (not a full-height brick)
    float frac = 1.0f;
    // LowerBody / bumper at Y = 5 + 0.7 = 5.7, Z = -1.95 -> hits
    assert(world->raycast({-2.0f, 5.7f, -1.95f}, {4.0f, 0.0f, 0.0f}, frac));
    // Empty air above hood at Y = 5 + 1.6 = 6.6, Z = -1.50 -> misses
    assert(!world->raycast({-2.0f, 6.6f, -1.50f}, {4.0f, 0.0f, 0.0f}, frac));
    // Cabin at Y = 5 + 1.6 = 6.6, Z = +0.50 -> hits
    assert(world->raycast({-2.0f, 6.6f, 0.50f}, {4.0f, 0.0f, 0.0f}, frac));
    // Spare wheel at Y = 5 + 1.05 = 6.05, Z = +2.00 -> hits
    assert(world->raycast({-2.0f, 6.05f, 2.00f}, {4.0f, 0.0f, 0.0f}, frac));

    // Static tree trunk collider at (15, 0, 15)
    assert(world->createStaticPropCollider(
        treeColliders, {15.0f, 0.0f, 15.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, err
    ));
    assert(world->staticPropColliderCount() == 1);
    // Hits trunk at X=15, Y=1.5, Z=15
    assert(world->raycast({13.0f, 1.5f, 15.0f}, {4.0f, 0.0f, 0.0f}, frac));
    // Misses outside trunk radius (Z=15.8 is in foliage, outside trunk)
    assert(!world->raycast({13.0f, 1.5f, 15.8f}, {4.0f, 0.0f, 0.0f}, frac));

    world->clearStaticPropColliders();
    assert(world->staticPropColliderCount() == 0);
    assert(!world->raycast({13.0f, 1.5f, 15.0f}, {4.0f, 0.0f, 0.0f}, frac));

    return 0;
}
