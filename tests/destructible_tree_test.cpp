#include "assets/GlbLoader.hpp"
#include "physics/PhysicsWorld.hpp"
#include "vehicle/VehicleHierarchy.hpp"
#include "vehicle/VehicleSpec.hpp"
#include "world/TerrainData.hpp"
#include "world/TreeFractureSystem.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace offroad::assets;
using namespace offroad::physics;
using namespace offroad::world;

namespace {

TerrainData makeFlatTerrain() {
    TerrainConfig cfg{};
    cfg.sample_count_x = 129;
    cfg.sample_count_z = 129;
    cfg.cell_size = 1.0f;
    cfg.origin_x = -64.0f;
    cfg.origin_z = -64.0f;
    TerrainData td{};
    td.config = cfg;
    td.heights.assign(static_cast<std::size_t>(cfg.sample_count_x) * cfg.sample_count_z, 0.0f);
    return td;
}

float measureSteadyPushForce(
    const TerrainData& terrain,
    const std::vector<AssetColliderPart>& defenderColliders,
    const std::vector<AssetColliderPart>& treeColliders,
    bool fourWheelDrive,
    bool diffLocks,
    bool lowRange
) {
    std::string err;
    auto world = PhysicsWorld::create(PhysicsConfig{}, err);
    assert(world.has_value());
    assert(world->createTerrainCollider(terrain, err));

    VehicleSuspensionConfig vCfg{};
    vCfg.chassis.initial_position = {0.0f, 1.0f, 4.0f};
    vCfg.chassis.colliders = defenderColliders;
    assert(world->createSuspendedVehicle(vCfg, err));

    DestructibleTreeConfig tCfg{};
    tCfg.colliders = treeColliders;
    tCfg.world_position = {0.0f, 0.0f, 1.45f};
    tCfg.root_yield_force_n = 1.0e9f;
    tCfg.min_bend_impulse_ns = 1.0e9f;
    tCfg.uproot_impulse_ns = 1.0e9f;
    assert(world->createDestructibleTree(tCfg, err).has_value());

    world->setPaused(false);
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }

    world->setFourWheelDrive(fourWheelDrive);
    world->setDiffLocks(diffLocks);
    world->setLowRange(lowRange);
    world->setDriveTarget(1.0f);

    float forceSum = 0.0f;
    int forceSamples = 0;
    for (int i = 0; i < 240; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
        if (i >= 90) {
            forceSum += -world->lastWheelDriveForceXZ()[2];
            ++forceSamples;
        }
    }
    const float avgForce = (forceSamples > 0) ? (forceSum / static_cast<float>(forceSamples)) : 0.0f;
    std::printf(
        "[Calib] 4H=%d LOCK=%d LOW=%d -> avgPushMinusZ=%.1f N\n",
        fourWheelDrive ? 1 : 0,
        diffLocks ? 1 : 0,
        lowRange ? 1 : 0,
        avgForce
    );
    return avgForce;
}

} // namespace

int main() {
    const std::filesystem::path rootDir(OFFROAD_SOURCE_DIR);
    std::string err;
    const auto defender = loadAssetFromFile(rootDir / "assets" / "vehicles" / "defender90_prototype01.glb", err);
    assert(defender.has_value());
    const auto defenderColliders = extractAssetColliders(*defender);
    const auto treeAsset = loadAssetFromFile(rootDir / "assets" / "vegetation" / "tree_conifer_lowpoly.glb", err);
    assert(treeAsset.has_value());
    const auto treeColliders = extractAssetColliders(*treeAsset);

    const TerrainData flat = makeFlatTerrain();

    // 0. Measure real Defender 90 pushing forces and verify calibration sits cleanly between 2H+OPEN and 4L+LOCK
    const float f2HOpen = measureSteadyPushForce(flat, defenderColliders, treeColliders, false, false, false);
    const float f4HOpen = measureSteadyPushForce(flat, defenderColliders, treeColliders, true, false, false);
    const float f4HLock = measureSteadyPushForce(flat, defenderColliders, treeColliders, true, true, false);
    const float f4LLock = measureSteadyPushForce(flat, defenderColliders, treeColliders, true, true, true);
    const DestructibleTreeConfig defaultTreeCfg{};
    assert(f2HOpen < defaultTreeCfg.root_yield_force_n);
    assert(f4HOpen > defaultTreeCfg.root_yield_force_n);
    assert(f4HLock > defaultTreeCfg.root_yield_force_n);
    assert(f4LLock > f4HLock);
    assert(f4LLock > defaultTreeCfg.root_yield_force_n);

    // 1. Light bump: subtle recoil without uprooting or root damage
    {
        auto world = PhysicsWorld::create(PhysicsConfig{}, err);
        assert(world.has_value());
        assert(world->createTerrainCollider(flat, err));
        VehicleSuspensionConfig vCfg{};
        vCfg.chassis.initial_position = {0.0f, 1.0f, 4.0f};
        vCfg.chassis.colliders = defenderColliders;
        assert(world->createSuspendedVehicle(vCfg, err));

        DestructibleTreeConfig tCfg = defaultTreeCfg;
        tCfg.colliders = treeColliders;
        tCfg.world_position = {0.0f, 0.0f, 1.30f};
        assert(world->createDestructibleTree(tCfg, err).has_value());

        world->setPaused(false);
        for (int i = 0; i < 45; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }
        // Gentle roll into trunk (~1.3 m/s, well below min_bend_impulse_ns)
        world->setDriveTarget(0.35f);
        float maxBend = 0.0f;
        for (int i = 0; i < 75; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
            const auto poses = world->destructibleTreePoses();
            assert(poses.size() == 1);
            maxBend = std::max(maxBend, poses[0].bend_angle_rad);
            if (world->vehicleTelemetry().chassis_speed_mps > 1.35f) {
                world->setDriveTarget(0.0f);
            }
        }
        // Back off and let recoil settle
        world->setDriveTarget(-0.6f);
        for (int i = 0; i < 90; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }
        const auto finalPose = world->destructibleTreePoses()[0];
        assert(maxBend > 0.002f && maxBend < 0.12f);
        assert(finalPose.state == DestructibleTreeState::Standing);
        assert(finalPose.root_integrity > 0.98f);
        assert(world->consumeTreeUprootEvents().empty());
    }

    // 2. High-speed collision: transitions straight to FALLING and topples under gravity away from car
    {
        auto world = PhysicsWorld::create(PhysicsConfig{}, err);
        assert(world.has_value());
        assert(world->createTerrainCollider(flat, err));
        VehicleSuspensionConfig vCfg{};
        vCfg.chassis.initial_position = {0.0f, 1.0f, 20.0f};
        vCfg.chassis.colliders = defenderColliders;
        assert(world->createSuspendedVehicle(vCfg, err));

        DestructibleTreeConfig tCfg = defaultTreeCfg;
        tCfg.colliders = treeColliders;
        tCfg.world_position = {0.0f, 0.0f, 0.0f};
        assert(world->createDestructibleTree(tCfg, err).has_value());

        world->setPaused(false);
        for (int i = 0; i < 45; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }
        world->setFourWheelDrive(true);
        world->setDriveTarget(1.0f);
        bool sawFalling = false;
        bool sawUprootEvent = false;
        for (int i = 0; i < 240; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
            const auto poses = world->destructibleTreePoses();
            if (poses[0].state == DestructibleTreeState::Falling ||
                poses[0].state == DestructibleTreeState::Downed) {
                sawFalling = true;
                // Collision with vehicle must stop immediately upon entering Falling
                assert(!poses[0].collision_enabled);
            }
            const auto evs = world->consumeTreeUprootEvents();
            if (!evs.empty()) {
                sawUprootEvent = true;
                assert(evs[0].instant_impact);
            }
        }
        const auto pose = world->destructibleTreePoses()[0];
        assert(sawFalling);
        assert(sawUprootEvent);
        assert(!pose.collision_enabled);
        assert(pose.root_integrity == 0.0f);
        // Trunk moved away toward -Z and tipped downward onto terrain
        assert(pose.world_position[2] < -0.35f);
        assert(pose.model_matrix[5] < 0.45f); // Local +Y up vector tipped horizontal
    }

    // 3. Sustained pushing: 2H+OPEN cannot uproot; 4L+LOCK progressively damages, preserves permanent lean on back-off,
    //    then uproots on continued push; DOWNED -> DESPAWNING -> REMOVED lifecycle; resetScene() restores to STANDING
    {
        auto world = PhysicsWorld::create(PhysicsConfig{}, err);
        assert(world.has_value());
        assert(world->createTerrainCollider(flat, err));
        VehicleSuspensionConfig vCfg{};
        vCfg.chassis.initial_position = {0.0f, 1.0f, 4.0f};
        vCfg.chassis.colliders = defenderColliders;
        assert(world->createSuspendedVehicle(vCfg, err));

        DestructibleTreeConfig tCfg = defaultTreeCfg;
        tCfg.colliders = treeColliders;
        tCfg.world_position = {0.0f, 0.0f, 1.45f};
        assert(world->createDestructibleTree(tCfg, err).has_value());

        world->setPaused(false);
        for (int i = 0; i < 60; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }

        // 3a. 2H + OPEN sustained push for 2.5 s -> does NOT uproot
        world->setFourWheelDrive(false);
        world->setDiffLocks(false);
        world->setLowRange(false);
        world->setDriveTarget(1.0f);
        for (int i = 0; i < 150; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }
        const auto pose2H = world->destructibleTreePoses()[0];
        assert(pose2H.state == DestructibleTreeState::Standing || pose2H.state == DestructibleTreeState::Bending);
        assert(pose2H.root_integrity > 0.99f);

        // 3b. Engage 4L + LOCK, push until partial damage (root_integrity ~0.4..0.7), then back off and verify permanent lean
        world->setFourWheelDrive(true);
        world->setDiffLocks(true);
        world->setLowRange(true);
        world->setDriveTarget(1.0f);
        for (int i = 0; i < 120; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
            if (world->destructibleTreePoses()[0].root_integrity <= 0.55f) {
                break;
            }
        }
        const auto midBend = world->destructibleTreePoses()[0];
        assert(midBend.root_integrity < 0.70f && midBend.root_integrity > 0.15f);
        assert(midBend.bend_angle_rad > midBend.permanent_lean_rad + 0.02f);

        // Back off briefly and let elastic recoil settle to permanent lean
        world->setDriveTarget(-1.0f);
        for (int i = 0; i < 45; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }
        world->setDriveTarget(0.0f);
        for (int i = 0; i < 90; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }
        const auto backedOff = world->destructibleTreePoses()[0];
        assert(backedOff.state == DestructibleTreeState::Standing);
        assert(backedOff.permanent_lean_rad > 0.05f);
        assert(std::abs(backedOff.bend_angle_rad - backedOff.permanent_lean_rad) < 0.01f);

        // 3c. Push again in 4L + LOCK until uproot
        world->setDriveTarget(1.0f);
        bool uprooted = false;
        for (int i = 0; i < 360; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
            if (world->destructibleTreePoses()[0].state == DestructibleTreeState::Falling) {
                uprooted = true;
                break;
            }
        }
        assert(uprooted);
        assert(!world->consumeTreeUprootEvents().empty());

        // Stop vehicle and step through FALLING -> DOWNED -> DESPAWNING -> REMOVED
        world->setDriveTarget(0.0f);
        world->setHandBrakeTarget(1.0f);
        bool sawDowned = false;
        bool sawDespawning = false;
        bool sawMidFade = false;
        bool sawRemoved = false;
        for (int i = 0; i < 900; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
            const auto p = world->destructibleTreePoses()[0];
            if (p.state == DestructibleTreeState::Falling) {
                assert(!p.collision_enabled);
            } else if (p.state == DestructibleTreeState::Downed) {
                sawDowned = true;
                assert(!p.collision_enabled);
            } else if (p.state == DestructibleTreeState::Despawning) {
                sawDespawning = true;
                assert(!p.collision_enabled);
                assert(p.fade_alpha >= 0.0f && p.fade_alpha <= 1.0f);
                if (p.fade_alpha > 0.1f && p.fade_alpha < 0.9f && p.sink_offset_m > 0.05f) {
                    sawMidFade = true;
                }
            } else if (p.state == DestructibleTreeState::Removed) {
                sawRemoved = true;
                assert(!p.has_collision_body);
                assert(!p.collision_enabled);
                assert(p.fade_alpha == 0.0f);
                break;
            }
        }
        assert(sawDowned);
        assert(sawDespawning);
        assert(sawMidFade);
        assert(sawRemoved);

        // 3d. recoverVehicleInPlace() must NOT respawn felled trees
        world->recoverVehicleInPlace();
        assert(world->destructibleTreePoses()[0].state == DestructibleTreeState::Removed);

        // 3e. Full scene reset restores tree to STANDING
        assert(world->resetScene(err));
        const auto resetPose = world->destructibleTreePoses()[0];
        assert(resetPose.state == DestructibleTreeState::Standing);
        assert(resetPose.root_integrity == 1.0f);
        assert(resetPose.bend_angle_rad == 0.0f);
        assert(resetPose.permanent_lean_rad == 0.0f);
        assert(resetPose.fade_alpha == 1.0f);
        assert(resetPose.has_collision_body);
        assert(resetPose.collision_enabled);
    }

    // 4. Randomized tree fracture geometry, slot capacity safety, and CPU piece kinematics
    {
        std::vector<TreeTemplateSubmesh> submeshes;
        for (const auto& node : treeAsset->nodes) {
            if (node.isCollisionOnly() || !node.mesh_index.has_value() ||
                *node.mesh_index >= treeAsset->meshes.size()) {
                continue;
            }
            const auto& mesh = treeAsset->meshes[*node.mesh_index];
            for (std::size_t pi = 0; pi < mesh.primitives.size(); ++pi) {
                const auto& prim = mesh.primitives[pi];
                TreeTemplateSubmesh sub{};
                sub.vertices = prim.vertices;
                sub.indices = prim.indices;
                sub.is_trunk = (pi == 0);
                sub.template_prim_index = pi;
                submeshes.push_back(std::move(sub));
            }
        }
        assert(submeshes.size() == 2);

        const auto fracA = fractureTreeRandomly(
            submeshes,
            0x1122334455667788ULL,
            0.65f,
            {0.0f, 0.0f, -1.0f},
            4.5f,
            TreeFractureSystem::kMaxVerticesPerSlot,
            TreeFractureSystem::kMaxIndicesPerSlot
        );
        const auto fracB = fractureTreeRandomly(
            submeshes,
            0x8877665544332211ULL,
            0.65f,
            {0.0f, 0.0f, -1.0f},
            10.5f,
            TreeFractureSystem::kMaxVerticesPerSlot,
            TreeFractureSystem::kMaxIndicesPerSlot
        );
        const auto fracARepeat = fractureTreeRandomly(
            submeshes,
            0x1122334455667788ULL,
            0.65f,
            {0.0f, 0.0f, -1.0f},
            4.5f,
            TreeFractureSystem::kMaxVerticesPerSlot,
            TreeFractureSystem::kMaxIndicesPerSlot
        );

        assert(!fracA.fell_back_to_unsplit);
        assert(!fracB.fell_back_to_unsplit);
        assert(fracA.pieces.size() >= 3 && fracA.pieces.size() <= 6);
        assert(fracB.pieces.size() >= 3 && fracB.pieces.size() <= 6);
        assert(fracA.vertices.size() <= TreeFractureSystem::kMaxVerticesPerSlot);
        assert(fracA.indices.size() <= TreeFractureSystem::kMaxIndicesPerSlot);
        assert(fracB.vertices.size() <= TreeFractureSystem::kMaxVerticesPerSlot);
        assert(fracB.indices.size() <= TreeFractureSystem::kMaxIndicesPerSlot);
        // Deterministic for same seed, varied across different seeds
        assert(fracA.pieces.size() == fracARepeat.pieces.size());
        assert(fracA.vertices.size() == fracARepeat.vertices.size());
        assert(fracA.cut_positions_local != fracB.cut_positions_local || fracA.pieces.size() != fracB.pieces.size());

        // Tight capacity triggers safe unsplit fallback
        const auto fracFallback = fractureTreeRandomly(
            submeshes,
            0x1122334455667788ULL,
            0.65f,
            {0.0f, 0.0f, -1.0f},
            6.0f,
            200,
            400
        );
        assert(fracFallback.fell_back_to_unsplit);
        assert(fracFallback.pieces.size() == 1);

        // Runtime TreeFractureSystem triggers fracture on tilt, steps pieces above ground, and resets cleanly
        TreeFractureSystem fracSys;
        fracSys.setTemplateSubmeshes(std::move(submeshes));
        fracSys.queueUproot(
            0,
            0xCAFEBABE12345678ULL,
            {0.0f, 0.0f, -1.0f},
            0.0f,
            0.65f,
            5.0f,
            8000.0f,
            14000.0f,
            0.25f,
            2.4f
        );
        TreePoseInput poseIn{};
        poseIn.is_falling = true;
        poseIn.bend_angle_rad = 1.05f;
        std::vector<TreeCutBurstRequest> bursts;
        fracSys.update(1.0f / 60.0f, std::span<const TreePoseInput>(&poseIn, 1), &flat, nullptr, bursts);
        assert(fracSys.isTreeFractured(0));
        assert(!bursts.empty());
        const TreeFractureMeshOutput* meshPtr = nullptr;
        assert(fracSys.consumeNeedsGpuUpload(0, meshPtr) && meshPtr != nullptr);
        assert(!fracSys.consumeNeedsGpuUpload(0, meshPtr));

        for (int s = 0; s < 120; ++s) {
            fracSys.update(1.0f / 60.0f, std::span<const TreePoseInput>(&poseIn, 1), &flat, nullptr, bursts);
        }
        const auto* pieces = fracSys.treePieces(0);
        assert(pieces != nullptr && pieces->size() >= 3);
        for (const auto& pc : *pieces) {
            assert(pc.pos[1] >= pc.ground_clearance_m - 1.0e-3f);
        }
        fracSys.reset();
        assert(!fracSys.isTreeFractured(0));
        assert(fracSys.treePieces(0) == nullptr);
    }

    // 5. Kirovets K-700 tree-break stability: no velocity spike or 90-degree yaw snap on uproot
    {
        using namespace offroad::vehicle;
        const auto k700Asset = loadAssetFromFile(rootDir / kirovetsK700Spec().asset_relative_path, err);
        assert(k700Asset.has_value());
        VehicleHierarchy k700Hier(*k700Asset);
        const float k700WheelMinY = k700Hier.computeMainWheelsMinY().value_or(0.0f);

        auto world = PhysicsWorld::create(PhysicsConfig{}, err);
        assert(world.has_value());
        assert(world->createTerrainCollider(flat, err));

        auto k700Cfg = buildVehicleSuspensionConfig(
            kirovetsK700Spec(),
            *k700Asset,
            {0.0f, -k700WheelMinY + 0.25f, 8.0f}
        );
        assert(world->createSuspendedVehicle(k700Cfg, err));
        DestructibleTreeConfig treeCfg{};
        treeCfg.colliders = treeColliders;
        treeCfg.world_position = {0.35f, 0.0f, -2.0f};
        const auto tid = world->createDestructibleTree(treeCfg, err);
        assert(tid.has_value());

        world->setPaused(false);
        world->setFourWheelDrive(true);
        world->setDiffLocks(true);
        for (int i = 0; i < 45; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }

        world->setDriveTarget(0.55f);
        bool treeUprooted = false;
        float preBreakSpeed = 0.0f;
        float preBreakYaw = 0.0f;
        float postBreakMaxSpeed = 0.0f;
        float postBreakMaxYawDelta = 0.0f;
        int postSteps = 0;

        auto chassisYaw = [&]() -> float {
            const auto fwd = world->interpolatedChassisForward();
            return std::atan2(-fwd[0], -fwd[2]);
        };

        for (int i = 0; i < 360; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
            const auto poses = world->destructibleTreePoses();
            const float curSpeed = world->vehicleTelemetry().chassis_speed_mps;
            const float curYaw = chassisYaw();
            if (!treeUprooted) {
                if (poses[0].state == DestructibleTreeState::Falling ||
                    poses[0].state == DestructibleTreeState::Downed) {
                    treeUprooted = true;
                    postBreakMaxSpeed = curSpeed;
                } else {
                    preBreakSpeed = curSpeed;
                    preBreakYaw = curYaw;
                }
            } else {
                postBreakMaxSpeed = std::max(postBreakMaxSpeed, curSpeed);
                float dy = curYaw - preBreakYaw;
                while (dy > 3.14159265f) dy -= 6.2831853f;
                while (dy < -3.14159265f) dy += 6.2831853f;
                postBreakMaxYawDelta = std::max(postBreakMaxYawDelta, std::abs(dy));
                if (++postSteps >= 30) {
                    break;
                }
            }
        }
        assert(treeUprooted);
        assert(postBreakMaxSpeed <= preBreakSpeed + 0.50f);
        assert(postBreakMaxYawDelta < 0.18f);
    }

    // 6. Kirovets K-700 Wheel_FL-only direct impact at ~12-15 km/h: immediate uproot, zero launch spike
    {
        using namespace offroad::vehicle;
        const auto k700Asset = loadAssetFromFile(rootDir / kirovetsK700Spec().asset_relative_path, err);
        assert(k700Asset.has_value());
        VehicleHierarchy k700Hier(*k700Asset);
        const float k700WheelMinY = k700Hier.computeMainWheelsMinY().value_or(0.0f);

        auto world = PhysicsWorld::create(PhysicsConfig{}, err);
        assert(world.has_value());
        assert(world->createTerrainCollider(flat, err));

        auto k700Cfg = buildVehicleSuspensionConfig(
            kirovetsK700Spec(),
            *k700Asset,
            {0.0f, -k700WheelMinY + 0.25f, 12.0f}
        );
        assert(world->createSuspendedVehicle(k700Cfg, err));
        // Wheel_FL is at X = -0.955 m (outside COL_CONVEX_FrontFrame max half-width 0.790 m)
        DestructibleTreeConfig treeCfg{};
        treeCfg.colliders = treeColliders;
        treeCfg.world_position = {-1.05f, 0.0f, -2.0f};
        const auto tid = world->createDestructibleTree(treeCfg, err);
        assert(tid.has_value());

        world->setPaused(false);
        world->setFourWheelDrive(true);
        world->setDiffLocks(true);
        for (int i = 0; i < 45; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
        }

        world->setDriveTarget(0.85f);
        bool treeUprooted = false;
        bool collisionDisabledOnFall = false;
        float preBreakSpeed = 0.0f;
        float preBreakYaw = 0.0f;
        float postBreakMaxSpeed = 0.0f;
        float postBreakMinForwardSpeed = 100.0f;
        float postBreakMaxYawDelta = 0.0f;
        int postSteps = 0;

        auto chassisYaw = [&]() -> float {
            const auto fwd = world->interpolatedChassisForward();
            return std::atan2(-fwd[0], -fwd[2]);
        };

        for (int i = 0; i < 420; ++i) {
            assert(world->stepFixed(1.0f / 60.0f));
            const auto poses = world->destructibleTreePoses();
            const float curSpeed = world->vehicleTelemetry().chassis_speed_mps;
            const auto vel = world->chassisLinearVelocity();
            const float fwdSpeed = -vel[2];
            const float curYaw = chassisYaw();
            if (!treeUprooted) {
                if (poses[0].state == DestructibleTreeState::Falling ||
                    poses[0].state == DestructibleTreeState::Downed) {
                    treeUprooted = true;
                    collisionDisabledOnFall = !poses[0].collision_enabled;
                    postBreakMaxSpeed = curSpeed;
                    postBreakMinForwardSpeed = fwdSpeed;
                } else {
                    preBreakSpeed = curSpeed;
                    preBreakYaw = curYaw;
                }
            } else {
                postBreakMaxSpeed = std::max(postBreakMaxSpeed, curSpeed);
                postBreakMinForwardSpeed = std::min(postBreakMinForwardSpeed, fwdSpeed);
                float dy = curYaw - preBreakYaw;
                while (dy > 3.14159265f) dy -= 6.2831853f;
                while (dy < -3.14159265f) dy += 6.2831853f;
                postBreakMaxYawDelta = std::max(postBreakMaxYawDelta, std::abs(dy));
                if (++postSteps >= 30) {
                    break;
                }
            }
        }
        assert(treeUprooted);
        assert(collisionDisabledOnFall);
        assert(preBreakSpeed > 2.5f);
        assert(postBreakMaxSpeed <= preBreakSpeed + 0.50f);
        assert(postBreakMinForwardSpeed > 2.0f);
        assert(postBreakMaxYawDelta < 0.15f);
    }

    std::printf("Physics.DestructibleTree tests passed.\n");
    return 0;
}
