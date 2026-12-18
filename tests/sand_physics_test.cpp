#include "physics/PhysicsWorld.hpp"
#include "renderer/VulkanOverlayPipeline.hpp"
#include "world/DirtClodSystem.hpp"
#include "world/GrassSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/TerrainGenerator.hpp"
#include "world/TireMudSystem.hpp"
#include "world/TireTrackSystem.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

int main() {
    using namespace offroad::world;
    using namespace offroad::physics;

    // 1. Verify getSandFactor bounds & smooth transition
    assert(getSandFactor(0.0f, -55.0f) > 0.99f);
    assert(getSandFactor(6.0f, 4.0f) == 0.0f);
    assert(getSandFactor(-18.0f, 20.0f) == 0.0f);
    const float edgeSand = getSandFactor(-20.5f, -55.0f);
    assert(edgeSand > 0.0f && edgeSand < 1.0f);

    // 2. Verify terrain, grass, and dirt clods exclude sand zone
    TerrainConfig tCfg{};
    std::string err;
    const auto terrain = generateTestTerrain(tCfg, err);
    assert(terrain.has_value());

    const auto grass = generateGrassField(*terrain);
    for (const auto& inst : grass.instances) {
        assert(getSandFactor(inst.world_pos[0], inst.world_pos[2]) <= 0.25f);
    }

    DirtClodSystem clods{};
    clods.populate(*terrain, {6.0f, 4.0f});
    for (const auto& c : clods.clods()) {
        assert(getSandFactor(c.pos[0], c.pos[2]) <= 0.25f);
    }

    // 3. Verify PhysicsWorld sand_factor and dynamic wheel_sinkage_m under throttle/slip
    TireTrackSystem trackSys{};
    PhysicsConfig pCfg{};
    auto world = PhysicsWorld::create(pCfg, err);
    assert(world.has_value());
    assert(world->createTerrainCollider(*terrain, err));

    VehicleSuspensionConfig vCfg{};
    const float sandY = terrain->sampleHeight(0.0f, -55.0f);
    vCfg.chassis.initial_position = {0.0f, sandY + 1.2f, -55.0f};
    assert(world->createSuspendedVehicle(vCfg, err));
    world->setTireTrackSystem(&trackSys);
    world->setPaused(false);

    // Let vehicle settle on sand
    for (int i = 0; i < 60; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    auto vt = world->vehicleTelemetry();
    assert(vt.valid);
    for (std::size_t w = 0; w < 4; ++w) {
        assert(vt.wheels[w].sand_factor > 0.8f);
        assert(vt.wheels[w].wheel_sinkage_m >= 0.02f && vt.wheels[w].wheel_sinkage_m <= 0.33f);
    }
    const auto restPos = world->chassisPosition();
    const float restClearance = restPos[1] - terrain->sampleHeight(restPos[0], restPos[2]);

    // Brace bumper against a static sandbank collider and spin 4H Low Range wheels in place to dig deep (> 0.25 m)
    offroad::assets::AssetColliderPart sandBankCol{};
    sandBankCol.node_name = "COL_BOX_SandBank";
    sandBankCol.kind = offroad::assets::ColliderShapeKind::Box;
    sandBankCol.bounds.min[0] = -2.5f;
    sandBankCol.bounds.min[1] =  0.60f;
    sandBankCol.bounds.min[2] = -0.5f;
    sandBankCol.bounds.max[0] =  2.5f;
    sandBankCol.bounds.max[1] =  2.50f;
    sandBankCol.bounds.max[2] =  0.5f;
    sandBankCol.bounds.valid = true;
    assert(world->createStaticPropCollider({sandBankCol}, {0.0f, sandY, -57.70f}, {0.0f, 0.0f, 0.0f, 1.0f}, err));
    world->setFourWheelDrive(true);
    world->setDiffLocks(true);
    world->setLowRange(true);
    world->setDriveTarget(1.0f);
    float maxObservedSink = 0.0f;
    float minFrontOmega = 1.0e9f;
    for (int i = 0; i < 300; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
        const auto cur = world->vehicleTelemetry();
        for (std::size_t w = 0; w < 4; ++w) {
            if (cur.wheels[w].wheel_sinkage_m > maxObservedSink) {
                maxObservedSink = cur.wheels[w].wheel_sinkage_m;
            }
        }
        if (i >= 60) {
            for (std::size_t w = 0; w < 2; ++w) {
                minFrontOmega = std::min(minFrontOmega, cur.wheels[w].angular_velocity_rad_s);
            }
        }
    }
    const auto dugPos = world->chassisPosition();
    const auto dugTelemetry = world->vehicleTelemetry();
    const float dugClearance = dugPos[1] - terrain->sampleHeight(dugPos[0], dugPos[2]);
    assert(maxObservedSink > 0.25f);
    assert(dugClearance < restClearance - 0.04f);
    // Front spinning wheels in sand must never jerk backward while digging under forward throttle
    assert(minFrontOmega >= -0.25f);
    // Verify deep pit was permanently recorded in CPU rut depth grid
    std::size_t deepestWheelIdx = 0;
    for (std::size_t w = 1; w < 4; ++w) {
        if (dugTelemetry.wheels[w].wheel_sinkage_m > dugTelemetry.wheels[deepestWheelIdx].wheel_sinkage_m) {
            deepestWheelIdx = w;
        }
    }
    const auto flDugContact = dugTelemetry.wheels[deepestWheelIdx].contact_point_world;
    const float recordedRutDepth = trackSys.sampleRutDepth(flDugContact[0], flDugContact[2]);
    assert(recordedRutDepth > 0.15f);
    world->setHandBrakeTarget(0.0f);
    world->setLowRange(false);
    world->setDriveTarget(0.0f);
    for (int i = 0; i < 20; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }

    // 3a. Verify recoverVehicleInPlace() frees buried vehicle in place, resets wheel_sinkage_m,
    //     and preserves dug pit in TireTrackSystem; upon landing back into the pit, physics drops wheel into rut
    world->recoverVehicleInPlace();
    const auto recPos = world->chassisPosition();
    assert(std::abs(recPos[0] - dugPos[0]) < 1.0e-3f);
    assert(std::abs(recPos[2] - dugPos[2]) < 1.0e-3f);
    assert(recPos[1] >= terrain->sampleHeight(recPos[0], recPos[2]) + 0.45f);
    assert(trackSys.sampleRutDepth(flDugContact[0], flDugContact[2]) > 0.15f);
    const auto vtRec = world->vehicleTelemetry();
    for (std::size_t w = 0; w < 4; ++w) {
        assert(vtRec.wheels[w].wheel_sinkage_m == 0.0f);
    }
    for (int i = 0; i < 90; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    const auto vtLanded = world->vehicleTelemetry();
    assert(vtLanded.wheels[0].has_contact || vtLanded.wheels[1].has_contact);
    // Wheel resting over the preserved rut inherits physical rut drop without digging
    const float landedRut = trackSys.sampleRutDepth(
        vtLanded.wheels[deepestWheelIdx].contact_point_world[0],
        vtLanded.wheels[deepestWheelIdx].contact_point_world[2]
    );
    if (landedRut > 0.05f) {
        assert(vtLanded.wheels[deepestWheelIdx].wheel_sinkage_m >= landedRut - 0.02f);
    }
    // Verify vehicle rests calmly in the rut without vertical bouncing or wheel-sinkage oscillation
    world->setHandBrakeTarget(1.0f);
    for (int i = 0; i < 150; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    float minRestY = world->chassisPosition()[1];
    float maxRestY = minRestY;
    float minSinkW = world->vehicleTelemetry().wheels[deepestWheelIdx].wheel_sinkage_m;
    float maxSinkW = minSinkW;
    for (int i = 0; i < 90; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
        const float y = world->chassisPosition()[1];
        const float sW = world->vehicleTelemetry().wheels[deepestWheelIdx].wheel_sinkage_m;
        if (y < minRestY) minRestY = y;
        if (y > maxRestY) maxRestY = y;
        if (sW < minSinkW) minSinkW = sW;
        if (sW > maxSinkW) maxSinkW = sW;
    }
    assert((maxRestY - minRestY) < 0.015f);
    assert((maxSinkW - minSinkW) < 0.002f);
    world->setHandBrakeTarget(0.0f);

    // 3b. Verify recoverVehicleInPlace() rights an upside-down vehicle (roll = 180 deg) at same X/Z
    const auto preFlipPos = world->chassisPosition();
    world->setChassisRotationEulerForTest(0.0f, 0.7f, 3.14159265f);
    const auto flippedMat = world->chassisWorldMatrix();
    assert(flippedMat[5] < -0.9f); // local +Y pointing down
    world->recoverVehicleInPlace();
    const auto rightedMat = world->chassisWorldMatrix();
    const auto rightedPos = world->chassisPosition();
    assert(rightedMat[5] > 0.95f); // upright on all 4 wheels
    assert(std::abs(rightedPos[0] - preFlipPos[0]) < 1.0e-3f);
    assert(std::abs(rightedPos[2] - preFlipPos[2]) < 1.0e-3f);
    for (int i = 0; i < 90; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
    }
    assert(world->chassisPosition()[1] < rightedPos[1] - 0.10f); // dropped under gravity
    world->setDriveTarget(1.0f);

    // 3b. Verify Low Range (L1/LR): locks gear <= 1, drives smoothly without wheel reversal/chatter, and formats L1/LR HUD labels
    world->setLowRange(true);
    assert(world->isLowRange());
    float minLowWheelOmega = 1.0e9f;
    for (int i = 0; i < 180; ++i) {
        assert(world->stepFixed(1.0f / 60.0f));
        if (i >= 20) {
            const auto cur = world->vehicleTelemetry();
            for (std::size_t w = 0; w < 4; ++w) {
                minLowWheelOmega = std::min(minLowWheelOmega, cur.wheels[w].angular_velocity_rad_s);
            }
        }
    }
    assert(minLowWheelOmega >= -0.25f);
    const auto vtLow = world->vehicleTelemetry();
    assert(vtLow.valid);
    assert(vtLow.low_range_enabled);
    assert(vtLow.current_gear >= 0 && vtLow.current_gear <= 1);
    std::array<char, 8> gearBuf{};
    assert(offroad::renderer::formatTransmissionGearLabel(1, gearBuf, true) == "L1");
    assert(offroad::renderer::formatTransmissionGearLabel(-1, gearBuf, true) == "LR");
    assert(offroad::renderer::formatTransmissionGearLabel(1, gearBuf, false) == "D1");
    world->toggleLowRange();
    assert(!world->isLowRange());
    world->toggleLowRange();
    assert(world->isLowRange());

    // 4. Verify TireMudSystem emits sand particles and wind-driven dust clouds when sand_factor > 0.4
    TireMudSystem mudSys{};
    TireMudInput mudIn{};
    mudIn.valid = true;
    mudIn.paused = false;
    mudIn.terrain = &(*terrain);
    WindState ws{};
    ws.direction_xz = {1.0f, 0.0f};
    ws.effective_speed_mps = 3.0f;
    mudIn.wind = ws;
    mudIn.wheels[0].has_contact = true;
    mudIn.wheels[0].angular_velocity_rad_s = 15.0f;
    mudIn.wheels[0].longitudinal_slip = 0.6f;
    mudIn.wheels[0].sand_factor = 1.0f;
    mudIn.wheels[0].contact_point_world = {0.0f, sandY, -55.0f};
    mudSys.update(mudIn, 0.05f);
    mudSys.update(mudIn, 0.05f);
    assert(mudSys.activeCount() > 0);
    assert(mudSys.activeDustCloudCount() > 0);
    bool foundSandParticle = false;
    for (const auto& p : mudSys.particles()) {
        if (p.active && p.sand_factor > 0.8f) {
            foundSandParticle = true;
            break;
        }
    }
    assert(foundSandParticle);

    std::cout << "World.SandPhysics tests passed (maxSink=" << maxObservedSink
              << " m, restClearance=" << restClearance
              << " m, dugClearance=" << dugClearance << " m).\n";
    return 0;
}
