#include "world/VehicleSurfaceCoatSystem.hpp"

#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainGenerator.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

namespace {

using offroad::world::DirtClodShatterEvent;
using offroad::world::MudClodParticle;
using offroad::world::SnowAccumulationSystem;
using offroad::world::TerrainConfig;
using offroad::world::VehicleCoatUpdateInput;
using offroad::world::VehicleSurfaceCoatSystem;

int gFailures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++gFailures;
    }
}

VehicleCoatUpdateInput makeBaseInput() {
    VehicleCoatUpdateInput in{};
    in.delta_seconds = 0.05f;
    in.paused = false;
    in.air_temperature_c = 15.0f;
    in.rain_wet_intensity = 0.0f;
    in.telemetry_valid = true;
    in.chassis_speed_mps = 4.0f;
    in.water_interaction_valid = true;
    for (std::size_t w = 0; w < 4; ++w) {
        in.wheels[w].has_contact = true;
        in.wheels[w].angular_velocity_rad_s = 10.0f;
        in.wheels[w].longitudinal_slip = 0.25f;
        in.wheels[w].wheel_radius_m = 0.389f;
    }
    return in;
}

float maxGridValue(std::span<const float> grid) {
    float m = 0.0f;
    for (float v : grid) {
        m = std::max(m, v);
    }
    return m;
}

float sumGridValue(std::span<const float> grid) {
    float s = 0.0f;
    for (float v : grid) {
        s += v;
    }
    return s;
}

} // namespace

int main() {
    // 1. Clean initial state, buffer bounds, and dirty flag lifecycle
    VehicleSurfaceCoatSystem coat;
    check(coat.wetnessGrid().size() == VehicleSurfaceCoatSystem::kVoxelCount, "wetnessGrid has kVoxelCount elements");
    check(coat.mudGrid().size() == VehicleSurfaceCoatSystem::kVoxelCount, "mudGrid has kVoxelCount elements");
    check(coat.uploadBytes().size() == VehicleSurfaceCoatSystem::kVoxelCount * 2u, "uploadBytes has 2 bytes per voxel");
    check(!coat.hasActiveWetness(), "initial wetness inactive");
    check(!coat.hasActiveMud(), "initial mud inactive");
    check(!coat.hasAnyWheelCoat(), "initial wheel coat inactive");
    check(coat.gpuDirty(), "initial gpuDirty is true");

    coat.clearGpuDirty();
    check(!coat.gpuDirty(), "clearGpuDirty clears flag");

    // Stationary/dry outside lagoon produces no upload when clean
    {
        VehicleCoatUpdateInput idle = makeBaseInput();
        idle.telemetry_valid = false;
        idle.water_interaction_valid = false;
        const bool needsUpload = coat.update(idle);
        check(!needsUpload, "idle dry update outside lagoon does not require upload");
        check(!coat.gpuDirty(), "idle dry update leaves gpuDirty false");
    }

    // 2. Mud/off-road driving accumulates mud coating on body voxels and wheels
    {
        VehicleCoatUpdateInput mudIn = makeBaseInput();
        MudClodParticle mp{};
        mp.active = true;
        mp.settled = false;
        mp.pos = {-0.80f, 0.35f, -0.50f};
        std::array<MudClodParticle, 1> mudArr{mp};
        mudIn.mud_particles = mudArr;

        DirtClodShatterEvent ev{};
        ev.wheel_index = 0;
        ev.clod_radius_m = 0.15f;
        std::array<DirtClodShatterEvent, 1> shatterArr{ev};
        mudIn.dirt_clod_shatters = shatterArr;

        for (int i = 0; i < 20; ++i) {
            const bool dirty = coat.update(mudIn);
            check(dirty, "mud update marks upload dirty");
            coat.clearGpuDirty();
        }
        check(coat.hasActiveMud(), "mud driving activates mud grid");
        check(coat.hasAnyWheelCoat(), "mud driving activates wheel coat");
        check(maxGridValue(coat.mudGrid()) > 0.05f, "mud voxels accumulate > 0.05");
        check(coat.wheelOuterMud()[0] > 0.10f, "wheel outer mud accumulates > 0.10");

        // Verify RG8_UNORM upload bytes reflect non-zero mud (G channel)
        bool foundMudByte = false;
        const auto bytes = coat.uploadBytes();
        for (std::size_t idx = 0; idx < VehicleSurfaceCoatSystem::kVoxelCount; ++idx) {
            if (bytes[idx * 2u + 1u] > 0u) {
                foundMudByte = true;
                break;
            }
        }
        check(foundMudByte, "uploadBytes G channel reflects mud");
    }

    // 3. Water submersion in lagoon increases wetness and washes away mud
    {
        std::string err;
        TerrainConfig tCfg{};
        tCfg.seed = 42;
        const auto terrain = offroad::world::generateTestTerrain(tCfg, err);
        check(terrain.has_value(), "generateTestTerrain succeeds");
        if (terrain.has_value()) {
            const auto& lag = terrain->config.lagoon;
            const float cx = lag.center_x;
            const float cz = lag.center_z;
            const float waterY = lag.water_level_y;

            const float mudBeforeSum = sumGridValue(coat.mudGrid());
            const float wheelMudBefore = coat.wheelOuterMud()[0];
            check(mudBeforeSum > 0.0f && wheelMudBefore > 0.0f, "mud present before water submersion");

            VehicleCoatUpdateInput waterIn = makeBaseInput();
            waterIn.lagoon_enabled = true;
            waterIn.water_level_y = waterY;
            waterIn.lagoon_min_x = lag.world_min_x;
            waterIn.lagoon_size_x = lag.world_size_x;
            waterIn.lagoon_min_z = lag.world_min_z;
            waterIn.lagoon_size_z = lag.world_size_z;
            waterIn.terrain = &(*terrain);
            waterIn.chassis_world[12] = cx;
            waterIn.chassis_world[13] = waterY - 0.35f;
            waterIn.chassis_world[14] = cz;
            waterIn.chassis_inv_world[12] = -cx;
            waterIn.chassis_inv_world[13] = -(waterY - 0.35f);
            waterIn.chassis_inv_world[14] = -cz;
            for (std::size_t w = 0; w < 4; ++w) {
                waterIn.wheels[w].water_submersion = 0.75f;
                waterIn.wheels[w].water_world_pos_y = waterY - 0.10f;
            }

            for (int i = 0; i < 15; ++i) {
                const bool dirty = coat.update(waterIn);
                check(dirty, "water submersion marks upload dirty");
                coat.clearGpuDirty();
            }
            check(coat.hasActiveWetness(), "water submersion activates wetness");
            check(maxGridValue(coat.wetnessGrid()) > 0.90f, "submerged body voxels reach high wetness");
            check(coat.wheelWetness()[0] > 0.50f, "submerged wheels reach high wetness");
            check(sumGridValue(coat.mudGrid()) < mudBeforeSum, "water submersion washes body mud");
            check(coat.wheelOuterMud()[0] < wheelMudBefore, "water submersion washes wheel mud");

            bool foundWetByte = false;
            const auto bytes = coat.uploadBytes();
            for (std::size_t idx = 0; idx < VehicleSurfaceCoatSystem::kVoxelCount; ++idx) {
                if (bytes[idx * 2u + 0u] > 200u) {
                    foundWetByte = true;
                    break;
                }
            }
            check(foundWetByte, "uploadBytes R channel reflects high wetness");
        }
    }

    // 4. Driving in snow accumulates wheel snow coating; warm air melts snow and dries wetness
    {
        coat.reset();
        check(!coat.hasActiveWetness() && !coat.hasActiveMud() && !coat.hasAnyWheelCoat(),
              "reset clears all coating state");
        check(coat.gpuDirty(), "reset sets gpuDirty");
        check(maxGridValue(coat.wetnessGrid()) == 0.0f && maxGridValue(coat.mudGrid()) == 0.0f,
              "reset zeroes voxel grids");

        SnowAccumulationSystem snowSys;
        snowSys.setUniformDepthForTest(0.35f, 0.0f);

        VehicleCoatUpdateInput snowIn = makeBaseInput();
        snowIn.air_temperature_c = -12.0f;
        snowIn.snow_system = &snowSys;
        for (int i = 0; i < 60; ++i) {
            coat.update(snowIn);
        }
        const float snowPeak = coat.wheelSnowCoat()[0];
        check(snowPeak > 0.10f, "driving in deep snow accumulates wheel snow coating");

        // Warm air melts snow coating, damps wheel/arches, and eventually dries out
        snowSys.setUniformDepthForTest(0.0f, 0.0f);
        VehicleCoatUpdateInput warmIn = makeBaseInput();
        warmIn.air_temperature_c = 20.0f;
        warmIn.snow_system = &snowSys;
        for (std::size_t w = 0; w < 4; ++w) {
            warmIn.wheels[w].angular_velocity_rad_s = 0.0f;
            warmIn.wheels[w].longitudinal_slip = 0.0f;
        }
        for (int i = 0; i < 200; ++i) {
            coat.update(warmIn);
        }
        check(coat.wheelSnowCoat()[0] < snowPeak && coat.wheelSnowCoat()[0] == 0.0f,
              "warm air melts wheel snow coating completely");
        check(!coat.hasActiveWetness(), "warm air dries meltwater wetness");
    }

    // 5. Reset clears everything cleanly back to zero
    coat.reset();
    check(!coat.hasActiveWetness() && !coat.hasActiveMud() && !coat.hasAnyWheelCoat() && coat.gpuDirty(),
          "final reset clears all state and marks dirty");
    for (std::size_t w = 0; w < 4; ++w) {
        check(coat.wheelInnerMud()[w] == 0.0f &&
              coat.wheelOuterMud()[w] == 0.0f &&
              coat.wheelWetness()[w] == 0.0f &&
              coat.wheelCleanInnerR()[w] == 1.0f &&
              coat.wheelSandDust()[w] == 0.0f &&
              coat.wheelSnowCoat()[w] == 0.0f,
              "reset restores default per-wheel arrays");
    }

    if (gFailures == 0) {
        std::cout << "ALL VEHICLE SURFACE COAT TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " VEHICLE SURFACE COAT TEST(S) FAILED\n";
    return 1;
}
