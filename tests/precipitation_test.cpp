#include "world/PrecipitationSystem.hpp"
#include "world/TerrainData.hpp"

#include <cassert>
#include <cmath>
#include <vector>

namespace {

offroad::world::TerrainData makeFlatTerrain(float heightY) {
    offroad::world::TerrainData terrain;
    terrain.config.sample_count_x = 16;
    terrain.config.sample_count_z = 16;
    terrain.config.origin_x = -64.0f;
    terrain.config.origin_z = -64.0f;
    terrain.config.cell_size = 8.0f;
    terrain.heights.assign(256, heightY);
    return terrain;
}

} // namespace

int main() {
    using namespace offroad::world;

    // 1. Intensity mapping for keys 1-5 and reset()
    PrecipitationSystem precip;
    assert(precip.diagnostics().mode == PrecipitationMode::Auto);
    assert(precip.diagnostics().intensity_level == 0);
    assert(precip.diagnostics().intensity == 0.0f);

    const std::array<float, 5> expected{0.0f, 0.25f, 0.50f, 0.80f, 1.00f};
    for (int lvl = 0; lvl <= 4; ++lvl) {
        precip.setAutoLevel(lvl);
        assert(precip.diagnostics().mode == PrecipitationMode::Auto);
        assert(precip.diagnostics().intensity_level == lvl);
        assert(std::abs(precip.diagnostics().intensity - expected[static_cast<std::size_t>(lvl)]) < 1.0e-5f);
    }

    precip.reset();
    assert(precip.diagnostics().mode == PrecipitationMode::Auto);
    assert(precip.diagnostics().intensity_level == 0);
    assert(precip.diagnostics().intensity == 0.0f);

    // 2. Temperature classification in Auto mode
    PrecipitationUpdateInput in{};
    in.camera_pos = {0.0f, 4.0f, 0.0f};
    in.wind.direction_xz = {1.0f, 0.0f};
    in.wind.effective_speed_mps = 0.0f;

    // > 2 C -> pure rain, hail_weight == 0
    precip.setAutoLevel(2);
    in.wind.air_temperature_c = 10.0f;
    precip.update(in, 1.0f / 60.0f);
    assert(precip.diagnostics().rain_weight > 0.99f);
    assert(precip.diagnostics().snow_weight == 0.0f);
    assert(precip.diagnostics().hail_weight == 0.0f);
    assert(precip.diagnostics().active_particles > 0);

    // 0 C -> mixed sleet (both rain and snow)
    in.wind.air_temperature_c = 0.0f;
    precip.update(in, 1.0f / 60.0f);
    assert(precip.diagnostics().rain_weight > 0.05f);
    assert(precip.diagnostics().snow_weight > 0.05f);
    assert(precip.diagnostics().hail_weight == 0.0f);

    // < -1 C -> pure snow
    in.wind.air_temperature_c = -10.0f;
    precip.update(in, 1.0f / 60.0f);
    assert(precip.diagnostics().rain_weight == 0.0f);
    assert(precip.diagnostics().snow_weight > 0.99f);
    assert(precip.diagnostics().hail_weight == 0.0f);

    // 3. Dedicated Hail mode (key 6) works at any temperature & switches back via 1-5
    precip.setAutoLevel(0);
    in.wind.air_temperature_c = 25.0f;
    precip.activateHailMode();
    precip.update(in, 1.0f / 60.0f);
    assert(precip.diagnostics().mode == PrecipitationMode::Hail);
    assert(precip.diagnostics().intensity >= 0.85f);
    assert(precip.diagnostics().hail_weight >= 0.85f);
    std::size_t hailCount = 0;
    for (const auto& p : precip.particles()) {
        if (p.active && p.kind == PrecipitationKind::Hail) {
            ++hailCount;
        }
    }
    assert(hailCount > precip.diagnostics().active_particles * 3u / 4u);

    // Warm/cold switch back to Auto via keys 1-5
    precip.setAutoLevel(3);
    in.wind.air_temperature_c = -5.0f;
    precip.update(in, 1.0f / 60.0f);
    assert(precip.diagnostics().mode == PrecipitationMode::Auto);
    assert(precip.diagnostics().intensity_level == 3);
    assert(std::abs(precip.diagnostics().intensity - 0.80f) < 1.0e-5f);
    assert(precip.diagnostics().hail_weight == 0.0f);
    assert(precip.diagnostics().snow_weight > 0.99f);

    // 4. Wind direction & speed advects particles laterally: snow drifts farther than rain & hail
    auto measureAvgDrift = [](PrecipitationMode mode, float tempC) -> std::array<float, 2> {
        PrecipitationConfig cfg{};
        cfg.volume_half_extent_xz_m = 200.0f; // prevent wraparound during measurement
        cfg.volume_height_m = 200.0f;
        cfg.volume_y_below_cam_m = 100.0f;
        PrecipitationSystem sys(cfg);
        if (mode == PrecipitationMode::Hail) {
            sys.activateHailMode();
        } else {
            sys.setAutoLevel(2);
        }
        PrecipitationUpdateInput win{};
        win.camera_pos = {0.0f, 80.0f, 0.0f};
        win.wind.air_temperature_c = tempC;
        win.wind.direction_xz = {0.6f, -0.8f};
        win.wind.effective_speed_mps = 6.0f;
        win.wind.turbulence = 0.0f;
        sys.update(win, 0.0f);

        std::vector<std::array<float, 3>> startPos(PrecipitationSystem::kMaxParticles);
        for (std::size_t i = 0; i < PrecipitationSystem::kMaxParticles; ++i) {
            startPos[i] = sys.particles()[i].pos;
        }
        for (int s = 0; s < 30; ++s) {
            sys.update(win, 1.0f / 60.0f);
        }
        double sumDx = 0.0;
        double sumDz = 0.0;
        int n = 0;
        for (std::size_t i = 0; i < PrecipitationSystem::kMaxParticles; ++i) {
            const auto& p = sys.particles()[i];
            if (!p.active) continue;
            // Filter strictly to interior particles so zero wrapped/respawned slots skew average drift
            if (std::abs(startPos[i][0]) > 150.0f || std::abs(startPos[i][2]) > 150.0f || startPos[i][1] < 0.0f) {
                continue;
            }
            sumDx += static_cast<double>(p.pos[0] - startPos[i][0]);
            sumDz += static_cast<double>(p.pos[2] - startPos[i][2]);
            ++n;
        }
        assert(n > 100);
        return {static_cast<float>(sumDx / n), static_cast<float>(sumDz / n)};
    };

    const auto rainDrift = measureAvgDrift(PrecipitationMode::Auto, 15.0f);
    const auto snowDrift = measureAvgDrift(PrecipitationMode::Auto, -10.0f);
    const auto hailDrift = measureAvgDrift(PrecipitationMode::Hail, 15.0f);

    const float rainProj = rainDrift[0] * 0.6f + rainDrift[1] * (-0.8f);
    const float snowProj = snowDrift[0] * 0.6f + snowDrift[1] * (-0.8f);
    const float hailProj = hailDrift[0] * 0.6f + hailDrift[1] * (-0.8f);
    assert(rainProj > 0.3f);
    assert(hailProj > 0.1f);
    assert(snowProj > rainProj * 1.6f);
    assert(snowProj > hailProj * 2.5f);

    // 5. Hail bounces energetically upon hitting terrain height
    const auto flatTerrain = makeFlatTerrain(0.0f);
    PrecipitationSystem hailSys;
    hailSys.activateHailMode();
    PrecipitationUpdateInput hIn{};
    hIn.camera_pos = {0.0f, 3.0f, 0.0f};
    hIn.terrain = &flatTerrain;
    hIn.wind.air_temperature_c = 5.0f;
    hIn.wind.direction_xz = {1.0f, 0.0f};
    hIn.wind.effective_speed_mps = 1.0f;
    bool observedHailBounce = false;
    for (int step = 0; step < 180; ++step) {
        hailSys.update(hIn, 1.0f / 60.0f);
        for (const auto& p : hailSys.particles()) {
            if (p.active && p.kind == PrecipitationKind::Hail && p.bounced && p.vel[1] > 0.5f) {
                observedHailBounce = true;
                break;
            }
        }
        if (observedHailBounce) break;
    }
    assert(observedHailBounce);

    return 0;
}
