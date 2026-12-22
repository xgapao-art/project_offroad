#include "world/VehicleSurfaceCoatSystem.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::world {

VehicleSurfaceCoatSystem::VehicleSurfaceCoatSystem()
    : wetness_grid_(kVoxelCount, 0.0f),
      mud_grid_(kVoxelCount, 0.0f),
      upload_bytes_(kVoxelCount * 2u, std::uint8_t{0}) {}

void VehicleSurfaceCoatSystem::reset() noexcept {
    std::fill(wetness_grid_.begin(), wetness_grid_.end(), 0.0f);
    std::fill(mud_grid_.begin(), mud_grid_.end(), 0.0f);
    std::fill(upload_bytes_.begin(), upload_bytes_.end(), std::uint8_t{0});
    wheel_inner_mud_.fill(0.0f);
    wheel_outer_mud_.fill(0.0f);
    wheel_wetness_.fill(0.0f);
    wheel_clean_inner_r_.fill(1.0f);
    wheel_sand_dust_.fill(0.0f);
    wheel_snow_coat_.fill(0.0f);
    has_active_ = false;
    mud_has_active_ = false;
    gpu_dirty_ = true;
}

bool VehicleSurfaceCoatSystem::hasAnyWheelCoat() const noexcept {
    for (std::size_t w = 0; w < 4; ++w) {
        if (wheel_inner_mud_[w] > 0.001f ||
            wheel_outer_mud_[w] > 0.001f ||
            wheel_wetness_[w] > 0.001f ||
            wheel_sand_dust_[w] > 0.001f ||
            wheel_snow_coat_[w] > 0.001f) {
            return true;
        }
    }
    return false;
}

bool VehicleSurfaceCoatSystem::update(const VehicleCoatUpdateInput& input) noexcept {
    if (wetness_grid_.empty()) {
        return false;
    }

    const float airTempC = input.air_temperature_c;
    const float tempDryScale = std::clamp(
        0.25f + 0.75f * ((airTempC + 10.0f) / 20.0f) + std::max(0.0f, airTempC - 10.0f) * 0.045f,
        0.15f,
        3.0f
    );
    const float dryRate = 0.04f * tempDryScale; // 0.04/s baseline at 10 C
    const float washRate = 0.65f; // ~1.5 seconds submerged to wash mud off
    const float clampedDt = input.paused ? 0.0f : std::clamp(input.delta_seconds, 0.0f, 0.10f);
    const float rainWetIntensity = input.rain_wet_intensity;
    const bool rainWettingActive = (rainWetIntensity > 0.001f) && (clampedDt > 0.0f);
    const float dryStep = dryRate * clampedDt * std::max(0.15f, 1.0f - rainWetIntensity * 0.85f);
    const float rainAddRate = 0.22f * rainWetIntensity;
    const float washStep = washRate * clampedDt;
    const float splashWashStep = 0.35f * clampedDt;

    bool anyWheelInWater = false;
    if (input.water_interaction_valid) {
        for (std::size_t w = 0; w < 4; ++w) {
            if (input.wheels[w].water_submersion > 0.02f) {
                anyWheelInWater = true;
                break;
            }
        }
    }

    const float tx = input.chassis_world[12];
    const float ty = input.chassis_world[13];
    const float tz = input.chassis_world[14];

    const float vehSpeedMps = input.telemetry_valid ? std::abs(input.chassis_speed_mps) : 0.0f;
    const float waveSplashOffset = 0.02f + std::clamp(vehSpeedMps * 0.004f, 0.0f, 0.03f);
    const float waterY = input.water_level_y + waveSplashOffset;
    const float splashZone = 0.05f;
    const bool waterActive = input.lagoon_enabled && (input.terrain != nullptr);
    constexpr float kVehicleBoundRadius = 2.5f;
    const bool vehicleNearLagoon = waterActive &&
        (tx + kVehicleBoundRadius >= input.lagoon_min_x) &&
        (tx - kVehicleBoundRadius <= input.lagoon_min_x + input.lagoon_size_x) &&
        (tz + kVehicleBoundRadius >= input.lagoon_min_z) &&
        (tz - kVehicleBoundRadius <= input.lagoon_min_z + input.lagoon_size_z);

    bool mudUpdated = false;
    if (clampedDt > 0.0f) {
        const float spanX = input.bounds_max[0] - input.bounds_min[0];
        const float spanY = input.bounds_max[1] - input.bounds_min[1];
        const float spanZ = input.bounds_max[2] - input.bounds_min[2];
        const float invSpanX = 1.0f / spanX;
        const float invSpanY = 1.0f / spanY;
        const float invSpanZ = 1.0f / spanZ;
        const auto& invW = input.chassis_inv_world;

        // Source 1: Mud clod particle impacts against vehicle OBB / sides (disabled while in water)
        if (!anyWheelInWater) {
            for (const auto& mp : input.mud_particles) {
                if (!mp.active || mp.settled) {
                    continue;
                }
                const float lx = invW[0] * mp.pos[0] + invW[4] * mp.pos[1] + invW[8]  * mp.pos[2] + invW[12];
                const float ly = invW[1] * mp.pos[0] + invW[5] * mp.pos[1] + invW[9]  * mp.pos[2] + invW[13];
                const float lz = invW[2] * mp.pos[0] + invW[6] * mp.pos[1] + invW[10] * mp.pos[2] + invW[14];
                if (lx < input.bounds_min[0] - 0.08f || lx > input.bounds_max[0] + 0.08f ||
                    ly < input.bounds_min[1] || ly > 1.98f ||
                    lz < input.bounds_min[2] - 0.08f || lz > input.bounds_max[2] + 0.08f) {
                    continue;
                }
                if (std::abs(lx) < 0.55f && ly > 0.72f && ly < 1.82f && lz > -1.65f && lz < 1.70f) {
                    continue;
                }
                const float lyFade = std::max(0.12f, 1.0f - std::max(0.0f, ly - 0.50f) * 0.60f);
                const int cx = std::clamp(
                    static_cast<int>(((lx - input.bounds_min[0]) * invSpanX) * static_cast<float>(kWidth)),
                    0, static_cast<int>(kWidth) - 1);
                const int cy = std::clamp(
                    static_cast<int>(((ly - input.bounds_min[1]) * invSpanY) * static_cast<float>(kHeight)),
                    0, static_cast<int>(kHeight) - 1);
                const int cz = std::clamp(
                    static_cast<int>(((lz - input.bounds_min[2]) * invSpanZ) * static_cast<float>(kDepth)),
                    0, static_cast<int>(kDepth) - 1);
                for (int dzOff = -1; dzOff <= 1; ++dzOff) {
                    const int nz = cz + dzOff;
                    if (nz < 0 || nz >= static_cast<int>(kDepth)) continue;
                    for (int dyOff = -1; dyOff <= 1; ++dyOff) {
                        const int ny = cy + dyOff;
                        if (ny < 0 || ny >= static_cast<int>(kHeight)) continue;
                        for (int dxOff = -1; dxOff <= 1; ++dxOff) {
                            const int nx = cx + dxOff;
                            if (nx < 0 || nx >= static_cast<int>(kWidth)) continue;
                            const float addMud = ((dxOff == 0 && dyOff == 0 && dzOff == 0) ? 0.012f : 0.005f) * lyFade;
                            const std::size_t mIdx =
                                (static_cast<std::size_t>(nz) * kHeight + static_cast<std::size_t>(ny)) * kWidth +
                                static_cast<std::size_t>(nx);
                            mud_grid_[mIdx] = std::min(1.0f, mud_grid_[mIdx] + addMud);
                        }
                    }
                }
                mudUpdated = true;
                mud_has_active_ = true;
            }
        }

        // Source 3: Shattered dirt clods add local mud to the hitting wheel & adjacent arch
        if (!anyWheelInWater && !input.dirt_clod_shatters.empty()) {
            for (const auto& ev : input.dirt_clod_shatters) {
                const std::size_t w = ev.wheel_index;
                if (w >= 4) {
                    continue;
                }
                wheel_outer_mud_[w] = std::min(
                    1.0f,
                    wheel_outer_mud_[w] + ev.clod_radius_m * 0.22f
                );
                const bool isLeft = (w == 0 || w == 2);
                const bool isFront = (w == 0 || w == 1);
                const int xMin = isLeft ? 0 : 9;
                const int xMax = isLeft ? 2 : 11;
                const int zMin = isFront ? 2 : 14;
                const int zMax = isFront ? 9 : 22;
                const float splashAdd = ev.clod_radius_m * 0.08f;
                for (int iz = zMin; iz <= zMax; ++iz) {
                    for (int iy = 0; iy < 12; ++iy) {
                        for (int ix = xMin; ix <= xMax; ++ix) {
                            const std::size_t mIdx =
                                (static_cast<std::size_t>(iz) * kHeight + static_cast<std::size_t>(iy)) * kWidth +
                                static_cast<std::size_t>(ix);
                            mud_grid_[mIdx] = std::min(1.0f, mud_grid_[mIdx] + splashAdd);
                        }
                    }
                }
                mudUpdated = true;
                mud_has_active_ = true;
            }
        }

        // Melt residual wheel/arch/bumper snow coating when air temperature > 0 C or raining
        const bool terrainSnowGone = (input.snow_system == nullptr) || (input.snow_system->depthMeters() <= 0.001f);
        if (airTempC > 0.0f || rainWetIntensity > 0.001f) {
            const float tempMelt = std::max(0.0f, airTempC) * 0.032f
                                 + ((airTempC > 0.0f && terrainSnowGone) ? 0.045f : 0.0f);
            const float rainMeltMult = 1.0f + 1.8f * rainWetIntensity;
            const float snowCoatMeltStep = (tempMelt + 0.06f * rainWetIntensity) * rainMeltMult * clampedDt;
            for (std::size_t w = 0; w < 4; ++w) {
                const float prevCoat = wheel_snow_coat_[w];
                if (prevCoat <= 0.0f) {
                    continue;
                }
                const float nextCoat = std::max(0.0f, prevCoat - snowCoatMeltStep);
                const float meltedDelta = prevCoat - nextCoat;
                wheel_snow_coat_[w] = nextCoat;
                if (meltedDelta > 0.0f) {
                    wheel_wetness_[w] = std::min(
                        0.45f,
                        wheel_wetness_[w] + meltedDelta * 0.35f
                    );
                    const bool isLeft = (w == 0 || w == 2);
                    const bool isFront = (w == 0 || w == 1);
                    const int xMin = isLeft ? 0 : 9;
                    const int xMax = isLeft ? 2 : 11;
                    const int zMin = isFront ? 1 : 13;
                    const int zMax = isFront ? 11 : 23;
                    const float archDamp = meltedDelta * 0.18f;
                    for (int iz = zMin; iz <= zMax; ++iz) {
                        for (int iy = 0; iy <= 10; ++iy) {
                            for (int ix = xMin; ix <= xMax; ++ix) {
                                const std::size_t wIdx =
                                    (static_cast<std::size_t>(iz) * kHeight + static_cast<std::size_t>(iy)) * kWidth +
                                    static_cast<std::size_t>(ix);
                                wetness_grid_[wIdx] = std::min(0.35f, wetness_grid_[wIdx] + archDamp);
                            }
                        }
                    }
                    has_active_ = true;
                    mudUpdated = true;
                }
            }
        }

        // Source 2: Continuous wheel-arch / sill / lower-door / bumper spray + radial wheel washing
        if (input.telemetry_valid) {
            for (std::size_t w = 0; w < 4; ++w) {
                const auto& wi = input.wheels[w];
                const float kWheelRadius = std::max(0.10f, wi.wheel_radius_m);
                const float kWheelDiameter = 2.0f * kWheelRadius;
                const bool hasWaterSub = input.water_interaction_valid && (wi.water_submersion > 0.0f);
                const float wheelBottomY = wi.water_world_pos_y - kWheelRadius;
                const float waterDepth = hasWaterSub
                    ? std::clamp(input.water_level_y - wheelBottomY, 0.0f, kWheelDiameter)
                    : 0.0f;
                const float angSpeed = std::abs(wi.angular_velocity_rad_s);
                if (waterDepth > 0.005f) {
                    const float subRatio = std::clamp(waterDepth / kWheelDiameter, 0.0f, 1.0f);
                    const float submergedInnerR = std::clamp(1.0f - (waterDepth / kWheelRadius), 0.0f, 1.0f);
                    if (angSpeed > 0.10f || subRatio > 0.35f) {
                        const float speedFactor = std::clamp(
                            (angSpeed > 0.10f) ? (angSpeed * 0.25f) : 0.70f,
                            0.55f,
                            1.35f
                        );
                        // Smoothly expand clean outer annulus down to submergedInnerR so deep puddle
                        // crossings soak and wash the painted rim/hub instead of stopping at the tire bead.
                        if (submergedInnerR < wheel_clean_inner_r_[w]) {
                            wheel_clean_inner_r_[w] = std::max(
                                submergedInnerR,
                                wheel_clean_inner_r_[w] - 1.25f * speedFactor * clampedDt
                            );
                        }
                        // Gradual wetting across the submerged annulus
                        wheel_wetness_[w] = std::min(
                            1.0f,
                            wheel_wetness_[w] + (0.55f + 1.90f * subRatio) * speedFactor * clampedDt
                        );
                        // Wash the submerged outer tire (wheel_outer_mud) and painted rim/hub (wheel_inner_mud)
                        // cleanly once water reaches past the bead/hub.
                        wheel_outer_mud_[w] = std::max(
                            0.0f,
                            wheel_outer_mud_[w] - 0.85f * speedFactor * clampedDt
                        );
                        if (submergedInnerR < 0.60f) {
                            const float hubSub = (0.60f - submergedInnerR) / 0.60f;
                            wheel_inner_mud_[w] = std::max(
                                0.0f,
                                wheel_inner_mud_[w] - 0.95f * hubSub * speedFactor * clampedDt
                            );
                        }
                        wheel_sand_dust_[w] = std::max(
                            0.0f,
                            wheel_sand_dust_[w] - 1.20f * speedFactor * clampedDt
                        );
                        wheel_snow_coat_[w] = std::max(
                            0.0f,
                            wheel_snow_coat_[w] - 1.40f * speedFactor * clampedDt
                        );
                    }
                    continue;
                }
                const float rollingDry = (!anyWheelInWater && wi.has_contact && angSpeed > 0.10f)
                    ? (angSpeed * 0.12f * clampedDt)
                    : 0.0f;
                wheel_wetness_[w] = std::max(0.0f, wheel_wetness_[w] - dryStep - rollingDry);
                if (rainWettingActive) {
                    wheel_wetness_[w] = std::min(
                        0.75f * rainWetIntensity,
                        wheel_wetness_[w] + rainAddRate * 0.55f * clampedDt
                    );
                }
                if (anyWheelInWater || !wi.has_contact) {
                    continue;
                }
                const float rimSpeed = angSpeed * kWheelRadius;
                const float slip = std::abs(wi.longitudinal_slip);
                const float minRimSpeed = input.is_tracked ? 0.25f : 0.6f;
                if (rimSpeed <= minRimSpeed && slip <= 0.12f) {
                    continue;
                }
                const float surfaceGripFactor = has_active_ ? 1.0f : 0.70f;
                const float sprayAmount = std::clamp(
                    (rimSpeed * 0.010f + slip * 0.055f) * surfaceGripFactor * clampedDt,
                    0.0f,
                    0.035f
                );
                SnowSample snowAtWheel{};
                if (input.snow_system != nullptr) {
                    snowAtWheel = input.snow_system->sampleAt(
                        wi.contact_point_world[0],
                        wi.contact_point_world[2],
                        input.lagoon_enabled ? input.ice_system : nullptr
                    );
                }
                const bool onSnow = !snowAtWheel.on_open_water && snowAtWheel.effective_depth_m > 0.010f;
                const bool onSand = !onSnow && wi.sand_factor > 0.35f;
                if (onSnow) {
                    // Snow-covered ground/ice coats tire tread & sidewalls in white snow instead of brown mud.
                    // Heavy steel-tracked belts pack snow much faster in deep snow than wheeled rubber tires.
                    const float snowBoost = 0.75f + std::min(slip, 1.2f) * 1.15f;
                    const bool isTrackedSnow = input.is_tracked;
                    const float snowDepthBoost = isTrackedSnow
                        ? std::clamp(snowAtWheel.effective_depth_m / 0.16f, 0.70f, 2.20f)
                        : 1.0f;
                    const float trackedMinDelta = (isTrackedSnow && snowAtWheel.effective_depth_m > 0.04f)
                        ? (0.14f * snowDepthBoost * clampedDt)
                        : 0.0f;
                    const float coatDelta = isTrackedSnow
                        ? std::max(trackedMinDelta, sprayAmount * snowBoost * 3.80f)
                        : (sprayAmount * snowBoost * 1.45f);
                    const float coatCap = isTrackedSnow ? 0.96f : 0.88f;
                    wheel_snow_coat_[w] = std::min(
                        coatCap,
                        wheel_snow_coat_[w] + coatDelta
                    );
                    wheel_sand_dust_[w] = std::max(0.0f, wheel_sand_dust_[w] - sprayAmount * 1.2f);
                    wheel_outer_mud_[w] = std::max(0.0f, wheel_outer_mud_[w] - sprayAmount * 0.9f);
                    wheel_inner_mud_[w] = std::max(0.0f, wheel_inner_mud_[w] - sprayAmount * 0.4f);
                    mudUpdated = true;
                    continue;
                }
                wheel_snow_coat_[w] = std::max(0.0f, wheel_snow_coat_[w] - sprayAmount * 1.3f);
                if (onSand) {
                    // Sand dust grows faster when wheel actually spins/slips on sand (capped at 0.45)
                    const float slipBoost = 0.35f + std::min(slip, 1.5f) * 1.40f +
                        std::clamp((rimSpeed - 1.5f) * 0.08f, 0.0f, 0.6f);
                    wheel_sand_dust_[w] = std::min(
                        0.45f,
                        wheel_sand_dust_[w] + sprayAmount * slipBoost * 0.85f
                    );
                    if (wheel_outer_mud_[w] > 0.32f) {
                        wheel_outer_mud_[w] = std::max(0.32f, wheel_outer_mud_[w] - sprayAmount * 1.8f);
                    } else {
                        wheel_outer_mud_[w] = std::min(0.32f, wheel_outer_mud_[w] + sprayAmount * 0.45f);
                    }
                    if (wheel_inner_mud_[w] > 0.18f) {
                        wheel_inner_mud_[w] = std::max(0.18f, wheel_inner_mud_[w] - sprayAmount * 1.2f);
                    } else {
                        wheel_inner_mud_[w] = std::min(0.18f, wheel_inner_mud_[w] + sprayAmount * 0.15f);
                    }
                } else {
                    // Calm driving on solid dirt gradually sheds sand dust
                    wheel_sand_dust_[w] = std::max(0.0f, wheel_sand_dust_[w] - sprayAmount * 1.1f);
                    const float outerMudAdd = sprayAmount * 1.5f;
                    wheel_outer_mud_[w] = std::min(1.0f, wheel_outer_mud_[w] + outerMudAdd);
                    if (wheel_outer_mud_[w] > 0.45f) {
                        wheel_inner_mud_[w] = std::min(
                            wheel_outer_mud_[w],
                            wheel_inner_mud_[w] + outerMudAdd * 0.30f
                        );
                    }
                    if (wheel_outer_mud_[w] > wheel_inner_mud_[w] &&
                        wheel_wetness_[w] < 0.05f) {
                        wheel_clean_inner_r_[w] = std::min(1.0f, wheel_clean_inner_r_[w] + sprayAmount * 1.6f);
                    }
                }
                const bool isLeft = (w == 0 || w == 2);
                const bool isFront = (w == 0 || w == 1);
                const int xMin = isLeft ? 0 : 9;
                const int xMax = isLeft ? 2 : 11;
                const int zMin = isFront ? 1 : 11;
                const int zMax = isFront ? 15 : 23;
                const int yMax = static_cast<int>(kHeight) - 1;
                const float wheelCenterZ = isFront ? 5.0f : 18.5f;
                for (int iz = zMin; iz <= zMax; ++iz) {
                    const float zDist = std::abs(static_cast<float>(iz) - wheelCenterZ) / 9.5f;
                    const float zFade = std::max(0.18f, 1.0f - zDist * 0.72f);
                    for (int iy = 0; iy <= yMax; ++iy) {
                        // Smooth continuous bottom-to-top curve (no horizontal step at beltline)
                        const float yNorm = static_cast<float>(iy) / static_cast<float>(yMax);
                        const float yFade = std::pow(1.0f - yNorm, 2.2f);
                        const float addMud = sprayAmount * yFade * zFade;
                        if (addMud <= 1.0e-5f) {
                            continue;
                        }
                        for (int ix = xMin; ix <= xMax; ++ix) {
                            const std::size_t mIdx =
                                (static_cast<std::size_t>(iz) * kHeight + static_cast<std::size_t>(iy)) * kWidth +
                                static_cast<std::size_t>(ix);
                            mud_grid_[mIdx] = std::min(1.0f, mud_grid_[mIdx] + addMud);
                        }
                        const float dustAdd = addMud * 0.25f;
                        for (int ix = 3; ix <= 8; ++ix) {
                            const std::size_t mIdx =
                                (static_cast<std::size_t>(iz) * kHeight + static_cast<std::size_t>(iy)) * kWidth +
                                static_cast<std::size_t>(ix);
                            mud_grid_[mIdx] = std::min(1.0f, mud_grid_[mIdx] + dustAdd);
                        }
                    }
                }
                // Front or rear bumper lower edge spatter
                const int bzMin = isFront ? 0 : 21;
                const int bzMax = isFront ? 2 : 23;
                for (int iz = bzMin; iz <= bzMax; ++iz) {
                    for (int iy = 5; iy <= 11; ++iy) {
                        const float bAdd = sprayAmount * 0.45f * (1.0f - static_cast<float>(iy - 5) / 7.0f);
                        for (int ix = 1; ix <= 10; ++ix) {
                            const std::size_t mIdx =
                                (static_cast<std::size_t>(iz) * kHeight + static_cast<std::size_t>(iy)) * kWidth +
                                static_cast<std::size_t>(ix);
                            mud_grid_[mIdx] = std::min(1.0f, mud_grid_[mIdx] + bAdd);
                        }
                    }
                }
                mudUpdated = true;
                mud_has_active_ = true;
            }
        }
    }

    if (!vehicleNearLagoon && !has_active_ && !mudUpdated && !rainWettingActive) {
        // Completely dry, outside lagoon, and no new mud/rain: skip 3D loop
        return gpu_dirty_;
    }

    if (!vehicleNearLagoon) {
        // Outside lagoon while drying, accumulating rain, or accumulating mud
        bool anyWet = false;
        bool anyMud = false;
        if (!rainWettingActive) {
            const std::size_t n = wetness_grid_.size();
            for (std::size_t idx = 0; idx < n; ++idx) {
                const float w = std::max(0.0f, wetness_grid_[idx] - dryStep);
                const float m = mud_grid_[idx];
                wetness_grid_[idx] = w;
                upload_bytes_[idx * 2u + 0u] = static_cast<std::uint8_t>(std::lround(w * 255.0f));
                upload_bytes_[idx * 2u + 1u] = static_cast<std::uint8_t>(std::lround(m * 255.0f));
                if (w > 0.0f) anyWet = true;
                if (m > 0.0f) anyMud = true;
            }
        } else {
            std::size_t idx = 0;
            for (std::uint32_t iz = 0; iz < kDepth; ++iz) {
                const bool endCap = (iz == 0u || iz + 1u == kDepth);
                for (std::uint32_t iy = 0; iy < kHeight; ++iy) {
                    const float yNorm = (static_cast<float>(iy) + 0.5f) / static_cast<float>(kHeight);
                    const float upExpo = 0.25f + 0.75f * std::clamp((yNorm - 0.35f) / 0.65f, 0.0f, 1.0f);
                    for (std::uint32_t ix = 0; ix < kWidth; ++ix) {
                        const bool sideShell = (ix == 0u || ix + 1u == kWidth);
                        const float exposure = (yNorm >= 0.40f) ? upExpo : ((sideShell || endCap) ? 0.14f : 0.0f);
                        float w = std::max(0.0f, wetness_grid_[idx] - dryStep);
                        const float rainTarget = std::clamp(0.40f + 0.55f * rainWetIntensity, 0.0f, 0.95f) * upExpo;
                        if (exposure > 0.0f && w < rainTarget) {
                            w = std::min(rainTarget, w + rainAddRate * exposure * clampedDt);
                        }
                        const float m = mud_grid_[idx];
                        wetness_grid_[idx] = w;
                        upload_bytes_[idx * 2u + 0u] = static_cast<std::uint8_t>(std::lround(w * 255.0f));
                        upload_bytes_[idx * 2u + 1u] = static_cast<std::uint8_t>(std::lround(m * 255.0f));
                        if (w > 0.0f) anyWet = true;
                        if (m > 0.0f) anyMud = true;
                        ++idx;
                    }
                }
            }
        }
        has_active_ = anyWet;
        mud_has_active_ = anyMud;
        gpu_dirty_ = true;
        return true;
    }

    // Inside lagoon bounds: incremental world-space vector addition (no matrix multiplies in loop)
    const auto& cw = input.chassis_world;
    const float forwardSpeed = (input.telemetry_valid && !input.reverse_lights_on && input.current_gear >= 0)
        ? std::max(0.0f, input.chassis_speed_mps)
        : 0.0f;
    // Front bumper / lower grille world height (-Z is vehicle forward)
    const float frontRefY =
        cw[1] * 0.0f + cw[5] * 0.28f + cw[9] * (-1.92f) + ty;
    const float frontSubmersion = std::max(0.0f, input.water_level_y - frontRefY);
    const float bowWaveBase = (frontSubmersion > 0.02f && forwardSpeed > 0.15f)
        ? std::clamp(forwardSpeed * 0.14f * std::clamp(frontSubmersion * 3.0f, 0.25f, 1.2f), 0.0f, 0.55f)
        : 0.0f;

    const float dx = (input.bounds_max[0] - input.bounds_min[0]) / static_cast<float>(kWidth);
    const float dy = (input.bounds_max[1] - input.bounds_min[1]) / static_cast<float>(kHeight);
    const float dz = (input.bounds_max[2] - input.bounds_min[2]) / static_cast<float>(kDepth);

    const float waveTime = input.water_visual_time_sec;
    std::array<float, kDepth> bowWaveZ{};
    std::array<float, kDepth> lagoonWaveZ{};
    for (std::uint32_t iz = 0; iz < kDepth; ++iz) {
        const float lz = input.bounds_min[2] + (static_cast<float>(iz) + 0.5f) * dz;
        const float frontMask = std::clamp((-0.35f - lz) / (-0.35f - input.bounds_min[2]), 0.0f, 1.0f);
        const float frontCurve = frontMask * frontMask * (3.0f - 2.0f * frontMask);
        bowWaveZ[iz] = bowWaveBase * frontCurve;
        lagoonWaveZ[iz] = 0.015f * std::sin(waveTime * 2.8f + lz * 1.6f);
    }
    std::array<float, kWidth> bowWaveXFactor{};
    for (std::uint32_t ix = 0; ix < kWidth; ++ix) {
        const float lx = input.bounds_min[0] + (static_cast<float>(ix) + 0.5f) * dx;
        const float normX = lx / 0.96f;
        const float arch = 1.0f - 0.28f * normX * normX;
        const float asym = 1.0f + 0.14f * std::sin(waveTime * 4.2f + lx * 3.6f);
        bowWaveXFactor[ix] = arch * asym;
    }

    const float lx0 = input.bounds_min[0] + 0.5f * dx;
    const float ly0 = input.bounds_min[1] + 0.5f * dy;
    const float lz0 = input.bounds_min[2] + 0.5f * dz;

    const float origX = cw[0] * lx0 + cw[4] * ly0 + cw[8]  * lz0 + tx;
    const float origY = cw[1] * lx0 + cw[5] * ly0 + cw[9]  * lz0 + ty;
    const float origZ = cw[2] * lx0 + cw[6] * ly0 + cw[10] * lz0 + tz;

    const float stepXx = cw[0] * dx, stepXy = cw[1] * dx, stepXz = cw[2] * dx;
    const float stepYx = cw[4] * dy, stepYy = cw[5] * dy, stepYz = cw[6] * dy;
    const float stepZx = cw[8] * dz, stepZy = cw[9] * dz, stepZz = cw[10] * dz;

    bool anyWet = false;
    bool anyMud = false;
    std::size_t idx = 0;
    float rowZx = origX, rowZy = origY, rowZz = origZ;
    for (std::uint32_t iz = 0; iz < kDepth; ++iz) {
        const float sliceBowZ = bowWaveZ[iz];
        const float sliceLagoonWave = lagoonWaveZ[iz];
        float rowYx = rowZx, rowYy = rowZy, rowYz = rowZz;
        for (std::uint32_t iy = 0; iy < kHeight; ++iy) {
            const float yNormRain = (static_cast<float>(iy) + 0.5f) / static_cast<float>(kHeight);
            const float upExpoRain = 0.25f + 0.75f * std::clamp((yNormRain - 0.35f) / 0.65f, 0.0f, 1.0f);
            const bool endCapRain = (iz == 0u || iz + 1u == kDepth);
            float wx = rowYx, wy = rowYy, wz = rowYz;
            for (std::uint32_t ix = 0; ix < kWidth; ++ix) {
                const float effectiveWaterY = waterY + sliceLagoonWave + sliceBowZ * bowWaveXFactor[ix];
                float w = std::max(0.0f, wetness_grid_[idx] - dryStep);
                if (rainWettingActive) {
                    const bool sideShellRain = (ix == 0u || ix + 1u == kWidth);
                    const float exposure = (yNormRain >= 0.40f) ? upExpoRain : ((sideShellRain || endCapRain) ? 0.14f : 0.0f);
                    const float rainTarget = std::clamp(0.40f + 0.55f * rainWetIntensity, 0.0f, 0.95f) * upExpoRain;
                    if (exposure > 0.0f && w < rainTarget) {
                        w = std::min(rainTarget, w + rainAddRate * exposure * clampedDt);
                    }
                }
                float m = mud_grid_[idx];
                if (wy <= effectiveWaterY + 0.35f &&
                    wx >= input.lagoon_min_x &&
                    wx <= input.lagoon_min_x + input.lagoon_size_x &&
                    wz >= input.lagoon_min_z &&
                    wz <= input.lagoon_min_z + input.lagoon_size_z &&
                    input.terrain->sampleHeight(wx, wz) <= waterY + 0.05f) {
                    if (wy <= effectiveWaterY) {
                        w = 1.0f;
                        m = std::max(0.0f, m - washStep);
                    } else {
                        if (wy <= effectiveWaterY + splashZone) {
                            const float splash = 1.0f - (wy - effectiveWaterY) / splashZone;
                            w = std::max(w, splash);
                        }
                        m = std::max(0.0f, m - splashWashStep);
                    }
                }
                w = std::clamp(w, 0.0f, 1.0f);
                m = std::clamp(m, 0.0f, 1.0f);
                wetness_grid_[idx] = w;
                mud_grid_[idx] = m;
                upload_bytes_[idx * 2u + 0u] = static_cast<std::uint8_t>(std::lround(w * 255.0f));
                upload_bytes_[idx * 2u + 1u] = static_cast<std::uint8_t>(std::lround(m * 255.0f));
                if (w > 0.0f) anyWet = true;
                if (m > 0.0f) anyMud = true;
                ++idx;
                wx += stepXx; wy += stepXy; wz += stepXz;
            }
            rowYx += stepYx; rowYy += stepYy; rowYz += stepYz;
        }
        rowZx += stepZx; rowZy += stepZy; rowZz += stepZz;
    }
    has_active_ = anyWet;
    mud_has_active_ = anyMud;
    if (anyWet || anyMud || mudUpdated || gpu_dirty_) {
        gpu_dirty_ = true;
        return true;
    }
    return false;
}

} // namespace offroad::world
