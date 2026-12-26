#include "app/HudController.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace offroad::app {
namespace {

int computePrecipKindTag(const offroad::world::PrecipitationDiagnostics& p) noexcept {
    if (p.intensity <= 1.0e-4f) {
        return 0;
    }
    if (p.mode == offroad::world::PrecipitationMode::Hail || p.hail_weight >= 0.5f) {
        return 4;
    }
    if (p.rain_weight > 0.15f && p.snow_weight > 0.15f) {
        return 2;
    }
    if (p.snow_weight >= p.rain_weight) {
        return 3;
    }
    return 1;
}

const char* formatSlipValue(float s, std::span<char> buf) noexcept {
    if (s > 1.0e6f) {
        std::snprintf(buf.data(), buf.size(), "INF");
    } else {
        std::snprintf(buf.data(), buf.size(), "%.2f", s);
    }
    return buf.data();
}

} // namespace

HudController::HudController(bool defaultShowDiagnostics)
    : vertices_(kMaxOverlayVertices),
      default_show_diagnostics_(defaultShowDiagnostics),
      show_diagnostics_(defaultShowDiagnostics),
      last_diag_(defaultShowDiagnostics) {}

bool HudController::updateNormal(const HudNormalUpdateInput& input, bool forceRebuild) {
    const bool diagIntervalElapsed = show_diagnostics_ &&
        (!has_refresh_time_ || (input.now - last_refresh_time_) >= kDiagRefreshInterval);

    int curHudGear = 0;
    std::uint32_t curHudSpeedKmh = 0;
    bool curHudParkingBrake = false;
    bool curHudLowRange = false;
    bool curHudFourWheelDrive = false;
    bool curHudDiffLocks = false;
    if (input.has_physics_world) {
        curHudParkingBrake = input.hand_brake_input >= 0.5f;
        curHudLowRange = input.low_range;
        curHudFourWheelDrive = input.four_wheel_drive;
        curHudDiffLocks = input.diff_locks;
        if (input.telemetry && input.telemetry->valid) {
            curHudGear = input.telemetry->current_gear;
            curHudSpeedKmh = offroad::renderer::speedMpsToKmhRounded(input.telemetry->chassis_speed_mps);
        }
    }

    const long curHudTempTenths = std::lround(input.wind_state.air_temperature_c * 10.0f);
    const int curHudPrecipKindTag = computePrecipKindTag(input.precip_diag);

    const bool hudChanged =
        curHudGear != last_hud_gear_ ||
        curHudSpeedKmh != last_hud_speed_kmh_ ||
        curHudParkingBrake != last_hud_parking_brake_ ||
        curHudLowRange != last_hud_low_range_ ||
        curHudFourWheelDrive != last_hud_four_wheel_drive_ ||
        curHudDiffLocks != last_hud_diff_locks_ ||
        curHudTempTenths != last_hud_temp_tenths_ ||
        input.precip_diag.mode != last_hud_precip_mode_ ||
        input.precip_diag.intensity_level != last_hud_precip_level_ ||
        curHudPrecipKindTag != last_hud_precip_kind_tag_ ||
        input.viewport_width != last_viewport_w_ ||
        input.viewport_height != last_viewport_h_;

    const bool controlsChanged =
        (show_controls_ != last_controls_) ||
        (show_controls_ && input.controls_text != last_controls_text_) ||
        (!show_diagnostics_ && !show_controls_ && input.controls_hint != last_controls_hint_);

    if (forceRebuild ||
        input.has_fps_sample != last_has_sample_ ||
        (input.has_fps_sample && input.fps_value != last_fps_) ||
        input.is_paused != last_paused_ ||
        show_diagnostics_ != last_diag_ ||
        controlsChanged ||
        input.placement_mode_active != last_placement_ ||
        input.camera_mode != last_cam_mode_ ||
        input.placement_moved ||
        input.scene_reset ||
        hudChanged ||
        diagIntervalElapsed) {
        rebuildNormal(input);
        last_refresh_time_ = input.now;
        has_refresh_time_ = true;
        return true;
    }
    return false;
}

bool HudController::updateBenchmark(const HudBenchmarkUpdateInput& input, bool forceRebuild) {
    const std::size_t curBenchPhase = input.action
        ? input.action->phase_index
        : std::numeric_limits<std::size_t>::max();
    const bool benchIntervalElapsed =
        !has_refresh_time_ || (input.now - last_refresh_time_) >= kDiagRefreshInterval;

    if (forceRebuild ||
        curBenchPhase != last_bench_phase_ ||
        input.has_fps_sample != last_has_sample_ ||
        (input.has_fps_sample && input.fps_value != last_fps_) ||
        input.viewport_width != last_viewport_w_ ||
        input.viewport_height != last_viewport_h_ ||
        benchIntervalElapsed) {
        rebuildBenchmark(input);
        last_refresh_time_ = input.now;
        has_refresh_time_ = true;
        return true;
    }
    return false;
}

void HudController::rebuildNormal(const HudNormalUpdateInput& input) {
    const char* simStatus = input.is_paused ? "SIMULATION PAUSED" : "SIMULATION RUNNING";
    const char* camLabel = input.camera_mode_label ? input.camera_mode_label : "FREE FLY";
    const int gpuLen = static_cast<int>(input.gpu_name.size());
    const char* gpuPtr = input.gpu_name.empty() ? "" : input.gpu_name.data();

    const int written = input.has_fps_sample
        ? std::snprintf(
            text_buf_.data(),
            text_buf_.size(),
            "GPU: %.*s\nFPS: %u\n%s | CAM: %s (C)",
            gpuLen, gpuPtr,
            input.fps_value,
            simStatus,
            camLabel
        )
        : std::snprintf(
            text_buf_.data(),
            text_buf_.size(),
            "GPU: %.*s\nFPS: --\n%s | CAM: %s (C)",
            gpuLen, gpuPtr,
            simStatus,
            camLabel
        );
    std::size_t textLen = (written > 0)
        ? std::min(static_cast<std::size_t>(written), text_buf_.size() - 1)
        : 0;

    if (input.placement_mode_active && input.has_physics_world && textLen + 1 < text_buf_.size()) {
        const auto& pos = input.chassis_position;
        const int placeWritten = std::snprintf(
            text_buf_.data() + textLen,
            text_buf_.size() - textLen,
            "\n\nVEHICLE PLACEMENT MODE (F4)\n"
            "KP4/KP6: X | KP8/KP2: Z | KP7/KP9: Y | KP1/KP3: Yaw\n"
            "POS X=%.2fm Y=%.2fm Z=%.2fm",
            pos[0], pos[1], pos[2]
        );
        if (placeWritten > 0) {
            textLen = std::min(
                textLen + static_cast<std::size_t>(placeWritten),
                text_buf_.size() - 1
            );
        }
    }

    if (show_diagnostics_ && input.has_physics_world && input.telemetry && input.telemetry->valid &&
        textLen + 1 < text_buf_.size()) {
        const auto& t = *input.telemetry;
        std::array<char, 24> longSlopeBuf{};
        std::array<char, 24> latSlopeBuf{};
        if (t.terrain_slope.longitudinal_valid) {
            std::snprintf(longSlopeBuf.data(), longSlopeBuf.size(), "%+.1fdeg", t.terrain_slope.longitudinal_deg);
        } else {
            std::snprintf(longSlopeBuf.data(), longSlopeBuf.size(), "N/A");
        }
        if (t.terrain_slope.lateral_valid) {
            std::snprintf(latSlopeBuf.data(), latSlopeBuf.size(), "%+.1fdeg", t.terrain_slope.lateral_deg);
        } else {
            std::snprintf(latSlopeBuf.data(), latSlopeBuf.size(), "N/A");
        }
        std::array<char, 16> gearBuf{};
        if (t.current_gear < 0) {
            std::snprintf(gearBuf.data(), gearBuf.size(), t.low_range_enabled ? "LR" : "R");
        } else if (t.current_gear == 0) {
            std::snprintf(gearBuf.data(), gearBuf.size(), "N");
        } else if (t.low_range_enabled) {
            std::snprintf(gearBuf.data(), gearBuf.size(), "L1");
        } else {
            std::snprintf(gearBuf.data(), gearBuf.size(), "D%d", t.current_gear);
        }
        std::array<char, 16> comHeightBuf{};
        if (t.com_height_valid) {
            std::snprintf(comHeightBuf.data(), comHeightBuf.size(), "%.2fm", t.com_height_above_ground_m);
        } else {
            std::snprintf(comHeightBuf.data(), comHeightBuf.size(), "N/A");
        }

        std::array<char, 32> iceStateBuf{};
        if (input.ice_diag.ice_entrapment > 0.05f) {
            const int pct = static_cast<int>(std::lround(input.ice_diag.ice_entrapment * 100.0f));
            std::snprintf(iceStateBuf.data(), iceStateBuf.size(), "FROZEN IN ICE (%d%%)", pct);
        } else {
            const char* st =
                (input.ice_diag.state == offroad::world::LagoonIceState::Breaking) ? "BREAKING" :
                (input.ice_diag.state == offroad::world::LagoonIceState::SafeIce) ? "SAFE ICE" :
                (input.ice_diag.state == offroad::world::LagoonIceState::ThinIce) ? "THIN ICE" :
                "OPEN WATER";
            std::snprintf(iceStateBuf.data(), iceStateBuf.size(), "%s", st);
        }

        const auto& precipDiag = input.precip_diag;
        const char* precipModeStr =
            (precipDiag.mode == offroad::world::PrecipitationMode::Hail) ? "HAIL" : "AUTO";
        const auto& snowDiag = input.snow_diag;
        const char* snowStateStr =
            (snowDiag.state == offroad::world::SnowSurfaceState::Melting) ? "MELTING" :
            (snowDiag.state == offroad::world::SnowSurfaceState::Wet) ? "WET" :
            (snowDiag.state == offroad::world::SnowSurfaceState::Dry) ? "DRY" : "CLEAR";

        const offroad::physics::DrivetrainState defaultDt{};
        const auto& dtState = input.drivetrain ? *input.drivetrain : defaultDt;
        std::array<char, 16> slipCenterBuf{};
        std::array<char, 16> slipFrontBuf{};
        std::array<char, 16> slipRearBuf{};

        std::array<char, 48> artBuf{};
        if (t.is_articulated) {
            std::snprintf(
                artBuf.data(),
                artBuf.size(),
                " | ART yaw=%+.1fd roll=%+.1fd",
                t.articulation_yaw_deg,
                t.articulation_roll_deg
            );
        }
        std::array<char, 96> trackBuf{};
        if (t.is_tracked) {
            unsigned groundedTrackWheels = 0u;
            for (std::size_t tw = 0; tw < t.track_wheel_count && tw < 12; ++tw) {
                if (t.track_wheel_contact[tw]) ++groundedTrackWheels;
            }
            std::snprintf(
                trackBuf.data(),
                trackBuf.size(),
                "\nTRACK: L v=%+.2fm/s r=%+.2f d=%+.1fm | R v=%+.2fm/s r=%+.2f d=%+.1fm | %u/12",
                t.track_linear_vel_mps[0], t.track_ratio[0], t.track_scroll_dist_m[0],
                t.track_linear_vel_mps[1], t.track_ratio[1], t.track_scroll_dist_m[1],
                groundedTrackWheels
            );
        }

        const int diagWritten = std::snprintf(
            text_buf_.data() + textLen,
            text_buf_.size() - textLen,
            "\n\nDIAGNOSTICS (F3)\n"
            "%s len=%.3fm comp=%3.0f%% F=%6.0fN w=%+5.1fr/s sink=%.2fm %s\n"
            "%s len=%.3fm comp=%3.0f%% F=%6.0fN w=%+5.1fr/s sink=%.2fm %s\n"
            "%s len=%.3fm comp=%3.0f%% F=%6.0fN w=%+5.1fr/s sink=%.2fm %s\n"
            "%s len=%.3fm comp=%3.0f%% F=%6.0fN w=%+5.1fr/s sink=%.2fm %s\n"
            "SLIP FL(%.2f,%.1fd) FR(%.2f,%.1fd) RL(%.2f,%.1fd) RR(%.2f,%.1fd)\n"
            "CHASSIS v=%.2fm/s vy=%+.2fm/s | pitch=%+.1fd roll=%+.1fd rRate=%+.1fd/s%s\n"
            "DYN: comH=%s latA=%+.2fm/s2 (%+.2fg) | SLOPE long=%s lat=%s\n"
            "DRIVE thr=%.2f brk=%.2f hb=%.0f gear=%s rpm=%.0f | %s DIFF=%s\n"
            "FORCES: drv=%+.1fkN grav=%+.1fkN sandRR=%.1fkN rut=%.1fkN belly=%.1fkN plow=%.1fkN\n"
            "TORQUE: %.1f/%.1f slip(C=%s F=%s R=%s) | STEER in=%+.2f FL=%+.1fd FR=%+.1fd\n"
            "GRASS chunks=%u tufts=%u tris=%u LOD(%u/%u/%u)\n"
            "WIND dir=(%+.2f,%+.2f) base=%.2fm/s gust=%.2fm/s eff=%.2fm/s\n"
            "ICE: max=%.1fcm under=%.1fcm cap=%.0fkg %s\n"
            "PRECIP: mode=%s lvl=%d rain=%.2f snow=%.2f hail=%.2f n=%u drift=(%+.2f,%+.2f)m/s\n"
            "SNOW: depth=%.1fcm cap=%.1fcm pile=%.2fm3 wet=%.0f%% under=%.1fcm wheels=%u/4 %s%s%s%s",
            t.wheels[0].label, t.wheels[0].suspension_length_m, t.wheels[0].compression_norm * 100.0f,
            t.wheels[0].spring_force_n, t.wheels[0].angular_velocity_rad_s, t.wheels[0].wheel_sinkage_m, t.wheels[0].has_contact ? "HIT" : "AIR",
            t.wheels[1].label, t.wheels[1].suspension_length_m, t.wheels[1].compression_norm * 100.0f,
            t.wheels[1].spring_force_n, t.wheels[1].angular_velocity_rad_s, t.wheels[1].wheel_sinkage_m, t.wheels[1].has_contact ? "HIT" : "AIR",
            t.wheels[2].label, t.wheels[2].suspension_length_m, t.wheels[2].compression_norm * 100.0f,
            t.wheels[2].spring_force_n, t.wheels[2].angular_velocity_rad_s, t.wheels[2].wheel_sinkage_m, t.wheels[2].has_contact ? "HIT" : "AIR",
            t.wheels[3].label, t.wheels[3].suspension_length_m, t.wheels[3].compression_norm * 100.0f,
            t.wheels[3].spring_force_n, t.wheels[3].angular_velocity_rad_s, t.wheels[3].wheel_sinkage_m, t.wheels[3].has_contact ? "HIT" : "AIR",
            t.wheels[0].longitudinal_slip, t.wheels[0].lateral_slip_deg,
            t.wheels[1].longitudinal_slip, t.wheels[1].lateral_slip_deg,
            t.wheels[2].longitudinal_slip, t.wheels[2].lateral_slip_deg,
            t.wheels[3].longitudinal_slip, t.wheels[3].lateral_slip_deg,
            t.chassis_speed_mps, t.chassis_vertical_velocity_mps,
            t.chassis_pitch_deg, t.chassis_roll_deg, t.roll_angular_velocity_deg_s,
            artBuf.data(),
            comHeightBuf.data(), t.lateral_acceleration_mps2, t.lateral_acceleration_g,
            longSlopeBuf.data(), latSlopeBuf.data(),
            t.throttle_input, t.brake_input, t.hand_brake_input, gearBuf.data(), t.engine_rpm,
            t.low_range_enabled ? "4L" : (dtState.four_wheel_drive ? "4H" : "2H"),
            dtState.diff_locks_enabled ? "LOCKED" : "OPEN",
            t.force_budget.tire_drive_force_n * 0.001f,
            t.force_budget.gravity_parallel_n * 0.001f,
            t.force_budget.sand_rolling_drag_n * 0.001f,
            t.force_budget.rut_wall_drag_n * 0.001f,
            t.force_budget.belly_drag_n * 0.001f,
            t.force_budget.plow_drag_n * 0.001f,
            dtState.front_torque_ratio,
            dtState.rear_torque_ratio,
            formatSlipValue(dtState.center_limited_slip_ratio, slipCenterBuf),
            formatSlipValue(dtState.front_limited_slip_ratio, slipFrontBuf),
            formatSlipValue(dtState.rear_limited_slip_ratio, slipRearBuf),
            t.steering_input, t.wheels[0].steer_angle_deg, t.wheels[1].steer_angle_deg,
            input.grass_stats.visible_chunks, input.grass_stats.visible_tufts, input.grass_stats.visible_triangles,
            input.grass_stats.lod0_chunks, input.grass_stats.lod1_chunks, input.grass_stats.lod2_chunks,
            input.wind_state.direction_xz[0], input.wind_state.direction_xz[1],
            input.wind_state.base_speed_mps, input.wind_state.gust_strength_mps,
            input.wind_state.effective_speed_mps,
            input.ice_diag.max_thickness_m * 100.0f,
            input.ice_diag.under_vehicle_thickness_m * 100.0f,
            input.ice_diag.under_vehicle_capacity_kg,
            iceStateBuf.data(),
            precipModeStr, precipDiag.intensity_level,
            precipDiag.rain_weight, precipDiag.snow_weight, precipDiag.hail_weight,
            precipDiag.active_particles,
            precipDiag.wind_drift_xz_mps[0], precipDiag.wind_drift_xz_mps[1],
            snowDiag.snow_depth_m * 100.0f,
            snowDiag.accum_cap_m * 100.0f,
            snowDiag.bumper_pile_m3,
            snowDiag.snow_wetness * 100.0f,
            snowDiag.snow_under_vehicle_m * 100.0f,
            snowDiag.under_wheel_count,
            snowStateStr,
            snowDiag.actively_plowing ? " PLOW" : "",
            snowDiag.underbody_stuck ? " STUCK/BELLY" : "",
            trackBuf.data()
        );
        if (diagWritten > 0) {
            textLen = std::min(
                textLen + static_cast<std::size_t>(diagWritten),
                text_buf_.size() - 1
            );
        }
        if (!input.tree_poses.empty() && textLen + 64 < text_buf_.size()) {
            std::size_t standingCount = 0;
            std::size_t activeDisturbed = 0;
            float minIntegrity = 1.0f;
            for (const auto& tp : input.tree_poses) {
                if (tp.state == offroad::physics::DestructibleTreeState::Standing) {
                    ++standingCount;
                }
                if (tp.state != offroad::physics::DestructibleTreeState::Standing ||
                    tp.root_integrity < 0.999f) {
                    ++activeDisturbed;
                }
                minIntegrity = std::min(minIntegrity, tp.root_integrity);
            }
            if (activeDisturbed > 0) {
                const int treeWritten = std::snprintf(
                    text_buf_.data() + textLen,
                    text_buf_.size() - textLen,
                    "\nTREE: standing=%zu/%zu minRoot=%.0f%%",
                    standingCount,
                    input.tree_poses.size(),
                    minIntegrity * 100.0f
                );
                if (treeWritten > 0) {
                    textLen = std::min(
                        textLen + static_cast<std::size_t>(treeWritten),
                        text_buf_.size() - 1
                    );
                }
            }
        }
        if (input.damage) {
            const auto& dmg = *input.damage;
            int flatCount = 0;
            int bentCount = 0;
            if (!input.is_tracked) {
                for (const auto& wd : dmg.wheels) {
                    if (wd.tire_deflation > 0.15f) {
                        ++flatCount;
                    }
                    if (std::abs(wd.bent_camber_rad) > 0.02f || std::abs(wd.bent_toe_rad) > 0.02f) {
                        ++bentCount;
                    }
                }
            }
            const char* wreckTag = dmg.front_wheels_jammed
                ? " | WRECKED (ENGINE DEAD)"
                : (dmg.engine_disabled ? " | ENGINE DEAD" : "");
            const int dmgWritten = input.is_tracked
                ? std::snprintf(
                    text_buf_.data() + textLen,
                    text_buf_.size() - textLen,
                    "\nDMG: hits=%u dent=%.0f%% F=%.0f%% R=%.0f%% L=%.0f%% Rg=%.0f%% | TRK L=%.0f%% R=%.0f%%%s",
                    dmg.impact_count,
                    dmg.maxImpactStrength() * 100.0f,
                    dmg.zone_front * 100.0f,
                    dmg.zone_rear * 100.0f,
                    dmg.zone_left * 100.0f,
                    dmg.zone_right * 100.0f,
                    dmg.track_damage[0] * 100.0f,
                    dmg.track_damage[1] * 100.0f,
                    wreckTag
                )
                : std::snprintf(
                    text_buf_.data() + textLen,
                    text_buf_.size() - textLen,
                    "\nDMG: hits=%u dent=%.0f%% F=%.0f%% R=%.0f%% L=%.0f%% Rg=%.0f%% | WHL flat=%d bent=%d%s",
                    dmg.impact_count,
                    dmg.maxImpactStrength() * 100.0f,
                    dmg.zone_front * 100.0f,
                    dmg.zone_rear * 100.0f,
                    dmg.zone_left * 100.0f,
                    dmg.zone_right * 100.0f,
                    flatCount,
                    bentCount,
                    wreckTag
                );
            if (dmgWritten > 0) {
                textLen = std::min(
                    textLen + static_cast<std::size_t>(dmgWritten),
                    text_buf_.size() - 1
                );
            }
        }
        if (input.walker_diag != nullptr && input.walker_diag->valid &&
            textLen + 1 < text_buf_.size()) {
            const auto& wd = *input.walker_diag;
            char frzBuf[32]{};
            if (wd.ice_entrapment > 0.01f) {
                std::snprintf(
                    frzBuf,
                    sizeof(frzBuf),
                    wd.belly_frozen_in_ice ? " ICE=BELLY_FRZ(%.0f%%)" : " frz=%.0f%%",
                    wd.ice_entrapment * 100.0f
                );
            }
            int wWritten = std::snprintf(
                text_buf_.data() + textLen,
                text_buf_.size() - textLen,
                "\nWALKER: mode=TROT freq=%.2fHz stride=%.2fm stepH=%.2fm grnd=%d/4 v=%.2fm/s dirt=%.0f%%%s",
                wd.gait_freq_hz,
                wd.stride_length_m,
                wd.step_height_m,
                wd.grounded_leg_count,
                wd.horiz_speed_mps,
                wd.chassis_dirt * 100.0f,
                frzBuf
            );
            if (wWritten > 0) {
                textLen = std::min(
                    textLen + static_cast<std::size_t>(wWritten),
                    text_buf_.size() - 1
                );
            }
            static constexpr std::array<const char*, 4> kLegLabels{"FL", "FR", "RL", "RR"};
            for (std::size_t li = 0; li < 4 && textLen + 1 < text_buf_.size(); ++li) {
                const auto& ld = wd.legs[li];
                char subBuf[64]{};
                if (ld.water_submersion_m > 0.001f && ld.frozen_in_ice) {
                    if (ld.ice_pull_force_n > 100.0f) {
                        std::snprintf(subBuf, sizeof(subBuf), " sub=%.2fm FROZEN pull=%.1fkN", ld.water_submersion_m, ld.ice_pull_force_n * 0.001f);
                    } else {
                        std::snprintf(subBuf, sizeof(subBuf), " sub=%.2fm FROZEN", ld.water_submersion_m);
                    }
                } else if (ld.water_submersion_m > 0.001f) {
                    std::snprintf(subBuf, sizeof(subBuf), " sub=%.2fm", ld.water_submersion_m);
                } else if (ld.frozen_in_ice) {
                    if (ld.ice_pull_force_n > 100.0f) {
                        std::snprintf(subBuf, sizeof(subBuf), " FROZEN pull=%.1fkN", ld.ice_pull_force_n * 0.001f);
                    } else {
                        std::snprintf(subBuf, sizeof(subBuf), " FROZEN");
                    }
                }
                wWritten = std::snprintf(
                    text_buf_.data() + textLen,
                    text_buf_.size() - textLen,
                    "\n  %s %s ph=%.2f drift=%.2fm ik=%.0f%% comp=%.2f dirt=%.0f%%%s",
                    kLegLabels[li],
                    ld.swinging ? "SWING " : "STANCE",
                    ld.phase,
                    ld.anchor_drift_m,
                    ld.ik_reach_pct,
                    ld.last_compaction,
                    ld.dirt_amount * 100.0f,
                    subBuf
                );
                if (wWritten > 0) {
                    textLen = std::min(
                        textLen + static_cast<std::size_t>(wWritten),
                        text_buf_.size() - 1
                    );
                }
            }
        }
    }

    if (!show_diagnostics_ && !show_controls_ && !input.controls_hint.empty() &&
        textLen + 1 < text_buf_.size()) {
        const int hintWritten = std::snprintf(
            text_buf_.data() + textLen,
            text_buf_.size() - textLen,
            "\n%.*s",
            static_cast<int>(input.controls_hint.size()),
            input.controls_hint.data()
        );
        if (hintWritten > 0) {
            textLen = std::min(
                textLen + static_cast<std::size_t>(hintWritten),
                text_buf_.size() - 1
            );
        }
    }

    last_text_len_ = textLen;
    offroad::renderer::OverlayTextStyle overlayStyle{};
    if (show_diagnostics_) {
        overlayStyle.pixel_scale = std::clamp(static_cast<float>(input.viewport_height) / 300.0f, 3.2f, 5.0f);
        overlayStyle.shadow_offset_px = 2.0f;
        overlayStyle.text_color = {0.96f, 0.98f, 1.00f, 1.0f};
        overlayStyle.backdrop_color = {0.04f, 0.05f, 0.07f, 0.76f};
        overlayStyle.backdrop_padding_px = 14.0f;
    }
    const std::string_view topText(text_buf_.data(), textLen);
    vertex_count_ = offroad::renderer::buildOverlayTextVertices(
        topText,
        overlayStyle,
        vertices_
    );

    if (show_controls_ && !input.controls_text.empty()) {
        std::size_t topLines = 1;
        for (char ch : topText) {
            if (ch == '\n') {
                ++topLines;
            }
        }
        const float topBoxH = (static_cast<float>(topLines - 1) * 10.0f + 7.0f) * overlayStyle.pixel_scale;
        const float topPad = (overlayStyle.backdrop_color[3] > 0.0f)
            ? std::max(0.0f, overlayStyle.backdrop_padding_px)
            : 0.0f;
        const float topBottomY = overlayStyle.origin_y + topBoxH + topPad;

        offroad::renderer::OverlayTextStyle controlsStyle{};
        const float defaultScale = std::clamp(static_cast<float>(input.viewport_height) / 480.0f, 1.8f, 3.0f);
        controlsStyle.shadow_offset_px = 1.5f;
        controlsStyle.text_color = {0.96f, 0.98f, 1.00f, 1.0f};
        controlsStyle.shadow_color = {0.0f, 0.0f, 0.0f, 0.80f};
        controlsStyle.backdrop_color = {0.04f, 0.05f, 0.07f, 0.78f};
        controlsStyle.backdrop_padding_px = 12.0f;
        controlsStyle.origin_x = overlayStyle.origin_x;
        controlsStyle.origin_y = topBottomY + 14.0f + controlsStyle.backdrop_padding_px;

        std::size_t controlsLines = 1;
        for (char ch : input.controls_text) {
            if (ch == '\n') {
                ++controlsLines;
            }
        }
        const float availH = std::max(
            60.0f,
            static_cast<float>(input.viewport_height) - controlsStyle.origin_y - 14.0f - controlsStyle.backdrop_padding_px
        );
        const float lineFactor = static_cast<float>(controlsLines - 1) * 10.0f + 7.0f;
        controlsStyle.pixel_scale = std::clamp(std::min(defaultScale, availH / lineFactor), 1.0f, 3.0f);

        offroad::renderer::appendOverlayTextVertices(
            input.controls_text,
            controlsStyle,
            vertices_,
            vertex_count_
        );
    }

    int hudGear = 0;
    float hudSpeedMps = 0.0f;
    bool hudParkingBrake = false;
    bool hudLowRange = false;
    bool hudFourWheelDrive = false;
    bool hudDiffLocks = false;
    if (input.has_physics_world) {
        hudParkingBrake = input.hand_brake_input >= 0.5f;
        hudLowRange = input.low_range;
        hudFourWheelDrive = input.four_wheel_drive;
        hudDiffLocks = input.diff_locks;
        if (input.telemetry && input.telemetry->valid) {
            hudGear = input.telemetry->current_gear;
            hudSpeedMps = input.telemetry->chassis_speed_mps;
        }
    }
    offroad::renderer::appendVehicleInstrumentHudVertices(
        hudGear,
        hudSpeedMps,
        static_cast<float>(input.viewport_width),
        static_cast<float>(input.viewport_height),
        vertices_,
        vertex_count_,
        hudParkingBrake,
        hudLowRange,
        hudFourWheelDrive,
        hudDiffLocks
    );

    if (input.has_physics_world && input.damage) {
        const auto& dmg = *input.damage;
        offroad::renderer::VehicleDamageHudState dmgHud{};
        dmgHud.is_tracked = input.is_tracked;
        dmgHud.zone_front = dmg.zone_front;
        dmgHud.zone_rear = dmg.zone_rear;
        dmgHud.zone_left = dmg.zone_left;
        dmgHud.zone_right = dmg.zone_right;
        dmgHud.track_damage = dmg.track_damage;
        dmgHud.engine_health = dmg.engine_health;
        dmgHud.engine_disabled = dmg.engine_disabled;
        for (std::size_t wi = 0; wi < 4; ++wi) {
            dmgHud.wheel_health[wi] = dmg.wheels[wi].health;
            dmgHud.wheel_deflation[wi] = dmg.wheels[wi].tire_deflation;
            dmgHud.wheel_bent[wi] = std::abs(dmg.wheels[wi].bent_camber_rad) > 0.03f ||
                                    std::abs(dmg.wheels[wi].bent_toe_rad) > 0.03f;
        }
        offroad::renderer::appendVehicleDamageHudVertices(
            dmgHud,
            static_cast<float>(input.viewport_width),
            static_cast<float>(input.viewport_height),
            vertices_,
            vertex_count_
        );
    }

    const float curAirTempC = input.wind_state.air_temperature_c;
    offroad::renderer::appendAmbientTemperatureHudVertices(
        curAirTempC,
        static_cast<float>(input.viewport_width),
        static_cast<float>(input.viewport_height),
        vertices_,
        vertex_count_
    );
    const auto& hudPrecip = input.precip_diag;
    offroad::renderer::appendPrecipitationHudVertices(
        hudPrecip.mode,
        hudPrecip.intensity,
        hudPrecip.rain_weight,
        hudPrecip.snow_weight,
        hudPrecip.hail_weight,
        static_cast<float>(input.viewport_width),
        static_cast<float>(input.viewport_height),
        vertices_,
        vertex_count_
    );

    last_hud_gear_ = hudGear;
    last_hud_speed_kmh_ = offroad::renderer::speedMpsToKmhRounded(hudSpeedMps);
    last_hud_parking_brake_ = hudParkingBrake;
    last_hud_low_range_ = hudLowRange;
    last_hud_four_wheel_drive_ = hudFourWheelDrive;
    last_hud_diff_locks_ = hudDiffLocks;
    last_hud_temp_tenths_ = std::lround(curAirTempC * 10.0f);
    last_hud_precip_mode_ = hudPrecip.mode;
    last_hud_precip_level_ = hudPrecip.intensity_level;
    last_hud_precip_kind_tag_ = computePrecipKindTag(hudPrecip);
    last_viewport_w_ = input.viewport_width;
    last_viewport_h_ = input.viewport_height;
    last_has_sample_ = input.has_fps_sample;
    last_fps_ = input.fps_value;
    last_paused_ = input.is_paused;
    last_diag_ = show_diagnostics_;
    last_controls_ = show_controls_;
    last_controls_hint_.assign(input.controls_hint);
    if (show_controls_) {
        last_controls_text_.assign(input.controls_text);
    } else {
        last_controls_text_.clear();
    }
    last_placement_ = input.placement_mode_active;
    last_cam_mode_ = input.camera_mode;
    ++revision_;
}

void HudController::rebuildBenchmark(const HudBenchmarkUpdateInput& input) {
    std::array<char, 16> fpsBuf{};
    if (input.has_fps_sample) {
        std::snprintf(fpsBuf.data(), fpsBuf.size(), "%u", input.fps_value);
    } else {
        std::snprintf(fpsBuf.data(), fpsBuf.size(), "--");
    }
    int written = 0;
    if (!input.action) {
        written = std::snprintf(
            text_buf_.data(),
            text_buf_.size(),
            "BENCHMARK [INIT] | %s FPS | ESC to abort",
            fpsBuf.data()
        );
    } else if (!input.action->is_measured) {
        const std::uint32_t wFrame = std::min(
            input.action->phase_frame + 1u,
            BenchmarkRunner::kWarmupFrames
        );
        written = std::snprintf(
            text_buf_.data(),
            text_buf_.size(),
            "BENCHMARK [WARMUP] %u/%u | %s FPS | ESC to abort",
            wFrame,
            BenchmarkRunner::kWarmupFrames,
            fpsBuf.data()
        );
    } else {
        const std::uint32_t mFrame = (input.action->global_frame >= BenchmarkRunner::kWarmupFrames)
            ? std::min(
                input.action->global_frame - BenchmarkRunner::kWarmupFrames + 1u,
                BenchmarkRunner::kMeasuredFrames
            )
            : 0u;
        written = std::snprintf(
            text_buf_.data(),
            text_buf_.size(),
            "BENCHMARK [%zu/%zu] %s | %u/%u | %s FPS | ESC to abort",
            input.action->phase_index,
            BenchmarkRunner::kMeasuredPhaseCount,
            input.action->phase_name,
            mFrame,
            BenchmarkRunner::kMeasuredFrames,
            fpsBuf.data()
        );
    }
    const std::size_t textLen = (written > 0)
        ? std::min(static_cast<std::size_t>(written), text_buf_.size() - 1)
        : 0;
    last_text_len_ = textLen;

    offroad::renderer::OverlayTextStyle benchStyle{};
    benchStyle.origin_x = 14.0f;
    benchStyle.origin_y = 14.0f;
    benchStyle.pixel_scale = std::clamp(static_cast<float>(input.viewport_height) / 540.0f, 1.8f, 2.6f);
    benchStyle.shadow_offset_px = 1.0f;
    benchStyle.text_color = {0.95f, 0.97f, 1.00f, 0.94f};
    benchStyle.shadow_color = {0.0f, 0.0f, 0.0f, 0.70f};
    benchStyle.backdrop_color = {0.03f, 0.04f, 0.06f, 0.62f};
    benchStyle.backdrop_padding_px = 8.0f;
    vertex_count_ = offroad::renderer::buildOverlayTextVertices(
        std::string_view(text_buf_.data(), textLen),
        benchStyle,
        vertices_
    );

    last_viewport_w_ = input.viewport_width;
    last_viewport_h_ = input.viewport_height;
    last_has_sample_ = input.has_fps_sample;
    last_fps_ = input.fps_value;
    last_bench_phase_ = input.action ? input.action->phase_index : std::numeric_limits<std::size_t>::max();
    ++revision_;
}

} // namespace offroad::app
