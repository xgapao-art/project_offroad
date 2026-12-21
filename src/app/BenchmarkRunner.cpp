#include "app/BenchmarkRunner.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace offroad::app {
namespace {

constexpr float kPi = 3.14159265359f;
constexpr float kTwoPi = 6.28318530718f;

float yawFromForwardXZ(float dirX, float dirZ) noexcept {
    // Vehicle local forward is -Z: yaw rotates (0, 0, -1) -> (-sin(yaw), 0, -cos(yaw)).
    return std::atan2(-dirX, -dirZ);
}

std::array<float, 2> normalizeXZ(float x, float z, float fbX = 0.0f, float fbZ = -1.0f) noexcept {
    const float len = std::hypot(x, z);
    if (len > 1.0e-4f && std::isfinite(len)) {
        return {x / len, z / len};
    }
    return {fbX, fbZ};
}

double percentileSorted(const std::vector<double>& sorted, double pct) noexcept {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1) {
        return sorted[0];
    }
    const double clamped = std::clamp(pct, 0.0, 1.0);
    const double idx = clamped * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

nlohmann::json statsToJson(const BenchmarkStats& s) {
    return nlohmann::json{
        {"frames", s.frames},
        {"total_ms", s.total_ms},
        {"avg_fps", s.avg_fps},
        {"avg_ms", s.avg_ms},
        {"p50_ms", s.p50_ms},
        {"p95_ms", s.p95_ms},
        {"p99_ms", s.p99_ms},
        {"one_percent_low_fps", s.one_percent_low_fps},
        {"min_ms", s.min_ms},
        {"max_ms", s.max_ms}
    };
}

double cleanNonNegMs(double v) noexcept {
    return (std::isfinite(v) && v >= 0.0) ? v : 0.0;
}

BenchmarkCpuBreakdown averageCpuSamples(const std::vector<BenchmarkCpuSample>& samples) noexcept {
    BenchmarkCpuBreakdown out{};
    if (samples.empty()) {
        return out;
    }
    out.samples = samples.size();
    const double invN = 1.0 / static_cast<double>(samples.size());
    for (const auto& s : samples) {
        out.physics_ms += cleanNonNegMs(s.physics_ms);
        out.world_sim_ms += cleanNonNegMs(s.world_sim_ms);
        out.uploads_ms += cleanNonNegMs(s.uploads_ms);
        out.acquire_wait_ms += cleanNonNegMs(s.acquire_wait_ms);
        out.record_ms += cleanNonNegMs(s.record_ms);
        out.submit_present_ms += cleanNonNegMs(s.submit_present_ms);
    }
    out.physics_ms *= invN;
    out.world_sim_ms *= invN;
    out.uploads_ms *= invN;
    out.acquire_wait_ms *= invN;
    out.record_ms *= invN;
    out.submit_present_ms *= invN;
    out.sum_ms = out.physics_ms + out.world_sim_ms + out.uploads_ms +
                 out.acquire_wait_ms + out.record_ms + out.submit_present_ms;
    return out;
}

BenchmarkGpuBreakdown averageGpuSamples(const std::vector<BenchmarkGpuSample>& samples) noexcept {
    BenchmarkGpuBreakdown out{};
    if (samples.empty()) {
        return out;
    }
    out.samples = samples.size();
    const double invN = 1.0 / static_cast<double>(samples.size());
    for (const auto& s : samples) {
        out.total_ms += cleanNonNegMs(s.total_ms);
        out.masks_and_transfers_ms += cleanNonNegMs(s.masks_and_transfers_ms);
        out.shadow_ms += cleanNonNegMs(s.shadow_ms);
        out.env_cubemap_ms += cleanNonNegMs(s.env_cubemap_ms);
        out.main_env_ms += cleanNonNegMs(s.main_env_ms);
        out.ssr_copy_ms += cleanNonNegMs(s.ssr_copy_ms);
        out.vehicle_fx_ui_ms += cleanNonNegMs(s.vehicle_fx_ui_ms);
    }
    out.total_ms *= invN;
    out.masks_and_transfers_ms *= invN;
    out.shadow_ms *= invN;
    out.env_cubemap_ms *= invN;
    out.main_env_ms *= invN;
    out.ssr_copy_ms *= invN;
    out.vehicle_fx_ui_ms *= invN;
    return out;
}

nlohmann::json cpuBreakdownToJson(const BenchmarkCpuBreakdown& b) {
    return nlohmann::json{
        {"samples", b.samples},
        {"cpu_physics", b.physics_ms},
        {"cpu_world_sim", b.world_sim_ms},
        {"cpu_uploads", b.uploads_ms},
        {"cpu_acquire_wait", b.acquire_wait_ms},
        {"cpu_record", b.record_ms},
        {"cpu_submit_present", b.submit_present_ms},
        {"cpu_sum", b.sum_ms}
    };
}

nlohmann::json gpuBreakdownToJson(const BenchmarkGpuBreakdown& b) {
    return nlohmann::json{
        {"samples", b.samples},
        {"gpu_total", b.total_ms},
        {"gpu_masks_and_transfers", b.masks_and_transfers_ms},
        {"gpu_shadow", b.shadow_ms},
        {"gpu_env_cubemap", b.env_cubemap_ms},
        {"gpu_main_env", b.main_env_ms},
        {"gpu_ssr_copy", b.ssr_copy_ms},
        {"gpu_vehicle_fx_ui", b.vehicle_fx_ui_ms}
    };
}

} // namespace

BenchmarkStats computeBenchmarkStats(const std::vector<double>& frameTimesMs) {
    BenchmarkStats out{};
    if (frameTimesMs.empty()) {
        return out;
    }
    out.frames = frameTimesMs.size();
    std::vector<double> sorted;
    sorted.reserve(frameTimesMs.size());
    double sum = 0.0;
    for (double v : frameTimesMs) {
        const double clean = (std::isfinite(v) && v > 0.0) ? v : 0.0;
        sorted.push_back(clean);
        sum += clean;
    }
    std::sort(sorted.begin(), sorted.end());

    out.total_ms = sum;
    out.avg_ms = sum / static_cast<double>(sorted.size());
    out.avg_fps = (out.avg_ms > 1.0e-9) ? (1000.0 / out.avg_ms) : 0.0;
    out.min_ms = sorted.front();
    out.max_ms = sorted.back();
    out.p50_ms = percentileSorted(sorted, 0.50);
    out.p95_ms = percentileSorted(sorted, 0.95);
    out.p99_ms = percentileSorted(sorted, 0.99);

    // 1% low FPS = 1000 / mean(slowest 1% of frames)
    const std::size_t slowCount = std::max<std::size_t>(
        1u,
        static_cast<std::size_t>(std::ceil(static_cast<double>(sorted.size()) * 0.01))
    );
    double slowSum = 0.0;
    for (std::size_t i = sorted.size() - slowCount; i < sorted.size(); ++i) {
        slowSum += sorted[i];
    }
    const double slowAvgMs = slowSum / static_cast<double>(slowCount);
    out.one_percent_low_fps = (slowAvgMs > 1.0e-9) ? (1000.0 / slowAvgMs) : 0.0;
    return out;
}

const std::array<BenchmarkPhaseSpec, BenchmarkRunner::kTotalSegmentCount>&
BenchmarkRunner::phaseSpecs() noexcept {
    static constexpr std::array<BenchmarkPhaseSpec, kTotalSegmentCount> kSpecs{{
        {"warmup",                 60u,  false},
        {"dry_drive_cameras",      300u, true},
        {"tree_impact_and_topple", 360u, true},
        {"lagoon_open_water",      360u, true},
        {"subzero_dry_frost",      240u, true},
        {"lagoon_bare_ice",        360u, true},
        {"blizzard_deep_snow",     420u, true},
        {"lagoon_ice_and_snow",    360u, true},
        {"frozen_world_overview",  240u, true}
    }};
    return kSpecs;
}

void BenchmarkRunner::initialize(
    const BenchmarkSceneGeometry& scene,
    const BenchmarkMetadata& metadata
) {
    scene_ = scene;
    metadata_ = metadata;
    current_frame_ = 0u;
    overall_ms_.clear();
    overall_ms_.reserve(kMeasuredFrames);
    overall_cpu_.clear();
    overall_cpu_.reserve(kMeasuredFrames);
    overall_gpu_.clear();
    overall_gpu_.reserve(kMeasuredFrames);
    for (std::size_t i = 0; i < kMeasuredPhaseCount; ++i) {
        phase_ms_[i].clear();
        phase_ms_[i].reserve(420u);
        phase_cpu_[i].clear();
        phase_cpu_[i].reserve(420u);
        phase_gpu_[i].clear();
        phase_gpu_[i].reserve(420u);
    }
    resolveSceneTargets(scene);
}

void BenchmarkRunner::setMetadata(const BenchmarkMetadata& metadata) {
    metadata_ = metadata;
}

float BenchmarkRunner::sampleGround(float x, float z) const noexcept {
    if (scene_.sample_terrain_height) {
        const float h = scene_.sample_terrain_height(x, z);
        if (std::isfinite(h)) {
            return h;
        }
    }
    return 0.0f;
}

void BenchmarkRunner::resolveSceneTargets(const BenchmarkSceneGeometry& scene) {
    targets_ = ResolvedBenchmarkTargets{};

    auto isPointClearOfLagoon = [&](float x, float z, float margin) noexcept -> bool {
        if (!scene.lagoon_enabled) {
            return true;
        }
        const float dx = x - scene.lagoon_center_x;
        const float dz = z - scene.lagoon_center_z;
        const float r = scene.lagoon_radius_m + margin;
        return (dx * dx + dz * dz) >= (r * r);
    };

    auto isRunwayClear = [&](std::size_t targetTreeIdx, float dirX, float dirZ, float runwayM) noexcept -> float {
        const auto& tp = scene.trees[targetTreeIdx];
        const float targetGroundY = sampleGround(tp[0], tp[2]);
        float minOtherTreeDist = 100.0f;
        float maxSlopeDelta = 0.0f;
        for (float d = 2.0f; d <= runwayM + 2.0f; d += 1.5f) {
            const float px = tp[0] - dirX * d;
            const float pz = tp[2] - dirZ * d;
            if (std::abs(px) > 85.0f || std::abs(pz) > 85.0f) {
                return -1.0f;
            }
            if (!isPointClearOfLagoon(px, pz, 3.5f)) {
                return -1.0f;
            }
            for (const auto& obs : scene.obstacles) {
                const float obsDist = std::hypot(px - obs.x, pz - obs.z);
                if (obsDist < obs.radius_m + 3.2f) {
                    return -1.0f;
                }
            }
            for (std::size_t oi = 0; oi < scene.trees.size(); ++oi) {
                if (oi == targetTreeIdx) continue;
                const float dist = std::hypot(px - scene.trees[oi][0], pz - scene.trees[oi][2]);
                minOtherTreeDist = std::min(minOtherTreeDist, dist);
                if (dist < 3.8f) {
                    return -1.0f;
                }
            }
            const float gy = sampleGround(px, pz);
            maxSlopeDelta = std::max(maxSlopeDelta, std::abs(gy - targetGroundY));
        }
        if (maxSlopeDelta > 2.2f) {
            return -1.0f;
        }
        return minOtherTreeDist - maxSlopeDelta * 3.0f;
    };

    // 1. Pick two distinct standing trees with clean approach runways (Tree #1: bump, Tree #2: high-speed topple)
    std::size_t bestTree1 = std::numeric_limits<std::size_t>::max();
    std::size_t bestTree2 = std::numeric_limits<std::size_t>::max();
    std::array<float, 2> bestDir1{0.0f, -1.0f};
    std::array<float, 2> bestDir2{0.0f, -1.0f};
    float bestScore1 = -1.0f;
    float bestScore2 = -1.0f;

    constexpr int kBearingSteps = 12;
    for (std::size_t ti = 0; ti < scene.trees.size(); ++ti) {
        if (!isPointClearOfLagoon(scene.trees[ti][0], scene.trees[ti][2], 2.0f)) {
            continue;
        }
        for (int bi = 0; bi < kBearingSteps; ++bi) {
            const float ang = static_cast<float>(bi) * (kTwoPi / static_cast<float>(kBearingSteps));
            const float dx = std::cos(ang);
            const float dz = std::sin(ang);
            const float score = isRunwayClear(ti, dx, dz, 8.0f);
            if (score > bestScore1) {
                bestScore1 = score;
                bestTree1 = ti;
                bestDir1 = {dx, dz};
            }
        }
    }
    for (std::size_t ti = 0; ti < scene.trees.size(); ++ti) {
        if (ti == bestTree1 || !isPointClearOfLagoon(scene.trees[ti][0], scene.trees[ti][2], 2.0f)) {
            continue;
        }
        for (int bi = 0; bi < kBearingSteps; ++bi) {
            const float ang = static_cast<float>(bi) * (kTwoPi / static_cast<float>(kBearingSteps));
            const float dx = std::cos(ang);
            const float dz = std::sin(ang);
            const float score = isRunwayClear(ti, dx, dz, 16.5f);
            if (score > bestScore2) {
                bestScore2 = score;
                bestTree2 = ti;
                bestDir2 = {dx, dz};
            }
        }
    }

    if (bestTree1 < scene.trees.size()) {
        targets_.tree1_pos = scene.trees[bestTree1];
        targets_.tree1_approach_dir_xz = bestDir1;
    } else if (!scene.trees.empty()) {
        targets_.tree1_pos = scene.trees[0];
    }

    if (bestTree2 < scene.trees.size()) {
        targets_.tree2_pos = scene.trees[bestTree2];
        targets_.tree2_approach_dir_xz = bestDir2;
    } else if (scene.trees.size() > 1) {
        targets_.tree2_pos = scene.trees[1];
    } else if (!scene.trees.empty()) {
        targets_.tree2_pos = scene.trees[0];
    }

    // Pick a third untouched standing tree for Phase 4 subzero close-up frost inspection (fallback to tree1)
    targets_.frost_tree_pos = targets_.tree1_pos;
    for (std::size_t ti = 0; ti < scene.trees.size(); ++ti) {
        if (ti != bestTree1 && ti != bestTree2) {
            targets_.frost_tree_pos = scene.trees[ti];
            break;
        }
    }

    // 2. Resolve lagoon entry bank and crossing vector straight across actual lagoon center
    if (scene.lagoon_enabled) {
        const float entryDist = scene.lagoon_radius_m + 3.0f;
        float bestBankScore = -1.0e9f;
        std::array<float, 3> bestEntry{scene.lagoon_center_x, 0.6f, scene.lagoon_center_z - entryDist};
        std::array<float, 2> bestCrossDir{0.0f, 1.0f};

        for (int bi = 0; bi < 16; ++bi) {
            const float ang = static_cast<float>(bi) * (kTwoPi / 16.0f);
            const float ex = scene.lagoon_center_x + std::cos(ang) * entryDist;
            const float ez = scene.lagoon_center_z + std::sin(ang) * entryDist;
            if (std::abs(ex) > 85.0f || std::abs(ez) > 85.0f) {
                continue;
            }
            const float groundY = sampleGround(ex, ez);
            if (groundY < scene.lagoon_water_level_y + 0.15f) {
                continue;
            }
            // Prefer clear banks well away from trees and reasonably flat near the shoreline
            float minTreeDist = 50.0f;
            for (const auto& t : scene.trees) {
                minTreeDist = std::min(minTreeDist, std::hypot(ex - t[0], ez - t[2]));
            }
            if (minTreeDist < 4.5f) {
                continue;
            }
            const float crossDx = -std::cos(ang);
            const float crossDz = -std::sin(ang);
            const float exitX = scene.lagoon_center_x + crossDx * entryDist;
            const float exitZ = scene.lagoon_center_z + crossDz * entryDist;
            if (std::abs(exitX) > 90.0f || std::abs(exitZ) > 90.0f) {
                continue;
            }
            const float score = minTreeDist - std::abs(groundY - (scene.lagoon_water_level_y + 0.45f)) * 4.0f;
            if (score > bestBankScore) {
                bestBankScore = score;
                bestEntry = {ex, groundY + 0.55f, ez};
                bestCrossDir = normalizeXZ(crossDx, crossDz, 0.0f, 1.0f);
            }
        }
        targets_.lagoon_entry_pos = bestEntry;
        targets_.lagoon_cross_dir_xz = bestCrossDir;
        targets_.lagoon_entry_yaw_rad = yawFromForwardXZ(bestCrossDir[0], bestCrossDir[1]);
    }
}

void BenchmarkRunner::locateCurrentSegment(
    std::uint32_t globalFrame,
    std::size_t& outSegIdx,
    std::uint32_t& outLocalFrame
) const noexcept {
    const auto& specs = phaseSpecs();
    std::uint32_t cursor = 0u;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        if (globalFrame < cursor + specs[i].frame_count) {
            outSegIdx = i;
            outLocalFrame = globalFrame - cursor;
            return;
        }
        cursor += specs[i].frame_count;
    }
    outSegIdx = specs.size() - 1u;
    outLocalFrame = specs.back().frame_count - 1u;
}

BenchmarkFrameAction BenchmarkRunner::prepareCurrentFrame(
    const std::array<float, 3>& vehiclePos,
    const std::array<float, 3>& vehicleFwd
) const noexcept {
    BenchmarkFrameAction act{};
    const std::uint32_t f = std::min(current_frame_, kTotalFrames - 1u);
    std::size_t segIdx = 0u;
    std::uint32_t lf = 0u;
    locateCurrentSegment(f, segIdx, lf);

    const auto& spec = phaseSpecs()[segIdx];
    act.global_frame = f;
    act.phase_index = segIdx;
    act.phase_frame = lf;
    act.phase_name = spec.name;
    act.is_measured = spec.measured;

    const auto fwdXZ = normalizeXZ(vehicleFwd[0], vehicleFwd[2], 0.0f, -1.0f);
    const std::array<float, 2> rightXZ{-fwdXZ[1], fwdXZ[0]};
    const float phaseT = static_cast<float>(lf) / static_cast<float>(std::max<std::uint32_t>(1u, spec.frame_count));

    switch (segIdx) {
        case 0: {
            // Warmup (60 frames): +10°C DRY, settle suspension & prime Vulkan pipelines
            if (lf == 0u) {
                act.set_temperature_c = 10.0f;
                act.set_precip_level = 0;
                act.set_wind_gust_override_mps = 0.0f;
                act.set_ice_thickness_m = 0.0f;
                act.set_snow_depth_m = 0.0f;
                act.clear_tracks = true;
            }
            act.drive_target = 0.0f;
            act.handbrake_target = 1.0f;
            act.camera_mode = offroad::renderer::CameraMode::FollowClose;
            break;
        }
        case 1: {
            // Phase 1 — dry_drive_cameras (300 frames): +10°C DRY S-turns + Chase -> Low Wheel Side -> Close Orbit
            if (lf == 0u) {
                const float sx = 1.5f;
                const float sz = 6.0f;
                act.repair_and_teleport = true;
                act.teleport_pos = {sx, sampleGround(sx, sz) + 0.55f, sz};
                act.teleport_yaw_rad = 0.22f; // angle gently away from boulder at (6, -15)
                act.set_temperature_c = 10.0f;
                act.set_precip_level = 0;
                act.set_wind_gust_override_mps = 1.5f;
                act.set_ice_thickness_m = 0.0f;
                act.set_snow_depth_m = 0.0f;
            }
            act.four_wheel_drive = true;
            act.diff_locks = false;
            act.drive_target = 0.72f;
            act.steering_target = 0.42f * std::sin(static_cast<float>(lf) * (kTwoPi / 120.0f));
            if (lf < 110u) {
                act.camera_mode = offroad::renderer::CameraMode::FollowClose;
            } else if (lf < 200u) {
                // Low wheel/ground side angle
                act.use_custom_look_at = true;
                const float cx = vehiclePos[0] + rightXZ[0] * 4.2f - fwdXZ[0] * 1.4f;
                const float cz = vehiclePos[2] + rightXZ[1] * 4.2f - fwdXZ[1] * 1.4f;
                act.cam_pos = {cx, std::max(vehiclePos[1] + 1.05f, sampleGround(cx, cz) + 1.05f), cz};
                act.cam_target = {vehiclePos[0], vehiclePos[1] + 0.65f, vehiclePos[2]};
            } else {
                // Smooth close orbiting cam
                act.use_custom_look_at = true;
                const float orbT = static_cast<float>(lf - 200u) / 100.0f;
                const float ang = orbT * kTwoPi * 0.85f;
                const float cx = vehiclePos[0] + std::cos(ang) * 6.8f;
                const float cz = vehiclePos[2] + std::sin(ang) * 6.8f;
                act.cam_pos = {cx, std::max(vehiclePos[1] + 2.2f, sampleGround(cx, cz) + 1.2f), cz};
                act.cam_target = {vehiclePos[0], vehiclePos[1] + 1.0f, vehiclePos[2]};
            }
            break;
        }
        case 2: {
            // Phase 2 — tree_impact_and_topple (360 frames):
            // Sub-part A (0..149): bump Tree #1 (clear bend + spring-back + leaf burst)
            // Sub-part B (150..359): high-speed impact to fracture/topple Tree #2
            auto steerTowardXZ = [&](float targetX, float targetZ, float maxSteer) noexcept -> float {
                const float toX = targetX - vehiclePos[0];
                const float toZ = targetZ - vehiclePos[2];
                const float dist = std::hypot(toX, toZ);
                if (dist < 1.6f) {
                    return 0.0f;
                }
                const float dirX = toX / dist;
                const float dirZ = toZ / dist;
                const float aheadDot = dirX * fwdXZ[0] + dirZ * fwdXZ[1];
                if (aheadDot < 0.25f) {
                    return 0.0f; // already passed trunk
                }
                const float rightDot = dirX * rightXZ[0] + dirZ * rightXZ[1];
                return std::clamp(rightDot * 1.8f, -maxSteer, maxSteer);
            };
            act.four_wheel_drive = true;
            act.diff_locks = true;
            act.low_range = false;
            if (lf < 150u) {
                const auto& t1 = targets_.tree1_pos;
                const auto& d1 = targets_.tree1_approach_dir_xz;
                const std::array<float, 2> side1{-d1[1], d1[0]};
                if (lf == 0u) {
                    const float sx = t1[0] - d1[0] * 6.8f;
                    const float sz = t1[2] - d1[1] * 6.8f;
                    act.repair_and_teleport = true;
                    act.teleport_pos = {sx, sampleGround(sx, sz) + 0.55f, sz};
                    act.teleport_yaw_rad = yawFromForwardXZ(d1[0], d1[1]);
                    act.set_temperature_c = 10.0f;
                    act.set_precip_level = 0;
                    act.set_wind_gust_override_mps = 4.5f;
                }
                // Solid bump into Tree #1 (bend + leaf burst), then reverse so trunk springs back
                if (lf < 82u) {
                    act.drive_target = 0.80f;
                    act.steering_target = steerTowardXZ(t1[0], t1[2], 0.35f);
                } else if (lf < 126u) {
                    act.drive_target = -0.65f;
                    act.steering_target = 0.0f;
                } else {
                    act.drive_target = 0.0f;
                    act.handbrake_target = 1.0f;
                }
                // Side-3/4 view framing both the moving Defender and Tree #1 + falling maple leaves
                act.use_custom_look_at = true;
                const float cx = t1[0] + side1[0] * 8.2f - d1[0] * 5.8f;
                const float cz = t1[2] + side1[1] * 8.2f - d1[1] * 5.8f;
                act.cam_pos = {cx, std::max(t1[1] + 2.8f, sampleGround(cx, cz) + 1.5f), cz};
                act.cam_target = {
                    t1[0] * 0.65f + vehiclePos[0] * 0.35f,
                    std::max(t1[1] + 2.4f, vehiclePos[1] + 1.2f),
                    t1[2] * 0.65f + vehiclePos[2] * 0.35f
                };
            } else {
                const auto& t2 = targets_.tree2_pos;
                const auto& d2 = targets_.tree2_approach_dir_xz;
                const std::array<float, 2> side2{-d2[1], d2[0]};
                if (lf == 150u) {
                    const float sx = t2[0] - d2[0] * 15.5f;
                    const float sz = t2[2] - d2[1] * 15.5f;
                    act.repair_and_teleport = true;
                    act.teleport_pos = {sx, sampleGround(sx, sz) + 0.55f, sz};
                    act.teleport_yaw_rad = yawFromForwardXZ(d2[0], d2[1]);
                }
                // Full throttle 4H straight through Tree #2's trunk center to exceed uproot impulse
                const bool driving = (lf < 310u);
                act.drive_target = driving ? 1.0f : 0.0f;
                act.handbrake_target = driving ? 0.0f : 1.0f;
                act.steering_target = driving ? steerTowardXZ(t2[0], t2[2], 0.40f) : 0.0f;
                act.use_custom_look_at = true;
                const float cx = t2[0] + side2[0] * 12.0f - d2[0] * 7.5f;
                const float cz = t2[2] + side2[1] * 12.0f - d2[1] * 7.5f;
                act.cam_pos = {cx, std::max(t2[1] + 3.8f, sampleGround(cx, cz) + 1.8f), cz};
                const float subT = std::clamp(static_cast<float>(lf - 150u) / 110.0f, 0.0f, 1.0f);
                const float vehWeight = 0.45f * (1.0f - subT);
                const float treeTargetX = t2[0] + d2[0] * (1.8f * subT);
                const float treeTargetZ = t2[2] + d2[1] * (1.8f * subT);
                act.cam_target = {
                    treeTargetX * (1.0f - vehWeight) + vehiclePos[0] * vehWeight,
                    t2[1] + 2.3f,
                    treeTargetZ * (1.0f - vehWeight) + vehiclePos[2] * vehWeight
                };
            }
            break;
        }
        case 3: {
            // Phase 3 — lagoon_open_water (360 frames): +10°C DRY, open water crossing, Chase -> Low Water Angle
            if (lf == 0u) {
                act.repair_and_teleport = true;
                act.teleport_pos = targets_.lagoon_entry_pos;
                act.teleport_yaw_rad = targets_.lagoon_entry_yaw_rad;
                act.set_temperature_c = 10.0f;
                act.set_precip_level = 0;
                act.set_wind_gust_override_mps = 2.0f;
                act.set_ice_thickness_m = 0.0f;
                act.set_snow_depth_m = 0.0f;
            }
            act.four_wheel_drive = true;
            act.diff_locks = true;
            act.low_range = true;
            act.drive_target = 0.85f;
            if (lf < 160u) {
                act.camera_mode = offroad::renderer::CameraMode::FollowClose;
            } else {
                // Low water-level angled view showcasing waves, wake, foam, SSR & wetness
                act.use_custom_look_at = true;
                const float cx = vehiclePos[0] + rightXZ[0] * 6.2f + fwdXZ[0] * 4.0f;
                const float cz = vehiclePos[2] + rightXZ[1] * 6.2f + fwdXZ[1] * 4.0f;
                const float minWaterCamY = scene_.lagoon_water_level_y + 1.05f;
                act.cam_pos = {cx, std::max({vehiclePos[1] + 1.15f, minWaterCamY, sampleGround(cx, cz) + 0.9f}), cz};
                act.cam_target = {vehiclePos[0], vehiclePos[1] + 0.65f, vehiclePos[2]};
            }
            break;
        }
        case 4: {
            // Phase 4 — subzero_dry_frost (240 frames): -7°C DRY (snowDepth=0), strong gusts, sweeping close-up FreeFly
            const auto& ft = targets_.frost_tree_pos;
            if (lf == 0u) {
                const float sx = ft[0] + 4.8f;
                const float sz = ft[2] + 4.8f;
                act.repair_and_teleport = true;
                act.teleport_pos = {sx, sampleGround(sx, sz) + 0.55f, sz};
                act.teleport_yaw_rad = yawFromForwardXZ(-1.0f, -1.0f);
                act.set_temperature_c = -7.0f;
                act.set_precip_level = 0;
                act.set_wind_gust_override_mps = 6.5f;
                act.set_ice_thickness_m = 0.0f;
                act.set_snow_depth_m = 0.0f;
            }
            act.drive_target = 0.0f;
            act.handbrake_target = 1.0f;
            act.use_custom_look_at = true;
            // Sweep close around frosted maple bark -> canopy + falling leaves -> grass + idling Defender
            const float ang = -0.8f + phaseT * kPi * 1.35f;
            const float radius = 4.2f + 2.6f * phaseT;
            const float cx = ft[0] + std::cos(ang) * radius;
            const float cz = ft[2] + std::sin(ang) * radius;
            const float cy = std::max(ft[1] + 1.25f + 1.8f * std::sin(phaseT * kPi), sampleGround(cx, cz) + 1.0f);
            act.cam_pos = {cx, cy, cz};
            // Transition focus from trunk/canopy to frosted grass & Defender
            const float blendVeh = std::clamp((phaseT - 0.55f) / 0.35f, 0.0f, 1.0f);
            act.cam_target = {
                ft[0] + (vehiclePos[0] - ft[0]) * blendVeh,
                (ft[1] + 2.4f) + ((vehiclePos[1] + 0.9f) - (ft[1] + 2.4f)) * blendVeh,
                ft[2] + (vehiclePos[2] - ft[2]) * blendVeh
            };
            break;
        }
        case 5: {
            // Phase 5 — lagoon_bare_ice (360 frames): -7°C DRY, pre-frozen crackable/drivable bare ice
            if (lf == 0u) {
                act.repair_and_teleport = true;
                act.teleport_pos = targets_.lagoon_entry_pos;
                act.teleport_yaw_rad = targets_.lagoon_entry_yaw_rad;
                act.set_temperature_c = -7.0f;
                act.set_precip_level = 0;
                act.set_wind_gust_override_mps = 2.5f;
                act.set_snow_depth_m = 0.0f;
                act.set_ice_thickness_m = 0.14f; // ~14 cm crackable/drivable bare ice for Defender 90
            }
            act.four_wheel_drive = true;
            act.diff_locks = true;
            act.low_range = false;
            act.drive_target = 0.72f;
            if (lf < 165u) {
                act.camera_mode = offroad::renderer::CameraMode::FollowClose;
            } else {
                // Low ice-surface angle
                act.use_custom_look_at = true;
                const float cx = vehiclePos[0] - rightXZ[0] * 5.8f + fwdXZ[0] * 3.8f;
                const float cz = vehiclePos[2] - rightXZ[1] * 5.8f + fwdXZ[1] * 3.8f;
                const float minIceY = scene_.lagoon_water_level_y + 1.05f;
                act.cam_pos = {cx, std::max({vehiclePos[1] + 1.05f, minIceY, sampleGround(cx, cz) + 0.9f}), cz};
                act.cam_target = {vehiclePos[0], vehiclePos[1] + 0.65f, vehiclePos[2]};
            }
            break;
        }
        case 6: {
            // Phase 6 — blizzard_deep_snow (420 frames): -7°C BLIZZARD, 18 cm baseline snow + active accumulation
            if (lf == 0u) {
                const float sx = 12.5f;
                const float sz = 10.0f;
                act.repair_and_teleport = true;
                act.teleport_pos = {sx, sampleGround(sx, sz) + 0.55f, sz};
                act.teleport_yaw_rad = -0.18f; // angle gently right into open snowfields away from boulder at (6, -15)
                act.set_temperature_c = -7.0f;
                act.set_precip_level = 4; // BLIZZARD
                act.set_wind_gust_override_mps = 7.5f;
                act.set_snow_depth_m = 0.18f;
            }
            act.four_wheel_drive = true;
            act.diff_locks = true;
            act.low_range = true;
            act.drive_target = 0.88f;
            act.steering_target = 0.28f * std::sin(static_cast<float>(lf) * (kTwoPi / 180.0f));
            if (lf < 200u) {
                act.camera_mode = offroad::renderer::CameraMode::FollowClose;
            } else {
                // Low front-bumper snow-plowing camera
                act.use_custom_look_at = true;
                const float cx = vehiclePos[0] + fwdXZ[0] * 5.4f + rightXZ[0] * 2.8f;
                const float cz = vehiclePos[2] + fwdXZ[1] * 5.4f + rightXZ[1] * 2.8f;
                act.cam_pos = {cx, std::max(vehiclePos[1] + 1.05f, sampleGround(cx, cz) + 0.95f), cz};
                act.cam_target = {vehiclePos[0] + fwdXZ[0] * 1.4f, vehiclePos[1] + 0.55f, vehiclePos[2] + fwdXZ[1] * 1.4f};
            }
            break;
        }
        case 7: {
            // Phase 7 — lagoon_ice_and_snow (360 frames): -7°C active snowfall, solid ice + deep snow cover over lagoon
            if (lf == 0u) {
                act.repair_and_teleport = true;
                act.teleport_pos = targets_.lagoon_entry_pos;
                act.teleport_yaw_rad = targets_.lagoon_entry_yaw_rad;
                act.set_temperature_c = -7.0f;
                act.set_precip_level = 4;
                act.set_wind_gust_override_mps = 5.5f;
                act.set_ice_thickness_m = 0.20f;
                act.set_snow_depth_m = 0.22f;
            }
            act.four_wheel_drive = true;
            act.diff_locks = true;
            act.low_range = true;
            act.drive_target = 0.85f;
            if (lf < 170u) {
                act.camera_mode = offroad::renderer::CameraMode::FollowClose;
            } else {
                // Angled rear-quarter rut view exposing carved bare ice under snow
                act.use_custom_look_at = true;
                const float cx = vehiclePos[0] - fwdXZ[0] * 7.2f + rightXZ[0] * 4.5f;
                const float cz = vehiclePos[2] - fwdXZ[1] * 7.2f + rightXZ[1] * 4.5f;
                act.cam_pos = {cx, std::max(vehiclePos[1] + 2.4f, sampleGround(cx, cz) + 1.4f), cz};
                act.cam_target = {vehiclePos[0] - fwdXZ[0] * 2.2f, vehiclePos[1] + 0.35f, vehiclePos[2] - fwdXZ[1] * 2.2f};
            }
            break;
        }
        case 8:
        default: {
            // Phase 8 — frozen_world_overview (240 frames): elevated wide cinematic pan over entire snowy world
            act.drive_target = 0.0f;
            act.handbrake_target = 1.0f;
            act.use_custom_look_at = true;
            const float panCenterX = scene_.lagoon_enabled ? (scene_.lagoon_center_x * 0.45f) : 0.0f;
            const float panCenterZ = scene_.lagoon_enabled ? (scene_.lagoon_center_z * 0.35f) : 0.0f;
            const float ang = -0.6f + phaseT * kPi * 1.15f;
            const float rad = 38.0f;
            const float cx = panCenterX + std::cos(ang) * rad;
            const float cz = panCenterZ + std::sin(ang) * rad;
            const float cy = std::max(18.5f, sampleGround(cx, cz) + 14.0f);
            act.cam_pos = {cx, cy, cz};
            act.cam_target = {panCenterX, sampleGround(panCenterX, panCenterZ) + 1.0f, panCenterZ};
            break;
        }
    }

    if (act.use_custom_look_at) {
        const float minTerrainCamY = sampleGround(act.cam_pos[0], act.cam_pos[2]) + 1.05f;
        const float minWaterCamY = scene_.lagoon_enabled
            ? (scene_.lagoon_water_level_y + 1.05f)
            : -1.0e9f;
        act.cam_pos[1] = std::max({act.cam_pos[1], minTerrainCamY, minWaterCamY});
    }

    return act;
}

void BenchmarkRunner::recordFrameTimeMs(double frameTimeMs) {
    if (current_frame_ >= kTotalFrames) {
        return;
    }
    std::size_t segIdx = 0u;
    std::uint32_t lf = 0u;
    locateCurrentSegment(current_frame_, segIdx, lf);
    const auto& spec = phaseSpecs()[segIdx];
    if (spec.measured && segIdx >= 1u && (segIdx - 1u) < kMeasuredPhaseCount) {
        overall_ms_.push_back(frameTimeMs);
        phase_ms_[segIdx - 1u].push_back(frameTimeMs);
    }
    ++current_frame_;
}

void BenchmarkRunner::recordFrameTimeMs(double frameTimeMs, const BenchmarkCpuSample& cpuSample) {
    if (current_frame_ >= kTotalFrames) {
        return;
    }
    std::size_t segIdx = 0u;
    std::uint32_t lf = 0u;
    locateCurrentSegment(current_frame_, segIdx, lf);
    const auto& spec = phaseSpecs()[segIdx];
    if (spec.measured && segIdx >= 1u && (segIdx - 1u) < kMeasuredPhaseCount) {
        overall_ms_.push_back(frameTimeMs);
        phase_ms_[segIdx - 1u].push_back(frameTimeMs);
        overall_cpu_.push_back(cpuSample);
        phase_cpu_[segIdx - 1u].push_back(cpuSample);
    }
    ++current_frame_;
}

void BenchmarkRunner::recordGpuSampleForFrame(
    std::uint32_t globalFrame,
    const BenchmarkGpuSample& gpuSample
) {
    if (globalFrame >= kTotalFrames) {
        return;
    }
    std::size_t segIdx = 0u;
    std::uint32_t lf = 0u;
    locateCurrentSegment(globalFrame, segIdx, lf);
    const auto& spec = phaseSpecs()[segIdx];
    if (spec.measured && segIdx >= 1u && (segIdx - 1u) < kMeasuredPhaseCount) {
        overall_gpu_.push_back(gpuSample);
        phase_gpu_[segIdx - 1u].push_back(gpuSample);
    }
}

BenchmarkStats BenchmarkRunner::computeOverallStats() const {
    return computeBenchmarkStats(overall_ms_);
}

BenchmarkStats BenchmarkRunner::computePhaseStats(std::size_t measuredPhaseIdx) const {
    if (measuredPhaseIdx >= kMeasuredPhaseCount) {
        return {};
    }
    return computeBenchmarkStats(phase_ms_[measuredPhaseIdx]);
}

BenchmarkCpuBreakdown BenchmarkRunner::computeOverallCpuBreakdown() const {
    return averageCpuSamples(overall_cpu_);
}

BenchmarkCpuBreakdown BenchmarkRunner::computePhaseCpuBreakdown(std::size_t measuredPhaseIdx) const {
    if (measuredPhaseIdx >= kMeasuredPhaseCount) {
        return {};
    }
    return averageCpuSamples(phase_cpu_[measuredPhaseIdx]);
}

BenchmarkGpuBreakdown BenchmarkRunner::computeOverallGpuBreakdown() const {
    return averageGpuSamples(overall_gpu_);
}

BenchmarkGpuBreakdown BenchmarkRunner::computePhaseGpuBreakdown(std::size_t measuredPhaseIdx) const {
    if (measuredPhaseIdx >= kMeasuredPhaseCount) {
        return {};
    }
    return averageGpuSamples(phase_gpu_[measuredPhaseIdx]);
}

std::string BenchmarkRunner::formatSummaryTable() const {
    std::ostringstream oss;
    oss << "\n==================== Project Offroad Benchmark Summary ====================\n";
    oss << "  Build Type   : " << metadata_.build_type << '\n';
    oss << "  GPU          : " << metadata_.gpu_name << '\n';
    oss << "  Resolution   : " << metadata_.width << "x" << metadata_.height << '\n';
    oss << "  Present Mode : " << metadata_.present_mode << '\n';
    oss << "  Vehicle      : " << metadata_.vehicle << '\n';
    oss << "  Frames       : " << kWarmupFrames << " warmup (excluded) + "
        << overall_ms_.size() << " measured (" << kTotalFrames << " total)\n";
    oss << "---------------------------------------------------------------------------\n";
    oss << std::left << std::setw(24) << "Phase"
        << std::right << std::setw(7) << "Frames"
        << std::setw(9) << "AvgFPS"
        << std::setw(9) << "AvgMs"
        << std::setw(9) << "p50Ms"
        << std::setw(9) << "p95Ms"
        << std::setw(9) << "p99Ms"
        << std::setw(9) << "1%Low"
        << std::setw(9) << "MinMs"
        << std::setw(9) << "MaxMs" << '\n';
    oss << "---------------------------------------------------------------------------\n";

    auto printRow = [&](const char* label, const BenchmarkStats& s) {
        oss << std::left << std::setw(24) << label
            << std::right << std::setw(7) << s.frames
            << std::fixed << std::setprecision(1) << std::setw(9) << s.avg_fps
            << std::setprecision(2) << std::setw(9) << s.avg_ms
            << std::setw(9) << s.p50_ms
            << std::setw(9) << s.p95_ms
            << std::setw(9) << s.p99_ms
            << std::setprecision(1) << std::setw(9) << s.one_percent_low_fps
            << std::setprecision(2) << std::setw(9) << s.min_ms
            << std::setw(9) << s.max_ms << '\n';
    };

    const auto& specs = phaseSpecs();
    for (std::size_t i = 0; i < kMeasuredPhaseCount; ++i) {
        printRow(specs[i + 1u].name, computePhaseStats(i));
    }
    oss << "---------------------------------------------------------------------------\n";
    printRow("OVERALL", computeOverallStats());
    oss << "===========================================================================\n";

    if (!overall_cpu_.empty()) {
        oss << "\nCPU Breakdown (avg ms)\n";
        oss << "-------------------------------------------------------------------------------------------------\n";
        oss << std::left << std::setw(24) << "Phase"
            << std::right << std::setw(9) << "Physics"
            << std::setw(10) << "WorldSim"
            << std::setw(9) << "Uploads"
            << std::setw(10) << "Acq/Wait"
            << std::setw(9) << "Record"
            << std::setw(11) << "Sub/Pres"
            << std::setw(9) << "SumMs" << '\n';
        oss << "-------------------------------------------------------------------------------------------------\n";
        auto printCpuRow = [&](const char* label, const BenchmarkCpuBreakdown& c) {
            oss << std::left << std::setw(24) << label
                << std::right << std::fixed << std::setprecision(2)
                << std::setw(9) << c.physics_ms
                << std::setw(10) << c.world_sim_ms
                << std::setw(9) << c.uploads_ms
                << std::setw(10) << c.acquire_wait_ms
                << std::setw(9) << c.record_ms
                << std::setw(11) << c.submit_present_ms
                << std::setw(9) << c.sum_ms << '\n';
        };
        for (std::size_t i = 0; i < kMeasuredPhaseCount; ++i) {
            printCpuRow(specs[i + 1u].name, computePhaseCpuBreakdown(i));
        }
        oss << "-------------------------------------------------------------------------------------------------\n";
        printCpuRow("OVERALL", computeOverallCpuBreakdown());
        oss << "=================================================================================================\n";
    }

    if (!overall_gpu_.empty()) {
        oss << "\nGPU Pass Breakdown (avg ms)\n";
        oss << "-------------------------------------------------------------------------------------------------\n";
        oss << std::left << std::setw(24) << "Phase"
            << std::right << std::setw(9) << "Total"
            << std::setw(11) << "Masks/Xfr"
            << std::setw(9) << "Shadow"
            << std::setw(10) << "EnvCube"
            << std::setw(10) << "MainEnv"
            << std::setw(9) << "SSRCopy"
            << std::setw(11) << "Veh/FX/UI" << '\n';
        oss << "-------------------------------------------------------------------------------------------------\n";
        auto printGpuRow = [&](const char* label, const BenchmarkGpuBreakdown& g) {
            oss << std::left << std::setw(24) << label
                << std::right << std::fixed << std::setprecision(2)
                << std::setw(9) << g.total_ms
                << std::setw(11) << g.masks_and_transfers_ms
                << std::setw(9) << g.shadow_ms
                << std::setw(10) << g.env_cubemap_ms
                << std::setw(10) << g.main_env_ms
                << std::setw(9) << g.ssr_copy_ms
                << std::setw(11) << g.vehicle_fx_ui_ms << '\n';
        };
        for (std::size_t i = 0; i < kMeasuredPhaseCount; ++i) {
            printGpuRow(specs[i + 1u].name, computePhaseGpuBreakdown(i));
        }
        oss << "-------------------------------------------------------------------------------------------------\n";
        printGpuRow("OVERALL", computeOverallGpuBreakdown());
        oss << "=================================================================================================\n";
    } else if (!gpu_timestamps_supported_) {
        oss << "\nGPU Pass Breakdown: unavailable (device/queue lacks Vulkan timestamp support)\n";
    }
    return oss.str();
}

std::string BenchmarkRunner::toJsonString() const {
    nlohmann::json root;
    root["metadata"] = {
        {"build_type", metadata_.build_type},
        {"gpu_name", metadata_.gpu_name},
        {"resolution", std::to_string(metadata_.width) + "x" + std::to_string(metadata_.height)},
        {"width", metadata_.width},
        {"height", metadata_.height},
        {"present_mode", metadata_.present_mode},
        {"vehicle", metadata_.vehicle},
        {"warmup_frames", kWarmupFrames},
        {"measured_frames", overall_ms_.size()},
        {"total_frames", kTotalFrames},
        {"gpu_timestamps_supported", gpu_timestamps_supported_}
    };
    nlohmann::json overallJson = statsToJson(computeOverallStats());
    if (!overall_cpu_.empty()) {
        overallJson["cpu_breakdown_ms"] = cpuBreakdownToJson(computeOverallCpuBreakdown());
    }
    if (!overall_gpu_.empty()) {
        overallJson["gpu_breakdown_ms"] = gpuBreakdownToJson(computeOverallGpuBreakdown());
    }
    root["overall"] = std::move(overallJson);

    nlohmann::json phases = nlohmann::json::array();
    const auto& specs = phaseSpecs();
    for (std::size_t i = 0; i < kMeasuredPhaseCount; ++i) {
        nlohmann::json pj = statsToJson(computePhaseStats(i));
        pj["name"] = specs[i + 1u].name;
        pj["index"] = i + 1u;
        if (!phase_cpu_[i].empty()) {
            pj["cpu_breakdown_ms"] = cpuBreakdownToJson(computePhaseCpuBreakdown(i));
        }
        if (!phase_gpu_[i].empty()) {
            pj["gpu_breakdown_ms"] = gpuBreakdownToJson(computePhaseGpuBreakdown(i));
        }
        phases.push_back(std::move(pj));
    }
    root["phases"] = std::move(phases);
    return root.dump(2) + "\n";
}

bool BenchmarkRunner::writeJsonReport(const std::filesystem::path& path, std::string& error) const {
    try {
        if (path.has_parent_path() && !path.parent_path().empty()) {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            error = "Failed to open benchmark JSON output file: " + path.string();
            return false;
        }
        const std::string json = toJsonString();
        ofs.write(json.data(), static_cast<std::streamsize>(json.size()));
        if (!ofs.good()) {
            error = "Failed writing benchmark JSON output file: " + path.string();
            return false;
        }
        return true;
    } catch (const std::exception& ex) {
        error = std::string("Exception writing benchmark JSON output: ") + ex.what();
        return false;
    }
}

} // namespace offroad::app
