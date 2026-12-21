#include "app/BenchmarkRunner.hpp"
#include "core/CliOptions.hpp"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool approxEq(double a, double b, double eps = 1e-4) {
    return std::abs(a - b) <= eps;
}

void testCliBenchmarkParsing() {
    // Default --benchmark leaves resolution unspecified (0x0) so the app launches fullscreen.
    const char* argvDefault[] = {"project_offroad", "--benchmark"};
    const auto rDef = offroad::core::parseCliOptions(2, argvDefault);
    assert(rDef.succeeded);
    assert(rDef.benchmark_mode);
    assert(!rDef.benchmark_resolution_specified);
    assert(rDef.benchmark_width == 0);
    assert(rDef.benchmark_height == 0);

    // Explicit --benchmark-resolution=WxH opts into windowed mode at WxH.
    const char* argv1[] = {
        "project_offroad",
        "--benchmark",
        "--benchmark-out=/tmp/bench_test.json",
        "--benchmark-resolution=1920x1080"
    };
    const auto r1 = offroad::core::parseCliOptions(4, argv1);
    assert(r1.succeeded);
    assert(r1.benchmark_mode);
    assert(r1.benchmark_out_path.has_value());
    assert(r1.benchmark_out_path->string() == "/tmp/bench_test.json");
    assert(r1.benchmark_resolution_specified);
    assert(r1.benchmark_width == 1920);
    assert(r1.benchmark_height == 1080);

    const char* argvBad[] = {"project_offroad", "--benchmark-resolution=100x100"};
    const auto rBad = offroad::core::parseCliOptions(2, argvBad);
    assert(!rBad.succeeded);

    const std::string usage = offroad::core::formatCliUsage("project_offroad");
    assert(usage.find("fullscreen") != std::string::npos);
}

void testPercentileAndOnePercentLowMath() {
    // 100 frames: 99 frames at 10.0 ms, 1 slowest frame at 50.0 ms
    std::vector<double> samples(99, 10.0);
    samples.push_back(50.0);
    const auto s = offroad::app::computeBenchmarkStats(samples);
    assert(s.frames == 100u);
    assert(approxEq(s.total_ms, 1040.0));
    assert(approxEq(s.avg_ms, 10.4));
    assert(approxEq(s.avg_fps, 1000.0 / 10.4));
    assert(approxEq(s.min_ms, 10.0));
    assert(approxEq(s.max_ms, 50.0));
    assert(approxEq(s.p50_ms, 10.0));
    assert(approxEq(s.p95_ms, 10.0));
    // Linear interpolation at idx = 0.99 * 99 = 98.01 -> 98->10.0, 99->50.0 -> 10.0 + 0.01*40 = 10.4
    assert(approxEq(s.p99_ms, 10.4));
    // Slowest 1% of 100 frames = 1 frame (50.0 ms) -> 20.0 FPS
    assert(approxEq(s.one_percent_low_fps, 20.0));

    // 200 frames: 198 at 5.0 ms, 2 slowest at 20.0 ms and 30.0 ms -> mean slowest 1% = 25.0 ms -> 40.0 FPS
    std::vector<double> samples200(198, 5.0);
    samples200.push_back(20.0);
    samples200.push_back(30.0);
    const auto s2 = offroad::app::computeBenchmarkStats(samples200);
    assert(s2.frames == 200u);
    assert(approxEq(s2.one_percent_low_fps, 40.0));
}

void testEightPhaseTimelineWarmupAndJson() {
    offroad::app::BenchmarkSceneGeometry scene{};
    scene.trees = {
        {  0.0f, 0.0f,   0.0f},
        { -7.0f, 0.0f,  -6.5f},
        { 14.0f, 0.0f,  -4.0f},
        { 16.5f, 0.0f,   7.5f},
        { -3.5f, 0.0f, -15.5f},
        { 11.0f, 0.0f, -18.0f},
        { 22.0f, 0.0f,  16.0f}
    };
    scene.obstacles = {
        {  6.0f, -15.0f, 2.5f}
    };
    scene.lagoon_enabled = true;
    scene.lagoon_center_x = -18.0f;
    scene.lagoon_center_z = 20.0f;
    scene.lagoon_radius_m = 18.0f;
    scene.lagoon_water_level_y = -0.25f;
    scene.sample_terrain_height = [](float, float) { return 0.25f; };

    offroad::app::BenchmarkMetadata meta{};
    meta.build_type = "Release";
    meta.gpu_name = "Test GPU";
    meta.width = 1280;
    meta.height = 720;
    meta.present_mode = "IMMEDIATE";
    meta.vehicle = "defender90";

    offroad::app::BenchmarkRunner runner;
    runner.initialize(scene, meta);
    runner.setGpuTimestampsSupported(true);

    // Verify dynamic target resolution picked two distinct real trees and lagoon bank outside basin
    const auto& rt = runner.resolvedTargets();
    const float treeDist = std::hypot(rt.tree1_pos[0] - rt.tree2_pos[0], rt.tree1_pos[2] - rt.tree2_pos[2]);
    assert(treeDist > 1.0f);
    const float lagoonEntryDist = std::hypot(
        rt.lagoon_entry_pos[0] - scene.lagoon_center_x,
        rt.lagoon_entry_pos[2] - scene.lagoon_center_z
    );
    assert(lagoonEntryDist > scene.lagoon_radius_m);

    std::vector<std::string> seenPhaseNames;
    std::uint32_t warmupCount = 0u;
    std::uint32_t measuredCount = 0u;
    std::uint32_t teleportCount = 0u;
    std::string lastPhase;

    while (!runner.isFinished()) {
        const auto act = runner.prepareCurrentFrame({0.0f, 0.5f, 0.0f}, {0.0f, 0.0f, -1.0f});
        if (lastPhase != act.phase_name) {
            seenPhaseNames.emplace_back(act.phase_name);
            lastPhase = act.phase_name;
        }
        if (act.repair_and_teleport) {
            // Teleport must only fire strictly on phase/sub-phase transition frames (lf == 0 or Phase 2 lf == 150)
            assert(act.phase_frame == 0u || (act.phase_index == 2u && act.phase_frame == 150u));
            ++teleportCount;
            // Verify Phase 2 spawn yaw points directly at Tree #1 / Tree #2 and avoids boulder
            if (act.phase_index == 2u) {
                const auto& targetTree = (act.phase_frame == 0u) ? rt.tree1_pos : rt.tree2_pos;
                const float dx = targetTree[0] - act.teleport_pos[0];
                const float dz = targetTree[2] - act.teleport_pos[2];
                const float dist = std::hypot(dx, dz);
                assert(dist > 4.0f);
                const float fwdX = -std::sin(act.teleport_yaw_rad);
                const float fwdZ = -std::cos(act.teleport_yaw_rad);
                const float aimDot = (fwdX * dx + fwdZ * dz) / dist;
                assert(aimDot > 0.99f);
                // Verify runway is clear of the static boulder at (6, -15)
                for (float t = 0.0f; t <= 1.0f; t += 0.1f) {
                    const float px = act.teleport_pos[0] + dx * t;
                    const float pz = act.teleport_pos[2] + dz * t;
                    const float bDist = std::hypot(px - 6.0f, pz - (-15.0f));
                    assert(bDist >= 4.0f);
                }
            }
        }
        if (act.use_custom_look_at) {
            const float groundY = scene.sample_terrain_height(act.cam_pos[0], act.cam_pos[2]);
            assert(act.cam_pos[1] >= groundY + 1.0f);
            assert(act.cam_pos[1] >= scene.lagoon_water_level_y + 1.0f);
        }
        if (act.is_measured) {
            ++measuredCount;
            // Distinct synthetic ms per measured phase (10.0 + phase_index)
            const double ph = static_cast<double>(act.phase_index);
            offroad::app::BenchmarkCpuSample cpu{};
            cpu.physics_ms = 1.0 + 0.1 * ph;
            cpu.world_sim_ms = 2.0 + 0.1 * ph;
            cpu.uploads_ms = 0.5;
            cpu.acquire_wait_ms = 0.25;
            cpu.record_ms = 0.75;
            cpu.submit_present_ms = 0.5;
            runner.recordFrameTimeMs(10.0 + ph, cpu);
            offroad::app::BenchmarkGpuSample gpu{};
            gpu.masks_and_transfers_ms = 0.4;
            gpu.shadow_ms = 1.2;
            gpu.env_cubemap_ms = 0.8;
            gpu.main_env_ms = 3.0 + 0.5 * ph;
            gpu.ssr_copy_ms = 0.3;
            gpu.vehicle_fx_ui_ms = 1.3;
            gpu.total_ms = gpu.masks_and_transfers_ms + gpu.shadow_ms + gpu.env_cubemap_ms +
                           gpu.main_env_ms + gpu.ssr_copy_ms + gpu.vehicle_fx_ui_ms;
            runner.recordGpuSampleForFrame(act.global_frame, gpu);
        } else {
            ++warmupCount;
            // Warmup gets huge synthetic spike (999 ms) which MUST be excluded from stats!
            offroad::app::BenchmarkCpuSample badCpu{999.0, 999.0, 999.0, 999.0, 999.0, 999.0};
            runner.recordFrameTimeMs(999.0, badCpu);
            offroad::app::BenchmarkGpuSample badGpu{999.0, 999.0, 999.0, 999.0, 999.0, 999.0, 999.0};
            runner.recordGpuSampleForFrame(act.global_frame, badGpu);
        }
    }

    assert(runner.currentFrame() == 2700u);
    assert(warmupCount == 60u);
    assert(measuredCount == 2640u);
    assert(teleportCount == 8u);
    assert(seenPhaseNames.size() == 9u);
    assert(seenPhaseNames[0] == "warmup");
    assert(seenPhaseNames[1] == "dry_drive_cameras");
    assert(seenPhaseNames[2] == "tree_impact_and_topple");
    assert(seenPhaseNames[3] == "lagoon_open_water");
    assert(seenPhaseNames[4] == "subzero_dry_frost");
    assert(seenPhaseNames[5] == "lagoon_bare_ice");
    assert(seenPhaseNames[6] == "blizzard_deep_snow");
    assert(seenPhaseNames[7] == "lagoon_ice_and_snow");
    assert(seenPhaseNames[8] == "frozen_world_overview");

    const auto overall = runner.computeOverallStats();
    assert(overall.frames == 2640u);
    assert(overall.max_ms < 20.0); // confirms 999 ms warmup spike was excluded!
    for (std::size_t i = 0; i < 8u; ++i) {
        const auto ps = runner.computePhaseStats(i);
        assert(approxEq(ps.avg_ms, 10.0 + static_cast<double>(i + 1u)));
    }

    // Validate JSON output structure and writeJsonReport()
    const std::string jsonStr = runner.toJsonString();
    const auto parsed = nlohmann::json::parse(jsonStr);
    assert(parsed.at("metadata").at("build_type") == "Release");
    assert(parsed.at("metadata").at("resolution") == "1280x720");
    assert(parsed.at("metadata").at("present_mode") == "IMMEDIATE");
    assert(parsed.at("metadata").at("warmup_frames") == 60);
    assert(parsed.at("metadata").at("measured_frames") == 2640);
    assert(parsed.at("overall").at("frames") == 2640);
    assert(parsed.at("phases").is_array());
    assert(parsed.at("phases").size() == 8u);
    assert(parsed.at("phases")[0].at("name") == "dry_drive_cameras");
    assert(parsed.at("phases")[7].at("name") == "frozen_world_overview");
    assert(parsed.at("metadata").at("gpu_timestamps_supported") == true);
    assert(parsed.at("overall").contains("cpu_breakdown_ms"));
    assert(parsed.at("overall").contains("gpu_breakdown_ms"));
    assert(parsed.at("overall").at("cpu_breakdown_ms").at("samples") == 2640);
    assert(parsed.at("overall").at("gpu_breakdown_ms").at("samples") == 2640);
    assert(approxEq(parsed.at("phases")[0].at("cpu_breakdown_ms").at("cpu_physics"), 1.1));
    assert(approxEq(parsed.at("phases")[0].at("gpu_breakdown_ms").at("gpu_main_env"), 3.5));

    const auto table = runner.formatSummaryTable();
    assert(table.find("OVERALL") != std::string::npos);
    assert(table.find("blizzard_deep_snow") != std::string::npos);
    assert(table.find("CPU Breakdown (avg ms)") != std::string::npos);
    assert(table.find("GPU Pass Breakdown (avg ms)") != std::string::npos);

    const std::filesystem::path tmpJson =
        std::filesystem::temp_directory_path() / "project_offroad_benchmark_runner_test.json";
    std::string writeErr;
    assert(runner.writeJsonReport(tmpJson, writeErr));
    assert(std::filesystem::exists(tmpJson));
    std::filesystem::remove(tmpJson);
}

} // namespace

int main() {
    testCliBenchmarkParsing();
    testPercentileAndOnePercentLowMath();
    testEightPhaseTimelineWarmupAndJson();
    std::cout << "App.BenchmarkRunner PASSED\n";
    return 0;
}
