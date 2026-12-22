#include "app/HudController.hpp"

#include <chrono>
#include <iostream>
#include <string_view>

namespace {

using offroad::app::BenchmarkFrameAction;
using offroad::app::HudBenchmarkUpdateInput;
using offroad::app::HudController;
using offroad::app::HudNormalUpdateInput;

int gFailures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++gFailures;
    }
}

HudNormalUpdateInput makeNormalInput(std::chrono::steady_clock::time_point t) {
    HudNormalUpdateInput in{};
    in.gpu_name = "TestGPU";
    in.has_fps_sample = true;
    in.fps_value = 60;
    in.is_paused = false;
    in.placement_mode_active = false;
    in.camera_mode = offroad::renderer::CameraMode::FollowClose;
    in.camera_mode_label = "FOLLOW CLOSE";
    in.viewport_width = 1600;
    in.viewport_height = 900;
    in.now = t;
    in.has_physics_world = true;
    in.wind_state.air_temperature_c = 10.0f;
    return in;
}

} // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Normal HUD vs. diagnostics visibility toggle & revision stability
    {
        HudController hud(true);
        check(hud.showDiagnostics(), "default diagnostics enabled");

        offroad::physics::VehicleTelemetry telem{};
        telem.valid = true;
        telem.current_gear = 2;
        telem.chassis_speed_mps = 10.0f;
        offroad::physics::DrivetrainState dt{};
        offroad::physics::VehicleDamageState dmg{};

        auto in = makeNormalInput(t0);
        in.telemetry = &telem;
        in.drivetrain = &dt;
        in.damage = &dmg;

        const std::uint64_t rev0 = hud.revision();
        check(hud.updateNormal(in, true), "initial forced normal HUD rebuild succeeds");
        const std::uint64_t rev1 = hud.revision();
        check(rev1 == rev0 + 1u, "revision increments on rebuild");
        check(hud.vertexCount() > 0u, "normal HUD emits vertices");
        check(hud.lastRenderedText().find("DIAGNOSTICS (F3)") != std::string_view::npos,
              "diagnostics text present when showDiagnostics is true");
        check(hud.lastRenderedText().find("FPS: 60") != std::string_view::npos,
              "FPS header present in normal HUD");

        // Identical input within refresh interval does NOT rebuild or bump revision
        in.now = t0 + std::chrono::milliseconds(10);
        check(!hud.updateNormal(in), "identical normal HUD input within interval skips rebuild");
        check(hud.revision() == rev1, "revision unchanged when HUD content unchanged");

        // Toggle diagnostics off -> rebuilds, removes DIAGNOSTICS block, bumps revision
        hud.toggleDiagnostics();
        check(!hud.showDiagnostics(), "toggleDiagnostics disables diagnostics");
        in.now = t0 + std::chrono::milliseconds(20);
        check(hud.updateNormal(in), "visibility toggle triggers rebuild");
        const std::uint64_t rev2 = hud.revision();
        check(rev2 == rev1 + 1u, "revision increments on visibility toggle");
        check(hud.lastRenderedText().find("DIAGNOSTICS (F3)") == std::string_view::npos,
              "diagnostics block omitted when hidden");

        // Still identical with diagnostics hidden even after 500ms -> no rebuild!
        in.now = t0 + std::chrono::milliseconds(500);
        check(!hud.updateNormal(in), "no periodic rebuild when diagnostics hidden and HUD unchanged");
        check(hud.revision() == rev2, "revision stays unchanged with diagnostics hidden");

        // Changing FPS triggers rebuild
        in.fps_value = 75;
        check(hud.updateNormal(in), "FPS change triggers rebuild");
        check(hud.revision() == rev2 + 1u, "revision increments on FPS change");
        check(hud.lastRenderedText().find("FPS: 75") != std::string_view::npos,
              "updated FPS rendered");

        // Reset restores default diagnostics visibility
        hud.resetDiagnosticsToDefault();
        check(hud.showDiagnostics(), "resetDiagnosticsToDefault restores true");
    }

    // 2. Minimal benchmark HUD mode
    {
        HudController hud(false);
        check(!hud.showDiagnostics(), "benchmark HudController defaults diagnostics off");

        HudBenchmarkUpdateInput benchIn{};
        benchIn.action = nullptr;
        benchIn.has_fps_sample = false;
        benchIn.fps_value = 0;
        benchIn.viewport_width = 1920;
        benchIn.viewport_height = 1080;
        benchIn.now = t0;

        check(hud.updateBenchmark(benchIn, true), "benchmark init HUD builds");
        const std::uint64_t revInit = hud.revision();
        check(hud.vertexCount() > 0u, "benchmark HUD emits vertices");
        check(hud.lastRenderedText().find("BENCHMARK [INIT]") != std::string_view::npos,
              "init benchmark banner formatted");
        check(hud.lastRenderedText().find("DIAGNOSTICS") == std::string_view::npos,
              "benchmark HUD omits heavy diagnostic block");

        // Same benchmark state within 125ms skips rebuild
        benchIn.now = t0 + std::chrono::milliseconds(20);
        check(!hud.updateBenchmark(benchIn), "unchanged benchmark HUD within interval skips rebuild");
        check(hud.revision() == revInit, "benchmark revision unchanged on skip");

        // Advancing to a measured phase triggers rebuild and bumps revision
        BenchmarkFrameAction action{};
        action.is_measured = true;
        action.phase_index = 2;
        action.phase_name = "tree_impact_and_topple";
        action.global_frame = offroad::app::BenchmarkRunner::kWarmupFrames + 10u;
        benchIn.action = &action;
        benchIn.has_fps_sample = true;
        benchIn.fps_value = 120;
        benchIn.now = t0 + std::chrono::milliseconds(30);
        check(hud.updateBenchmark(benchIn), "phase transition triggers benchmark HUD rebuild");
        check(hud.revision() == revInit + 1u, "benchmark revision increments on phase change");
        check(hud.lastRenderedText().find("tree_impact_and_topple") != std::string_view::npos,
              "benchmark phase name appears in minimal HUD");
        check(hud.lastRenderedText().find("120 FPS") != std::string_view::npos,
              "benchmark FPS appears in minimal HUD");
    }

    if (gFailures == 0) {
        std::cout << "ALL HUD CONTROLLER TESTS PASSED\n";
        return 0;
    }
    std::cerr << gFailures << " HUD CONTROLLER TEST(S) FAILED\n";
    return 1;
}
