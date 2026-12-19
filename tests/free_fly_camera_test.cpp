#include "renderer/FreeFlyCamera.hpp"
#include "renderer/StaticMeshMath.hpp"

#include <cmath>
#include <iostream>
#include <limits>

using namespace offroad::renderer;

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ":" << line << ": Check failed: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

bool approxEq(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void testInitialLookAtMatchesFixedCamera() {
    const std::array<float, 3> eye{-18.0f, 38.0f, 95.0f};
    const std::array<float, 3> target{12.0f, 1.5f, 0.0f};
    const std::array<float, 3> up{0.0f, 1.0f, 0.0f};

    const auto cam = FreeFlyCamera::fromLookAt(eye, target, up);
    const auto camView = cam.viewMatrix();
    const auto refView = lookAt(eye, target, up);

    for (std::size_t i = 0; i < 16; ++i) {
        CHECK(approxEq(camView[i], refView[i], 1e-4f));
    }
}

void testNormalizedDiagonalMovementAndBoost() {
    FreeFlyCameraConfig cfg;
    cfg.move_speed = 10.0f;
    cfg.boost_multiplier = 3.0f;
    cfg.max_delta_seconds = 0.5f;

    auto camStraight = FreeFlyCamera::fromLookAt({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, cfg);
    FreeFlyCameraInput forwardIn;
    forwardIn.move_forward = true;
    camStraight.update(forwardIn, 0.25f);
    CHECK(approxEq(camStraight.position()[2], -2.5f));

    auto camDiag = FreeFlyCamera::fromLookAt({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, cfg);
    FreeFlyCameraInput diagIn;
    diagIn.move_forward = true;
    diagIn.strafe_right = true;
    camDiag.update(diagIn, 0.25f);
    const float diagDist = std::sqrt(
        camDiag.position()[0] * camDiag.position()[0] +
        camDiag.position()[1] * camDiag.position()[1] +
        camDiag.position()[2] * camDiag.position()[2]
    );
    CHECK(approxEq(diagDist, 2.5f));

    // Speed boost multiplier
    auto camBoost = FreeFlyCamera::fromLookAt({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, cfg);
    FreeFlyCameraInput boostIn;
    boostIn.move_forward = true;
    boostIn.speed_boost = true;
    camBoost.update(boostIn, 0.25f);
    CHECK(approxEq(camBoost.position()[2], -7.5f));
}

void testMouseLookPitchClampAndDeltaSafety() {
    FreeFlyCameraConfig cfg;
    cfg.move_speed = 10.0f;
    cfg.look_sensitivity = 0.01f;
    cfg.max_delta_seconds = 0.1f;

    auto cam = FreeFlyCamera::fromLookAt({0.0f, 10.0f, 0.0f}, {0.0f, 10.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, cfg);

    // Extreme upward look clamps pitch without flipping
    FreeFlyCameraInput extremePitchUp;
    extremePitchUp.look_delta_y = -10000.0f;
    cam.update(extremePitchUp, 0.016f);
    CHECK(cam.pitch() <= 1.56f);
    CHECK(cam.forward()[1] > 0.99f);

    // Extreme downward look clamps pitch
    FreeFlyCameraInput extremePitchDown;
    extremePitchDown.look_delta_y = 20000.0f;
    cam.update(extremePitchDown, 0.016f);
    CHECK(cam.pitch() >= -1.56f);
    CHECK(cam.forward()[1] < -0.99f);

    // Zero, negative, NaN, and oversized deltaSeconds are handled safely
    const auto posBefore = cam.position();
    FreeFlyCameraInput moveIn;
    moveIn.move_forward = true;
    cam.update(moveIn, 0.0f);
    cam.update(moveIn, -1.0f);
    cam.update(moveIn, std::numeric_limits<float>::quiet_NaN());
    CHECK(approxEq(cam.position()[0], posBefore[0]));
    CHECK(approxEq(cam.position()[1], posBefore[1]));
    CHECK(approxEq(cam.position()[2], posBefore[2]));

    // Oversized dt is clamped to max_delta_seconds (0.1f -> 1.0 m)
    cam.update(moveIn, 10.0f);
    const float moved = std::sqrt(
        (cam.position()[0] - posBefore[0]) * (cam.position()[0] - posBefore[0]) +
        (cam.position()[1] - posBefore[1]) * (cam.position()[1] - posBefore[1]) +
        (cam.position()[2] - posBefore[2]) * (cam.position()[2] - posBefore[2])
    );
    CHECK(approxEq(moved, 1.0f));
}

void testSceneCameraControllerModesAndReset() {
    using namespace offroad::renderer;

    const auto initFreeFly = FreeFlyCamera::fromLookAt(
        {4.44f, 2.898f, 8.94f},
        {6.0f, 1.0f, 4.0f},
        {0.0f, 1.0f, 0.0f}
    );
    ThirdPersonCameraConfig tpCfg{};
    CHECK(approxEq(tpCfg.follow_distance, 9.5f));
    CHECK(approxEq(tpCfg.follow_height, 3.2f));
    CHECK(approxEq(tpCfg.target_height_offset, 1.1f));

    SceneCameraController ctrl(initFreeFly, tpCfg);
    CHECK(ctrl.mode() == CameraMode::FreeFly);

    const std::array<float, 3> vehPos{10.0f, 0.0f, -20.0f};
    const std::array<float, 3> vehFwd{0.0f, 0.0f, -1.0f};

    // 1st press: FreeFly -> FollowClose (starts from current FreeFly position, no teleport)
    ctrl.toggleMode();
    CHECK(ctrl.mode() == CameraMode::FollowClose);
    CHECK(approxEq(ctrl.position()[0], 4.44f, 1e-4f));
    CHECK(approxEq(ctrl.position()[1], 2.898f, 1e-4f));
    CHECK(approxEq(ctrl.position()[2], 8.94f, 1e-4f));

    // Update smoothly toward behind & above the vehicle (free-fly input ignored)
    FreeFlyCameraInput ignoredMove{};
    ignoredMove.move_forward = true;
    ignoredMove.speed_boost = true;
    for (int i = 0; i < 120; ++i) {
        ctrl.update(ignoredMove, vehPos, vehFwd, 1.0f / 60.0f);
    }
    CHECK(approxEq(ctrl.position()[0], 10.0f, 0.05f));
    CHECK(approxEq(ctrl.position()[1], 3.2f, 0.05f));
    CHECK(approxEq(ctrl.position()[2], -20.0f + 9.5f, 0.05f));
    CHECK(approxEq(ctrl.target()[1], 1.1f, 0.05f));
    CHECK(!ctrl.isReverseViewActive());

    // Reverse auto-flip hysteresis: brief rollback (< 0.20 s) must NOT flip
    CameraVehicleMotion briefRev{};
    briefRev.signed_forward_speed_mps = -0.8f;
    for (int i = 0; i < 6; ++i) {
        ctrl.update(ignoredMove, vehPos, vehFwd, 1.0f / 60.0f, briefRev);
    }
    CHECK(!ctrl.isReverseViewActive());

    // Sustained reverse speed (v_fwd < -0.5 m/s) swings camera to the front side looking backward
    for (int i = 0; i < 180; ++i) {
        ctrl.update(ignoredMove, vehPos, vehFwd, 1.0f / 60.0f, briefRev);
    }
    CHECK(ctrl.isReverseViewActive());
    CHECK(ctrl.position()[2] < vehPos[2] - 8.5f);

    // Shifting back to forward gear swings smoothly back behind the vehicle
    CameraVehicleMotion fwdMotion{};
    fwdMotion.forward_gear_active = true;
    fwdMotion.signed_forward_speed_mps = 1.5f;
    for (int i = 0; i < 180; ++i) {
        ctrl.update(ignoredMove, vehPos, vehFwd, 1.0f / 60.0f, fwdMotion);
    }
    CHECK(!ctrl.isReverseViewActive());
    CHECK(ctrl.position()[2] > vehPos[2] + 8.5f);

    // 2nd press: FollowFar
    ctrl.toggleMode();
    CHECK(ctrl.mode() == CameraMode::FollowFar);
    for (int i = 0; i < 120; ++i) {
        ctrl.update(ignoredMove, vehPos, vehFwd, 1.0f / 60.0f, fwdMotion);
    }
    CHECK(approxEq(ctrl.position()[2], vehPos[2] + tpCfg.follow_distance * tpCfg.far_distance_mult, 0.1f));
    CHECK(approxEq(ctrl.position()[1], tpCfg.follow_height * tpCfg.far_height_mult, 0.1f));

    // RMB drag zoom: up (dy < 0) zooms in, down (dy > 0) zooms out without switching mode
    FreeFlyCameraInput zoomIn{};
    zoomIn.zoom_delta_y = -150.0f;
    ctrl.update(zoomIn, vehPos, vehFwd, 1.0f / 60.0f, fwdMotion);
    CHECK(ctrl.mode() == CameraMode::FollowFar);
    CHECK(ctrl.zoomScale() < 0.7f);
    FreeFlyCameraInput zoomOut{};
    zoomOut.zoom_delta_y = 600.0f;
    ctrl.update(zoomOut, vehPos, vehFwd, 1.0f / 60.0f, fwdMotion);
    CHECK(ctrl.zoomScale() == tpCfg.max_zoom_scale);
    ctrl.reset();
    CHECK(approxEq(ctrl.zoomScale(), 1.0f, 1e-4f));

    // FreeFly RMB dolly: drag up moves forward along view direction, terrain clamp prevents going underground
    const auto ffStart = ctrl.position();
    FreeFlyCameraInput ffZoomIn{};
    ffZoomIn.zoom_delta_y = -100.0f;
    CameraVehicleMotion ffTerrain{};
    ffTerrain.sample_terrain_height = [](float, float, void*) { return 10.0f; };
    ctrl.update(ffZoomIn, vehPos, vehFwd, 1.0f / 60.0f, ffTerrain);
    CHECK(ctrl.mode() == CameraMode::FreeFly);
    CHECK(ctrl.position()[2] < ffStart[2]);
    CHECK(ctrl.position()[1] >= 10.0f + tpCfg.min_ground_clearance - 1e-3f);

    ctrl.setMode(CameraMode::FollowFar);

    // 3rd press: SideLeft (left flank of heading -Z is -X) + terrain height clamping
    ctrl.toggleMode();
    CHECK(ctrl.mode() == CameraMode::SideLeft);
    CameraVehicleMotion terrainMotion{};
    terrainMotion.sample_terrain_height = [](float, float, void*) { return 3.0f; };
    for (int i = 0; i < 120; ++i) {
        ctrl.update(ignoredMove, vehPos, vehFwd, 1.0f / 60.0f, terrainMotion);
    }
    CHECK(ctrl.position()[0] < vehPos[0] - tpCfg.side_distance * 0.9f);
    CHECK(ctrl.position()[1] >= 3.0f + tpCfg.min_ground_clearance - 1e-3f);

    // 4th press: TopDown (gimbal-lock-safe finite view matrix)
    ctrl.toggleMode();
    CHECK(ctrl.mode() == CameraMode::TopDown);
    for (int i = 0; i < 120; ++i) {
        ctrl.update(ignoredMove, vehPos, vehFwd, 1.0f / 60.0f);
    }
    CHECK(approxEq(ctrl.position()[0], vehPos[0], 0.1f));
    CHECK(approxEq(ctrl.position()[2], vehPos[2], 0.1f));
    CHECK(approxEq(ctrl.position()[1], tpCfg.top_down_height, 0.1f));
    const auto topView = ctrl.viewMatrix();
    for (float v : topView) {
        CHECK(std::isfinite(v));
    }

    // 5th press: back to FreeFly preserving current pose without jumping
    const auto topPos = ctrl.position();
    ctrl.toggleMode();
    CHECK(ctrl.mode() == CameraMode::FreeFly);
    CHECK(approxEq(ctrl.position()[0], topPos[0], 1e-4f));
    CHECK(approxEq(ctrl.position()[1], topPos[1], 1e-4f));
    CHECK(approxEq(ctrl.position()[2], topPos[2], 1e-4f));

    // Reset restores FreeFly mode and startup camera pose
    ctrl.toggleMode();
    CHECK(ctrl.mode() == CameraMode::FollowClose);
    ctrl.reset();
    CHECK(ctrl.mode() == CameraMode::FreeFly);
    CHECK(approxEq(ctrl.position()[0], 4.44f, 1e-4f));
    CHECK(approxEq(ctrl.position()[1], 2.898f, 1e-4f));
    CHECK(approxEq(ctrl.position()[2], 8.94f, 1e-4f));
}

} // namespace

int main() {
    testInitialLookAtMatchesFixedCamera();
    testNormalizedDiagonalMovementAndBoost();
    testMouseLookPitchClampAndDeltaSafety();
    testSceneCameraControllerModesAndReset();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All FreeFlyCamera tests passed.\n";
    return 0;
}
