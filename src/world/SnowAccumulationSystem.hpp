#pragma once

#include "world/LagoonIceSystem.hpp"
#include "world/TerrainData.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace offroad::world {

struct SnowAccumulationConfig {
    std::uint32_t resolution = 640;
    float world_min_x = -100.0f;
    float world_min_z = -100.0f;
    float world_size_x = 200.0f;
    float world_size_z = 200.0f;

    float max_depth_m = 2.00f;
    /// Maximum extra snow mound height represented by B=1.0 in snowMaskMap (m).
    float max_berm_m = 0.90f;
    /// Maximum angle-of-repose slope (dy / dx) for pushed snow berms (~38 deg -> ~0.78).
    float max_repose_slope = 0.78f;
    /// Snow depth accumulation speed at snowFallRate = 1.0 (m / s).
    float accumulate_rate_m_per_sec = 0.012f;
    /// Linear melt rate above 0 C (m / (degC * s)).
    float melt_rate_per_deg_sec = 0.0035f;
    /// Additional melt multiplier when raining above 0 C.
    float rain_melt_boost = 1.25f;
    float max_delta_seconds = 0.10f;
};

struct SnowVehicleFootprint {
    bool valid = false;
    std::array<float, 2> center_xz{0.0f, 0.0f};
    std::array<float, 2> forward_xz{0.0f, -1.0f};
    std::array<float, 2> right_xz{1.0f, 0.0f};
    float half_width_m = 0.935f;
    float half_length_m = 2.020f;
};

struct BumperPlowResult {
    float cleared_depth_m = 0.0f;
    float pushed_berm_m = 0.0f;
    float pile_volume_m3 = 0.0f;
    float cutting_depth_m = 0.0f;
    bool actively_plowing = false;
};

struct SnowSample {
    float global_depth_m = 0.0f;
    float effective_depth_m = 0.0f;
    float berm_height_m = 0.0f;
    float cleared_factor = 0.0f;
    float compacted_ratio = 0.0f;
    float shelter_factor = 0.0f;
    float wetness = 0.0f;
    bool on_ice = false;
    bool on_open_water = false;
};

enum class SnowSurfaceState {
    Clear,
    Dry,
    Wet,
    Melting
};

struct SnowDiagnostics {
    float snow_depth_m = 0.0f;
    float temp_cap_m = 0.0f;
    float accum_cap_m = 0.0f;
    float bumper_pile_m3 = 0.0f;
    float snow_wetness = 0.0f;
    float snow_under_vehicle_m = 0.0f;
    float under_wheel_compacted = 0.0f;
    std::uint32_t under_wheel_count = 0;
    bool actively_plowing = false;
    bool underbody_stuck = false;
    SnowSurfaceState state = SnowSurfaceState::Clear;
};

struct SnowDirtyRect {
    std::uint32_t x = 0;
    std::uint32_t z = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;

    [[nodiscard]] bool empty() const noexcept {
        return width == 0u || height == 0u;
    }
};

class SnowAccumulationSystem {
public:
    explicit SnowAccumulationSystem(SnowAccumulationConfig config = {}) noexcept;

    void configure(const TerrainData* terrain, const LagoonIceSystem* iceSystem = nullptr) noexcept;
    void setLagoonIceSystem(const LagoonIceSystem* iceSystem) noexcept;

    void reset() noexcept;

    /// Helper for instant test/scene setup: sets uniform depth and wetness across dry land/ice.
    void setUniformDepthForTest(float depthM, float wetness = 0.0f) noexcept;

    /// Advances global snow accumulation/melting and applies sheltered vehicle footprint shadow without full-grid scan.
    void update(
        float airTemperatureC,
        float snowFallRate,
        float rainFallRate,
        float deltaSeconds,
        const SnowVehicleFootprint* vehicleFootprint = nullptr
    ) noexcept;

    [[nodiscard]]
    SnowSample sampleAt(
        float worldX,
        float worldZ,
        const LagoonIceSystem* iceOverride = nullptr
    ) const noexcept;

    /// Permanently clears snow (and berms/compaction) inside a disc where ice fractured into open water.
    void clearSnowDisc(
        float worldX,
        float worldZ,
        float radiusM
    ) noexcept;

    /// Carves a tire rut and updates gpu_bytes_ and the dirty rect inline.
    void carveWheelRut(
        float worldX,
        float worldZ,
        float wheelRadiusM,
        float wheelWidthM,
        float loadKg
    ) noexcept;

    /// Interpolates carveWheelRut along a swept segment so fast wheel travel leaves continuous ruts.
    void carveWheelRutSegment(
        float startX,
        float startZ,
        float endX,
        float endZ,
        float wheelRadiusM,
        float wheelWidthM,
        float loadKg
    ) noexcept;

    /// Stamps an oriented snow footprint pad (matching walker foot dimensions) with optional
    /// subtle perimeter rim berm. Purely additive; leaves wheeled/tracked rut helpers untouched.
    /// Leading pass (isTrailingPass=false) caps <= 0.60; trailing pass over disturbed snow deepens <= 0.90.
    void stampSnowFootprint(
        float worldX,
        float worldZ,
        float fwdX,
        float fwdZ,
        float widthM,
        float lengthM,
        float compactionIntensity,
        float impactBoost = 0.0f,
        bool addRimBerm = true,
        bool isTrailingPass = false
    ) noexcept;

    /// Carves a continuous snow furrow along a moving leg segment (start -> end), scaled by
    /// depthFraction [0..1] (how deeply the leg cuts below the snow surface), with subtle side berms.
    /// Leading pass (isTrailingPass=false) caps <= 0.58; trailing pass over disturbed snow deepens <= 0.88.
    /// Does nothing if segment length < 0.005 m or snow <= 0.02 m.
    void carveSnowFurrowSegment(
        float startX,
        float startZ,
        float endX,
        float endZ,
        float widthM,
        float depthFraction,
        bool addSideBerms = true,
        bool isTrailingPass = false
    ) noexcept;

    /// Clears a bumper-width swath and pushes a snow berm ahead/to the sides when snow exceeds bumper bottom height.
    /// maxPassCutM limits how deep a single bumper sweep can cut below the top snow surface (default 0.30 m for wheeled vehicles).
    BumperPlowResult pushSnowBumper(
        float bumperWorldX,
        float bumperWorldZ,
        float travelDirX,
        float travelDirZ,
        float bumperHalfWidthM,
        float bumperBottomY,
        float travelSpeedMps,
        bool reverseMode,
        float dt,
        float maxPassCutM = 0.30f
    ) noexcept;

    /// Sweeps the rotating chassis footprint (front bow, rear stern, and outer corners) during
    /// pivots and tight turns, computing true corner velocities (v_chassis + omega x r) and
    /// building a smoothed perimeter snow berm outside the swept corner radius.
    BumperPlowResult sweepPivotHullSnow(
        float centerWorldX,
        float centerWorldZ,
        float fwdX,
        float fwdZ,
        float halfWidthM,
        float halfLengthM,
        float underbodyClearanceM,
        float chassisVelX,
        float chassisVelZ,
        float yawRateRadS,
        float dt
    ) noexcept;

    /// Compresses/flattens snow inside the moving chassis footprint down to at most
    /// underbodyClearanceM (with smooth lateral bevel near outer edges) so no tall
    /// center ridge protrudes above axles/hitch between the left/right tire ruts.
    void flattenUnderbodySnow(
        float centerWorldX,
        float centerWorldZ,
        float fwdX,
        float fwdZ,
        float halfWidthM,
        float halfLengthM,
        float underbodyClearanceM,
        bool flatBottomFullWidth = false
    ) noexcept;

    void resetPlowState() noexcept;

    void updateDiagnostics(
        const std::array<SnowSample, 4>& wheelSamples,
        const std::array<bool, 4>& wheelHasContact,
        float airTemperatureC,
        bool activelyPlowing = false,
        bool underbodyStuck = false,
        float activePileM3 = -1.0f
    ) noexcept;

    [[nodiscard]]
    static float computeSnowEquilibriumCapMeters(
        float airTempC,
        float snowfallIntensityNorm = 1.0f,
        float maxDepthM = 2.00f
    ) noexcept;

    [[nodiscard]] const SnowAccumulationConfig& config() const noexcept;
    [[nodiscard]] const SnowDiagnostics& diagnostics() const noexcept;
    [[nodiscard]] float depthMeters() const noexcept;
    [[nodiscard]] float tempCapMeters() const noexcept;
    [[nodiscard]] float equilibriumCapMeters() const noexcept;
    [[nodiscard]] float bumperPileCubicMeters() const noexcept;
    [[nodiscard]] float wetness() const noexcept;
    [[nodiscard]] float lastStepFreshSnowMeters() const noexcept;
    /// Actual positive net snow depth increase (dh >= 0) applied during the last update() step.
    /// Zero when depth_m_ is flat at equilibrium_cap_m_ or when snow == 0.0.
    [[nodiscard]] float lastStepAppliedSnowDeltaMeters() const noexcept;

    /// Packed R8G8B8A8_UNORM bytes (resolution * resolution * 4):
    /// R = cleared_factor [0..1], G = compacted_ratio [0..1],
    /// B = berm_height_norm [0..1], A = shelter_factor [0..1].
    [[nodiscard]] const std::vector<std::uint8_t>& gpuBytes() const noexcept;
    [[nodiscard]] bool gpuDirty() const noexcept;
    [[nodiscard]] SnowDirtyRect gpuDirtyRect() const noexcept;
    void copyGpuDirtyRectBytes(std::vector<std::uint8_t>& outScratch) const noexcept;
    void clearGpuDirty() noexcept;

private:
    void markDirtyCell(int gx, int gz) noexcept;
    void markActiveCell(int gx, int gz) noexcept;
    void updateCellBytes(std::size_t idx) noexcept;
    bool isOpenWaterCell(float worldX, float worldZ, const LagoonIceSystem* icePtr, bool& outOnIce) const noexcept;

    SnowAccumulationConfig config_{};
    const TerrainData* terrain_ = nullptr;
    const LagoonIceSystem* ice_system_ = nullptr;

    float depth_m_ = 0.0f;
    float temp_cap_m_ = 0.0f;
    float equilibrium_cap_m_ = 0.0f;
    float wetness_ = 0.0f;
    float bury_accum_m_ = 0.0f;
    float last_fresh_snow_m_ = 0.0f;
    float last_applied_snow_delta_m_ = 0.0f;
    float open_water_sync_accum_s_ = 0.0f;
    float front_pile_m3_ = 0.0f;
    float rear_pile_m3_ = 0.0f;
    bool has_last_front_plow_ = false;
    bool has_last_rear_plow_ = false;
    std::array<float, 2> last_front_plow_xz_{0.0f, 0.0f};
    std::array<float, 2> last_rear_plow_xz_{0.0f, 0.0f};
    bool last_plow_reverse_ = false;
    SnowDiagnostics diagnostics_{};

    std::vector<float> cleared_;
    std::vector<float> compaction_;
    std::vector<float> berm_;
    std::vector<float> shelter_;
    std::vector<float> cleared_relax_scratch_;
    std::vector<float> berm_relax_scratch_;
    std::vector<std::uint8_t> gpu_bytes_;

    int active_min_x_ = 0;
    int active_min_z_ = 0;
    int active_max_x_ = -1;
    int active_max_z_ = -1;

    int dirty_min_x_ = 0;
    int dirty_min_z_ = 0;
    int dirty_max_x_ = -1;
    int dirty_max_z_ = -1;
    bool gpu_dirty_ = true;
};

/// Stateful front-end snow wave progression across grille/bumper, hood/wings, and lower windshield.
struct VehicleFrontSnowState {
    float grille_snow_pack = 0.0f;
    float hood_snow_wave = 0.0f;
    float windshield_snow_dust = 0.0f;
};

/// Advances VehicleFrontSnowState deterministically from depth, plowing load, wetness, speed, and temperature.
void stepVehicleFrontSnow(
    VehicleFrontSnowState& state,
    float effectiveDepthAtFrontM,
    float bumperBottomYM,
    float wetness,
    float speedMps,
    bool forwardPlowing,
    float cuttingDepthM,
    float pileM3,
    float airTempC,
    float rainFallRate,
    float globalSnowDepthM,
    float dt
) noexcept;

} // namespace offroad::world
