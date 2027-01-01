#pragma once

#include "assets/AssetModel.hpp"
#include "world/TerrainData.hpp"
#include "world/WindSystem.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace offroad::world {

struct IceSlabMeshData {
    std::vector<offroad::assets::AssetVertex> vertices;
    std::vector<std::uint32_t> indices;
};

[[nodiscard]]
IceSlabMeshData buildProceduralIceSlabMesh();

struct LagoonIceConfig {
    std::uint32_t resolution = 128;
    float world_min_x = -50.0f;
    float world_min_z = -12.0f;
    float world_size_x = 64.0f;
    float world_size_z = 64.0f;
    float water_level_y = -0.25f;

    /// Stefan's law growth coefficient (m^2 / (degC * s)), calibrated so -20..-40 C
    /// reaches load-bearing thickness (>= 16 cm) in 4-6s while -2..-4 C stays fragile.
    float stefan_k_freeze = 1.1e-4f;
    float stefan_min_thickness_m = 0.035f;
    /// Delay before a fractured open-water wake cell begins refreezing.
    float fracture_refreeze_delay_sec = 3.5f;
    /// Linear melt rate above 0 C (m / (degC * s)).
    float melt_rate_per_deg_sec = 0.0025f;
    /// Equilibrium ice thickness per degree below 0 C (m / degC), capped at max_thickness_m.
    /// At 0.017 m/degC: -1.9 C -> 3.2 cm, -10 C -> 17.0 cm, -23 C -> 39.1 cm (~12.2 t), -30 C -> 51.0 cm (~20.8 t).
    float equilibrium_m_per_deg_c = 0.017f;
    float max_thickness_m = 0.90f;

    /// Gold's formula coefficient: capacity_kg = gold_coeff_a * (thickness_cm^2).
    /// At 8.0, 15 cm -> 1800 kg (breaks under 1900 kg), 16 cm -> 2048 kg (supports 1900 kg).
    float gold_coeff_a = 8.0f;
    float grounded_margin_m = 0.02f;
    float grounded_min_thickness_m = 0.04f;
    float max_delta_seconds = 0.10f;
};

struct IceSample {
    float thickness_m = 0.0f;
    float intact_mask = 0.0f;
    float water_depth_m = 0.0f;
    float capacity_kg = 0.0f;
    bool in_domain = false;
    bool grounded = false;

    [[nodiscard]]
    bool supportsLoadKg(float loadKg) const noexcept {
        return in_domain && intact_mask > 0.5f && (grounded || capacity_kg >= loadKg);
    }

    /// True only when the query point is inside an active water body (in domain,
    /// positive water depth over terrain bed) and at/below waterLevelY + surfaceMarginM.
    /// Prevents dry ditches below y = 0 or distant pond elevation from reporting water.
    [[nodiscard]]
    bool hasWaterAtPoint(float waterLevelY, float pointY, float surfaceMarginM = 0.08f) const noexcept {
        return in_domain && water_depth_m > 0.0f && pointY <= waterLevelY + surfaceMarginM;
    }
};

struct IceChunk {
    bool active = false;
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> vel{0.0f, 0.0f, 0.0f};
    std::array<float, 3> base_scale{0.28f, 0.06f, 0.24f};
    std::array<float, 3> rotation_rad{0.0f, 0.0f, 0.0f};
    std::array<float, 3> angular_vel_rad_s{0.0f, 0.0f, 0.0f};
    float age_sec = 0.0f;
    float max_lifetime_sec = 5.0f;
    float current_scale_factor = 1.0f;
    std::uint8_t mesh_variant = 0;
};

struct LagoonWaveImpulse {
    bool active = false;
    float pos_x = 0.0f;
    float pos_z = 0.0f;
    float spawn_time_sec = 0.0f;
    float amplitude_m = 0.030f;
    float speed_mps = 1.95f;
    float freq_rad_per_m = 3.2f;
};

struct WaveSurfaceSample {
    float height_offset_m = 0.0f;
    float grad_x = 0.0f;
    float grad_z = 0.0f;
};

enum class LagoonIceState {
    OpenWater,
    ThinIce,
    SafeIce,
    Breaking
};

struct LagoonIceDiagnostics {
    float max_thickness_m = 0.0f;
    float under_vehicle_thickness_m = 0.0f;
    float under_vehicle_capacity_kg = 0.0f;
    float ice_entrapment = 0.0f;
    LagoonIceState state = LagoonIceState::OpenWater;
};

class LagoonIceSystem {
public:
    static constexpr std::size_t kMaxChunks = 192;
    static constexpr std::size_t kMaxWaveImpulses = 24;

    LagoonIceSystem() noexcept;

    void configure(const WaterLagoonConfig& lagoon, const TerrainData* terrain = nullptr);
    void configure(const LagoonIceConfig& config, const TerrainData* terrain = nullptr);

    void reset() noexcept;
    void update(float airTemperatureC, float deltaSeconds) noexcept;
    void update(
        float airTemperatureC,
        float deltaSeconds,
        const WindState& wind,
        float waveTimeSec = -1.0f
    ) noexcept;

    void recordWaveImpulse(
        float worldX,
        float worldZ,
        float amplitudeM = 0.032f,
        float speedMps = 1.95f,
        float freqRadPerM = 3.2f
    ) noexcept;

    [[nodiscard]]
    WaveSurfaceSample sampleWaveSurface(
        float worldX,
        float worldZ,
        float timeSec,
        const WindState& wind
    ) const noexcept;

    /// Helper for tests and instant scene setup: sets all water cells to `min(thicknessM, water_depth)`.
    void setUniformThickness(float thicknessM) noexcept;

    [[nodiscard]]
    float targetThicknessForTemperature(float airTemperatureC) const noexcept;

    [[nodiscard]]
    IceSample sampleAt(float worldX, float worldZ) const noexcept;

    /// Fractures weak ice cells in a disc, spawning pushed/bobbing IceChunk slabs.
    /// Returns true if any intact ice cells were broken.
    bool fractureDisc(
        float worldX,
        float worldZ,
        float radiusM,
        float pushDirX,
        float pushDirZ,
        float vehicleSpeedMps,
        float loadMassKg
    ) noexcept;

    /// Extends refreeze delay in cells actively disturbed by a moving vehicle in open/broken water.
    void disturbWake(float worldX, float worldZ, float radiusM, float minDelaySec = 2.5f) noexcept;

    void notifyBreakingThisStep(bool breaking) noexcept;
    void updateDiagnostics(float vehicleX, float vehicleZ, float loadMassKg, float iceEntrapment = 0.0f) noexcept;

    [[nodiscard]] const LagoonIceConfig& config() const noexcept;
    [[nodiscard]] const LagoonIceDiagnostics& diagnostics() const noexcept;
    [[nodiscard]] const std::array<IceChunk, kMaxChunks>& chunks() const noexcept;
    [[nodiscard]] std::size_t activeChunkCount() const noexcept;
    [[nodiscard]] bool hasAnyIce() const noexcept { return has_any_ice_; }
    [[nodiscard]] bool hasFracturedOpenWater() const noexcept { return has_fractured_open_water_; }

    /// Packed R8G8_UNORM bytes (resolution * resolution * 2):
    /// R = normalized thickness [0..max_thickness_m], G = intact_mask [0..1].
    [[nodiscard]] const std::vector<std::uint8_t>& gpuBytes() const noexcept;
    [[nodiscard]] bool gpuDirty() const noexcept;
    void clearGpuDirty() noexcept;

private:
    void rebuildGpuBytes() const noexcept;
    float evalWaveHeightAt(float worldX, float worldZ, float timeSec, const WindState& wind) const noexcept;
    void spawnChunk(
        float worldX,
        float worldZ,
        float thicknessM,
        float pushDirX,
        float pushDirZ,
        float vehicleSpeedMps
    ) noexcept;

    LagoonIceConfig config_{};
    std::vector<float> thickness_m_;
    std::vector<float> intact_mask_;
    std::vector<float> refreeze_delay_sec_;
    std::vector<float> water_depth_m_;
    mutable std::vector<std::uint8_t> gpu_bytes_;
    mutable bool grid_dirty_ = false;
    bool gpu_dirty_ = true;

    std::array<IceChunk, kMaxChunks> chunks_{};
    std::size_t chunk_write_idx_ = 0;
    std::size_t active_chunk_count_ = 0;
    std::array<LagoonWaveImpulse, kMaxWaveImpulses> wave_impulses_{};
    std::size_t wave_write_idx_ = 0;
    float wave_clock_sec_ = 0.0f;
    std::uint32_t prng_state_ = 0x1CE51AB5u;

    LagoonIceDiagnostics diagnostics_{};
    bool has_any_ice_ = false;
    bool has_fractured_open_water_ = false;
    bool breaking_this_step_ = false;
    float break_indicator_timer_sec_ = 0.0f;
};

} // namespace offroad::world
