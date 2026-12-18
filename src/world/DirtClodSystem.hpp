#pragma once

#include "assets/AssetModel.hpp"
#include "world/ExhaustSmokeSystem.hpp"
#include "world/SurfaceMaterial.hpp"
#include "world/TerrainData.hpp"
#include "world/WindSystem.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace offroad::world {

struct DirtClodConfig {
    std::uint32_t seed = 0x434C4F44u;
    std::size_t clod_count = 260;
    float min_radius_m = 0.08f;
    float max_radius_m = 0.25f;
    float water_clearance_m = 0.15f;
    float wheel_hit_radius_m = 0.42f;
    float gravity_mps2 = 9.81f;
    float air_drag_per_sec = 0.45f;
    float bounce_restitution = 0.25f;
    float min_fragment_lifetime_sec = 1.5f;
    float max_fragment_lifetime_sec = 3.0f;
    float fragment_shrink_sec = 0.45f;
    float max_delta_seconds = 0.10f;
    float placement_half_extent_m = 68.0f;
    float spawn_clearance_m = 2.5f;
};

struct DirtClodMeshData {
    std::vector<offroad::assets::AssetVertex> vertices;
    std::vector<std::uint32_t> indices;
};

struct DirtClod {
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> scale{0.12f, 0.10f, 0.12f};
    std::array<float, 3> rotation_rad{0.0f, 0.0f, 0.0f};
    std::array<float, 3> up_normal{0.0f, 1.0f, 0.0f};
    std::array<float, 3> color{0.18f, 0.13f, 0.09f};
    float radius_m = 0.12f;
    float roughness = 0.92f;
    std::uint8_t mesh_variant = 0;
    bool shattered = false;
};

struct DirtClodFragment {
    bool active = false;
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> vel{0.0f, 0.0f, 0.0f};
    std::array<float, 3> base_scale{0.03f, 0.03f, 0.03f};
    std::array<float, 3> rotation_rad{0.0f, 0.0f, 0.0f};
    std::array<float, 3> angular_vel_rad_s{0.0f, 0.0f, 0.0f};
    std::array<float, 3> color{0.18f, 0.13f, 0.09f};
    float roughness = 0.92f;
    float air_drag = 0.45f;
    float bounce = 0.25f;
    float age_sec = 0.0f;
    float max_lifetime_sec = 2.0f;
    float current_scale_factor = 1.0f;
    std::uint8_t mesh_variant = 0;
};

struct DirtClodWheelInput {
    bool has_contact = false;
    bool frozen_in_ice = false;
    std::array<float, 3> world_pos{0.0f, 0.0f, 0.0f};
    float angular_velocity_rad_s = 0.0f;
    float wheel_radius_m = 0.39f;
    std::array<float, 3> longitudinal_world{0.0f, 0.0f, -1.0f};
    std::array<float, 3> wheel_velocity_mps{0.0f, 0.0f, 0.0f};
    SurfaceMaterialSample surface{};
};

struct VehicleColliderOBB {
    bool valid = false;
    std::array<float, 3> center{0.0f, 0.0f, 0.0f};
    std::array<float, 3> axis_x{1.0f, 0.0f, 0.0f};
    std::array<float, 3> axis_y{0.0f, 1.0f, 0.0f};
    std::array<float, 3> axis_z{0.0f, 0.0f, 1.0f};
    std::array<float, 3> half_extents{0.935f, 0.85f, 2.02f};
    std::array<float, 3> linear_velocity{0.0f, 0.0f, 0.0f};
};

struct DirtClodBumperSprayInput {
    bool active = false;
    std::array<float, 3> world_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> eject_dir_xz{1.0f, 0.0f, 0.0f};
    float speed_mps = 0.0f;
    float pile_m3 = 0.0f;
    SurfaceMaterialSample surface{};
    float cutting_depth_m = 0.0f;
};

struct DirtClodUpdateInput {
    bool valid = true;
    bool paused = false;
    std::array<DirtClodWheelInput, 4> wheels{};
    std::array<DirtClodBumperSprayInput, 2> bumper_sprays{};
    const TerrainData* terrain = nullptr;
    VehicleColliderOBB vehicle_obb{};
    std::optional<WindState> wind{};
};

struct DirtClodShatterEvent {
    std::size_t wheel_index = 0;
    float clod_radius_m = 0.15f;
    std::array<float, 3> world_pos{0.0f, 0.0f, 0.0f};
};

/// Generates 4 distinct procedural faceted/lumpy dirt clod mesh variants.
[[nodiscard]]
std::array<DirtClodMeshData, 4> buildProceduralDirtClodMeshes(std::uint32_t seed = 0x434C4F44u);

/// Deterministic, allocation-free-during-update system of shatterable terrain dirt clods.
class DirtClodSystem {
public:
    static constexpr std::size_t kMeshVariantCount = 4;
    static constexpr std::size_t kMaxFragments = 512;
    static constexpr std::size_t kMaxSnowPlumes = 384;

    explicit DirtClodSystem(DirtClodConfig config = {}) noexcept;

    void populate(const TerrainData& terrain, std::array<float, 2> avoidSpawnXZ = {0.0f, 0.0f});
    void reset() noexcept;
    void update(const DirtClodUpdateInput& input, float deltaSeconds) noexcept;
    void emitTreeRootBurst(
        const std::array<float, 3>& basePos,
        const std::array<float, 3>& pushDirXZ,
        const std::array<float, 3>& crownPos,
        const SurfaceMaterialSample& groundSurface,
        float snowDepthMeters,
        float snowWetness
    ) noexcept;
    void emitTreeFractureSplinters(
        const std::array<float, 3>& cutWorldPos,
        const std::array<float, 3>& pushDirXZ,
        float impactSpeedMps,
        std::uint64_t seed,
        float snowDepthMeters,
        float snowWetness,
        const std::array<float, 3>* crownPos = nullptr
    ) noexcept;

    [[nodiscard]] const std::vector<DirtClod>& clods() const noexcept;
    [[nodiscard]] std::size_t intactClodCount() const noexcept;
    [[nodiscard]] const std::array<DirtClodFragment, kMaxFragments>& fragments() const noexcept;
    [[nodiscard]] std::size_t activeFragmentCount() const noexcept;
    [[nodiscard]] const std::array<SmokeParticle, kMaxSnowPlumes>& snowPlumes() const noexcept;
    [[nodiscard]] std::size_t activeSnowPlumeCount() const noexcept;
    [[nodiscard]] const std::vector<DirtClodShatterEvent>& lastShatterEvents() const noexcept;
    [[nodiscard]] const DirtClodConfig& config() const noexcept;

private:
    void shatterClod(
        DirtClod& clod,
        std::size_t wheelIndex,
        const DirtClodWheelInput& wheel
    ) noexcept;
    void emitSurfaceDebris(
        std::size_t wheelIndex,
        const DirtClodWheelInput& wheel,
        float dt
    ) noexcept;
    void emitBumperSnowSpray(
        std::size_t cornerIndex,
        const DirtClodBumperSprayInput& spray,
        const std::array<float, 3>& vehicleVelMps,
        float dt
    ) noexcept;
    void emitStagnationSnowPlume(
        const DirtClodUpdateInput& input,
        float dt
    ) noexcept;
    void spawnSnowPlumeParticle(
        const std::array<float, 3>& pos,
        const std::array<float, 3>& vel,
        float sizeStartM,
        float sizeEndM,
        float alpha,
        float lifetimeSec,
        float wetness
    ) noexcept;
    void spawnFragmentFromSurface(
        const std::array<float, 3>& originPos,
        float scatterRadius,
        const DirtClodWheelInput& wheel,
        float baseScaleMin,
        float baseScaleMax,
        const std::array<float, 3>* overrideBaseColor = nullptr,
        bool directionalTireEject = true,
        bool groundSaltationOnly = false
    ) noexcept;
    std::size_t acquireFragmentSlot() noexcept;
    std::size_t acquireSnowPlumeSlot() noexcept;

    DirtClodConfig config_{};
    std::vector<DirtClod> clods_;
    std::array<DirtClodFragment, kMaxFragments> fragments_{};
    std::array<SmokeParticle, kMaxSnowPlumes> snow_plumes_{};
    std::vector<DirtClodShatterEvent> last_shatter_events_;
    std::array<float, 4> wheel_emit_accum_{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_plume_accum_{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 2> bumper_emit_accum_{0.0f, 0.0f};
    std::array<float, 2> bumper_plume_accum_{0.0f, 0.0f};
    float stagnation_plume_accum_ = 0.0f;
    std::size_t active_fragment_count_ = 0;
    std::size_t active_snow_plume_count_ = 0;
    std::uint32_t prng_state_ = 0x434C4F44u;
};

} // namespace offroad::world
