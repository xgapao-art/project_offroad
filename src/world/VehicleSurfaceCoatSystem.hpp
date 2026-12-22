#pragma once

#include "world/DirtClodSystem.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/TireMudSystem.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace offroad::world {

struct VehicleCoatWheelInput {
    bool has_contact = false;
    float angular_velocity_rad_s = 0.0f;
    float longitudinal_slip = 0.0f;
    float sand_factor = 0.0f;
    std::array<float, 3> contact_point_world{0.0f, 0.0f, 0.0f};
    float wheel_radius_m = 0.389f;
    float water_submersion = 0.0f;
    float water_world_pos_y = 0.0f;
};

struct VehicleCoatUpdateInput {
    float delta_seconds = 0.0f;
    bool paused = false;
    float air_temperature_c = 10.0f;
    float rain_wet_intensity = 0.0f;

    std::array<float, 3> bounds_min{-0.96f, -0.03f, -2.05f};
    std::array<float, 3> bounds_max{ 0.96f,  2.02f,  2.12f};
    std::array<float, 16> chassis_world{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    std::array<float, 16> chassis_inv_world{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    bool telemetry_valid = false;
    float chassis_speed_mps = 0.0f;
    bool reverse_lights_on = false;
    int current_gear = 0;
    bool is_tracked = false;

    bool water_interaction_valid = false;
    std::array<VehicleCoatWheelInput, 4> wheels{};

    bool lagoon_enabled = false;
    float water_level_y = 0.0f;
    float lagoon_min_x = 0.0f;
    float lagoon_size_x = 0.0f;
    float lagoon_min_z = 0.0f;
    float lagoon_size_z = 0.0f;
    float water_visual_time_sec = 0.0f;

    const TerrainData* terrain = nullptr;
    const SnowAccumulationSystem* snow_system = nullptr;
    const LagoonIceSystem* ice_system = nullptr;
    std::span<const MudClodParticle> mud_particles{};
    std::span<const DirtClodShatterEvent> dirt_clod_shatters{};
};

/// Pure-CPU 3D vehicle body wetness/mud voxel simulation and per-wheel mud/wetness/sand/snow coating state.
/// Packs RG8_UNORM upload bytes (R = wetness, G = mud) for external GPU upload without owning Vulkan handles.
class VehicleSurfaceCoatSystem {
public:
    static constexpr std::uint32_t kWidth = 12;
    static constexpr std::uint32_t kHeight = 40;
    static constexpr std::uint32_t kDepth = 24;
    static constexpr std::size_t kVoxelCount =
        static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight) * static_cast<std::size_t>(kDepth);

    VehicleSurfaceCoatSystem();

    /// Clears all body wetness/mud voxels and per-wheel coating state and marks GPU upload dirty.
    void reset() noexcept;

    /// Advances 3D body wetness/mud voxels and per-wheel mud/wetness/sand/snow coating.
    /// Returns true if uploadBytes() should be uploaded to the 3D GPU texture this frame.
    bool update(const VehicleCoatUpdateInput& input) noexcept;

    [[nodiscard]] bool gpuDirty() const noexcept { return gpu_dirty_; }
    void clearGpuDirty() noexcept { gpu_dirty_ = false; }

    [[nodiscard]] std::span<const std::uint8_t> uploadBytes() const noexcept { return upload_bytes_; }
    [[nodiscard]] std::span<const float> wetnessGrid() const noexcept { return wetness_grid_; }
    [[nodiscard]] std::span<const float> mudGrid() const noexcept { return mud_grid_; }

    [[nodiscard]] const std::array<float, 4>& wheelInnerMud() const noexcept { return wheel_inner_mud_; }
    [[nodiscard]] const std::array<float, 4>& wheelOuterMud() const noexcept { return wheel_outer_mud_; }
    [[nodiscard]] const std::array<float, 4>& wheelWetness() const noexcept { return wheel_wetness_; }
    [[nodiscard]] const std::array<float, 4>& wheelCleanInnerR() const noexcept { return wheel_clean_inner_r_; }
    [[nodiscard]] const std::array<float, 4>& wheelSandDust() const noexcept { return wheel_sand_dust_; }
    [[nodiscard]] const std::array<float, 4>& wheelSnowCoat() const noexcept { return wheel_snow_coat_; }

    [[nodiscard]] bool hasActiveWetness() const noexcept { return has_active_; }
    [[nodiscard]] bool hasActiveMud() const noexcept { return mud_has_active_; }
    [[nodiscard]] bool hasAnyWheelCoat() const noexcept;

private:
    std::vector<float> wetness_grid_;
    std::vector<float> mud_grid_;
    std::vector<std::uint8_t> upload_bytes_;
    std::array<float, 4> wheel_inner_mud_{};
    std::array<float, 4> wheel_outer_mud_{};
    std::array<float, 4> wheel_wetness_{};
    std::array<float, 4> wheel_clean_inner_r_{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> wheel_sand_dust_{};
    std::array<float, 4> wheel_snow_coat_{};
    bool has_active_ = false;
    bool mud_has_active_ = false;
    bool gpu_dirty_ = true;
};

} // namespace offroad::world
