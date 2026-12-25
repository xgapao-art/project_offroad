#pragma once

#include "world/ExhaustSmokeSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/WindSystem.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace offroad::world {

struct TireMudConfig {
    float min_rim_speed_mps = 0.8f;
    float idle_rate_per_sec = 4.0f;
    float max_rate_per_sec = 46.0f;
    float gravity_mps2 = 9.81f;
    float air_drag_per_sec = 0.55f;
    float min_lifetime_sec = 0.9f;
    float max_lifetime_sec = 1.9f;
    float settled_fade_sec = 0.35f;
    float restitution = 0.28f;
    float chassis_restitution = 0.25f;
    float max_delta_seconds = 0.10f;
    /// Local offset of body shell OBB center relative to chassis root (raises OBB above axles).
    std::array<float, 3> chassis_obb_offset_local{0.0f, 0.36f, 0.0f};
    std::array<float, 3> chassis_half_extents{0.92f, 0.42f, 2.05f};
};

struct TireMudWheelInput {
    bool has_contact = false;
    bool submerged_in_water = false;
    float radius_m = 0.389f;
    float width_m = 0.275f;
    float angular_velocity_rad_s = 0.0f;
    float longitudinal_slip = 0.0f;
    float sand_factor = 0.0f;
    float dig_intensity = 0.0f;
    std::array<float, 3> contact_point_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> contact_normal_world{0.0f, 1.0f, 0.0f};
    std::array<float, 3> contact_longitudinal_world{0.0f, 0.0f, -1.0f};
    std::array<float, 3> contact_lateral_world{1.0f, 0.0f, 0.0f};
    std::array<float, 3> wheel_world_velocity_mps{0.0f, 0.0f, 0.0f};
};

struct TireMudInput {
    bool valid = true;
    bool paused = false;
    /// Column-major 4x4 chassis world transform.
    std::array<float, 16> chassis_world_matrix{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    std::array<TireMudWheelInput, 4> wheels{};
    const TerrainData* terrain = nullptr;
    std::optional<WindState> wind;
};

struct MudClodParticle {
    bool active = false;
    bool settled = false;
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> vel{0.0f, 0.0f, 0.0f};
    float age_sec = 0.0f;
    float max_lifetime_sec = 1.4f;
    float settled_age_sec = 0.0f;
    float size_m = 0.035f;
    float rotation_rad = 0.0f;
    float angular_vel_rad_s = 0.0f;
    float shade = 0.5f;
    float seed = 0.0f;
    float sand_factor = 0.0f;
};

/// Deterministic, allocation-free CPU mud & dirt clod ballistic particle simulator.
class TireMudSystem {
public:
    static constexpr std::size_t kMaxParticles = 512;
    static constexpr std::size_t kMaxDustClouds = 256;

    explicit TireMudSystem(TireMudConfig config = {}) noexcept;

    void reset() noexcept;
    void update(const TireMudInput& input, float deltaSeconds) noexcept;

    /// Additive discrete burst emitter for bipedal/quadruped footstep events (leaves update() untouched).
    void spawnFootBurst(
        const std::array<float, 3>& posWorld,
        const std::array<float, 2>& forwardXZ,
        float sandFactor,
        float intensity,
        int clodCount,
        int dustCount,
        bool isRadialPuff
    ) noexcept;

    [[nodiscard]] std::size_t activeCount() const noexcept;
    [[nodiscard]] const std::array<MudClodParticle, kMaxParticles>& particles() const noexcept;
    [[nodiscard]] const std::array<SmokeParticle, kMaxDustClouds>& dustClouds() const noexcept;
    [[nodiscard]] std::size_t activeDustCloudCount() const noexcept;
    [[nodiscard]] std::uint64_t totalEmittedCount() const noexcept;
    [[nodiscard]] const TireMudConfig& config() const noexcept;

private:
    struct ChassisOBB {
        std::array<float, 3> center{0.0f, 0.0f, 0.0f};
        std::array<float, 3> axis_x{1.0f, 0.0f, 0.0f};
        std::array<float, 3> axis_y{0.0f, 1.0f, 0.0f};
        std::array<float, 3> axis_z{0.0f, 0.0f, 1.0f};
        std::array<float, 3> half_extents{0.92f, 0.42f, 2.05f};
    };

    void emitClod(const TireMudWheelInput& wheel, const ChassisOBB& obb, float rimSpeed, float intensity) noexcept;
    void emitSandDustCloud(const TireMudWheelInput& wheel, float rimSpeed, float slip) noexcept;
    void resolveChassisCollision(MudClodParticle& p, const ChassisOBB& obb) const noexcept;
    std::size_t acquireSlot() noexcept;
    std::size_t acquireDustSlot() noexcept;

    TireMudConfig config_{};
    std::array<MudClodParticle, kMaxParticles> particles_{};
    std::array<SmokeParticle, kMaxDustClouds> dust_clouds_{};
    std::array<float, 4> wheel_emit_accum_{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> dust_emit_accum_{0.0f, 0.0f, 0.0f, 0.0f};
    std::size_t active_count_ = 0;
    std::size_t active_dust_count_ = 0;
    std::uint64_t total_emitted_count_ = 0;
    std::uint32_t prng_state_ = 0x243F6A88u;
};

} // namespace offroad::world
