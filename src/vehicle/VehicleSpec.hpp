#pragma once

#include "assets/AssetModel.hpp"
#include "physics/PhysicsWorld.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace offroad::vehicle {

enum class VehicleKind : std::uint8_t {
    Defender90 = 0,
    KirovetsK700 = 1,
    MtLb = 2,
    QuadWalker = 3
};

struct VehicleSpec {
    VehicleKind kind = VehicleKind::Defender90;
    const char* id = "defender90";
    const char* display_name = "Defender 90";
    const char* asset_relative_path = "assets/vehicles/defender90_prototype01.glb";

    float mass_kg = 1900.0f;
    std::array<float, 3> chassis_half_extents{0.935f, 0.850f, 2.020f};
    float chassis_center_offset_y = 1.150f;
    float com_offset_y = 0.750f;
    float underbody_clearance_m = 0.280f;
    float front_bumper_bottom_y = 0.360f;
    float rear_bumper_bottom_y = 0.320f;
    float front_bumper_half_width_m = 0.875f;
    float rear_bumper_half_width_m = 0.875f;
    float front_bumper_z_offset_m = 1.970f;
    float rear_bumper_z_offset_m = 1.980f;

    float snow_footprint_half_x_m = 0.935f;
    float snow_footprint_half_z_m = 2.020f;

    float wheel_radius_m = 0.389f;
    float wheel_width_m = 0.260f;
    float suspension_min_length_m = 0.12f;
    float suspension_max_length_m = 0.45f;
    float suspension_equilibrium_sag_m = 0.29f;
    float spring_frequency_hz = 1.50f;
    float spring_damping_ratio = 0.78f;
    float max_steer_angle_deg = 30.0f;
    float max_brake_torque_nm = 1800.0f;
    float max_hand_brake_torque_nm = 3500.0f;
    float wheel_inertia = 2.5f;
    float front_anti_roll_bar_stiffness_nm = 3200.0f;
    float rear_anti_roll_bar_stiffness_nm = 2600.0f;

    float engine_max_torque_nm = 360.0f;
    float engine_min_rpm = 900.0f;
    float engine_max_rpm = 4500.0f;
    float shift_up_rpm = 3400.0f;
    float shift_down_rpm = 1400.0f;
    float base_first_gear_ratio = 3.50f;
    float base_reverse_gear_ratio = -3.60f;
    float final_drive_ratio = 1.0f;
    std::array<float, 5> forward_gear_ratios{3.50f, 2.20f, 1.45f, 1.00f, 0.78f};

    std::array<float, 3> exhaust_local_pos{-0.62f, 0.31f, 1.96f};
    std::array<float, 3> exhaust_local_dir{-0.12f, -0.18f, 0.976f};

    float camera_follow_distance = 9.5f;
    float camera_follow_height = 3.2f;
    float camera_target_height_offset = 1.1f;

    bool is_articulated = false;
    float max_articulation_steer_deg = 35.0f;
    float max_articulation_roll_deg = 16.0f;
    float hinge_y_m = 0.80f;

    bool is_tracked = false;
    float track_gauge_half_x_m = 1.25f;
    float track_width_m = 0.35f;
    float track_contact_length_m = 3.70f;
    float track_uv_repeats_per_m = 2.29545f; // 28 / 12.198 m
    float track_sprocket_radius_m = 0.275f;
    float track_idler_radius_m = 0.255f;

    bool is_walker = false;
};

[[nodiscard]] VehicleSpec defender90Spec() noexcept;
[[nodiscard]] VehicleSpec kirovetsK700Spec() noexcept;
[[nodiscard]] VehicleSpec mtLbSpec() noexcept;
[[nodiscard]] VehicleSpec quadWalkerSpec() noexcept;
[[nodiscard]] VehicleSpec vehicleSpecForKind(VehicleKind kind) noexcept;
[[nodiscard]] std::optional<VehicleKind> parseVehicleKind(std::string_view text) noexcept;

/// Builds a PhysicsWorld VehicleSuspensionConfig from a VehicleSpec and its loaded GLB asset
/// (extracting COL_* colliders and Wheel_FL/FR/RL/RR attachment positions).
[[nodiscard]] offroad::physics::VehicleSuspensionConfig buildVehicleSuspensionConfig(
    const VehicleSpec& spec,
    const offroad::assets::Asset& asset,
    const std::array<float, 3>& initialPosition
);

} // namespace offroad::vehicle
