#include "vehicle/VehicleSpec.hpp"
#include "assets/GlbLoader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <string>

namespace offroad::vehicle {

VehicleSpec defender90Spec() noexcept {
    return VehicleSpec{};
}

VehicleSpec kirovetsK700Spec() noexcept {
    VehicleSpec spec{};
    spec.kind = VehicleKind::KirovetsK700;
    spec.id = "k700";
    spec.display_name = "Kirovets K-700";
    spec.asset_relative_path = "assets/vehicles/kirovets_k700.glb";

    spec.mass_kg = 12000.0f;
    spec.chassis_half_extents = {1.240f, 1.430f, 3.615f};
    spec.chassis_center_offset_y = 1.870f;
    spec.com_offset_y = 1.050f;
    spec.underbody_clearance_m = 0.440f;
    spec.front_bumper_bottom_y = 0.440f;
    spec.rear_bumper_bottom_y = 0.440f;
    spec.front_bumper_half_width_m = 0.790f;
    spec.rear_bumper_half_width_m = 1.240f;
    spec.front_bumper_z_offset_m = 3.700f;
    spec.rear_bumper_z_offset_m = 3.530f;

    spec.snow_footprint_half_x_m = 1.265f;
    spec.snow_footprint_half_z_m = 3.620f;

    spec.wheel_radius_m = 0.800f;
    spec.wheel_width_m = 0.580f;
    spec.suspension_min_length_m = 0.18f;
    spec.suspension_max_length_m = 0.64f;
    spec.suspension_equilibrium_sag_m = 0.39f;
    spec.spring_frequency_hz = 1.00f;
    spec.spring_damping_ratio = 0.90f;
    spec.max_steer_angle_deg = 28.0f;
    spec.max_brake_torque_nm = 9000.0f;
    spec.max_hand_brake_torque_nm = 14000.0f;
    spec.wheel_inertia = 18.0f;
    spec.front_anti_roll_bar_stiffness_nm = 6000.0f;
    spec.rear_anti_roll_bar_stiffness_nm = 5000.0f;

    // YaMZ-238NB V8 turbo diesel: 1150 Nm peak @ ~1235 RPM, idle 650 RPM, max 1950 RPM
    // 2.40x planetary hub + axle final-drive reduction for 12,000 kg / 0.80 m tire rim pull
    spec.engine_max_torque_nm = 1150.0f;
    spec.engine_min_rpm = 650.0f;
    spec.engine_max_rpm = 1950.0f;
    spec.shift_up_rpm = 1650.0f;
    spec.shift_down_rpm = 900.0f;
    spec.base_first_gear_ratio = 9.00f;
    spec.base_reverse_gear_ratio = -8.20f;
    spec.final_drive_ratio = 2.40f;
    spec.forward_gear_ratios = {9.00f, 6.00f, 4.00f, 2.70f, 1.85f};

    spec.exhaust_local_pos = {0.520f, 3.070f, -1.350f};
    spec.exhaust_local_dir = {0.0f, 1.0f, 0.0f};

    spec.camera_follow_distance = 13.5f;
    spec.camera_follow_height = 4.5f;
    spec.camera_target_height_offset = 1.6f;

    spec.is_articulated = true;
    spec.max_articulation_steer_deg = 35.0f;
    spec.max_articulation_roll_deg = 16.0f;
    spec.hinge_y_m = 0.80f;
    return spec;
}

VehicleSpec vehicleSpecForKind(VehicleKind kind) noexcept {
    switch (kind) {
    case VehicleKind::KirovetsK700:
        return kirovetsK700Spec();
    case VehicleKind::Defender90:
    default:
        return defender90Spec();
    }
}

std::optional<VehicleKind> parseVehicleKind(std::string_view text) noexcept {
    std::string lower;
    lower.reserve(text.size());
    for (char ch : text) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "defender" || lower == "defender90" || lower == "defender_90") {
        return VehicleKind::Defender90;
    }
    if (lower == "k700" || lower == "kirovets" || lower == "kirovets_k700" || lower == "k-700") {
        return VehicleKind::KirovetsK700;
    }
    return std::nullopt;
}

offroad::physics::VehicleSuspensionConfig buildVehicleSuspensionConfig(
    const VehicleSpec& spec,
    const offroad::assets::Asset& asset,
    const std::array<float, 3>& initialPosition
) {
    offroad::physics::VehicleSuspensionConfig cfg{};
    cfg.chassis.mass_kg = spec.mass_kg;
    cfg.chassis.half_extents = spec.chassis_half_extents;
    cfg.chassis.center_offset_y = spec.chassis_center_offset_y;
    cfg.chassis.com_offset_y = spec.com_offset_y;
    cfg.chassis.initial_position = initialPosition;
    cfg.chassis.front_bumper_bottom_y = spec.front_bumper_bottom_y;
    cfg.chassis.rear_bumper_bottom_y = spec.rear_bumper_bottom_y;
    cfg.chassis.underbody_clearance_m = spec.underbody_clearance_m;
    cfg.chassis.bumper_half_width_m = spec.front_bumper_half_width_m;
    cfg.chassis.rear_bumper_half_width_m = spec.rear_bumper_half_width_m;
    cfg.chassis.front_bumper_z_offset_m = spec.front_bumper_z_offset_m;
    cfg.chassis.rear_bumper_z_offset_m = spec.rear_bumper_z_offset_m;
    cfg.chassis.colliders = offroad::assets::extractAssetColliders(asset);

    cfg.front_anti_roll_bar_stiffness_nm = spec.front_anti_roll_bar_stiffness_nm;
    cfg.rear_anti_roll_bar_stiffness_nm = spec.rear_anti_roll_bar_stiffness_nm;
    cfg.engine_max_torque_nm = spec.engine_max_torque_nm;
    cfg.engine_min_rpm = spec.engine_min_rpm;
    cfg.engine_max_rpm = spec.engine_max_rpm;
    cfg.shift_up_rpm = spec.shift_up_rpm;
    cfg.shift_down_rpm = spec.shift_down_rpm;
    cfg.base_first_gear_ratio = spec.base_first_gear_ratio * spec.final_drive_ratio;
    cfg.base_reverse_gear_ratio = spec.base_reverse_gear_ratio * spec.final_drive_ratio;
    for (std::size_t gi = 0; gi < cfg.forward_gear_ratios.size(); ++gi) {
        cfg.forward_gear_ratios[gi] = spec.forward_gear_ratios[gi] * spec.final_drive_ratio;
    }
    cfg.wheel_inertia = spec.wheel_inertia;
    cfg.tread_profile_id = static_cast<std::uint8_t>(spec.kind);
    cfg.is_articulated = spec.is_articulated;
    cfg.max_articulation_steer_deg = spec.max_articulation_steer_deg;
    cfg.max_articulation_roll_deg = spec.max_articulation_roll_deg;
    cfg.hinge_y_m = spec.hinge_y_m;

    static constexpr std::array<const char*, 4> kWheelNames{
        "Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"
    };
    for (std::size_t w = 0; w < 4; ++w) {
        auto& wc = cfg.wheels[w];
        wc.radius = spec.wheel_radius_m;
        wc.width = spec.wheel_width_m;
        wc.suspension_min_length = spec.suspension_min_length_m;
        wc.suspension_max_length = spec.suspension_max_length_m;
        wc.spring_frequency_hz = spec.spring_frequency_hz;
        wc.spring_damping_ratio = spec.spring_damping_ratio;
        wc.max_steer_angle_deg = (!spec.is_articulated && w < 2) ? spec.max_steer_angle_deg : 0.0f;
        wc.max_brake_torque_nm = spec.max_brake_torque_nm;
        wc.max_hand_brake_torque_nm = (w >= 2) ? spec.max_hand_brake_torque_nm : 0.0f;

        for (const auto& node : asset.nodes) {
            if (node.name == kWheelNames[w]) {
                const auto localMat = offroad::assets::toLocalMatrix(node.transform);
                wc.attachment_position = {
                    localMat[12],
                    localMat[13] + spec.suspension_equilibrium_sag_m,
                    localMat[14]
                };
                break;
            }
        }
    }
    return cfg;
}

} // namespace offroad::vehicle
