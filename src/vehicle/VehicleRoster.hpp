#pragma once

#include "assets/AssetModel.hpp"
#include "physics/PhysicsWorld.hpp"
#include "vehicle/VehicleHierarchy.hpp"
#include "vehicle/VehicleSpec.hpp"
#include "vehicle/WheelTreadBaker.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string_view>

namespace offroad::vehicle {

/// Pure-CPU per-vehicle catalog entry holding spec, hierarchy, node indices,
/// derived body/wheel bounds, physics config, and baked tread metadata (no Vulkan handles).
struct VehicleRosterEntry {
    VehicleSpec spec{};
    std::optional<VehicleHierarchy> hierarchy;
    std::array<std::optional<std::size_t>, 4> wheel_node_indices{};
    std::optional<std::size_t> rear_frame_node_index{};
    std::optional<std::size_t> track_left_node{};
    std::optional<std::size_t> track_right_node{};
    std::array<std::optional<std::size_t>, 2> sprocket_nodes{};
    std::array<std::array<float, 3>, 2> sprocket_local_pos{};
    std::array<std::optional<std::size_t>, 2> idler_nodes{};
    std::array<std::array<float, 3>, 2> idler_local_pos{};
    std::array<std::optional<std::size_t>, 12> track_road_wheel_nodes{};
    std::array<std::array<float, 3>, 12> track_road_wheel_local_pos{};
    // For QuadWalker: [leg: fl,fr,rl,rr][segment: hip,upper,lower,foot].
    std::array<std::array<std::optional<std::size_t>, 4>, 4> walker_leg_nodes{};
    std::array<std::array<float, 3>, 4> wheel_local_bbox_centers{};
    std::array<float, 4> wheel_radii{0.389f, 0.389f, 0.389f, 0.389f};
    std::array<float, 4> wheel_widths{0.260f, 0.260f, 0.260f, 0.260f};
    offroad::physics::VehicleSuspensionConfig phys_config{};
    std::array<float, 3> wetness_min{-0.96f, -0.03f, -2.05f};
    std::array<float, 3> wetness_max{ 0.96f,  2.02f,  2.12f};
    std::array<float, 3> collider_center_local{0.0f, 1.15f, 0.0f};
    std::array<float, 3> collider_half_extents{0.935f, 0.850f, 2.020f};
    std::array<float, 2> chassis_half_extents_xz{0.935f, 2.020f};
    std::array<float, 3> exhaust_local_pos{-0.62f, 0.31f, 1.96f};
    std::array<float, 3> exhaust_local_dir{-0.12f, -0.18f, 0.976f};
    float env_probe_height_offset = 2.15f;
    float wheel_min_local_y = 0.0f;
    BakedWheelTreadMap tread_map{};
    std::filesystem::path asset_path;
    std::size_t node_count = 0;
    std::size_t mesh_count = 0;
    std::size_t material_count = 0;
};

/// Manages the 4-vehicle catalog (Defender 90, Kirovets K-700, MT-LB, Quad Walker), active selection,
/// wrap-around cycling, ID/kind lookup, and VehicleSpec/asset-derived metadata queries.
class VehicleRoster {
public:
    static constexpr std::size_t kVehicleCount = 4;

    VehicleRoster() noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] std::size_t activeIndex() const noexcept { return active_index_; }
    [[nodiscard]] VehicleKind activeKind() const noexcept { return entries_[active_index_].spec.kind; }

    [[nodiscard]] std::optional<std::size_t> findIndexById(std::string_view id) const noexcept;
    [[nodiscard]] std::optional<std::size_t> findIndexByKind(VehicleKind kind) const noexcept;

    bool selectByIndex(std::size_t index) noexcept;
    bool selectByKind(VehicleKind kind) noexcept;
    bool selectById(std::string_view id) noexcept;

    /// Advances active vehicle index with wrap-around and returns the new active index.
    std::size_t cycleNext() noexcept;

    [[nodiscard]] VehicleRosterEntry& entry(std::size_t index) noexcept { return entries_[index]; }
    [[nodiscard]] const VehicleRosterEntry& entry(std::size_t index) const noexcept { return entries_[index]; }

    [[nodiscard]] VehicleRosterEntry& active() noexcept { return entries_[active_index_]; }
    [[nodiscard]] const VehicleRosterEntry& active() const noexcept { return entries_[active_index_]; }

    [[nodiscard]] VehicleHierarchy* activeHierarchy() noexcept;
    [[nodiscard]] const VehicleHierarchy* activeHierarchy() const noexcept;

    /// Initializes spec-derived default dimensions/bounds on an entry (before or without GLB loading).
    static void initializeDefaultsFromSpec(VehicleRosterEntry& entry, const VehicleSpec& spec) noexcept;

    /// Populates hierarchy, visual/wetness bounds, exhaust socket, and wheel/track node metadata
    /// from a loaded GLB asset without touching GPU resources.
    static void populateEntryFromLoadedAsset(
        VehicleRosterEntry& entry,
        offroad::assets::Asset loadedAsset,
        const std::filesystem::path& assetPath
    );

private:
    std::array<VehicleRosterEntry, kVehicleCount> entries_{};
    std::size_t active_index_ = 0;
};

} // namespace offroad::vehicle
