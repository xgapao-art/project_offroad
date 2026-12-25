#include "vehicle/VehicleRoster.hpp"

#include <algorithm>
#include <cmath>

namespace offroad::vehicle {
namespace {

bool isSocketNodeName(std::string_view name) noexcept {
    constexpr std::string_view kPrefix = "SOCKET_";
    if (name.size() < kPrefix.size()) {
        return false;
    }
    for (std::size_t i = 0; i < kPrefix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(name[i]);
        const char la = (a >= 'a' && a <= 'z') ? static_cast<char>(a - 'a' + 'A') : static_cast<char>(a);
        if (la != kPrefix[i]) {
            return false;
        }
    }
    return true;
}

} // namespace

VehicleRoster::VehicleRoster() noexcept {
    for (std::size_t i = 0; i < kVehicleCount; ++i) {
        initializeDefaultsFromSpec(
            entries_[i],
            vehicleSpecForKind(static_cast<VehicleKind>(i))
        );
    }
}

void VehicleRoster::initializeDefaultsFromSpec(VehicleRosterEntry& entry, const VehicleSpec& spec) noexcept {
    entry.spec = spec;
    entry.chassis_half_extents_xz = {spec.snow_footprint_half_x_m, spec.snow_footprint_half_z_m};
    entry.collider_center_local = {0.0f, spec.chassis_center_offset_y, 0.0f};
    entry.collider_half_extents = spec.chassis_half_extents;
    entry.exhaust_local_pos = spec.exhaust_local_pos;
    entry.exhaust_local_dir = spec.exhaust_local_dir;
    entry.wheel_radii.fill(spec.wheel_radius_m);
    entry.wheel_widths.fill(spec.wheel_width_m);
    entry.env_probe_height_offset = spec.chassis_center_offset_y + spec.chassis_half_extents[1] + 0.15f;
    entry.wetness_min = {
        -(spec.chassis_half_extents[0] + 0.025f),
        -0.03f,
        -(spec.chassis_half_extents[2] + 0.03f)
    };
    entry.wetness_max = {
        spec.chassis_half_extents[0] + 0.025f,
        spec.chassis_center_offset_y + spec.chassis_half_extents[1] + 0.02f,
        spec.chassis_half_extents[2] + 0.10f
    };
}

std::optional<std::size_t> VehicleRoster::findIndexById(std::string_view id) const noexcept {
    if (const auto parsed = parseVehicleKind(id)) {
        return findIndexByKind(*parsed);
    }
    return std::nullopt;
}

std::optional<std::size_t> VehicleRoster::findIndexByKind(VehicleKind kind) const noexcept {
    const auto idx = static_cast<std::size_t>(kind);
    if (idx < entries_.size()) {
        return idx;
    }
    return std::nullopt;
}

bool VehicleRoster::selectByIndex(std::size_t index) noexcept {
    if (index >= entries_.size()) {
        return false;
    }
    active_index_ = index;
    return true;
}

bool VehicleRoster::selectByKind(VehicleKind kind) noexcept {
    if (const auto idx = findIndexByKind(kind)) {
        active_index_ = *idx;
        return true;
    }
    return false;
}

bool VehicleRoster::selectById(std::string_view id) noexcept {
    if (const auto idx = findIndexById(id)) {
        active_index_ = *idx;
        return true;
    }
    return false;
}

std::size_t VehicleRoster::cycleNext() noexcept {
    active_index_ = (active_index_ + 1u) % entries_.size();
    return active_index_;
}

VehicleHierarchy* VehicleRoster::activeHierarchy() noexcept {
    auto& h = entries_[active_index_].hierarchy;
    return h.has_value() ? &(*h) : nullptr;
}

const VehicleHierarchy* VehicleRoster::activeHierarchy() const noexcept {
    const auto& h = entries_[active_index_].hierarchy;
    return h.has_value() ? &(*h) : nullptr;
}

void VehicleRoster::populateEntryFromLoadedAsset(
    VehicleRosterEntry& entry,
    offroad::assets::Asset loadedAsset,
    const std::filesystem::path& assetPath
) {
    entry.asset_path = assetPath;
    entry.node_count = loadedAsset.nodes.size();
    entry.mesh_count = loadedAsset.meshes.size();
    entry.material_count = loadedAsset.materials.size();
    entry.hierarchy.emplace(std::move(loadedAsset));
    entry.hierarchy->setRootPosition({0.0f, 0.0f, 0.0f});
    entry.hierarchy->updateWorldTransforms();

    entry.chassis_half_extents_xz = {
        entry.spec.snow_footprint_half_x_m,
        entry.spec.snow_footprint_half_z_m
    };
    entry.exhaust_local_pos = entry.spec.exhaust_local_pos;
    entry.exhaust_local_dir = entry.spec.exhaust_local_dir;
    entry.wheel_radii.fill(entry.spec.wheel_radius_m);
    entry.wheel_widths.fill(entry.spec.wheel_width_m);

    offroad::assets::BoundingBox chassisVisBounds{};
    offroad::assets::BoundingBox fullBodyBounds{};
    const auto& vAsset = entry.hierarchy->asset();
    for (std::size_t ni = 0; ni < vAsset.nodes.size(); ++ni) {
        const auto& node = vAsset.nodes[ni];
        if (node.isCollisionOnly() || isSocketNodeName(node.name) ||
            !node.mesh_index.has_value() || *node.mesh_index >= vAsset.meshes.size()) {
            continue;
        }
        const bool isMainWheel = (node.name.rfind("Wheel_", 0) == 0);
        const bool isSpareWheel = (node.name == "Spare_Wheel");
        if (isMainWheel) {
            continue;
        }
        const auto& worldMat = entry.hierarchy->nodeWorldMatrix(ni);
        const auto& mesh = vAsset.meshes[*node.mesh_index];
        for (const auto& prim : mesh.primitives) {
            if (!prim.bounds.valid) {
                continue;
            }
            const float pMin[3]{
                prim.bounds.min[0] + worldMat[12],
                prim.bounds.min[1] + worldMat[13],
                prim.bounds.min[2] + worldMat[14]
            };
            const float pMax[3]{
                prim.bounds.max[0] + worldMat[12],
                prim.bounds.max[1] + worldMat[13],
                prim.bounds.max[2] + worldMat[14]
            };
            auto expandBox = [&](offroad::assets::BoundingBox& b) {
                if (!b.valid) {
                    b.valid = true;
                    for (int a = 0; a < 3; ++a) {
                        b.min[a] = pMin[a];
                        b.max[a] = pMax[a];
                    }
                } else {
                    for (int a = 0; a < 3; ++a) {
                        b.min[a] = std::min(b.min[a], pMin[a]);
                        b.max[a] = std::max(b.max[a], pMax[a]);
                    }
                }
            };
            expandBox(fullBodyBounds);
            if (!isSpareWheel) {
                expandBox(chassisVisBounds);
            }
        }
    }
    if (chassisVisBounds.valid) {
        const float colMinY = std::max(chassisVisBounds.min[1], entry.spec.underbody_clearance_m);
        const float colMaxY = std::max(colMinY + 0.40f, chassisVisBounds.max[1]);
        entry.collider_center_local = {
            0.5f * (chassisVisBounds.min[0] + chassisVisBounds.max[0]),
            0.5f * (colMinY + colMaxY),
            0.5f * (chassisVisBounds.min[2] + chassisVisBounds.max[2])
        };
        entry.collider_half_extents = {
            std::max(0.25f, 0.5f * (chassisVisBounds.max[0] - chassisVisBounds.min[0])),
            std::max(0.25f, 0.5f * (colMaxY - colMinY)),
            std::max(0.50f, 0.5f * (chassisVisBounds.max[2] - chassisVisBounds.min[2]))
        };
        entry.env_probe_height_offset = chassisVisBounds.max[1] + 0.15f;
    }
    if (fullBodyBounds.valid) {
        entry.wetness_min = {
            fullBodyBounds.min[0] - 0.03f,
            -0.03f,
            fullBodyBounds.min[2] - 0.03f
        };
        entry.wetness_max = {
            fullBodyBounds.max[0] + 0.03f,
            fullBodyBounds.max[1] + 0.02f,
            fullBodyBounds.max[2] + 0.03f
        };
    }
    if (const auto sockOpt = entry.hierarchy->findNodeIndex("SOCKET_Exhaust"); sockOpt.has_value()) {
        const auto& sockMat = entry.hierarchy->nodeWorldMatrix(*sockOpt);
        entry.exhaust_local_pos = {sockMat[12], sockMat[13], sockMat[14]};
        const float dl = std::sqrt(
            sockMat[8] * sockMat[8] + sockMat[9] * sockMat[9] + sockMat[10] * sockMat[10]
        );
        if (dl > 1.0e-5f) {
            entry.exhaust_local_dir = {sockMat[8] / dl, sockMat[9] / dl, sockMat[10] / dl};
        }
    }
    entry.wheel_min_local_y = entry.hierarchy->computeMainWheelsMinY().value_or(0.0f);
    entry.wheel_node_indices = {
        entry.hierarchy->findNodeIndex("Wheel_FL"),
        entry.hierarchy->findNodeIndex("Wheel_FR"),
        entry.hierarchy->findNodeIndex("Wheel_RL"),
        entry.hierarchy->findNodeIndex("Wheel_RR")
    };
    entry.rear_frame_node_index = entry.hierarchy->findNodeIndex("Frame_Rear");
    if (entry.spec.is_walker) {
        static constexpr std::array<const char*, 4> kCorner{"fl", "fr", "rl", "rr"};
        static constexpr std::array<const char*, 4> kSeg{"hip", "upper", "lower", "foot"};
        for (std::size_t leg = 0; leg < 4; ++leg) {
            for (std::size_t seg = 0; seg < 4; ++seg) {
                const std::string name = std::string("leg_") + kCorner[leg] + "_" + kSeg[seg];
                entry.walker_leg_nodes[leg][seg] = entry.hierarchy->findNodeIndex(name);
            }
        }
        entry.wheel_min_local_y = 0.0f;
    }
    if (entry.spec.is_tracked) {
        entry.track_left_node = entry.hierarchy->findNodeIndex("Track_L");
        entry.track_right_node = entry.hierarchy->findNodeIndex("Track_R");
        const char* sprocketNames[2]{"Sprocket_L", "Sprocket_R"};
        const char* idlerNames[2]{"Idler_L", "Idler_R"};
        for (std::size_t s = 0; s < 2; ++s) {
            entry.sprocket_nodes[s] = entry.hierarchy->findNodeIndex(sprocketNames[s]);
            if (entry.sprocket_nodes[s].has_value()) {
                const auto& wm = entry.hierarchy->nodeWorldMatrix(*entry.sprocket_nodes[s]);
                entry.sprocket_local_pos[s] = {wm[12], wm[13], wm[14]};
            }
            entry.idler_nodes[s] = entry.hierarchy->findNodeIndex(idlerNames[s]);
            if (entry.idler_nodes[s].has_value()) {
                const auto& wm = entry.hierarchy->nodeWorldMatrix(*entry.idler_nodes[s]);
                entry.idler_local_pos[s] = {wm[12], wm[13], wm[14]};
            }
        }
        const char* roadWheelNames[12]{
            "Wheel_L0", "Wheel_L1", "Wheel_L2", "Wheel_L3", "Wheel_L4", "Wheel_L5",
            "Wheel_R0", "Wheel_R1", "Wheel_R2", "Wheel_R3", "Wheel_R4", "Wheel_R5"
        };
        for (std::size_t rw = 0; rw < 12; ++rw) {
            entry.track_road_wheel_nodes[rw] = entry.hierarchy->findNodeIndex(roadWheelNames[rw]);
            if (entry.track_road_wheel_nodes[rw].has_value()) {
                const auto& wm = entry.hierarchy->nodeWorldMatrix(*entry.track_road_wheel_nodes[rw]);
                entry.track_road_wheel_local_pos[rw] = {wm[12], wm[13], wm[14]};
            }
        }
    }
    for (std::size_t w = 0; w < entry.wheel_node_indices.size(); ++w) {
        if (entry.wheel_node_indices[w].has_value()) {
            const auto& node = vAsset.nodes[*entry.wheel_node_indices[w]];
            if (node.mesh_index.has_value() && *node.mesh_index < vAsset.meshes.size()) {
                const auto& mesh = vAsset.meshes[*node.mesh_index];
                bool hasBounds = false;
                float mn[3]{0.0f, 0.0f, 0.0f};
                float mx[3]{0.0f, 0.0f, 0.0f};
                for (const auto& prim : mesh.primitives) {
                    if (!prim.bounds.valid) continue;
                    if (!hasBounds) {
                        for (int a = 0; a < 3; ++a) {
                            mn[a] = prim.bounds.min[a];
                            mx[a] = prim.bounds.max[a];
                        }
                        hasBounds = true;
                    } else {
                        for (int a = 0; a < 3; ++a) {
                            mn[a] = std::min(mn[a], prim.bounds.min[a]);
                            mx[a] = std::max(mx[a], prim.bounds.max[a]);
                        }
                    }
                }
                if (hasBounds) {
                    entry.wheel_local_bbox_centers[w] = {
                        (mn[0] + mx[0]) * 0.5f,
                        (mn[1] + mx[1]) * 0.5f,
                        (mn[2] + mx[2]) * 0.5f
                    };
                    const float derivedWidth = mx[0] - mn[0];
                    const float derivedRadius = 0.5f * std::max(mx[1] - mn[1], mx[2] - mn[2]);
                    if (derivedWidth > 0.05f) {
                        entry.wheel_widths[w] = derivedWidth;
                    }
                    if (derivedRadius > 0.05f) {
                        entry.wheel_radii[w] = derivedRadius;
                    }
                }
            }
        }
    }
}

} // namespace offroad::vehicle
