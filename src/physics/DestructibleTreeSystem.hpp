#pragma once

#include "physics/PhysicsWorld.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Math/Quat.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace JPH {
class PhysicsSystem;
} // namespace JPH

namespace offroad::physics {

inline constexpr JPH::uint64 kUserDataTreeBase = 0x10000u;

struct DestructibleTreeRecord {
    DestructibleTreeConfig config{};
    JPH::RefConst<JPH::Shape> shape{};
    JPH::BodyID body_id{};
    DestructibleTreeState state = DestructibleTreeState::Standing;
    float root_integrity = 1.0f;
    float bend_angle_rad = 0.0f;
    float bend_angular_vel_rad_s = 0.0f;
    float permanent_lean_rad = 0.0f;
    std::array<float, 3> bend_axis_xz{1.0f, 0.0f, 0.0f};
    std::array<float, 3> last_push_dir_xz{0.0f, 0.0f, -1.0f};
    std::array<float, 3> tip_linear_vel_xz{0.0f, 0.0f, 0.0f};
    float state_timer_s = 0.0f;
    float fade_alpha = 1.0f;
    float sink_offset_m = 0.0f;
    float leaf_burst_cooldown_s = 0.0f;
    bool active_push_contact = false;
    std::array<float, 3> downed_pos{0.0f, 0.0f, 0.0f};
    JPH::Quat downed_rot = JPH::Quat::sIdentity();
    std::array<float, 3> current_pos{0.0f, 0.0f, 0.0f};
    JPH::Quat current_rot = JPH::Quat::sIdentity();
};

struct TreeContactEvent {
    std::size_t tree_index = 0;
    std::array<float, 3> push_dir_xz{0.0f, 0.0f, -1.0f};
    float horiz_impulse_ns = 0.0f;
    float rel_vel_into_tree = 0.0f;
    bool is_added = false;
    bool instant_uproot = false;
};

/// Owns destructible tree records, Jolt body attach/uproot/teardown lifecycle,
/// tilt rotation math, bending/falling/despawn state machine, and pose/event queries.
/// Synchronization of cross-thread TreeContactEvent queues remains owned by PhysicsWorld::Impl.
class DestructibleTreeSystem {
public:
    [[nodiscard]]
    static JPH::Quat computeTiltRotation(
        float yawRad,
        const std::array<float, 3>& bendAxisXZ,
        float bendAngleRad
    ) noexcept;

    [[nodiscard]]
    std::optional<std::size_t> createTree(
        JPH::PhysicsSystem& physicsSystem,
        const DestructibleTreeConfig& config,
        std::string& error
    );

    [[nodiscard]]
    bool attachBodyToWorld(
        JPH::PhysicsSystem& physicsSystem,
        DestructibleTreeRecord& rec,
        std::size_t treeIndex,
        std::string& error
    );

    [[nodiscard]]
    bool reattachAllBodies(
        JPH::PhysicsSystem& physicsSystem,
        std::string& error
    );

    void destroyAll(JPH::PhysicsSystem* physicsSystem) noexcept;

    void uprootToDynamic(
        JPH::PhysicsSystem* physicsSystem,
        const JPH::BodyID& chassisBodyId,
        float chassisMassKg,
        float frontBumperBottomY,
        DestructibleTreeRecord& rec,
        std::size_t treeIndex,
        const std::array<float, 3>& pushDirXZ,
        float impactImpulseNs,
        bool instantImpact
    ) noexcept;

    [[nodiscard]]
    bool stepContactsAndStates(
        JPH::PhysicsSystem& physicsSystem,
        const JPH::BodyID& chassisBodyId,
        float chassisMassKg,
        float frontBumperBottomY,
        const JPH::Vec3& smoothedDriveForceXZ,
        const std::vector<TreeContactEvent>& contactEvents,
        float dt
    ) noexcept;

    void clearPendingEvents() noexcept;

    [[nodiscard]] bool empty() const noexcept { return trees_.empty(); }
    [[nodiscard]] std::size_t count() const noexcept { return trees_.size(); }
    [[nodiscard]] std::vector<DestructibleTreeRecord>& trees() noexcept { return trees_; }
    [[nodiscard]] const std::vector<DestructibleTreeRecord>& trees() const noexcept { return trees_; }

    [[nodiscard]] std::vector<DestructibleTreePose> poses() const;
    [[nodiscard]] std::vector<TreeUprootEvent> consumeUprootEvents();
    [[nodiscard]] std::vector<TreeImpactLeafBurstEvent> consumeLeafBurstEvents();

private:
    std::vector<DestructibleTreeRecord> trees_;
    std::vector<TreeUprootEvent> pending_uproot_events_;
    std::vector<TreeImpactLeafBurstEvent> pending_leaf_bursts_;
};

} // namespace offroad::physics
