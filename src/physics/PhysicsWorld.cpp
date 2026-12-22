#include "physics/PhysicsWorld.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/EstimateCollisionResponse.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/ObjectLayerPairFilterTable.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Vehicle/TrackedVehicleController.h>
#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>
#include <Jolt/RegisterTypes.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>

namespace offroad::physics {

namespace {

constexpr float kBaseFirstGearRatio = 3.50f;
constexpr float kBaseReverseGearRatio = -2.80f;
constexpr float kLowRangeRatio = 4.0f;
constexpr JPH::uint64 kUserDataChassis = 1u;
constexpr JPH::uint64 kUserDataTreeBase = 0x10000u;

namespace Layers {
static constexpr JPH::ObjectLayer NON_MOVING = 0;
static constexpr JPH::ObjectLayer MOVING = 1;
static constexpr JPH::ObjectLayer NO_COLLISION = 2;
static constexpr JPH::ObjectLayer NUM_LAYERS = 3;
} // namespace Layers

namespace BroadPhaseLayers {
static constexpr JPH::BroadPhaseLayer NON_MOVING(0);
static constexpr JPH::BroadPhaseLayer MOVING(1);
static constexpr JPH::uint NUM_LAYERS = 2;
} // namespace BroadPhaseLayers

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() noexcept {
        object_to_broad_phase_[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        object_to_broad_phase_[Layers::MOVING] = BroadPhaseLayers::MOVING;
        object_to_broad_phase_[Layers::NO_COLLISION] = BroadPhaseLayers::NON_MOVING;
    }

    JPH::uint GetNumBroadPhaseLayers() const override {
        return BroadPhaseLayers::NUM_LAYERS;
    }

    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override {
        JPH_ASSERT(inLayer < Layers::NUM_LAYERS);
        return object_to_broad_phase_[inLayer];
    }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const override {
        switch (static_cast<JPH::BroadPhaseLayer::Type>(inLayer)) {
            case static_cast<JPH::BroadPhaseLayer::Type>(BroadPhaseLayers::NON_MOVING):
                return "NON_MOVING";
            case static_cast<JPH::BroadPhaseLayer::Type>(BroadPhaseLayers::MOVING):
                return "MOVING";
            default:
                return "INVALID";
        }
    }
#endif

private:
    JPH::BroadPhaseLayer object_to_broad_phase_[Layers::NUM_LAYERS];
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer1, JPH::BroadPhaseLayer inLayer2) const override {
        switch (inLayer1) {
            case Layers::NON_MOVING:
                return inLayer2 == BroadPhaseLayers::MOVING;
            case Layers::MOVING:
                return true;
            case Layers::NO_COLLISION:
            default:
                return false;
        }
    }
};

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inObject1, JPH::ObjectLayer inObject2) const override {
        switch (inObject1) {
            case Layers::NON_MOVING:
                return inObject2 == Layers::MOVING;
            case Layers::MOVING:
                return inObject2 == Layers::NON_MOVING || inObject2 == Layers::MOVING;
            case Layers::NO_COLLISION:
            default:
                return false;
        }
    }
};

void joltTraceImpl(const char* inFmt, ...) {
    va_list list;
    va_start(list, inFmt);
    char buffer[1024];
    std::vsnprintf(buffer, sizeof(buffer), inFmt, list);
    va_end(list);
    std::fprintf(stderr, "[Jolt] %s\n", buffer);
}

#ifdef JPH_ENABLE_ASSERTS
bool joltAssertFailedImpl(
    const char* inExpression,
    const char* inMessage,
    const char* inFile,
    JPH::uint inLine
) {
    std::fprintf(
        stderr,
        "[Jolt Assert] %s:%u: (%s) %s\n",
        inFile,
        inLine,
        inExpression,
        inMessage ? inMessage : ""
    );
    return true;
}
#endif

std::mutex g_joltLifecycleMutex;
std::size_t g_joltRefCount = 0;

void acquireJoltRuntime() {
    std::lock_guard<std::mutex> lock(g_joltLifecycleMutex);
    if (g_joltRefCount == 0) {
        JPH::RegisterDefaultAllocator();
        JPH::Trace = joltTraceImpl;
        JPH_IF_ENABLE_ASSERTS(JPH::AssertFailed = joltAssertFailedImpl;)
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    }
    ++g_joltRefCount;
}

void releaseJoltRuntime() noexcept {
    std::lock_guard<std::mutex> lock(g_joltLifecycleMutex);
    if (g_joltRefCount == 0) {
        return;
    }
    --g_joltRefCount;
    if (g_joltRefCount == 0) {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
}

std::array<float, 16> toColumnMajorArray(const JPH::RMat44& mat) noexcept {
    std::array<float, 16> out{};
    for (int col = 0; col < 4; ++col) {
        const JPH::Vec4 c = mat.GetColumn4(col);
        out[static_cast<std::size_t>(col) * 4 + 0] = c.GetX();
        out[static_cast<std::size_t>(col) * 4 + 1] = c.GetY();
        out[static_cast<std::size_t>(col) * 4 + 2] = c.GetZ();
        out[static_cast<std::size_t>(col) * 4 + 3] = c.GetW();
    }
    return out;
}

bool buildJoltShapeFromColliders(
    const std::vector<offroad::assets::AssetColliderPart>& colliders,
    bool allowMeshShape,
    JPH::RefConst<JPH::Shape>& outShape,
    std::string& error
) {
    if (colliders.empty()) {
        error = "Collider list is empty.";
        return false;
    }

    std::vector<JPH::Ref<JPH::ShapeSettings>> subSettings;
    subSettings.reserve(colliders.size());

    for (const auto& part : colliders) {
        using Kind = offroad::assets::ColliderShapeKind;
        switch (part.kind) {
            case Kind::ConvexHull: {
                if (part.vertices.size() < 4) {
                    error = "COL_CONVEX '" + part.node_name + "' requires at least 4 vertices.";
                    return false;
                }
                JPH::Array<JPH::Vec3> pts;
                pts.reserve(part.vertices.size());
                for (const auto& v : part.vertices) {
                    pts.push_back(JPH::Vec3(v[0], v[1], v[2]));
                }
                auto* hull = new JPH::ConvexHullShapeSettings(pts, 0.03f);
                subSettings.emplace_back(hull);
                break;
            }
            case Kind::Box: {
                if (!part.bounds.valid) {
                    error = "COL_BOX '" + part.node_name + "' has invalid bounds.";
                    return false;
                }
                const JPH::Vec3 bmin(part.bounds.min[0], part.bounds.min[1], part.bounds.min[2]);
                const JPH::Vec3 bmax(part.bounds.max[0], part.bounds.max[1], part.bounds.max[2]);
                const JPH::Vec3 center = 0.5f * (bmin + bmax);
                const JPH::Vec3 halfExtents(
                    std::max(0.5f * (bmax.GetX() - bmin.GetX()), 1.0e-3f),
                    std::max(0.5f * (bmax.GetY() - bmin.GetY()), 1.0e-3f),
                    std::max(0.5f * (bmax.GetZ() - bmin.GetZ()), 1.0e-3f)
                );
                auto* box = new JPH::BoxShapeSettings(halfExtents);
                auto* translated = new JPH::RotatedTranslatedShapeSettings(
                    center, JPH::Quat::sIdentity(), box
                );
                subSettings.emplace_back(translated);
                break;
            }
            case Kind::Capsule: {
                if (!part.bounds.valid) {
                    error = "COL_CAPSULE '" + part.node_name + "' has invalid bounds.";
                    return false;
                }
                const JPH::Vec3 bmin(part.bounds.min[0], part.bounds.min[1], part.bounds.min[2]);
                const JPH::Vec3 bmax(part.bounds.max[0], part.bounds.max[1], part.bounds.max[2]);
                const JPH::Vec3 center = 0.5f * (bmin + bmax);
                const float sizeX = std::max(bmax.GetX() - bmin.GetX(), 2.0e-3f);
                const float sizeY = std::max(bmax.GetY() - bmin.GetY(), 2.0e-3f);
                const float sizeZ = std::max(bmax.GetZ() - bmin.GetZ(), 2.0e-3f);
                const float radius = std::max(0.25f * (sizeX + sizeZ), 1.0e-3f);
                const float halfHeight = std::max(0.5f * sizeY - radius, 1.0e-4f);
                auto* cap = new JPH::CapsuleShapeSettings(halfHeight, radius);
                auto* translated = new JPH::RotatedTranslatedShapeSettings(
                    center, JPH::Quat::sIdentity(), cap
                );
                subSettings.emplace_back(translated);
                break;
            }
            case Kind::Mesh: {
                if (!allowMeshShape) {
                    error = "COL_MESH '" + part.node_name + "' is only supported for static bodies.";
                    return false;
                }
                if (part.vertices.empty() || part.indices.size() < 3) {
                    error = "COL_MESH '" + part.node_name + "' has insufficient geometry.";
                    return false;
                }
                JPH::VertexList verts;
                verts.reserve(part.vertices.size());
                for (const auto& v : part.vertices) {
                    verts.push_back(JPH::Float3(v[0], v[1], v[2]));
                }
                JPH::IndexedTriangleList tris;
                tris.reserve(part.indices.size() / 3);
                for (std::size_t k = 0; k + 2 < part.indices.size(); k += 3) {
                    tris.push_back(JPH::IndexedTriangle(
                        part.indices[k], part.indices[k + 1], part.indices[k + 2]
                    ));
                }
                auto* mesh = new JPH::MeshShapeSettings(std::move(verts), std::move(tris));
                subSettings.emplace_back(mesh);
                break;
            }
            case Kind::None:
            default:
                error = "Unsupported collider kind for '" + part.node_name + "'.";
                return false;
        }
    }

    if (subSettings.size() == 1) {
        const JPH::ShapeSettings::ShapeResult res = subSettings[0]->Create();
        if (res.HasError()) {
            error = std::string("Jolt collider shape creation failed: ") + res.GetError().c_str();
            return false;
        }
        outShape = res.Get();
        return true;
    }

    JPH::StaticCompoundShapeSettings compound;
    compound.SetEmbedded();
    for (const auto& sub : subSettings) {
        compound.AddShape(JPH::Vec3::sZero(), JPH::Quat::sIdentity(), sub.GetPtr());
    }
    const JPH::ShapeSettings::ShapeResult res = compound.Create();
    if (res.HasError()) {
        error = std::string("Jolt StaticCompoundShape creation failed: ") + res.GetError().c_str();
        return false;
    }
    outShape = res.Get();
    return true;
}

} // namespace

struct PhysicsWorld::Impl {
    PhysicsConfig config{};
    float accumulator = 0.0f;
    bool paused = true;

    std::unique_ptr<JPH::TempAllocatorImpl> temp_allocator;
    std::unique_ptr<JPH::JobSystemThreadPool> job_system;

    BPLayerInterfaceImpl broad_phase_layer_interface;
    ObjectVsBroadPhaseLayerFilterImpl object_vs_broad_phase_filter;
    ObjectLayerPairFilterImpl object_vs_object_filter;

    std::unique_ptr<JPH::PhysicsSystem> physics_system;

    JPH::BodyID terrain_body_id;
    JPH::BodyID chassis_body_id;
    JPH::BodyID rear_chassis_body_id;
    JPH::Ref<JPH::GroupFilterTable> articulation_group_filter;
    JPH::Ref<JPH::SixDOFConstraint> articulation_constraint;
    bool is_articulated = false;
    float max_articulation_steer_rad = JPH::DegreesToRadians(35.0f);
    float max_articulation_roll_rad = JPH::DegreesToRadians(16.0f);
    float articulation_hinge_y_m = 0.80f;
    bool is_tracked = false;
    std::array<float, 2> track_linear_vel_mps{0.0f, 0.0f};
    std::array<float, 2> track_scroll_dist_m{0.0f, 0.0f};
    std::array<float, 2> track_ratio{1.0f, 1.0f};
    std::array<float, 12> track_wheel_forces{};
    std::array<float, 12> track_wheel_lengths{};
    float track_wheel_radius_m = 0.285f;
    float track_gauge_half_x_m = 1.25f;
    float track_width_m = 0.35f;
    float track_contact_length_m = 3.70f;
    bool track_low_gear_hold = false;
    float tracked_plow_drag_smooth_n = 0.0f;
    static constexpr std::size_t kTrackedStripSamplesPerSide = 9;
    static constexpr std::size_t kTrackedStripTotalSamples = kTrackedStripSamplesPerSide * 2;
    std::array<bool, kTrackedStripTotalSamples> tracked_strip_has_anchor{};
    std::array<std::array<float, 3>, kTrackedStripTotalSamples> tracked_strip_anchor_pos{};
    std::array<std::array<float, 3>, kTrackedStripTotalSamples> tracked_strip_anchor_lat{};
    std::vector<JPH::BodyID> static_prop_body_ids;
    JPH::Ref<JPH::VehicleCollisionTester> vehicle_collision_tester;
    JPH::Ref<JPH::VehicleConstraint> vehicle_constraint;
    JPH::Ref<JPH::VehicleConstraint> rear_vehicle_constraint;

    static constexpr std::array<std::size_t, 4> kTrackCornerIndices{0u, 6u, 5u, 11u};

    JPH::Wheel* getWheelPtr(std::size_t wi) const noexcept {
        if (is_tracked) {
            if (vehicle_constraint && wi < 4 && kTrackCornerIndices[wi] < vehicle_constraint->GetWheels().size()) {
                return vehicle_constraint->GetWheel(static_cast<JPH::uint>(kTrackCornerIndices[wi]));
            }
            return nullptr;
        }
        if (is_articulated) {
            if (wi < 2 && vehicle_constraint && wi < vehicle_constraint->GetWheels().size()) {
                return vehicle_constraint->GetWheel(static_cast<JPH::uint>(wi));
            }
            if (wi >= 2 && wi < 4 && rear_vehicle_constraint && (wi - 2) < rear_vehicle_constraint->GetWheels().size()) {
                return rear_vehicle_constraint->GetWheel(static_cast<JPH::uint>(wi - 2));
            }
            return nullptr;
        }
        return (vehicle_constraint && wi < vehicle_constraint->GetWheels().size())
            ? vehicle_constraint->GetWheel(static_cast<JPH::uint>(wi))
            : nullptr;
    }

    JPH::BodyID getWheelBodyID(std::size_t wi) const noexcept {
        return (is_articulated && wi >= 2 && !rear_chassis_body_id.IsInvalid())
            ? rear_chassis_body_id
            : chassis_body_id;
    }

    JPH::RMat44 getWheelWorldTransform(std::size_t wi) const noexcept {
        if (is_tracked) {
            if (vehicle_constraint && wi < 4 && kTrackCornerIndices[wi] < vehicle_constraint->GetWheels().size()) {
                return vehicle_constraint->GetWheelWorldTransform(
                    static_cast<JPH::uint>(kTrackCornerIndices[wi]),
                    JPH::Vec3(1.0f, 0.0f, 0.0f),
                    JPH::Vec3(0.0f, 1.0f, 0.0f)
                );
            }
            return JPH::RMat44::sIdentity();
        }
        if (!is_tracked && wi < 4 && vehicle_constraint) {
            const auto& wd = damage_state.wheels[wi];
            if (std::abs(wd.bent_camber_rad) > 1.0e-4f || std::abs(wd.bent_toe_rad) > 1.0e-4f) {
                const JPH::RMat44 base = is_articulated && wi >= 2 && rear_vehicle_constraint
                    ? rear_vehicle_constraint->GetWheelWorldTransform(
                        static_cast<JPH::uint>(wi - 2), JPH::Vec3(1.0f, 0.0f, 0.0f), JPH::Vec3(0.0f, 1.0f, 0.0f))
                    : vehicle_constraint->GetWheelWorldTransform(
                        static_cast<JPH::uint>(wi), JPH::Vec3(1.0f, 0.0f, 0.0f), JPH::Vec3(0.0f, 1.0f, 0.0f));
                // Apply camber/toe in CHASSIS space (on the LEFT of base spin rotation) so the bend stays
                // fixed relative to the suspension/fender instead of spinning around with the tire.
                JPH::Quat chassisRot = JPH::Quat::sIdentity();
                if (physics_system) {
                    const JPH::BodyID ownerBody = (is_articulated && wi >= 2 && !rear_chassis_body_id.IsInvalid())
                        ? rear_chassis_body_id
                        : chassis_body_id;
                    if (!ownerBody.IsInvalid()) {
                        chassisRot = physics_system->GetBodyInterface().GetRotation(ownerBody).Normalized();
                    }
                }
                const JPH::Quat bendLocal =
                    JPH::Quat::sRotation(JPH::Vec3::sAxisY(), wd.bent_toe_rad) *
                    JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), wd.bent_camber_rad);
                const JPH::Quat bendWorld = chassisRot * bendLocal * chassisRot.Conjugated();
                return JPH::RMat44::sRotationTranslation(
                    (bendWorld * base.GetQuaternion()).Normalized(),
                    base.GetTranslation()
                );
            }
        }
        if (is_articulated && wi >= 2 && wi < 4 && rear_vehicle_constraint &&
            (wi - 2) < rear_vehicle_constraint->GetWheels().size()) {
            return rear_vehicle_constraint->GetWheelWorldTransform(
                static_cast<JPH::uint>(wi - 2),
                JPH::Vec3(1.0f, 0.0f, 0.0f),
                JPH::Vec3(0.0f, 1.0f, 0.0f)
            );
        }
        if (vehicle_constraint && wi < vehicle_constraint->GetWheels().size()) {
            return vehicle_constraint->GetWheelWorldTransform(
                static_cast<JPH::uint>(wi),
                JPH::Vec3(1.0f, 0.0f, 0.0f),
                JPH::Vec3(0.0f, 1.0f, 0.0f)
            );
        }
        return JPH::RMat44::sIdentity();
    }

    std::size_t totalWheelCount() const noexcept {
        if (is_tracked) {
            return (vehicle_constraint && vehicle_constraint->GetWheels().size() >= 12) ? 4u : 0u;
        }
        std::size_t count = vehicle_constraint ? vehicle_constraint->GetWheels().size() : 0;
        if (is_articulated && rear_vehicle_constraint) {
            count += rear_vehicle_constraint->GetWheels().size();
        }
        return count;
    }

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

    class TreeContactListener final : public JPH::ContactListener {
    public:
        Impl* owner = nullptr;

        void handleContact(
            const JPH::Body& inBody1,
            const JPH::Body& inBody2,
            const JPH::ContactManifold& inManifold,
            JPH::ContactSettings& ioSettings,
            bool isAdded
        ) const {
            if (!owner) {
                return;
            }
            const JPH::uint64 u1 = inBody1.GetUserData();
            const JPH::uint64 u2 = inBody2.GetUserData();
            bool treeIsBody2 = false;
            std::size_t treeIdx = std::numeric_limits<std::size_t>::max();
            bool otherIsChassis = false;
            if (u2 >= kUserDataTreeBase && u1 == kUserDataChassis) {
                treeIsBody2 = true;
                treeIdx = static_cast<std::size_t>(u2 - kUserDataTreeBase);
                otherIsChassis = true;
            } else if (u1 >= kUserDataTreeBase && u2 == kUserDataChassis) {
                treeIsBody2 = false;
                treeIdx = static_cast<std::size_t>(u1 - kUserDataTreeBase);
                otherIsChassis = true;
            }
            if (!otherIsChassis || treeIdx >= owner->destructible_trees.size()) {
                // Vehicle chassis rigid-body impact capture for Phase 1 damage system
                // (ignores destructible trees, soft bumps, and normal driving/snow contacts).
                if (isAdded && !otherIsChassis &&
                    ((u1 == kUserDataChassis && u2 < kUserDataTreeBase) ||
                     (u2 == kUserDataChassis && u1 < kUserDataTreeBase))) {
                    const bool vehIsBody1 = (u1 == kUserDataChassis);
                    const JPH::Body& vehBody = vehIsBody1 ? inBody1 : inBody2;
                    const JPH::Body& otherBody = vehIsBody1 ? inBody2 : inBody1;
                    // Normal pointing from otherBody INTO vehBody (inward dent direction)
                    const JPH::Vec3 inwardW = vehIsBody1
                        ? -inManifold.mWorldSpaceNormal
                        : inManifold.mWorldSpaceNormal;
                    const JPH::Vec3 relVel = vehBody.GetLinearVelocity() - otherBody.GetLinearVelocity();
                    const float closingSpeed = std::max(0.0f, -relVel.Dot(inwardW));
                    const bool mostlyVertical = std::abs(inwardW.GetY()) > 0.78f;
                    const float speedThresh = mostlyVertical ? 5.5f : 2.2f;
                    if (closingSpeed >= speedThresh) {
                        JPH::CollisionEstimationResult est{};
                        JPH::EstimateCollisionResponse(inBody1, inBody2, inManifold, est, ioSettings, 1.0f, 2);
                        float totalImp = 0.0f;
                        for (float imp : est.mContactImpulse) {
                            if (imp > 0.0f) {
                                totalImp += imp;
                            }
                        }
                        if (totalImp < 1.0f) {
                            totalImp = owner->chassis_mass_kg * closingSpeed * 0.45f;
                        }
                        if (totalImp >= owner->chassis_mass_kg * 1.4f) {
                            const JPH::RVec3 cpW = vehIsBody1
                                ? inManifold.GetWorldSpaceContactPointOn1(0)
                                : inManifold.GetWorldSpaceContactPointOn2(0);
                            const JPH::RVec3 vPos = vehBody.GetPosition();
                            const JPH::Quat vInvRot = vehBody.GetRotation().Normalized().Conjugated();
                            const JPH::Vec3 localP = vInvRot * JPH::Vec3(cpW - vPos);
                            const JPH::Vec3 localDir = (vInvRot * inwardW).Normalized();
                            PendingVehicleImpactEvent dmgEv{};
                            dmgEv.local_pos = {localP.GetX(), localP.GetY(), localP.GetZ()};
                            dmgEv.local_inward_dir = {localDir.GetX(), localDir.GetY(), localDir.GetZ()};
                            dmgEv.closing_speed_mps = closingSpeed;
                            dmgEv.impulse_ns = totalImp;
                            std::lock_guard<std::mutex> lock(owner->tree_contact_mutex);
                            owner->pending_damage_impacts.push_back(dmgEv);
                        }
                    }
                }
                return;
            }
            const auto& rec = owner->destructible_trees[treeIdx];
            if (rec.state != DestructibleTreeState::Standing &&
                rec.state != DestructibleTreeState::Bending) {
                return;
            }

            const JPH::Body& vehBody = treeIsBody2 ? inBody1 : inBody2;
            const JPH::Body& treeBody = treeIsBody2 ? inBody2 : inBody1;

            const JPH::RVec3 dpTree = treeBody.GetPosition() - vehBody.GetPosition();
            JPH::Vec3 dpXZ(static_cast<float>(dpTree.GetX()), 0.0f, static_cast<float>(dpTree.GetZ()));
            const JPH::Vec3 rawN = treeIsBody2
                ? inManifold.mWorldSpaceNormal
                : -inManifold.mWorldSpaceNormal;
            JPH::Vec3 pushDir(rawN.GetX(), 0.0f, rawN.GetZ());
            if (pushDir.LengthSq() > 1.0e-6f) {
                pushDir = pushDir.Normalized();
                if (dpXZ.LengthSq() > 1.0e-6f && pushDir.Dot(dpXZ) < 0.0f) {
                    pushDir = dpXZ.Normalized();
                }
            } else if (dpXZ.LengthSq() > 1.0e-6f) {
                pushDir = dpXZ.Normalized();
            } else {
                pushDir = JPH::Vec3(0.0f, 0.0f, -1.0f);
            }

            TreeContactEvent ev{};
            ev.tree_index = treeIdx;
            ev.push_dir_xz = {pushDir.GetX(), 0.0f, pushDir.GetZ()};
            ev.is_added = isAdded;

            if (isAdded) {
                const float relVel = (vehBody.GetLinearVelocity() - treeBody.GetLinearVelocity()).Dot(pushDir);
                ev.rel_vel_into_tree = relVel;

                JPH::CollisionEstimationResult est{};
                JPH::EstimateCollisionResponse(inBody1, inBody2, inManifold, est, ioSettings, 1.0f, 2);
                float totalImp = 0.0f;
                for (float imp : est.mContactImpulse) {
                    if (imp > 0.0f) {
                        totalImp += imp;
                    }
                }
                const float horizDot = std::max(0.0f, rawN.GetX() * pushDir.GetX() + rawN.GetZ() * pushDir.GetZ());
                float horizImpulse = totalImp * horizDot;
                if (relVel > 0.10f && horizImpulse < 1.0f) {
                    horizImpulse = owner->chassis_mass_kg * relVel * 0.45f;
                }
                ev.horiz_impulse_ns = horizImpulse;

                const float effectiveUproot = rec.config.uproot_impulse_ns * std::max(0.15f, rec.root_integrity);
                if (horizImpulse >= effectiveUproot && relVel > 0.35f) {
                    ioSettings.mIsSensor = true;
                    ioSettings.mCombinedRestitution = 0.0f;
                    ev.instant_uproot = true;
                } else if (horizImpulse >= rec.config.min_bend_impulse_ns || rec.state == DestructibleTreeState::Bending) {
                    ioSettings.mCombinedRestitution = 0.0f;
                }
            }

            std::lock_guard<std::mutex> lock(owner->tree_contact_mutex);
            owner->pending_tree_contacts.push_back(ev);
        }

        void OnContactAdded(
            const JPH::Body& inBody1,
            const JPH::Body& inBody2,
            const JPH::ContactManifold& inManifold,
            JPH::ContactSettings& ioSettings
        ) override {
            handleContact(inBody1, inBody2, inManifold, ioSettings, true);
        }

        void OnContactPersisted(
            const JPH::Body& inBody1,
            const JPH::Body& inBody2,
            const JPH::ContactManifold& inManifold,
            JPH::ContactSettings& ioSettings
        ) override {
            handleContact(inBody1, inBody2, inManifold, ioSettings, false);
        }
    };

    TreeContactListener tree_contact_listener{};
    class WheelBodyFilter final : public JPH::BodyFilter {
    public:
        const Impl* owner = nullptr;
        bool ShouldCollide(const JPH::BodyID& inBodyID) const override {
            if (!owner) {
                return true;
            }
            if (inBodyID == owner->chassis_body_id) {
                return false;
            }
            if (!owner->rear_chassis_body_id.IsInvalid() && inBodyID == owner->rear_chassis_body_id) {
                return false;
            }
            return true;
        }
        bool ShouldCollideLocked(const JPH::Body& inBody) const override {
            if (!owner) {
                return true;
            }
            const JPH::BodyID id = inBody.GetID();
            if (id == owner->chassis_body_id ||
                (!owner->rear_chassis_body_id.IsInvalid() && id == owner->rear_chassis_body_id)) {
                return false;
            }
            return inBody.GetUserData() < kUserDataTreeBase;
        }
    };
    WheelBodyFilter wheel_body_filter{};
    struct PendingVehicleImpactEvent {
        std::array<float, 3> local_pos{0.0f, 0.0f, 0.0f};
        std::array<float, 3> local_inward_dir{0.0f, 0.0f, 1.0f};
        float closing_speed_mps = 0.0f;
        float impulse_ns = 0.0f;
    };
    std::mutex tree_contact_mutex;
    std::vector<TreeContactEvent> pending_tree_contacts;
    std::vector<PendingVehicleImpactEvent> pending_damage_impacts;
    std::vector<TreeContactEvent> scratch_tree_contacts;
    std::vector<PendingVehicleImpactEvent> scratch_damage_impacts;
    VehicleDamageState damage_state{};
    std::uint32_t damage_next_slot = 0;

    void resetDamage() noexcept {
        damage_state = VehicleDamageState{};
        damage_next_slot = 0;
        std::lock_guard<std::mutex> lock(tree_contact_mutex);
        pending_damage_impacts.clear();
    }

    void applyDamageImpact(const PendingVehicleImpactEvent& ev) noexcept {
        const float speedFactor = std::clamp((ev.closing_speed_mps - 2.2f) / 10.0f, 0.08f, 1.0f);
        const float impFactor = std::clamp(ev.impulse_ns / std::max(1.0f, chassis_mass_kg * 9.5f), 0.08f, 1.0f);
        const float strength = std::clamp(speedFactor * 0.60f + impFactor * 0.40f, 0.08f, 1.0f);
        const float sizeScale = std::clamp(chassis_config.half_extents[0] / 0.935f, 0.85f, 1.85f);
        const float radius = std::clamp((0.50f + strength * 0.65f) * sizeScale, 0.45f, 1.25f);

        damage_state.impact_count++;
        int mergeIdx = -1;
        for (std::size_t s = 0; s < kMaxDamageImpacts; ++s) {
            const auto& slot = damage_state.impacts[s];
            if (slot.strength <= 0.001f) {
                continue;
            }
            const float dx = slot.local_pos[0] - ev.local_pos[0];
            const float dy = slot.local_pos[1] - ev.local_pos[1];
            const float dz = slot.local_pos[2] - ev.local_pos[2];
            if (dx * dx + dy * dy + dz * dz < (0.55f * 0.55f)) {
                mergeIdx = static_cast<int>(s);
                break;
            }
        }
        if (mergeIdx >= 0) {
            auto& slot = damage_state.impacts[static_cast<std::size_t>(mergeIdx)];
            slot.strength = std::min(1.0f, slot.strength + strength * 0.75f);
            slot.radius_m = std::max(slot.radius_m, radius);
        } else {
            const std::size_t idx = damage_next_slot % kMaxDamageImpacts;
            damage_next_slot = (damage_next_slot + 1u) % static_cast<std::uint32_t>(kMaxDamageImpacts);
            auto& slot = damage_state.impacts[idx];
            slot.local_pos = ev.local_pos;
            slot.local_inward_dir = ev.local_inward_dir;
            slot.radius_m = radius;
            slot.strength = strength;
        }

        // Aggregate directional zones (vehicle forward = -Z, right = +X)
        if (ev.local_pos[2] < -0.25f) {
            damage_state.zone_front = std::min(1.0f, damage_state.zone_front + strength * 0.85f);
        } else if (ev.local_pos[2] > 0.25f) {
            damage_state.zone_rear = std::min(1.0f, damage_state.zone_rear + strength * 0.85f);
        }
        if (ev.local_pos[0] < -0.20f) {
            damage_state.zone_left = std::min(1.0f, damage_state.zone_left + strength * 0.85f);
        } else if (ev.local_pos[0] > 0.20f) {
            damage_state.zone_right = std::min(1.0f, damage_state.zone_right + strength * 0.85f);
        }

        if (is_tracked) {
            const std::size_t side = (ev.local_pos[0] < 0.0f) ? 0u : 1u;
            damage_state.track_damage[side] = std::min(1.0f, damage_state.track_damage[side] + strength * 0.55f);
        } else if (initial_vehicle_config.has_value()) {
            const float wheelScale = std::clamp(wheel_radii[0] / 0.389f, 0.7f, 2.5f);
            const float hitRadSq = (1.55f * wheelScale) * (1.55f * wheelScale);
            for (std::size_t wi = 0; wi < 4; ++wi) {
                const auto& wp = initial_vehicle_config->wheels[wi].attachment_position;
                const float dx = ev.local_pos[0] - wp[0];
                const float dy = ev.local_pos[1] - wp[1];
                const float dz = ev.local_pos[2] - wp[2];
                const float dSq = dx * dx + dy * dy + dz * dz;
                if (dSq <= hitRadSq) {
                    const float falloff = 1.0f - std::sqrt(dSq) / std::sqrt(hitRadSq);
                    const float wheelDmg = strength * (0.35f + 0.65f * falloff);
                    auto& wd = damage_state.wheels[wi];
                    wd.health = std::clamp(wd.health - wheelDmg * 0.72f, 0.0f, 1.0f);
                    if (wd.health < 0.85f) {
                        wd.tire_deflation = std::clamp((0.85f - wd.health) / 0.55f, 0.0f, 1.0f);
                    }
                    const float signX = (wp[0] < 0.0f) ? -1.0f : 1.0f;
                    const float camberDelta = (ev.local_inward_dir[0] * signX < 0.0f ? -1.0f : 1.0f) * wheelDmg * 0.16f;
                    const float toeDelta = (ev.local_inward_dir[2] > 0.0f ? -signX : signX) * wheelDmg * 0.14f;
                    wd.bent_camber_rad = std::clamp(wd.bent_camber_rad + camberDelta, -0.24f, 0.24f);
                    wd.bent_toe_rad = std::clamp(wd.bent_toe_rad + toeDelta, -0.20f, 0.20f);
                }
            }
        }

        // Phase 2 severe frontal wreckage / engine disable (heavier armored/tractor vehicles have higher thresholds)
        if (ev.local_pos[2] < -0.25f) {
            const float massRatio = std::clamp(chassis_mass_kg / 1900.0f, 0.5f, 8.0f);
            const float engineDmgScale = is_tracked ? 0.45f : ((massRatio > 2.0f) ? 0.55f : 1.0f);
            const float engineZoneThresh = is_tracked ? 0.95f : ((massRatio > 2.0f) ? 0.90f : 0.70f);
            const float jamZoneThresh = (massRatio > 2.0f) ? 0.95f : 0.80f;
            damage_state.engine_health = std::clamp(
                damage_state.engine_health - strength * 0.85f * engineDmgScale,
                0.0f,
                1.0f
            );
            if (damage_state.zone_front >= engineZoneThresh || damage_state.engine_health <= 0.10f) {
                damage_state.engine_disabled = true;
            }
            if (!is_tracked && damage_state.zone_front >= jamZoneThresh) {
                damage_state.front_wheels_jammed = true;
            }
        }
    }
    std::vector<DestructibleTreeRecord> destructible_trees;
    std::vector<TreeUprootEvent> pending_tree_uproot_events;
    std::vector<TreeImpactLeafBurstEvent> pending_tree_leaf_bursts;
    JPH::Vec3 last_substep_drive_force_xz = JPH::Vec3::sZero();
    JPH::Vec3 smoothed_drive_force_xz = JPH::Vec3::sZero();

    std::array<float, 4> prev_wheel_lengths{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> last_wheel_velocities{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> last_wheel_forces{0.0f, 0.0f, 0.0f, 0.0f};
    bool has_prev_wheel_lengths = false;
    JPH::Vec3 prev_chassis_vel = JPH::Vec3::sZero();
    bool has_prev_chassis_vel = false;
    float last_lateral_accel_mps2 = 0.0f;

    struct RenderPoseSnapshot {
        JPH::RVec3 chassis_pos = JPH::RVec3::sZero();
        JPH::Quat chassis_rot = JPH::Quat::sIdentity();
        JPH::RVec3 rear_chassis_pos = JPH::RVec3::sZero();
        JPH::Quat rear_chassis_rot = JPH::Quat::sIdentity();
        std::array<JPH::RVec3, 4> wheel_pos{
            JPH::RVec3::sZero(), JPH::RVec3::sZero(),
            JPH::RVec3::sZero(), JPH::RVec3::sZero()
        };
        std::array<JPH::Quat, 4> wheel_rot{
            JPH::Quat::sIdentity(), JPH::Quat::sIdentity(),
            JPH::Quat::sIdentity(), JPH::Quat::sIdentity()
        };
        bool valid = false;
    };
    RenderPoseSnapshot prev_render_pose{};
    RenderPoseSnapshot curr_render_pose{};
    bool in_step_frame = false;

    void captureRenderPose(RenderPoseSnapshot& out) const noexcept {
        out.valid = false;
        if (!physics_system || chassis_body_id.IsInvalid()) {
            return;
        }
        const JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        bodyInterface.GetPositionAndRotation(chassis_body_id, out.chassis_pos, out.chassis_rot);
        out.chassis_rot = out.chassis_rot.Normalized();
        if (is_articulated && !rear_chassis_body_id.IsInvalid()) {
            bodyInterface.GetPositionAndRotation(rear_chassis_body_id, out.rear_chassis_pos, out.rear_chassis_rot);
            out.rear_chassis_rot = out.rear_chassis_rot.Normalized();
        } else {
            out.rear_chassis_pos = out.chassis_pos;
            out.rear_chassis_rot = out.chassis_rot;
        }
        const std::size_t wc = totalWheelCount();
        for (std::size_t i = 0; i < 4 && i < wc; ++i) {
            const JPH::RMat44 wMat = getWheelWorldTransform(i);
            out.wheel_pos[i] = wMat.GetTranslation();
            out.wheel_rot[i] = wMat.GetQuaternion().Normalized();
        }
        out.valid = true;
    }

    void syncRenderPosesToCurrent() noexcept {
        captureRenderPose(curr_render_pose);
        prev_render_pose = curr_render_pose;
    }
    float target_steering_input = 0.0f;
    float current_steering_input = 0.0f;
    float steering_rise_rate_per_sec = 1.5f;
    float steering_return_rate_per_sec = 2.0f;
    float steering_full_authority_speed_mps = 2.0f;
    float steering_high_speed_mps = 14.0f;
    float steering_high_speed_scale = 0.25f;
    float target_drive_input = 0.0f;
    float current_forward_input = 0.0f;
    float current_brake_input = 0.0f;
    float target_hand_brake_input = 0.0f;
    float current_hand_brake_input = 0.0f;
    bool low_range_enabled = false;
    bool four_wheel_drive_enabled = false;
    bool diff_locks_enabled = false;
    float reverse_throttle_scale = 0.55f;
    float throttle_rise_rate_per_sec = 2.5f;
    float throttle_release_rate_per_sec = 4.0f;
    float brake_rate_per_sec = 5.0f;
    float direction_switch_speed_threshold_mps = 0.4f;
    float pre_simulation_move_speed_mps = 6.0f;
    float pre_simulation_yaw_speed_deg_per_sec = 90.0f;
    float rolling_resistance_coeff = 0.045f;
    float rolling_resistance_blend_speed_mps = 0.15f;
    float chassis_mass_kg = 1900.0f;
    bool has_started_simulation = false;
    bool placement_mode_active = true;
    std::optional<VehicleSuspensionConfig> initial_vehicle_config;

    bool runtime_acquired = false;
    offroad::world::TireTrackSystem* tire_track_system = nullptr;
    std::optional<offroad::world::TerrainData> terrain_data;
    ChassisBodyConfig chassis_config{};
    std::array<float, 4> wheel_radii{0.389f, 0.389f, 0.389f, 0.389f};
    std::array<float, 4> wheel_base_attachment_y{0.670f, 0.670f, 0.670f, 0.670f};
    std::array<float, 4> wheel_base_damping_ratio{0.78f, 0.78f, 0.78f, 0.78f};
    std::array<float, 4> wheel_sand_factor{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_snow_depth_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_snow_compaction{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_snow_wetness{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_belly_unload{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_longitudinal_force_n{0.0f, 0.0f, 0.0f, 0.0f};
    ForceBudgetTelemetry last_force_budget{};
    std::array<bool, 4> wheel_has_last_snow_carve{false, false, false, false};
    std::array<std::array<float, 2>, 4> wheel_last_snow_carve_xz{{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}}};
    bool snow_actively_plowing = false;
    bool snow_reverse_plowing = false;
    bool snow_underbody_stuck = false;
    float snow_bumper_pile_m3 = 0.0f;
    float snow_bumper_cutting_m = 0.0f;
    float snow_spray_speed_mps = 0.0f;
    std::array<float, 3> snow_corner_left_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> snow_corner_right_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> snow_spray_dir_left_xz{-0.85f, 0.0f, -0.52f};
    std::array<float, 3> snow_spray_dir_right_xz{0.85f, 0.0f, -0.52f};
    std::array<float, 4> wheel_extra_sinkage_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_own_sinkage_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_sinkage_m{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_dig_rate_mps{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<bool, 4> wheel_on_ice{false, false, false, false};
    std::array<bool, 4> wheel_submerged{false, false, false, false};
    std::array<bool, 4> wheel_frozen{false, false, false, false};
    std::array<float, 4> wheel_ice_entrapment{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_base_max_steer_rad{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_locked_steer_rad{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> wheel_locked_angle_rad{0.0f, 0.0f, 0.0f, 0.0f};
    bool chassis_submerged = false;
    float ice_entrapment = 0.0f;
    offroad::world::LagoonIceSystem* ice_system = nullptr;
    offroad::world::SnowAccumulationSystem* snow_system = nullptr;
    std::array<JPH::BodyID, 5> ice_support_pad_ids{};
    std::array<bool, 5> ice_pad_parked{true, true, true, true, true};
    bool has_pending_ice_break = false;
    std::array<float, 2> pending_ice_break_xz{0.0f, 0.0f};
    WaterPhysicsConfig water_config{};
    WaterInteractionSample water_interaction{};

    void destroyVehicleAndChassis() noexcept {
        if (tire_track_system) {
            tire_track_system->reset();
        }
        water_interaction = WaterInteractionSample{};
        wheel_sand_factor.fill(0.0f);
        wheel_snow_depth_m.fill(0.0f);
        wheel_snow_compaction.fill(0.0f);
        wheel_snow_wetness.fill(0.0f);
        wheel_belly_unload.fill(0.0f);
        wheel_has_last_snow_carve.fill(false);
        snow_actively_plowing = false;
        snow_reverse_plowing = false;
        snow_underbody_stuck = false;
        snow_bumper_pile_m3 = 0.0f;
        snow_bumper_cutting_m = 0.0f;
        snow_spray_speed_mps = 0.0f;
        wheel_extra_sinkage_m.fill(0.0f);
        wheel_own_sinkage_m.fill(0.0f);
        wheel_sinkage_m.fill(0.0f);
        wheel_dig_rate_mps.fill(0.0f);
        wheel_on_ice.fill(false);
        wheel_submerged.fill(false);
        wheel_frozen.fill(false);
        wheel_ice_entrapment.fill(0.0f);
        wheel_locked_steer_rad.fill(0.0f);
        wheel_locked_angle_rad.fill(0.0f);
        chassis_submerged = false;
        ice_entrapment = 0.0f;
        has_pending_ice_break = false;
        low_range_enabled = false;
        four_wheel_drive_enabled = false;
        diff_locks_enabled = false;
        prev_wheel_lengths.fill(0.0f);
        last_wheel_velocities.fill(0.0f);
        last_wheel_forces.fill(0.0f);
        has_prev_wheel_lengths = false;
        prev_chassis_vel = JPH::Vec3::sZero();
        has_prev_chassis_vel = false;
        last_lateral_accel_mps2 = 0.0f;
        last_substep_drive_force_xz = JPH::Vec3::sZero();
        smoothed_drive_force_xz = JPH::Vec3::sZero();
        {
            std::lock_guard<std::mutex> lock(tree_contact_mutex);
            pending_tree_contacts.clear();
        }
        prev_render_pose = RenderPoseSnapshot{};
        curr_render_pose = RenderPoseSnapshot{};
        target_steering_input = 0.0f;
        current_steering_input = 0.0f;
        target_drive_input = 0.0f;
        current_forward_input = 0.0f;
        current_brake_input = 0.0f;
        target_hand_brake_input = 0.0f;
        current_hand_brake_input = 0.0f;
        has_started_simulation = false;
        placement_mode_active = true;
        if (!physics_system) {
            return;
        }
        if (articulation_constraint) {
            physics_system->RemoveConstraint(articulation_constraint.GetPtr());
            articulation_constraint = nullptr;
        }
        articulation_group_filter = nullptr;
        is_articulated = false;
        is_tracked = false;
        track_linear_vel_mps.fill(0.0f);
        track_scroll_dist_m.fill(0.0f);
        track_ratio = {1.0f, 1.0f};
        track_wheel_forces.fill(0.0f);
        track_wheel_lengths.fill(0.0f);
        track_low_gear_hold = false;
        tracked_plow_drag_smooth_n = 0.0f;
        tracked_strip_has_anchor.fill(false);
        if (rear_vehicle_constraint) {
            physics_system->RemoveStepListener(rear_vehicle_constraint.GetPtr());
            physics_system->RemoveConstraint(rear_vehicle_constraint.GetPtr());
            rear_vehicle_constraint = nullptr;
        }
        if (vehicle_constraint) {
            physics_system->RemoveStepListener(vehicle_constraint.GetPtr());
            physics_system->RemoveConstraint(vehicle_constraint.GetPtr());
            vehicle_constraint = nullptr;
        }
        vehicle_collision_tester = nullptr;
        JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        if (!rear_chassis_body_id.IsInvalid()) {
            bodyInterface.RemoveBody(rear_chassis_body_id);
            bodyInterface.DestroyBody(rear_chassis_body_id);
            rear_chassis_body_id = JPH::BodyID();
        }
        if (!chassis_body_id.IsInvalid()) {
            bodyInterface.RemoveBody(chassis_body_id);
            bodyInterface.DestroyBody(chassis_body_id);
            chassis_body_id = JPH::BodyID();
        }
        for (std::size_t i = 0; i < ice_support_pad_ids.size(); ++i) {
            const JPH::BodyID padId = ice_support_pad_ids[i];
            if (!padId.IsInvalid() && !ice_pad_parked[i]) {
                bodyInterface.SetPosition(padId, JPH::RVec3(0.0, -1000.0, 0.0), JPH::EActivation::DontActivate);
                ice_pad_parked[i] = true;
            }
        }
    }

    void destroyStaticPropColliders() noexcept {
        if (!physics_system || static_prop_body_ids.empty()) {
            static_prop_body_ids.clear();
            return;
        }
        JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        for (const JPH::BodyID id : static_prop_body_ids) {
            if (!id.IsInvalid()) {
                bodyInterface.RemoveBody(id);
                bodyInterface.DestroyBody(id);
            }
        }
        static_prop_body_ids.clear();
    }

    void destroyDestructibleTrees() noexcept {
        {
            std::lock_guard<std::mutex> lock(tree_contact_mutex);
            pending_tree_contacts.clear();
        }
        pending_tree_uproot_events.clear();
        pending_tree_leaf_bursts.clear();
        if (!physics_system || destructible_trees.empty()) {
            destructible_trees.clear();
            return;
        }
        JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        for (auto& rec : destructible_trees) {
            if (!rec.body_id.IsInvalid()) {
                bodyInterface.RemoveBody(rec.body_id);
                bodyInterface.DestroyBody(rec.body_id);
                rec.body_id = JPH::BodyID();
            }
        }
        destructible_trees.clear();
    }

    static JPH::Quat computeTreeTiltRotation(
        float yawRad,
        const std::array<float, 3>& bendAxisXZ,
        float bendAngleRad
    ) noexcept {
        const JPH::Quat yawQ = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), yawRad);
        if (std::abs(bendAngleRad) <= 1.0e-6f) {
            return yawQ.Normalized();
        }
        JPH::Vec3 axis(bendAxisXZ[0], 0.0f, bendAxisXZ[2]);
        if (axis.LengthSq() <= 1.0e-8f) {
            axis = JPH::Vec3::sAxisX();
        } else {
            axis = axis.Normalized();
        }
        return (JPH::Quat::sRotation(axis, bendAngleRad) * yawQ).Normalized();
    }

    bool attachTreeBodyToWorld(DestructibleTreeRecord& rec, std::size_t treeIndex, std::string& error) {
        if (!physics_system || !rec.shape) {
            error = "Cannot attach destructible tree body: missing PhysicsSystem or shape.";
            return false;
        }
        JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        if (!rec.body_id.IsInvalid()) {
            bodyInterface.RemoveBody(rec.body_id);
            bodyInterface.DestroyBody(rec.body_id);
            rec.body_id = JPH::BodyID();
        }
        const JPH::Quat initRot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), rec.config.yaw_rad).Normalized();
        JPH::BodyCreationSettings bodySettings(
            rec.shape,
            JPH::RVec3(rec.config.world_position[0], rec.config.world_position[1], rec.config.world_position[2]),
            initRot,
            JPH::EMotionType::Static,
            Layers::NON_MOVING
        );
        bodySettings.mAllowDynamicOrKinematic = true;
        bodySettings.mFriction = rec.config.friction;
        bodySettings.mRestitution = rec.config.restitution;
        bodySettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        bodySettings.mMassPropertiesOverride.mMass = rec.config.mass_kg;
        bodySettings.mUserData = kUserDataTreeBase + static_cast<JPH::uint64>(treeIndex);

        const JPH::Body* body = bodyInterface.CreateBody(bodySettings);
        if (!body) {
            error = "Jolt CreateBody failed for destructible tree.";
            return false;
        }
        rec.body_id = body->GetID();
        bodyInterface.AddBody(rec.body_id, JPH::EActivation::DontActivate);
        rec.state = DestructibleTreeState::Standing;
        rec.root_integrity = 1.0f;
        rec.bend_angle_rad = 0.0f;
        rec.bend_angular_vel_rad_s = 0.0f;
        rec.permanent_lean_rad = 0.0f;
        rec.bend_axis_xz = {1.0f, 0.0f, 0.0f};
        rec.last_push_dir_xz = {0.0f, 0.0f, -1.0f};
        rec.tip_linear_vel_xz = {0.0f, 0.0f, 0.0f};
        rec.state_timer_s = 0.0f;
        rec.fade_alpha = 1.0f;
        rec.sink_offset_m = 0.0f;
        rec.active_push_contact = false;
        rec.downed_pos = rec.config.world_position;
        rec.downed_rot = initRot;
        rec.current_pos = rec.config.world_position;
        rec.current_rot = initRot;
        return true;
    }

    void uprootTreeToDynamic(
        DestructibleTreeRecord& rec,
        std::size_t treeIndex,
        const std::array<float, 3>& pushDirXZ,
        float impactImpulseNs,
        bool instantImpact
    ) noexcept {
        if (!physics_system || rec.body_id.IsInvalid()) {
            return;
        }
        if (rec.state != DestructibleTreeState::Standing &&
            rec.state != DestructibleTreeState::Bending) {
            return;
        }

        JPH::Vec3 pDir(pushDirXZ[0], 0.0f, pushDirXZ[2]);
        if (pDir.LengthSq() <= 1.0e-6f) {
            pDir = JPH::Vec3(0.0f, 0.0f, -1.0f);
        } else {
            pDir = pDir.Normalized();
        }
        const std::array<float, 3> axisXZ{pDir.GetZ(), 0.0f, -pDir.GetX()};
        rec.bend_axis_xz = axisXZ;
        rec.last_push_dir_xz = {pDir.GetX(), 0.0f, pDir.GetZ()};
        rec.root_integrity = 0.0f;
        rec.state = DestructibleTreeState::Falling;
        rec.state_timer_s = 0.0f;
        rec.active_push_contact = false;

        const JPH::Quat curRot = computeTreeTiltRotation(rec.config.yaw_rad, axisXZ, rec.bend_angle_rad);
        rec.current_pos = rec.config.world_position;
        rec.current_rot = curRot;

        const float tipSpeed = std::clamp(1.75f + impactImpulseNs / 7500.0f, 1.75f, 4.2f);
        const float pushSpeed = std::clamp(0.85f + impactImpulseNs / (rec.config.mass_kg * 7.5f), 0.85f, 5.5f);
        rec.bend_angular_vel_rad_s = std::max(rec.bend_angular_vel_rad_s, tipSpeed);
        rec.tip_linear_vel_xz = {pDir.GetX() * pushSpeed, 0.0f, pDir.GetZ() * pushSpeed};

        // Immediately disable vehicle collision on Falling so the vehicle never wedges or bounces on the fallen trunk.
        JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        bodyInterface.SetObjectLayer(rec.body_id, Layers::NO_COLLISION);
        bodyInterface.SetMotionType(rec.body_id, JPH::EMotionType::Static, JPH::EActivation::DontActivate);

        float impactSpeedMps = 0.0f;
        if (!chassis_body_id.IsInvalid()) {
            const JPH::Vec3 chVel = bodyInterface.GetLinearVelocity(chassis_body_id);
            const float horizSpeed = std::hypot(chVel.GetX(), chVel.GetZ());
            impactSpeedMps = std::max(0.0f, chVel.GetX() * pDir.GetX() + chVel.GetZ() * pDir.GetZ());
            if (instantImpact && horizSpeed > 0.15f && impactSpeedMps > 0.10f) {
                const float vDirX = chVel.GetX() / horizSpeed;
                const float vDirZ = chVel.GetZ() / horizSpeed;
                const float incomingMomentum = std::max(100.0f, chassis_mass_kg) * impactSpeedMps;
                const float massFrac = rec.config.mass_kg / (rec.config.mass_kg + std::max(100.0f, chassis_mass_kg));
                const float maxResistImp = std::min(
                    incomingMomentum * 0.15f,
                    incomingMomentum * massFrac * 1.25f
                );
                const float breakImp = std::min(
                    std::min(impactImpulseNs * 0.50f, rec.config.uproot_impulse_ns * 0.48f),
                    maxResistImp
                );
                if (breakImp > 1.0f) {
                    bodyInterface.AddImpulse(
                        chassis_body_id,
                        JPH::Vec3(-vDirX * breakImp, 0.0f, -vDirZ * breakImp)
                    );
                }
            }
        }

        const JPH::Vec3 crownOffset = curRot * JPH::Vec3(0.0f, rec.config.crown_height_m, 0.0f);
        TreeUprootEvent uprootEv{};
        uprootEv.tree_index = treeIndex;
        uprootEv.base_position = rec.config.world_position;
        uprootEv.crown_position = {
            rec.config.world_position[0] + crownOffset.GetX(),
            rec.config.world_position[1] + crownOffset.GetY(),
            rec.config.world_position[2] + crownOffset.GetZ()
        };
        uprootEv.push_dir_xz = {pDir.GetX(), 0.0f, pDir.GetZ()};
        uprootEv.yaw_rad = rec.config.yaw_rad;
        uprootEv.initial_bend_angle_rad = rec.bend_angle_rad;
        uprootEv.initial_tip_angular_vel_rad_s = rec.bend_angular_vel_rad_s;
        uprootEv.impact_impulse_ns = impactImpulseNs;
        uprootEv.uproot_impulse_ns = rec.config.uproot_impulse_ns;
        uprootEv.impact_height_local_m = std::clamp(chassis_config.front_bumper_bottom_y + 0.30f, 0.35f, 1.25f);
        uprootEv.impact_speed_mps = impactSpeedMps;
        uprootEv.instant_impact = instantImpact;
        pending_tree_uproot_events.push_back(uprootEv);

        if (rec.leaf_burst_cooldown_s <= 0.0f && (impactSpeedMps >= 1.2f || impactImpulseNs >= 800.0f)) {
            TreeImpactLeafBurstEvent burstEv{};
            burstEv.tree_index = treeIndex;
            burstEv.push_dir_xz = {pDir.GetX(), 0.0f, pDir.GetZ()};
            burstEv.impact_speed_mps = std::max(impactSpeedMps, impactImpulseNs / std::max(1.0f, chassis_mass_kg * 0.45f));
            burstEv.horiz_impulse_ns = impactImpulseNs;
            pending_tree_leaf_bursts.push_back(burstEv);
            rec.leaf_burst_cooldown_s = 0.55f;
        }
    }

    ~Impl() {
        // Non-owning observer pointers must not be dereferenced during destruction.
        tire_track_system = nullptr;
        ice_system = nullptr;
        snow_system = nullptr;
        if (physics_system) {
            physics_system->SetContactListener(nullptr);
            destroyVehicleAndChassis();
            destroyStaticPropColliders();
            destroyDestructibleTrees();
            JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
            for (std::size_t i = 0; i < ice_support_pad_ids.size(); ++i) {
                JPH::BodyID& padId = ice_support_pad_ids[i];
                if (!padId.IsInvalid()) {
                    bodyInterface.RemoveBody(padId);
                    bodyInterface.DestroyBody(padId);
                    padId = JPH::BodyID();
                }
                ice_pad_parked[i] = true;
            }
            if (!terrain_body_id.IsInvalid()) {
                bodyInterface.RemoveBody(terrain_body_id);
                bodyInterface.DestroyBody(terrain_body_id);
                terrain_body_id = JPH::BodyID();
            }
            physics_system.reset();
        }
        job_system.reset();
        temp_allocator.reset();
        if (runtime_acquired) {
            releaseJoltRuntime();
            runtime_acquired = false;
        }
    }
};

std::optional<PhysicsWorld> PhysicsWorld::create(
    const PhysicsConfig& config,
    std::string& error
) {
    if (!std::isfinite(config.fixed_timestep_seconds) || config.fixed_timestep_seconds <= 0.0f) {
        error = "PhysicsConfig fixed_timestep_seconds must be finite and > 0.";
        return std::nullopt;
    }
    if (!std::isfinite(config.max_frame_delta_seconds) || config.max_frame_delta_seconds <= 0.0f) {
        error = "PhysicsConfig max_frame_delta_seconds must be finite and > 0.";
        return std::nullopt;
    }
    if (config.max_substeps_per_frame == 0) {
        error = "PhysicsConfig max_substeps_per_frame must be > 0.";
        return std::nullopt;
    }

    auto impl = std::make_unique<Impl>();
    impl->config = config;
    impl->paused = config.start_paused;

    acquireJoltRuntime();
    impl->runtime_acquired = true;

    constexpr JPH::uint cTempAllocatorBytes = 10 * 1024 * 1024;
    impl->temp_allocator = std::make_unique<JPH::TempAllocatorImpl>(cTempAllocatorBytes);

    const unsigned hwThreads = std::thread::hardware_concurrency();
    const int workerCount = std::max(1, static_cast<int>(hwThreads > 1 ? hwThreads - 1 : 1));
    impl->job_system = std::make_unique<JPH::JobSystemThreadPool>(
        JPH::cMaxPhysicsJobs,
        JPH::cMaxPhysicsBarriers,
        workerCount
    );

    constexpr JPH::uint cMaxBodies = 1024;
    constexpr JPH::uint cNumBodyMutexes = 0;
    constexpr JPH::uint cMaxBodyPairs = 1024;
    constexpr JPH::uint cMaxContactConstraints = 1024;

    impl->physics_system = std::make_unique<JPH::PhysicsSystem>();
    impl->physics_system->Init(
        cMaxBodies,
        cNumBodyMutexes,
        cMaxBodyPairs,
        cMaxContactConstraints,
        impl->broad_phase_layer_interface,
        impl->object_vs_broad_phase_filter,
        impl->object_vs_object_filter
    );

    impl->physics_system->SetGravity(
        JPH::Vec3(config.gravity[0], config.gravity[1], config.gravity[2])
    );
    impl->tree_contact_listener.owner = impl.get();
    impl->physics_system->SetContactListener(&impl->tree_contact_listener);

    error.clear();
    return PhysicsWorld(std::move(impl));
}

PhysicsWorld::PhysicsWorld(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

PhysicsWorld::~PhysicsWorld() = default;

PhysicsWorld::PhysicsWorld(PhysicsWorld&& other) noexcept = default;
PhysicsWorld& PhysicsWorld::operator=(PhysicsWorld&& other) noexcept = default;

bool PhysicsWorld::createTerrainCollider(
    const offroad::world::TerrainData& terrain,
    std::string& error
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create terrain collider: PhysicsWorld is not initialized.";
        return false;
    }
    if (!terrain.isValid()) {
        error = "Cannot create terrain collider: TerrainData is invalid.";
        return false;
    }
    if (terrain.config.sample_count_x != terrain.config.sample_count_z) {
        error = "Cannot create terrain collider: Jolt HeightFieldShape requires square grid (sample_count_x == sample_count_z).";
        return false;
    }

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    if (!impl_->terrain_body_id.IsInvalid()) {
        bodyInterface.RemoveBody(impl_->terrain_body_id);
        bodyInterface.DestroyBody(impl_->terrain_body_id);
        impl_->terrain_body_id = JPH::BodyID();
    }

    const JPH::Vec3 offset(terrain.config.origin_x, 0.0f, terrain.config.origin_z);
    const JPH::Vec3 scale(terrain.config.cell_size, 1.0f, terrain.config.cell_size);
    const JPH::uint32 sampleCount = terrain.config.sample_count_x;

    JPH::HeightFieldShapeSettings heightFieldSettings(
        terrain.heights.data(),
        offset,
        scale,
        sampleCount
    );
    heightFieldSettings.SetEmbedded();

    const JPH::ShapeSettings::ShapeResult shapeResult = heightFieldSettings.Create();
    if (shapeResult.HasError()) {
        error = std::string("Jolt HeightFieldShape creation failed: ") + shapeResult.GetError().c_str();
        return false;
    }

    JPH::BodyCreationSettings bodySettings(
        shapeResult.Get(),
        JPH::RVec3::sZero(),
        JPH::Quat::sIdentity(),
        JPH::EMotionType::Static,
        Layers::NON_MOVING
    );
    bodySettings.mFriction = 0.68f;
    bodySettings.mRestitution = 0.0f;

    const JPH::Body* terrainBody = bodyInterface.CreateBody(bodySettings);
    if (!terrainBody) {
        error = "Jolt CreateBody failed for terrain collider.";
        return false;
    }

    impl_->terrain_body_id = terrainBody->GetID();
    impl_->terrain_data = terrain;
    bodyInterface.AddBody(impl_->terrain_body_id, JPH::EActivation::DontActivate);
    impl_->physics_system->OptimizeBroadPhase();

    error.clear();
    return true;
}

bool PhysicsWorld::createChassisBody(
    const ChassisBodyConfig& config,
    std::string& error
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create chassis body: PhysicsWorld is not initialized.";
        return false;
    }
    if (config.half_extents[0] <= 0.0f || config.half_extents[1] <= 0.0f || config.half_extents[2] <= 0.0f) {
        error = "Cannot create chassis body: half_extents must all be > 0.";
        return false;
    }
    if (!std::isfinite(config.mass_kg) || config.mass_kg <= 0.0f) {
        error = "Cannot create chassis body: mass_kg must be finite and > 0.";
        return false;
    }

    impl_->destroyVehicleAndChassis();
    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();

    JPH::RefConst<JPH::Shape> finalShape;
    if (!config.colliders.empty()) {
        JPH::RefConst<JPH::Shape> compoundOrSingle;
        if (!buildJoltShapeFromColliders(config.colliders, false, compoundOrSingle, error)) {
            return false;
        }
        const JPH::Vec3 innerCom = compoundOrSingle->GetCenterOfMass();
        const JPH::Vec3 targetCom(0.0f, config.com_offset_y, 0.0f);
        JPH::OffsetCenterOfMassShapeSettings comSettings(targetCom - innerCom, compoundOrSingle.GetPtr());
        comSettings.SetEmbedded();
        const JPH::ShapeSettings::ShapeResult comResult = comSettings.Create();
        if (comResult.HasError()) {
            error = std::string("Jolt chassis CoM shape creation failed: ") + comResult.GetError().c_str();
            return false;
        }
        finalShape = comResult.Get();
    } else {
        auto* boxSettings = new JPH::BoxShapeSettings(
            JPH::Vec3(config.half_extents[0], config.half_extents[1], config.half_extents[2])
        );
        auto* translatedSettings = new JPH::RotatedTranslatedShapeSettings(
            JPH::Vec3(0.0f, config.center_offset_y, 0.0f),
            JPH::Quat::sIdentity(),
            boxSettings
        );
        JPH::OffsetCenterOfMassShapeSettings shapeSettings(
            JPH::Vec3(0.0f, config.com_offset_y - config.center_offset_y, 0.0f),
            translatedSettings
        );
        shapeSettings.SetEmbedded();

        const JPH::ShapeSettings::ShapeResult shapeResult = shapeSettings.Create();
        if (shapeResult.HasError()) {
            error = std::string("Jolt chassis shape creation failed: ") + shapeResult.GetError().c_str();
            return false;
        }
        finalShape = shapeResult.Get();
    }

    JPH::BodyCreationSettings bodySettings(
        finalShape,
        JPH::RVec3(config.initial_position[0], config.initial_position[1], config.initial_position[2]),
        JPH::Quat::sIdentity(),
        JPH::EMotionType::Dynamic,
        Layers::MOVING
    );
    bodySettings.mFriction = config.friction;
    bodySettings.mRestitution = config.restitution;
    bodySettings.mLinearDamping = 0.14f;
    bodySettings.mAngularDamping = 0.25f;
    bodySettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bodySettings.mMassPropertiesOverride.mMass = config.mass_kg;
    bodySettings.mUserData = kUserDataChassis;

    const JPH::Body* chassisBody = bodyInterface.CreateBody(bodySettings);
    if (!chassisBody) {
        error = "Jolt CreateBody failed for vehicle chassis.";
        return false;
    }

    impl_->chassis_body_id = chassisBody->GetID();
    impl_->chassis_config = config;
    bodyInterface.AddBody(impl_->chassis_body_id, JPH::EActivation::Activate);
    impl_->physics_system->OptimizeBroadPhase();

    error.clear();
    return true;
}

bool PhysicsWorld::createSuspendedVehicle(
    const VehicleSuspensionConfig& config,
    std::string& error
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create suspended vehicle: PhysicsWorld is not initialized.";
        return false;
    }

    for (std::size_t i = 0; i < config.wheels.size(); ++i) {
        const auto& w = config.wheels[i];
        if (!std::isfinite(w.radius) || w.radius <= 0.0f ||
            !std::isfinite(w.width) || w.width <= 0.0f) {
            error = "Cannot create suspended vehicle: wheel radius and width must be > 0.";
            return false;
        }
        if (!std::isfinite(w.suspension_min_length) || !std::isfinite(w.suspension_max_length) ||
            w.suspension_min_length < 0.0f || w.suspension_max_length <= w.suspension_min_length) {
            error = "Cannot create suspended vehicle: invalid suspension travel range.";
            return false;
        }
        if (!std::isfinite(w.spring_frequency_hz) || w.spring_frequency_hz <= 0.0f ||
            !std::isfinite(w.spring_damping_ratio) || w.spring_damping_ratio < 0.0f) {
            error = "Cannot create suspended vehicle: invalid spring frequency or damping.";
            return false;
        }
        if (!std::isfinite(w.max_steer_angle_deg) || w.max_steer_angle_deg < 0.0f ||
            w.max_steer_angle_deg > 70.0f) {
            error = "Cannot create suspended vehicle: invalid max steer angle.";
            return false;
        }
        if (!std::isfinite(w.max_brake_torque_nm) || w.max_brake_torque_nm < 0.0f ||
            !std::isfinite(w.max_hand_brake_torque_nm) || w.max_hand_brake_torque_nm < 0.0f) {
            error = "Cannot create suspended vehicle: invalid brake torque.";
            return false;
        }
    }
    if (!std::isfinite(config.steering_rise_rate_per_sec) || config.steering_rise_rate_per_sec <= 0.0f ||
        !std::isfinite(config.steering_return_rate_per_sec) || config.steering_return_rate_per_sec <= 0.0f) {
        error = "Cannot create suspended vehicle: invalid steering rate.";
        return false;
    }
    if (!std::isfinite(config.pre_simulation_move_speed_mps) || config.pre_simulation_move_speed_mps <= 0.0f ||
        !std::isfinite(config.pre_simulation_yaw_speed_deg_per_sec) || config.pre_simulation_yaw_speed_deg_per_sec <= 0.0f) {
        error = "Cannot create suspended vehicle: invalid pre-simulation move or yaw speed.";
        return false;
    }
    if (!std::isfinite(config.rolling_resistance_coeff) || config.rolling_resistance_coeff < 0.0f ||
        !std::isfinite(config.rolling_resistance_blend_speed_mps) || config.rolling_resistance_blend_speed_mps <= 0.0f) {
        error = "Cannot create suspended vehicle: invalid rolling resistance configuration.";
        return false;
    }
    if (!std::isfinite(config.front_anti_roll_bar_stiffness_nm) || config.front_anti_roll_bar_stiffness_nm < 0.0f ||
        !std::isfinite(config.rear_anti_roll_bar_stiffness_nm) || config.rear_anti_roll_bar_stiffness_nm < 0.0f) {
        error = "Cannot create suspended vehicle: invalid anti-roll bar stiffness.";
        return false;
    }

    if (config.is_tracked) {
        if (!createChassisBody(config.chassis, error)) {
            return false;
        }
        JPH::VehicleConstraintSettings tvSettings;
        tvSettings.mUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
        tvSettings.mForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
        tvSettings.mMaxPitchRollAngle = JPH::JPH_PI;
        tvSettings.mWheels.reserve(12);
        for (std::size_t i = 0; i < 12; ++i) {
            const auto& wc = config.wheels[0];
            auto* wtv = new JPH::WheelSettingsTV();
            wtv->mPosition = JPH::Vec3(
                config.track_wheel_positions[i][0],
                config.track_wheel_positions[i][1],
                config.track_wheel_positions[i][2]
            );
            wtv->mSuspensionDirection = JPH::Vec3(0.0f, -1.0f, 0.0f);
            wtv->mSteeringAxis = JPH::Vec3(0.0f, 1.0f, 0.0f);
            wtv->mWheelUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
            wtv->mWheelForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
            wtv->mSuspensionMinLength = wc.suspension_min_length;
            wtv->mSuspensionMaxLength = wc.suspension_max_length;
            wtv->mSuspensionSpring = JPH::SpringSettings(
                JPH::ESpringMode::FrequencyAndDamping,
                wc.spring_frequency_hz,
                wc.spring_damping_ratio
            );
            wtv->mRadius = wc.radius;
            wtv->mWidth = config.track_width_m;
            wtv->mLongitudinalFriction = 0.95f;
            wtv->mLateralFriction = 0.70f;
            tvSettings.mWheels.push_back(wtv);
        }

        auto* tvCtrl = new JPH::TrackedVehicleControllerSettings();
        tvCtrl->mEngine.mMaxTorque = config.engine_max_torque_nm;
        tvCtrl->mEngine.mMinRPM = config.engine_min_rpm;
        tvCtrl->mEngine.mMaxRPM = config.engine_max_rpm;
        tvCtrl->mEngine.mInertia = 3.0f;
        tvCtrl->mEngine.mNormalizedTorque.Clear();
        tvCtrl->mEngine.mNormalizedTorque.AddPoint(0.0f, 0.80f);
        tvCtrl->mEngine.mNormalizedTorque.AddPoint(0.45f, 1.0f);
        tvCtrl->mEngine.mNormalizedTorque.AddPoint(1.0f, 0.82f);

        tvCtrl->mTransmission.mMode = JPH::ETransmissionMode::Auto;
        tvCtrl->mTransmission.mGearRatios = {
            config.base_first_gear_ratio,
            config.forward_gear_ratios[1],
            config.forward_gear_ratios[2],
            config.forward_gear_ratios[3],
            config.forward_gear_ratios[4]
        };
        tvCtrl->mTransmission.mReverseGearRatios = { config.base_reverse_gear_ratio };
        tvCtrl->mTransmission.mSwitchTime = 0.25f;
        tvCtrl->mTransmission.mClutchReleaseTime = 0.20f;
        tvCtrl->mTransmission.mSwitchLatency = 0.40f;
        tvCtrl->mTransmission.mShiftUpRPM = config.shift_up_rpm;
        tvCtrl->mTransmission.mShiftDownRPM = config.shift_down_rpm;
        tvCtrl->mTransmission.mClutchStrength = 45.0f;

        for (int side = 0; side < 2; ++side) {
            auto& track = tvCtrl->mTracks[side];
            const JPH::uint base = static_cast<JPH::uint>(side * 6);
            track.mDrivenWheel = base;
            track.mWheels = { base, base + 1, base + 2, base + 3, base + 4, base + 5 };
            track.mInertia = 180.0f;
            track.mAngularDamping = 0.15f;
            track.mMaxBrakeTorque = config.wheels[0].max_brake_torque_nm;
            track.mDifferentialRatio = 4.5f;
        }
        tvSettings.mController = tvCtrl;

        JPH::VehicleConstraint* constraint = nullptr;
        {
            JPH::BodyLockWrite bodyLock(
                impl_->physics_system->GetBodyLockInterface(),
                impl_->chassis_body_id
            );
            if (!bodyLock.Succeeded()) {
                error = "Failed to lock chassis body when creating TrackedVehicleController.";
                return false;
            }
            constraint = new JPH::VehicleConstraint(bodyLock.GetBody(), tvSettings);
        }
        impl_->wheel_body_filter.owner = impl_.get();
        auto* collisionTester = new JPH::VehicleCollisionTesterCastCylinder(Layers::MOVING);
        collisionTester->SetBodyFilter(&impl_->wheel_body_filter);
        constraint->SetVehicleCollisionTester(collisionTester);

        impl_->vehicle_collision_tester = collisionTester;
        impl_->vehicle_constraint = constraint;
        impl_->is_tracked = true;
        impl_->track_linear_vel_mps.fill(0.0f);
        impl_->track_scroll_dist_m.fill(0.0f);
        impl_->track_ratio = {1.0f, 1.0f};
        impl_->track_wheel_forces.fill(0.0f);
        impl_->track_wheel_lengths.fill(0.0f);
        impl_->track_wheel_radius_m = config.wheels[0].radius;
        impl_->track_gauge_half_x_m = config.track_gauge_half_x_m;
        impl_->track_width_m = config.track_width_m;
        impl_->track_contact_length_m = config.track_contact_length_m;

        impl_->physics_system->AddConstraint(constraint);
        impl_->physics_system->AddStepListener(constraint);

        impl_->prev_wheel_lengths.fill(0.0f);
        impl_->last_wheel_velocities.fill(0.0f);
        impl_->last_wheel_forces.fill(0.0f);
        impl_->has_prev_wheel_lengths = false;
        impl_->prev_chassis_vel = JPH::Vec3::sZero();
        impl_->has_prev_chassis_vel = false;
        impl_->last_lateral_accel_mps2 = 0.0f;
        impl_->target_steering_input = 0.0f;
        impl_->current_steering_input = 0.0f;
        impl_->target_drive_input = 0.0f;
        impl_->current_forward_input = 0.0f;
        impl_->current_brake_input = 0.0f;
        impl_->target_hand_brake_input = 0.0f;
        impl_->current_hand_brake_input = 0.0f;
        impl_->steering_rise_rate_per_sec = config.steering_rise_rate_per_sec;
        impl_->steering_return_rate_per_sec = config.steering_return_rate_per_sec;
        impl_->steering_full_authority_speed_mps = config.steering_full_authority_speed_mps;
        impl_->steering_high_speed_mps = config.steering_high_speed_mps;
        impl_->steering_high_speed_scale = config.steering_high_speed_scale;
        impl_->reverse_throttle_scale = config.reverse_throttle_scale;
        impl_->throttle_rise_rate_per_sec = config.throttle_rise_rate_per_sec;
        impl_->throttle_release_rate_per_sec = config.throttle_release_rate_per_sec;
        impl_->brake_rate_per_sec = config.brake_rate_per_sec;
        impl_->direction_switch_speed_threshold_mps = config.direction_switch_speed_threshold_mps;
        impl_->pre_simulation_move_speed_mps = config.pre_simulation_move_speed_mps;
        impl_->pre_simulation_yaw_speed_deg_per_sec = config.pre_simulation_yaw_speed_deg_per_sec;
        impl_->rolling_resistance_coeff = config.rolling_resistance_coeff;
        impl_->rolling_resistance_blend_speed_mps = config.rolling_resistance_blend_speed_mps;
        impl_->chassis_mass_kg = config.chassis.mass_kg;
        impl_->chassis_config = config.chassis;
        for (std::size_t i = 0; i < 4; ++i) {
            impl_->wheel_radii[i] = config.wheels[i].radius;
            impl_->wheel_base_attachment_y[i] = config.wheels[i].attachment_position[1];
            impl_->wheel_base_damping_ratio[i] = config.wheels[i].spring_damping_ratio;
            impl_->wheel_base_max_steer_rad[i] = 0.0f;
        }
        impl_->wheel_frozen.fill(false);
        impl_->wheel_ice_entrapment.fill(0.0f);
        impl_->wheel_locked_steer_rad.fill(0.0f);
        impl_->wheel_locked_angle_rad.fill(0.0f);
        impl_->has_started_simulation = false;
        impl_->placement_mode_active = impl_->paused;
        impl_->four_wheel_drive_enabled = true;
        impl_->diff_locks_enabled = true;
        impl_->initial_vehicle_config = config;
        impl_->syncRenderPosesToCurrent();
        error.clear();
        return true;
    }

    if (config.is_articulated) {
        impl_->destroyVehicleAndChassis();
        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        std::vector<offroad::assets::AssetColliderPart> frontColliders;
        std::vector<offroad::assets::AssetColliderPart> rearColliders;
        for (const auto& part : config.chassis.colliders) {
            if (part.node_name.find("Rear") != std::string::npos) {
                rearColliders.push_back(part);
            } else {
                frontColliders.push_back(part);
            }
        }
        if (frontColliders.empty() || rearColliders.empty()) {
            error = "Cannot create articulated vehicle: GLB colliders must contain front and rear parts.";
            return false;
        }
        auto makeBodyShape = [&](const std::vector<offroad::assets::AssetColliderPart>& parts,
                                 float comY,
                                 JPH::RefConst<JPH::Shape>& outShape) -> bool {
            JPH::RefConst<JPH::Shape> compound;
            if (!buildJoltShapeFromColliders(parts, false, compound, error)) {
                return false;
            }
            const JPH::Vec3 innerCom = compound->GetCenterOfMass();
            const JPH::Vec3 targetCom(innerCom.GetX(), comY, innerCom.GetZ());
            JPH::OffsetCenterOfMassShapeSettings comSettings(targetCom - innerCom, compound.GetPtr());
            comSettings.SetEmbedded();
            const JPH::ShapeSettings::ShapeResult res = comSettings.Create();
            if (res.HasError()) {
                error = std::string("Jolt articulated CoM shape creation failed: ") + res.GetError().c_str();
                return false;
            }
            outShape = res.Get();
            return true;
        };
        JPH::RefConst<JPH::Shape> frontShape;
        JPH::RefConst<JPH::Shape> rearShape;
        if (!makeBodyShape(frontColliders, config.chassis.com_offset_y, frontShape) ||
            !makeBodyShape(rearColliders, config.chassis.com_offset_y, rearShape)) {
            return false;
        }

        // Disable self-collision between Front and Rear articulated bodies via GroupFilterTable
        auto* groupFilter = new JPH::GroupFilterTable(2);
        groupFilter->DisableCollision(0, 1);
        impl_->articulation_group_filter = groupFilter;

        const JPH::RVec3 initPos(
            config.chassis.initial_position[0],
            config.chassis.initial_position[1],
            config.chassis.initial_position[2]
        );
        const float frontMass = config.chassis.mass_kg * 0.60f;
        const float rearMass = config.chassis.mass_kg * 0.40f;

        JPH::BodyCreationSettings frontSettings(
            frontShape, initPos, JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic, Layers::MOVING
        );
        frontSettings.mFriction = config.chassis.friction;
        frontSettings.mRestitution = config.chassis.restitution;
        frontSettings.mLinearDamping = 0.14f;
        frontSettings.mAngularDamping = 0.25f;
        frontSettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        frontSettings.mMassPropertiesOverride.mMass = frontMass;
        frontSettings.mCollisionGroup = JPH::CollisionGroup(groupFilter, 1u, 0u);
        frontSettings.mUserData = kUserDataChassis;

        JPH::BodyCreationSettings rearSettings(
            rearShape, initPos, JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic, Layers::MOVING
        );
        rearSettings.mFriction = config.chassis.friction;
        rearSettings.mRestitution = config.chassis.restitution;
        rearSettings.mLinearDamping = 0.14f;
        rearSettings.mAngularDamping = 0.25f;
        rearSettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        rearSettings.mMassPropertiesOverride.mMass = rearMass;
        rearSettings.mCollisionGroup = JPH::CollisionGroup(groupFilter, 1u, 1u);
        rearSettings.mUserData = kUserDataChassis;

        JPH::Body* frontBody = bodyInterface.CreateBody(frontSettings);
        JPH::Body* rearBody = bodyInterface.CreateBody(rearSettings);
        if (!frontBody || !rearBody) {
            error = "Jolt CreateBody failed for articulated vehicle bodies.";
            if (frontBody) bodyInterface.DestroyBody(frontBody->GetID());
            if (rearBody) bodyInterface.DestroyBody(rearBody->GetID());
            return false;
        }
        impl_->chassis_body_id = frontBody->GetID();
        impl_->rear_chassis_body_id = rearBody->GetID();
        impl_->chassis_config = config.chassis;
        impl_->is_articulated = true;
        impl_->max_articulation_steer_rad = JPH::DegreesToRadians(std::max(1.0f, config.max_articulation_steer_deg));
        impl_->max_articulation_roll_rad = JPH::DegreesToRadians(std::max(1.0f, config.max_articulation_roll_deg));
        impl_->articulation_hinge_y_m = config.hinge_y_m;
        bodyInterface.AddBody(impl_->chassis_body_id, JPH::EActivation::Activate);
        bodyInterface.AddBody(impl_->rear_chassis_body_id, JPH::EActivation::Activate);

        // Two-axis central articulation hinge at (0, hinge_y_m, 0):
        //   Translations X, Y, Z: Fixed
        //   RotationX (around mAxisX = (0, 0, -1) forward): longitudinal roll twist ±16 deg
        //   RotationY (around mAxisY = (0, 1, 0) up): hydraulic steering yaw ±35 deg
        //   RotationZ (around mAxisX x mAxisY = (1, 0, 0) right): pitch Fixed
        JPH::SixDOFConstraintSettings jointSettings;
        jointSettings.mSpace = JPH::EConstraintSpace::WorldSpace;
        jointSettings.mPosition1 = initPos + JPH::Vec3(0.0f, config.hinge_y_m, 0.0f);
        jointSettings.mPosition2 = jointSettings.mPosition1;
        jointSettings.mAxisX1 = JPH::Vec3(0.0f, 0.0f, -1.0f);
        jointSettings.mAxisY1 = JPH::Vec3(0.0f, 1.0f, 0.0f);
        jointSettings.mAxisX2 = JPH::Vec3(0.0f, 0.0f, -1.0f);
        jointSettings.mAxisY2 = JPH::Vec3(0.0f, 1.0f, 0.0f);
        jointSettings.mSwingType = JPH::ESwingType::Cone;
        jointSettings.MakeFixedAxis(JPH::SixDOFConstraintSettings::EAxis::TranslationX);
        jointSettings.MakeFixedAxis(JPH::SixDOFConstraintSettings::EAxis::TranslationY);
        jointSettings.MakeFixedAxis(JPH::SixDOFConstraintSettings::EAxis::TranslationZ);
        jointSettings.SetLimitedAxis(
            JPH::SixDOFConstraintSettings::EAxis::RotationX,
            -impl_->max_articulation_roll_rad,
            impl_->max_articulation_roll_rad
        );
        jointSettings.SetLimitedAxis(
            JPH::SixDOFConstraintSettings::EAxis::RotationY,
            -impl_->max_articulation_steer_rad,
            impl_->max_articulation_steer_rad
        );
        jointSettings.MakeFixedAxis(JPH::SixDOFConstraintSettings::EAxis::RotationZ);
        // Gentle roll centering spring so flat ground stays level while bumps twist freely
        jointSettings.mMotorSettings[JPH::SixDOFConstraintSettings::EAxis::RotationX] =
            JPH::MotorSettings(0.9f, 0.85f);
        // Stiff, critically damped hydraulic steering cylinder on yaw axis
        jointSettings.mMotorSettings[JPH::SixDOFConstraintSettings::EAxis::RotationY] =
            JPH::MotorSettings(6.0f, 1.0f);

        auto* joint = static_cast<JPH::SixDOFConstraint*>(jointSettings.Create(*frontBody, *rearBody));
        if (!joint) {
            error = "Failed to create Jolt SixDOFConstraint for articulated vehicle.";
            return false;
        }
        joint->SetMotorState(JPH::SixDOFConstraintSettings::EAxis::RotationX, JPH::EMotorState::Position);
        joint->SetMotorState(JPH::SixDOFConstraintSettings::EAxis::RotationY, JPH::EMotorState::Position);
        joint->SetTargetOrientationCS(JPH::Quat::sIdentity());
        impl_->articulation_constraint = joint;
        impl_->physics_system->AddConstraint(joint);
        impl_->physics_system->OptimizeBroadPhase();
    } else {
        if (!createChassisBody(config.chassis, error)) {
            return false;
        }
    }

    JPH::VehicleConstraintSettings vehicleSettings;
    vehicleSettings.mUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
    vehicleSettings.mForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
    vehicleSettings.mMaxPitchRollAngle = JPH::JPH_PI;

    auto buildWheelSettings = [&](std::size_t i) -> JPH::WheelSettingsWV* {
        const auto& wc = config.wheels[i];
        auto* wheel = new JPH::WheelSettingsWV();
        wheel->mPosition = JPH::Vec3(
            wc.attachment_position[0],
            wc.attachment_position[1],
            wc.attachment_position[2]
        );
        wheel->mSuspensionDirection = JPH::Vec3(0.0f, -1.0f, 0.0f);
        wheel->mSteeringAxis = JPH::Vec3(0.0f, 1.0f, 0.0f);
        wheel->mWheelUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
        wheel->mWheelForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
        wheel->mSuspensionMinLength = wc.suspension_min_length;
        wheel->mSuspensionMaxLength = wc.suspension_max_length;
        wheel->mSuspensionSpring = JPH::SpringSettings(
            JPH::ESpringMode::FrequencyAndDamping,
            wc.spring_frequency_hz,
            wc.spring_damping_ratio
        );
        wheel->mRadius = wc.radius;
        wheel->mWidth = wc.width;
        wheel->mMaxSteerAngle = config.is_articulated ? 0.0f : JPH::DegreesToRadians(wc.max_steer_angle_deg);
        wheel->mMaxBrakeTorque = wc.max_brake_torque_nm;
        wheel->mMaxHandBrakeTorque = wc.max_hand_brake_torque_nm;
        // Realistic rotational inertia for heavy off-road wheels prevents single-step spin spikes/reversals
        wheel->mInertia = std::max(0.5f, config.wheel_inertia);
        wheel->mAngularDamping = 0.5f;

        // Progressive off-road longitudinal friction curve (X = slip ratio, Y = friction).
        wheel->mLongitudinalFriction.Clear();
        wheel->mLongitudinalFriction.Reserve(4);
        wheel->mLongitudinalFriction.AddPoint(0.0f, 0.0f);
        wheel->mLongitudinalFriction.AddPoint(0.10f, 0.90f);
        wheel->mLongitudinalFriction.AddPoint(0.28f, 0.74f);
        wheel->mLongitudinalFriction.AddPoint(0.80f, 0.58f);

        // Progressive off-road lateral friction curve (X = slip angle in degrees, Y = friction).
        wheel->mLateralFriction.Clear();
        wheel->mLateralFriction.Reserve(4);
        wheel->mLateralFriction.AddPoint(0.0f, 0.0f);
        if (i < 2) {
            wheel->mLateralFriction.AddPoint(7.5f, 0.78f);
            wheel->mLateralFriction.AddPoint(16.0f, 0.66f);
            wheel->mLateralFriction.AddPoint(35.0f, 0.50f);
        } else {
            wheel->mLateralFriction.AddPoint(7.0f, 0.76f);
            wheel->mLateralFriction.AddPoint(15.0f, 0.62f);
            wheel->mLateralFriction.AddPoint(35.0f, 0.46f);
        }
        return wheel;
    };

    const std::size_t frontWheelCount = config.is_articulated ? 2u : config.wheels.size();
    vehicleSettings.mWheels.reserve(frontWheelCount);
    for (std::size_t i = 0; i < frontWheelCount; ++i) {
        vehicleSettings.mWheels.push_back(buildWheelSettings(i));
    }

    if (config.front_anti_roll_bar_stiffness_nm > 0.0f) {
        JPH::VehicleAntiRollBar frontBar;
        frontBar.mLeftWheel = 0;
        frontBar.mRightWheel = 1;
        frontBar.mStiffness = config.front_anti_roll_bar_stiffness_nm;
        vehicleSettings.mAntiRollBars.push_back(frontBar);
    }
    if (!config.is_articulated && config.rear_anti_roll_bar_stiffness_nm > 0.0f) {
        JPH::VehicleAntiRollBar rearBar;
        rearBar.mLeftWheel = 2;
        rearBar.mRightWheel = 3;
        rearBar.mStiffness = config.rear_anti_roll_bar_stiffness_nm;
        vehicleSettings.mAntiRollBars.push_back(rearBar);
    }

    auto* controllerSettings = new JPH::WheeledVehicleControllerSettings();
    controllerSettings->mEngine.mMaxTorque = config.engine_max_torque_nm;
    controllerSettings->mEngine.mMinRPM = config.engine_min_rpm;
    controllerSettings->mEngine.mMaxRPM = config.engine_max_rpm;
    if (config.chassis.mass_kg > 5000.0f) {
        controllerSettings->mEngine.mInertia = 2.0f;
    }
    controllerSettings->mEngine.mNormalizedTorque.Clear();
    const float lowEndTorqueFactor = (config.engine_max_torque_nm > 600.0f) ? 0.85f : 0.55f;
    const float highEndTorqueFactor = (config.engine_max_torque_nm > 600.0f) ? 0.85f : 0.70f;
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(0.0f, lowEndTorqueFactor);
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(0.45f, 1.0f);
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(1.0f, highEndTorqueFactor);
    controllerSettings->mTransmission.mMode = JPH::ETransmissionMode::Auto;
    controllerSettings->mTransmission.mGearRatios = {
        config.base_first_gear_ratio,
        config.forward_gear_ratios[1],
        config.forward_gear_ratios[2],
        config.forward_gear_ratios[3],
        config.forward_gear_ratios[4]
    };
    controllerSettings->mTransmission.mReverseGearRatios = { config.base_reverse_gear_ratio };
    controllerSettings->mTransmission.mSwitchTime = 0.25f;
    controllerSettings->mTransmission.mClutchReleaseTime = 0.20f;
    controllerSettings->mTransmission.mSwitchLatency = 0.40f;
    controllerSettings->mTransmission.mShiftUpRPM = config.shift_up_rpm;
    controllerSettings->mTransmission.mShiftDownRPM = config.shift_down_rpm;
    controllerSettings->mTransmission.mClutchStrength =
        (config.engine_max_torque_nm > 600.0f)
            ? 120.0f
            : (10.0f * std::clamp(config.engine_max_torque_nm / 360.0f, 1.0f, 4.0f));
    // Default 2H RWD with open front & rear differentials
    constexpr float kOpenDiffSlip = std::numeric_limits<float>::max();
    // Heavy vehicles already bake final_drive_ratio into gear ratios; avoid Jolt's 3.42x default multiplier.
    const float diffRatio = (config.chassis.mass_kg > 5000.0f) ? 1.0f : 3.42f;
    if (config.is_articulated) {
        controllerSettings->mEngine.mInertia = 1.0f;
        controllerSettings->mEngine.mMaxTorque = 0.0f; // 2H RWD default: rear axle drives
        controllerSettings->mTransmission.mClutchStrength = 60.0f;
        controllerSettings->mDifferentials.resize(1);
        controllerSettings->mDifferentials[0].mLeftWheel = 0;
        controllerSettings->mDifferentials[0].mRightWheel = 1;
        controllerSettings->mDifferentials[0].mDifferentialRatio = diffRatio;
        controllerSettings->mDifferentials[0].mLeftRightSplit = 0.5f;
        controllerSettings->mDifferentials[0].mLimitedSlipRatio = kOpenDiffSlip;
        controllerSettings->mDifferentials[0].mEngineTorqueRatio = 1.0f; // Jolt requires sum == 1.0; 2H disconnects clutch/gear
        controllerSettings->mDifferentialLimitedSlipRatio = kOpenDiffSlip;
    } else {
        controllerSettings->mDifferentials.resize(2);
        controllerSettings->mDifferentials[0].mLeftWheel = 0;
        controllerSettings->mDifferentials[0].mRightWheel = 1;
        controllerSettings->mDifferentials[0].mDifferentialRatio = diffRatio;
        controllerSettings->mDifferentials[0].mLeftRightSplit = 0.5f;
        controllerSettings->mDifferentials[0].mLimitedSlipRatio = kOpenDiffSlip;
        controllerSettings->mDifferentials[0].mEngineTorqueRatio = 0.0f;
        controllerSettings->mDifferentials[1].mLeftWheel = 2;
        controllerSettings->mDifferentials[1].mRightWheel = 3;
        controllerSettings->mDifferentials[1].mDifferentialRatio = diffRatio;
        controllerSettings->mDifferentials[1].mLeftRightSplit = 0.5f;
        controllerSettings->mDifferentials[1].mLimitedSlipRatio = kOpenDiffSlip;
        controllerSettings->mDifferentials[1].mEngineTorqueRatio = 1.0f;
        controllerSettings->mDifferentialLimitedSlipRatio = kOpenDiffSlip;
    }
    vehicleSettings.mController = controllerSettings;

    JPH::VehicleConstraint* constraint = nullptr;
    {
        JPH::BodyLockWrite bodyLock(
            impl_->physics_system->GetBodyLockInterface(),
            impl_->chassis_body_id
        );
        if (!bodyLock.Succeeded()) {
            error = "Failed to lock chassis body when creating VehicleConstraint.";
            return false;
        }
        constraint = new JPH::VehicleConstraint(bodyLock.GetBody(), vehicleSettings);
    }
    impl_->wheel_body_filter.owner = impl_.get();
    auto* collisionTester = new JPH::VehicleCollisionTesterCastCylinder(Layers::MOVING);
    collisionTester->SetBodyFilter(&impl_->wheel_body_filter);
    constraint->SetVehicleCollisionTester(collisionTester);
    if (auto* wvController = static_cast<JPH::WheeledVehicleController*>(constraint->GetController())) {
        Impl* implRaw = impl_.get();
        wvController->SetTireMaxImpulseCallback(
            [implRaw](
                JPH::uint inWheelIndex,
                float& outLongitudinalImpulse,
                float& outLateralImpulse,
                float inSuspensionImpulse,
                float inLongitudinalFriction,
                float inLateralFriction,
                float inLongitudinalSlip,
                float /*inLateralSlip*/,
                float /*inDeltaTime*/
            ) {
                const float sand = (implRaw && inWheelIndex < 4) ? implRaw->wheel_sand_factor[inWheelIndex] : 0.0f;
                const bool frozen = (implRaw && inWheelIndex < 4) ? implRaw->wheel_frozen[inWheelIndex] : false;
                if (frozen) {
                    // Wheel is encased in solid ice: zero tire-ground constraint impulse so
                    // Jolt keeps the wheel locked without bottom-contact kicks.
                    outLongitudinalImpulse = 0.0f;
                    outLateralImpulse = 0.0f;
                    return;
                }
                const bool onIce = (implRaw && inWheelIndex < 4) ? implRaw->wheel_on_ice[inWheelIndex] : false;
                const float snowDepth = (implRaw && inWheelIndex < 4) ? implRaw->wheel_snow_depth_m[inWheelIndex] : 0.0f;
                const float snowComp = (implRaw && inWheelIndex < 4) ? implRaw->wheel_snow_compaction[inWheelIndex] : 0.0f;
                const float snowWet = (implRaw && inWheelIndex < 4) ? implRaw->wheel_snow_wetness[inWheelIndex] : 0.0f;

                if (onIce && snowDepth <= 0.008f) {
                    // Low tire-to-ice friction for realistic sliding/drifting on bare frozen lagoon
                    outLongitudinalImpulse = 0.19f * inSuspensionImpulse;
                    outLateralImpulse = 0.17f * inSuspensionImpulse;
                    return;
                }
                const float absSlip = std::isfinite(inLongitudinalSlip) ? std::abs(inLongitudinalSlip) : 0.0f;
                // Smooth, continuous sand traction curve across slip (no threshold cutoffs or zero-slip launch hole)
                const float sandLongCurve = 0.85f - 0.13f * (absSlip / (absSlip + 0.85f));
                const float longGripMul = 1.0f + sand * (sandLongCurve - 1.0f);
                const float latGripMul = 1.0f - 0.22f * sand;
                const float wheelRadius = (implRaw && inWheelIndex < 4) ? implRaw->wheel_radii[inWheelIndex] : 0.389f;
                const float sandFloor = (wheelRadius > 0.55f) ? 0.86f : 0.42f;
                const float effectiveLongFriction = std::max(inLongitudinalFriction, sand * sandFloor);
                float baseLongImpulse = effectiveLongFriction * inSuspensionImpulse * longGripMul;
                float baseLatImpulse = inLateralFriction * inSuspensionImpulse * latGripMul;
                if (onIce) {
                    baseLongImpulse = 0.19f * inSuspensionImpulse;
                    baseLatImpulse = 0.17f * inSuspensionImpulse;
                }

                if (snowDepth > 0.004f) {
                    const float snowCover = std::clamp(snowDepth / 0.030f, 0.0f, 1.0f);
                    // Deep fresh powder loses shear strength dramatically compared to shallow snow;
                    // packed ruts polish slicker; wet slush is most slippery.
                    const float deepSnowFactor = std::clamp((snowDepth - 0.35f) / 1.15f, 0.0f, 1.0f);
                    const float powderLong = 0.62f - 0.28f * deepSnowFactor; // 0.62 shallow -> 0.34 at >= 1.5 m
                    const float packedLong = 0.38f - 0.12f * deepSnowFactor;
                    const float snowLongMu = std::max(
                        0.22f,
                        (powderLong + (packedLong - powderLong) * snowComp) * (1.0f - 0.32f * snowWet)
                    );
                    const float powderLat = 0.58f - 0.22f * deepSnowFactor;
                    const float packedLat = 0.34f - 0.10f * deepSnowFactor;
                    const float snowLatMu = std::max(
                        0.20f,
                        (powderLat + (packedLat - powderLat) * snowComp) * (1.0f - 0.34f * snowWet)
                    );
                    const float snowLongImpulse = snowLongMu * inSuspensionImpulse;
                    const float snowLatImpulse = snowLatMu * inSuspensionImpulse;
                    const float bellyUnload = (implRaw && inWheelIndex < 4)
                        ? std::clamp(implRaw->wheel_belly_unload[inWheelIndex], 0.0f, 0.90f)
                        : 0.0f;
                    const float tractionRemain = 1.0f - bellyUnload;
                    outLongitudinalImpulse = (baseLongImpulse + (snowLongImpulse - baseLongImpulse) * snowCover) * tractionRemain;
                    outLateralImpulse = (baseLatImpulse + (snowLatImpulse - baseLatImpulse) * snowCover) * tractionRemain;
                    return;
                }

                outLongitudinalImpulse = baseLongImpulse;
                outLateralImpulse = baseLatImpulse;
            }
        );

        constraint->SetPostCollideCallback(
            [implRaw](JPH::VehicleConstraint& vc, const JPH::PhysicsStepListenerContext& /*ctx*/) {
                if (!implRaw) {
                    return;
                }
                auto& wheels = vc.GetWheels();
                const bool frontLocked = implRaw->wheel_frozen[0] || implRaw->wheel_frozen[1];
                for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
                    if (wi < 2 && frontLocked) {
                        wheels[wi]->SetSteerAngle(implRaw->wheel_locked_steer_rad[wi]);
                    }
                    if (!implRaw->wheel_frozen[wi]) {
                        continue;
                    }
                    wheels[wi]->SetAngularVelocity(0.0f);
                    wheels[wi]->SetRotationAngle(implRaw->wheel_locked_angle_rad[wi]);
                }
            }
        );

        constraint->SetPostStepCallback(
            [implRaw](JPH::VehicleConstraint& vc, const JPH::PhysicsStepListenerContext& ctx) {
                if (!implRaw) {
                    return;
                }
                auto& wheels = vc.GetWheels();
                const bool frontLocked = implRaw->wheel_frozen[0] || implRaw->wheel_frozen[1];
                int frozenCount = 0;
                for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
                    if (wi < 2 && frontLocked) {
                        wheels[wi]->SetSteerAngle(implRaw->wheel_locked_steer_rad[wi]);
                    }
                    if (!implRaw->wheel_frozen[wi]) {
                        continue;
                    }
                    ++frozenCount;
                    wheels[wi]->SetAngularVelocity(0.0f);
                    wheels[wi]->SetRotationAngle(implRaw->wheel_locked_angle_rad[wi]);
                    // Keep the wheel on Jolt's locked-brake constraint branch so ground slip never restarts spin.
                    static_cast<JPH::WheelWV*>(wheels[wi])->mBrakeImpulse = 1.0f;
                }

                // Mechanical shaft coupling for locked axle differentials and locked 4H/4L center transfer case
                // (prevents single unloaded wheels from spiking above redline and alternating spin).
                if (wheels.size() == 4 && ctx.mDeltaTime > 0.0f) {
                    const bool hardSpool = (implRaw->chassis_mass_kg > 5000.0f);
                    if (implRaw->diff_locks_enabled && implRaw->four_wheel_drive_enabled && frozenCount == 0 && hardSpool) {
                        const float commonOmega = 0.25f * (
                            wheels[0]->GetAngularVelocity() + wheels[1]->GetAngularVelocity() +
                            wheels[2]->GetAngularVelocity() + wheels[3]->GetAngularVelocity()
                        );
                        for (std::size_t wi = 0; wi < 4; ++wi) {
                            wheels[wi]->SetAngularVelocity(commonOmega);
                        }
                    } else {
                        const float axleTau = hardSpool ? 0.008f : 0.025f;
                        const float centerTau = (hardSpool && implRaw->diff_locks_enabled) ? 0.012f : 0.045f;
                        if (implRaw->diff_locks_enabled) {
                            const float axleAlpha = 1.0f - std::exp(-ctx.mDeltaTime / axleTau);
                            for (std::size_t axle = 0; axle < 2; ++axle) {
                                const std::size_t wiL = axle * 2;
                                const std::size_t wiR = axle * 2 + 1;
                                if (!implRaw->wheel_frozen[wiL] && !implRaw->wheel_frozen[wiR]) {
                                    const float wL = wheels[wiL]->GetAngularVelocity();
                                    const float wR = wheels[wiR]->GetAngularVelocity();
                                    const float avg = 0.5f * (wL + wR);
                                    wheels[wiL]->SetAngularVelocity(wL + (avg - wL) * axleAlpha);
                                    wheels[wiR]->SetAngularVelocity(wR + (avg - wR) * axleAlpha);
                                }
                            }
                        }
                        if (implRaw->four_wheel_drive_enabled && frozenCount == 0) {
                            const float centerAlpha = 1.0f - std::exp(-ctx.mDeltaTime / centerTau);
                            const float w0 = wheels[0]->GetAngularVelocity();
                            const float w1 = wheels[1]->GetAngularVelocity();
                            const float w2 = wheels[2]->GetAngularVelocity();
                            const float w3 = wheels[3]->GetAngularVelocity();
                            const float frontAvg = 0.5f * (w0 + w1);
                            const float rearAvg = 0.5f * (w2 + w3);
                            const float shift = 0.5f * (rearAvg - frontAvg) * centerAlpha;
                            wheels[0]->SetAngularVelocity(w0 + shift);
                            wheels[1]->SetAngularVelocity(w1 + shift);
                            wheels[2]->SetAngularVelocity(w2 - shift);
                            wheels[3]->SetAngularVelocity(w3 - shift);
                        }
                    }
                }

                if (frozenCount > 0) {
                    if (auto* wvc = static_cast<JPH::WheeledVehicleController*>(vc.GetController())) {
                        auto& engine = wvc->GetEngine();
                        const int gear = wvc->GetTransmission().GetCurrentGear();
                        const float throttle = std::abs(implRaw->current_forward_input);
                        if (gear != 0 && throttle > 0.01f) {
                            const float stallTargetRpm = implRaw->low_range_enabled
                                ? (960.0f + throttle * 270.0f)
                                : (940.0f + throttle * 210.0f);
                            const float fraction = static_cast<float>(frozenCount) / 4.0f;
                            const float maxAllowedRpm = stallTargetRpm + (1.0f - fraction) * (engine.mMaxRPM - stallTargetRpm);
                            const float alpha = 1.0f - std::exp(-std::max(0.0f, ctx.mDeltaTime) / 0.08f);
                            const float curRpm = engine.GetCurrentRPM();
                            float boggedRpm = curRpm + (stallTargetRpm - curRpm) * (alpha * fraction);
                            if (frozenCount == 4) {
                                boggedRpm = std::min(boggedRpm, stallTargetRpm + 25.0f);
                            } else {
                                boggedRpm = std::min(boggedRpm, maxAllowedRpm);
                            }
                            engine.SetCurrentRPM(boggedRpm);
                        } else if (gear == 0 && throttle > 0.01f && frozenCount == 4) {
                            engine.SetCurrentRPM(std::min(engine.GetCurrentRPM(), 1250.0f));
                        }
                    }
                }
                if (wheels.size() == 4 && ctx.mDeltaTime > 0.0f) {
                    JPH::Vec3 wheelDriveForceXZ = JPH::Vec3::sZero();
                    const float subDt = std::max(1.0e-4f, ctx.mDeltaTime);
                    for (const JPH::Wheel* w : wheels) {
                        if (w && w->HasContact()) {
                            const float fN = w->GetLongitudinalLambda() / subDt;
                            const JPH::Vec3 ld = w->GetContactLongitudinal();
                            wheelDriveForceXZ += JPH::Vec3(ld.GetX(), 0.0f, ld.GetZ()) * fN;
                        }
                    }
                    implRaw->last_substep_drive_force_xz = wheelDriveForceXZ;
                }
            }
        );
    }

    impl_->vehicle_collision_tester = collisionTester;
    impl_->vehicle_constraint = constraint;

    impl_->physics_system->AddConstraint(constraint);
    impl_->physics_system->AddStepListener(constraint);

    if (config.is_articulated) {
        JPH::VehicleConstraintSettings rearVehicleSettings;
        rearVehicleSettings.mUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
        rearVehicleSettings.mForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
        rearVehicleSettings.mMaxPitchRollAngle = JPH::JPH_PI;
        rearVehicleSettings.mWheels.reserve(2);
        // Scale rear frequency for actual articulated load split and lever arm so all 4 wheels
        // settle level (~0.40 m length, ~45-52% comp) with zero tire-to-fender clipping.
        auto* wheelRL = buildWheelSettings(2);
        auto* wheelRR = buildWheelSettings(3);
        wheelRL->mSuspensionSpring.mFrequency *= 1.80f;
        wheelRR->mSuspensionSpring.mFrequency *= 1.80f;
        rearVehicleSettings.mWheels.push_back(wheelRL);
        rearVehicleSettings.mWheels.push_back(wheelRR);
        if (config.rear_anti_roll_bar_stiffness_nm > 0.0f) {
            JPH::VehicleAntiRollBar rearBar;
            rearBar.mLeftWheel = 0;
            rearBar.mRightWheel = 1;
            rearBar.mStiffness = config.rear_anti_roll_bar_stiffness_nm;
            rearVehicleSettings.mAntiRollBars.push_back(rearBar);
        }
        auto* rearCtrlSettings = new JPH::WheeledVehicleControllerSettings();
        rearCtrlSettings->mEngine.mMaxTorque = config.engine_max_torque_nm; // 2H RWD default
        rearCtrlSettings->mEngine.mMinRPM = config.engine_min_rpm;
        rearCtrlSettings->mEngine.mMaxRPM = config.engine_max_rpm;
        rearCtrlSettings->mEngine.mInertia = 1.0f;
        rearCtrlSettings->mEngine.mNormalizedTorque = controllerSettings->mEngine.mNormalizedTorque;
        rearCtrlSettings->mTransmission = controllerSettings->mTransmission;
        rearCtrlSettings->mTransmission.mClutchStrength = 60.0f;
        rearCtrlSettings->mDifferentials.resize(1);
        rearCtrlSettings->mDifferentials[0].mLeftWheel = 0;
        rearCtrlSettings->mDifferentials[0].mRightWheel = 1;
        rearCtrlSettings->mDifferentials[0].mDifferentialRatio = diffRatio;
        rearCtrlSettings->mDifferentials[0].mLeftRightSplit = 0.5f;
        rearCtrlSettings->mDifferentials[0].mLimitedSlipRatio = kOpenDiffSlip;
        rearCtrlSettings->mDifferentials[0].mEngineTorqueRatio = 1.0f;
        rearCtrlSettings->mDifferentialLimitedSlipRatio = kOpenDiffSlip;
        rearVehicleSettings.mController = rearCtrlSettings;

        JPH::VehicleConstraint* rearConstraint = nullptr;
        {
            JPH::BodyLockWrite bodyLock(
                impl_->physics_system->GetBodyLockInterface(),
                impl_->rear_chassis_body_id
            );
            if (!bodyLock.Succeeded()) {
                error = "Failed to lock rear chassis body when creating rear VehicleConstraint.";
                return false;
            }
            rearConstraint = new JPH::VehicleConstraint(bodyLock.GetBody(), rearVehicleSettings);
        }
        rearConstraint->SetVehicleCollisionTester(collisionTester);
        if (auto* frontCtrl = static_cast<JPH::WheeledVehicleController*>(constraint->GetController())) {
            const auto sharedTireCb = frontCtrl->GetTireMaxImpulseCallback();
            if (auto* rearCtrl = static_cast<JPH::WheeledVehicleController*>(rearConstraint->GetController())) {
                rearCtrl->SetTireMaxImpulseCallback(
                    [sharedTireCb](
                        JPH::uint inWheelIndex,
                        float& outLong,
                        float& outLat,
                        float inSusp,
                        float inLongFric,
                        float inLatFric,
                        float inLongSlip,
                        float inLatSlip,
                        float inDt
                    ) {
                        sharedTireCb(inWheelIndex + 2u, outLong, outLat, inSusp, inLongFric, inLatFric, inLongSlip, inLatSlip, inDt);
                    }
                );
            }
        }
        Impl* implRaw = impl_.get();
        rearConstraint->SetPreStepCallback(
            [implRaw](JPH::VehicleConstraint& vc, const JPH::PhysicsStepListenerContext& /*ctx*/) {
                if (!implRaw) return;
                auto& wheels = vc.GetWheels();
                for (std::size_t wi = 0; wi < 2 && wi < wheels.size(); ++wi) {
                    if (!implRaw->wheel_frozen[wi + 2]) continue;
                    wheels[wi]->SetAngularVelocity(0.0f);
                    wheels[wi]->SetRotationAngle(implRaw->wheel_locked_angle_rad[wi + 2]);
                }
            }
        );
        rearConstraint->SetPostStepCallback(
            [implRaw](JPH::VehicleConstraint& vc, const JPH::PhysicsStepListenerContext& ctx) {
                if (!implRaw) return;
                auto& rWheels = vc.GetWheels();
                int frozenCount = 0;
                for (std::size_t wi = 0; wi < 2 && wi < rWheels.size(); ++wi) {
                    if (!implRaw->wheel_frozen[wi + 2]) continue;
                    ++frozenCount;
                    rWheels[wi]->SetAngularVelocity(0.0f);
                    rWheels[wi]->SetRotationAngle(implRaw->wheel_locked_angle_rad[wi + 2]);
                    static_cast<JPH::WheelWV*>(rWheels[wi])->mBrakeImpulse = 1.0f;
                }
                if (implRaw->wheel_frozen[0]) ++frozenCount;
                if (implRaw->wheel_frozen[1]) ++frozenCount;

                // Hard-spool 4-wheel sync across front & rear articulated bodies in 4H+LOCK / 4L+LOCK
                if (implRaw->vehicle_constraint && rWheels.size() == 2 &&
                    implRaw->vehicle_constraint->GetWheels().size() == 2 &&
                    ctx.mDeltaTime > 0.0f && frozenCount == 0 &&
                    implRaw->diff_locks_enabled && implRaw->four_wheel_drive_enabled) {
                    auto& fWheels = implRaw->vehicle_constraint->GetWheels();
                    const float commonOmega = 0.25f * (
                        fWheels[0]->GetAngularVelocity() + fWheels[1]->GetAngularVelocity() +
                        rWheels[0]->GetAngularVelocity() + rWheels[1]->GetAngularVelocity()
                    );
                    fWheels[0]->SetAngularVelocity(commonOmega);
                    fWheels[1]->SetAngularVelocity(commonOmega);
                    rWheels[0]->SetAngularVelocity(commonOmega);
                    rWheels[1]->SetAngularVelocity(commonOmega);
                } else if (implRaw->diff_locks_enabled && rWheels.size() == 2 &&
                           !implRaw->wheel_frozen[2] && !implRaw->wheel_frozen[3]) {
                    const float avg = 0.5f * (rWheels[0]->GetAngularVelocity() + rWheels[1]->GetAngularVelocity());
                    rWheels[0]->SetAngularVelocity(avg);
                    rWheels[1]->SetAngularVelocity(avg);
                }

                // Combine front + rear wheel longitudinal forces for F3 force budget
                if (ctx.mDeltaTime > 0.0f) {
                    JPH::Vec3 totalDriveXZ = JPH::Vec3::sZero();
                    const float subDt = std::max(1.0e-4f, ctx.mDeltaTime);
                    if (implRaw->vehicle_constraint) {
                        for (const JPH::Wheel* w : implRaw->vehicle_constraint->GetWheels()) {
                            if (w && w->HasContact()) {
                                const float fN = w->GetLongitudinalLambda() / subDt;
                                const JPH::Vec3 ld = w->GetContactLongitudinal();
                                totalDriveXZ += JPH::Vec3(ld.GetX(), 0.0f, ld.GetZ()) * fN;
                            }
                        }
                    }
                    for (const JPH::Wheel* w : rWheels) {
                        if (w && w->HasContact()) {
                            const float fN = w->GetLongitudinalLambda() / subDt;
                            const JPH::Vec3 ld = w->GetContactLongitudinal();
                            totalDriveXZ += JPH::Vec3(ld.GetX(), 0.0f, ld.GetZ()) * fN;
                        }
                    }
                    implRaw->last_substep_drive_force_xz = totalDriveXZ;
                }
            }
        );
        impl_->rear_vehicle_constraint = rearConstraint;
        impl_->physics_system->AddConstraint(rearConstraint);
        impl_->physics_system->AddStepListener(rearConstraint);
    }

    impl_->prev_wheel_lengths.fill(0.0f);
    impl_->last_wheel_velocities.fill(0.0f);
    impl_->last_wheel_forces.fill(0.0f);
    impl_->has_prev_wheel_lengths = false;
    impl_->prev_chassis_vel = JPH::Vec3::sZero();
    impl_->has_prev_chassis_vel = false;
    impl_->last_lateral_accel_mps2 = 0.0f;
    impl_->target_steering_input = 0.0f;
    impl_->current_steering_input = 0.0f;
    impl_->target_drive_input = 0.0f;
    impl_->current_forward_input = 0.0f;
    impl_->current_brake_input = 0.0f;
    impl_->target_hand_brake_input = 0.0f;
    impl_->current_hand_brake_input = 0.0f;
    impl_->steering_rise_rate_per_sec = config.steering_rise_rate_per_sec;
    impl_->steering_return_rate_per_sec = config.steering_return_rate_per_sec;
    impl_->steering_full_authority_speed_mps = config.steering_full_authority_speed_mps;
    impl_->steering_high_speed_mps = config.steering_high_speed_mps;
    impl_->steering_high_speed_scale = config.steering_high_speed_scale;
    impl_->reverse_throttle_scale = config.reverse_throttle_scale;
    impl_->throttle_rise_rate_per_sec = config.throttle_rise_rate_per_sec;
    impl_->throttle_release_rate_per_sec = config.throttle_release_rate_per_sec;
    impl_->brake_rate_per_sec = config.brake_rate_per_sec;
    impl_->direction_switch_speed_threshold_mps = config.direction_switch_speed_threshold_mps;
    impl_->pre_simulation_move_speed_mps = config.pre_simulation_move_speed_mps;
    impl_->pre_simulation_yaw_speed_deg_per_sec = config.pre_simulation_yaw_speed_deg_per_sec;
    impl_->rolling_resistance_coeff = config.rolling_resistance_coeff;
    impl_->rolling_resistance_blend_speed_mps = config.rolling_resistance_blend_speed_mps;
    impl_->chassis_mass_kg = config.chassis.mass_kg;
    impl_->chassis_config = config.chassis;
    for (std::size_t i = 0; i < 4; ++i) {
        impl_->wheel_radii[i] = config.wheels[i].radius;
        impl_->wheel_base_attachment_y[i] = config.wheels[i].attachment_position[1];
        impl_->wheel_base_damping_ratio[i] = config.wheels[i].spring_damping_ratio;
        impl_->wheel_base_max_steer_rad[i] = JPH::DegreesToRadians(config.wheels[i].max_steer_angle_deg);
    }
    impl_->wheel_frozen.fill(false);
    impl_->wheel_ice_entrapment.fill(0.0f);
    impl_->wheel_locked_steer_rad.fill(0.0f);
    impl_->wheel_locked_angle_rad.fill(0.0f);
    impl_->has_started_simulation = false;
    impl_->placement_mode_active = impl_->paused;
    impl_->initial_vehicle_config = config;
    const auto& wheels = constraint->GetWheels();
    for (std::size_t i = 0; i < 4 && i < wheels.size(); ++i) {
        impl_->prev_wheel_lengths[i] = wheels[i]->GetSuspensionLength();
    }
    impl_->has_prev_wheel_lengths = wheels.size() == 4;
    impl_->syncRenderPosesToCurrent();

    error.clear();
    return true;
}

bool PhysicsWorld::createStaticPropCollider(
    const std::vector<offroad::assets::AssetColliderPart>& colliders,
    const std::array<float, 3>& worldPosition,
    const std::array<float, 4>& worldRotationQuat,
    std::string& error,
    float friction,
    float restitution
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create static prop collider: PhysicsWorld is not initialized.";
        return false;
    }
    JPH::RefConst<JPH::Shape> shape;
    if (!buildJoltShapeFromColliders(colliders, true, shape, error)) {
        return false;
    }
    JPH::Quat rot(worldRotationQuat[0], worldRotationQuat[1], worldRotationQuat[2], worldRotationQuat[3]);
    if (rot.LengthSq() < 1.0e-8f) {
        rot = JPH::Quat::sIdentity();
    } else {
        rot = rot.Normalized();
    }
    JPH::BodyCreationSettings bodySettings(
        shape,
        JPH::RVec3(worldPosition[0], worldPosition[1], worldPosition[2]),
        rot,
        JPH::EMotionType::Static,
        Layers::NON_MOVING
    );
    bodySettings.mFriction = friction;
    bodySettings.mRestitution = restitution;

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::Body* body = bodyInterface.CreateBody(bodySettings);
    if (!body) {
        error = "Jolt CreateBody failed for static prop collider.";
        return false;
    }
    const JPH::BodyID id = body->GetID();
    bodyInterface.AddBody(id, JPH::EActivation::DontActivate);
    impl_->static_prop_body_ids.push_back(id);
    impl_->physics_system->OptimizeBroadPhase();
    error.clear();
    return true;
}

void PhysicsWorld::clearStaticPropColliders() noexcept {
    if (!impl_) {
        return;
    }
    impl_->destroyStaticPropColliders();
    if (impl_->physics_system) {
        impl_->physics_system->OptimizeBroadPhase();
    }
}

std::size_t PhysicsWorld::staticPropColliderCount() const noexcept {
    return impl_ ? impl_->static_prop_body_ids.size() : 0;
}

bool PhysicsWorld::raycast(
    const std::array<float, 3>& origin,
    const std::array<float, 3>& directionAndLength,
    float& outFraction
) const noexcept {
    outFraction = 1.0f;
    if (!impl_ || !impl_->physics_system) {
        return false;
    }
    const JPH::RRayCast ray(
        JPH::RVec3(origin[0], origin[1], origin[2]),
        JPH::Vec3(directionAndLength[0], directionAndLength[1], directionAndLength[2])
    );
    JPH::RayCastResult hit;
    if (impl_->physics_system->GetNarrowPhaseQuery().CastRay(ray, hit)) {
        outFraction = hit.mFraction;
        return true;
    }
    return false;
}

PhysicsStepResult PhysicsWorld::stepFrame(float frameDeltaSeconds) {
    PhysicsStepResult result{};
    if (!impl_ || !impl_->physics_system) {
        result.step_succeeded = false;
        return result;
    }

    if (impl_->paused) {
        impl_->accumulator = 0.0f;
        return result;
    }

    const float clamped = (std::isfinite(frameDeltaSeconds) && frameDeltaSeconds > 0.0f)
        ? std::min(frameDeltaSeconds, impl_->config.max_frame_delta_seconds)
        : 0.0f;
    result.clamped_delta_seconds = clamped;
    impl_->accumulator += clamped;

    const float fixedDt = impl_->config.fixed_timestep_seconds;
    struct ScopedStepFrameFlag {
        bool& flag;
        explicit ScopedStepFrameFlag(bool& f) noexcept : flag(f) { flag = true; }
        ~ScopedStepFrameFlag() noexcept { flag = false; }
    } stepFrameGuard(impl_->in_step_frame);
    while (impl_->accumulator >= fixedDt &&
           result.substeps_executed < impl_->config.max_substeps_per_frame) {
        if (!impl_->curr_render_pose.valid) {
            impl_->syncRenderPosesToCurrent();
        }
        impl_->prev_render_pose = impl_->curr_render_pose;
        if (!stepFixed(fixedDt)) {
            result.step_succeeded = false;
            return result;
        }
        impl_->captureRenderPose(impl_->curr_render_pose);
        impl_->accumulator -= fixedDt;
        ++result.substeps_executed;
    }

    // Discard excess accumulated time if we hit max_substeps_per_frame to prevent spiral of death.
    if (result.substeps_executed == impl_->config.max_substeps_per_frame &&
        impl_->accumulator >= fixedDt) {
        impl_->accumulator = std::fmod(impl_->accumulator, fixedDt);
    }

    return result;
}

bool PhysicsWorld::stepFixed(float dt) {
    if (!impl_ || !impl_->physics_system || !impl_->temp_allocator || !impl_->job_system) {
        return false;
    }
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return false;
    }

    if (impl_->vehicle_constraint) {
        const float current = impl_->current_steering_input;
        const float target = impl_->target_steering_input;
        const bool frontLocked = impl_->wheel_frozen[0] || impl_->wheel_frozen[1];
        const float frontIceEntrapment = std::max(impl_->wheel_ice_entrapment[0], impl_->wheel_ice_entrapment[1]);
        const float steerMobility = frontLocked
            ? 0.0f
            : std::clamp(1.0f - frontIceEntrapment, 0.0f, 1.0f);
        float next = current;
        if (steerMobility <= 0.0f) {
            next = current;
        } else if (current * target < 0.0f) {
            const float effReturnRate = impl_->steering_return_rate_per_sec * steerMobility;
            const float effRiseRate = impl_->steering_rise_rate_per_sec * steerMobility;
            const float timeToZero = std::abs(current) / effReturnRate;
            if (dt <= timeToZero) {
                const float step = effReturnRate * dt;
                next = current + (current > 0.0f ? -step : step);
            } else {
                const float remDt = dt - timeToZero;
                const float maxRise = effRiseRate * remDt;
                next = (target > 0.0f) ? std::min(target, maxRise) : std::max(target, -maxRise);
            }
        } else {
            const bool isReturning = std::abs(target) < std::abs(current);
            const float rate = (isReturning
                ? impl_->steering_return_rate_per_sec
                : impl_->steering_rise_rate_per_sec) * steerMobility;
            const float maxDelta = rate * dt;
            const float diff = target - current;
            if (std::abs(diff) <= maxDelta) {
                next = target;
            } else {
                next = current + (diff > 0.0f ? maxDelta : -maxDelta);
            }
        }
        impl_->current_steering_input = std::clamp(next, -1.0f, 1.0f);

        // Compute speed-sensitive steering scale and signed forward speed for drive/brake logic.
        float chassisSpeedMps = 0.0f;
        float signedForwardSpeedMps = 0.0f;
        if (!impl_->chassis_body_id.IsInvalid()) {
            JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
            if (std::abs(impl_->target_drive_input) > 0.0f) {
                bodyInterface.ActivateBody(impl_->chassis_body_id);
            }
            const JPH::Vec3 vel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
            const JPH::Quat rot = bodyInterface.GetRotation(impl_->chassis_body_id);
            const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
            chassisSpeedMps = vel.Length();
            signedForwardSpeedMps = vel.Dot(fwd);
        }

        float speedSteerScale = 1.0f;
        if (impl_->steering_high_speed_mps > impl_->steering_full_authority_speed_mps &&
            chassisSpeedMps > impl_->steering_full_authority_speed_mps) {
            const float t = std::clamp(
                (chassisSpeedMps - impl_->steering_full_authority_speed_mps) /
                    (impl_->steering_high_speed_mps - impl_->steering_full_authority_speed_mps),
                0.0f,
                1.0f
            );
            const float smoothT = t * t * (3.0f - 2.0f * t);
            speedSteerScale = 1.0f - smoothT * (1.0f - impl_->steering_high_speed_scale);
        }
        const float effectiveRightInput = impl_->current_steering_input * speedSteerScale;

        // Resolve desired throttle and brake from drive target and current motion direction.
        float desiredForward = 0.0f;
        float desiredBrake = 0.0f;
        if (impl_->target_drive_input > 0.0f) {
            if (signedForwardSpeedMps < -impl_->direction_switch_speed_threshold_mps) {
                desiredBrake = 1.0f;
            } else {
                desiredForward = impl_->target_drive_input;
            }
        } else if (impl_->target_drive_input < 0.0f) {
            if (signedForwardSpeedMps > impl_->direction_switch_speed_threshold_mps) {
                desiredBrake = 1.0f;
            } else {
                desiredForward = impl_->target_drive_input * impl_->reverse_throttle_scale;
            }
        }

        auto moveToward = [](float val, float tgt, float maxStep) noexcept {
            const float diff = tgt - val;
            return (std::abs(diff) <= maxStep) ? tgt : (val + (diff > 0.0f ? maxStep : -maxStep));
        };
        const float throttleRate = (std::abs(desiredForward) > std::abs(impl_->current_forward_input))
            ? impl_->throttle_rise_rate_per_sec
            : impl_->throttle_release_rate_per_sec;
        impl_->current_forward_input = std::clamp(
            moveToward(impl_->current_forward_input, desiredForward, throttleRate * dt),
            -1.0f,
            1.0f
        );
        impl_->current_brake_input = std::clamp(
            moveToward(impl_->current_brake_input, desiredBrake, impl_->brake_rate_per_sec * dt),
            0.0f,
            1.0f
        );
        impl_->current_hand_brake_input = impl_->target_hand_brake_input;

        if (impl_->is_tracked) {
            if (auto* tv = static_cast<JPH::TrackedVehicleController*>(
                    impl_->vehicle_constraint->GetController())) {
                float tvForward = impl_->current_forward_input;
                float tvBrake = std::max(impl_->current_brake_input, impl_->current_hand_brake_input);
                float leftRatio = 1.0f;
                float rightRatio = 1.0f;
                const float steer = effectiveRightInput; // -1 = left, +1 = right
                const float absSteer = std::abs(steer);
                if (absSteer > 0.01f) {
                    if (std::abs(tvForward) <= 0.05f && tvBrake < 0.5f) {
                        // Neutral / pivot turn in place: counter-rotate left and right tracks
                        tvForward = std::min(1.0f, absSteer * 0.70f);
                        leftRatio = (steer < 0.0f) ? -1.0f : 1.0f;
                        rightRatio = -leftRatio;
                    } else {
                        // Differential turn while moving (never pass exact 0.0f per Jolt assert)
                        const float inner = std::max(0.15f, 1.0f - absSteer * 1.15f);
                        if (steer < 0.0f) {
                            leftRatio = inner;
                            rightRatio = 1.0f;
                        } else {
                            leftRatio = 1.0f;
                            rightRatio = inner;
                        }
                    }
                }
                if (std::abs(tvForward) > 0.01f || absSteer > 0.01f) {
                    impl_->physics_system->GetBodyInterface().ActivateBody(impl_->chassis_body_id);
                }
                auto& trans = tv->GetTransmission();
                const bool wantsForward = tvForward > 0.05f && tvBrake < 0.5f;
                const bool wantsReverse = tvForward < -0.05f && tvBrake < 0.5f;
                const bool heavySnowPlow = impl_->snow_actively_plowing && impl_->snow_bumper_cutting_m > 0.08f;
                if (wantsForward || wantsReverse) {
                    if (chassisSpeedMps < 0.60f || impl_->low_range_enabled || heavySnowPlow) {
                        impl_->track_low_gear_hold = true;
                    } else if (chassisSpeedMps > 1.50f) {
                        impl_->track_low_gear_hold = false;
                    }
                } else {
                    impl_->track_low_gear_hold = false;
                }
                if (impl_->track_low_gear_hold && (wantsForward || wantsReverse)) {
                    // Hold gear 1 / R with clutch locked when blocked, in L1, or plowing heavy snow
                    // (with 0.60 <-> 1.50 m/s hysteresis) so auto-transmission doesn't cycle 1 <-> 2.
                    trans.mMode = JPH::ETransmissionMode::Manual;
                    trans.Set(wantsReverse ? -1 : 1, 1.0f);
                } else {
                    trans.mMode = JPH::ETransmissionMode::Auto;
                }
                impl_->track_ratio = {leftRatio, rightRatio};
                if (impl_->ice_entrapment >= 0.99f) {
                    // Vehicle is frozen solid in ice: lock tracks and prevent engine creep.
                    tv->GetTracks()[0].mAngularVelocity = 0.0f;
                    tv->GetTracks()[1].mAngularVelocity = 0.0f;
                    tv->SetDriverInput(0.0f, 1.0f, 1.0f, 1.0f);
                } else {
                if (impl_->damage_state.engine_disabled) {
                    tv->SetDriverInput(0.0f, 0.0f, 0.0f, 1.0f);
                } else {
                    tv->SetDriverInput(tvForward, leftRatio, rightRatio, tvBrake);
                }
                }
            }
        } else if (auto* controller = static_cast<JPH::WheeledVehicleController*>(
                impl_->vehicle_constraint->GetController())) {
            float effectiveBrake = impl_->damage_state.front_wheels_jammed
                ? 1.0f
                : (impl_->damage_state.engine_disabled
                    ? std::max(impl_->current_brake_input, 0.85f)
                    : impl_->current_brake_input);
            if (std::abs(desiredForward) < 1.0e-3f &&
                std::abs(impl_->current_forward_input) < 1.0e-3f &&
                !impl_->chassis_body_id.IsInvalid()) {
                const float chassisSpeed =
                    impl_->physics_system->GetBodyInterface().GetLinearVelocity(impl_->chassis_body_id).Length();
                const float holdSpeedThresh = (impl_->low_range_enabled && impl_->target_hand_brake_input < 0.5f) ? 1.0f : 0.12f;
                if (chassisSpeed < holdSpeedThresh) {
                    // Standstill / low-range engine-braking hold prevents roll-back on steep dunes
                    effectiveBrake = std::max(effectiveBrake, (impl_->low_range_enabled && impl_->target_hand_brake_input < 0.5f) ? 1.0f : 0.35f);
                }
            }
            float effectiveForward = impl_->damage_state.engine_disabled ? 0.0f : impl_->current_forward_input;
            if (impl_->low_range_enabled) {
                // Smooth progressive pedal curve only (no threshold slip cutoff that oscillates torque)
                const float absFwd = std::abs(effectiveForward);
                if (absFwd > 1.0e-4f) {
                    const float sign = (effectiveForward >= 0.0f) ? 1.0f : -1.0f;
                    effectiveForward = sign * std::pow(absFwd, 1.45f);
                }
            }
            if (impl_->is_articulated && impl_->articulation_constraint) {
                // Hydraulic articulation steering drives yaw around +Y; front/rear wheels have 0 knuckle steer.
                const float targetYaw = effectiveRightInput * impl_->max_articulation_steer_rad;
                impl_->articulation_constraint->SetTargetOrientationCS(
                    JPH::Quat::sRotation(JPH::Vec3::sAxisY(), targetYaw)
                );
                // Explicitly wake both articulated bodies whenever steering is requested or the hinge
                // has not yet reached its target angle, so Jolt sleep never locks stationary steering.
                bool needsWake = std::abs(impl_->target_steering_input) > 0.01f ||
                    std::abs(effectiveRightInput) > 0.01f;
                if (!needsWake && !impl_->chassis_body_id.IsInvalid() && !impl_->rear_chassis_body_id.IsInvalid()) {
                    const JPH::BodyInterface& biRead = impl_->physics_system->GetBodyInterface();
                    const JPH::Quat fRot = biRead.GetRotation(impl_->chassis_body_id).Normalized();
                    const JPH::Quat rRot = biRead.GetRotation(impl_->rear_chassis_body_id).Normalized();
                    const JPH::Vec3 fRel = (fRot.Conjugated() * rRot) * JPH::Vec3(0.0f, 0.0f, -1.0f);
                    const float curYaw = std::atan2(fRel.GetX(), -fRel.GetZ());
                    if (std::abs(curYaw - targetYaw) > 0.01f) {
                        needsWake = true;
                    }
                }
                if (needsWake) {
                    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
                    if (!impl_->chassis_body_id.IsInvalid()) {
                        bodyInterface.ActivateBody(impl_->chassis_body_id);
                    }
                    if (!impl_->rear_chassis_body_id.IsInvalid()) {
                        bodyInterface.ActivateBody(impl_->rear_chassis_body_id);
                    }
                }
                const float frontForward = impl_->four_wheel_drive_enabled ? effectiveForward : 0.0f;
                if (!impl_->four_wheel_drive_enabled) {
                    // Keep front transmission in neutral with disconnected clutch in 2H so Jolt's
                    // idle-RPM engine constraint never drags the front axle forward.
                    controller->GetTransmission().Set(0, 0.0f);
                }
                controller->SetDriverInput(
                    frontForward,
                    0.0f,
                    effectiveBrake,
                    impl_->current_hand_brake_input
                );
                if (impl_->rear_vehicle_constraint) {
                    if (auto* rearCtrl = static_cast<JPH::WheeledVehicleController*>(
                            impl_->rear_vehicle_constraint->GetController())) {
                        rearCtrl->SetDriverInput(
                            effectiveForward,
                            0.0f,
                            effectiveBrake,
                            impl_->current_hand_brake_input
                        );
                    }
                }
            } else {
                const float frontToeBias =
                    (impl_->damage_state.wheels[0].bent_toe_rad + impl_->damage_state.wheels[1].bent_toe_rad) * 0.55f;
                const float biasedRightInput = std::clamp(effectiveRightInput + frontToeBias, -1.0f, 1.0f);
                controller->SetDriverInput(
                    effectiveForward,
                    biasedRightInput,
                    effectiveBrake,
                    impl_->current_hand_brake_input
                );
            }
        }

        impl_->last_force_budget = ForceBudgetTelemetry{};
        impl_->wheel_longitudinal_force_n.fill(0.0f);

        const std::size_t wheelTotal = impl_->totalWheelCount();
        if (wheelTotal == 4) {
            std::array<JPH::Wheel*, 4> wheelPtrs{
                impl_->getWheelPtr(0), impl_->getWheelPtr(1),
                impl_->getWheelPtr(2), impl_->getWheelPtr(3)
            };
            const auto& wheels = wheelPtrs;
            for (std::size_t i = 0; i < 4; ++i) {
                impl_->prev_wheel_lengths[i] = wheels[i]->GetSuspensionLength();
            }
            impl_->has_prev_wheel_lengths = true;

            if (!impl_->is_tracked && impl_->rolling_resistance_coeff > 0.0f && !impl_->chassis_body_id.IsInvalid()) {
                std::size_t contactCount = 0;
                for (std::size_t i = 0; i < 4; ++i) {
                    if (wheels[i]->HasContact() && impl_->last_wheel_forces[i] > 0.0f) {
                        ++contactCount;
                    }
                }
                if (contactCount > 0) {
                    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
                    const float maxWheelImpulsePerContact =
                        impl_->chassis_mass_kg / static_cast<float>(contactCount);
                    for (std::size_t i = 0; i < 4; ++i) {
                        const JPH::Wheel* w = wheels[i];
                        const auto* wv = static_cast<const JPH::WheelWV*>(w);
                        const float normalForceN = impl_->last_wheel_forces[i];
                        // Slow exponential filter (tau = 0.28 s) prevents support-height changes from exciting suspension bounce
                        const float sinkSmoothAlpha = 1.0f - std::exp(-dt / 0.28f);
                        if (!w->HasContact()) {
                            impl_->wheel_sand_factor[i] = 0.0f;
                            impl_->wheel_snow_depth_m[i] = 0.0f;
                            impl_->wheel_snow_compaction[i] = 0.0f;
                            impl_->wheel_snow_wetness[i] = 0.0f;
                            impl_->wheel_has_last_snow_carve[i] = false;
                            impl_->wheel_dig_rate_mps[i] = 0.0f;
                            impl_->wheel_extra_sinkage_m[i] = std::max(0.0f, impl_->wheel_extra_sinkage_m[i] - 0.25f * dt);
                            impl_->wheel_own_sinkage_m[i] = std::max(0.0f, impl_->wheel_own_sinkage_m[i] - 0.25f * dt);
                            impl_->wheel_sinkage_m[i] += (impl_->wheel_own_sinkage_m[i] - impl_->wheel_sinkage_m[i]) * sinkSmoothAlpha;
                            auto* wsMut = const_cast<JPH::WheelSettings*>(w->GetSettings());
                            wsMut->mPosition.SetY(impl_->wheel_base_attachment_y[i] + impl_->wheel_sinkage_m[i]);
                            wsMut->mSuspensionSpring.mDamping = impl_->wheel_base_damping_ratio[i];
                            continue;
                        }
                        const JPH::RVec3 cp = w->GetContactPosition();
                        const float cpX = static_cast<float>(cp.GetX());
                        const float cpZ = static_cast<float>(cp.GetZ());
                        const float sandFactor = offroad::world::getSandFactor(cpX, cpZ);
                        impl_->wheel_sand_factor[i] = sandFactor;

                        offroad::world::SnowSample snowSample{};
                        if (impl_->snow_system) {
                            snowSample = impl_->snow_system->sampleAt(cpX, cpZ, impl_->ice_system);
                        }
                        // Preserve ambient depth strictly on untouched cells; drop cleanly to actual
                        // remaining effective_depth_m once a cell is substantially cleared (>= 0.55).
                        const float untouchedWheel = snowSample.on_open_water
                            ? 0.0f
                            : std::clamp(1.0f - snowSample.cleared_factor / 0.55f, 0.0f, 1.0f);
                        const float ambientSnowAtWheel = snowSample.global_depth_m * untouchedWheel;
                        impl_->wheel_snow_depth_m[i] = std::max(snowSample.effective_depth_m, ambientSnowAtWheel);
                        impl_->wheel_snow_compaction[i] = snowSample.compacted_ratio;
                        impl_->wheel_snow_wetness[i] = snowSample.wetness;

                        const JPH::Vec3 longDir = w->GetContactLongitudinal();
                        const JPH::Vec3 ptVel = bodyInterface.GetPointVelocity(impl_->chassis_body_id, cp);
                        const float vLong = ptVel.Dot(longDir);
                        const float absVLong = std::abs(vLong);
                        const float groundSpeed = std::hypot(ptVel.GetX(), ptVel.GetZ());

                        // Average rut depth across tire contact patch (center + front/rear edges) to avoid cell-edge jitter
                        float existingRutDepth = 0.0f;
                        if (impl_->tire_track_system) {
                            const float patchHalfLen = 0.18f;
                            const float lx = longDir.GetX() * patchHalfLen;
                            const float lz = longDir.GetZ() * patchHalfLen;
                            const float dC = impl_->tire_track_system->sampleRutDepth(cpX, cpZ);
                            const float dF = impl_->tire_track_system->sampleRutDepth(cpX + lx, cpZ + lz);
                            const float dB = impl_->tire_track_system->sampleRutDepth(cpX - lx, cpZ - lz);
                            existingRutDepth = dC * 0.50f + (dF + dB) * 0.25f;
                        }

                        const float wheelWidth = std::max(0.20f, w->GetSettings()->mWidth);
                        const float flotationScale = std::clamp(0.26f / wheelWidth, 0.45f, 1.0f);
                        const float maxSandSink = 0.32f * flotationScale;
                        const float maxExtraSandSink = std::max(0.05f, maxSandSink - 0.03f);
                        if (sandFactor > 0.25f) {
                            const float baseSink = 0.03f * sandFactor * (0.50f + 0.50f * flotationScale);
                            const float slip = std::isfinite(wv->mLongitudinalSlip) ? std::abs(wv->mLongitudinalSlip) : 0.0f;
                            const float rimSpeed = std::abs(w->GetAngularVelocity()) * impl_->wheel_radii[i];
                            const float spinExcess = std::max(0.0f, rimSpeed - groundSpeed);
                            if (groundSpeed < 1.5f && (slip > 0.35f || spinExcess > 1.2f) && rimSpeed > 0.6f) {
                                // Spinning in place digs progressively down to maxSandSink (scaled by tire flotation area)
                                const float speedAtten = 1.0f - (groundSpeed / 1.5f) * 0.40f;
                                const float digRate = (0.075f + 0.028f * std::min(spinExcess, 6.0f)) *
                                    sandFactor * speedAtten * (flotationScale * flotationScale);
                                impl_->wheel_extra_sinkage_m[i] = std::min(maxExtraSandSink, impl_->wheel_extra_sinkage_m[i] + digRate * dt);
                                impl_->wheel_dig_rate_mps[i] = digRate;
                            } else if (groundSpeed >= 0.25f && slip <= 0.35f) {
                                // Climbing out of the dug rut proportionally to actual horizontal distance traveled
                                const float recover = (groundSpeed * dt) * 0.18f;
                                impl_->wheel_extra_sinkage_m[i] = std::max(0.0f, impl_->wheel_extra_sinkage_m[i] - recover);
                                impl_->wheel_dig_rate_mps[i] = 0.0f;
                            } else {
                                impl_->wheel_dig_rate_mps[i] = 0.0f;
                            }
                            impl_->wheel_own_sinkage_m[i] = std::min(maxSandSink, baseSink + impl_->wheel_extra_sinkage_m[i]);
                        } else {
                            impl_->wheel_dig_rate_mps[i] = 0.0f;
                            impl_->wheel_extra_sinkage_m[i] = std::max(0.0f, impl_->wheel_extra_sinkage_m[i] - 0.25f * dt);
                            impl_->wheel_own_sinkage_m[i] = std::max(0.0f, impl_->wheel_own_sinkage_m[i] - 0.25f * dt);
                        }
                        // Smoothly filter effective support drop (tau = 0.28 s) for sand/dirt ruts (tires sit physically on ground inside raised visual snow)
                        const float targetEffectiveSinkage = std::min(
                            maxSandSink,
                            std::max(impl_->wheel_own_sinkage_m[i], existingRutDepth)
                        );
                        impl_->wheel_sinkage_m[i] += (targetEffectiveSinkage - impl_->wheel_sinkage_m[i]) * sinkSmoothAlpha;
                        // Shift Jolt suspension attachment up by wheel_sinkage_m and boost damping in sand
                        {
                            auto* wsMut = const_cast<JPH::WheelSettings*>(w->GetSettings());
                            wsMut->mPosition.SetY(impl_->wheel_base_attachment_y[i] + impl_->wheel_sinkage_m[i]);
                            wsMut->mSuspensionSpring.mDamping = impl_->wheel_base_damping_ratio[i] + 0.37f * sandFactor;
                        }

                        if (normalForceN <= 0.0f) {
                            continue;
                        }

                        // Compacted existing ruts have lower rolling resistance than plowing fresh loose sand
                        const bool activelyDigging = impl_->wheel_dig_rate_mps[i] > 0.005f;
                        const float rutCompactionRelief = (!activelyDigging && existingRutDepth > 0.02f)
                            ? (std::clamp(existingRutDepth / 0.12f, 0.0f, 1.0f) * 0.45f)
                            : 0.0f;
                        const float sandDragScale = flotationScale * flotationScale;
                        const float sandDrag = sandFactor * sandDragScale * (
                            0.07f * (1.0f - rutCompactionRelief) +
                            0.65f * (impl_->wheel_sinkage_m[i] / std::max(0.10f, maxSandSink))
                        );
                        // Deep snow plowing resistance scales with loose un-cleared snow depth relative to wheel radius & wetness
                        const float wheelSnowScale = std::max(0.28f, 0.72f * impl_->wheel_radii[i]);
                        const float snowDepthNorm = std::clamp(snowSample.effective_depth_m / wheelSnowScale, 0.0f, 1.8f);
                        const float snowDrag = snowDepthNorm * (0.09f + 0.16f * snowSample.wetness);

                        // Smooth sand & snow rolling/plowing resistance purely opposing actual wheel angular velocity,
                        // zeroed cleanly when stationary (< 0.05 m/s / rad/s) to prevent static vertical jitter.
                        const float wheelOmega = w->GetAngularVelocity();
                        const float absWheelOmega = std::abs(wheelOmega);
                        const float omegaRamp = std::clamp(absWheelOmega / 4.0f, 0.0f, 1.0f);
                        const float snowMovingWeight = (absWheelOmega > 0.05f || groundSpeed > 0.05f) ? 1.0f : 0.0f;
                        const float combinedWheelDrag = sandDrag + snowDrag * snowMovingWeight;
                        if (combinedWheelDrag > 0.0f && absWheelOmega > 0.05f) {
                            const float wheelInertia = std::max(wv->GetSettings()->mInertia, 0.5f);
                            float resistTorque = combinedWheelDrag * normalForceN * impl_->wheel_radii[i] * omegaRamp;
                            const float maxNoStopTorque = (0.35f * absWheelOmega * wheelInertia) / dt;
                            resistTorque = std::min(resistTorque, maxNoStopTorque);
                            const float omegaSign = (wheelOmega > 0.0f) ? 1.0f : -1.0f;
                            const_cast<JPH::WheelWV*>(wv)->ApplyTorque(-omegaSign * resistTorque, dt);
                        }

                        const bool lightWheeledStalled = !impl_->is_tracked &&
                            impl_->chassis_mass_kg < 3800.0f &&
                            impl_->snow_underbody_stuck &&
                            groundSpeed < 0.12f;
                        if (impl_->snow_system && snowSample.global_depth_m > 0.004f &&
                            !snowSample.on_open_water &&
                            (groundSpeed > 0.12f || (!lightWheeledStalled && absWheelOmega > 0.80f))) {
                            const bool hasPrev = impl_->wheel_has_last_snow_carve[i];
                            const float dxCarve = cpX - impl_->wheel_last_snow_carve_xz[i][0];
                            const float dzCarve = cpZ - impl_->wheel_last_snow_carve_xz[i][1];
                            const float distSq = dxCarve * dxCarve + dzCarve * dzCarve;
                            if (!hasPrev || distSq >= (0.05f * 0.05f) ||
                                (!lightWheeledStalled && absWheelOmega > 1.5f && snowSample.cleared_factor < 0.70f)) {
                                if (hasPrev) {
                                    impl_->snow_system->carveWheelRutSegment(
                                        impl_->wheel_last_snow_carve_xz[i][0],
                                        impl_->wheel_last_snow_carve_xz[i][1],
                                        cpX,
                                        cpZ,
                                        impl_->wheel_radii[i],
                                        w->GetSettings()->mWidth,
                                        normalForceN / 9.81f
                                    );
                                } else {
                                    impl_->snow_system->carveWheelRut(
                                        cpX,
                                        cpZ,
                                        impl_->wheel_radii[i],
                                        w->GetSettings()->mWidth,
                                        normalForceN / 9.81f
                                    );
                                }
                                impl_->wheel_last_snow_carve_xz[i] = {cpX, cpZ};
                                impl_->wheel_has_last_snow_carve[i] = true;
                            }
                        }

                        if (absVLong <= 1e-4f) {
                            continue;
                        }
                        const float speedRatio = std::clamp(
                            absVLong / impl_->rolling_resistance_blend_speed_mps,
                            0.0f,
                            1.0f
                        );

                        // Lateral rut-wall guiding force: strictly 0.0 N when stationary (groundSpeed <= 0.35 m/s)
                        if (existingRutDepth > 0.03f && impl_->tire_track_system && groundSpeed > 0.35f) {
                            const auto gradXZ = impl_->tire_track_system->sampleRutGradientXZ(cpX, cpZ);
                            const JPH::Vec3 latDir = w->GetContactLateral().NormalizedOr(JPH::Vec3(1.0f, 0.0f, 0.0f));
                            const float latGrad = gradXZ[0] * latDir.GetX() + gradXZ[1] * latDir.GetZ();
                            const float steerEscape = 1.0f - 0.78f * std::abs(impl_->current_steering_input);
                            const float rutDepthWeight = std::clamp((existingRutDepth - 0.03f) / 0.12f, 0.0f, 1.0f);
                            const float moveScale = std::clamp(groundSpeed / 1.5f, 0.0f, 1.0f);
                            const float guideForceMag = std::clamp(latGrad * 2400.0f, -1350.0f, 1350.0f) *
                                rutDepthWeight * steerEscape * moveScale;
                            if (std::abs(guideForceMag) > 1.0f) {
                                impl_->last_force_budget.rut_wall_drag_n += std::abs(guideForceMag);
                                bodyInterface.AddForce(
                                    impl_->chassis_body_id,
                                    latDir * guideForceMag,
                                    cp,
                                    JPH::EActivation::DontActivate
                                );
                            }
                        }

                        // Base chassis rolling resistance + gentle moving-chassis sand/snow plowing drag (smoothly zeroed near rest)
                        const float sandChassisMoveScale = std::clamp(absVLong / 0.8f, 0.0f, 1.0f) * omegaRamp;
                        const float snowChassisMoveScale = (absVLong > 0.05f)
                            ? std::clamp((absVLong - 0.05f) / 0.5f, 0.0f, 1.0f)
                            : 0.0f;
                        float rrForceMag = (impl_->rolling_resistance_coeff * speedRatio +
                                            0.35f * sandDrag * sandChassisMoveScale +
                                            0.48f * snowDrag * snowChassisMoveScale) * normalForceN;
                        const float maxAntiReversalForce = (0.45f * maxWheelImpulsePerContact * absVLong) / dt;
                        rrForceMag = std::min(rrForceMag, maxAntiReversalForce);
                        if (sandFactor > 0.01f) {
                            impl_->last_force_budget.sand_rolling_drag_n += rrForceMag;
                        }
                        const JPH::Vec3 rrForce = longDir * (vLong > 0.0f ? -rrForceMag : rrForceMag);
                        bodyInterface.AddForce(
                            impl_->chassis_body_id,
                            rrForce,
                            cp,
                            JPH::EActivation::DontActivate
                        );
                    }
                }
            }
        }
    }

    if (!impl_->chassis_body_id.IsInvalid()) {
        const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        impl_->prev_chassis_vel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        impl_->has_prev_chassis_vel = true;
    }

    if (impl_->water_config.enabled && !impl_->chassis_body_id.IsInvalid()) {
        const WaterPhysicsConfig& wc = impl_->water_config;
        const bool validWaterCfg =
            std::isfinite(wc.water_level_y) &&
            std::isfinite(wc.world_min_x) && std::isfinite(wc.world_min_z) &&
            std::isfinite(wc.world_size_x) && std::isfinite(wc.world_size_z) &&
            wc.world_size_x > 0.0f && wc.world_size_z > 0.0f &&
            std::isfinite(wc.max_buoyancy_weight_fraction) && wc.max_buoyancy_weight_fraction >= 0.0f &&
            std::isfinite(wc.buoyancy_scale) && wc.buoyancy_scale >= 0.0f &&
            std::isfinite(wc.linear_drag) && wc.linear_drag >= 0.0f &&
            std::isfinite(wc.quadratic_drag) && wc.quadratic_drag >= 0.0f &&
            std::isfinite(wc.angular_drag) && wc.angular_drag >= 0.0f &&
            std::isfinite(wc.wheel_drag) && wc.wheel_drag >= 0.0f &&
            std::isfinite(wc.max_buoyancy_accel) && wc.max_buoyancy_accel > 0.0f;

        if (validWaterCfg) {
            // Gather wheel world positions BEFORE acquiring BodyLockWrite on chassis_body_id.
            // When a wheel has bent camber/toe damage, getWheelWorldTransform() queries
            // GetBodyInterface().GetRotation(ownerBody), which takes a shared body lock and
            // would deadlock (EDEADLK -> SIGABRT) if called while waterLock is held.
            std::array<JPH::RVec3, 4> wheelWorldPos{};
            const std::size_t wheelTotal = impl_->vehicle_constraint ? impl_->totalWheelCount() : 0u;
            for (std::size_t wi = 0; wi < 4 && wi < wheelTotal; ++wi) {
                wheelWorldPos[wi] = impl_->getWheelWorldTransform(wi).GetTranslation();
            }

            JPH::BodyLockWrite waterLock(impl_->physics_system->GetBodyLockInterface(), impl_->chassis_body_id);
            if (!waterLock.Succeeded()) {
                // Body no longer valid
            } else {
            JPH::Body& chassisBody = waterLock.GetBody();
            const bool canApplyWaterForce = chassisBody.IsDynamic() && chassisBody.IsActive();
            const JPH::RVec3 rootPos = chassisBody.GetPosition();
            const JPH::Quat rootRot = chassisBody.GetRotation().Normalized();
            const JPH::Vec3 chassisVel = chassisBody.GetLinearVelocity();
            const JPH::Vec3 chassisOmega = chassisBody.GetAngularVelocity();

            auto inWaterDomain = [&](float x, float z) noexcept -> bool {
                if (x < wc.world_min_x || x > wc.world_min_x + wc.world_size_x ||
                    z < wc.world_min_z || z > wc.world_min_z + wc.world_size_z) {
                    return false;
                }
                if (impl_->terrain_data) {
                    const float bedY = impl_->terrain_data->sampleHeight(x, z);
                    if (!std::isfinite(bedY) || wc.water_level_y <= bedY) {
                        return false;
                    }
                }
                return true;
            };

            const float hx = impl_->chassis_config.half_extents[0];
            const float hy = impl_->chassis_config.half_extents[1];
            const float hz = impl_->chassis_config.half_extents[2];
            const float cellHalfX = hx / 3.0f;
            const float cellHalfY = hy / 2.0f;
            const float cellHalfZ = hz / 3.0f;
            const float cellMass = impl_->chassis_mass_kg / 18.0f;
            const float maxCellBuoyancyForce = cellMass * wc.max_buoyancy_accel;
            constexpr float kGravity = 9.81f;
            const float waterMassScale = std::clamp(impl_->chassis_mass_kg / 1900.0f, 0.5f, 8.0f);
            const float vehicleWeightN = impl_->chassis_mass_kg * kGravity;
            const float maxTotalBuoyancyN =
                vehicleWeightN * std::clamp(wc.max_buoyancy_weight_fraction, 0.0f, 1.0f) * wc.buoyancy_scale;
            const float chassisCellMaxBuoyancyN = (maxTotalBuoyancyN * 0.78f) / 18.0f;
            const float wheelMaxBuoyancyN = (maxTotalBuoyancyN * 0.22f) / 4.0f;
            float totalBuoyancyForceN = 0.0f;

            float subSum = 0.0f;
            for (int ix = 0; ix < 3; ++ix) {
                for (int iy = 0; iy < 2; ++iy) {
                    for (int iz = 0; iz < 3; ++iz) {
                        const JPH::Vec3 localPt(
                            static_cast<float>(ix - 1) * (2.0f * cellHalfX),
                            impl_->chassis_config.center_offset_y + (static_cast<float>(iy) - 0.5f) * hy,
                            static_cast<float>(iz - 1) * (2.0f * cellHalfZ)
                        );
                        const JPH::RVec3 worldPt = rootPos + JPH::RVec3(rootRot * localPt);
                        const float px = static_cast<float>(worldPt.GetX());
                        const float py = static_cast<float>(worldPt.GetY());
                        const float pz = static_cast<float>(worldPt.GetZ());
                        if (!inWaterDomain(px, pz)) {
                            continue;
                        }
                        if (impl_->ice_system &&
                            impl_->ice_system->sampleAt(px, pz).supportsLoadKg(impl_->chassis_mass_kg)) {
                            continue;
                        }
                        const float sub = std::clamp(
                            (wc.water_level_y - (py - cellHalfY)) / (2.0f * cellHalfY),
                            0.0f,
                            1.0f
                        );
                        if (sub <= 0.0f) {
                            continue;
                        }
                        subSum += sub;

                        const float buoyMag = std::min(
                            chassisCellMaxBuoyancyN * sub,
                            maxCellBuoyancyForce
                        );
                        totalBuoyancyForceN += buoyMag;
                        const JPH::Vec3 ptVel = chassisBody.GetPointVelocity(worldPt);
                        const float ptSpeed = ptVel.Length();
                        JPH::Vec3 dragForce = JPH::Vec3::sZero();
                        if (ptSpeed > 1.0e-4f && std::isfinite(ptSpeed)) {
                            const float rawDrag = sub * waterMassScale * ((wc.linear_drag / 18.0f) + (wc.quadratic_drag / 18.0f) * ptSpeed);
                            const float maxAntiRev = (0.85f * cellMass * ptSpeed) / dt;
                            const float clampedDrag = std::min(rawDrag * ptSpeed, maxAntiRev);
                            dragForce = ptVel * (-clampedDrag / ptSpeed);

                            // Extra vertical hydrodynamic heave damping to quickly settle buoyancy bounce
                            const float vy = ptVel.GetY();
                            const float absVy = std::abs(vy);
                            if (absVy > 1.0e-4f) {
                                const float heaveDrag = sub * waterMassScale * (wc.linear_drag / 18.0f) * 2.8f * absVy;
                                const float maxHeaveAntiRev = (0.85f * cellMass * absVy) / dt;
                                const float clampedHeave = std::min(heaveDrag, maxHeaveAntiRev);
                                dragForce += JPH::Vec3(0.0f, (vy > 0.0f ? -clampedHeave : clampedHeave), 0.0f);
                            }
                        }

                        const JPH::Vec3 totalCellForce = JPH::Vec3(0.0f, buoyMag, 0.0f) + dragForce;
                        impl_->last_force_budget.water_drag_n += dragForce.Length();
                        if (canApplyWaterForce) {
                            chassisBody.AddForce(totalCellForce, worldPt);
                        }
                    }
                }
            }

            const float avgSub = subSum / 18.0f;
            if (avgSub > 0.0f && canApplyWaterForce) {
                const JPH::Vec3 angDragTorque = chassisOmega * (-wc.angular_drag * waterMassScale * avgSub);
                chassisBody.AddTorque(angDragTorque);
            }

            WaterInteractionSample sample{};
            sample.valid = true;
            sample.chassis_center_xz = {
                static_cast<float>(rootPos.GetX()),
                static_cast<float>(rootPos.GetZ())
            };
            sample.chassis_submersion = avgSub;
            sample.chassis_speed_mps = std::isfinite(chassisVel.Length()) ? chassisVel.Length() : 0.0f;

            if (impl_->vehicle_constraint) {
                std::array<JPH::Wheel*, 4> wheels{
                    impl_->getWheelPtr(0), impl_->getWheelPtr(1),
                    impl_->getWheelPtr(2), impl_->getWheelPtr(3)
                };
                const float wheelMassShare = impl_->chassis_mass_kg / 4.0f;
                for (std::size_t wi = 0; wi < 4 && wi < wheelTotal; ++wi) {
                    const JPH::RVec3 wPos = wheelWorldPos[wi];
                    const float wx = static_cast<float>(wPos.GetX());
                    const float wy = static_cast<float>(wPos.GetY());
                    const float wz = static_cast<float>(wPos.GetZ());
                    const float radius = impl_->wheel_radii[wi];

                    sample.wheels[wi].world_pos = {wx, wy, wz};
                    if (!impl_->wheel_on_ice[wi] && inWaterDomain(wx, wz) && radius > 0.0f) {
                        const float treadDepthM = wc.water_level_y - (wy - radius);
                        const float subW = std::clamp(treadDepthM / (2.0f * radius), 0.0f, 1.0f);
                        const float treadT = std::clamp(
                            (treadDepthM - 0.005f) / std::max(0.05f, 0.30f * radius),
                            0.0f,
                            1.0f
                        );
                        const float treadSmooth = treadT * treadT * (3.0f - 2.0f * treadT);
                        sample.wheels[wi].submersion = (subW > 0.0f) ? std::max(subW, 0.80f * treadSmooth) : 0.0f;
                        const JPH::Vec3 wVel = chassisBody.GetPointVelocity(wPos);
                        const float wSpeed = wVel.Length();
                        const float horizSpeed = std::hypot(wVel.GetX(), wVel.GetZ());
                        const float spinSpeed = std::abs(wheels[wi]->GetAngularVelocity()) * radius;
                        float slip = 0.0f;
                        if (!impl_->is_tracked) {
                            const auto* wv = static_cast<const JPH::WheelWV*>(wheels[wi]);
                            slip = std::isfinite(wv->mLongitudinalSlip) ? std::abs(wv->mLongitudinalSlip) : 0.0f;
                        }
                        const float curSuspLen = wheels[wi]->GetSuspensionLength();
                        const float suspSpeed = impl_->has_prev_wheel_lengths
                            ? std::abs((curSuspLen - impl_->prev_wheel_lengths[wi]) / dt)
                            : 0.0f;
                        const float rawSpinDiff = std::max(0.0f, spinSpeed - horizSpeed);
                        const float spinDeadzone = (horizSpeed < 0.15f) ? 0.45f : 0.15f;
                        const float filteredSpinDiff = std::max(0.0f, rawSpinDiff - spinDeadzone);
                        const float filteredSlip = (horizSpeed < 0.15f && spinSpeed < spinDeadzone) ? 0.0f : slip;
                        const float slipWaveSpeed = filteredSpinDiff + std::min(filteredSlip, 3.0f) * 1.5f;
                        const float vertY = std::abs(wVel.GetY());
                        const float filteredVertY = (vertY > 0.06f) ? vertY : 0.0f;
                        const float filteredSusp = (suspSpeed > 0.06f) ? suspSpeed : 0.0f;
                        const float splashWaveSpeed = filteredVertY * 1.4f + filteredSusp * 1.2f;
                        const float filteredHoriz = (horizSpeed > 0.05f) ? horizSpeed : 0.0f;
                        const float effectiveWaveSpeed = std::isfinite(filteredHoriz + slipWaveSpeed + splashWaveSpeed)
                            ? (filteredHoriz + slipWaveSpeed * 0.85f + splashWaveSpeed)
                            : 0.0f;
                        sample.wheels[wi].velocity_xz = {wVel.GetX(), wVel.GetZ()};
                        sample.wheels[wi].speed_mps = (subW > 0.0f) ? effectiveWaveSpeed : horizSpeed;
                        if (subW > 0.0f) {
                            const float wheelBuoyMag = wheelMaxBuoyancyN * subW;
                            totalBuoyancyForceN += wheelBuoyMag;
                            JPH::Vec3 fWheel(0.0f, wheelBuoyMag, 0.0f);
                            if (wSpeed > 1.0e-4f && std::isfinite(wSpeed)) {
                                const float rawWheelDrag = subW * wc.wheel_drag * waterMassScale * (1.0f + 0.5f * wSpeed);
                                const float maxWheelAntiRev = (0.85f * wheelMassShare * wSpeed) / dt;
                                const float clampedWheelDrag = std::min(rawWheelDrag * wSpeed, maxWheelAntiRev);
                                fWheel += wVel * (-clampedWheelDrag / wSpeed);
                                impl_->last_force_budget.water_drag_n += clampedWheelDrag;
                            }
                            if (canApplyWaterForce) {
                                chassisBody.AddForce(fWheel, wPos);
                            }
                        }
                    }
                }
            }
            sample.total_buoyancy_force_n = totalBuoyancyForceN;
            impl_->water_interaction = sample;
            }
        }
    }

    // Update Lagoon Ice support pads, weak-ice fracture, freeze-in entrapment, and low-grip wheel flags before Jolt step
    if (impl_->ice_system && impl_->water_config.enabled &&
        impl_->vehicle_constraint && !impl_->chassis_body_id.IsInvalid()) {
        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        JPH::RVec3 rootPos = JPH::RVec3::sZero();
        JPH::Quat rootRot = JPH::Quat::sIdentity();
        bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, rootPos, rootRot);
        rootRot = rootRot.Normalized();
        const JPH::Vec3 chassisVel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        const float groundSpeed = std::hypot(chassisVel.GetX(), chassisVel.GetZ());
        const JPH::Vec3 fwd = rootRot * JPH::Vec3(0.0f, 0.0f, -1.0f);
        const float iceSurfaceY = impl_->water_config.water_level_y;

        const std::size_t wheelTotal = impl_->totalWheelCount();
        std::array<JPH::Wheel*, 4> wheels{
            impl_->getWheelPtr(0), impl_->getWheelPtr(1),
            impl_->getWheelPtr(2), impl_->getWheelPtr(3)
        };
        bool anyWheelOnIce = false;
        bool brokeAnyIceThisStep = false;
        std::array<float, 4> wheelIceThickM{0.0f, 0.0f, 0.0f, 0.0f};
        std::array<std::array<float, 2>, 4> wheelXZ{};

        for (std::size_t wi = 0; wi < 4 && wi < wheelTotal; ++wi) {
            const bool wasOnIce = impl_->wheel_on_ice[wi];
            const JPH::Wheel* iceW = impl_->getWheelPtr(wi);
            const JPH::Vec3 ap = iceW->GetSettings()->mPosition;
            JPH::RVec3 bPos = rootPos;
            JPH::Quat bRot = rootRot;
            if (impl_->is_articulated && wi >= 2 && !impl_->rear_chassis_body_id.IsInvalid()) {
                bodyInterface.GetPositionAndRotation(impl_->rear_chassis_body_id, bPos, bRot);
            }
            const JPH::RVec3 wAttach = bPos + JPH::RVec3(bRot * ap);
            const float wx = static_cast<float>(wAttach.GetX());
            const float wz = static_cast<float>(wAttach.GetZ());
            wheelXZ[wi] = {wx, wz};
            const float wheelOffsetY = impl_->is_tracked
                ? std::max(0.15f, iceW->GetSuspensionLength())
                : 0.29f;
            const float wy = static_cast<float>(wAttach.GetY()) - impl_->wheel_radii[wi] - wheelOffsetY;
            const auto iceSample = impl_->ice_system->sampleAt(wx, wz);

            const bool loadBearingIce = iceSample.supportsLoadKg(impl_->chassis_mass_kg);
            const float sinkToleranceM = (impl_->is_tracked && loadBearingIce) ? 0.35f : 0.04f;
            const bool currentlySubmerged = !wasOnIce && iceSample.in_domain &&
                (iceSample.water_depth_m > 0.01f) && (wy < iceSurfaceY - sinkToleranceM);

            if (!currentlySubmerged && loadBearingIce) {
                impl_->wheel_on_ice[wi] = true;
                impl_->wheel_submerged[wi] = false;
                anyWheelOnIce = true;
                const float ratio = iceSample.capacity_kg / std::max(1.0f, impl_->chassis_mass_kg);
                // Pre-failure deflection (sag up to 4 cm) as floating ice approaches 1.0x capacity
                const float sag = (!iceSample.grounded && ratio < 1.20f)
                    ? (0.04f * std::clamp(1.0f - (ratio - 1.0f) / 0.20f, 0.0f, 1.0f))
                    : 0.0f;
                if (!impl_->ice_support_pad_ids[wi].IsInvalid()) {
                    bodyInterface.SetPosition(
                        impl_->ice_support_pad_ids[wi],
                        JPH::RVec3(wx, iceSurfaceY - 0.05f - sag, wz),
                        JPH::EActivation::DontActivate
                    );
                    impl_->ice_pad_parked[wi] = false;
                }
            } else {
                impl_->wheel_on_ice[wi] = false;
                impl_->wheel_submerged[wi] = currentlySubmerged;
                if (!impl_->ice_support_pad_ids[wi].IsInvalid() && !impl_->ice_pad_parked[wi]) {
                    bodyInterface.SetPosition(
                        impl_->ice_support_pad_ids[wi],
                        JPH::RVec3(0.0, -1000.0, 0.0),
                        JPH::EActivation::DontActivate
                    );
                    impl_->ice_pad_parked[wi] = true;
                }
                if (wasOnIce) {
                    brokeAnyIceThisStep = true;
                }
                const bool movingIntoIce = currentlySubmerged && groundSpeed > 0.35f;
                if ((!currentlySubmerged || movingIntoIce) &&
                    iceSample.in_domain &&
                    (movingIntoIce || (iceSample.intact_mask > 0.25f && iceSample.thickness_m > 0.004f &&
                        (wasOnIce || wy <= iceSurfaceY + 0.25f)))) {
                    if (impl_->ice_system->fractureDisc(
                            wx, wz, 0.90f, fwd.GetX(), fwd.GetZ(), groundSpeed, impl_->chassis_mass_kg)) {
                        if (impl_->snow_system) {
                            impl_->snow_system->clearSnowDisc(wx, wz, 1.05f);
                        }
                        impl_->has_pending_ice_break = true;
                        impl_->pending_ice_break_xz = {wx, wz};
                        brokeAnyIceThisStep = true;
                    }
                }
                if (currentlySubmerged) {
                    // Record any remaining unbroken ice around the submerged wheel (stationary freeze-in or load-bearing edge)
                    const auto postWheelSample = movingIntoIce
                        ? impl_->ice_system->sampleAt(wx, wz)
                        : iceSample;
                    if (postWheelSample.intact_mask > 0.20f) {
                        wheelIceThickM[wi] = postWheelSample.thickness_m;
                    }
                }
            }
        }

        const float cx = static_cast<float>(rootPos.GetX());
        const float cz = static_cast<float>(rootPos.GetZ());
        const auto centerSample = impl_->ice_system->sampleAt(cx, cz);
        const bool centerSubmerged = !anyWheelOnIce && centerSample.in_domain &&
            (centerSample.water_depth_m > 0.01f) && (static_cast<float>(rootPos.GetY()) + 0.30f < iceSurfaceY - 0.02f);
        impl_->chassis_submerged = centerSubmerged;

        // Front bumper fracture check (plus rear bumper check for long tracked hulls like MT-LB
        // so both ends fracture and spawn visible shards around the break-through perimeter).
        const float hullHalfZ = impl_->initial_vehicle_config.has_value()
            ? std::max(1.5f, impl_->initial_vehicle_config->chassis.half_extents[2])
            : 1.95f;
        const float bumperDiscR = impl_->is_tracked ? 1.45f : 1.05f;
        if (!centerSubmerged || groundSpeed > 0.35f) {
            const int endCount = impl_->is_tracked ? 2 : 1;
            for (int ei = 0; ei < endCount; ++ei) {
                const float endSign = (ei == 0) ? -1.0f : 1.0f;
                const float zOff = impl_->is_tracked ? (endSign * hullHalfZ) : -1.95f;
                const JPH::RVec3 bumperWorld = rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, 0.40f, zOff));
                if (static_cast<float>(bumperWorld.GetY()) <= iceSurfaceY + 0.35f) {
                    const float bx = static_cast<float>(bumperWorld.GetX());
                    const float bz = static_cast<float>(bumperWorld.GetZ());
                    if (impl_->ice_system->fractureDisc(
                            bx, bz, bumperDiscR, fwd.GetX() * (-endSign), fwd.GetZ() * (-endSign), groundSpeed, impl_->chassis_mass_kg)) {
                        if (impl_->snow_system) {
                            impl_->snow_system->clearSnowDisc(bx, bz, bumperDiscR + 0.15f);
                        }
                        impl_->has_pending_ice_break = true;
                        impl_->pending_ice_break_xz = {bx, bz};
                        brokeAnyIceThisStep = true;
                    }
                }
            }
        }

        float centerSubmergedThickM = 0.0f;
        if (!impl_->ice_support_pad_ids[4].IsInvalid()) {
            if (anyWheelOnIce && centerSample.supportsLoadKg(impl_->chassis_mass_kg)) {
                const float ratio = centerSample.capacity_kg / std::max(1.0f, impl_->chassis_mass_kg);
                const float centerSag = (!centerSample.grounded && ratio < 1.20f)
                    ? (0.04f * std::clamp(1.0f - (ratio - 1.0f) / 0.20f, 0.0f, 1.0f))
                    : 0.0f;
                const float fwdYawLen = std::hypot(fwd.GetX(), fwd.GetZ());
                const float flatYaw = (fwdYawLen > 1.0e-4f) ? std::atan2(-fwd.GetX(), -fwd.GetZ()) : 0.0f;
                const JPH::Quat flatIceRot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), flatYaw);
                bodyInterface.SetPositionAndRotation(
                    impl_->ice_support_pad_ids[4],
                    JPH::RVec3(cx, iceSurfaceY - 0.05f - centerSag, cz),
                    flatIceRot,
                    JPH::EActivation::DontActivate
                );
                impl_->ice_pad_parked[4] = false;
            } else {
                if (!impl_->ice_pad_parked[4]) {
                    bodyInterface.SetPosition(
                        impl_->ice_support_pad_ids[4],
                        JPH::RVec3(0.0, -1000.0, 0.0),
                        JPH::EActivation::DontActivate
                    );
                    impl_->ice_pad_parked[4] = true;
                }
                const bool movingCenterIntoIce = centerSubmerged && groundSpeed > 0.35f;
                if ((!centerSubmerged || movingCenterIntoIce) &&
                    centerSample.in_domain &&
                    (movingCenterIntoIce || (centerSample.intact_mask > 0.25f &&
                        centerSample.thickness_m > 0.004f &&
                        static_cast<float>(rootPos.GetY()) <= iceSurfaceY + 0.20f))) {
                    if (impl_->ice_system->fractureDisc(
                            cx, cz, 1.15f, fwd.GetX(), fwd.GetZ(), groundSpeed, impl_->chassis_mass_kg)) {
                        if (impl_->snow_system) {
                            impl_->snow_system->clearSnowDisc(cx, cz, 1.30f);
                        }
                        impl_->has_pending_ice_break = true;
                        impl_->pending_ice_break_xz = {cx, cz};
                        brokeAnyIceThisStep = true;
                    }
                }
                if (centerSubmerged) {
                    const auto postCenterSample = movingCenterIntoIce
                        ? impl_->ice_system->sampleAt(cx, cz)
                        : centerSample;
                    if (postCenterSample.intact_mask > 0.20f) {
                        centerSubmergedThickM = postCenterSample.thickness_m;
                    }
                }
            }
        }

        // Progressive per-wheel freeze-in, steering lock, & shear break-free threshold
        const bool anySubmerged = impl_->chassis_submerged ||
            impl_->wheel_submerged[0] || impl_->wheel_submerged[1] ||
            impl_->wheel_submerged[2] || impl_->wheel_submerged[3];
        const bool wasEntrapped = impl_->ice_entrapment > 0.01f;
        const bool wasAnyFrozen = impl_->wheel_frozen[0] || impl_->wheel_frozen[1] ||
            impl_->wheel_frozen[2] || impl_->wheel_frozen[3];
        const bool wasFrontLocked = impl_->wheel_frozen[0] || impl_->wheel_frozen[1];

        float maxEngTorque = 360.0f;
        const float baseFirstRatio = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->base_first_gear_ratio
            : kBaseFirstGearRatio;
        float gearRatioAbs = baseFirstRatio;
        if (!impl_->is_tracked) {
        if (auto* wvc = static_cast<JPH::WheeledVehicleController*>(
                impl_->vehicle_constraint->GetController())) {
            maxEngTorque = wvc->GetEngine().mMaxTorque;
            const float curRatio = std::abs(wvc->GetTransmission().GetCurrentRatio());
            const float effectiveLowRange = std::min(
                kLowRangeRatio,
                38.0f / std::max(std::abs(baseFirstRatio), 1.0f)
            );
            const float intendedFirstRatio = impl_->low_range_enabled
                ? (baseFirstRatio * effectiveLowRange)
                : baseFirstRatio;
            gearRatioAbs = (curRatio > 0.1f)
                ? curRatio
                : ((std::abs(impl_->current_forward_input) > 0.05f || std::abs(impl_->target_drive_input) > 0.05f)
                    ? intendedFirstRatio
                    : 0.0f);
        }
        }
        const float tractiveForceN = (std::abs(impl_->current_forward_input) * maxEngTorque * gearRatioAbs) /
            std::max(0.20f, impl_->wheel_radii[0]);
        const float momentumForceN = (groundSpeed > 0.25f)
            ? (groundSpeed * impl_->chassis_mass_kg * 2.5f)
            : 0.0f;
        const float availableShearForceN = tractiveForceN + momentumForceN;

        constexpr float kFreezeLockMaxSpeedMps = 0.55f;
        const bool vehicleMoving = groundSpeed >= kFreezeLockMaxSpeedMps;
        if (anySubmerged && groundSpeed > 0.35f) {
            // Moving vehicle disturbs open/broken water around its hull and wheels, preventing instant refreeze behind it.
            impl_->ice_system->disturbWake(cx, cz, 2.5f, 2.5f);
        }

        float activeMaxThickM = centerSubmergedThickM;
        for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
            const bool wasFrozenW = impl_->wheel_frozen[wi];
            const float hM = wheelIceThickM[wi];
            if (impl_->wheel_submerged[wi] && hM > 0.015f) {
                const float hCm = hM * 100.0f;
                const float wheelBreakForceN = 180.0f * hCm * hCm;
                if (availableShearForceN > wheelBreakForceN) {
                    if (impl_->ice_system->fractureDisc(
                            wheelXZ[wi][0], wheelXZ[wi][1], 1.10f, fwd.GetX(), fwd.GetZ(), groundSpeed, 1.0e9f)) {
                        impl_->has_pending_ice_break = true;
                        impl_->pending_ice_break_xz = {wheelXZ[wi][0], wheelXZ[wi][1]};
                    }
                    impl_->wheel_frozen[wi] = false;
                    impl_->wheel_ice_entrapment[wi] = 0.0f;
                    brokeAnyIceThisStep = true;
                } else {
                    const float rawWheelEnt = std::clamp((hM - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
                    const float targetWheelEnt = vehicleMoving
                        ? (rawWheelEnt * std::clamp(1.0f - (groundSpeed - kFreezeLockMaxSpeedMps) / 3.2f, 0.25f, 1.0f))
                        : rawWheelEnt;
                    const float rampRate = vehicleMoving ? 0.85f : 1.50f;
                    const float curEnt = impl_->wheel_ice_entrapment[wi];
                    if (curEnt < targetWheelEnt) {
                        impl_->wheel_ice_entrapment[wi] = std::min(targetWheelEnt, curEnt + rampRate * dt);
                    } else {
                        impl_->wheel_ice_entrapment[wi] = std::max(targetWheelEnt, curEnt - 2.20f * dt);
                    }

                    const float wheelRimSpeed = std::abs(wheels[wi]->GetAngularVelocity()) * impl_->wheel_radii[wi];
                    const bool wheelSettled = !vehicleMoving && (wheelRimSpeed < 0.85f);
                    if (hM >= 0.020f && wheelSettled && impl_->wheel_ice_entrapment[wi] >= 0.45f) {
                        impl_->wheel_frozen[wi] = true;
                        if (!wasFrozenW) {
                            impl_->wheel_locked_angle_rad[wi] = wheels[wi]->GetRotationAngle();
                        }
                    } else {
                        impl_->wheel_frozen[wi] = false;
                    }
                    activeMaxThickM = std::max(activeMaxThickM, hM);
                }
            } else {
                impl_->wheel_frozen[wi] = false;
                impl_->wheel_ice_entrapment[wi] = std::max(0.0f, impl_->wheel_ice_entrapment[wi] - 3.0f * dt);
            }
        }

        const bool anyWheelFrozen = impl_->wheel_frozen[0] || impl_->wheel_frozen[1] ||
            impl_->wheel_frozen[2] || impl_->wheel_frozen[3];
        if (!anyWheelFrozen && impl_->chassis_submerged && centerSubmergedThickM > 0.015f) {
            const float hCm = centerSubmergedThickM * 100.0f;
            const float chassisBreakForceN = 180.0f * hCm * hCm;
            if (availableShearForceN > chassisBreakForceN) {
                if (impl_->ice_system->fractureDisc(
                        cx, cz, 1.35f, fwd.GetX(), fwd.GetZ(), groundSpeed, 1.0e9f)) {
                    impl_->has_pending_ice_break = true;
                    impl_->pending_ice_break_xz = {cx, cz};
                }
                activeMaxThickM = 0.0f;
                brokeAnyIceThisStep = true;
            }
        }

        float targetGlobalEnt = 0.0f;
        if (anySubmerged && activeMaxThickM > 0.005f) {
            const float rawGlobalEnt = std::clamp((activeMaxThickM - 0.015f) / (0.12f - 0.015f), 0.0f, 1.0f);
            targetGlobalEnt = vehicleMoving
                ? (rawGlobalEnt * std::clamp(1.0f - (groundSpeed - kFreezeLockMaxSpeedMps) / 3.2f, 0.25f, 1.0f))
                : rawGlobalEnt;
        }
        const float globalRampRate = vehicleMoving ? 0.85f : 1.50f;
        if (impl_->ice_entrapment < targetGlobalEnt) {
            impl_->ice_entrapment = std::min(targetGlobalEnt, impl_->ice_entrapment + globalRampRate * dt);
        } else {
            impl_->ice_entrapment = std::max(targetGlobalEnt, impl_->ice_entrapment - 2.50f * dt);
        }

        // Apply progressive hydrodynamic + slush plowing drag while moving through freezing ice
        if (anySubmerged && impl_->ice_entrapment > 0.01f && groundSpeed > 0.05f) {
            const float entNow = impl_->ice_entrapment;
            const float slushLinCoeff = 1100.0f + 4800.0f * entNow;
            const float slushQuadCoeff = 350.0f + 1100.0f * entNow;
            const float rawDragMag = slushLinCoeff * groundSpeed + slushQuadCoeff * groundSpeed * groundSpeed;
            const float maxStepDrag = (0.35f * impl_->chassis_mass_kg * groundSpeed) / dt;
            const float dragMag = std::min(rawDragMag, maxStepDrag);
            const JPH::Vec3 horizDir(chassisVel.GetX() / groundSpeed, 0.0f, chassisVel.GetZ() / groundSpeed);
            bodyInterface.AddForce(
                impl_->chassis_body_id,
                horizDir * (-dragMag),
                rootPos,
                JPH::EActivation::DontActivate
            );
        }

        const bool isFrontLocked = impl_->wheel_frozen[0] || impl_->wheel_frozen[1];
        if (!wasFrontLocked && isFrontLocked && wheels.size() >= 2) {
            impl_->wheel_locked_steer_rad[0] = wheels[0]->GetSteerAngle();
            impl_->wheel_locked_steer_rad[1] = wheels[1]->GetSteerAngle();
        }
        for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
            if (wi < 2 && isFrontLocked) {
                wheels[wi]->SetSteerAngle(impl_->wheel_locked_steer_rad[wi]);
            }
            if (impl_->wheel_frozen[wi]) {
                wheels[wi]->SetAngularVelocity(0.0f);
                wheels[wi]->SetRotationAngle(impl_->wheel_locked_angle_rad[wi]);
            }
        }
        if (impl_->ice_entrapment >= 0.99f) {
            // Hard-lock horizontal chassis motion and yaw for both wheeled and tracked vehicles
            // when fully frozen in ice (100%); thawing above 0 C or scene reset releases it.
            const JPH::Vec3 curLin = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
            bodyInterface.SetLinearVelocity(impl_->chassis_body_id, JPH::Vec3(0.0f, curLin.GetY(), 0.0f));
            const JPH::Vec3 curAng = bodyInterface.GetAngularVelocity(impl_->chassis_body_id);
            bodyInterface.SetAngularVelocity(impl_->chassis_body_id, JPH::Vec3(curAng.GetX(), 0.0f, curAng.GetZ()));
            if (impl_->is_tracked && impl_->vehicle_constraint) {
                if (auto* tv = static_cast<JPH::TrackedVehicleController*>(
                        impl_->vehicle_constraint->GetController())) {
                    tv->GetTracks()[0].mAngularVelocity = 0.0f;
                    tv->GetTracks()[1].mAngularVelocity = 0.0f;
                }
            }
        }

        if (brokeAnyIceThisStep || impl_->ice_entrapment > 0.01f || wasEntrapped ||
            anyWheelFrozen || wasAnyFrozen) {
            bodyInterface.ActivateBody(impl_->chassis_body_id);
        }
    } else {
        impl_->wheel_frozen.fill(false);
        impl_->wheel_ice_entrapment.fill(0.0f);
    }

    // Bumper snow plowing, underbody high-centering drag, and passability limits (no vertical levitation!)
    if (impl_->snow_system && impl_->vehicle_constraint && !impl_->chassis_body_id.IsInvalid()) {
        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        JPH::RVec3 rootPos = JPH::RVec3::sZero();
        JPH::Quat rootRot = JPH::Quat::sIdentity();
        bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, rootPos, rootRot);
        rootRot = rootRot.Normalized();
        const JPH::Vec3 chassisVel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        const JPH::Vec3 chassisAngVel = bodyInterface.GetAngularVelocity(impl_->chassis_body_id);
        const float yawRate = chassisAngVel.GetY();
        const float groundSpeed = std::hypot(chassisVel.GetX(), chassisVel.GetZ());

        const JPH::Vec3 fwdVec = rootRot * JPH::Vec3(0.0f, 0.0f, -1.0f);
        float fwdLen = std::hypot(fwdVec.GetX(), fwdVec.GetZ());
        const float fwdX = (fwdLen > 1.0e-4f) ? (fwdVec.GetX() / fwdLen) : 0.0f;
        const float fwdZ = (fwdLen > 1.0e-4f) ? (fwdVec.GetZ() / fwdLen) : -1.0f;
        const float rightX = -fwdZ;
        const float rightZ = fwdX;

        const float signedFwdSpeed = chassisVel.GetX() * fwdX + chassisVel.GetZ() * fwdZ;
        const bool reverseMode = (signedFwdSpeed < -0.05f);
        const bool hasRearArticulated = impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid();
        JPH::RVec3 rearPos = rootPos;
        JPH::Quat rearRot = rootRot;
        float rfX = fwdX;
        float rfZ = fwdZ;
        float plowSpeedMps = groundSpeed;
        if (hasRearArticulated) {
            bodyInterface.GetPositionAndRotation(impl_->rear_chassis_body_id, rearPos, rearRot);
            rearRot = rearRot.Normalized();
            const JPH::Vec3 rFwd = rearRot * JPH::Vec3(0.0f, 0.0f, -1.0f);
            const float rfLen = std::hypot(rFwd.GetX(), rFwd.GetZ());
            if (rfLen > 1.0e-4f) {
                rfX = rFwd.GetX() / rfLen;
                rfZ = rFwd.GetZ() / rfLen;
            }
            if (reverseMode) {
                const JPH::Vec3 rearVel = bodyInterface.GetLinearVelocity(impl_->rear_chassis_body_id);
                plowSpeedMps = std::hypot(rearVel.GetX(), rearVel.GetZ());
            }
        }

        // On articulated vehicles (K-700), reversing plows with the actual articulated rear frame
        // rather than projecting the front body backward (which swings >2 m sideways at ±35° steer).
        const bool useRearBodyForPlow = hasRearArticulated && reverseMode;
        const float travelDirX = reverseMode ? (useRearBodyForPlow ? -rfX : -fwdX) : fwdX;
        const float travelDirZ = reverseMode ? (useRearBodyForPlow ? -rfZ : -fwdZ) : fwdZ;
        const float activeRightX = useRearBodyForPlow ? -rfZ : rightX;
        const float activeRightZ = useRearBodyForPlow ? rfX : rightZ;

        const auto& cfg = impl_->chassis_config;
        const float activeZLocal = reverseMode ? cfg.rear_bumper_z_offset_m : -cfg.front_bumper_z_offset_m;
        const float activeBumperBottom = reverseMode ? cfg.rear_bumper_bottom_y : cfg.front_bumper_bottom_y;
        float activeHalfWidth = (reverseMode && cfg.rear_bumper_half_width_m > 0.0f)
            ? cfg.rear_bumper_half_width_m
            : cfg.bumper_half_width_m;
        if (useRearBodyForPlow && impl_->initial_vehicle_config.has_value()) {
            // Keep K-700 reverse plow width aligned between rear tires (matching forward quality)
            // instead of carving a 2.48 m+ wide flat-bottomed basin.
            const float rearInnerTrackHalfW = std::max(
                0.70f,
                std::abs(impl_->initial_vehicle_config->wheels[2].attachment_position[0]) -
                    impl_->initial_vehicle_config->wheels[2].width * 0.12f
            );
            activeHalfWidth = std::min(activeHalfWidth, std::max(cfg.bumper_half_width_m, rearInnerTrackHalfW));
        }
        const JPH::RVec3 activeBumperWorld = useRearBodyForPlow
            ? (rearPos + JPH::RVec3(rearRot * JPH::Vec3(0.0f, activeBumperBottom, activeZLocal)))
            : (rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, activeBumperBottom, activeZLocal)));
        const float bx = static_cast<float>(activeBumperWorld.GetX());
        const float bz = static_cast<float>(activeBumperWorld.GetZ());

        const float wheelScale = std::clamp(impl_->wheel_radii[0] / 0.389f, 0.7f, 2.5f);
        const float massRatio = std::clamp(impl_->chassis_mass_kg / 1900.0f, 0.5f, 8.0f);
        const float maxPassCutM = impl_->is_tracked ? 2.0f : (0.30f * wheelScale);
        const float leadingProbeXPre = bx + travelDirX * 0.35f;
        const float leadingProbeZPre = bz + travelDirZ * 0.35f;
        const auto leadingPre = impl_->snow_system->sampleAt(leadingProbeXPre, leadingProbeZPre, impl_->ice_system);
        const float preWallAboveBumperM = leadingPre.on_open_water
            ? 0.0f
            : std::max(0.0f, leadingPre.effective_depth_m - activeBumperBottom);
        const bool wheeledStalledAtWall = !impl_->is_tracked && massRatio < 2.0f &&
            impl_->snow_underbody_stuck &&
            groundSpeed < 0.25f &&
            preWallAboveBumperM > (0.45f * wheelScale);

        offroad::world::BumperPlowResult plowRes{};
        offroad::world::BumperPlowResult pivotRes{};
        const float hullHalfW = cfg.half_extents[0];
        const float hullHalfL = cfg.half_extents[2];
        const float pivotCornerSpeed = std::abs(yawRate) * std::hypot(hullHalfW, hullHalfL);
        const bool isTrackedPivot = impl_->is_tracked && groundSpeed < 0.80f && std::abs(yawRate) > 0.15f;
        if (impl_->snow_system->depthMeters() > 0.004f) {
            if (isTrackedPivot) {
                pivotRes = impl_->snow_system->sweepPivotHullSnow(
                    static_cast<float>(rootPos.GetX()),
                    static_cast<float>(rootPos.GetZ()),
                    fwdX,
                    fwdZ,
                    hullHalfW,
                    hullHalfL,
                    cfg.underbody_clearance_m,
                    chassisVel.GetX(),
                    chassisVel.GetZ(),
                    yawRate,
                    dt
                );
                plowRes = pivotRes;
            } else if (!wheeledStalledAtWall) {
                // For tracked vehicles (MT-LB: outer track edge ±1.425 m, hull ±1.430 m), clear slightly
                // beyond the outer track/hull edge so side berms start cleanly outside the track strip.
                const float bumperPlowHalfW = impl_->is_tracked
                    ? std::max(activeHalfWidth, cfg.half_extents[0] + 0.22f)
                    : activeHalfWidth;
                plowRes = impl_->snow_system->pushSnowBumper(
                    bx,
                    bz,
                    travelDirX,
                    travelDirZ,
                    bumperPlowHalfW,
                    activeBumperBottom,
                    plowSpeedMps,
                    reverseMode,
                    dt,
                    maxPassCutM
                );
            } else {
                plowRes.pile_volume_m3 = impl_->snow_bumper_pile_m3;
                plowRes.cutting_depth_m = preWallAboveBumperM;
                plowRes.actively_plowing = true;
            }
        } else {
            impl_->snow_system->resetPlowState();
        }

        const float cx = static_cast<float>(rootPos.GetX());
        const float cz = static_cast<float>(rootPos.GetZ());
        const auto centerSnow = impl_->snow_system->sampleAt(cx, cz, impl_->ice_system);
        // Flatten the trailing center snow ridge between left/right tire tracks down to underbody
        // clearance AFTER sampling centerSnow so belly high-centering physics remain intact.
        // Keep the active hull footprint clear even when STUCK/BELLY at very low crawl speed so
        // uncarved snow never closes back over the vehicle as a flat lid.
        if (impl_->snow_system->depthMeters() > 0.004f && (impl_->is_tracked || (groundSpeed > 0.05f && !wheeledStalledAtWall))) {
            if (hasRearArticulated) {
                // Keep flattened underbody strip strictly between the wheel track centers (never wider than tires).
                const float bellyHalfW = std::max(
                    0.75f,
                    std::abs(impl_->initial_vehicle_config->wheels[0].attachment_position[0]) -
                        impl_->initial_vehicle_config->wheels[0].width * 0.18f
                );
                // Use live wheel-ground clearance capped safely at underbody_clearance_m so the
                // flattened center strip always sits visibly beneath the axles, frame, and hitch.
                const float frontClearance = std::clamp(cfg.underbody_clearance_m, 0.25f, cfg.underbody_clearance_m);
                const JPH::RVec3 fCenter = rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, 0.0f, -1.55f));
                impl_->snow_system->flattenUnderbodySnow(
                    static_cast<float>(fCenter.GetX()),
                    static_cast<float>(fCenter.GetZ()),
                    fwdX,
                    fwdZ,
                    bellyHalfW,
                    1.75f,
                    frontClearance
                );
                // Sweep the central articulation hinge gap so no spike protrudes even at ±35 deg yaw
                impl_->snow_system->flattenUnderbodySnow(
                    static_cast<float>(rootPos.GetX()),
                    static_cast<float>(rootPos.GetZ()),
                    fwdX,
                    fwdZ,
                    bellyHalfW,
                    1.05f,
                    frontClearance
                );
                const JPH::RVec3 rCenter = rearPos + JPH::RVec3(rearRot * JPH::Vec3(0.0f, 0.0f, 1.55f));
                impl_->snow_system->flattenUnderbodySnow(
                    static_cast<float>(rCenter.GetX()),
                    static_cast<float>(rCenter.GetZ()),
                    rfX,
                    rfZ,
                    bellyHalfW,
                    1.75f,
                    frontClearance
                );
            } else if (impl_->is_tracked) {
                // Flat-bottomed full-hull trench spanning past both outer track edges (±1.425 m)
                // and slightly past bow/stern so no flat snow wall cuts across the hull in deep snow.
                const float trackedBellyHalfW = std::max(1.58f, cfg.half_extents[0] + 0.18f);
                const float trackedBellyHalfL = cfg.half_extents[2] * 1.04f;
                impl_->snow_system->flattenUnderbodySnow(
                    static_cast<float>(rootPos.GetX()),
                    static_cast<float>(rootPos.GetZ()),
                    fwdX,
                    fwdZ,
                    trackedBellyHalfW,
                    trackedBellyHalfL,
                    cfg.underbody_clearance_m,
                    true
                );
            } else {
                const float bellyHalfW = std::max(0.55f, cfg.bumper_half_width_m * 0.85f);
                const float trailZ = reverseMode ? -1.15f : 1.15f;
                const JPH::RVec3 tCenter = rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, 0.0f, trailZ));
                impl_->snow_system->flattenUnderbodySnow(
                    static_cast<float>(tCenter.GetX()),
                    static_cast<float>(tCenter.GetZ()),
                    fwdX,
                    fwdZ,
                    bellyHalfW,
                    0.85f,
                    cfg.underbody_clearance_m
                );
            }
        }
        const float snowWet = centerSnow.wetness;
        const float heavySnowCompBonus = 0.22f * std::max(0.0f, wheelScale - 1.0f);
        const float effBellyClearance = std::max(
            0.20f,
            cfg.underbody_clearance_m + 0.11f + heavySnowCompBonus - 0.14f * snowWet
        );

        // Compute belly snow load/drag from ambient/partially-cleared snow wall above underbody clearance
        // (do not let flattenUnderbodySnow zero out belly drag when plowing through >1 m virgin snow!).
        const float avgWheelSnow = 0.25f * (
            impl_->wheel_snow_depth_m[0] + impl_->wheel_snow_depth_m[1] +
            impl_->wheel_snow_depth_m[2] + impl_->wheel_snow_depth_m[3]
        );
        const float centerAmbientSnow = centerSnow.on_open_water
            ? 0.0f
            : (centerSnow.global_depth_m * std::clamp(1.0f - centerSnow.cleared_factor / 0.55f, 0.0f, 1.0f));
        const float underbellySnow = centerSnow.on_open_water
            ? 0.0f
            : std::max({centerSnow.effective_depth_m, centerAmbientSnow, avgWheelSnow});
        const float bellyExcess = std::max(0.0f, underbellySnow - effBellyClearance);
        const float scaledBellyExcess = bellyExcess * (1.0f + 1.45f * snowWet);
        const float bellyUnloadRamp = 0.16f * (1.0f + 0.65f * std::max(0.0f, wheelScale - 1.0f));
        const float maxBellyUnload = (massRatio > 2.0f) ? 0.74f : 0.92f;

        // High-centering traction unloading: above passability limit (~0.50 m dry for Defender, ~0.85+ m dry for K-700),
        // packed snow beneath the skidplate supports weight and reduces tire bite.
        const float bellyUnload = (impl_->snow_system->depthMeters() > 0.004f && !centerSnow.on_open_water)
            ? std::clamp((scaledBellyExcess - 0.08f) / bellyUnloadRamp, 0.0f, maxBellyUnload)
            : 0.0f;
        for (std::size_t wi = 0; wi < 4; ++wi) {
            const float wBellyEx = std::max(0.0f, impl_->wheel_snow_depth_m[wi] - effBellyClearance) * (1.0f + 1.45f * snowWet);
            const float wUnload = std::clamp((wBellyEx - 0.08f) / bellyUnloadRamp, 0.0f, maxBellyUnload);
            impl_->wheel_belly_unload[wi] = std::max(bellyUnload, wUnload);
        }

        const bool stuckNow = (bellyUnload >= 0.72f) ||
            (plowRes.pile_volume_m3 > (0.50f * std::sqrt(massRatio)) && groundSpeed < 0.25f &&
             std::abs(impl_->current_forward_input) > 0.20f);
        impl_->snow_actively_plowing = plowRes.actively_plowing;
        impl_->snow_reverse_plowing = reverseMode && plowRes.actively_plowing;
        impl_->snow_bumper_pile_m3 = plowRes.pile_volume_m3;
        impl_->snow_bumper_cutting_m = plowRes.cutting_depth_m;
        impl_->snow_underbody_stuck = stuckNow;
        impl_->snow_spray_speed_mps = isTrackedPivot
            ? std::max(groundSpeed, pivotCornerSpeed * 0.65f)
            : groundSpeed;

        const float hw = activeHalfWidth;
        const float bumperY = static_cast<float>(activeBumperWorld.GetY()) + 0.10f;
        impl_->snow_corner_left_world = {bx - activeRightX * hw, bumperY, bz - activeRightZ * hw};
        impl_->snow_corner_right_world = {bx + activeRightX * hw, bumperY, bz + activeRightZ * hw};
        impl_->snow_spray_dir_left_xz = {-activeRightX * 0.92f + travelDirX * 0.38f, 0.0f, -activeRightZ * 0.92f + travelDirZ * 0.38f};
        impl_->snow_spray_dir_right_xz = {activeRightX * 0.92f + travelDirX * 0.38f, 0.0f, activeRightZ * 0.92f + travelDirZ * 0.38f};

        // Horizontal belly + bumper plow drag strictly when moving (for impassable light-wheeled walls,
        // keep full static wall resistance as v -> 0 and prevent forward creep).
        const bool deepWallStop = !impl_->is_tracked && massRatio < 2.0f && preWallAboveBumperM > (0.35f * wheelScale);
        if (!centerSnow.on_open_water && impl_->snow_system->depthMeters() > 0.004f &&
            (groundSpeed >= 0.05f || deepWallStop)) {
            const float speedRamp = deepWallStop
                ? 1.0f
                : std::clamp((groundSpeed - 0.05f) / 0.14f, 0.0f, 1.0f);
            const float dragMassScale = std::sqrt(massRatio);
            const float effectiveBellyExcess = deepWallStop
                ? std::max(scaledBellyExcess, std::max(0.0f, preWallAboveBumperM) * (1.0f + 1.45f * snowWet) * 0.55f)
                : scaledBellyExcess;
            const float bellyDragN = std::clamp(effectiveBellyExcess / 0.18f, 0.0f, 8.0f) * 3600.0f * dragMassScale;
            const float leadingProbeX = bx + travelDirX * 0.35f;
            const float leadingProbeZ = bz + travelDirZ * 0.35f;
            float leadingDepthM = 0.0f;
            bool leadingOpenWater = false;
            if (impl_->is_tracked) {
                float depthSum = 0.0f;
                for (float latFrac : {-0.75f, 0.0f, 0.75f}) {
                    const auto s = impl_->snow_system->sampleAt(
                        leadingProbeX + rightX * (hw * latFrac),
                        leadingProbeZ + rightZ * (hw * latFrac),
                        impl_->ice_system
                    );
                    if (s.on_open_water) {
                        leadingOpenWater = true;
                    } else {
                        depthSum += s.effective_depth_m;
                    }
                }
                leadingDepthM = depthSum / 3.0f;
            } else {
                const auto leadingSnow = impl_->snow_system->sampleAt(
                    leadingProbeX,
                    leadingProbeZ,
                    impl_->ice_system
                );
                leadingOpenWater = leadingSnow.on_open_water;
                leadingDepthM = leadingSnow.effective_depth_m;
            }
            // Use actual remaining snow height at the active leading edge (direction-independent):
            // full drag when entering untouched deep snow, near zero inside any cleared track.
            const float snowWallAboveBumperM = leadingOpenWater
                ? 0.0f
                : std::max(0.0f, leadingDepthM - activeBumperBottom);
            const float wallExcessM = (!impl_->is_tracked && massRatio < 2.0f)
                ? std::max(0.0f, snowWallAboveBumperM - 0.40f * wheelScale)
                : 0.0f;
            const float plowWallScale = 1.0f + snowWallAboveBumperM * 1.40f + wallExcessM * wallExcessM * 8.0f;
            const float rawPlowDragN = (
                plowRes.cutting_depth_m * (3400.0f + 3600.0f * snowWet) +
                plowRes.pile_volume_m3 * (4200.0f + 3800.0f * snowWet)) * dragMassScale * plowWallScale;
            float plowDragN = rawPlowDragN;
            if (impl_->is_tracked) {
                const float smoothAlpha = 1.0f - std::exp(-dt / 0.25f);
                impl_->tracked_plow_drag_smooth_n += (rawPlowDragN - impl_->tracked_plow_drag_smooth_n) * smoothAlpha;
                plowDragN = impl_->tracked_plow_drag_smooth_n;
            }
            const float rawDragN = (bellyDragN + plowDragN) * speedRamp;
            if (rawDragN > 1.0f) {
                const float reportedDragN = deepWallStop
                    ? rawDragN
                    : std::min(rawDragN, (0.65f * impl_->chassis_mass_kg * groundSpeed) / dt);
                const float totalRaw = bellyDragN + plowDragN;
                if (totalRaw > 1.0e-4f) {
                    impl_->last_force_budget.belly_drag_n += reportedDragN * (bellyDragN / totalRaw);
                    impl_->last_force_budget.plow_drag_n += reportedDragN * (plowDragN / totalRaw);
                }
                if (groundSpeed >= 0.002f) {
                    const float maxStepForceN = (deepWallStop ? 0.95f : 0.65f) * (impl_->chassis_mass_kg * groundSpeed) / dt;
                    const float clampedDragN = std::min(rawDragN, maxStepForceN);
                    const JPH::Vec3 horizDir(chassisVel.GetX() / groundSpeed, 0.0f, chassisVel.GetZ() / groundSpeed);
                    const float dragPosY = impl_->is_tracked
                        ? (static_cast<float>(rootPos.GetY()) + cfg.underbody_clearance_m * 0.65f)
                        : ((plowDragN > bellyDragN) ? bumperY : (static_cast<float>(rootPos.GetY()) + cfg.underbody_clearance_m));
                    const JPH::RVec3 forcePos = (plowDragN > bellyDragN)
                        ? JPH::RVec3(bx, dragPosY, bz)
                        : JPH::RVec3(cx, dragPosY, cz);
                    bodyInterface.AddForce(
                        impl_->chassis_body_id,
                        horizDir * (-clampedDragN),
                        forcePos,
                        JPH::EActivation::DontActivate
                    );
                }
            }
            // Hard wall hold when a light wheeled vehicle is already stalled against an impassable deep snow wall:
            // cancel velocity into the wall while keeping vertical suspension and reverse back-out free.
            if (wheeledStalledAtWall && std::abs(impl_->current_forward_input) > 0.05f) {
                const float vIntoWall = chassisVel.GetX() * travelDirX + chassisVel.GetZ() * travelDirZ;
                if (vIntoWall > 0.0f) {
                    bodyInterface.SetLinearVelocity(
                        impl_->chassis_body_id,
                        JPH::Vec3(
                            chassisVel.GetX() - travelDirX * vIntoWall,
                            chassisVel.GetY(),
                            chassisVel.GetZ() - travelDirZ * vIntoWall
                        )
                    );
                }
            }
        } else if (impl_->is_tracked) {
            impl_->tracked_plow_drag_smooth_n = 0.0f;
        }
    } else {
        impl_->tracked_plow_drag_smooth_n = 0.0f;
        impl_->wheel_belly_unload.fill(0.0f);
        impl_->snow_actively_plowing = false;
        impl_->snow_reverse_plowing = false;
        impl_->snow_underbody_stuck = false;
        impl_->snow_bumper_pile_m3 = 0.0f;
        impl_->snow_bumper_cutting_m = 0.0f;
        impl_->snow_spray_speed_mps = 0.0f;
    }

    impl_->last_substep_drive_force_xz = JPH::Vec3::sZero();
    bool treeContactOrUprootThisStep = false;
    JPH::Vec3 preTreeVel = JPH::Vec3::sZero();
    float preTreeHorizSpeed = 0.0f;
    if (!impl_->chassis_body_id.IsInvalid()) {
        preTreeVel = impl_->physics_system->GetBodyInterface().GetLinearVelocity(impl_->chassis_body_id);
        preTreeHorizSpeed = std::hypot(preTreeVel.GetX(), preTreeVel.GetZ());
    }

    // Wheel-to-tree knock-down check: wheels never treat tree trunks as ramps,
    // and heavy vehicles (>= 5000 kg) immediately uproot standing/bending trees on wheel contact.
    if (impl_->vehicle_constraint && !impl_->chassis_body_id.IsInvalid() && !impl_->destructible_trees.empty()) {
        if (impl_->totalWheelCount() == 4) {
            constexpr float kTrunkRadiusM = 0.24f;
            for (std::size_t wi = 0; wi < 4; ++wi) {
                const JPH::Wheel* w = impl_->getWheelPtr(wi);
                const float rW = impl_->wheel_radii[wi];
                const float wheelRimSpeed = std::abs(w->GetAngularVelocity()) * rW;
                if (preTreeHorizSpeed <= 0.20f && wheelRimSpeed <= 0.35f) {
                    continue;
                }
                const JPH::RVec3 hubPos = impl_->getWheelWorldTransform(wi).GetTranslation();
                const float wx = static_cast<float>(hubPos.GetX());
                const float wy = static_cast<float>(hubPos.GetY());
                const float wz = static_cast<float>(hubPos.GetZ());
                const float contactThresh = rW * 0.85f + kTrunkRadiusM;
                const float contactThreshSq = contactThresh * contactThresh;

                for (std::size_t tidx = 0; tidx < impl_->destructible_trees.size(); ++tidx) {
                    auto& rec = impl_->destructible_trees[tidx];
                    if (rec.state != DestructibleTreeState::Standing &&
                        rec.state != DestructibleTreeState::Bending) {
                        continue;
                    }
                    const float tx = rec.config.world_position[0];
                    const float ty = rec.config.world_position[1];
                    const float tz = rec.config.world_position[2];
                    if (wy + rW < ty - 0.25f || wy - rW > ty + 2.80f) {
                        continue;
                    }
                    const float dx = tx - wx;
                    const float dz = tz - wz;
                    const float distSq = dx * dx + dz * dz;
                    if (distSq >= contactThreshSq) {
                        continue;
                    }
                    std::array<float, 3> pDirXZ{0.0f, 0.0f, -1.0f};
                    if (preTreeHorizSpeed > 0.15f) {
                        pDirXZ = {preTreeVel.GetX() / preTreeHorizSpeed, 0.0f, preTreeVel.GetZ() / preTreeHorizSpeed};
                    } else if (distSq > 1.0e-6f) {
                        const float d = std::sqrt(distSq);
                        pDirXZ = {dx / d, 0.0f, dz / d};
                    }
                    const float wheelImpNs = impl_->chassis_mass_kg * std::max(preTreeHorizSpeed, 0.5f) * 0.60f;
                    const float effectiveUproot = rec.config.uproot_impulse_ns * std::max(0.15f, rec.root_integrity);
                    if (impl_->chassis_mass_kg >= 5000.0f || wheelImpNs >= effectiveUproot) {
                        impl_->uprootTreeToDynamic(rec, tidx, pDirXZ, wheelImpNs, true);
                        treeContactOrUprootThisStep = true;
                    } else {
                        if (rec.state == DestructibleTreeState::Standing) {
                            rec.state = DestructibleTreeState::Bending;
                            rec.state_timer_s = 0.0f;
                            impl_->physics_system->GetBodyInterface().SetObjectLayer(rec.body_id, Layers::MOVING);
                            impl_->physics_system->GetBodyInterface().SetMotionType(rec.body_id, JPH::EMotionType::Kinematic, JPH::EActivation::Activate);
                        }
                        rec.active_push_contact = true;
                        rec.last_push_dir_xz = pDirXZ;
                        rec.bend_axis_xz = {pDirXZ[2], 0.0f, -pDirXZ[0]};
                        rec.bend_angular_vel_rad_s += std::clamp(wheelImpNs / std::max(1.0f, rec.config.uproot_impulse_ns), 0.15f, 1.8f);
                        treeContactOrUprootThisStep = true;
                    }
                }
            }
        }
    }

    for (auto& rec : impl_->destructible_trees) {
        if (!treeContactOrUprootThisStep) {
            rec.active_push_contact = false;
        }
        if (rec.state == DestructibleTreeState::Bending && !rec.body_id.IsInvalid()) {
            const JPH::RVec3 basePos(
                rec.config.world_position[0],
                rec.config.world_position[1],
                rec.config.world_position[2]
            );
            const JPH::Quat targetRot = Impl::computeTreeTiltRotation(
                rec.config.yaw_rad,
                rec.bend_axis_xz,
                rec.bend_angle_rad
            );
            impl_->physics_system->GetBodyInterface().MoveKinematic(rec.body_id, basePos, targetRot, dt);
        }
    }

    constexpr int cCollisionSteps = 2;
    const JPH::EPhysicsUpdateError err = impl_->physics_system->Update(
        dt,
        cCollisionSteps,
        impl_->temp_allocator.get(),
        impl_->job_system.get()
    );
    if (!impl_->is_tracked && impl_->vehicle_constraint && !impl_->chassis_body_id.IsInvalid()) {
        const std::size_t wheelTotal = impl_->totalWheelCount();
        const float substepDt = dt / static_cast<float>(cCollisionSteps);
        float totalDriveN = 0.0f;
        for (std::size_t wi = 0; wi < 4 && wi < wheelTotal; ++wi) {
            const JPH::Wheel* w = impl_->getWheelPtr(wi);
            const auto* wv = static_cast<const JPH::WheelWV*>(w);
            const float longForceN = (wv && substepDt > 0.0f) ? (wv->GetLongitudinalLambda() / substepDt) : 0.0f;
            impl_->wheel_longitudinal_force_n[wi] = longForceN;
            totalDriveN += longForceN;
        }
        impl_->last_force_budget.tire_drive_force_n = totalDriveN;
        const JPH::Quat rot = impl_->physics_system->GetBodyInterface().GetRotation(impl_->chassis_body_id);
        const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
        impl_->last_force_budget.gravity_parallel_n = impl_->chassis_mass_kg * 9.81f * fwd.GetY();
    }
    if (impl_->vehicle_constraint && impl_->diff_locks_enabled && impl_->chassis_mass_kg > 5000.0f) {
        const std::size_t wheelTotal = impl_->totalWheelCount();
        const bool anyFrozen = impl_->wheel_frozen[0] || impl_->wheel_frozen[1] ||
            impl_->wheel_frozen[2] || impl_->wheel_frozen[3];
        if (wheelTotal == 4 && impl_->four_wheel_drive_enabled && !anyFrozen) {
            const float commonOmega = 0.25f * (
                impl_->getWheelPtr(0)->GetAngularVelocity() + impl_->getWheelPtr(1)->GetAngularVelocity() +
                impl_->getWheelPtr(2)->GetAngularVelocity() + impl_->getWheelPtr(3)->GetAngularVelocity()
            );
            for (std::size_t wi = 0; wi < 4; ++wi) {
                impl_->getWheelPtr(wi)->SetAngularVelocity(commonOmega);
            }
        }
    }
    if (err != JPH::EPhysicsUpdateError::None) {
        return false;
    }

    {
        const float forceAlpha = 1.0f - std::exp(-dt / 0.055f);
        impl_->smoothed_drive_force_xz += (impl_->last_substep_drive_force_xz - impl_->smoothed_drive_force_xz) * forceAlpha;
    }

    {
        auto& dmgEvents = impl_->scratch_damage_impacts;
        dmgEvents.clear();
        {
            std::lock_guard<std::mutex> lock(impl_->tree_contact_mutex);
            dmgEvents.swap(impl_->pending_damage_impacts);
        }
        for (const auto& dm : dmgEvents) {
            impl_->applyDamageImpact(dm);
        }
        // Apply deflated-tire rolling drag (wheeled) or asymmetric track drag (MT-LB)
        if (!impl_->chassis_body_id.IsInvalid()) {
            JPH::BodyInterface& dmgBI = impl_->physics_system->GetBodyInterface();
            const JPH::Vec3 dmgVel = dmgBI.GetLinearVelocity(impl_->chassis_body_id);
            const float dmgSpd = std::hypot(dmgVel.GetX(), dmgVel.GetZ());
            if (dmgSpd > 0.10f) {
                const JPH::Vec3 hDir(dmgVel.GetX() / dmgSpd, 0.0f, dmgVel.GetZ() / dmgSpd);
                if (impl_->is_tracked) {
                    const JPH::Quat q = dmgBI.GetRotation(impl_->chassis_body_id).Normalized();
                    const JPH::RVec3 p = dmgBI.GetPosition(impl_->chassis_body_id);
                    const JPH::Vec3 right = q * JPH::Vec3(1.0f, 0.0f, 0.0f);
                    for (std::size_t s = 0; s < 2; ++s) {
                        const float td = impl_->damage_state.track_damage[s];
                        if (td > 0.05f) {
                            const float sideSign = (s == 0) ? -1.0f : 1.0f;
                            const float dragN = td * impl_->chassis_mass_kg * 0.45f;
                            dmgBI.AddForce(
                                impl_->chassis_body_id,
                                hDir * (-dragN),
                                p + JPH::RVec3(right * (sideSign * impl_->chassis_config.half_extents[0])),
                                JPH::EActivation::DontActivate
                            );
                        }
                    }
                } else {
                    float totalDefl = 0.0f;
                    for (const auto& wd : impl_->damage_state.wheels) {
                        totalDefl += wd.tire_deflation;
                    }
                    if (totalDefl > 0.01f) {
                        const float flatDragN = totalDefl * (impl_->chassis_mass_kg * 9.81f * 0.055f);
                        dmgBI.AddForce(impl_->chassis_body_id, hDir * (-flatDragN), JPH::EActivation::DontActivate);
                    }
                }
            }
        }
    }

    {
        auto& contactEvents = impl_->scratch_tree_contacts;
        contactEvents.clear();
        {
            std::lock_guard<std::mutex> lock(impl_->tree_contact_mutex);
            contactEvents.swap(impl_->pending_tree_contacts);
        }
        JPH::BodyInterface& treeBodyInterface = impl_->physics_system->GetBodyInterface();
        for (const auto& ev : contactEvents) {
            if (ev.tree_index >= impl_->destructible_trees.size()) {
                continue;
            }
            treeContactOrUprootThisStep = true;
            auto& rec = impl_->destructible_trees[ev.tree_index];
            if (rec.state != DestructibleTreeState::Standing &&
                rec.state != DestructibleTreeState::Bending) {
                continue;
            }
            const std::array<float, 3> axisXZ{ev.push_dir_xz[2], 0.0f, -ev.push_dir_xz[0]};
            if (ev.instant_uproot) {
                impl_->uprootTreeToDynamic(rec, ev.tree_index, ev.push_dir_xz, ev.horiz_impulse_ns, true);
                continue;
            }
            rec.active_push_contact = true;
            rec.last_push_dir_xz = ev.push_dir_xz;
            rec.bend_axis_xz = axisXZ;

            if (ev.is_added && ev.horiz_impulse_ns > 80.0f) {
                if (rec.leaf_burst_cooldown_s <= 0.0f &&
                    (ev.rel_vel_into_tree >= 1.2f || ev.horiz_impulse_ns >= 800.0f)) {
                    TreeImpactLeafBurstEvent burstEv{};
                    burstEv.tree_index = ev.tree_index;
                    burstEv.push_dir_xz = ev.push_dir_xz;
                    burstEv.impact_speed_mps = std::max(
                        std::max(0.0f, ev.rel_vel_into_tree),
                        ev.horiz_impulse_ns / std::max(1.0f, impl_->chassis_mass_kg * 0.45f)
                    );
                    burstEv.horiz_impulse_ns = ev.horiz_impulse_ns;
                    impl_->pending_tree_leaf_bursts.push_back(burstEv);
                    rec.leaf_burst_cooldown_s = 0.55f;
                }
                if (rec.state == DestructibleTreeState::Standing) {
                    rec.state = DestructibleTreeState::Bending;
                    rec.state_timer_s = 0.0f;
                    treeBodyInterface.SetObjectLayer(rec.body_id, Layers::MOVING);
                    treeBodyInterface.SetMotionType(rec.body_id, JPH::EMotionType::Kinematic, JPH::EActivation::Activate);
                }
                if (ev.horiz_impulse_ns >= rec.config.min_bend_impulse_ns) {
                    const float span = std::max(100.0f, rec.config.uproot_impulse_ns - rec.config.min_bend_impulse_ns);
                    const float dmg = std::clamp((ev.horiz_impulse_ns - rec.config.min_bend_impulse_ns) / span, 0.0f, 1.0f);
                    rec.root_integrity = std::max(0.0f, rec.root_integrity - dmg);
                    rec.permanent_lean_rad = (1.0f - rec.root_integrity) * 0.22f;
                    rec.bend_angular_vel_rad_s += 1.4f + dmg * 4.2f;
                    if (rec.root_integrity <= 0.0f) {
                        impl_->uprootTreeToDynamic(rec, ev.tree_index, ev.push_dir_xz, ev.horiz_impulse_ns, true);
                    }
                } else {
                    const float bumpRatio = ev.horiz_impulse_ns / std::max(1.0f, rec.config.min_bend_impulse_ns);
                    rec.bend_angular_vel_rad_s += std::clamp(bumpRatio * 0.85f, 0.12f, 0.85f);
                }
            } else if (!ev.is_added && rec.state == DestructibleTreeState::Standing) {
                rec.state = DestructibleTreeState::Bending;
                rec.state_timer_s = 0.0f;
                treeBodyInterface.SetObjectLayer(rec.body_id, Layers::MOVING);
                treeBodyInterface.SetMotionType(rec.body_id, JPH::EMotionType::Kinematic, JPH::EActivation::Activate);
            }
        }

        const JPH::Vec3 chassisVel = !impl_->chassis_body_id.IsInvalid()
            ? treeBodyInterface.GetLinearVelocity(impl_->chassis_body_id)
            : JPH::Vec3::sZero();

        for (std::size_t idx = 0; idx < impl_->destructible_trees.size(); ++idx) {
            auto& rec = impl_->destructible_trees[idx];
            if (rec.leaf_burst_cooldown_s > 0.0f) {
                rec.leaf_burst_cooldown_s = std::max(0.0f, rec.leaf_burst_cooldown_s - dt);
            }
            switch (rec.state) {
                case DestructibleTreeState::Standing:
                    break;
                case DestructibleTreeState::Bending: {
                    float targetAngle = rec.permanent_lean_rad;
                    float springK = 52.0f;
                    float dampC = 9.5f;
                    if (rec.active_push_contact) {
                        const float pX = rec.last_push_dir_xz[0];
                        const float pZ = rec.last_push_dir_xz[2];
                        const float drivePushN = std::max(
                            0.0f,
                            impl_->smoothed_drive_force_xz.GetX() * pX + impl_->smoothed_drive_force_xz.GetZ() * pZ
                        );
                        const float vToward = std::max(0.0f, chassisVel.GetX() * pX + chassisVel.GetZ() * pZ);
                        const float pushForceN = drivePushN + vToward * impl_->chassis_mass_kg * 1.5f;
                        if (pushForceN > rec.config.root_yield_force_n) {
                            const float excess = (pushForceN - rec.config.root_yield_force_n) /
                                std::max(1.0f, rec.config.root_yield_force_n);
                            const float damageRate = 0.22f + 0.48f * excess;
                            rec.root_integrity = std::max(0.0f, rec.root_integrity - damageRate * dt);
                            rec.permanent_lean_rad = (1.0f - rec.root_integrity) * 0.22f;
                            targetAngle = std::min(0.58f, rec.permanent_lean_rad + 0.12f + 0.32f * (1.0f - rec.root_integrity));
                            springK = 28.0f;
                            dampC = 7.5f;
                        } else {
                            const float flexRatio = std::clamp(
                                pushForceN / std::max(1.0f, rec.config.root_yield_force_n),
                                0.0f,
                                1.0f
                            );
                            targetAngle = rec.permanent_lean_rad + flexRatio * 0.045f;
                        }
                    }

                    const float accel = springK * (targetAngle - rec.bend_angle_rad) - dampC * rec.bend_angular_vel_rad_s;
                    rec.bend_angular_vel_rad_s += accel * dt;
                    if (rec.active_push_contact && rec.bend_angular_vel_rad_s < 0.0f) {
                        rec.bend_angular_vel_rad_s = 0.0f;
                    }
                    rec.bend_angle_rad = std::clamp(rec.bend_angle_rad + rec.bend_angular_vel_rad_s * dt, -0.10f, 0.65f);
                    rec.current_rot = Impl::computeTreeTiltRotation(
                        rec.config.yaw_rad,
                        rec.bend_axis_xz,
                        rec.bend_angle_rad
                    );

                    if (rec.root_integrity <= 0.0f || rec.bend_angle_rad >= 0.54f) {
                        impl_->uprootTreeToDynamic(rec, idx, rec.last_push_dir_xz, 1500.0f, false);
                        treeContactOrUprootThisStep = true;
                    } else if (!rec.active_push_contact &&
                               std::abs(rec.bend_angle_rad - rec.permanent_lean_rad) < 0.002f &&
                               std::abs(rec.bend_angular_vel_rad_s) < 0.02f) {
                        rec.bend_angle_rad = rec.permanent_lean_rad;
                        rec.bend_angular_vel_rad_s = 0.0f;
                        rec.current_rot = Impl::computeTreeTiltRotation(
                            rec.config.yaw_rad,
                            rec.bend_axis_xz,
                            rec.bend_angle_rad
                        );
                        rec.state = DestructibleTreeState::Standing;
                        treeBodyInterface.SetPositionAndRotation(
                            rec.body_id,
                            JPH::RVec3(rec.config.world_position[0], rec.config.world_position[1], rec.config.world_position[2]),
                            rec.current_rot,
                            JPH::EActivation::DontActivate
                        );
                        treeBodyInterface.SetObjectLayer(rec.body_id, Layers::NON_MOVING);
                        treeBodyInterface.SetMotionType(rec.body_id, JPH::EMotionType::Static, JPH::EActivation::DontActivate);
                    }
                    break;
                }
                case DestructibleTreeState::Falling: {
                    rec.state_timer_s += dt;
                    const float slideDamp = std::exp(-3.4f * dt);
                    rec.current_pos[0] += rec.tip_linear_vel_xz[0] * dt;
                    rec.current_pos[2] += rec.tip_linear_vel_xz[2] * dt;
                    rec.tip_linear_vel_xz[0] *= slideDamp;
                    rec.tip_linear_vel_xz[2] *= slideDamp;
                    const float gravAccel = (9.81f / 1.80f) * std::sin(std::clamp(rec.bend_angle_rad, 0.16f, 1.50f));
                    rec.bend_angular_vel_rad_s += gravAccel * dt;
                    rec.bend_angle_rad = std::min(1.50f, rec.bend_angle_rad + rec.bend_angular_vel_rad_s * dt);
                    rec.current_rot = Impl::computeTreeTiltRotation(
                        rec.config.yaw_rad,
                        rec.bend_axis_xz,
                        rec.bend_angle_rad
                    );
                    if (rec.bend_angle_rad >= 1.48f || rec.state_timer_s >= 1.8f) {
                        rec.state = DestructibleTreeState::Downed;
                        rec.state_timer_s = 0.0f;
                        rec.bend_angular_vel_rad_s = 0.0f;
                    }
                    break;
                }
                case DestructibleTreeState::Downed: {
                    rec.state_timer_s += dt;
                    if (rec.state_timer_s >= 4.5f) {
                        rec.state = DestructibleTreeState::Despawning;
                        rec.state_timer_s = 0.0f;
                        rec.downed_pos = rec.current_pos;
                        rec.downed_rot = rec.current_rot;
                    }
                    break;
                }
                case DestructibleTreeState::Despawning: {
                    constexpr float kDespawnDurationSec = 2.5f;
                    constexpr float kMaxSinkMeters = 0.45f;
                    rec.state_timer_s += dt;
                    const float t = std::clamp(rec.state_timer_s / kDespawnDurationSec, 0.0f, 1.0f);
                    rec.fade_alpha = 1.0f - t;
                    rec.sink_offset_m = t * kMaxSinkMeters;
                    rec.current_pos = {
                        rec.downed_pos[0],
                        rec.downed_pos[1] - rec.sink_offset_m,
                        rec.downed_pos[2]
                    };
                    rec.current_rot = rec.downed_rot;
                    if (rec.state_timer_s >= kDespawnDurationSec) {
                        rec.state = DestructibleTreeState::Removed;
                        rec.fade_alpha = 0.0f;
                        if (!rec.body_id.IsInvalid()) {
                            treeBodyInterface.RemoveBody(rec.body_id);
                            treeBodyInterface.DestroyBody(rec.body_id);
                            rec.body_id = JPH::BodyID();
                        }
                    }
                    break;
                }
                case DestructibleTreeState::Removed:
                    break;
            }
        }
    }

    // Hard velocity-spike guard: tree contacts/transitions may never accelerate or launch the vehicle.
    if (treeContactOrUprootThisStep && !impl_->chassis_body_id.IsInvalid()) {
        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        const JPH::Vec3 postVel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        const float postHoriz = std::hypot(postVel.GetX(), postVel.GetZ());
        if (postHoriz > preTreeHorizSpeed + 0.15f && postHoriz > 0.10f) {
            const float targetHoriz = preTreeHorizSpeed + 0.05f;
            const float scale = targetHoriz / postHoriz;
            bodyInterface.SetLinearVelocity(
                impl_->chassis_body_id,
                JPH::Vec3(postVel.GetX() * scale, std::min(postVel.GetY(), preTreeVel.GetY() + 0.15f), postVel.GetZ() * scale)
            );
        }
    }

    const bool anyWheelFrozenPost = impl_->wheel_frozen[0] || impl_->wheel_frozen[1] ||
        impl_->wheel_frozen[2] || impl_->wheel_frozen[3];
    if ((impl_->ice_entrapment > 0.01f || anyWheelFrozenPost) && !impl_->chassis_body_id.IsInvalid()) {
        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        const float ent = impl_->ice_entrapment;
        const bool allWheelsFrozen = impl_->wheel_frozen[0] && impl_->wheel_frozen[1] &&
            impl_->wheel_frozen[2] && impl_->wheel_frozen[3];
        const JPH::Vec3 postVel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        const float postGroundSpeed = std::hypot(postVel.GetX(), postVel.GetZ());
        if ((ent >= 0.75f || allWheelsFrozen) && postGroundSpeed < 0.45f) {
            bodyInterface.SetLinearVelocity(impl_->chassis_body_id, JPH::Vec3::sZero());
            bodyInterface.SetAngularVelocity(impl_->chassis_body_id, JPH::Vec3::sZero());
        } else {
            const float dampRate = (postGroundSpeed >= 0.45f) ? (ent * 1.8f) : (ent * 12.0f);
            const float damp = std::exp(-dampRate * dt);
            bodyInterface.SetLinearVelocity(
                impl_->chassis_body_id,
                postVel * damp
            );
            bodyInterface.SetAngularVelocity(
                impl_->chassis_body_id,
                bodyInterface.GetAngularVelocity(impl_->chassis_body_id) * damp
            );
        }
        if (impl_->vehicle_constraint) {
            const auto& wheels = impl_->vehicle_constraint->GetWheels();
            const bool frontLocked = impl_->wheel_frozen[0] || impl_->wheel_frozen[1];
            const float wheelDamp = std::exp(-ent * 5.0f * dt);
            for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
                if (wi < 2 && frontLocked) {
                    wheels[wi]->SetSteerAngle(impl_->wheel_locked_steer_rad[wi]);
                }
                if (impl_->wheel_frozen[wi]) {
                    wheels[wi]->SetAngularVelocity(0.0f);
                    wheels[wi]->SetRotationAngle(impl_->wheel_locked_angle_rad[wi]);
                } else if (ent > 0.01f && (impl_->wheel_submerged[wi] || ent >= 0.50f)) {
                    wheels[wi]->SetAngularVelocity(wheels[wi]->GetAngularVelocity() * wheelDamp);
                }
            }
            if (frontLocked && impl_->wheel_base_max_steer_rad[0] > 1.0e-4f) {
                const float avgLockedSteer = 0.5f * (impl_->wheel_locked_steer_rad[0] + impl_->wheel_locked_steer_rad[1]);
                impl_->current_steering_input = std::clamp(
                    -avgLockedSteer / impl_->wheel_base_max_steer_rad[0],
                    -1.0f,
                    1.0f
                );
            }
        }
    }

    if (!impl_->chassis_body_id.IsInvalid() && impl_->has_prev_chassis_vel) {
        const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        const JPH::Vec3 curVel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
        const JPH::Quat rot = bodyInterface.GetRotation(impl_->chassis_body_id);
        const JPH::Vec3 right = rot * JPH::Vec3(1.0f, 0.0f, 0.0f);
        impl_->last_lateral_accel_mps2 = ((curVel - impl_->prev_chassis_vel) / dt).Dot(right);
    }

    if (impl_->vehicle_constraint) {
        const std::size_t wheelTotal = impl_->totalWheelCount();
        if (wheelTotal == 4) {
            for (std::size_t i = 0; i < 4; ++i) {
                const JPH::Wheel* w = impl_->getWheelPtr(i);
                if (!w) continue;
                const float curLen = w->GetSuspensionLength();
                impl_->last_wheel_velocities[i] = impl_->has_prev_wheel_lengths
                    ? (curLen - impl_->prev_wheel_lengths[i]) / dt
                    : 0.0f;
                constexpr int kCollisionSteps = 2;
                const float substepDt = dt / static_cast<float>(kCollisionSteps);
                impl_->last_wheel_forces[i] = w->HasContact()
                    ? (w->GetSuspensionLambda() / substepDt)
                    : 0.0f;
            }
        }
        if (impl_->is_tracked) {
            if (const auto* tv = static_cast<const JPH::TrackedVehicleController*>(
                    impl_->vehicle_constraint->GetController())) {
                const auto& tracks = tv->GetTracks();
                for (int s = 0; s < 2; ++s) {
                    const float linVel = tracks[s].mAngularVelocity * impl_->track_wheel_radius_m;
                    impl_->track_linear_vel_mps[s] = std::isfinite(linVel) ? linVel : 0.0f;
                    impl_->track_scroll_dist_m[s] += impl_->track_linear_vel_mps[s] * dt;
                }
            }
            const auto& tvWheels = impl_->vehicle_constraint->GetWheels();
            constexpr int kCollisionSteps = 2;
            const float substepDt = dt / static_cast<float>(kCollisionSteps);
            for (std::size_t wi = 0; wi < 12 && wi < tvWheels.size(); ++wi) {
                const JPH::Wheel* w = tvWheels[wi];
                impl_->track_wheel_lengths[wi] = w->GetSuspensionLength();
                impl_->track_wheel_forces[wi] = w->HasContact()
                    ? (w->GetSuspensionLambda() / substepDt)
                    : 0.0f;
            }
            for (std::size_t ci = 0; ci < 4; ++ci) {
                const std::size_t wi = Impl::kTrackCornerIndices[ci];
                impl_->last_wheel_forces[ci] = impl_->track_wheel_forces[wi];
            }
        }
        if (!impl_->is_tracked && !impl_->low_range_enabled && impl_->current_forward_input > 0.25f &&
            !impl_->chassis_body_id.IsInvalid()) {
            const JPH::Vec3 curVel = impl_->physics_system->GetBodyInterface().GetLinearVelocity(impl_->chassis_body_id);
            const float curGroundSpeed = std::hypot(curVel.GetX(), curVel.GetZ());
            if (auto* wvc = static_cast<JPH::WheeledVehicleController*>(
                    impl_->vehicle_constraint->GetController())) {
                auto& trans = wvc->GetTransmission();
                const float shiftDownRpm = impl_->initial_vehicle_config.has_value()
                    ? impl_->initial_vehicle_config->shift_down_rpm
                    : 1400.0f;
                if (trans.mMode == JPH::ETransmissionMode::Auto &&
                    trans.GetCurrentGear() > 1 &&
                    (curGroundSpeed < 1.35f ||
                     (curGroundSpeed < 2.20f && wvc->GetEngine().GetCurrentRPM() < shiftDownRpm * 1.15f))) {
                    trans.Set(1, 1.0f);
                }
            }
        }
    }

    if (impl_->tire_track_system) {
        // Always run the original TireTrackSystem::update() path for all vehicles so MT-LB
        // keeps identical crisp straight-line transverse grouser marks.
        impl_->tire_track_system->update(wheelContactSamples());

        // Only fill interior track stations (1..7) when MT-LB is genuinely pivoting in place.
        if (impl_->is_tracked && impl_->vehicle_constraint && impl_->vehicle_constraint->GetWheels().size() >= 12) {
            const auto& tvWheels = impl_->vehicle_constraint->GetWheels();
            const std::uint8_t profId = impl_->initial_vehicle_config.has_value()
                ? impl_->initial_vehicle_config->tread_profile_id
                : 2u;
            const float trackWidthM = std::max(0.18f, impl_->track_width_m);
            const JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
            const JPH::Vec3 cVel = bi.GetLinearVelocity(impl_->chassis_body_id);
            const float chassisHorizSpeed = std::hypot(cVel.GetX(), cVel.GetZ());
            const float absYawRate = std::abs(bi.GetAngularVelocity(impl_->chassis_body_id).GetY());
            const bool oppositeTracks = (impl_->track_ratio[0] * impl_->track_ratio[1]) < -0.1f;
            const bool allowPivotFill = oppositeTracks || (absYawRate > 0.18f && chassisHorizSpeed < 1.2f);

            for (std::size_t side = 0; side < 2; ++side) {
                const JPH::Wheel* wFront = tvWheels[side * 6];
                const JPH::Wheel* wRear = tvWheels[side * 6 + 5];
                if (!wFront->HasContact() || !wRear->HasContact()) {
                    for (std::size_t st = 0; st < Impl::kTrackedStripSamplesPerSide; ++st) {
                        impl_->tracked_strip_has_anchor[side * Impl::kTrackedStripSamplesPerSide + st] = false;
                    }
                    continue;
                }
                const JPH::RVec3 pFront = wFront->GetContactPosition();
                const JPH::RVec3 pRear = wRear->GetContactPosition();
                const JPH::Vec3 cn = wFront->GetContactNormal();
                const JPH::Vec3 clat = wFront->GetContactLateral().NormalizedOr(JPH::Vec3(1.0f, 0.0f, 0.0f));
                float loadSum = 0.0f;
                for (std::size_t k = 0; k < 6; ++k) {
                    if (tvWheels[side * 6 + k]->HasContact()) {
                        loadSum += impl_->track_wheel_forces[side * 6 + k];
                    }
                }
                const float baseComp = std::clamp(0.55f + 0.35f * ((loadSum / 6.0f) / 10000.0f), 0.55f, 0.95f);

                for (std::size_t st = 1; st + 1 < Impl::kTrackedStripSamplesPerSide; ++st) {
                    const std::size_t slot = side * Impl::kTrackedStripSamplesPerSide + st;
                    const float frac = static_cast<float>(st) / static_cast<float>(Impl::kTrackedStripSamplesPerSide - 1);
                    const JPH::RVec3 curP = pFront + (pRear - pFront) * frac;
                    const std::array<float, 3> curPos{
                        static_cast<float>(curP.GetX()),
                        static_cast<float>(curP.GetY()),
                        static_cast<float>(curP.GetZ())
                    };
                    const std::array<float, 3> curLat{clat.GetX(), clat.GetY(), clat.GetZ()};
                    if (!impl_->tracked_strip_has_anchor[slot] || !allowPivotFill) {
                        impl_->tracked_strip_has_anchor[slot] = true;
                        impl_->tracked_strip_anchor_pos[slot] = curPos;
                        impl_->tracked_strip_anchor_lat[slot] = curLat;
                        continue;
                    }
                    const auto& ancPos = impl_->tracked_strip_anchor_pos[slot];
                    const float dx = curPos[0] - ancPos[0];
                    const float dy = curPos[1] - ancPos[1];
                    const float dz = curPos[2] - ancPos[2];
                    if (std::sqrt(dx * dx + dy * dy + dz * dz) < 0.08f) {
                        continue;
                    }

                    offroad::world::TireTrackSegment seg{};
                    seg.start_pos = ancPos;
                    seg.end_pos = curPos;
                    seg.start_lateral = impl_->tracked_strip_anchor_lat[slot];
                    seg.end_lateral = curLat;
                    seg.contact_normal = {cn.GetX(), cn.GetY(), cn.GetZ()};
                    seg.width_m = trackWidthM * 1.08f;
                    seg.base_wheel_width_m = trackWidthM;
                    seg.compaction_intensity = baseComp;
                    seg.slip_intensity = 0.45f;
                    seg.wheel_index = static_cast<std::uint8_t>(side * 2);
                    seg.tread_profile_id = profId;
                    const float sandF = offroad::world::getSandFactor(
                        0.5f * (seg.start_pos[0] + seg.end_pos[0]),
                        0.5f * (seg.start_pos[2] + seg.end_pos[2])
                    );
                    impl_->tire_track_system->stampDirectSegment(seg, sandF);

                    impl_->tracked_strip_anchor_pos[slot] = curPos;
                    impl_->tracked_strip_anchor_lat[slot] = curLat;
                }
            }
        }
    }

    if (!impl_->in_step_frame) {
        impl_->syncRenderPosesToCurrent();
    }

    return true;
}

bool PhysicsWorld::isPaused() const noexcept {
    return impl_ ? impl_->paused : true;
}

void PhysicsWorld::setPaused(bool paused) noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->paused != paused) {
        impl_->paused = paused;
        impl_->accumulator = 0.0f;
        impl_->syncRenderPosesToCurrent();
    }
    if (!paused) {
        impl_->has_started_simulation = true;
        impl_->placement_mode_active = false;
    }
}

void PhysicsWorld::togglePaused() noexcept {
    if (!impl_) {
        return;
    }
    setPaused(!impl_->paused);
}

void PhysicsWorld::setSteeringTarget(float targetRightInput) noexcept {
    if (!impl_) {
        return;
    }
    impl_->target_steering_input = std::isfinite(targetRightInput)
        ? std::clamp(targetRightInput, -1.0f, 1.0f)
        : 0.0f;
}

float PhysicsWorld::steeringInput() const noexcept {
    return impl_ ? impl_->current_steering_input : 0.0f;
}

void PhysicsWorld::setDriveTarget(float targetDriveInput) noexcept {
    if (!impl_) {
        return;
    }
    impl_->target_drive_input = std::isfinite(targetDriveInput)
        ? std::clamp(targetDriveInput, -1.0f, 1.0f)
        : 0.0f;
}

float PhysicsWorld::throttleInput() const noexcept {
    return impl_ ? std::abs(impl_->current_forward_input) : 0.0f;
}

float PhysicsWorld::brakeInput() const noexcept {
    return impl_ ? impl_->current_brake_input : 0.0f;
}

void PhysicsWorld::setHandBrakeTarget(float targetHandBrakeInput) noexcept {
    if (!impl_) {
        return;
    }
    impl_->target_hand_brake_input = std::isfinite(targetHandBrakeInput)
        ? std::clamp(targetHandBrakeInput, 0.0f, 1.0f)
        : 0.0f;
}

void PhysicsWorld::toggleHandBrake() noexcept {
    if (!impl_ || impl_->paused) {
        return;
    }
    impl_->target_hand_brake_input = (impl_->target_hand_brake_input >= 0.5f) ? 0.0f : 1.0f;
    impl_->current_hand_brake_input = impl_->target_hand_brake_input;
}

float PhysicsWorld::handBrakeInput() const noexcept {
    return impl_ ? impl_->current_hand_brake_input : 0.0f;
}

namespace {

void applyDrivetrainSettings(
    JPH::VehicleConstraint* constraint,
    bool fourWheelDrive,
    bool diffLocksEnabled
) noexcept {
    if (!constraint) {
        return;
    }
    auto* controller = static_cast<JPH::WheeledVehicleController*>(constraint->GetController());
    if (!controller) {
        return;
    }
    constexpr float kOpenSlip = std::numeric_limits<float>::max();
    constexpr float kLockedSlip = 1.05f; // Strictly > 1.0f per Jolt requirements

    const float frontTorque = fourWheelDrive ? 0.5f : 0.0f;
    const float rearTorque = fourWheelDrive ? 0.5f : 1.0f;
    const float centerSlip = fourWheelDrive ? kLockedSlip : kOpenSlip;
    const float axleSlip = diffLocksEnabled ? kLockedSlip : kOpenSlip;

    controller->SetDifferentialLimitedSlipRatio(centerSlip);
    auto& diffs = controller->GetDifferentials();
    if (diffs.size() >= 2) {
        diffs[0].mEngineTorqueRatio = frontTorque;
        diffs[0].mLeftRightSplit = 0.5f;
        diffs[0].mLimitedSlipRatio = axleSlip;
        diffs[1].mEngineTorqueRatio = rearTorque;
        diffs[1].mLeftRightSplit = 0.5f;
        diffs[1].mLimitedSlipRatio = axleSlip;
    }
}

void applyArticulatedDrivetrain(
    JPH::VehicleConstraint* frontConstraint,
    JPH::VehicleConstraint* rearConstraint,
    float baseMaxTorque,
    bool fourWheelDrive,
    bool diffLocksEnabled
) noexcept {
    constexpr float kOpenSlip = std::numeric_limits<float>::max();
    constexpr float kLockedSlip = 1.05f;
    const float axleSlip = diffLocksEnabled ? kLockedSlip : kOpenSlip;
    const float frontTorque = fourWheelDrive ? (0.5f * baseMaxTorque) : 0.0f;
    const float rearTorque = fourWheelDrive ? (0.5f * baseMaxTorque) : baseMaxTorque;
    auto configureOne = [&](JPH::VehicleConstraint* vc, float maxTorque) {
        if (!vc) return;
        auto* ctrl = static_cast<JPH::WheeledVehicleController*>(vc->GetController());
        if (!ctrl) return;
        ctrl->GetEngine().mMaxTorque = maxTorque;
        ctrl->SetDifferentialLimitedSlipRatio(kOpenSlip);
        auto& diffs = ctrl->GetDifferentials();
        if (!diffs.empty()) {
            diffs[0].mEngineTorqueRatio = 1.0f; // Jolt requires sum == 1.0; 2H disconnects clutch/gear below
            diffs[0].mLeftRightSplit = 0.5f;
            diffs[0].mLimitedSlipRatio = axleSlip;
        }
        if (maxTorque <= 0.0f) {
            ctrl->GetTransmission().Set(0, 0.0f);
        }
    };
    configureOne(frontConstraint, frontTorque);
    configureOne(rearConstraint, rearTorque);
}

} // namespace

void PhysicsWorld::setLowRange(bool enabled) noexcept {
    if (!impl_) {
        return;
    }
    impl_->low_range_enabled = enabled;
    if (impl_->is_tracked) {
        return;
    }
    if (impl_->vehicle_constraint) {
        const float baseMaxTorque = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->engine_max_torque_nm
            : 560.0f;
        const float baseFirst = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->base_first_gear_ratio
            : kBaseFirstGearRatio;
        const float baseReverse = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->base_reverse_gear_ratio
            : kBaseReverseGearRatio;
        const float baseShiftUp = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->shift_up_rpm
            : 3400.0f;
        const float effectiveLowRange = (impl_->chassis_mass_kg > 5000.0f)
            ? std::min(kLowRangeRatio, 54.0f / std::max(std::abs(baseFirst), 1.0f))
            : std::min(kLowRangeRatio, 38.0f / std::max(std::abs(baseFirst), 1.0f));
        auto updateTrans = [&](JPH::VehicleConstraint* vc, bool setEngineMax) {
            if (!vc) return;
            if (auto* controller = static_cast<JPH::WheeledVehicleController*>(vc->GetController())) {
                auto& trans = controller->GetTransmission();
                auto& engine = controller->GetEngine();
                if (enabled) {
                    if (!trans.mGearRatios.empty()) {
                        trans.mGearRatios[0] = baseFirst * effectiveLowRange;
                    }
                    if (!trans.mReverseGearRatios.empty()) {
                        trans.mReverseGearRatios[0] = baseReverse * effectiveLowRange;
                    }
                    trans.mShiftUpRPM = 100000.0f;
                    if (setEngineMax) engine.mMaxTorque = baseMaxTorque;
                    if (trans.GetCurrentGear() > 1) {
                        trans.Set(1, 1.0f);
                    }
                } else {
                    if (!trans.mGearRatios.empty()) {
                        trans.mGearRatios[0] = baseFirst;
                    }
                    if (!trans.mReverseGearRatios.empty()) {
                        trans.mReverseGearRatios[0] = baseReverse;
                    }
                    trans.mShiftUpRPM = baseShiftUp;
                    if (setEngineMax) engine.mMaxTorque = baseMaxTorque;
                }
            }
        };
        if (impl_->is_articulated) {
            updateTrans(impl_->vehicle_constraint.GetPtr(), false);
            updateTrans(impl_->rear_vehicle_constraint.GetPtr(), false);
            applyArticulatedDrivetrain(
                impl_->vehicle_constraint.GetPtr(),
                impl_->rear_vehicle_constraint.GetPtr(),
                baseMaxTorque,
                impl_->four_wheel_drive_enabled,
                impl_->diff_locks_enabled
            );
        } else {
            updateTrans(impl_->vehicle_constraint.GetPtr(), true);
            applyDrivetrainSettings(
                impl_->vehicle_constraint.GetPtr(),
                impl_->four_wheel_drive_enabled,
                impl_->diff_locks_enabled
            );
        }
    }
}

void PhysicsWorld::toggleLowRange() noexcept {
    if (!impl_) {
        return;
    }
    setLowRange(!impl_->low_range_enabled);
}

bool PhysicsWorld::isLowRange() const noexcept {
    return impl_ ? impl_->low_range_enabled : false;
}

void PhysicsWorld::setFourWheelDrive(bool enabled) noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->is_tracked) {
        impl_->four_wheel_drive_enabled = true;
        return;
    }
    impl_->four_wheel_drive_enabled = enabled;
    if (impl_->is_articulated) {
        const float baseMaxTorque = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->engine_max_torque_nm
            : 1150.0f;
        applyArticulatedDrivetrain(
            impl_->vehicle_constraint.GetPtr(),
            impl_->rear_vehicle_constraint.GetPtr(),
            baseMaxTorque,
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
    } else {
        applyDrivetrainSettings(
            impl_->vehicle_constraint.GetPtr(),
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
    }
}

void PhysicsWorld::toggleFourWheelDrive() noexcept {
    if (!impl_ || impl_->is_tracked) {
        return;
    }
    setFourWheelDrive(!impl_->four_wheel_drive_enabled);
}

bool PhysicsWorld::isFourWheelDrive() const noexcept {
    return impl_ ? impl_->four_wheel_drive_enabled : false;
}

void PhysicsWorld::setDiffLocks(bool enabled) noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->is_tracked) {
        impl_->diff_locks_enabled = true;
        return;
    }
    impl_->diff_locks_enabled = enabled;
    if (impl_->is_articulated) {
        const float baseMaxTorque = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->engine_max_torque_nm
            : 1150.0f;
        applyArticulatedDrivetrain(
            impl_->vehicle_constraint.GetPtr(),
            impl_->rear_vehicle_constraint.GetPtr(),
            baseMaxTorque,
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
    } else {
        applyDrivetrainSettings(
            impl_->vehicle_constraint.GetPtr(),
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
    }
}

void PhysicsWorld::toggleDiffLocks() noexcept {
    if (!impl_ || impl_->is_tracked) {
        return;
    }
    setDiffLocks(!impl_->diff_locks_enabled);
}

bool PhysicsWorld::isDiffLocksEnabled() const noexcept {
    return impl_ ? impl_->diff_locks_enabled : false;
}

DrivetrainState PhysicsWorld::drivetrainState() const noexcept {
    DrivetrainState state{};
    if (!impl_) {
        return state;
    }
    state.four_wheel_drive = impl_->four_wheel_drive_enabled;
    state.diff_locks_enabled = impl_->diff_locks_enabled;
    constexpr float kOpenSlip = std::numeric_limits<float>::max();
    constexpr float kLockedSlip = 1.05f;
    state.front_torque_ratio = impl_->four_wheel_drive_enabled ? 0.5f : 0.0f;
    state.rear_torque_ratio = impl_->four_wheel_drive_enabled ? 0.5f : 1.0f;
    state.center_limited_slip_ratio = impl_->four_wheel_drive_enabled ? kLockedSlip : kOpenSlip;
    state.front_limited_slip_ratio = impl_->diff_locks_enabled ? kLockedSlip : kOpenSlip;
    state.rear_limited_slip_ratio = impl_->diff_locks_enabled ? kLockedSlip : kOpenSlip;
    if (!impl_->is_tracked && impl_->vehicle_constraint) {
        if (const auto* controller = static_cast<const JPH::WheeledVehicleController*>(
                impl_->vehicle_constraint->GetController())) {
            state.center_limited_slip_ratio = controller->GetDifferentialLimitedSlipRatio();
            const auto& diffs = controller->GetDifferentials();
            if (diffs.size() >= 2) {
                state.front_torque_ratio = diffs[0].mEngineTorqueRatio;
                state.front_limited_slip_ratio = diffs[0].mLimitedSlipRatio;
                state.rear_torque_ratio = diffs[1].mEngineTorqueRatio;
                state.rear_limited_slip_ratio = diffs[1].mLimitedSlipRatio;
            }
        }
    }
    return state;
}

void PhysicsWorld::recoverVehicleInPlace() noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return;
    }

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    JPH::RVec3 pos{};
    JPH::Quat rot{};
    bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, pos, rot);

    // Compute yaw from projected forward (-Z) vector in XZ plane; fallback to right (+X) if vertical
    const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
    float fx = fwd.GetX();
    float fz = fwd.GetZ();
    if (fx * fx + fz * fz < 1.0e-4f) {
        const JPH::Vec3 right = rot * JPH::Vec3(1.0f, 0.0f, 0.0f);
        fx = right.GetZ();
        fz = -right.GetX();
    }
    const float yaw = (fx * fx + fz * fz > 1.0e-6f) ? std::atan2(-fx, -fz) : 0.0f;
    const JPH::Quat targetRot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), yaw);

    // Reset sand sinkage & restore Jolt wheel attachment/radius so wheels are freed from dug ruts
    impl_->wheel_sand_factor.fill(0.0f);
    impl_->wheel_snow_depth_m.fill(0.0f);
    impl_->wheel_snow_compaction.fill(0.0f);
    impl_->wheel_snow_wetness.fill(0.0f);
    impl_->last_force_budget = ForceBudgetTelemetry{};
    impl_->wheel_longitudinal_force_n.fill(0.0f);
    impl_->wheel_has_last_snow_carve.fill(false);
    impl_->resetDamage();
    impl_->snow_actively_plowing = false;
    impl_->snow_reverse_plowing = false;
    impl_->snow_underbody_stuck = false;
    impl_->snow_bumper_pile_m3 = 0.0f;
    impl_->snow_bumper_cutting_m = 0.0f;
    impl_->snow_spray_speed_mps = 0.0f;
    impl_->track_low_gear_hold = false;
    impl_->tracked_plow_drag_smooth_n = 0.0f;
    impl_->tracked_strip_has_anchor.fill(false);
    if (impl_->snow_system) {
        impl_->snow_system->resetPlowState();
    }
    impl_->wheel_extra_sinkage_m.fill(0.0f);
    impl_->wheel_own_sinkage_m.fill(0.0f);
    impl_->wheel_sinkage_m.fill(0.0f);
    impl_->wheel_dig_rate_mps.fill(0.0f);
    impl_->wheel_on_ice.fill(false);
    impl_->wheel_submerged.fill(false);
    impl_->wheel_frozen.fill(false);
    impl_->wheel_ice_entrapment.fill(0.0f);
    impl_->wheel_locked_steer_rad.fill(0.0f);
    impl_->wheel_locked_angle_rad.fill(0.0f);
    impl_->chassis_submerged = false;
    impl_->ice_entrapment = 0.0f;
    if (impl_->vehicle_constraint) {
        const std::size_t wheelTotal = impl_->totalWheelCount();
        for (std::size_t i = 0; i < 4 && i < wheelTotal; ++i) {
            JPH::Wheel* w = impl_->getWheelPtr(i);
            auto* wsMut = const_cast<JPH::WheelSettings*>(w->GetSettings());
            wsMut->mPosition.SetY(impl_->wheel_base_attachment_y[i]);
            wsMut->mSuspensionSpring.mDamping = impl_->wheel_base_damping_ratio[i];
            wsMut->mRadius = impl_->wheel_radii[i];
            w->SetAngularVelocity(0.0f);
        }
        if (impl_->is_tracked) {
            const auto& allWheels = impl_->vehicle_constraint->GetWheels();
            for (JPH::Wheel* w : allWheels) {
                if (w) {
                    w->SetAngularVelocity(0.0f);
                }
            }
            if (auto* tv = static_cast<JPH::TrackedVehicleController*>(
                    impl_->vehicle_constraint->GetController())) {
                tv->GetTracks()[0].mAngularVelocity = 0.0f;
                tv->GetTracks()[1].mAngularVelocity = 0.0f;
            }
        }
    }

    // Sample maximum terrain (+ load-bearing ice) height under center and all 4 wheel footprints under targetRot
    const float cx = static_cast<float>(pos.GetX());
    const float cz = static_cast<float>(pos.GetZ());
    auto sampleSupportY = [&](float x, float z) noexcept -> float {
        float h = (impl_->terrain_data.has_value() && impl_->terrain_data->isValid())
            ? impl_->terrain_data->sampleHeight(x, z)
            : static_cast<float>(pos.GetY());
        if (impl_->ice_system && impl_->water_config.enabled) {
            const auto iceS = impl_->ice_system->sampleAt(x, z);
            if (iceS.supportsLoadKg(impl_->chassis_mass_kg)) {
                h = std::max(h, impl_->water_config.water_level_y);
            }
        }
        return h;
    };
    float maxGroundY = sampleSupportY(cx, cz);
    if (impl_->initial_vehicle_config.has_value()) {
        for (std::size_t i = 0; i < 4; ++i) {
            const auto& ap = impl_->initial_vehicle_config->wheels[i].attachment_position;
            const JPH::Vec3 wOff = targetRot * JPH::Vec3(ap[0], 0.0f, ap[2]);
            maxGroundY = std::max(maxGroundY, sampleSupportY(cx + wOff.GetX(), cz + wOff.GetZ()));
        }
    }

    // At neutral Defender ride height, tire bottoms sit near root local Y = 0.0 m;
    // lift chassis root 0.50 m above maxGroundY so all 4 tires clear the terrain by 0.50 m.
    const float targetRootY = maxGroundY + 0.50f;
    const JPH::RVec3 targetPos(
        static_cast<JPH::Real>(cx),
        static_cast<JPH::Real>(targetRootY),
        static_cast<JPH::Real>(cz)
    );
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        targetPos,
        targetRot,
        JPH::EActivation::Activate
    );
    bodyInterface.SetLinearVelocity(impl_->chassis_body_id, JPH::Vec3::sZero());
    bodyInterface.SetAngularVelocity(impl_->chassis_body_id, JPH::Vec3::sZero());
    bodyInterface.ActivateBody(impl_->chassis_body_id);
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        bodyInterface.SetPositionAndRotation(
            impl_->rear_chassis_body_id,
            targetPos,
            targetRot,
            JPH::EActivation::Activate
        );
        bodyInterface.SetLinearAndAngularVelocity(
            impl_->rear_chassis_body_id,
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero()
        );
        bodyInterface.ActivateBody(impl_->rear_chassis_body_id);
        if (impl_->articulation_constraint) {
            impl_->articulation_constraint->SetTargetOrientationCS(JPH::Quat::sIdentity());
        }
    }
    impl_->prev_chassis_vel = JPH::Vec3::sZero();
    impl_->has_prev_chassis_vel = false;
    impl_->syncRenderPosesToCurrent();
}

void PhysicsWorld::setChassisRotationEulerForTest(float pitchRad, float yawRad, float rollRad) noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return;
    }
    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::RVec3 pos = bodyInterface.GetPosition(impl_->chassis_body_id);
    const JPH::Quat q = JPH::Quat::sEulerAngles(JPH::Vec3(pitchRad, yawRad, rollRad));
    bodyInterface.SetPositionAndRotation(impl_->chassis_body_id, pos, q, JPH::EActivation::Activate);
    impl_->syncRenderPosesToCurrent();
}

bool PhysicsWorld::hasStartedSimulation() const noexcept {
    return impl_ ? impl_->has_started_simulation : false;
}

bool PhysicsWorld::isPlacementModeActive() const noexcept {
    return impl_ && !impl_->has_started_simulation && impl_->paused && impl_->placement_mode_active;
}

void PhysicsWorld::setPlacementModeActive(bool active) noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->has_started_simulation || !impl_->paused) {
        impl_->placement_mode_active = false;
        return;
    }
    impl_->placement_mode_active = active;
}

void PhysicsWorld::togglePlacementMode() noexcept {
    if (!impl_) {
        return;
    }
    setPlacementModeActive(!impl_->placement_mode_active);
}

bool PhysicsWorld::translateVehiclePreSimulation(const std::array<float, 3>& deltaMeters) noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return false;
    }
    if (impl_->has_started_simulation || !impl_->paused || !impl_->placement_mode_active) {
        return false;
    }
    if (!std::isfinite(deltaMeters[0]) || !std::isfinite(deltaMeters[1]) || !std::isfinite(deltaMeters[2])) {
        return false;
    }

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    JPH::RVec3 pos{};
    JPH::Quat rot{};
    bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, pos, rot);
    const JPH::RVec3 newPos(
        pos.GetX() + static_cast<JPH::Real>(deltaMeters[0]),
        pos.GetY() + static_cast<JPH::Real>(deltaMeters[1]),
        pos.GetZ() + static_cast<JPH::Real>(deltaMeters[2])
    );
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        newPos,
        rot,
        JPH::EActivation::DontActivate
    );
    bodyInterface.SetLinearAndAngularVelocity(
        impl_->chassis_body_id,
        JPH::Vec3::sZero(),
        JPH::Vec3::sZero()
    );
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        bodyInterface.SetPositionAndRotation(
            impl_->rear_chassis_body_id,
            newPos,
            rot,
            JPH::EActivation::DontActivate
        );
        bodyInterface.SetLinearAndAngularVelocity(
            impl_->rear_chassis_body_id,
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero()
        );
    }
    impl_->accumulator = 0.0f;
    impl_->syncRenderPosesToCurrent();
    return true;
}

bool PhysicsWorld::rotateVehicleYawPreSimulation(float deltaYawRadians) noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return false;
    }
    if (impl_->has_started_simulation || !impl_->paused || !impl_->placement_mode_active) {
        return false;
    }
    if (!std::isfinite(deltaYawRadians)) {
        return false;
    }

    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    JPH::RVec3 pos{};
    JPH::Quat rot{};
    bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, pos, rot);
    const JPH::Quat deltaQ = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), deltaYawRadians);
    const JPH::Quat newRot = (deltaQ * rot).Normalized();
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        pos,
        newRot,
        JPH::EActivation::DontActivate
    );
    bodyInterface.SetLinearAndAngularVelocity(
        impl_->chassis_body_id,
        JPH::Vec3::sZero(),
        JPH::Vec3::sZero()
    );
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        bodyInterface.SetPositionAndRotation(
            impl_->rear_chassis_body_id,
            pos,
            newRot,
            JPH::EActivation::DontActivate
        );
        bodyInterface.SetLinearAndAngularVelocity(
            impl_->rear_chassis_body_id,
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero()
        );
    }
    impl_->accumulator = 0.0f;
    impl_->syncRenderPosesToCurrent();
    return true;
}

void PhysicsWorld::resetVehicleDamage() noexcept {
    if (impl_) {
        impl_->resetDamage();
    }
}

VehicleDamageState PhysicsWorld::vehicleDamageState() const noexcept {
    if (!impl_) {
        return {};
    }
    return impl_->damage_state;
}

bool PhysicsWorld::teleportVehicleTo(
    const std::array<float, 3>& position,
    float yawRad
) noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return false;
    }
    JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::Quat rot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), yawRad);
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        JPH::RVec3(position[0], position[1], position[2]),
        rot,
        JPH::EActivation::Activate
    );
    bodyInterface.SetLinearAndAngularVelocity(
        impl_->chassis_body_id,
        JPH::Vec3::sZero(),
        JPH::Vec3::sZero()
    );
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        bodyInterface.SetPositionAndRotation(
            impl_->rear_chassis_body_id,
            JPH::RVec3(position[0], position[1], position[2]),
            rot,
            JPH::EActivation::Activate
        );
        bodyInterface.SetLinearAndAngularVelocity(
            impl_->rear_chassis_body_id,
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero()
        );
        if (impl_->articulation_constraint) {
            impl_->articulation_constraint->SetTargetOrientationCS(JPH::Quat::sIdentity());
        }
    }
    impl_->accumulator = 0.0f;
    impl_->syncRenderPosesToCurrent();
    return true;
}

float PhysicsWorld::preSimulationMoveSpeedMps() const noexcept {
    return impl_ ? impl_->pre_simulation_move_speed_mps : 6.0f;
}

float PhysicsWorld::preSimulationYawSpeedDegPerSec() const noexcept {
    return impl_ ? impl_->pre_simulation_yaw_speed_deg_per_sec : 90.0f;
}

bool PhysicsWorld::resetScene(std::string& error) {
    error.clear();
    if (!impl_ || !impl_->physics_system || !impl_->initial_vehicle_config.has_value()) {
        error = "Cannot reset scene: vehicle has not been initialized.";
        return false;
    }

    const VehicleSuspensionConfig savedConfig = *impl_->initial_vehicle_config;
    impl_->paused = impl_->config.start_paused;
    impl_->accumulator = 0.0f;
    if (!createSuspendedVehicle(savedConfig, error)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->tree_contact_mutex);
        impl_->pending_tree_contacts.clear();
        impl_->pending_damage_impacts.clear();
        impl_->damage_state = VehicleDamageState{};
        impl_->damage_next_slot = 0;
    }
    impl_->pending_tree_uproot_events.clear();
    for (std::size_t i = 0; i < impl_->destructible_trees.size(); ++i) {
        if (!impl_->attachTreeBodyToWorld(impl_->destructible_trees[i], i, error)) {
            return false;
        }
    }
    impl_->physics_system->OptimizeBroadPhase();
    return true;
}

bool PhysicsWorld::hasTerrainCollider() const noexcept {
    return impl_ && !impl_->terrain_body_id.IsInvalid();
}

bool PhysicsWorld::hasChassisBody() const noexcept {
    return impl_ && !impl_->chassis_body_id.IsInvalid();
}

bool PhysicsWorld::hasVehicleConstraint() const noexcept {
    return impl_ && impl_->vehicle_constraint != nullptr;
}

std::size_t PhysicsWorld::wheelCount() const noexcept {
    if (!impl_ || !impl_->vehicle_constraint) {
        return 0;
    }
    return impl_->totalWheelCount();
}

std::array<float, 16> PhysicsWorld::chassisWorldMatrix() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    return toColumnMajorArray(bodyInterface.GetWorldTransform(impl_->chassis_body_id));
}

std::array<float, 16> PhysicsWorld::rearChassisWorldMatrix() const noexcept {
    if (!impl_ || !impl_->is_articulated || !impl_->physics_system || impl_->rear_chassis_body_id.IsInvalid()) {
        return chassisWorldMatrix();
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    return toColumnMajorArray(bodyInterface.GetWorldTransform(impl_->rear_chassis_body_id));
}

std::array<float, 16> PhysicsWorld::wheelWorldMatrix(std::size_t wheelIndex) const noexcept {
    if (!impl_ || !impl_->vehicle_constraint || wheelIndex >= impl_->totalWheelCount()) {
        return {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
    }
    return toColumnMajorArray(impl_->getWheelWorldTransform(wheelIndex));
}

float PhysicsWorld::interpolationAlpha() const noexcept {
    if (!impl_ || impl_->paused || !impl_->curr_render_pose.valid) {
        return 1.0f;
    }
    const float fixedDt = impl_->config.fixed_timestep_seconds;
    if (!std::isfinite(fixedDt) || fixedDt <= 0.0f) {
        return 1.0f;
    }
    return std::clamp(impl_->accumulator / fixedDt, 0.0f, 1.0f);
}

std::array<float, 16> PhysicsWorld::interpolatedChassisWorldMatrix() const noexcept {
    if (!impl_ || !impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        return chassisWorldMatrix();
    }
    const float alpha = interpolationAlpha();
    const JPH::RVec3 pos =
        impl_->prev_render_pose.chassis_pos +
        (impl_->curr_render_pose.chassis_pos - impl_->prev_render_pose.chassis_pos) * static_cast<JPH::Real>(alpha);
    JPH::Quat q0 = impl_->prev_render_pose.chassis_rot;
    JPH::Quat q1 = impl_->curr_render_pose.chassis_rot;
    if (q0.Dot(q1) < 0.0f) {
        q1 = -q1;
    }
    const JPH::Quat rot = q0.SLERP(q1, alpha).Normalized();
    return toColumnMajorArray(JPH::RMat44::sRotationTranslation(rot, pos));
}

std::array<float, 16> PhysicsWorld::interpolatedRearChassisWorldMatrix() const noexcept {
    if (!impl_ || !impl_->is_articulated) {
        return interpolatedChassisWorldMatrix();
    }
    if (!impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        return rearChassisWorldMatrix();
    }
    const float alpha = interpolationAlpha();
    const JPH::RVec3 pos =
        impl_->prev_render_pose.rear_chassis_pos +
        (impl_->curr_render_pose.rear_chassis_pos - impl_->prev_render_pose.rear_chassis_pos) * static_cast<JPH::Real>(alpha);
    JPH::Quat q0 = impl_->prev_render_pose.rear_chassis_rot;
    JPH::Quat q1 = impl_->curr_render_pose.rear_chassis_rot;
    if (q0.Dot(q1) < 0.0f) {
        q1 = -q1;
    }
    const JPH::Quat rot = q0.SLERP(q1, alpha).Normalized();
    return toColumnMajorArray(JPH::RMat44::sRotationTranslation(rot, pos));
}

std::array<float, 3> PhysicsWorld::interpolatedChassisPosition() const noexcept {
    if (!impl_ || !impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        return chassisPosition();
    }
    const float alpha = interpolationAlpha();
    const JPH::RVec3 pos =
        impl_->prev_render_pose.chassis_pos +
        (impl_->curr_render_pose.chassis_pos - impl_->prev_render_pose.chassis_pos) * static_cast<JPH::Real>(alpha);
    return {static_cast<float>(pos.GetX()), static_cast<float>(pos.GetY()), static_cast<float>(pos.GetZ())};
}

std::array<float, 3> PhysicsWorld::interpolatedChassisForward() const noexcept {
    if (!impl_ || !impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        const auto m = chassisWorldMatrix();
        return {-m[8], -m[9], -m[10]};
    }
    const float alpha = interpolationAlpha();
    JPH::Quat q0 = impl_->prev_render_pose.chassis_rot;
    JPH::Quat q1 = impl_->curr_render_pose.chassis_rot;
    if (q0.Dot(q1) < 0.0f) {
        q1 = -q1;
    }
    const JPH::Quat rot = q0.SLERP(q1, alpha).Normalized();
    const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
    return {fwd.GetX(), fwd.GetY(), fwd.GetZ()};
}

std::array<float, 16> PhysicsWorld::interpolatedWheelWorldMatrix(std::size_t wheelIndex) const noexcept {
    if (!impl_ || wheelIndex >= 4 || !impl_->curr_render_pose.valid || !impl_->prev_render_pose.valid) {
        return wheelWorldMatrix(wheelIndex);
    }
    const float alpha = interpolationAlpha();
    const JPH::RVec3 pos =
        impl_->prev_render_pose.wheel_pos[wheelIndex] +
        (impl_->curr_render_pose.wheel_pos[wheelIndex] - impl_->prev_render_pose.wheel_pos[wheelIndex]) * static_cast<JPH::Real>(alpha);
    JPH::Quat q0 = impl_->prev_render_pose.wheel_rot[wheelIndex];
    JPH::Quat q1 = impl_->curr_render_pose.wheel_rot[wheelIndex];
    if (q0.Dot(q1) < 0.0f) {
        q1 = -q1;
    }
    const JPH::Quat rot = q0.SLERP(q1, alpha).Normalized();
    return toColumnMajorArray(JPH::RMat44::sRotationTranslation(rot, pos));
}

bool PhysicsWorld::wheelHasContact(std::size_t wheelIndex) const noexcept {
    if (!impl_ || !impl_->vehicle_constraint || wheelIndex >= impl_->totalWheelCount()) {
        return false;
    }
    const JPH::Wheel* w = impl_->getWheelPtr(wheelIndex);
    return w && w->HasContact();
}

float PhysicsWorld::wheelSuspensionLength(std::size_t wheelIndex) const noexcept {
    if (!impl_ || !impl_->vehicle_constraint || wheelIndex >= impl_->totalWheelCount()) {
        return 0.0f;
    }
    const JPH::Wheel* w = impl_->getWheelPtr(wheelIndex);
    return w ? w->GetSuspensionLength() : 0.0f;
}

VehicleTelemetry PhysicsWorld::vehicleTelemetry() const noexcept {
    VehicleTelemetry out{};
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid() ||
        !impl_->vehicle_constraint) {
        return out;
    }

    if (impl_->totalWheelCount() != 4) {
        return out;
    }

    static constexpr std::array<const char*, 4> kWheelLabels{"FL", "FR", "RL", "RR"};
    for (std::size_t i = 0; i < 4; ++i) {
        const JPH::Wheel* w = impl_->getWheelPtr(i);
        if (!w) return out;
        const auto* wv = impl_->is_tracked ? nullptr : static_cast<const JPH::WheelWV*>(w);
        const JPH::WheelSettings* ws = w->GetSettings();
        const float len = w->GetSuspensionLength();
        const float maxLen = ws->mSuspensionMaxLength;
        const float minLen = ws->mSuspensionMinLength;
        const float travel = maxLen - minLen;
        const float compNorm = (travel > 1e-6f)
            ? std::clamp((maxLen - len) / travel, 0.0f, 1.0f)
            : 0.0f;

        WheelTelemetry& wt = out.wheels[i];
        wt.label = kWheelLabels[i];
        wt.suspension_length_m = len;
        wt.compression_norm = compNorm;
        wt.suspension_velocity_mps = impl_->last_wheel_velocities[i];
        wt.spring_force_n = impl_->last_wheel_forces[i];
        wt.steer_angle_deg = JPH::RadiansToDegrees(w->GetSteerAngle());
        wt.angular_velocity_rad_s = w->GetAngularVelocity();
        wt.longitudinal_slip = wv ? wv->mLongitudinalSlip : 0.0f;
        wt.lateral_slip_deg = wv ? JPH::RadiansToDegrees(wv->mLateralSlip) : 0.0f;
        wt.sand_factor = impl_->wheel_sand_factor[i];
        wt.snow_depth_m = impl_->wheel_snow_depth_m[i];
        wt.wheel_sinkage_m = impl_->wheel_sinkage_m[i];
        wt.wheel_dig_rate_mps = impl_->wheel_dig_rate_mps[i];
        wt.wheel_belly_unload = impl_->wheel_belly_unload[i];
        wt.longitudinal_force_n = impl_->wheel_longitudinal_force_n[i];
        wt.has_contact = w->HasContact();
        wt.frozen_in_ice = impl_->wheel_frozen[i];
        if (wt.has_contact) {
            const JPH::RVec3 cp = w->GetContactPosition();
            const JPH::Vec3 cn = w->GetContactNormal();
            const JPH::Vec3 clong = w->GetContactLongitudinal();
            const JPH::Vec3 clat = w->GetContactLateral();
            wt.contact_point_world = {
                static_cast<float>(cp.GetX()),
                static_cast<float>(cp.GetY()),
                static_cast<float>(cp.GetZ())
            };
            wt.contact_normal_world = {cn.GetX(), cn.GetY(), cn.GetZ()};
            wt.contact_longitudinal_world = {clong.GetX(), clong.GetY(), clong.GetZ()};
            wt.contact_lateral_world = {clat.GetX(), clat.GetY(), clat.GetZ()};
        }
    }

    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::Vec3 vel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
    const JPH::Vec3 angVel = bodyInterface.GetAngularVelocity(impl_->chassis_body_id);
    const JPH::Quat rot = bodyInterface.GetRotation(impl_->chassis_body_id);
    const JPH::RVec3 comWorld = bodyInterface.GetCenterOfMassPosition(impl_->chassis_body_id);

    // Vehicle local convention: forward = -Z, up = +Y, right = +X.
    const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
    const JPH::Vec3 right = rot * JPH::Vec3(1.0f, 0.0f, 0.0f);
    constexpr float kRadToDeg = 180.0f / 3.14159265358979323846f;
    constexpr float kGravity = 9.81f;

    out.steering_input = impl_->current_steering_input;
    out.throttle_input = std::abs(impl_->current_forward_input);
    out.brake_input = impl_->current_brake_input;
    out.hand_brake_input = impl_->current_hand_brake_input;
    if (impl_->is_tracked) {
        if (const auto* tv = static_cast<const JPH::TrackedVehicleController*>(
                impl_->vehicle_constraint->GetController())) {
            out.current_gear = tv->GetTransmission().GetCurrentGear();
            out.engine_rpm = tv->GetEngine().GetCurrentRPM();
        }
        out.is_tracked = true;
        out.track_wheel_count = 12;
        out.track_linear_vel_mps = impl_->track_linear_vel_mps;
        out.track_scroll_dist_m = impl_->track_scroll_dist_m;
        out.track_ratio = impl_->track_ratio;
        const auto& tvWheels = impl_->vehicle_constraint->GetWheels();
        for (std::size_t wi = 0; wi < 12 && wi < tvWheels.size(); ++wi) {
            const JPH::Wheel* w = tvWheels[wi];
            const JPH::WheelSettings* ws = w->GetSettings();
            const float len = w->GetSuspensionLength();
            const float travel = ws->mSuspensionMaxLength - ws->mSuspensionMinLength;
            out.track_wheel_length_m[wi] = len;
            out.track_wheel_compression[wi] = (travel > 1e-6f)
                ? std::clamp((ws->mSuspensionMaxLength - len) / travel, 0.0f, 1.0f)
                : 0.0f;
            out.track_wheel_force_n[wi] = impl_->track_wheel_forces[wi];
            out.track_wheel_contact[wi] = w->HasContact();
        }
    } else if (const auto* controller = static_cast<const JPH::WheeledVehicleController*>(
            impl_->vehicle_constraint->GetController())) {
        out.current_gear = controller->GetTransmission().GetCurrentGear();
        out.engine_rpm = controller->GetEngine().GetCurrentRPM();
    }
    if (impl_->is_articulated && !impl_->four_wheel_drive_enabled && impl_->rear_vehicle_constraint) {
        if (const auto* rearCtrl = static_cast<const JPH::WheeledVehicleController*>(
                impl_->rear_vehicle_constraint->GetController())) {
            out.current_gear = rearCtrl->GetTransmission().GetCurrentGear();
            out.engine_rpm = rearCtrl->GetEngine().GetCurrentRPM();
        }
    }
    if (impl_->damage_state.engine_disabled) {
        out.engine_rpm = 0.0f;
    }
    out.brake_lights_on = (out.brake_input > 0.05f) || (out.hand_brake_input > 0.5f);
    out.reverse_lights_on = (out.current_gear < 0);
    out.low_range_enabled = impl_->low_range_enabled;
    out.four_wheel_drive_enabled = impl_->four_wheel_drive_enabled;
    out.diff_locks_enabled = impl_->diff_locks_enabled;
    out.chassis_speed_mps = vel.Length();
    out.chassis_vertical_velocity_mps = vel.GetY();
    out.chassis_pitch_deg = std::asin(std::clamp(fwd.GetY(), -1.0f, 1.0f)) * kRadToDeg;
    out.chassis_roll_deg = std::asin(std::clamp(-right.GetY(), -1.0f, 1.0f)) * kRadToDeg;
    out.roll_angular_velocity_deg_s = angVel.Dot(fwd) * kRadToDeg;
    out.lateral_acceleration_mps2 = impl_->last_lateral_accel_mps2;
    out.lateral_acceleration_g = impl_->last_lateral_accel_mps2 / kGravity;
    out.actively_plowing_snow = impl_->snow_actively_plowing;
    out.reverse_plowing_snow = impl_->snow_reverse_plowing;
    out.underbody_stuck_in_snow = impl_->snow_underbody_stuck;
    out.bumper_snow_pile_m3 = impl_->snow_bumper_pile_m3;
    out.bumper_cutting_depth_m = impl_->snow_bumper_cutting_m;
    out.bumper_spray_speed_mps = impl_->snow_spray_speed_mps;
    out.bumper_corner_left_world = impl_->snow_corner_left_world;
    out.bumper_corner_right_world = impl_->snow_corner_right_world;
    out.bumper_spray_dir_left_xz = impl_->snow_spray_dir_left_xz;
    out.bumper_spray_dir_right_xz = impl_->snow_spray_dir_right_xz;

    double contactYSum = 0.0;
    int contactCount = 0;
    for (const auto& wt : out.wheels) {
        if (wt.has_contact) {
            contactYSum += static_cast<double>(wt.contact_point_world[1]);
            ++contactCount;
        }
    }
    if (contactCount > 0) {
        const double avgContactY = contactYSum / static_cast<double>(contactCount);
        out.com_height_above_ground_m = static_cast<float>(static_cast<double>(comWorld.GetY()) - avgContactY);
        out.com_height_valid = true;
    }

    out.terrain_slope = computeTerrainSlopeFromContacts(
        out.wheels,
        {fwd.GetX(), fwd.GetY(), fwd.GetZ()}
    );
    out.force_budget = impl_->last_force_budget;
    out.damage = impl_->damage_state;
    out.is_articulated = impl_->is_articulated;
    if (impl_->is_articulated && !impl_->rear_chassis_body_id.IsInvalid()) {
        const JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
        const JPH::Quat frontRot = bi.GetRotation(impl_->chassis_body_id).Normalized();
        const JPH::Quat rearRot = bi.GetRotation(impl_->rear_chassis_body_id).Normalized();
        out.rear_frame_world_matrix = toColumnMajorArray(bi.GetWorldTransform(impl_->rear_chassis_body_id));
        const JPH::Quat qRel = frontRot.Conjugated() * rearRot;
        const JPH::Vec3 fRel = qRel * JPH::Vec3(0.0f, 0.0f, -1.0f);
        const JPH::Vec3 uRel = qRel * JPH::Vec3(0.0f, 1.0f, 0.0f);
        out.articulation_yaw_deg = JPH::RadiansToDegrees(std::atan2(fRel.GetX(), -fRel.GetZ()));
        out.articulation_roll_deg = JPH::RadiansToDegrees(std::atan2(uRel.GetX(), uRel.GetY()));
    } else {
        out.rear_frame_world_matrix = toColumnMajorArray(
            impl_->physics_system->GetBodyInterface().GetWorldTransform(impl_->chassis_body_id)
        );
    }
    out.valid = true;
    return out;
}

TerrainSlopeEstimate computeTerrainSlopeFromContacts(
    const std::array<WheelTelemetry, 4>& wheels,
    const std::array<float, 3>& chassisForwardWorld
) noexcept {
    TerrainSlopeEstimate estimate{};
    const float hx = chassisForwardWorld[0];
    const float hz = chassisForwardWorld[2];
    const float hLen = std::sqrt(hx * hx + hz * hz);
    if (!std::isfinite(hLen) || hLen < 1e-4f) {
        return estimate;
    }

    const float fx = hx / hLen;
    const float fz = hz / hLen;
    // Right vector in XZ plane perpendicular to heading forward (fx, 0, fz).
    const float rx = -fz;
    const float rz = fx;
    constexpr float kRadToDeg = 180.0f / 3.14159265358979323846f;

    auto averagePair = [&](std::size_t a, std::size_t b, std::array<float, 3>& avgOut) -> bool {
        std::array<float, 3> sum{0.0f, 0.0f, 0.0f};
        int count = 0;
        for (const std::size_t idx : {a, b}) {
            if (wheels[idx].has_contact) {
                sum[0] += wheels[idx].contact_normal_world[0];
                sum[1] += wheels[idx].contact_normal_world[1];
                sum[2] += wheels[idx].contact_normal_world[2];
                ++count;
            }
        }
        if (count == 0) {
            return false;
        }
        const float inv = 1.0f / static_cast<float>(count);
        avgOut = {sum[0] * inv, sum[1] * inv, sum[2] * inv};
        return true;
    };

    std::array<float, 3> avgFront{};
    std::array<float, 3> avgRear{};
    if (averagePair(0, 1, avgFront) && averagePair(2, 3, avgRear)) {
        const float nx = 0.5f * (avgFront[0] + avgRear[0]);
        const float ny = 0.5f * (avgFront[1] + avgRear[1]);
        const float nz = 0.5f * (avgFront[2] + avgRear[2]);
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-4f && ny > 1e-4f) {
            const float dotFwd = (nx * fx + nz * fz) / len;
            estimate.longitudinal_deg = std::atan2(-dotFwd, ny / len) * kRadToDeg;
            estimate.longitudinal_valid = true;
        }
    }

    std::array<float, 3> avgLeft{};
    std::array<float, 3> avgRight{};
    if (averagePair(0, 2, avgLeft) && averagePair(1, 3, avgRight)) {
        const float nx = 0.5f * (avgLeft[0] + avgRight[0]);
        const float ny = 0.5f * (avgLeft[1] + avgRight[1]);
        const float nz = 0.5f * (avgLeft[2] + avgRight[2]);
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-4f && ny > 1e-4f) {
            const float dotRight = (nx * rx + nz * rz) / len;
            estimate.lateral_deg = std::atan2(dotRight, ny / len) * kRadToDeg;
            estimate.lateral_valid = true;
        }
    }

    return estimate;
}

std::array<float, 3> PhysicsWorld::chassisPosition() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::RVec3 p = bodyInterface.GetPosition(impl_->chassis_body_id);
    return {static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ())};
}

std::array<float, 3> PhysicsWorld::chassisLinearVelocity() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::Vec3 v = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
    return {v.GetX(), v.GetY(), v.GetZ()};
}

std::array<float, 3> PhysicsWorld::chassisCenterOfMassWorld() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::RVec3 com = bodyInterface.GetCenterOfMassPosition(impl_->chassis_body_id);
    return {static_cast<float>(com.GetX()), static_cast<float>(com.GetY()), static_cast<float>(com.GetZ())};
}

std::array<float, 3> PhysicsWorld::chassisCenterOfMassLocal() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::RefConst<JPH::Shape> shape = bodyInterface.GetShape(impl_->chassis_body_id);
    if (!shape) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::Vec3 com = shape->GetCenterOfMass();
    return {com.GetX(), com.GetY(), com.GetZ()};
}

std::array<float, 6> PhysicsWorld::chassisWorldBoundsMinMax() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const JPH::AABox box = bodyInterface.GetTransformedShape(impl_->chassis_body_id).GetWorldSpaceBounds();
    return {
        box.mMin.GetX(), box.mMin.GetY(), box.mMin.GetZ(),
        box.mMax.GetX(), box.mMax.GetY(), box.mMax.GetZ()
    };
}

float PhysicsWorld::chassisMassKg() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return 0.0f;
    }
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), impl_->chassis_body_id);
    if (!lock.Succeeded()) {
        return 0.0f;
    }
    const JPH::MotionProperties* mp = lock.GetBody().GetMotionProperties();
    const float invMass = mp ? mp->GetInverseMass() : 0.0f;
    return (invMass > 0.0f) ? (1.0f / invMass) : 0.0f;
}

std::array<float, 3> PhysicsWorld::chassisPrincipalInertia() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return {0.0f, 0.0f, 0.0f};
    }
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), impl_->chassis_body_id);
    if (!lock.Succeeded()) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::MotionProperties* mp = lock.GetBody().GetMotionProperties();
    if (!mp) {
        return {0.0f, 0.0f, 0.0f};
    }
    const JPH::Vec3 invI = mp->GetInverseInertiaDiagonal();
    return {
        invI.GetX() > 0.0f ? (1.0f / invI.GetX()) : 0.0f,
        invI.GetY() > 0.0f ? (1.0f / invI.GetY()) : 0.0f,
        invI.GetZ() > 0.0f ? (1.0f / invI.GetZ()) : 0.0f
    };
}

bool PhysicsWorld::isChassisActive() const noexcept {
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid()) {
        return false;
    }
    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    return bodyInterface.IsActive(impl_->chassis_body_id);
}

void PhysicsWorld::setTireTrackSystem(offroad::world::TireTrackSystem* trackSystem) noexcept {
    if (impl_) {
        impl_->tire_track_system = trackSystem;
    }
}

void PhysicsWorld::setWaterPhysicsConfig(const WaterPhysicsConfig& config) noexcept {
    if (impl_) {
        impl_->water_config = config;
    }
}

const WaterPhysicsConfig& PhysicsWorld::waterPhysicsConfig() const noexcept {
    static const WaterPhysicsConfig kDefault{};
    return impl_ ? impl_->water_config : kDefault;
}

WaterInteractionSample PhysicsWorld::waterInteractionSample() const noexcept {
    return impl_ ? impl_->water_interaction : WaterInteractionSample{};
}

void PhysicsWorld::setLagoonIceSystem(offroad::world::LagoonIceSystem* iceSystem) noexcept {
    if (!impl_) {
        return;
    }
    impl_->ice_system = iceSystem;
    impl_->wheel_on_ice.fill(false);
    impl_->has_pending_ice_break = false;
    if (iceSystem && impl_->physics_system && impl_->ice_support_pad_ids[0].IsInvalid()) {
        JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
        for (std::size_t i = 0; i < 5; ++i) {
            const JPH::Vec3 halfExtents = (i < 4)
                ? JPH::Vec3(0.55f, 0.05f, 0.55f)
                : JPH::Vec3(1.60f, 0.05f, 2.40f);
            auto* box = new JPH::BoxShapeSettings(halfExtents);
            JPH::BodyCreationSettings bs(
                box,
                JPH::RVec3(0.0, -1000.0, 0.0),
                JPH::Quat::sIdentity(),
                JPH::EMotionType::Static,
                Layers::NON_MOVING
            );
            bs.mFriction = 0.22f;
            bs.mRestitution = 0.0f;
            if (const JPH::Body* b = bodyInterface.CreateBody(bs)) {
                impl_->ice_support_pad_ids[i] = b->GetID();
                impl_->ice_pad_parked[i] = true;
                bodyInterface.AddBody(b->GetID(), JPH::EActivation::DontActivate);
            }
        }
        impl_->physics_system->OptimizeBroadPhase();
    }
}

void PhysicsWorld::setSnowAccumulationSystem(offroad::world::SnowAccumulationSystem* snowSystem) noexcept {
    if (impl_) {
        impl_->snow_system = snowSystem;
        impl_->wheel_snow_depth_m.fill(0.0f);
        impl_->wheel_snow_compaction.fill(0.0f);
        impl_->wheel_snow_wetness.fill(0.0f);
        impl_->last_force_budget = ForceBudgetTelemetry{};
        impl_->wheel_longitudinal_force_n.fill(0.0f);
        impl_->wheel_has_last_snow_carve.fill(false);
        impl_->snow_actively_plowing = false;
        impl_->snow_reverse_plowing = false;
        impl_->snow_underbody_stuck = false;
        impl_->snow_bumper_pile_m3 = 0.0f;
        impl_->snow_bumper_cutting_m = 0.0f;
        impl_->snow_spray_speed_mps = 0.0f;
    }
}

bool PhysicsWorld::isWheelOnIce(std::size_t wheelIndex) const noexcept {
    if (!impl_ || wheelIndex >= 4) {
        return false;
    }
    return impl_->wheel_on_ice[wheelIndex];
}

float PhysicsWorld::iceEntrapment() const noexcept {
    return impl_ ? impl_->ice_entrapment : 0.0f;
}

bool PhysicsWorld::consumeIceBreakImpulseXZ(std::array<float, 2>& outXZ) noexcept {
    if (!impl_ || !impl_->has_pending_ice_break) {
        return false;
    }
    outXZ = impl_->pending_ice_break_xz;
    impl_->has_pending_ice_break = false;
    return true;
}

std::array<offroad::world::WheelContactSample, 4> PhysicsWorld::wheelContactSamples() const noexcept {
    std::array<offroad::world::WheelContactSample, 4> samples{};
    if (!impl_ || !impl_->physics_system || !impl_->vehicle_constraint || impl_->chassis_body_id.IsInvalid()) {
        return samples;
    }

    if (impl_->totalWheelCount() != 4) {
        return samples;
    }

    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const float vehicleSpeedMps = bodyInterface.GetLinearVelocity(impl_->chassis_body_id).Length();
    const bool brakeActive = impl_->current_brake_input > 0.05f;
    const bool handbrakeActive = impl_->current_hand_brake_input > 0.05f;

    for (std::size_t i = 0; i < 4; ++i) {
        const JPH::Wheel* w = impl_->getWheelPtr(i);
        const auto* wv = impl_->is_tracked ? nullptr : static_cast<const JPH::WheelWV*>(w);
        offroad::world::WheelContactSample& s = samples[i];
        s.wheel_width_m = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->wheels[i].width
            : 0.260f;
        s.tread_profile_id = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->tread_profile_id
            : 0u;
        s.normal_load_n = impl_->last_wheel_forces[i];
        s.longitudinal_slip = wv ? wv->mLongitudinalSlip : 0.0f;
        s.lateral_slip_deg = wv ? JPH::RadiansToDegrees(wv->mLateralSlip) : 0.0f;
        s.angular_velocity_rad_s = w->GetAngularVelocity();
        s.wheel_radius_m = impl_->wheel_radii[i];
        s.brake_active = brakeActive;
        s.handbrake_active = (i >= 2) ? handbrakeActive : false;
        s.vehicle_speed_mps = vehicleSpeedMps;
        s.has_contact = w->HasContact();
        if (s.has_contact) {
            const JPH::RVec3 cp = w->GetContactPosition();
            const JPH::Vec3 cn = w->GetContactNormal();
            const JPH::Vec3 clong = w->GetContactLongitudinal();
            const JPH::Vec3 clat = w->GetContactLateral().NormalizedOr(JPH::Vec3(1.0f, 0.0f, 0.0f));
            const JPH::Vec3 ptVel = bodyInterface.GetPointVelocity(impl_->getWheelBodyID(i), cp);
            s.contact_longitudinal_speed_mps = ptVel.Dot(clong);
            s.has_contact_longitudinal_speed = true;
            const JPH::RVec3 hubPos = impl_->getWheelWorldTransform(i).GetTranslation();
            const JPH::Vec3 offset(cp - hubPos);
            const JPH::RVec3 centerContactPos =
                cp - JPH::RVec3(clat * offset.Dot(clat));
            s.contact_pos = {
                static_cast<float>(centerContactPos.GetX()),
                static_cast<float>(centerContactPos.GetY()),
                static_cast<float>(centerContactPos.GetZ())
            };
            s.contact_normal = {cn.GetX(), cn.GetY(), cn.GetZ()};
            s.contact_longitudinal = {clong.GetX(), clong.GetY(), clong.GetZ()};
            s.contact_lateral = {clat.GetX(), clat.GetY(), clat.GetZ()};
            s.sand_factor = offroad::world::getSandFactor(s.contact_pos[0], s.contact_pos[2]);
            s.dig_intensity = std::clamp(impl_->wheel_dig_rate_mps[i] / 0.10f, 0.0f, 1.5f);
            s.wheel_sinkage_m = impl_->wheel_own_sinkage_m[i];
        }
    }

    return samples;
}

float PhysicsWorld::accumulatorSeconds() const noexcept {
    return impl_ ? impl_->accumulator : 0.0f;
}

const PhysicsConfig& PhysicsWorld::config() const noexcept {
    static const PhysicsConfig kDefault{};
    return impl_ ? impl_->config : kDefault;
}

std::optional<std::size_t> PhysicsWorld::createDestructibleTree(
    const DestructibleTreeConfig& config,
    std::string& error
) {
    if (!impl_ || !impl_->physics_system) {
        error = "Cannot create destructible tree: PhysicsWorld is not initialized.";
        return std::nullopt;
    }
    if (!std::isfinite(config.mass_kg) || config.mass_kg <= 0.0f) {
        error = "Cannot create destructible tree: mass_kg must be finite and > 0.";
        return std::nullopt;
    }
    JPH::RefConst<JPH::Shape> baseShape;
    if (!buildJoltShapeFromColliders(config.colliders, false, baseShape, error)) {
        return std::nullopt;
    }
    const JPH::Vec3 innerCom = baseShape->GetCenterOfMass();
    const JPH::Vec3 targetCom(0.0f, config.com_height_m, 0.0f);
    JPH::OffsetCenterOfMassShapeSettings comSettings(targetCom - innerCom, baseShape.GetPtr());
    comSettings.SetEmbedded();
    const JPH::ShapeSettings::ShapeResult comRes = comSettings.Create();
    if (comRes.HasError()) {
        error = std::string("Jolt tree CoM shape creation failed: ") + comRes.GetError().c_str();
        return std::nullopt;
    }

    Impl::DestructibleTreeRecord rec{};
    rec.config = config;
    rec.shape = comRes.Get();
    const std::size_t idx = impl_->destructible_trees.size();
    impl_->destructible_trees.push_back(std::move(rec));
    if (!impl_->attachTreeBodyToWorld(impl_->destructible_trees[idx], idx, error)) {
        impl_->destructible_trees.pop_back();
        return std::nullopt;
    }
    impl_->physics_system->OptimizeBroadPhase();
    error.clear();
    return idx;
}

void PhysicsWorld::clearDestructibleTrees() noexcept {
    if (!impl_) {
        return;
    }
    impl_->destroyDestructibleTrees();
    if (impl_->physics_system) {
        impl_->physics_system->OptimizeBroadPhase();
    }
}

std::size_t PhysicsWorld::destructibleTreeCount() const noexcept {
    return impl_ ? impl_->destructible_trees.size() : 0;
}

std::vector<DestructibleTreePose> PhysicsWorld::destructibleTreePoses() const {
    std::vector<DestructibleTreePose> out;
    if (!impl_) {
        return out;
    }
    out.reserve(impl_->destructible_trees.size());
    for (const auto& rec : impl_->destructible_trees) {
        DestructibleTreePose pose{};
        pose.state = rec.state;
        pose.root_integrity = rec.root_integrity;
        pose.bend_angle_rad = rec.bend_angle_rad;
        pose.bend_angular_vel_rad_s = rec.bend_angular_vel_rad_s;
        pose.permanent_lean_rad = rec.permanent_lean_rad;
        pose.fade_alpha = rec.fade_alpha;
        pose.sink_offset_m = rec.sink_offset_m;
        pose.has_collision_body = !rec.body_id.IsInvalid();
        pose.collision_enabled = !rec.body_id.IsInvalid() &&
            (rec.state == DestructibleTreeState::Standing ||
             rec.state == DestructibleTreeState::Bending);
        pose.last_push_dir_xz = rec.last_push_dir_xz;
        pose.world_position = rec.current_pos;
        const JPH::RMat44 mat = JPH::RMat44::sRotationTranslation(
            rec.current_rot,
            JPH::RVec3(rec.current_pos[0], rec.current_pos[1], rec.current_pos[2])
        );
        pose.model_matrix = toColumnMajorArray(mat);
        out.push_back(pose);
    }
    return out;
}

std::vector<TreeUprootEvent> PhysicsWorld::consumeTreeUprootEvents() {
    std::vector<TreeUprootEvent> events;
    if (!impl_) {
        return events;
    }
    events.swap(impl_->pending_tree_uproot_events);
    return events;
}

std::vector<TreeImpactLeafBurstEvent> PhysicsWorld::consumeTreeImpactLeafBurstEvents() {
    std::vector<TreeImpactLeafBurstEvent> events;
    if (!impl_) {
        return events;
    }
    events.swap(impl_->pending_tree_leaf_bursts);
    return events;
}

std::array<float, 3> PhysicsWorld::lastWheelDriveForceXZ() const noexcept {
    if (!impl_) {
        return {0.0f, 0.0f, 0.0f};
    }
    return {
        impl_->smoothed_drive_force_xz.GetX(),
        0.0f,
        impl_->smoothed_drive_force_xz.GetZ()
    };
}

} // namespace offroad::physics
