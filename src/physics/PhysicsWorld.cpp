#include "physics/PhysicsWorld.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ObjectLayerPairFilterTable.h>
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

namespace Layers {
static constexpr JPH::ObjectLayer NON_MOVING = 0;
static constexpr JPH::ObjectLayer MOVING = 1;
static constexpr JPH::ObjectLayer NUM_LAYERS = 2;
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
                return true;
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
    std::vector<JPH::BodyID> static_prop_body_ids;
    JPH::Ref<JPH::VehicleCollisionTester> vehicle_collision_tester;
    JPH::Ref<JPH::VehicleConstraint> vehicle_constraint;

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

    void captureRenderPose(RenderPoseSnapshot& out) const noexcept {
        out.valid = false;
        if (!physics_system || chassis_body_id.IsInvalid()) {
            return;
        }
        const JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        bodyInterface.GetPositionAndRotation(chassis_body_id, out.chassis_pos, out.chassis_rot);
        out.chassis_rot = out.chassis_rot.Normalized();
        if (vehicle_constraint) {
            const auto& wheels = vehicle_constraint->GetWheels();
            for (std::size_t i = 0; i < 4 && i < wheels.size(); ++i) {
                const JPH::RMat44 wMat = vehicle_constraint->GetWheelWorldTransform(
                    static_cast<JPH::uint>(i),
                    JPH::Vec3(1.0f, 0.0f, 0.0f),
                    JPH::Vec3(0.0f, 1.0f, 0.0f)
                );
                out.wheel_pos[i] = wMat.GetTranslation();
                out.wheel_rot[i] = wMat.GetQuaternion().Normalized();
            }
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
        if (vehicle_constraint) {
            physics_system->RemoveStepListener(vehicle_constraint.GetPtr());
            physics_system->RemoveConstraint(vehicle_constraint.GetPtr());
            vehicle_constraint = nullptr;
        }
        vehicle_collision_tester = nullptr;
        JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
        if (!chassis_body_id.IsInvalid()) {
            bodyInterface.RemoveBody(chassis_body_id);
            bodyInterface.DestroyBody(chassis_body_id);
            chassis_body_id = JPH::BodyID();
        }
        for (const JPH::BodyID padId : ice_support_pad_ids) {
            if (!padId.IsInvalid()) {
                bodyInterface.SetPosition(padId, JPH::RVec3(0.0, -1000.0, 0.0), JPH::EActivation::DontActivate);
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

    ~Impl() {
        // Non-owning observer pointers must not be dereferenced during destruction.
        tire_track_system = nullptr;
        ice_system = nullptr;
        snow_system = nullptr;
        if (physics_system) {
            destroyVehicleAndChassis();
            destroyStaticPropColliders();
            JPH::BodyInterface& bodyInterface = physics_system->GetBodyInterface();
            for (JPH::BodyID& padId : ice_support_pad_ids) {
                if (!padId.IsInvalid()) {
                    bodyInterface.RemoveBody(padId);
                    bodyInterface.DestroyBody(padId);
                    padId = JPH::BodyID();
                }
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

    if (!createChassisBody(config.chassis, error)) {
        return false;
    }

    JPH::VehicleConstraintSettings vehicleSettings;
    vehicleSettings.mUp = JPH::Vec3(0.0f, 1.0f, 0.0f);
    vehicleSettings.mForward = JPH::Vec3(0.0f, 0.0f, -1.0f);
    vehicleSettings.mMaxPitchRollAngle = JPH::JPH_PI;

    vehicleSettings.mWheels.reserve(config.wheels.size());
    for (std::size_t i = 0; i < config.wheels.size(); ++i) {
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
        wheel->mMaxSteerAngle = JPH::DegreesToRadians(wc.max_steer_angle_deg);
        wheel->mMaxBrakeTorque = wc.max_brake_torque_nm;
        wheel->mMaxHandBrakeTorque = wc.max_hand_brake_torque_nm;
        // Realistic rotational inertia for heavy 32" off-road wheels (~2.5 kg*m^2) prevents single-step spin spikes/reversals
        wheel->mInertia = 2.5f;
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

        vehicleSettings.mWheels.push_back(wheel);
    }

    if (config.front_anti_roll_bar_stiffness_nm > 0.0f) {
        JPH::VehicleAntiRollBar frontBar;
        frontBar.mLeftWheel = 0;
        frontBar.mRightWheel = 1;
        frontBar.mStiffness = config.front_anti_roll_bar_stiffness_nm;
        vehicleSettings.mAntiRollBars.push_back(frontBar);
    }
    if (config.rear_anti_roll_bar_stiffness_nm > 0.0f) {
        JPH::VehicleAntiRollBar rearBar;
        rearBar.mLeftWheel = 2;
        rearBar.mRightWheel = 3;
        rearBar.mStiffness = config.rear_anti_roll_bar_stiffness_nm;
        vehicleSettings.mAntiRollBars.push_back(rearBar);
    }

    auto* controllerSettings = new JPH::WheeledVehicleControllerSettings();
    controllerSettings->mEngine.mMaxTorque = config.engine_max_torque_nm;
    controllerSettings->mEngine.mMinRPM = 900.0f;
    controllerSettings->mEngine.mMaxRPM = 4500.0f;
    controllerSettings->mEngine.mNormalizedTorque.Clear();
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(0.0f, 0.55f);
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(0.45f, 1.0f);
    controllerSettings->mEngine.mNormalizedTorque.AddPoint(1.0f, 0.70f);
    controllerSettings->mTransmission.mMode = JPH::ETransmissionMode::Auto;
    controllerSettings->mTransmission.mGearRatios = { kBaseFirstGearRatio, 2.20f, 1.45f, 1.00f, 0.78f };
    controllerSettings->mTransmission.mReverseGearRatios = { kBaseReverseGearRatio };
    controllerSettings->mTransmission.mSwitchTime = 0.25f;
    controllerSettings->mTransmission.mClutchReleaseTime = 0.20f;
    controllerSettings->mTransmission.mSwitchLatency = 0.40f;
    controllerSettings->mTransmission.mShiftUpRPM = 3400.0f;
    controllerSettings->mTransmission.mShiftDownRPM = 1400.0f;
    controllerSettings->mTransmission.mClutchStrength = 10.0f;
    // Default 2H RWD with open front & rear differentials
    constexpr float kOpenDiffSlip = std::numeric_limits<float>::max();
    controllerSettings->mDifferentials.resize(2);
    controllerSettings->mDifferentials[0].mLeftWheel = 0;
    controllerSettings->mDifferentials[0].mRightWheel = 1;
    controllerSettings->mDifferentials[0].mLeftRightSplit = 0.5f;
    controllerSettings->mDifferentials[0].mLimitedSlipRatio = kOpenDiffSlip;
    controllerSettings->mDifferentials[0].mEngineTorqueRatio = 0.0f;
    controllerSettings->mDifferentials[1].mLeftWheel = 2;
    controllerSettings->mDifferentials[1].mRightWheel = 3;
    controllerSettings->mDifferentials[1].mLeftRightSplit = 0.5f;
    controllerSettings->mDifferentials[1].mLimitedSlipRatio = kOpenDiffSlip;
    controllerSettings->mDifferentials[1].mEngineTorqueRatio = 1.0f;
    controllerSettings->mDifferentialLimitedSlipRatio = kOpenDiffSlip;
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
    auto* collisionTester = new JPH::VehicleCollisionTesterCastCylinder(Layers::MOVING);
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
                const float effectiveLongFriction = std::max(inLongitudinalFriction, sand * 0.42f);
                float baseLongImpulse = effectiveLongFriction * inSuspensionImpulse * longGripMul;
                float baseLatImpulse = inLateralFriction * inSuspensionImpulse * latGripMul;
                if (onIce) {
                    baseLongImpulse = 0.19f * inSuspensionImpulse;
                    baseLatImpulse = 0.17f * inSuspensionImpulse;
                }

                if (snowDepth > 0.004f) {
                    const float snowCover = std::clamp(snowDepth / 0.030f, 0.0f, 1.0f);
                    // Powder gives moderate grip; packed ruts polish slicker; wet slush is most slippery
                    const float powderLong = 0.62f;
                    const float packedLong = 0.38f;
                    const float snowLongMu = std::max(
                        0.26f,
                        (powderLong + (packedLong - powderLong) * snowComp) * (1.0f - 0.32f * snowWet)
                    );
                    const float powderLat = 0.58f;
                    const float packedLat = 0.34f;
                    const float snowLatMu = std::max(
                        0.22f,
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

                // Mechanical shaft coupling for locked axle differentials and locked 4H center transfer case
                // (prevents single unloaded wheels from spiking above redline and rebounding opposite wheels).
                if (wheels.size() == 4 && ctx.mDeltaTime > 0.0f) {
                    if (implRaw->diff_locks_enabled) {
                        const float axleAlpha = 1.0f - std::exp(-ctx.mDeltaTime / 0.025f);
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
                        const float centerAlpha = 1.0f - std::exp(-ctx.mDeltaTime / 0.045f);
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
            }
        );
    }

    impl_->vehicle_collision_tester = collisionTester;
    impl_->vehicle_constraint = constraint;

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

        if (auto* controller = static_cast<JPH::WheeledVehicleController*>(
                impl_->vehicle_constraint->GetController())) {
            float effectiveBrake = impl_->current_brake_input;
            if (std::abs(desiredForward) < 1.0e-3f &&
                std::abs(impl_->current_forward_input) < 1.0e-3f &&
                !impl_->chassis_body_id.IsInvalid()) {
                const float chassisSpeed =
                    impl_->physics_system->GetBodyInterface().GetLinearVelocity(impl_->chassis_body_id).Length();
                if (chassisSpeed < 0.12f) {
                    // Standstill hold prevents idle engine torque / buoyancy from spinning lightened wheels
                    effectiveBrake = std::max(effectiveBrake, 0.35f);
                }
            }
            float effectiveForward = impl_->current_forward_input;
            if (impl_->low_range_enabled) {
                // Smooth progressive pedal curve only (no threshold slip cutoff that oscillates torque)
                const float absFwd = std::abs(effectiveForward);
                if (absFwd > 1.0e-4f) {
                    const float sign = (effectiveForward >= 0.0f) ? 1.0f : -1.0f;
                    effectiveForward = sign * std::pow(absFwd, 1.45f);
                }
            }
            controller->SetDriverInput(
                effectiveForward,
                effectiveRightInput,
                effectiveBrake,
                impl_->current_hand_brake_input
            );
        }

        const auto& wheels = impl_->vehicle_constraint->GetWheels();
        if (wheels.size() == 4) {
            for (std::size_t i = 0; i < 4; ++i) {
                impl_->prev_wheel_lengths[i] = wheels[i]->GetSuspensionLength();
            }
            impl_->has_prev_wheel_lengths = true;

            if (impl_->rolling_resistance_coeff > 0.0f && !impl_->chassis_body_id.IsInvalid()) {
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
                        impl_->wheel_snow_depth_m[i] = snowSample.effective_depth_m;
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

                        if (sandFactor > 0.25f) {
                            const float baseSink = 0.03f * sandFactor;
                            const float slip = std::isfinite(wv->mLongitudinalSlip) ? std::abs(wv->mLongitudinalSlip) : 0.0f;
                            const float rimSpeed = std::abs(w->GetAngularVelocity()) * impl_->wheel_radii[i];
                            const float spinExcess = std::max(0.0f, rimSpeed - groundSpeed);
                            if (groundSpeed < 1.5f && (slip > 0.35f || spinExcess > 1.2f) && rimSpeed > 0.6f) {
                                // Spinning in place digs progressively down to 0.32 m (~2.5-3.5 s at full throttle)
                                const float speedAtten = 1.0f - (groundSpeed / 1.5f) * 0.40f;
                                const float digRate = (0.075f + 0.028f * std::min(spinExcess, 6.0f)) * sandFactor * speedAtten;
                                impl_->wheel_extra_sinkage_m[i] = std::min(0.29f, impl_->wheel_extra_sinkage_m[i] + digRate * dt);
                                impl_->wheel_dig_rate_mps[i] = digRate;
                            } else if (groundSpeed >= 0.25f && slip <= 0.35f) {
                                // Climbing out of the dug rut proportionally to actual horizontal distance traveled
                                const float recover = (groundSpeed * dt) * 0.18f;
                                impl_->wheel_extra_sinkage_m[i] = std::max(0.0f, impl_->wheel_extra_sinkage_m[i] - recover);
                                impl_->wheel_dig_rate_mps[i] = 0.0f;
                            } else {
                                impl_->wheel_dig_rate_mps[i] = 0.0f;
                            }
                            impl_->wheel_own_sinkage_m[i] = std::min(0.32f, baseSink + impl_->wheel_extra_sinkage_m[i]);
                        } else {
                            impl_->wheel_dig_rate_mps[i] = 0.0f;
                            impl_->wheel_extra_sinkage_m[i] = std::max(0.0f, impl_->wheel_extra_sinkage_m[i] - 0.25f * dt);
                            impl_->wheel_own_sinkage_m[i] = std::max(0.0f, impl_->wheel_own_sinkage_m[i] - 0.25f * dt);
                        }
                        // Smoothly filter effective support drop (tau = 0.28 s) for sand/dirt ruts (tires sit physically on ground inside raised visual snow)
                        const float targetEffectiveSinkage = std::min(
                            0.32f,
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
                        const float sandDrag = sandFactor * (
                            0.07f * (1.0f - rutCompactionRelief) +
                            0.65f * (impl_->wheel_sinkage_m[i] / 0.32f)
                        );
                        // Deep snow plowing resistance scales with loose un-cleared snow depth & wetness (slush is heavier than dry powder)
                        const float snowDepthNorm = std::clamp(snowSample.effective_depth_m / 0.28f, 0.0f, 1.8f);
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

                        if (impl_->snow_system && snowSample.global_depth_m > 0.004f &&
                            !snowSample.on_open_water &&
                            (groundSpeed > 0.12f || absWheelOmega > 0.80f)) {
                            const bool hasPrev = impl_->wheel_has_last_snow_carve[i];
                            const float dxCarve = cpX - impl_->wheel_last_snow_carve_xz[i][0];
                            const float dzCarve = cpZ - impl_->wheel_last_snow_carve_xz[i][1];
                            const float distSq = dxCarve * dxCarve + dzCarve * dzCarve;
                            if (!hasPrev || distSq >= (0.05f * 0.05f) ||
                                (absWheelOmega > 1.5f && snowSample.cleared_factor < 0.70f)) {
                                impl_->snow_system->carveWheelRut(
                                    cpX,
                                    cpZ,
                                    impl_->wheel_radii[i],
                                    w->GetSettings()->mWidth,
                                    normalForceN / 9.81f
                                );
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
            JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
            JPH::RVec3 rootPos = JPH::RVec3::sZero();
            JPH::Quat rootRot = JPH::Quat::sIdentity();
            bodyInterface.GetPositionAndRotation(impl_->chassis_body_id, rootPos, rootRot);
            rootRot = rootRot.Normalized();

            const JPH::Vec3 chassisVel = bodyInterface.GetLinearVelocity(impl_->chassis_body_id);
            const JPH::Vec3 chassisOmega = bodyInterface.GetAngularVelocity(impl_->chassis_body_id);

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
                        const JPH::Vec3 ptVel = bodyInterface.GetPointVelocity(impl_->chassis_body_id, worldPt);
                        const float ptSpeed = ptVel.Length();
                        JPH::Vec3 dragForce = JPH::Vec3::sZero();
                        if (ptSpeed > 1.0e-4f && std::isfinite(ptSpeed)) {
                            const float rawDrag = sub * ((wc.linear_drag / 18.0f) + (wc.quadratic_drag / 18.0f) * ptSpeed);
                            const float maxAntiRev = (0.85f * cellMass * ptSpeed) / dt;
                            const float clampedDrag = std::min(rawDrag * ptSpeed, maxAntiRev);
                            dragForce = ptVel * (-clampedDrag / ptSpeed);

                            // Extra vertical hydrodynamic heave damping to quickly settle buoyancy bounce
                            const float vy = ptVel.GetY();
                            const float absVy = std::abs(vy);
                            if (absVy > 1.0e-4f) {
                                const float heaveDrag = sub * (wc.linear_drag / 18.0f) * 2.8f * absVy;
                                const float maxHeaveAntiRev = (0.85f * cellMass * absVy) / dt;
                                const float clampedHeave = std::min(heaveDrag, maxHeaveAntiRev);
                                dragForce += JPH::Vec3(0.0f, (vy > 0.0f ? -clampedHeave : clampedHeave), 0.0f);
                            }
                        }

                        const JPH::Vec3 totalCellForce = JPH::Vec3(0.0f, buoyMag, 0.0f) + dragForce;
                        bodyInterface.AddForce(
                            impl_->chassis_body_id,
                            totalCellForce,
                            worldPt,
                            JPH::EActivation::DontActivate
                        );
                    }
                }
            }

            const float avgSub = subSum / 18.0f;
            if (avgSub > 0.0f) {
                const JPH::Vec3 angDragTorque = chassisOmega * (-wc.angular_drag * avgSub);
                bodyInterface.AddTorque(
                    impl_->chassis_body_id,
                    angDragTorque,
                    JPH::EActivation::DontActivate
                );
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
                const auto& wheels = impl_->vehicle_constraint->GetWheels();
                const float wheelMassShare = impl_->chassis_mass_kg / 4.0f;
                for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
                    const JPH::RMat44 wMat = impl_->vehicle_constraint->GetWheelWorldTransform(
                        static_cast<JPH::uint>(wi),
                        JPH::Vec3(1.0f, 0.0f, 0.0f),
                        JPH::Vec3(0.0f, 1.0f, 0.0f)
                    );
                    const JPH::RVec3 wPos = wMat.GetTranslation();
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
                        const JPH::Vec3 wVel = bodyInterface.GetPointVelocity(impl_->chassis_body_id, wPos);
                        const float wSpeed = wVel.Length();
                        const float horizSpeed = std::hypot(wVel.GetX(), wVel.GetZ());
                        const auto* wv = static_cast<const JPH::WheelWV*>(wheels[wi]);
                        const float spinSpeed = std::abs(wheels[wi]->GetAngularVelocity()) * radius;
                        const float slip = std::isfinite(wv->mLongitudinalSlip) ? std::abs(wv->mLongitudinalSlip) : 0.0f;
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
                                const float rawWheelDrag = subW * wc.wheel_drag * (1.0f + 0.5f * wSpeed);
                                const float maxWheelAntiRev = (0.85f * wheelMassShare * wSpeed) / dt;
                                const float clampedWheelDrag = std::min(rawWheelDrag * wSpeed, maxWheelAntiRev);
                                fWheel += wVel * (-clampedWheelDrag / wSpeed);
                            }
                            bodyInterface.AddForce(
                                impl_->chassis_body_id,
                                fWheel,
                                wPos,
                                JPH::EActivation::DontActivate
                            );
                        }
                    }
                }
            }
            sample.total_buoyancy_force_n = totalBuoyancyForceN;
            impl_->water_interaction = sample;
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

        const auto& wheels = impl_->vehicle_constraint->GetWheels();
        bool anyWheelOnIce = false;
        bool brokeAnyIceThisStep = false;
        std::array<float, 4> wheelIceThickM{0.0f, 0.0f, 0.0f, 0.0f};
        std::array<std::array<float, 2>, 4> wheelXZ{};

        for (std::size_t wi = 0; wi < 4 && wi < wheels.size(); ++wi) {
            const bool wasOnIce = impl_->wheel_on_ice[wi];
            const JPH::Vec3 ap = wheels[wi]->GetSettings()->mPosition;
            const JPH::RVec3 wAttach = rootPos + JPH::RVec3(rootRot * ap);
            const float wx = static_cast<float>(wAttach.GetX());
            const float wz = static_cast<float>(wAttach.GetZ());
            wheelXZ[wi] = {wx, wz};
            const float wy = static_cast<float>(wAttach.GetY()) - impl_->wheel_radii[wi] - 0.29f;
            const auto iceSample = impl_->ice_system->sampleAt(wx, wz);

            const bool currentlySubmerged = !wasOnIce && iceSample.in_domain &&
                (iceSample.water_depth_m > 0.01f) && (wy < iceSurfaceY - 0.04f);

            if (!currentlySubmerged && iceSample.supportsLoadKg(impl_->chassis_mass_kg)) {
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
                }
            } else {
                impl_->wheel_on_ice[wi] = false;
                impl_->wheel_submerged[wi] = currentlySubmerged;
                if (!impl_->ice_support_pad_ids[wi].IsInvalid()) {
                    bodyInterface.SetPosition(
                        impl_->ice_support_pad_ids[wi],
                        JPH::RVec3(0.0, -1000.0, 0.0),
                        JPH::EActivation::DontActivate
                    );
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

        // Front bumper fracture check when advancing into weak ice (above water or moving while submerged)
        if (!centerSubmerged || groundSpeed > 0.35f) {
            const JPH::RVec3 bumperWorld = rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, 0.40f, -1.95f));
            if (static_cast<float>(bumperWorld.GetY()) <= iceSurfaceY + 0.30f) {
                const float bx = static_cast<float>(bumperWorld.GetX());
                const float bz = static_cast<float>(bumperWorld.GetZ());
                if (impl_->ice_system->fractureDisc(
                        bx, bz, 1.05f, fwd.GetX(), fwd.GetZ(), groundSpeed, impl_->chassis_mass_kg)) {
                    impl_->has_pending_ice_break = true;
                    impl_->pending_ice_break_xz = {bx, bz};
                    brokeAnyIceThisStep = true;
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
                bodyInterface.SetPositionAndRotation(
                    impl_->ice_support_pad_ids[4],
                    JPH::RVec3(cx, iceSurfaceY - 0.05f - centerSag, cz),
                    rootRot,
                    JPH::EActivation::DontActivate
                );
            } else {
                bodyInterface.SetPosition(
                    impl_->ice_support_pad_ids[4],
                    JPH::RVec3(0.0, -1000.0, 0.0),
                    JPH::EActivation::DontActivate
                );
                const bool movingCenterIntoIce = centerSubmerged && groundSpeed > 0.35f;
                if ((!centerSubmerged || movingCenterIntoIce) &&
                    centerSample.in_domain &&
                    (movingCenterIntoIce || (centerSample.intact_mask > 0.25f &&
                        centerSample.thickness_m > 0.004f &&
                        static_cast<float>(rootPos.GetY()) <= iceSurfaceY + 0.20f))) {
                    if (impl_->ice_system->fractureDisc(
                            cx, cz, 1.15f, fwd.GetX(), fwd.GetZ(), groundSpeed, impl_->chassis_mass_kg)) {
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
        float gearRatioAbs = kBaseFirstGearRatio;
        if (auto* wvc = static_cast<JPH::WheeledVehicleController*>(
                impl_->vehicle_constraint->GetController())) {
            maxEngTorque = wvc->GetEngine().mMaxTorque;
            const float curRatio = std::abs(wvc->GetTransmission().GetCurrentRatio());
            const float intendedFirstRatio = impl_->low_range_enabled
                ? (kBaseFirstGearRatio * kLowRangeRatio)
                : kBaseFirstGearRatio;
            gearRatioAbs = (curRatio > 0.1f)
                ? curRatio
                : ((std::abs(impl_->current_forward_input) > 0.05f || std::abs(impl_->target_drive_input) > 0.05f)
                    ? intendedFirstRatio
                    : 0.0f);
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
        const float groundSpeed = std::hypot(chassisVel.GetX(), chassisVel.GetZ());

        const JPH::Vec3 fwdVec = rootRot * JPH::Vec3(0.0f, 0.0f, -1.0f);
        float fwdLen = std::hypot(fwdVec.GetX(), fwdVec.GetZ());
        const float fwdX = (fwdLen > 1.0e-4f) ? (fwdVec.GetX() / fwdLen) : 0.0f;
        const float fwdZ = (fwdLen > 1.0e-4f) ? (fwdVec.GetZ() / fwdLen) : -1.0f;
        const float rightX = -fwdZ;
        const float rightZ = fwdX;

        const float signedFwdSpeed = chassisVel.GetX() * fwdX + chassisVel.GetZ() * fwdZ;
        const bool reverseMode = (signedFwdSpeed < -0.05f);
        const float travelDirX = reverseMode ? -fwdX : fwdX;
        const float travelDirZ = reverseMode ? -fwdZ : fwdZ;

        const auto& cfg = impl_->chassis_config;
        const float activeZLocal = reverseMode ? cfg.rear_bumper_z_offset_m : -cfg.front_bumper_z_offset_m;
        const float activeBumperBottom = reverseMode ? cfg.rear_bumper_bottom_y : cfg.front_bumper_bottom_y;
        const JPH::RVec3 activeBumperWorld = rootPos + JPH::RVec3(rootRot * JPH::Vec3(0.0f, activeBumperBottom, activeZLocal));
        const float bx = static_cast<float>(activeBumperWorld.GetX());
        const float bz = static_cast<float>(activeBumperWorld.GetZ());

        offroad::world::BumperPlowResult plowRes{};
        if (impl_->snow_system->depthMeters() > 0.004f) {
            plowRes = impl_->snow_system->pushSnowBumper(
                bx,
                bz,
                travelDirX,
                travelDirZ,
                cfg.bumper_half_width_m,
                activeBumperBottom,
                groundSpeed,
                reverseMode,
                dt
            );
        } else {
            impl_->snow_system->resetPlowState();
        }

        const float cx = static_cast<float>(rootPos.GetX());
        const float cz = static_cast<float>(rootPos.GetZ());
        const auto centerSnow = impl_->snow_system->sampleAt(cx, cz, impl_->ice_system);
        const float snowWet = centerSnow.wetness;
        const float effBellyClearance = std::max(0.20f, cfg.underbody_clearance_m + 0.11f - 0.14f * snowWet);

        // Compute belly snow load/drag from center & wheel path snow above underbody clearance
        const float avgWheelSnow = 0.25f * (
            impl_->wheel_snow_depth_m[0] + impl_->wheel_snow_depth_m[1] +
            impl_->wheel_snow_depth_m[2] + impl_->wheel_snow_depth_m[3]
        );
        const float underbellySnow = centerSnow.on_open_water
            ? 0.0f
            : std::max(centerSnow.effective_depth_m, avgWheelSnow);
        const float bellyExcess = std::max(0.0f, underbellySnow - effBellyClearance);
        const float scaledBellyExcess = bellyExcess * (1.0f + 1.45f * snowWet);

        // High-centering traction unloading: above passability limit (~0.50 m dry, ~0.32 m wet),
        // packed snow beneath the skidplate supports weight and reduces tire bite.
        const float bellyUnload = (impl_->snow_system->depthMeters() > 0.004f && !centerSnow.on_open_water)
            ? std::clamp((scaledBellyExcess - 0.08f) / 0.16f, 0.0f, 0.92f)
            : 0.0f;
        for (std::size_t wi = 0; wi < 4; ++wi) {
            const float wBellyEx = std::max(0.0f, impl_->wheel_snow_depth_m[wi] - effBellyClearance) * (1.0f + 1.45f * snowWet);
            const float wUnload = std::clamp((wBellyEx - 0.08f) / 0.16f, 0.0f, 0.92f);
            impl_->wheel_belly_unload[wi] = std::max(bellyUnload, wUnload);
        }

        const bool stuckNow = (bellyUnload >= 0.72f) ||
            (plowRes.pile_volume_m3 > 0.50f && groundSpeed < 0.25f &&
             std::abs(impl_->current_forward_input) > 0.20f);
        impl_->snow_actively_plowing = plowRes.actively_plowing;
        impl_->snow_reverse_plowing = reverseMode && plowRes.actively_plowing;
        impl_->snow_bumper_pile_m3 = plowRes.pile_volume_m3;
        impl_->snow_bumper_cutting_m = plowRes.cutting_depth_m;
        impl_->snow_underbody_stuck = stuckNow;
        impl_->snow_spray_speed_mps = groundSpeed;

        const float hw = cfg.bumper_half_width_m;
        const float bumperY = static_cast<float>(activeBumperWorld.GetY()) + 0.10f;
        impl_->snow_corner_left_world = {bx - rightX * hw, bumperY, bz - rightZ * hw};
        impl_->snow_corner_right_world = {bx + rightX * hw, bumperY, bz + rightZ * hw};
        impl_->snow_spray_dir_left_xz = {-rightX * 0.92f + travelDirX * 0.38f, 0.0f, -rightZ * 0.92f + travelDirZ * 0.38f};
        impl_->snow_spray_dir_right_xz = {rightX * 0.92f + travelDirX * 0.38f, 0.0f, rightZ * 0.92f + travelDirZ * 0.38f};

        // Horizontal belly + bumper plow drag strictly when moving (zero forces when stationary < 0.05 m/s)
        if (groundSpeed >= 0.05f && !centerSnow.on_open_water && impl_->snow_system->depthMeters() > 0.004f) {
            const float speedRamp = std::clamp((groundSpeed - 0.05f) / 0.14f, 0.0f, 1.0f);
            const float bellyDragN = std::clamp(scaledBellyExcess / 0.18f, 0.0f, 4.0f) * 3600.0f;
            const float plowDragN =
                plowRes.cutting_depth_m * (3400.0f + 3600.0f * snowWet) +
                plowRes.pile_volume_m3 * (4200.0f + 3800.0f * snowWet);
            const float rawDragN = (bellyDragN + plowDragN) * speedRamp;
            if (rawDragN > 1.0f) {
                const float maxStepForceN = (0.65f * impl_->chassis_mass_kg * groundSpeed) / dt;
                const float clampedDragN = std::min(rawDragN, maxStepForceN);
                const JPH::Vec3 horizDir(chassisVel.GetX() / groundSpeed, 0.0f, chassisVel.GetZ() / groundSpeed);
                const JPH::RVec3 forcePos = (plowDragN > bellyDragN)
                    ? JPH::RVec3(bx, bumperY, bz)
                    : JPH::RVec3(cx, static_cast<float>(rootPos.GetY()) + cfg.underbody_clearance_m, cz);
                bodyInterface.AddForce(
                    impl_->chassis_body_id,
                    horizDir * (-clampedDragN),
                    forcePos,
                    JPH::EActivation::DontActivate
                );
            }
        }
    } else {
        impl_->wheel_belly_unload.fill(0.0f);
        impl_->snow_actively_plowing = false;
        impl_->snow_reverse_plowing = false;
        impl_->snow_underbody_stuck = false;
        impl_->snow_bumper_pile_m3 = 0.0f;
        impl_->snow_bumper_cutting_m = 0.0f;
        impl_->snow_spray_speed_mps = 0.0f;
    }

    constexpr int cCollisionSteps = 2;
    const JPH::EPhysicsUpdateError err = impl_->physics_system->Update(
        dt,
        cCollisionSteps,
        impl_->temp_allocator.get(),
        impl_->job_system.get()
    );
    if (err != JPH::EPhysicsUpdateError::None) {
        return false;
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
        const auto& wheels = impl_->vehicle_constraint->GetWheels();
        if (wheels.size() == 4) {
            for (std::size_t i = 0; i < 4; ++i) {
                const JPH::Wheel* w = wheels[i];
                const float curLen = w->GetSuspensionLength();
                impl_->last_wheel_velocities[i] = impl_->has_prev_wheel_lengths
                    ? (curLen - impl_->prev_wheel_lengths[i]) / dt
                    : 0.0f;
                impl_->last_wheel_forces[i] = w->HasContact()
                    ? (w->GetSuspensionLambda() / dt)
                    : 0.0f;
            }
        }
    }

    if (impl_->tire_track_system) {
        impl_->tire_track_system->update(wheelContactSamples());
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

} // namespace

void PhysicsWorld::setLowRange(bool enabled) noexcept {
    if (!impl_) {
        return;
    }
    impl_->low_range_enabled = enabled;
    if (impl_->vehicle_constraint) {
        if (auto* controller = static_cast<JPH::WheeledVehicleController*>(
                impl_->vehicle_constraint->GetController())) {
            auto& trans = controller->GetTransmission();
            auto& engine = controller->GetEngine();
            const float baseMaxTorque = impl_->initial_vehicle_config.has_value()
                ? impl_->initial_vehicle_config->engine_max_torque_nm
                : 560.0f;
            if (enabled) {
                if (!trans.mGearRatios.empty()) {
                    trans.mGearRatios[0] = kBaseFirstGearRatio * kLowRangeRatio;
                }
                if (!trans.mReverseGearRatios.empty()) {
                    trans.mReverseGearRatios[0] = kBaseReverseGearRatio * kLowRangeRatio;
                }
                trans.mShiftUpRPM = 100000.0f;
                engine.mMaxTorque = baseMaxTorque;
                if (trans.GetCurrentGear() > 1) {
                    trans.Set(1, 1.0f);
                }
            } else {
                if (!trans.mGearRatios.empty()) {
                    trans.mGearRatios[0] = kBaseFirstGearRatio;
                }
                if (!trans.mReverseGearRatios.empty()) {
                    trans.mReverseGearRatios[0] = kBaseReverseGearRatio;
                }
                trans.mShiftUpRPM = 3400.0f;
                engine.mMaxTorque = baseMaxTorque;
            }
        }
        applyDrivetrainSettings(
            impl_->vehicle_constraint.GetPtr(),
            impl_->four_wheel_drive_enabled,
            impl_->diff_locks_enabled
        );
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
    impl_->four_wheel_drive_enabled = enabled;
    applyDrivetrainSettings(
        impl_->vehicle_constraint.GetPtr(),
        impl_->four_wheel_drive_enabled,
        impl_->diff_locks_enabled
    );
}

void PhysicsWorld::toggleFourWheelDrive() noexcept {
    if (!impl_) {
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
    impl_->diff_locks_enabled = enabled;
    applyDrivetrainSettings(
        impl_->vehicle_constraint.GetPtr(),
        impl_->four_wheel_drive_enabled,
        impl_->diff_locks_enabled
    );
}

void PhysicsWorld::toggleDiffLocks() noexcept {
    if (!impl_) {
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
    if (impl_->vehicle_constraint) {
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
    const JPH::Vec3 chassisUp = rot * JPH::Vec3(0.0f, 1.0f, 0.0f);
    const JPH::Vec3 fwd = rot * JPH::Vec3(0.0f, 0.0f, -1.0f);
    float fx = fwd.GetX();
    float fz = fwd.GetZ();
    if (fx * fx + fz * fz < 1.0e-4f) {
        const JPH::Vec3 right = rot * JPH::Vec3(1.0f, 0.0f, 0.0f);
        fx = right.GetZ();
        fz = -right.GetX();
    }
    const float yaw = (fx * fx + fz * fz > 1.0e-6f) ? std::atan2(-fx, -fz) : 0.0f;
    const JPH::Quat levelRot = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), yaw);

    // Right the vehicle if flipped/heavily rolled (< 0.55) or level it cleanly for a 4-wheel drop
    const JPH::Quat targetRot = (chassisUp.GetY() < 0.55f) ? levelRot : levelRot;

    // Reset sand sinkage & restore Jolt wheel attachment/radius so wheels are freed from dug ruts
    impl_->wheel_sand_factor.fill(0.0f);
    impl_->wheel_snow_depth_m.fill(0.0f);
    impl_->wheel_snow_compaction.fill(0.0f);
    impl_->wheel_snow_wetness.fill(0.0f);
    impl_->wheel_belly_unload.fill(0.0f);
    impl_->wheel_has_last_snow_carve.fill(false);
    impl_->snow_actively_plowing = false;
    impl_->snow_reverse_plowing = false;
    impl_->snow_underbody_stuck = false;
    impl_->snow_bumper_pile_m3 = 0.0f;
    impl_->snow_bumper_cutting_m = 0.0f;
    impl_->snow_spray_speed_mps = 0.0f;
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
        const auto& wheels = impl_->vehicle_constraint->GetWheels();
        for (std::size_t i = 0; i < 4 && i < wheels.size(); ++i) {
            auto* wsMut = const_cast<JPH::WheelSettings*>(wheels[i]->GetSettings());
            wsMut->mPosition.SetY(impl_->wheel_base_attachment_y[i]);
            wsMut->mSuspensionSpring.mDamping = impl_->wheel_base_damping_ratio[i];
            wsMut->mRadius = impl_->wheel_radii[i];
            wheels[i]->SetAngularVelocity(0.0f);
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
    bodyInterface.SetPositionAndRotation(
        impl_->chassis_body_id,
        JPH::RVec3(static_cast<JPH::Real>(cx), static_cast<JPH::Real>(targetRootY), static_cast<JPH::Real>(cz)),
        targetRot,
        JPH::EActivation::Activate
    );
    bodyInterface.SetLinearVelocity(impl_->chassis_body_id, JPH::Vec3::sZero());
    bodyInterface.SetAngularVelocity(impl_->chassis_body_id, JPH::Vec3::sZero());
    bodyInterface.ActivateBody(impl_->chassis_body_id);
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
    return createSuspendedVehicle(savedConfig, error);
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
    return impl_->vehicle_constraint->GetWheels().size();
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

std::array<float, 16> PhysicsWorld::wheelWorldMatrix(std::size_t wheelIndex) const noexcept {
    if (!impl_ || !impl_->vehicle_constraint ||
        wheelIndex >= impl_->vehicle_constraint->GetWheels().size()) {
        return {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
    }
    const JPH::RMat44 wheelMat = impl_->vehicle_constraint->GetWheelWorldTransform(
        static_cast<JPH::uint>(wheelIndex),
        JPH::Vec3(1.0f, 0.0f, 0.0f),
        JPH::Vec3(0.0f, 1.0f, 0.0f)
    );
    return toColumnMajorArray(wheelMat);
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
    if (!impl_ || !impl_->vehicle_constraint ||
        wheelIndex >= impl_->vehicle_constraint->GetWheels().size()) {
        return false;
    }
    return impl_->vehicle_constraint->GetWheel(static_cast<JPH::uint>(wheelIndex))->HasContact();
}

float PhysicsWorld::wheelSuspensionLength(std::size_t wheelIndex) const noexcept {
    if (!impl_ || !impl_->vehicle_constraint ||
        wheelIndex >= impl_->vehicle_constraint->GetWheels().size()) {
        return 0.0f;
    }
    return impl_->vehicle_constraint->GetWheel(static_cast<JPH::uint>(wheelIndex))->GetSuspensionLength();
}

VehicleTelemetry PhysicsWorld::vehicleTelemetry() const noexcept {
    VehicleTelemetry out{};
    if (!impl_ || !impl_->physics_system || impl_->chassis_body_id.IsInvalid() ||
        !impl_->vehicle_constraint) {
        return out;
    }

    const auto& wheels = impl_->vehicle_constraint->GetWheels();
    if (wheels.size() != 4) {
        return out;
    }

    static constexpr std::array<const char*, 4> kWheelLabels{"FL", "FR", "RL", "RR"};
    for (std::size_t i = 0; i < 4; ++i) {
        const JPH::Wheel* w = wheels[i];
        const auto* wv = static_cast<const JPH::WheelWV*>(w);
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
        wt.longitudinal_slip = wv->mLongitudinalSlip;
        wt.lateral_slip_deg = JPH::RadiansToDegrees(wv->mLateralSlip);
        wt.sand_factor = impl_->wheel_sand_factor[i];
        wt.snow_depth_m = impl_->wheel_snow_depth_m[i];
        wt.wheel_sinkage_m = impl_->wheel_sinkage_m[i];
        wt.wheel_dig_rate_mps = impl_->wheel_dig_rate_mps[i];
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
    if (const auto* controller = static_cast<const JPH::WheeledVehicleController*>(
            impl_->vehicle_constraint->GetController())) {
        out.current_gear = controller->GetTransmission().GetCurrentGear();
        out.engine_rpm = controller->GetEngine().GetCurrentRPM();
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
                : JPH::Vec3(0.90f, 0.05f, 1.80f);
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
        impl_->wheel_belly_unload.fill(0.0f);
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

    const auto& wheels = impl_->vehicle_constraint->GetWheels();
    if (wheels.size() != 4) {
        return samples;
    }

    const JPH::BodyInterface& bodyInterface = impl_->physics_system->GetBodyInterface();
    const float vehicleSpeedMps = bodyInterface.GetLinearVelocity(impl_->chassis_body_id).Length();
    const bool brakeActive = impl_->current_brake_input > 0.05f;
    const bool handbrakeActive = impl_->current_hand_brake_input > 0.05f;

    for (std::size_t i = 0; i < 4; ++i) {
        const JPH::Wheel* w = wheels[i];
        const auto* wv = static_cast<const JPH::WheelWV*>(w);
        offroad::world::WheelContactSample& s = samples[i];
        s.wheel_width_m = impl_->initial_vehicle_config.has_value()
            ? impl_->initial_vehicle_config->wheels[i].width
            : 0.260f;
        s.normal_load_n = impl_->last_wheel_forces[i];
        s.longitudinal_slip = wv->mLongitudinalSlip;
        s.lateral_slip_deg = JPH::RadiansToDegrees(wv->mLateralSlip);
        s.angular_velocity_rad_s = w->GetAngularVelocity();
        s.brake_active = brakeActive;
        s.handbrake_active = (i >= 2) ? handbrakeActive : false;
        s.vehicle_speed_mps = vehicleSpeedMps;
        s.has_contact = w->HasContact();
        if (s.has_contact) {
            const JPH::RVec3 cp = w->GetContactPosition();
            const JPH::Vec3 cn = w->GetContactNormal();
            const JPH::Vec3 clong = w->GetContactLongitudinal();
            const JPH::Vec3 clat = w->GetContactLateral().NormalizedOr(JPH::Vec3(1.0f, 0.0f, 0.0f));
            const JPH::RVec3 hubPos = impl_->vehicle_constraint->GetWheelWorldTransform(
                static_cast<JPH::uint>(i),
                JPH::Vec3(1.0f, 0.0f, 0.0f),
                JPH::Vec3(0.0f, 1.0f, 0.0f)
            ).GetTranslation();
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

} // namespace offroad::physics
