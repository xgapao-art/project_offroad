#include "physics/JoltLayers.hpp"

#include <Jolt/Core/Factory.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/RegisterTypes.h>

#include <algorithm>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <utility>

namespace offroad::physics {

namespace {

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

} // namespace

BPLayerInterfaceImpl::BPLayerInterfaceImpl() noexcept {
    object_to_broad_phase_[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
    object_to_broad_phase_[Layers::MOVING] = BroadPhaseLayers::MOVING;
    object_to_broad_phase_[Layers::NO_COLLISION] = BroadPhaseLayers::NON_MOVING;
}

JPH::uint BPLayerInterfaceImpl::GetNumBroadPhaseLayers() const {
    return BroadPhaseLayers::NUM_LAYERS;
}

JPH::BroadPhaseLayer BPLayerInterfaceImpl::GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const {
    JPH_ASSERT(inLayer < Layers::NUM_LAYERS);
    return object_to_broad_phase_[inLayer];
}

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
const char* BPLayerInterfaceImpl::GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const {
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

bool ObjectVsBroadPhaseLayerFilterImpl::ShouldCollide(
    JPH::ObjectLayer inLayer1,
    JPH::BroadPhaseLayer inLayer2
) const {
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

bool ObjectLayerPairFilterImpl::ShouldCollide(
    JPH::ObjectLayer inObject1,
    JPH::ObjectLayer inObject2
) const {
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

} // namespace offroad::physics
