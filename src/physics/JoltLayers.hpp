#pragma once

#include "assets/AssetModel.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>

#include <array>
#include <string>
#include <vector>

namespace offroad::physics {

namespace Layers {
inline constexpr JPH::ObjectLayer NON_MOVING = 0;
inline constexpr JPH::ObjectLayer MOVING = 1;
inline constexpr JPH::ObjectLayer NO_COLLISION = 2;
inline constexpr JPH::ObjectLayer NUM_LAYERS = 3;
} // namespace Layers

namespace BroadPhaseLayers {
inline constexpr JPH::BroadPhaseLayer NON_MOVING(0);
inline constexpr JPH::BroadPhaseLayer MOVING(1);
inline constexpr JPH::uint NUM_LAYERS = 2;
} // namespace BroadPhaseLayers

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() noexcept;

    JPH::uint GetNumBroadPhaseLayers() const override;
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override;

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const override;
#endif

private:
    JPH::BroadPhaseLayer object_to_broad_phase_[Layers::NUM_LAYERS];
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer1, JPH::BroadPhaseLayer inLayer2) const override;
};

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inObject1, JPH::ObjectLayer inObject2) const override;
};

/// Process-wide refcounted Jolt runtime init/shutdown (mutex-protected in JoltLayers.cpp).
void acquireJoltRuntime();
void releaseJoltRuntime() noexcept;

/// Converts a Jolt real matrix to a 16-float column-major array.
[[nodiscard]]
std::array<float, 16> toColumnMajorArray(const JPH::RMat44& mat) noexcept;

/// Builds a single or compound Jolt collision shape from parsed GLB collider parts.
[[nodiscard]]
bool buildJoltShapeFromColliders(
    const std::vector<offroad::assets::AssetColliderPart>& colliders,
    bool allowMeshShape,
    JPH::RefConst<JPH::Shape>& outShape,
    std::string& error
);

} // namespace offroad::physics
