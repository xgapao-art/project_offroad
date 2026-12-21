#pragma once

#include "assets/AssetModel.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/WindSystem.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace offroad::world {

struct DeciduousTreeConfig {
    std::uint32_t seed = 1337u;
    float min_height_m = 6.2f;
    float max_height_m = 9.8f;
    float base_radius_m = 0.22f;
    std::uint32_t trunk_radial_segments = 7u;
    std::uint32_t trunk_height_segments = 6u;
};

struct DeciduousTreeMeshData {
    std::vector<assets::AssetVertex> bark_vertices;
    std::vector<std::uint32_t> bark_indices;
    std::vector<assets::AssetVertex> foliage_vertices;
    std::vector<std::uint32_t> foliage_indices;
    /// Local-space twig/branch-tip anchors used by FallingLeavesSystem to detach leaves.
    std::vector<std::array<float, 3>> leaf_spawn_anchors;
    /// Linear RGB autumn palette colors matching this tree's canopy.
    std::vector<std::array<float, 3>> leaf_palette_linear;
    assets::BoundingBox bounds;
    std::uint32_t palette_index = 0u;
    const char* palette_name = "birch-yellow";
};

/// Seamless tileable CPU-generated maple bark PBR texture set (RGBA8).
struct ProceduralBarkTextures {
    std::uint32_t width = 512u;
    std::uint32_t height = 512u;
    /// sRGB albedo: grey-brown/ash-brown ridges, dark fissures, subtle lichen mottling & groove AO.
    std::vector<std::uint8_t> albedo_rgba;
    /// Tangent-space normal map derived from periodic central differences of the bark heightfield.
    std::vector<std::uint8_t> normal_rgba;
    /// glTF-packed metallic/roughness (G = matte roughness 0.86-0.96, B = metallic 0).
    std::vector<std::uint8_t> metallic_roughness_rgba;
};

/// Generates a seamless, tileable maple bark albedo, normal, and roughness texture set.
[[nodiscard]]
ProceduralBarkTextures buildProceduralMapleBarkTextures(
    std::uint32_t size = 512u,
    std::uint32_t seed = 0xB4A7C13Du
);

/// Generates a slender, airy, deterministically seeded deciduous autumn tree
/// with a tapered curving trunk, 4-5 ascending primary limbs, secondary and tertiary twigs,
/// and ~1000-2000 realistically sized (0.11-0.19 m) 5-lobed maple leaves.
[[nodiscard]]
DeciduousTreeMeshData buildProceduralDeciduousTreeMesh(
    const DeciduousTreeConfig& config = {}
) noexcept;

/// Utility helper returning a deterministic seed from a tree index and world XZ position.
[[nodiscard]]
std::uint32_t makeTreeSeedFromPlacement(std::size_t treeIndex, float worldX, float worldZ) noexcept;

/// Per-tree source data registered with FallingLeavesSystem.
struct TreeLeafSource {
    std::array<float, 3> world_position{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
    std::vector<std::array<float, 3>> local_anchors;
    std::vector<std::array<float, 3>> palette_linear;
};

enum class FallingLeafState : std::uint8_t {
    Airborne = 0,
    Resting = 1,
    Fading = 2
};

struct FallingLeaf {
    bool active = false;
    FallingLeafState state = FallingLeafState::Airborne;
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> vel{0.0f, 0.0f, 0.0f};
    std::array<float, 3> rot_rad{0.0f, 0.0f, 0.0f};
    std::array<float, 3> ang_vel_rad_s{0.0f, 0.0f, 0.0f};
    float flutter_phase = 0.0f;
    float flutter_freq = 3.0f;
    float flutter_amp = 0.45f;
    float scale_m = 0.15f;
    std::array<float, 3> color_linear{0.7f, 0.35f, 0.08f};
    float rest_timer_s = 0.0f;
    float rest_duration_s = 5.0f;
    float fade_timer_s = 0.0f;
    float fade_duration_s = 1.5f;
    float scale_fade = 1.0f;
    float terminal_fall_mps = 0.85f;
};

/// Lightweight CPU-updated ring-buffer pool of falling, drifting, landing, and fading autumn maple leaves.
class FallingLeavesSystem {
public:
    static constexpr std::size_t kMaxLeaves = 280u;
    static constexpr std::size_t kVertsPerLeaf = 11u;
    static constexpr std::size_t kIndicesPerLeaf = 30u;

    void setTreeSources(std::vector<TreeLeafSource> sources);
    void reset() noexcept;

    /// Shakes loose an impact-scaled burst of maple leaves distributed across the hit tree's canopy.
    void emitImpactBurst(
        std::size_t treeIndex,
        const std::array<float, 3>& pushDirXZ,
        float impactSpeedMps,
        const WindState& wind
    ) noexcept;

    /// Continuously sheds leaves proportional to a bending/springing-back trunk's angular velocity.
    void emitMotionShed(
        std::size_t treeIndex,
        float bendAngularVelRadS,
        const std::array<float, 3>& pushDirXZ,
        float deltaSeconds,
        const WindState& wind
    ) noexcept;

    void update(
        float deltaSeconds,
        const WindState& wind,
        std::span<const std::uint8_t> treeStandingMask,
        const TerrainData* terrain,
        const SnowAccumulationSystem* snowSystem,
        const LagoonIceSystem* iceSystem
    ) noexcept;

    /// Packs all active falling leaves into a single batched vertex/index mesh for 1 draw call.
    void buildBatchedMesh(
        std::vector<assets::AssetVertex>& outVertices,
        std::vector<std::uint32_t>& outIndices
    ) const;

    [[nodiscard]] std::size_t activeCount() const noexcept { return active_count_; }
    [[nodiscard]] const std::array<FallingLeaf, kMaxLeaves>& leaves() const noexcept { return leaves_; }

private:
    std::size_t acquireLeafSlot() noexcept;

    std::vector<TreeLeafSource> sources_;
    std::vector<float> tree_shake_accum_;
    std::vector<float> tree_burst_suppress_s_;
    std::array<FallingLeaf, kMaxLeaves> leaves_{};
    std::size_t write_idx_ = 0u;
    std::size_t active_count_ = 0u;
    float spawn_accum_ = 0.0f;
    std::uint32_t rng_ = 0x5EED1EA5u;
};

} // namespace offroad::world
