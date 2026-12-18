#pragma once

#include "assets/AssetModel.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/TerrainData.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace offroad::world {

struct TreeTemplateSubmesh {
    std::vector<offroad::assets::AssetVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    bool double_sided = false;
    bool is_trunk = false;
    std::size_t template_prim_index = 0;
};

struct TreeFractureSubDraw {
    std::size_t template_prim_index = 0;
    std::uint32_t index_offset = 0;
    std::uint32_t index_count = 0;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    bool double_sided = false;
};

struct TreeFracturePieceMesh {
    std::vector<TreeFractureSubDraw> subdraws;
    std::array<float, 3> local_pivot{0.0f, 0.0f, 0.0f};
    float ground_clearance_m = 0.20f;
    float air_drag_per_sec = 0.45f;
    bool is_crown_only = false;
};

struct TreeFractureMeshOutput {
    std::vector<offroad::assets::AssetVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<TreeFracturePieceMesh> pieces;
    std::vector<std::array<float, 3>> cut_positions_local;
    bool fell_back_to_unsplit = false;
};

/// Generates a randomized, closed-cap multi-piece fracture of a conifer tree mesh in tree-root space.
[[nodiscard]]
TreeFractureMeshOutput fractureTreeRandomly(
    std::span<const TreeTemplateSubmesh> templateSubmeshes,
    std::uint64_t seed,
    float impactHeightLocal,
    const std::array<float, 3>& impactDirLocal,
    float impactSpeedMps,
    std::size_t maxVertices = 4096,
    std::size_t maxIndices = 12288
);

struct TreePoseInput {
    bool is_falling = false;
    bool is_downed = false;
    bool is_despawning = false;
    bool is_removed = false;
    float bend_angle_rad = 0.0f;
    float fade_alpha = 1.0f;
    float sink_offset_m = 0.0f;
    std::array<float, 3> world_position{0.0f, 0.0f, 0.0f};
    std::array<float, 16> model_matrix{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
};

struct ActiveTreePiece {
    std::vector<TreeFractureSubDraw> subdraws;
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 4> rot_quat{0.0f, 0.0f, 0.0f, 1.0f};
    std::array<float, 3> vel{0.0f, 0.0f, 0.0f};
    std::array<float, 3> ang_vel{0.0f, 0.0f, 0.0f};
    float ground_clearance_m = 0.20f;
    float air_drag_per_sec = 0.45f;
    float bounce = 0.10f;
    bool is_crown_only = false;
};

struct TreeCutBurstRequest {
    std::size_t tree_index = 0;
    std::array<float, 3> world_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> crown_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> push_dir_xz{0.0f, 0.0f, -1.0f};
    float impact_speed_mps = 0.0f;
    std::uint64_t seed = 0;
};

class TreeFractureSystem {
public:
    static constexpr std::size_t kMaxVerticesPerSlot = 4096;
    static constexpr std::size_t kMaxIndicesPerSlot = 12288;

    void setTemplateSubmeshes(std::vector<TreeTemplateSubmesh> submeshes);
    void ensureTreeCapacity(std::size_t treeCount);
    void reset() noexcept;

    void queueUproot(
        std::size_t treeIndex,
        std::uint64_t seed,
        const std::array<float, 3>& pushDirXZ,
        float yawRad,
        float impactHeightLocal,
        float impactSpeedMps,
        float impactImpulseNs,
        float uprootImpulseNs,
        float initialBendAngleRad,
        float initialTipAngularVelRadS
    );

    void update(
        float deltaSeconds,
        std::span<const TreePoseInput> treePoses,
        const TerrainData* terrain,
        const LagoonIceSystem* iceSystem,
        std::vector<TreeCutBurstRequest>& outBurstRequests
    );

    [[nodiscard]] bool consumeNeedsGpuUpload(
        std::size_t treeIndex,
        const TreeFractureMeshOutput*& outMesh
    ) noexcept;

    [[nodiscard]] bool isTreeFractured(std::size_t treeIndex) const noexcept;
    [[nodiscard]] const std::vector<ActiveTreePiece>* treePieces(std::size_t treeIndex) const noexcept;

    [[nodiscard]] static std::array<float, 16> composePieceMatrix(
        const ActiveTreePiece& piece,
        float sinkOffsetM
    ) noexcept;

private:
    struct TreeBreakEntry {
        bool pending_fracture = false;
        bool fractured = false;
        bool immediate_fracture = false;
        bool needs_gpu_upload = false;
        std::uint64_t seed = 0;
        float trigger_angle_rad = 0.78f;
        float trigger_timer_s = 0.0f;
        float max_tip_delay_s = 0.42f;
        float impact_height_local_m = 0.65f;
        float impact_speed_mps = 0.0f;
        float initial_tip_ang_vel = 2.0f;
        float yaw_rad = 0.0f;
        std::array<float, 3> push_dir_xz{0.0f, 0.0f, -1.0f};
        TreeFractureMeshOutput gpu_mesh;
        std::vector<ActiveTreePiece> pieces;
    };

    std::vector<TreeTemplateSubmesh> template_submeshes_;
    std::vector<TreeBreakEntry> entries_;
};

} // namespace offroad::world
