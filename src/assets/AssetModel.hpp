#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace offroad::assets {

enum class PrimitiveTopology {
    Points,
    Lines,
    LineLoop,
    LineStrip,
    Triangles,
    TriangleStrip,
    TriangleFan
};

struct AssetVertex {
    float position[3]{0.0f, 0.0f, 0.0f};
    float normal[3]{0.0f, 1.0f, 0.0f};
    float tangent[4]{1.0f, 0.0f, 0.0f, 1.0f};
    float texcoord0[2]{0.0f, 0.0f};
    float color0[4]{1.0f, 1.0f, 1.0f, 1.0f};
};

struct BoundingBox {
    float min[3]{0.0f, 0.0f, 0.0f};
    float max[3]{0.0f, 0.0f, 0.0f};
    bool valid = false;
};

struct AssetPrimitive {
    PrimitiveTopology topology = PrimitiveTopology::Triangles;
    std::vector<AssetVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::optional<std::size_t> material_index;
    BoundingBox bounds;
    bool has_normals = false;
    bool has_tangents = false;
    bool has_texcoords = false;
    bool has_colors = false;
};

struct AssetMesh {
    std::string name;
    std::vector<AssetPrimitive> primitives;
};

enum class AlphaMode {
    Opaque,
    Mask,
    Blend
};

enum class TextureColorSpace {
    Srgb,
    Linear
};

struct TextureBinding {
    std::size_t texture_index = 0;
    TextureColorSpace color_space = TextureColorSpace::Linear;
};

struct AssetMaterial {
    std::string name;
    float base_color_factor[4]{1.0f, 1.0f, 1.0f, 1.0f};
    float metallic_factor = 1.0f;
    float roughness_factor = 1.0f;
    float emissive_factor[3]{0.0f, 0.0f, 0.0f};
    std::optional<TextureBinding> base_color_texture;
    std::optional<TextureBinding> metallic_roughness_texture;
    std::optional<TextureBinding> normal_texture;
    std::optional<TextureBinding> occlusion_texture;
    std::optional<TextureBinding> emissive_texture;
    AlphaMode alpha_mode = AlphaMode::Opaque;
    float alpha_cutoff = 0.5f;
    bool double_sided = false;
};

struct AssetSampler {
    std::optional<int> mag_filter;
    std::optional<int> min_filter;
    int wrap_s = 10497; // GL_REPEAT
    int wrap_t = 10497;
};

struct AssetImage {
    std::string name;
    std::string mime_type;
    std::vector<std::uint8_t> encoded_bytes;
};

struct AssetTextureRef {
    std::string name;
    std::optional<std::size_t> image_index;
    AssetSampler sampler;
};

struct TrsTransform {
    std::array<float, 3> translation{0.0f, 0.0f, 0.0f};
    std::array<float, 4> rotation{0.0f, 0.0f, 0.0f, 1.0f};
    std::array<float, 3> scale{1.0f, 1.0f, 1.0f};
};

struct MatrixTransform {
    std::array<float, 16> matrix{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
};

using AssetTransform = std::variant<TrsTransform, MatrixTransform>;

[[nodiscard]]
std::array<float, 16> toLocalMatrix(const AssetTransform& transform) noexcept;

enum class ColliderShapeKind {
    None,
    ConvexHull,
    Box,
    Capsule,
    Mesh
};

struct AssetColliderPart {
    std::string node_name;
    ColliderShapeKind kind = ColliderShapeKind::None;
    std::vector<std::array<float, 3>> vertices;
    std::vector<std::uint32_t> indices;
    BoundingBox bounds;
};

struct AssetNode {
    std::string name;
    std::optional<std::size_t> parent;
    std::vector<std::size_t> children;
    std::optional<std::size_t> mesh_index;
    AssetTransform transform{TrsTransform{}};
    ColliderShapeKind collider_kind = ColliderShapeKind::None;

    [[nodiscard]]
    bool isCollisionOnly() const noexcept {
        return collider_kind != ColliderShapeKind::None;
    }
};

struct Asset {
    std::string source_path;
    std::vector<AssetMesh> meshes;
    std::vector<AssetMaterial> materials;
    std::vector<AssetTextureRef> textures;
    std::vector<AssetImage> images;
    std::vector<AssetNode> nodes;
    std::vector<std::size_t> root_nodes;
};

} // namespace offroad::assets
