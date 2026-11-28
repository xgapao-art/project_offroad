#include "assets/AssetReport.hpp"

#include <iomanip>
#include <sstream>
#include <utility>

namespace offroad::assets {

namespace {

const char* topologyToString(PrimitiveTopology topology) noexcept {
    switch (topology) {
        case PrimitiveTopology::Points:
            return "Points";
        case PrimitiveTopology::Lines:
            return "Lines";
        case PrimitiveTopology::LineLoop:
            return "LineLoop";
        case PrimitiveTopology::LineStrip:
            return "LineStrip";
        case PrimitiveTopology::Triangles:
            return "Triangles";
        case PrimitiveTopology::TriangleStrip:
            return "TriangleStrip";
        case PrimitiveTopology::TriangleFan:
            return "TriangleFan";
    }
    return "Unknown";
}

const char* alphaModeToString(AlphaMode mode) noexcept {
    switch (mode) {
        case AlphaMode::Opaque:
            return "Opaque";
        case AlphaMode::Mask:
            return "Mask";
        case AlphaMode::Blend:
            return "Blend";
    }
    return "Unknown";
}

const char* colorSpaceToString(TextureColorSpace space) noexcept {
    switch (space) {
        case TextureColorSpace::Srgb:
            return "sRGB";
        case TextureColorSpace::Linear:
            return "Linear";
    }
    return "Unknown";
}

std::string displayName(const std::string& name) {
    return name.empty() ? "<unnamed>" : name;
}

std::string formatAttributes(const AssetPrimitive& prim) {
    std::string out = "POSITION";
    if (prim.has_normals) {
        out += ", NORMAL";
    }
    if (prim.has_tangents) {
        out += ", TANGENT";
    }
    if (prim.has_texcoords) {
        out += ", TEXCOORD_0";
    }
    if (prim.has_colors) {
        out += ", COLOR_0";
    }
    return out;
}

void formatTextureBinding(
    std::ostringstream& oss,
    const char* label,
    const std::optional<TextureBinding>& binding,
    const Asset& asset
) {
    if (!binding.has_value()) {
        return;
    }
    oss << "    " << label << ": texture[" << binding->texture_index << "]"
        << " (color_space=" << colorSpaceToString(binding->color_space);
    if (binding->texture_index < asset.textures.size()) {
        const auto& tex = asset.textures[binding->texture_index];
        if (tex.image_index.has_value()) {
            oss << ", image[" << *tex.image_index << "]";
        } else {
            oss << ", image=<none>";
        }
    }
    oss << ")\n";
}

bool materialHasAnyTexture(const AssetMaterial& mat) noexcept {
    return mat.base_color_texture.has_value() ||
           mat.metallic_roughness_texture.has_value() ||
           mat.normal_texture.has_value() ||
           mat.occlusion_texture.has_value() ||
           mat.emissive_texture.has_value();
}

} // namespace

std::vector<std::string> collectAssetDiagnostics(const Asset& asset) {
    std::vector<std::string> warnings;

    if (asset.meshes.empty()) {
        warnings.emplace_back("Asset contains no meshes.");
    }
    if (!asset.nodes.empty() && asset.root_nodes.empty()) {
        warnings.emplace_back("Asset contains nodes but selected scene has no root nodes.");
    }

    for (std::size_t m = 0; m < asset.meshes.size(); ++m) {
        const auto& mesh = asset.meshes[m];
        for (std::size_t p = 0; p < mesh.primitives.size(); ++p) {
            const auto& prim = mesh.primitives[p];
            const std::string prefix = "mesh[" + std::to_string(m) + "] primitive[" +
                                       std::to_string(p) + "]";
            if (prim.topology != PrimitiveTopology::Triangles) {
                warnings.push_back(
                    prefix + " uses non-triangle topology (" +
                    topologyToString(prim.topology) + ")."
                );
            }
            if (!prim.has_normals) {
                warnings.push_back(prefix + " has no extracted NORMAL attribute.");
            }
            if (prim.material_index.has_value() &&
                *prim.material_index < asset.materials.size()) {
                const auto& mat = asset.materials[*prim.material_index];
                if (mat.normal_texture.has_value() && !prim.has_tangents) {
                    warnings.push_back(
                        prefix + " uses a normal texture, but TANGENT is unavailable in the extracted representation."
                    );
                }
                if (materialHasAnyTexture(mat) && !prim.has_texcoords) {
                    warnings.push_back(
                        prefix + " uses textured material[" +
                        std::to_string(*prim.material_index) +
                        "], but TEXCOORD_0 is unavailable in the extracted representation "
                        "(current loader extracts only TEXCOORD_0; higher UV sets such as TEXCOORD_1+ are not extracted)."
                    );
                }
            }
        }
    }

    for (std::size_t t = 0; t < asset.textures.size(); ++t) {
        if (!asset.textures[t].image_index.has_value()) {
            warnings.push_back(
                "texture[" + std::to_string(t) + "] has no image source."
            );
        }
    }

    return warnings;
}

std::string formatAssetReport(
    const Asset& asset,
    const AssetReportOptions& options
) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);

    std::size_t totalPrimitives = 0;
    std::size_t totalVertices = 0;
    std::size_t totalIndices = 0;
    for (const auto& mesh : asset.meshes) {
        totalPrimitives += mesh.primitives.size();
        for (const auto& prim : mesh.primitives) {
            totalVertices += prim.vertices.size();
            totalIndices += prim.indices.size();
        }
    }

    oss << "=== Asset Overview ===\n"
        << "  source_path:     " << (asset.source_path.empty() ? "<memory>" : asset.source_path) << '\n'
        << "  nodes:           " << asset.nodes.size() << '\n'
        << "  root_nodes:      " << asset.root_nodes.size() << '\n'
        << "  meshes:          " << asset.meshes.size() << '\n'
        << "  mesh_primitives: " << totalPrimitives << '\n'
        << "  materials:       " << asset.materials.size() << '\n'
        << "  textures:        " << asset.textures.size() << '\n'
        << "  images:          " << asset.images.size() << '\n';

    oss << "\n=== Geometry ===\n"
        << "  totals: meshes=" << asset.meshes.size()
        << ", primitives=" << totalPrimitives
        << ", vertices=" << totalVertices
        << ", indices=" << totalIndices << '\n';

    for (std::size_t m = 0; m < asset.meshes.size(); ++m) {
        const auto& mesh = asset.meshes[m];
        oss << "  mesh[" << m << "] " << displayName(mesh.name)
            << " (primitives=" << mesh.primitives.size() << ")\n";
        for (std::size_t p = 0; p < mesh.primitives.size(); ++p) {
            const auto& prim = mesh.primitives[p];
            oss << "    primitive[" << p << "]: topology=" << topologyToString(prim.topology)
                << ", vertices=" << prim.vertices.size()
                << ", indices=" << prim.indices.size();
            if (prim.material_index.has_value()) {
                oss << ", material=" << *prim.material_index;
            }
            oss << '\n'
                << "      extracted_attributes: " << formatAttributes(prim) << '\n';
            if (prim.bounds.valid) {
                oss << "      bounds_min: [" << prim.bounds.min[0] << ", "
                    << prim.bounds.min[1] << ", " << prim.bounds.min[2] << "]\n"
                    << "      bounds_max: [" << prim.bounds.max[0] << ", "
                    << prim.bounds.max[1] << ", " << prim.bounds.max[2] << "]\n";
            } else {
                oss << "      bounds:     <unavailable>\n";
            }
        }
    }

    oss << "\n=== Materials & Textures ===\n";
    if (asset.materials.empty()) {
        oss << "  (none)\n";
    }
    for (std::size_t i = 0; i < asset.materials.size(); ++i) {
        const auto& mat = asset.materials[i];
        oss << "  material[" << i << "] " << displayName(mat.name) << '\n'
            << "    alpha_mode:        " << alphaModeToString(mat.alpha_mode)
            << " (cutoff=" << mat.alpha_cutoff << ")\n"
            << "    double_sided:      " << (mat.double_sided ? "true" : "false") << '\n'
            << "    base_color_factor: [" << mat.base_color_factor[0] << ", "
            << mat.base_color_factor[1] << ", " << mat.base_color_factor[2] << ", "
            << mat.base_color_factor[3] << "]\n"
            << "    metallic_factor:   " << mat.metallic_factor << '\n'
            << "    roughness_factor:  " << mat.roughness_factor << '\n';
        formatTextureBinding(oss, "base_color_texture", mat.base_color_texture, asset);
        formatTextureBinding(oss, "metallic_roughness_texture", mat.metallic_roughness_texture, asset);
        formatTextureBinding(oss, "normal_texture", mat.normal_texture, asset);
        formatTextureBinding(oss, "occlusion_texture", mat.occlusion_texture, asset);
        formatTextureBinding(oss, "emissive_texture", mat.emissive_texture, asset);
    }

    oss << "\n=== Scene Hierarchy ===\n";
    if (asset.root_nodes.empty()) {
        oss << "  (empty)\n";
    } else {
        struct StackEntry {
            std::size_t node_index = 0;
            std::size_t depth = 0;
        };
        std::vector<StackEntry> stack;
        for (auto it = asset.root_nodes.rbegin(); it != asset.root_nodes.rend(); ++it) {
            if (*it < asset.nodes.size()) {
                stack.push_back(StackEntry{*it, 0});
            }
        }

        std::size_t displayed = 0;
        bool truncated = false;
        while (!stack.empty()) {
            const StackEntry entry = stack.back();
            stack.pop_back();

            if (displayed >= options.max_hierarchy_nodes) {
                truncated = true;
                break;
            }

            const auto& node = asset.nodes[entry.node_index];
            oss << "  " << std::string(entry.depth * 2, ' ')
                << "node[" << entry.node_index << "] " << displayName(node.name)
                << " | mesh=" << (node.mesh_index.has_value() ? std::to_string(*node.mesh_index) : "<none>")
                << " | transform=" << (std::holds_alternative<TrsTransform>(node.transform) ? "TRS" : "Matrix")
                << " | children=" << node.children.size() << '\n';
            ++displayed;

            for (auto it = node.children.rbegin(); it != node.children.rend(); ++it) {
                if (*it < asset.nodes.size()) {
                    stack.push_back(StackEntry{*it, entry.depth + 1});
                }
            }
        }

        if (truncated) {
            oss << "  ... truncated (displayed " << displayed
                << " of " << asset.nodes.size() << " nodes)\n";
        }
    }

    oss << "\n=== Images ===\n";
    if (asset.images.empty()) {
        oss << "  (none)\n";
    }
    for (std::size_t i = 0; i < asset.images.size(); ++i) {
        const auto& img = asset.images[i];
        oss << "  image[" << i << "] " << displayName(img.name)
            << " | mime=" << (img.mime_type.empty() ? "<unknown>" : img.mime_type)
            << " | bytes=" << img.encoded_bytes.size() << '\n';
    }

    oss << "\n=== Diagnostics ===\n";
    const auto diagnostics = collectAssetDiagnostics(asset);
    if (diagnostics.empty()) {
        oss << "  (none)\n";
    } else {
        for (const auto& warning : diagnostics) {
            oss << "  WARNING: " << warning << '\n';
        }
    }

    return oss.str();
}

} // namespace offroad::assets
