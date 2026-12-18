#pragma once

#include "assets/AssetModel.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace offroad::assets {

[[nodiscard]]
ColliderShapeKind classifyColliderNodeName(std::string_view name) noexcept;

[[nodiscard]]
std::vector<AssetColliderPart> extractAssetColliders(const Asset& asset);

[[nodiscard]]
bool canRepresentVertexCountAsUint32Indices(std::size_t vertexCount) noexcept;

[[nodiscard]]
bool validateFileReadRange(
    std::uintmax_t fileSize,
    std::size_t byteOffset,
    std::size_t& outReadSize,
    std::string& error
);

// Loads a glTF 2.0 / GLB asset from `path`.
//
// Data URI support:
// - Base64 data URIs (`data:<mime>;base64,...`) for buffers and images are
//   decoded in-memory without filesystem access.
// - Non-base64 data URIs (such as percent-encoded payloads without `;base64,`)
//   are not supported by fastgltf v1.0.1 and are rejected with a diagnostic.
[[nodiscard]]
std::optional<Asset> loadAssetFromFile(
    const std::filesystem::path& path,
    std::string& error
);

[[nodiscard]]
std::optional<Asset> loadAssetFromMemory(
    std::span<const std::uint8_t> bytes,
    std::string& error,
    const std::filesystem::path& baseDirectory = {}
);

} // namespace offroad::assets
