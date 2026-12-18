#include "assets/GlbLoader.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <system_error>
#include <utility>

namespace offroad::assets {

namespace {

bool checkedAdd(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool checkedMul(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

std::string toLowerAscii(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string mimeTypeToString(fastgltf::MimeType mime) {
    switch (mime) {
        case fastgltf::MimeType::JPEG:
            return "image/jpeg";
        case fastgltf::MimeType::PNG:
            return "image/png";
        case fastgltf::MimeType::KTX2:
            return "image/ktx2";
        case fastgltf::MimeType::DDS:
            return "image/vnd-ms.dds";
        case fastgltf::MimeType::GltfBuffer:
        case fastgltf::MimeType::OctetStream:
            return "application/octet-stream";
        case fastgltf::MimeType::WEBP:
            return "image/webp";
        default:
            return {};
    }
}

std::string inferImageMimeFromExtension(const std::filesystem::path& path) {
    const std::string ext = toLowerAscii(path.extension().string());
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".ktx2") return "image/ktx2";
    if (ext == ".webp") return "image/webp";
    if (ext == ".dds") return "image/vnd-ms.dds";
    return "application/octet-stream";
}

bool hasUriScheme(std::string_view uri) noexcept {
    return uri.find(':') != std::string_view::npos;
}

bool isContainedInCanonicalBase(
    const std::filesystem::path& canonicalBase,
    const std::filesystem::path& canonicalTarget
) {
    auto baseIt = canonicalBase.begin();
    auto targetIt = canonicalTarget.begin();
    for (; baseIt != canonicalBase.end() && targetIt != canonicalTarget.end(); ++baseIt, ++targetIt) {
        if (*baseIt != *targetIt) {
            return false;
        }
    }
    return baseIt == canonicalBase.end();
}

bool resolveContainedExternalPath(
    const std::filesystem::path& baseDirectory,
    std::string_view uriText,
    std::filesystem::path& outCanonicalPath,
    std::string& error
) {
    if (uriText.empty()) {
        error = "External resource URI is empty.";
        return false;
    }

    if (hasUriScheme(uriText)) {
        error = "Unsupported external resource URI '" + std::string(uriText) + "'.";
        return false;
    }

    if (uriText.find('\\') != std::string_view::npos) {
        error = "External resource URI '" + std::string(uriText) + "' contains invalid path separators.";
        return false;
    }

    const std::filesystem::path relPath{std::string(uriText)};
    if (relPath.is_absolute()) {
        error = "External resource URI '" + std::string(uriText) + "' must be relative.";
        return false;
    }

    const std::filesystem::path lexNormal = relPath.lexically_normal();
    if (!lexNormal.empty() && *lexNormal.begin() == "..") {
        error = "External resource URI '" + std::string(uriText) + "' escapes the asset directory.";
        return false;
    }

    if (baseDirectory.empty()) {
        error = "External resource URI '" + std::string(uriText) +
                "' cannot be resolved without an asset base directory.";
        return false;
    }

    std::error_code ec;
    const std::filesystem::path canonicalBase = std::filesystem::canonical(baseDirectory, ec);
    if (ec) {
        error = "Failed to resolve asset base directory '" + baseDirectory.string() +
                "': " + ec.message();
        return false;
    }

    const std::filesystem::path candidate = canonicalBase / relPath;
    const std::filesystem::path canonicalTarget = std::filesystem::canonical(candidate, ec);
    if (ec) {
        error = "Missing or unreadable external resource '" + std::string(uriText) +
                "': " + ec.message();
        return false;
    }

    if (!isContainedInCanonicalBase(canonicalBase, canonicalTarget)) {
        error = "External resource URI '" + std::string(uriText) +
                "' resolves outside the asset directory.";
        return false;
    }

    const bool isRegular = std::filesystem::is_regular_file(canonicalTarget, ec);
    if (ec || !isRegular) {
        error = "External resource '" + std::string(uriText) + "' is not a regular file.";
        return false;
    }

    outCanonicalPath = canonicalTarget;
    return true;
}

bool readFileBytes(
    const std::filesystem::path& filePath,
    std::size_t byteOffset,
    std::vector<std::uint8_t>& outBytes,
    std::string& error
) {
    outBytes.clear();

    std::error_code ec;
    const std::uintmax_t fileSize = std::filesystem::file_size(filePath, ec);
    if (ec) {
        error = "Failed to query size of '" + filePath.string() + "': " + ec.message();
        return false;
    }

    std::size_t readSize = 0;
    if (!validateFileReadRange(fileSize, byteOffset, readSize, error)) {
        error = "File '" + filePath.string() + "': " + error;
        return false;
    }

    std::ifstream file(filePath, std::ios::binary);
    if (!file) {
        error = "Failed to open file '" + filePath.string() + "'.";
        return false;
    }

    if (byteOffset > 0) {
        file.seekg(static_cast<std::streamoff>(byteOffset), std::ios::beg);
        if (!file) {
            error = "Failed to seek in file '" + filePath.string() + "'.";
            return false;
        }
    }

    outBytes.resize(readSize);
    if (readSize > 0) {
        file.read(reinterpret_cast<char*>(outBytes.data()), static_cast<std::streamsize>(readSize));
        if (!file) {
            outBytes.clear();
            error = "Failed to read file '" + filePath.string() + "'.";
            return false;
        }
    }
    return true;
}

std::span<const std::byte> getBufferBytes(const fastgltf::Buffer& buffer) noexcept {
    if (const auto* arr = std::get_if<fastgltf::sources::Array>(&buffer.data)) {
        return std::span<const std::byte>(arr->bytes.data(), arr->bytes.size());
    }
    if (const auto* vec = std::get_if<fastgltf::sources::Vector>(&buffer.data)) {
        return std::span<const std::byte>(vec->bytes.data(), vec->bytes.size());
    }
    if (const auto* bv = std::get_if<fastgltf::sources::ByteView>(&buffer.data)) {
        return bv->bytes;
    }
    return {};
}

bool resolveExternalBuffers(
    fastgltf::Asset& gltf,
    const std::filesystem::path& baseDirectory,
    std::string& error
) {
    for (std::size_t i = 0; i < gltf.buffers.size(); ++i) {
        auto& buffer = gltf.buffers[i];
        if (const auto* uriSource = std::get_if<fastgltf::sources::URI>(&buffer.data)) {
            if (!uriSource->uri->valid()) {
                error = "Buffer[" + std::to_string(i) + "] has an invalid URI.";
                return false;
            }
            std::filesystem::path resolvedPath;
            if (!resolveContainedExternalPath(
                    baseDirectory,
                    uriSource->uri->string(),
                    resolvedPath,
                    error)) {
                return false;
            }

            std::vector<std::uint8_t> bytes;
            if (!readFileBytes(resolvedPath, uriSource->fileByteOffset, bytes, error)) {
                return false;
            }
            if (bytes.size() < buffer.byteLength) {
                error = "External buffer '" + std::string(uriSource->uri->string()) +
                        "' is smaller than declared byteLength.";
                return false;
            }

            fastgltf::sources::Vector vecSource;
            vecSource.mimeType = uriSource->mimeType;
            vecSource.bytes.resize(bytes.size());
            if (!bytes.empty()) {
                std::memcpy(vecSource.bytes.data(), bytes.data(), bytes.size());
            }
            buffer.data = std::move(vecSource);
        } else {
            // Note: fastgltf::Parser already decodes base64 data: URIs into sources::Array.
            const auto raw = getBufferBytes(buffer);
            if (raw.size() < buffer.byteLength) {
                error = "Buffer[" + std::to_string(i) + "] data size (" +
                        std::to_string(raw.size()) + ") is smaller than declared byteLength (" +
                        std::to_string(buffer.byteLength) + ").";
                return false;
            }
        }
    }
    return true;
}

bool extractImages(
    const fastgltf::Asset& gltf,
    const std::filesystem::path& baseDirectory,
    std::vector<AssetImage>& outImages,
    std::string& error
) {
    outImages.clear();
    outImages.reserve(gltf.images.size());

    for (std::size_t i = 0; i < gltf.images.size(); ++i) {
        const auto& srcImg = gltf.images[i];
        AssetImage dst;
        dst.name = srcImg.name;

        if (const auto* bv = std::get_if<fastgltf::sources::BufferView>(&srcImg.data)) {
            if (bv->bufferViewIndex >= gltf.bufferViews.size()) {
                error = "Image[" + std::to_string(i) + "] references out-of-range bufferView.";
                return false;
            }
            const auto& view = gltf.bufferViews[bv->bufferViewIndex];
            if (view.bufferIndex >= gltf.buffers.size()) {
                error = "Image[" + std::to_string(i) + "] bufferView references out-of-range buffer.";
                return false;
            }
            const auto raw = getBufferBytes(gltf.buffers[view.bufferIndex]);
            std::size_t viewEnd = 0;
            if (!checkedAdd(view.byteOffset, view.byteLength, viewEnd) || viewEnd > raw.size()) {
                error = "Image[" + std::to_string(i) + "] bufferView slice is out of bounds.";
                return false;
            }
            dst.mime_type = mimeTypeToString(bv->mimeType);
            dst.encoded_bytes.resize(view.byteLength);
            if (view.byteLength > 0) {
                std::memcpy(dst.encoded_bytes.data(), raw.data() + view.byteOffset, view.byteLength);
            }
        } else if (const auto* arr = std::get_if<fastgltf::sources::Array>(&srcImg.data)) {
            dst.mime_type = mimeTypeToString(arr->mimeType);
            dst.encoded_bytes.resize(arr->bytes.size());
            if (!arr->bytes.empty()) {
                std::memcpy(dst.encoded_bytes.data(), arr->bytes.data(), arr->bytes.size());
            }
        } else if (const auto* vec = std::get_if<fastgltf::sources::Vector>(&srcImg.data)) {
            dst.mime_type = mimeTypeToString(vec->mimeType);
            dst.encoded_bytes.resize(vec->bytes.size());
            if (!vec->bytes.empty()) {
                std::memcpy(dst.encoded_bytes.data(), vec->bytes.data(), vec->bytes.size());
            }
        } else if (const auto* bvSpan = std::get_if<fastgltf::sources::ByteView>(&srcImg.data)) {
            dst.mime_type = mimeTypeToString(bvSpan->mimeType);
            dst.encoded_bytes.resize(bvSpan->bytes.size());
            if (!bvSpan->bytes.empty()) {
                std::memcpy(dst.encoded_bytes.data(), bvSpan->bytes.data(), bvSpan->bytes.size());
            }
        } else if (const auto* uriSource = std::get_if<fastgltf::sources::URI>(&srcImg.data)) {
            if (!uriSource->uri->valid()) {
                error = "Image[" + std::to_string(i) + "] has an invalid URI.";
                return false;
            }
            std::filesystem::path resolvedPath;
            if (!resolveContainedExternalPath(
                    baseDirectory,
                    uriSource->uri->string(),
                    resolvedPath,
                    error)) {
                return false;
            }
            if (!readFileBytes(resolvedPath, uriSource->fileByteOffset, dst.encoded_bytes, error)) {
                return false;
            }
            dst.mime_type = mimeTypeToString(uriSource->mimeType);
            if (dst.mime_type.empty()) {
                dst.mime_type = inferImageMimeFromExtension(resolvedPath);
            }
        } else {
            error = "Image[" + std::to_string(i) + "] has an unsupported or empty data source.";
            return false;
        }

        outImages.push_back(std::move(dst));
    }

    return true;
}

bool extractTextures(
    const fastgltf::Asset& gltf,
    std::vector<AssetTextureRef>& outTextures,
    std::string& error
) {
    outTextures.clear();
    outTextures.reserve(gltf.textures.size());

    for (std::size_t i = 0; i < gltf.textures.size(); ++i) {
        const auto& srcTex = gltf.textures[i];
        AssetTextureRef dst;
        dst.name = srcTex.name;

        if (srcTex.imageIndex.has_value()) {
            if (*srcTex.imageIndex >= gltf.images.size()) {
                error = "Texture[" + std::to_string(i) + "] references out-of-range imageIndex.";
                return false;
            }
            dst.image_index = *srcTex.imageIndex;
        }

        if (srcTex.samplerIndex.has_value()) {
            if (*srcTex.samplerIndex >= gltf.samplers.size()) {
                error = "Texture[" + std::to_string(i) + "] references out-of-range samplerIndex.";
                return false;
            }
            const auto& sampler = gltf.samplers[*srcTex.samplerIndex];
            if (sampler.magFilter.has_value()) {
                dst.sampler.mag_filter = static_cast<int>(*sampler.magFilter);
            }
            if (sampler.minFilter.has_value()) {
                dst.sampler.min_filter = static_cast<int>(*sampler.minFilter);
            }
            dst.sampler.wrap_s = static_cast<int>(sampler.wrapS);
            dst.sampler.wrap_t = static_cast<int>(sampler.wrapT);
        }

        outTextures.push_back(std::move(dst));
    }

    return true;
}

bool mapTextureBinding(
    const fastgltf::Asset& gltf,
    const fastgltf::optional<fastgltf::TextureInfo>& info,
    TextureColorSpace colorSpace,
    std::optional<TextureBinding>& outBinding,
    std::string& error
) {
    if (!info.has_value()) {
        outBinding.reset();
        return true;
    }
    if (info->textureIndex >= gltf.textures.size()) {
        error = "Material references out-of-range textureIndex " +
                std::to_string(info->textureIndex) + ".";
        return false;
    }
    outBinding = TextureBinding{info->textureIndex, colorSpace};
    return true;
}

template <typename TTexInfo>
bool mapBoxedTextureBinding(
    const fastgltf::Asset& gltf,
    const fastgltf::boxed_optional<TTexInfo>& info,
    TextureColorSpace colorSpace,
    std::optional<TextureBinding>& outBinding,
    std::string& error
) {
    if (!info.has_value()) {
        outBinding.reset();
        return true;
    }
    if (info->textureIndex >= gltf.textures.size()) {
        error = "Material references out-of-range textureIndex " +
                std::to_string(info->textureIndex) + ".";
        return false;
    }
    outBinding = TextureBinding{info->textureIndex, colorSpace};
    return true;
}

bool extractMaterials(
    const fastgltf::Asset& gltf,
    std::vector<AssetMaterial>& outMaterials,
    std::string& error
) {
    outMaterials.clear();
    outMaterials.reserve(gltf.materials.size());

    for (const auto& srcMat : gltf.materials) {
        AssetMaterial dst;
        dst.name = srcMat.name;
        for (std::size_t c = 0; c < 4; ++c) {
            dst.base_color_factor[c] = static_cast<float>(srcMat.pbrData.baseColorFactor[c]);
        }
        dst.metallic_factor = static_cast<float>(srcMat.pbrData.metallicFactor);
        dst.roughness_factor = static_cast<float>(srcMat.pbrData.roughnessFactor);
        for (std::size_t c = 0; c < 3; ++c) {
            dst.emissive_factor[c] = static_cast<float>(srcMat.emissiveFactor[c]);
        }

        switch (srcMat.alphaMode) {
            case fastgltf::AlphaMode::Opaque:
                dst.alpha_mode = AlphaMode::Opaque;
                break;
            case fastgltf::AlphaMode::Mask:
                dst.alpha_mode = AlphaMode::Mask;
                break;
            case fastgltf::AlphaMode::Blend:
                dst.alpha_mode = AlphaMode::Blend;
                break;
        }
        dst.alpha_cutoff = static_cast<float>(srcMat.alphaCutoff);
        dst.double_sided = srcMat.doubleSided;

        if (!mapTextureBinding(gltf, srcMat.pbrData.baseColorTexture, TextureColorSpace::Srgb,
                               dst.base_color_texture, error) ||
            !mapTextureBinding(gltf, srcMat.pbrData.metallicRoughnessTexture, TextureColorSpace::Linear,
                               dst.metallic_roughness_texture, error) ||
            !mapTextureBinding(gltf, srcMat.normalTexture, TextureColorSpace::Linear,
                               dst.normal_texture, error) ||
            !mapBoxedTextureBinding(gltf, srcMat.occlusionTexture, TextureColorSpace::Linear,
                                    dst.occlusion_texture, error) ||
            !mapBoxedTextureBinding(gltf, srcMat.emissiveTexture, TextureColorSpace::Srgb,
                                    dst.emissive_texture, error)) {
            return false;
        }

        outMaterials.push_back(std::move(dst));
    }

    return true;
}

PrimitiveTopology mapPrimitiveTopology(fastgltf::PrimitiveType type) noexcept {
    switch (type) {
        case fastgltf::PrimitiveType::Points:
            return PrimitiveTopology::Points;
        case fastgltf::PrimitiveType::Lines:
            return PrimitiveTopology::Lines;
        case fastgltf::PrimitiveType::LineLoop:
            return PrimitiveTopology::LineLoop;
        case fastgltf::PrimitiveType::LineStrip:
            return PrimitiveTopology::LineStrip;
        case fastgltf::PrimitiveType::Triangles:
            return PrimitiveTopology::Triangles;
        case fastgltf::PrimitiveType::TriangleStrip:
            return PrimitiveTopology::TriangleStrip;
        case fastgltf::PrimitiveType::TriangleFan:
            return PrimitiveTopology::TriangleFan;
    }
    return PrimitiveTopology::Triangles;
}

bool validateBufferViewBounds(
    const fastgltf::Asset& gltf,
    std::size_t bufferViewIndex,
    const char* context,
    std::string& error
) {
    if (bufferViewIndex >= gltf.bufferViews.size()) {
        error = std::string(context) + " references out-of-range bufferView " +
                std::to_string(bufferViewIndex) + ".";
        return false;
    }
    const auto& view = gltf.bufferViews[bufferViewIndex];
    if (view.bufferIndex >= gltf.buffers.size()) {
        error = std::string(context) + " bufferView references out-of-range buffer " +
                std::to_string(view.bufferIndex) + ".";
        return false;
    }
    const auto raw = getBufferBytes(gltf.buffers[view.bufferIndex]);
    std::size_t viewEnd = 0;
    if (!checkedAdd(view.byteOffset, view.byteLength, viewEnd) || viewEnd > raw.size()) {
        error = std::string(context) + " bufferView byte range exceeds buffer size.";
        return false;
    }
    return true;
}

bool isPermittedIndexComponentType(fastgltf::ComponentType ct) noexcept {
    return ct == fastgltf::ComponentType::UnsignedByte ||
           ct == fastgltf::ComponentType::UnsignedShort ||
           ct == fastgltf::ComponentType::UnsignedInt;
}

std::size_t readUnsignedIntegerAt(
    const std::byte* ptr,
    fastgltf::ComponentType ct
) noexcept {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(ptr);
    switch (ct) {
        case fastgltf::ComponentType::UnsignedByte:
            return static_cast<std::size_t>(bytes[0]);
        case fastgltf::ComponentType::UnsignedShort:
            return static_cast<std::size_t>(bytes[0]) |
                   (static_cast<std::size_t>(bytes[1]) << 8);
        case fastgltf::ComponentType::UnsignedInt:
            return static_cast<std::size_t>(bytes[0]) |
                   (static_cast<std::size_t>(bytes[1]) << 8) |
                   (static_cast<std::size_t>(bytes[2]) << 16) |
                   (static_cast<std::size_t>(bytes[3]) << 24);
        default:
            return 0;
    }
}

// fastgltf::Parser::loadGltf does not run fastgltf::validate() automatically.
// This validates all accessor, bufferView, stride, overflow, and sparse invariants
// before fastgltf::iterateAccessor* is ever invoked.
bool validateAccessorAndSparse(
    const fastgltf::Asset& gltf,
    std::size_t accessorIndex,
    const char* context,
    std::string& error
) {
    if (accessorIndex >= gltf.accessors.size()) {
        error = std::string(context) + " accessor index " +
                std::to_string(accessorIndex) + " is out of range.";
        return false;
    }

    const auto& acc = gltf.accessors[accessorIndex];
    if (acc.type == fastgltf::AccessorType::Invalid ||
        acc.componentType == fastgltf::ComponentType::Invalid) {
        error = std::string(context) + " accessor has invalid type or componentType.";
        return false;
    }

    if (acc.count == 0) {
        error = std::string(context) + " accessor count must be > 0.";
        return false;
    }

    const std::size_t componentSize = fastgltf::getComponentByteSize(acc.componentType);
    const std::size_t elementSize = fastgltf::getElementByteSize(acc.type, acc.componentType);
    if (componentSize == 0 || elementSize == 0) {
        error = std::string(context) + " accessor has zero element size.";
        return false;
    }

    if (acc.bufferViewIndex.has_value()) {
        if (!validateBufferViewBounds(gltf, *acc.bufferViewIndex, context, error)) {
            return false;
        }
        const auto& view = gltf.bufferViews[*acc.bufferViewIndex];
        std::size_t combinedOffset = 0;
        if (!checkedAdd(view.byteOffset, acc.byteOffset, combinedOffset)) {
            error = std::string(context) + " accessor combined byteOffset overflows size_t.";
            return false;
        }
        if (acc.byteOffset % componentSize != 0 || combinedOffset % componentSize != 0) {
            error = std::string(context) + " accessor byteOffset is not aligned to component size.";
            return false;
        }
        const std::size_t stride = view.byteStride.value_or(elementSize);
        if (view.byteStride.has_value()) {
            if (stride < 4 || stride > 252 || (stride % 4) != 0 ||
                stride < elementSize || (stride % componentSize) != 0) {
                error = std::string(context) + " bufferView byteStride is invalid for accessor.";
                return false;
            }
        }
        if (acc.count > 0) {
            std::size_t stridedOffset = 0;
            std::size_t spanSize = 0;
            std::size_t totalEnd = 0;
            if (!checkedMul(acc.count - 1, stride, stridedOffset) ||
                !checkedAdd(stridedOffset, elementSize, spanSize) ||
                !checkedAdd(acc.byteOffset, spanSize, totalEnd) ||
                totalEnd > view.byteLength) {
                error = std::string(context) + " accessor byte range exceeds bufferView bounds.";
                return false;
            }
        }
    } else if (acc.byteOffset != 0) {
        error = std::string(context) +
                " accessor without a bufferView must not specify a non-zero byteOffset.";
        return false;
    }

    if (acc.sparse.has_value()) {
        const auto& sp = *acc.sparse;
        if (sp.count == 0 || sp.count > acc.count) {
            error = std::string(context) +
                    " sparse accessor count must be > 0 and <= base accessor count.";
            return false;
        }
        if (!isPermittedIndexComponentType(sp.indexComponentType)) {
            error = std::string(context) + " sparse accessor has invalid index componentType.";
            return false;
        }
        if (!validateBufferViewBounds(gltf, sp.indicesBufferView, context, error) ||
            !validateBufferViewBounds(gltf, sp.valuesBufferView, context, error)) {
            return false;
        }

        const auto& indicesView = gltf.bufferViews[sp.indicesBufferView];
        const auto& valuesView = gltf.bufferViews[sp.valuesBufferView];
        if (indicesView.byteStride.has_value() || valuesView.byteStride.has_value()) {
            error = std::string(context) + " sparse bufferView must not define byteStride.";
            return false;
        }

        const std::size_t idxElemSize = fastgltf::getComponentByteSize(sp.indexComponentType);
        std::size_t combinedIdxOffset = 0;
        if (!checkedAdd(indicesView.byteOffset, sp.indicesByteOffset, combinedIdxOffset) ||
            (sp.indicesByteOffset % idxElemSize) != 0 ||
            (combinedIdxOffset % idxElemSize) != 0) {
            error = std::string(context) + " sparse indices byteOffset is misaligned or overflows.";
            return false;
        }

        std::size_t combinedValOffset = 0;
        if (!checkedAdd(valuesView.byteOffset, sp.valuesByteOffset, combinedValOffset) ||
            (sp.valuesByteOffset % componentSize) != 0 ||
            (combinedValOffset % componentSize) != 0) {
            error = std::string(context) + " sparse values byteOffset is misaligned or overflows.";
            return false;
        }
        std::size_t idxSpan = 0;
        std::size_t idxEnd = 0;
        if (!checkedMul(sp.count, idxElemSize, idxSpan) ||
            !checkedAdd(sp.indicesByteOffset, idxSpan, idxEnd) ||
            idxEnd > indicesView.byteLength) {
            error = std::string(context) + " sparse indices byte range exceeds bufferView bounds.";
            return false;
        }

        std::size_t valSpan = 0;
        std::size_t valEnd = 0;
        if (!checkedMul(sp.count, elementSize, valSpan) ||
            !checkedAdd(sp.valuesByteOffset, valSpan, valEnd) ||
            valEnd > valuesView.byteLength) {
            error = std::string(context) + " sparse values byte range exceeds bufferView bounds.";
            return false;
        }

        // Validate sparse indices are within acc.count and strictly increasing.
        const auto idxBufferRaw = getBufferBytes(gltf.buffers[indicesView.bufferIndex]);
        const std::byte* idxBase = idxBufferRaw.data() + indicesView.byteOffset + sp.indicesByteOffset;
        std::size_t prevIdx = 0;
        for (std::size_t i = 0; i < sp.count; ++i) {
            const std::size_t curIdx = readUnsignedIntegerAt(idxBase + i * idxElemSize, sp.indexComponentType);
            if (curIdx >= acc.count) {
                error = std::string(context) + " sparse index " + std::to_string(curIdx) +
                        " is out of bounds for accessor count " + std::to_string(acc.count) + ".";
                return false;
            }
            if (i > 0 && curIdx <= prevIdx) {
                error = std::string(context) + " sparse indices are not strictly increasing.";
                return false;
            }
            prevIdx = curIdx;
        }
    }

    return true;
}

bool isFloatOrNormalizedInt(const fastgltf::Accessor& acc) noexcept {
    if (acc.componentType == fastgltf::ComponentType::Float) {
        return true;
    }
    return acc.normalized &&
           (acc.componentType == fastgltf::ComponentType::UnsignedByte ||
            acc.componentType == fastgltf::ComponentType::UnsignedShort);
}

bool extractMeshes(
    const fastgltf::Asset& gltf,
    std::vector<AssetMesh>& outMeshes,
    std::string& error
) {
    outMeshes.clear();
    outMeshes.reserve(gltf.meshes.size());

    for (std::size_t meshIdx = 0; meshIdx < gltf.meshes.size(); ++meshIdx) {
        const auto& srcMesh = gltf.meshes[meshIdx];
        AssetMesh dstMesh;
        dstMesh.name = srcMesh.name;
        dstMesh.primitives.reserve(srcMesh.primitives.size());

        for (std::size_t primIdx = 0; primIdx < srcMesh.primitives.size(); ++primIdx) {
            const auto& srcPrim = srcMesh.primitives[primIdx];
            AssetPrimitive dstPrim;
            dstPrim.topology = mapPrimitiveTopology(srcPrim.type);

            if (srcPrim.materialIndex.has_value()) {
                if (*srcPrim.materialIndex >= gltf.materials.size()) {
                    error = "Mesh[" + std::to_string(meshIdx) + "] primitive[" +
                            std::to_string(primIdx) + "] references out-of-range materialIndex.";
                    return false;
                }
                dstPrim.material_index = *srcPrim.materialIndex;
            }

            const auto posIt = srcPrim.findAttribute("POSITION");
            if (posIt == srcPrim.attributes.end()) {
                error = "Mesh[" + std::to_string(meshIdx) + "] primitive[" +
                        std::to_string(primIdx) + "] is missing mandatory POSITION attribute.";
                return false;
            }
            if (!validateAccessorAndSparse(gltf, posIt->accessorIndex, "POSITION", error)) {
                return false;
            }

            const auto& posAcc = gltf.accessors[posIt->accessorIndex];
            if (posAcc.type != fastgltf::AccessorType::Vec3 ||
                posAcc.componentType != fastgltf::ComponentType::Float) {
                error = "POSITION attribute must be VEC3 FLOAT.";
                return false;
            }

            dstPrim.vertices.resize(posAcc.count);
            if (posAcc.count > 0) {
                dstPrim.bounds.valid = true;
                for (int c = 0; c < 3; ++c) {
                    dstPrim.bounds.min[c] = std::numeric_limits<float>::max();
                    dstPrim.bounds.max[c] = std::numeric_limits<float>::lowest();
                }
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                    gltf, posAcc, [&](fastgltf::math::fvec3 p, std::size_t idx) {
                        dstPrim.vertices[idx].position[0] = p.x();
                        dstPrim.vertices[idx].position[1] = p.y();
                        dstPrim.vertices[idx].position[2] = p.z();
                        for (int c = 0; c < 3; ++c) {
                            dstPrim.bounds.min[c] = std::min(dstPrim.bounds.min[c], p[static_cast<std::size_t>(c)]);
                            dstPrim.bounds.max[c] = std::max(dstPrim.bounds.max[c], p[static_cast<std::size_t>(c)]);
                        }
                    }
                );
            }

            if (const auto normIt = srcPrim.findAttribute("NORMAL"); normIt != srcPrim.attributes.end()) {
                if (!validateAccessorAndSparse(gltf, normIt->accessorIndex, "NORMAL", error)) {
                    return false;
                }
                const auto& acc = gltf.accessors[normIt->accessorIndex];
                if (acc.count != dstPrim.vertices.size() ||
                    acc.type != fastgltf::AccessorType::Vec3 ||
                    acc.componentType != fastgltf::ComponentType::Float) {
                    error = "NORMAL attribute must be VEC3 FLOAT matching POSITION count.";
                    return false;
                }
                dstPrim.has_normals = true;
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                    gltf, acc, [&](fastgltf::math::fvec3 n, std::size_t idx) {
                        dstPrim.vertices[idx].normal[0] = n.x();
                        dstPrim.vertices[idx].normal[1] = n.y();
                        dstPrim.vertices[idx].normal[2] = n.z();
                    }
                );
            }

            if (const auto tanIt = srcPrim.findAttribute("TANGENT"); tanIt != srcPrim.attributes.end()) {
                if (!validateAccessorAndSparse(gltf, tanIt->accessorIndex, "TANGENT", error)) {
                    return false;
                }
                const auto& acc = gltf.accessors[tanIt->accessorIndex];
                if (acc.count != dstPrim.vertices.size() ||
                    acc.type != fastgltf::AccessorType::Vec4 ||
                    acc.componentType != fastgltf::ComponentType::Float) {
                    error = "TANGENT attribute must be VEC4 FLOAT matching POSITION count.";
                    return false;
                }
                dstPrim.has_tangents = true;
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(
                    gltf, acc, [&](fastgltf::math::fvec4 t, std::size_t idx) {
                        dstPrim.vertices[idx].tangent[0] = t.x();
                        dstPrim.vertices[idx].tangent[1] = t.y();
                        dstPrim.vertices[idx].tangent[2] = t.z();
                        dstPrim.vertices[idx].tangent[3] = t.w();
                    }
                );
            }

            if (const auto uvIt = srcPrim.findAttribute("TEXCOORD_0"); uvIt != srcPrim.attributes.end()) {
                if (!validateAccessorAndSparse(gltf, uvIt->accessorIndex, "TEXCOORD_0", error)) {
                    return false;
                }
                const auto& acc = gltf.accessors[uvIt->accessorIndex];
                if (acc.count != dstPrim.vertices.size() ||
                    acc.type != fastgltf::AccessorType::Vec2 ||
                    !isFloatOrNormalizedInt(acc)) {
                    error = "TEXCOORD_0 attribute must be VEC2 FLOAT or normalized UBYTE/USHORT matching POSITION count.";
                    return false;
                }
                dstPrim.has_texcoords = true;
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec2>(
                    gltf, acc, [&](fastgltf::math::fvec2 uv, std::size_t idx) {
                        dstPrim.vertices[idx].texcoord0[0] = uv.x();
                        dstPrim.vertices[idx].texcoord0[1] = uv.y();
                    }
                );
            }

            if (const auto colIt = srcPrim.findAttribute("COLOR_0"); colIt != srcPrim.attributes.end()) {
                if (!validateAccessorAndSparse(gltf, colIt->accessorIndex, "COLOR_0", error)) {
                    return false;
                }
                const auto& acc = gltf.accessors[colIt->accessorIndex];
                if (acc.count != dstPrim.vertices.size() || !isFloatOrNormalizedInt(acc)) {
                    error = "COLOR_0 attribute count or componentType invalid.";
                    return false;
                }
                if (acc.type == fastgltf::AccessorType::Vec3) {
                    dstPrim.has_colors = true;
                    fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                        gltf, acc, [&](fastgltf::math::fvec3 c, std::size_t idx) {
                            dstPrim.vertices[idx].color0[0] = c.x();
                            dstPrim.vertices[idx].color0[1] = c.y();
                            dstPrim.vertices[idx].color0[2] = c.z();
                            dstPrim.vertices[idx].color0[3] = 1.0f;
                        }
                    );
                } else if (acc.type == fastgltf::AccessorType::Vec4) {
                    dstPrim.has_colors = true;
                    fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(
                        gltf, acc, [&](fastgltf::math::fvec4 c, std::size_t idx) {
                            dstPrim.vertices[idx].color0[0] = c.x();
                            dstPrim.vertices[idx].color0[1] = c.y();
                            dstPrim.vertices[idx].color0[2] = c.z();
                            dstPrim.vertices[idx].color0[3] = c.w();
                        }
                    );
                } else {
                    error = "COLOR_0 attribute must be VEC3 or VEC4.";
                    return false;
                }
            }

            if (srcPrim.indicesAccessor.has_value()) {
                if (!validateAccessorAndSparse(gltf, *srcPrim.indicesAccessor, "indices", error)) {
                    return false;
                }
                const auto& idxAcc = gltf.accessors[*srcPrim.indicesAccessor];
                if (idxAcc.bufferViewIndex.has_value() &&
                    gltf.bufferViews[*idxAcc.bufferViewIndex].byteStride.has_value()) {
                    error = "Indices accessor bufferView must not define byteStride.";
                    return false;
                }
                if (idxAcc.type != fastgltf::AccessorType::Scalar ||
                    !isPermittedIndexComponentType(idxAcc.componentType)) {
                    error = "Indices accessor must be SCALAR UNSIGNED_BYTE, UNSIGNED_SHORT, or UNSIGNED_INT.";
                    return false;
                }
                dstPrim.indices.reserve(idxAcc.count);
                bool indexOutOfRange = false;
                std::uint32_t badIndex = 0;
                fastgltf::iterateAccessor<std::uint32_t>(gltf, idxAcc, [&](std::uint32_t v) {
                    if (static_cast<std::size_t>(v) >= dstPrim.vertices.size()) {
                        indexOutOfRange = true;
                        badIndex = v;
                    }
                    dstPrim.indices.push_back(v);
                });
                if (indexOutOfRange) {
                    error = "Mesh[" + std::to_string(meshIdx) + "] primitive[" +
                            std::to_string(primIdx) + "] has out-of-bounds index " +
                            std::to_string(badIndex) + " (vertex count " +
                            std::to_string(dstPrim.vertices.size()) + ").";
                    return false;
                }
            } else {
                if (!canRepresentVertexCountAsUint32Indices(dstPrim.vertices.size())) {
                    error = "Mesh[" + std::to_string(meshIdx) + "] primitive[" +
                            std::to_string(primIdx) + "] vertex count exceeds uint32_t index range.";
                    return false;
                }
                dstPrim.indices.resize(dstPrim.vertices.size());
                for (std::size_t v = 0; v < dstPrim.vertices.size(); ++v) {
                    dstPrim.indices[v] = static_cast<std::uint32_t>(v);
                }
            }

            dstMesh.primitives.push_back(std::move(dstPrim));
        }

        outMeshes.push_back(std::move(dstMesh));
    }

    return true;
}

bool detectNodeCycleIterative(
    const std::vector<AssetNode>& nodes,
    std::string& error
) {
    // 0 = Unvisited, 1 = Visiting (on active path), 2 = Visited
    std::vector<std::uint8_t> state(nodes.size(), 0);
    std::vector<std::pair<std::size_t, std::size_t>> stack;

    for (std::size_t start = 0; start < nodes.size(); ++start) {
        if (state[start] != 0) {
            continue;
        }
        state[start] = 1;
        stack.emplace_back(start, 0);

        while (!stack.empty()) {
            auto& [nodeIdx, childCursor] = stack.back();
            const auto& children = nodes[nodeIdx].children;
            if (childCursor < children.size()) {
                const std::size_t nextChild = children[childCursor++];
                if (state[nextChild] == 1) {
                    error = "Node hierarchy contains a cycle involving node[" +
                            std::to_string(nextChild) + "].";
                    return false;
                }
                if (state[nextChild] == 0) {
                    state[nextChild] = 1;
                    stack.emplace_back(nextChild, 0);
                }
            } else {
                state[nodeIdx] = 2;
                stack.pop_back();
            }
        }
    }
    return true;
}

bool extractNodesAndScene(
    const fastgltf::Asset& gltf,
    std::vector<AssetNode>& outNodes,
    std::vector<std::size_t>& outRootNodes,
    std::string& error
) {
    outNodes.clear();
    outRootNodes.clear();
    outNodes.resize(gltf.nodes.size());

    for (std::size_t i = 0; i < gltf.nodes.size(); ++i) {
        const auto& src = gltf.nodes[i];
        auto& dst = outNodes[i];
        dst.name = src.name;
        dst.collider_kind = classifyColliderNodeName(dst.name);

        if (src.meshIndex.has_value()) {
            if (*src.meshIndex >= gltf.meshes.size()) {
                error = "Node[" + std::to_string(i) + "] references out-of-range meshIndex.";
                return false;
            }
            dst.mesh_index = *src.meshIndex;
        }

        if (const auto* trs = std::get_if<fastgltf::TRS>(&src.transform)) {
            TrsTransform t;
            t.translation = {
                static_cast<float>(trs->translation[0]),
                static_cast<float>(trs->translation[1]),
                static_cast<float>(trs->translation[2])
            };
            t.rotation = {
                static_cast<float>(trs->rotation[0]),
                static_cast<float>(trs->rotation[1]),
                static_cast<float>(trs->rotation[2]),
                static_cast<float>(trs->rotation[3])
            };
            t.scale = {
                static_cast<float>(trs->scale[0]),
                static_cast<float>(trs->scale[1]),
                static_cast<float>(trs->scale[2])
            };
            dst.transform = t;
        } else if (const auto* mat = std::get_if<fastgltf::math::fmat4x4>(&src.transform)) {
            MatrixTransform m;
            for (std::size_t col = 0; col < 4; ++col) {
                for (std::size_t row = 0; row < 4; ++row) {
                    m.matrix[col * 4 + row] = (*mat)[col][row];
                }
            }
            dst.transform = m;
        }

        dst.children = src.children;
        for (std::size_t childIdx : src.children) {
            if (childIdx >= gltf.nodes.size()) {
                error = "Node[" + std::to_string(i) + "] references out-of-range child node.";
                return false;
            }
            if (childIdx == i || outNodes[childIdx].parent.has_value()) {
                error = "Node hierarchy contains invalid self-reference or multiple parents.";
                return false;
            }
            outNodes[childIdx].parent = i;
        }
    }

    if (!detectNodeCycleIterative(outNodes, error)) {
        return false;
    }

    auto collectSceneRoots = [&](const fastgltf::Scene& scene, const char* label) -> bool {
        for (std::size_t rootIdx : scene.nodeIndices) {
            if (rootIdx >= outNodes.size()) {
                error = std::string(label) + " references out-of-range root node.";
                return false;
            }
            if (outNodes[rootIdx].parent.has_value()) {
                error = std::string(label) + " root node[" + std::to_string(rootIdx) +
                        "] cannot also be a child of another node.";
                return false;
            }
            outRootNodes.push_back(rootIdx);
        }
        return true;
    };

    if (gltf.defaultScene.has_value()) {
        if (*gltf.defaultScene >= gltf.scenes.size()) {
            error = "glTF defaultScene index is out of range.";
            return false;
        }
        if (!collectSceneRoots(gltf.scenes[*gltf.defaultScene], "Selected scene")) {
            return false;
        }
    } else if (!gltf.scenes.empty()) {
        if (!collectSceneRoots(gltf.scenes[0], "Default fallback scene[0]")) {
            return false;
        }
    } else {
        for (std::size_t i = 0; i < outNodes.size(); ++i) {
            if (!outNodes[i].parent.has_value()) {
                outRootNodes.push_back(i);
            }
        }
    }

    return true;
}

std::optional<Asset> parseAndBuildAsset(
    fastgltf::GltfDataBuffer& dataBuffer,
    const std::filesystem::path& baseDirectory,
    const std::string& sourcePath,
    std::string& error
) {
    fastgltf::Parser parser;
    auto parsed = parser.loadGltf(dataBuffer, baseDirectory, fastgltf::Options::None);
    if (parsed.error() != fastgltf::Error::None) {
        error = "fastgltf failed to parse '" +
                (sourcePath.empty() ? std::string("<memory>") : sourcePath) +
                "': " + std::string(fastgltf::getErrorMessage(parsed.error()));
        return std::nullopt;
    }

    fastgltf::Asset& gltf = parsed.get();
    if (!resolveExternalBuffers(gltf, baseDirectory, error)) {
        return std::nullopt;
    }

    Asset asset;
    asset.source_path = sourcePath;

    if (!extractImages(gltf, baseDirectory, asset.images, error) ||
        !extractTextures(gltf, asset.textures, error) ||
        !extractMaterials(gltf, asset.materials, error) ||
        !extractMeshes(gltf, asset.meshes, error) ||
        !extractNodesAndScene(gltf, asset.nodes, asset.root_nodes, error)) {
        return std::nullopt;
    }

    error.clear();
    return asset;
}

} // namespace

bool canRepresentVertexCountAsUint32Indices(std::size_t vertexCount) noexcept {
    if (vertexCount == 0) {
        return true;
    }
    return (vertexCount - 1) <= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
}

bool validateFileReadRange(
    std::uintmax_t fileSize,
    std::size_t byteOffset,
    std::size_t& outReadSize,
    std::string& error
) {
    outReadSize = 0;
    if (fileSize > static_cast<std::uintmax_t>(std::numeric_limits<std::streamoff>::max())) {
        error = "File size exceeds std::streamoff limit.";
        return false;
    }
    if (static_cast<std::uintmax_t>(byteOffset) >
        static_cast<std::uintmax_t>(std::numeric_limits<std::streamoff>::max())) {
        error = "Byte offset exceeds std::streamoff limit.";
        return false;
    }
    if (static_cast<std::uintmax_t>(byteOffset) > fileSize) {
        error = "Byte offset exceeds file size.";
        return false;
    }

    const std::uintmax_t remaining = fileSize - static_cast<std::uintmax_t>(byteOffset);
    if (remaining > static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max()) ||
        remaining > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()) ||
        remaining > static_cast<std::uintmax_t>(std::vector<std::uint8_t>{}.max_size())) {
        error = "File read size exceeds representable memory or stream limits.";
        return false;
    }

    outReadSize = static_cast<std::size_t>(remaining);
    return true;
}

std::optional<Asset> loadAssetFromFile(
    const std::filesystem::path& path,
    std::string& error
) {
    try {
        if (path.empty()) {
            error = "Cannot load asset from an empty file path.";
            return std::nullopt;
        }

        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) {
            error = "Asset file does not exist: '" + path.string() + "'.";
            return std::nullopt;
        }
        if (!std::filesystem::is_regular_file(path, ec) || ec) {
            error = "Asset path is not a regular file: '" + path.string() + "'.";
            return std::nullopt;
        }

        auto dataResult = fastgltf::GltfDataBuffer::FromPath(path);
        if (dataResult.error() != fastgltf::Error::None) {
            error = "Failed to read asset file '" + path.string() + "': " +
                    std::string(fastgltf::getErrorMessage(dataResult.error()));
            return std::nullopt;
        }

        const std::filesystem::path baseDir = path.has_parent_path()
            ? path.parent_path()
            : std::filesystem::path(".");

        return parseAndBuildAsset(dataResult.get(), baseDir, path.string(), error);
    } catch (const std::exception& ex) {
        error = std::string("Asset loading failed: ") + ex.what();
        return std::nullopt;
    }
}

std::optional<Asset> loadAssetFromMemory(
    std::span<const std::uint8_t> bytes,
    std::string& error,
    const std::filesystem::path& baseDirectory
) {
    try {
        if (bytes.empty()) {
            error = "Cannot load asset from an empty byte buffer.";
            return std::nullopt;
        }

        auto dataResult = fastgltf::GltfDataBuffer::FromBytes(
            reinterpret_cast<const std::byte*>(bytes.data()),
            bytes.size()
        );
        if (dataResult.error() != fastgltf::Error::None) {
            error = std::string("Failed to wrap in-memory asset bytes: ") +
                    std::string(fastgltf::getErrorMessage(dataResult.error()));
            return std::nullopt;
        }

        return parseAndBuildAsset(dataResult.get(), baseDirectory, {}, error);
    } catch (const std::exception& ex) {
        error = std::string("Asset loading failed: ") + ex.what();
        return std::nullopt;
    }
}

namespace {

bool startsWithCaseInsensitive(std::string_view str, std::string_view prefix) noexcept {
    if (str.size() < prefix.size()) {
        return false;
    }
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(str[i]);
        const unsigned char b = static_cast<unsigned char>(prefix[i]);
        const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a - 'A' + 'a') : static_cast<char>(a);
        const char lb = (b >= 'A' && b <= 'Z') ? static_cast<char>(b - 'A' + 'a') : static_cast<char>(b);
        if (la != lb) {
            return false;
        }
    }
    return true;
}

std::array<float, 16> mulColumnMajorMat4(
    const std::array<float, 16>& a,
    const std::array<float, 16>& b
) noexcept {
    std::array<float, 16> out{};
    for (std::size_t col = 0; col < 4; ++col) {
        for (std::size_t row = 0; row < 4; ++row) {
            out[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    return out;
}

std::array<float, 3> transformPointMat4(
    const std::array<float, 16>& m,
    const float p[3]
) noexcept {
    return {
        m[0] * p[0] + m[4] * p[1] + m[8]  * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9]  * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]
    };
}

void collectCollidersRecursive(
    const Asset& asset,
    std::size_t nodeIdx,
    const std::array<float, 16>& parentWorld,
    std::vector<AssetColliderPart>& outParts
) {
    if (nodeIdx >= asset.nodes.size()) {
        return;
    }
    const auto& node = asset.nodes[nodeIdx];
    const auto worldMat = mulColumnMajorMat4(parentWorld, toLocalMatrix(node.transform));

    if (node.isCollisionOnly() &&
        node.mesh_index.has_value() &&
        *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        AssetColliderPart part;
        part.node_name = node.name;
        part.kind = node.collider_kind;

        for (const auto& prim : mesh.primitives) {
            if (prim.topology != PrimitiveTopology::Triangles ||
                prim.vertices.empty() || prim.indices.empty()) {
                continue;
            }
            const std::uint32_t baseVertex = static_cast<std::uint32_t>(part.vertices.size());
            part.vertices.reserve(part.vertices.size() + prim.vertices.size());
            for (const auto& v : prim.vertices) {
                const auto wp = transformPointMat4(worldMat, v.position);
                if (!part.bounds.valid) {
                    part.bounds.valid = true;
                    part.bounds.min[0] = part.bounds.max[0] = wp[0];
                    part.bounds.min[1] = part.bounds.max[1] = wp[1];
                    part.bounds.min[2] = part.bounds.max[2] = wp[2];
                } else {
                    for (int k = 0; k < 3; ++k) {
                        part.bounds.min[k] = std::min(part.bounds.min[k], wp[static_cast<std::size_t>(k)]);
                        part.bounds.max[k] = std::max(part.bounds.max[k], wp[static_cast<std::size_t>(k)]);
                    }
                }
                part.vertices.push_back(wp);
            }
            part.indices.reserve(part.indices.size() + prim.indices.size());
            for (std::uint32_t idx : prim.indices) {
                part.indices.push_back(baseVertex + idx);
            }
        }

        if (!part.vertices.empty()) {
            outParts.push_back(std::move(part));
        }
    }

    for (std::size_t childIdx : node.children) {
        collectCollidersRecursive(asset, childIdx, worldMat, outParts);
    }
}

} // namespace

ColliderShapeKind classifyColliderNodeName(std::string_view name) noexcept {
    if (startsWithCaseInsensitive(name, "COL_CONVEX_")) {
        return ColliderShapeKind::ConvexHull;
    }
    if (startsWithCaseInsensitive(name, "COL_CAPSULE_")) {
        return ColliderShapeKind::Capsule;
    }
    if (startsWithCaseInsensitive(name, "COL_BOX_")) {
        return ColliderShapeKind::Box;
    }
    if (startsWithCaseInsensitive(name, "COL_MESH_")) {
        return ColliderShapeKind::Mesh;
    }
    if (startsWithCaseInsensitive(name, "COL_")) {
        return ColliderShapeKind::ConvexHull;
    }
    return ColliderShapeKind::None;
}

std::vector<AssetColliderPart> extractAssetColliders(const Asset& asset) {
    static constexpr std::array<float, 16> kIdentity{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    std::vector<AssetColliderPart> parts;
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            collectCollidersRecursive(asset, rootIdx, kIdentity, parts);
        }
    } else if (!asset.nodes.empty()) {
        collectCollidersRecursive(asset, 0, kIdentity, parts);
    }
    return parts;
}

} // namespace offroad::assets
