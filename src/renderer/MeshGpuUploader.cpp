#include "renderer/MeshGpuUploader.hpp"

#include "renderer/MaterialTextureManager.hpp"
#include "renderer/StaticMeshMath.hpp"
#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDevice.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>

namespace offroad::renderer {
namespace {

[[noreturn]] void terminateFatalInFlight(const std::string& message) {
    std::cerr << "Fatal Vulkan in-flight synchronization failure: " << message << '\n' << std::flush;
    std::cout << std::flush;
    std::_Exit(EXIT_FAILURE);
}

void collectAssetPrimitivesRecursive(
    const offroad::assets::Asset& asset,
    std::size_t nodeIndex,
    const std::array<float, 16>& parentModel,
    std::vector<PendingMeshUpload>& outPending
) {
    if (nodeIndex >= asset.nodes.size()) {
        return;
    }
    const auto& node = asset.nodes[nodeIndex];
    if (node.isCollisionOnly() || isSocketNodeName(node.name)) {
        return;
    }
    const auto worldModel = mulMat4(
        parentModel,
        offroad::assets::toLocalMatrix(node.transform)
    );

    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        for (const auto& primitive : mesh.primitives) {
            if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
                primitive.vertices.empty() || primitive.indices.empty()) {
                continue;
            }
            PendingMeshUpload item;
            item.vertices = primitive.vertices;
            item.indices = primitive.indices;
            item.model_matrix = worldModel;
            if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                const auto& mat = asset.materials[*primitive.material_index];
                std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), item.base_color.begin());
                item.double_sided = mat.double_sided;
                item.light_role = classifyVehicleLightMaterial(mat.name);
            }
            outPending.push_back(item);
        }
    }

    for (std::size_t childIdx : node.children) {
        collectAssetPrimitivesRecursive(asset, childIdx, worldModel, outPending);
    }
}

bool uploadVehicleNodeRecursive(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    const NodeWorldMatrixFn& nodeWorldMatrixFn,
    std::size_t nodeIndex,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool hostVisibleDirect,
    bool allowReadback
) {
    if (nodeIndex >= asset.nodes.size()) {
        return true;
    }
    const auto& node = asset.nodes[nodeIndex];
    if (node.isCollisionOnly() || isSocketNodeName(node.name)) {
        return true;
    }
    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        const std::uint32_t wheelAxisMode = deriveWheelAxisMode(node);
        for (const auto& primitive : mesh.primitives) {
            const std::size_t beforeCount = outPrimitives.size();
            VehicleLightRole matRole = VehicleLightRole::None;
            if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                matRole = classifyVehicleLightMaterial(asset.materials[*primitive.material_index].name);
            }
            const std::uint32_t axisMode =
                (matRole == VehicleLightRole::TireRubber || matRole == VehicleLightRole::ChromeRim)
                ? wheelAxisMode : 0u;
            if (!uploadPrimitive(
                    device,
                    commandPool,
                    asset,
                    primitive,
                    nodeWorldMatrixFn(nodeIndex),
                    outPrimitives,
                    error,
                    nodeIndex,
                    hostVisibleDirect,
                    allowReadback)) {
                return false;
            }
            if (axisMode != 0u && !outPrimitives.empty()) {
                outPrimitives.back().wheel_axis_mode = axisMode;
            }
            outUploadedCount += (outPrimitives.size() - beforeCount);
        }
    }
    for (std::size_t childIdx : node.children) {
        if (!uploadVehicleNodeRecursive(
                device, commandPool, asset, nodeWorldMatrixFn, childIdx,
                outPrimitives, outUploadedCount, error, hostVisibleDirect, allowReadback)) {
            return false;
        }
    }
    return true;
}

void collectVehiclePrimitivesRecursive(
    const offroad::assets::Asset& asset,
    const NodeWorldMatrixFn& nodeWorldMatrixFn,
    std::size_t nodeIndex,
    std::vector<PendingVehiclePrimitive>& outPending,
    const MaterialTextureManager* materialManager
) {
    if (nodeIndex >= asset.nodes.size()) {
        return;
    }
    const auto& node = asset.nodes[nodeIndex];
    if (node.isCollisionOnly() || isSocketNodeName(node.name)) {
        return;
    }
    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        const std::uint32_t wheelAxisMode = deriveWheelAxisMode(node);
        for (const auto& primitive : mesh.primitives) {
            if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
                primitive.vertices.empty() || primitive.indices.empty()) {
                continue;
            }
            PendingVehiclePrimitive item;
            item.primitive = &primitive;
            item.model_matrix = nodeWorldMatrixFn(nodeIndex);
            item.node_index = nodeIndex;
            if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                const std::size_t matIdx = *primitive.material_index;
                const auto& mat = asset.materials[matIdx];
                std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), item.base_color.begin());
                item.double_sided = mat.double_sided;
                item.light_role = classifyVehicleLightMaterial(mat.name);
                if (materialManager != nullptr && matIdx < materialManager->vehicleMaterialSets().size()) {
                    item.material_descriptor_set = materialManager->vehicleMaterialSets()[matIdx];
                    item.pbr_flags = materialManager->vehicleMaterialFlags()[matIdx];
                }
            }
            if (item.light_role == VehicleLightRole::TireRubber || item.light_role == VehicleLightRole::ChromeRim) {
                item.wheel_axis_mode = wheelAxisMode;
            }
            outPending.push_back(item);
        }
    }
    for (std::size_t childIdx : node.children) {
        collectVehiclePrimitivesRecursive(asset, nodeWorldMatrixFn, childIdx, outPending, materialManager);
    }
}

bool uploadVehicleBatchedToGpu(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    const NodeWorldMatrixFn& nodeWorldMatrixFn,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool allowReadback,
    const MaterialTextureManager* materialManager
) {
    outUploadedCount = 0;
    std::vector<PendingVehiclePrimitive> pending;
    collectVehiclePrimitives(asset, nodeWorldMatrixFn, pending, materialManager);
    if (pending.empty()) {
        error = "Vehicle asset contains no renderable triangle primitives.";
        return false;
    }

    const VkBufferUsageFlags extraUsage = allowReadback
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
        : 0u;
    std::vector<BatchedBufferUploadRequest> requests;
    requests.reserve(pending.size() * 2);
    for (const auto& item : pending) {
        const auto vBytes = std::as_bytes(std::span<const offroad::assets::AssetVertex>(item.primitive->vertices));
        const auto iBytes = std::as_bytes(std::span<const std::uint32_t>(item.primitive->indices));
        requests.push_back(BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(vBytes.data()), vBytes.size())
        });
        requests.push_back(BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(iBytes.data()), iBytes.size())
        });
    }

    auto batchResult = VulkanBuffer::createBatchedDeviceLocalWithData(
        device,
        commandPool,
        requests
    );
    if (batchResult.status == BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(batchResult.error);
    }
    if (batchResult.status != BufferUploadStatus::Succeeded ||
        batchResult.buffers.size() != requests.size()) {
        error = "Batched vehicle buffer upload failed: " + batchResult.error;
        return false;
    }

    for (std::size_t i = 0; i < pending.size(); ++i) {
        const auto& item = pending[i];
        const auto vBytes = std::as_bytes(std::span<const offroad::assets::AssetVertex>(item.primitive->vertices));
        const auto iBytes = std::as_bytes(std::span<const std::uint32_t>(item.primitive->indices));
        outPrimitives.push_back(UploadedPrimitive{
            std::move(batchResult.buffers[i * 2]),
            std::move(batchResult.buffers[i * 2 + 1]),
            static_cast<std::uint32_t>(item.primitive->indices.size()),
            item.base_color,
            item.model_matrix,
            item.node_index,
            item.double_sided,
            false,
            true,
            fnv1a64(vBytes),
            fnv1a64(iBytes),
            false,
            item.light_role,
            item.wheel_axis_mode,
            item.material_descriptor_set,
            item.pbr_flags
        });
    }
    outUploadedCount = pending.size();
    return true;
}

} // namespace

VehicleLightRole classifyVehicleLightMaterial(std::string_view materialName) noexcept {
    if (materialName == "Mat_Headlights") {
        return VehicleLightRole::Headlight;
    }
    if (materialName == "Mat_Body_Olive") {
        return VehicleLightRole::BodyPaint;
    }
    if (materialName == "Mat_Glass_Dark") {
        return VehicleLightRole::Glass;
    }
    if (materialName == "Mat_Wheel_Rim") {
        return VehicleLightRole::ChromeRim;
    }
    if (materialName == "Mat_Tire_Rubber") {
        return VehicleLightRole::TireRubber;
    }
    if (materialName == "Mat_TailLights") {
        return VehicleLightRole::BrakeTail;
    }
    if (materialName == "Mat_Reverse_Light") {
        return VehicleLightRole::Reverse;
    }
    if (materialName == "Mat_Amber_Lights") {
        return VehicleLightRole::AmberTurn;
    }
    return VehicleLightRole::None;
}

bool isSocketNodeName(std::string_view name) noexcept {
    constexpr std::string_view kPrefix = "SOCKET_";
    if (name.size() < kPrefix.size()) {
        return false;
    }
    for (std::size_t i = 0; i < kPrefix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(name[i]);
        const char la = (a >= 'a' && a <= 'z') ? static_cast<char>(a - 'a' + 'A') : static_cast<char>(a);
        if (la != kPrefix[i]) {
            return false;
        }
    }
    return true;
}

std::uint32_t deriveWheelAxisMode(const offroad::assets::AssetNode& node) noexcept {
    const auto localMat = offroad::assets::toLocalMatrix(node.transform);
    if (std::abs(localMat[12]) > 0.1f) {
        return (localMat[12] < 0.0f) ? 1u : 0u;
    }
    return 2u;
}

std::uint64_t fnv1a64(std::span<const std::byte> bytes) noexcept {
    std::uint64_t hash = 14695981039346656037ull;
    for (std::byte b : bytes) {
        hash ^= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(b));
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string formatMemoryPropertyFlags(VkMemoryPropertyFlags flags) {
    std::string out;
    auto append = [&out](const char* name) {
        if (!out.empty()) {
            out += '|';
        }
        out += name;
    };
    if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) append("DEVICE_LOCAL");
    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) append("HOST_VISIBLE");
    if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) append("HOST_COHERENT");
    if (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) append("HOST_CACHED");
    if (flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) append("LAZILY_ALLOCATED");
    if (out.empty()) {
        out = "NONE";
    }
    return out;
}

bool uploadIndexedMeshToGpu(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    std::span<const offroad::assets::AssetVertex> vertices,
    std::span<const std::uint32_t> indices,
    const std::array<float, 4>& baseColor,
    const std::array<float, 16>& modelMatrix,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    std::optional<std::size_t> vehicleNodeIndex,
    bool doubleSided,
    bool hostVisibleDirect,
    bool allowReadback,
    VehicleLightRole lightRole,
    std::uint32_t wheelAxisMode
) {
    if (vertices.empty() || indices.empty()) {
        return true;
    }

    const VkBufferUsageFlags extraUsage = allowReadback
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
        : 0u;
    const auto vertexBytes = std::as_bytes(vertices);
    const auto vertexSpan = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(vertexBytes.data()),
        vertexBytes.size()
    );
    auto vertexUpload = hostVisibleDirect
        ? VulkanBuffer::createHostVisibleWithData(
              device,
              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
              vertexSpan
          )
        : VulkanBuffer::createDeviceLocalWithData(
              device,
              commandPool,
              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
              vertexSpan
          );
    if (vertexUpload.status == BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(vertexUpload.error);
    }
    if (vertexUpload.status != BufferUploadStatus::Succeeded || !vertexUpload.buffer) {
        error = "Vertex buffer upload failed: " + vertexUpload.error;
        return false;
    }

    const auto indexBytes = std::as_bytes(indices);
    const auto indexSpan = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(indexBytes.data()),
        indexBytes.size()
    );
    auto indexUpload = hostVisibleDirect
        ? VulkanBuffer::createHostVisibleWithData(
              device,
              VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
              indexSpan
          )
        : VulkanBuffer::createDeviceLocalWithData(
              device,
              commandPool,
              VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
              indexSpan
          );
    if (indexUpload.status == BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(indexUpload.error);
    }
    if (indexUpload.status != BufferUploadStatus::Succeeded || !indexUpload.buffer) {
        error = "Index buffer upload failed: " + indexUpload.error;
        return false;
    }

    outPrimitives.push_back(UploadedPrimitive{
        std::move(*vertexUpload.buffer),
        std::move(*indexUpload.buffer),
        static_cast<std::uint32_t>(indices.size()),
        baseColor,
        modelMatrix,
        vehicleNodeIndex,
        doubleSided,
        hostVisibleDirect,
        false,
        fnv1a64(vertexBytes),
        fnv1a64(indexBytes),
        false,
        lightRole,
        wheelAxisMode
    });
    return true;
}

bool uploadPrimitive(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    const offroad::assets::AssetPrimitive& primitive,
    const std::array<float, 16>& modelMatrix,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    std::optional<std::size_t> vehicleNodeIndex,
    bool hostVisibleDirect,
    bool allowReadback
) {
    if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
        primitive.vertices.empty() || primitive.indices.empty()) {
        return true;
    }

    std::array<float, 4> baseColor{1.0f, 1.0f, 1.0f, 1.0f};
    bool doubleSided = false;
    VehicleLightRole lightRole = VehicleLightRole::None;
    if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
        const auto& mat = asset.materials[*primitive.material_index];
        std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), baseColor.begin());
        doubleSided = mat.double_sided;
        lightRole = classifyVehicleLightMaterial(mat.name);
    }

    return uploadIndexedMeshToGpu(
        device,
        commandPool,
        primitive.vertices,
        primitive.indices,
        baseColor,
        modelMatrix,
        outPrimitives,
        error,
        vehicleNodeIndex,
        doubleSided,
        hostVisibleDirect,
        allowReadback,
        lightRole
    );
}

bool uploadPendingMeshesBatched(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    std::span<const PendingMeshUpload> pending,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback
) {
    if (pending.empty()) {
        return true;
    }

    const VkBufferUsageFlags extraUsage = allowReadback
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
        : 0u;
    std::vector<BatchedBufferUploadRequest> requests;
    requests.reserve(pending.size() * 2);
    for (const auto& item : pending) {
        if (item.vertices.empty() || item.indices.empty()) {
            continue;
        }
        const auto vBytes = std::as_bytes(item.vertices);
        const auto iBytes = std::as_bytes(item.indices);
        requests.push_back(BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(vBytes.data()), vBytes.size())
        });
        requests.push_back(BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(iBytes.data()), iBytes.size())
        });
    }

    if (requests.empty()) {
        return true;
    }

    auto batchResult = VulkanBuffer::createBatchedDeviceLocalWithData(
        device,
        commandPool,
        requests
    );
    if (batchResult.status == BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(batchResult.error);
    }
    if (batchResult.status != BufferUploadStatus::Succeeded ||
        batchResult.buffers.size() != requests.size()) {
        error = "Batched static mesh buffer upload failed: " + batchResult.error;
        return false;
    }

    std::size_t bufPairIndex = 0;
    for (const auto& item : pending) {
        if (item.vertices.empty() || item.indices.empty()) {
            continue;
        }
        const auto vBytes = std::as_bytes(item.vertices);
        const auto iBytes = std::as_bytes(item.indices);
        outPrimitives.push_back(UploadedPrimitive{
            std::move(batchResult.buffers[bufPairIndex * 2]),
            std::move(batchResult.buffers[bufPairIndex * 2 + 1]),
            static_cast<std::uint32_t>(item.indices.size()),
            item.base_color,
            item.model_matrix,
            item.vehicle_node_index,
            item.double_sided,
            false,
            true,
            fnv1a64(vBytes),
            fnv1a64(iBytes),
            false,
            item.light_role,
            item.wheel_axis_mode
        });
        ++bufPairIndex;
    }
    return true;
}

bool uploadAssetToGpu(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback
) {
    const std::array<float, 16> identity{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    std::vector<PendingMeshUpload> pending;
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            collectAssetPrimitivesRecursive(asset, rootIdx, identity, pending);
        }
    } else if (!asset.nodes.empty()) {
        collectAssetPrimitivesRecursive(asset, 0, identity, pending);
    } else {
        for (const auto& mesh : asset.meshes) {
            for (const auto& primitive : mesh.primitives) {
                if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
                    primitive.vertices.empty() || primitive.indices.empty()) {
                    continue;
                }
                PendingMeshUpload item;
                item.vertices = primitive.vertices;
                item.indices = primitive.indices;
                item.model_matrix = identity;
                if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                    const auto& mat = asset.materials[*primitive.material_index];
                    std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), item.base_color.begin());
                    item.double_sided = mat.double_sided;
                }
                pending.push_back(item);
            }
        }
    }

    if (pending.empty()) {
        error = "Asset contains no renderable triangle primitives.";
        return false;
    }
    return uploadPendingMeshesBatched(device, commandPool, pending, outPrimitives, error, allowReadback);
}

void collectVehiclePrimitives(
    const offroad::assets::Asset& asset,
    const NodeWorldMatrixFn& nodeWorldMatrixFn,
    std::vector<PendingVehiclePrimitive>& outPending,
    const MaterialTextureManager* materialManager
) {
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            collectVehiclePrimitivesRecursive(asset, nodeWorldMatrixFn, rootIdx, outPending, materialManager);
        }
    } else if (!asset.nodes.empty()) {
        collectVehiclePrimitivesRecursive(asset, nodeWorldMatrixFn, 0, outPending, materialManager);
    }
}

bool uploadVehicleToGpu(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    const NodeWorldMatrixFn& nodeWorldMatrixFn,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool hostVisibleDirect,
    bool allowReadback,
    const MaterialTextureManager* materialManager
) {
    if (!hostVisibleDirect) {
        return uploadVehicleBatchedToGpu(
            device,
            commandPool,
            asset,
            nodeWorldMatrixFn,
            outPrimitives,
            outUploadedCount,
            error,
            allowReadback,
            materialManager
        );
    }

    outUploadedCount = 0;
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            if (!uploadVehicleNodeRecursive(
                    device, commandPool, asset, nodeWorldMatrixFn, rootIdx,
                    outPrimitives, outUploadedCount, error, true, allowReadback)) {
                return false;
            }
        }
    } else if (!asset.nodes.empty()) {
        if (!uploadVehicleNodeRecursive(
                device, commandPool, asset, nodeWorldMatrixFn, 0,
                outPrimitives, outUploadedCount, error, true, allowReadback)) {
            return false;
        }
    }
    if (outUploadedCount == 0) {
        error = "Vehicle asset contains no renderable triangle primitives.";
        return false;
    }
    return true;
}

bool verifyBufferReadback(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const char* label,
    const VulkanBuffer& gpuBuffer,
    std::span<const std::byte> expectedBytes
) {
    auto readback = VulkanBuffer::readbackBufferData(device, commandPool, gpuBuffer);
    if (readback.status != BufferUploadStatus::Succeeded) {
        std::cout << "  [READBACK ERROR] " << label << ": " << readback.error << '\n';
        return false;
    }
    const std::uint64_t expectedHash = fnv1a64(expectedBytes);
    const std::uint64_t actualHash = fnv1a64(std::as_bytes(std::span<const std::uint8_t>(readback.data)));
    if (readback.data.size() != expectedBytes.size()) {
        std::cout << "  [MISMATCH] " << label << " size expected=" << expectedBytes.size()
                  << " actual=" << readback.data.size() << '\n';
        return false;
    }
    for (std::size_t i = 0; i < expectedBytes.size(); ++i) {
        const auto expByte = std::to_integer<std::uint8_t>(expectedBytes[i]);
        if (readback.data[i] != expByte) {
            std::cout << "  [MISMATCH] " << label << " bytes=" << expectedBytes.size()
                      << " first_diff_offset=" << i
                      << " expected=0x" << std::hex << static_cast<unsigned>(expByte)
                      << " actual=0x" << static_cast<unsigned>(readback.data[i])
                      << " expected_hash=0x" << expectedHash
                      << " actual_hash=0x" << actualHash << std::dec << '\n';
            return false;
        }
    }
    std::cout << "  [MATCH] " << label << " bytes=" << expectedBytes.size()
              << " hash=0x" << std::hex << actualHash << std::dec
              << " mem=[" << formatMemoryPropertyFlags(gpuBuffer.memoryProperties()) << "]\n";
    return true;
}

} // namespace offroad::renderer
