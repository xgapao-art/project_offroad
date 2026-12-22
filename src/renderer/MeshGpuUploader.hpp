#pragma once

#include "assets/AssetModel.hpp"
#include "renderer/VulkanBuffer.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace offroad::renderer {

class MaterialTextureManager;
class VulkanCommandPool;
class VulkanDevice;

enum class VehicleLightRole {
    None,
    BodyPaint,
    Glass,
    ChromeRim,
    TireRubber,
    BrakeTail,
    Reverse,
    AmberTurn,
    Headlight
};

[[nodiscard]] VehicleLightRole classifyVehicleLightMaterial(std::string_view materialName) noexcept;
[[nodiscard]] bool isSocketNodeName(std::string_view name) noexcept;
[[nodiscard]] std::uint32_t deriveWheelAxisMode(const offroad::assets::AssetNode& node) noexcept;
[[nodiscard]] std::uint64_t fnv1a64(std::span<const std::byte> bytes) noexcept;
[[nodiscard]] std::string formatMemoryPropertyFlags(VkMemoryPropertyFlags flags);

struct UploadedPrimitive {
    VulkanBuffer vertex_buffer;
    VulkanBuffer index_buffer;
    std::uint32_t index_count = 0;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::optional<std::size_t> vehicle_node_index;
    bool double_sided = false;
    bool host_visible_direct = false;
    bool batched_device_local = false;
    std::uint64_t vertex_hash = 0;
    std::uint64_t index_hash = 0;
    bool is_terrain = false;
    VehicleLightRole light_role = VehicleLightRole::None;
    std::uint32_t wheel_axis_mode = 0;
    VkDescriptorSet material_descriptor_set = VK_NULL_HANDLE;
    std::uint32_t pbr_flags = 0;
    bool is_tree_template = false;
};

struct PendingMeshUpload {
    std::span<const offroad::assets::AssetVertex> vertices;
    std::span<const std::uint32_t> indices;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::optional<std::size_t> vehicle_node_index;
    bool double_sided = false;
    VehicleLightRole light_role = VehicleLightRole::None;
    std::uint32_t wheel_axis_mode = 0;
};

struct PendingVehiclePrimitive {
    const offroad::assets::AssetPrimitive* primitive = nullptr;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::size_t node_index = 0;
    bool double_sided = false;
    VehicleLightRole light_role = VehicleLightRole::None;
    std::uint32_t wheel_axis_mode = 0;
    VkDescriptorSet material_descriptor_set = VK_NULL_HANDLE;
    std::uint32_t pbr_flags = 0;
};

/// Callback returning the 4x4 column-major world matrix for a vehicle hierarchy node index.
using NodeWorldMatrixFn = std::function<std::array<float, 16>(std::size_t)>;

[[nodiscard]] bool uploadIndexedMeshToGpu(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    std::span<const offroad::assets::AssetVertex> vertices,
    std::span<const std::uint32_t> indices,
    const std::array<float, 4>& baseColor,
    const std::array<float, 16>& modelMatrix,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    std::optional<std::size_t> vehicleNodeIndex = std::nullopt,
    bool doubleSided = false,
    bool hostVisibleDirect = false,
    bool allowReadback = false,
    VehicleLightRole lightRole = VehicleLightRole::None,
    std::uint32_t wheelAxisMode = 0
);

[[nodiscard]] bool uploadPrimitive(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    const offroad::assets::AssetPrimitive& primitive,
    const std::array<float, 16>& modelMatrix,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    std::optional<std::size_t> vehicleNodeIndex = std::nullopt,
    bool hostVisibleDirect = false,
    bool allowReadback = false
);

[[nodiscard]] bool uploadPendingMeshesBatched(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    std::span<const PendingMeshUpload> pending,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback = false
);

[[nodiscard]] bool uploadAssetToGpu(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback = false
);

void collectVehiclePrimitives(
    const offroad::assets::Asset& asset,
    const NodeWorldMatrixFn& nodeWorldMatrixFn,
    std::vector<PendingVehiclePrimitive>& outPending,
    const MaterialTextureManager* materialManager = nullptr
);

[[nodiscard]] bool uploadVehicleToGpu(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    const NodeWorldMatrixFn& nodeWorldMatrixFn,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool hostVisibleDirect,
    bool allowReadback,
    const MaterialTextureManager* materialManager = nullptr
);

[[nodiscard]] bool verifyBufferReadback(
    VulkanDevice& device,
    VulkanCommandPool& commandPool,
    const char* label,
    const VulkanBuffer& gpuBuffer,
    std::span<const std::byte> expectedBytes
);

} // namespace offroad::renderer
