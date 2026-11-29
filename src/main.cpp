#include "assets/AssetModel.hpp"
#include "assets/GlbLoader.hpp"
#include "core/CliOptions.hpp"
#include "core/Config.hpp"
#include "platform/Window.hpp"
#include "renderer/FpsCounter.hpp"
#include "renderer/FreeFlyCamera.hpp"
#include "renderer/StaticMeshMath.hpp"
#include "renderer/VulkanBuffer.hpp"
#include "renderer/VulkanCommandPool.hpp"
#include "renderer/VulkanDepthImage.hpp"
#include "renderer/VulkanDevice.hpp"
#include "renderer/VulkanDevicePlan.hpp"
#include "renderer/VulkanFrameExecutor.hpp"
#include "renderer/VulkanFrameSync.hpp"
#include "renderer/VulkanGpuSelector.hpp"
#include "renderer/VulkanInstance.hpp"
#include "renderer/VulkanMeshPipeline.hpp"
#include "renderer/VulkanOverlayPipeline.hpp"
#include "renderer/VulkanShadowMap.hpp"
#include "renderer/VulkanShadowPipeline.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"
#include "renderer/VulkanQueueSelector.hpp"
#include "renderer/VulkanSurface.hpp"
#include "renderer/VulkanSwapchain.hpp"
#include "renderer/VulkanSwapchainImageViews.hpp"
#include "vehicle/VehicleHierarchy.hpp"
#include "world/TerrainData.hpp"
#include "world/TerrainGenerator.hpp"
#include "world/TerrainMeshBuilder.hpp"

#include <SDL3/SDL.h>

#include <array>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::filesystem::path resolveBaseRelativePath(const std::filesystem::path& relative) {
    if (const char* basePath = SDL_GetBasePath()) {
        return std::filesystem::path(basePath) / relative;
    }
    return relative;
}

std::filesystem::path resolveDefaultConfigPath() {
    return resolveBaseRelativePath(std::filesystem::path("config") / "default_settings.json");
}

std::filesystem::path resolveDefaultAssetPath() {
    return resolveBaseRelativePath(
        std::filesystem::path("assets") / "vegetation" / "tree_conifer_lowpoly.glb"
    );
}

std::filesystem::path resolveDefaultVehicleAssetPath() {
    return resolveBaseRelativePath(
        std::filesystem::path("assets") / "vehicles" / "defender90_prototype01.glb"
    );
}

std::filesystem::path resolveShaderPath(const char* filename) {
    return resolveBaseRelativePath(std::filesystem::path("shaders") / filename);
}

struct UploadedPrimitive {
    offroad::renderer::VulkanBuffer vertex_buffer;
    offroad::renderer::VulkanBuffer index_buffer;
    std::uint32_t index_count = 0;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::optional<std::size_t> vehicle_node_index;
    bool double_sided = false;
    std::uint64_t vertex_hash = 0;
    std::uint64_t index_hash = 0;
};

std::uint64_t fnv1a64(std::span<const std::byte> bytes) noexcept {
    std::uint64_t hash = 14695981039346656037ull;
    for (std::byte b : bytes) {
        hash ^= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(b));
        hash *= 1099511628211ull;
    }
    return hash;
}

[[noreturn]] void terminateFatalInFlight(const std::string& message) {
    std::cerr << "Fatal Vulkan in-flight synchronization failure: " << message << '\n' << std::flush;
    std::cout << std::flush;
    std::_Exit(EXIT_FAILURE);
}

bool uploadIndexedMeshToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    std::span<const offroad::assets::AssetVertex> vertices,
    std::span<const std::uint32_t> indices,
    const std::array<float, 4>& baseColor,
    const std::array<float, 16>& modelMatrix,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    std::optional<std::size_t> vehicleNodeIndex = std::nullopt,
    bool doubleSided = false
) {
    if (vertices.empty() || indices.empty()) {
        return true;
    }

    const auto vertexBytes = std::as_bytes(vertices);
    auto vertexUpload = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
        device,
        commandPool,
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(vertexBytes.data()),
            vertexBytes.size()
        )
    );
    if (vertexUpload.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(vertexUpload.error);
    }
    if (vertexUpload.status != offroad::renderer::BufferUploadStatus::Succeeded || !vertexUpload.buffer) {
        error = "Vertex buffer upload failed: " + vertexUpload.error;
        return false;
    }

    const auto indexBytes = std::as_bytes(indices);
    auto indexUpload = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
        device,
        commandPool,
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(indexBytes.data()),
            indexBytes.size()
        )
    );
    if (indexUpload.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(indexUpload.error);
    }
    if (indexUpload.status != offroad::renderer::BufferUploadStatus::Succeeded || !indexUpload.buffer) {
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
        fnv1a64(vertexBytes),
        fnv1a64(indexBytes)
    });
    return true;
}

bool uploadPrimitive(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    const offroad::assets::AssetPrimitive& primitive,
    const std::array<float, 16>& modelMatrix,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    std::optional<std::size_t> vehicleNodeIndex = std::nullopt
) {
    if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
        primitive.vertices.empty() || primitive.indices.empty()) {
        return true;
    }

    std::array<float, 4> baseColor{1.0f, 1.0f, 1.0f, 1.0f};
    bool doubleSided = false;
    if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
        const auto& mat = asset.materials[*primitive.material_index];
        std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), baseColor.begin());
        doubleSided = mat.double_sided;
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
        doubleSided
    );
}

bool uploadNodeRecursive(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    std::size_t nodeIndex,
    const std::array<float, 16>& parentModel,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error
) {
    if (nodeIndex >= asset.nodes.size()) {
        return true;
    }
    const auto& node = asset.nodes[nodeIndex];
    const auto worldModel = offroad::renderer::mulMat4(
        parentModel,
        offroad::assets::toLocalMatrix(node.transform)
    );

    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        for (const auto& primitive : mesh.primitives) {
            if (!uploadPrimitive(device, commandPool, asset, primitive, worldModel, outPrimitives, error)) {
                return false;
            }
        }
    }

    for (std::size_t childIdx : node.children) {
        if (!uploadNodeRecursive(device, commandPool, asset, childIdx, worldModel, outPrimitives, error)) {
            return false;
        }
    }
    return true;
}

bool uploadAssetToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error
) {
    const std::array<float, 16> identity{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            if (!uploadNodeRecursive(device, commandPool, asset, rootIdx, identity, outPrimitives, error)) {
                return false;
            }
        }
    } else if (!asset.nodes.empty()) {
        if (!uploadNodeRecursive(device, commandPool, asset, 0, identity, outPrimitives, error)) {
            return false;
        }
    } else {
        for (const auto& mesh : asset.meshes) {
            for (const auto& primitive : mesh.primitives) {
                if (!uploadPrimitive(device, commandPool, asset, primitive, identity, outPrimitives, error)) {
                    return false;
                }
            }
        }
    }

    if (outPrimitives.empty()) {
        error = "Asset contains no renderable triangle primitives.";
        return false;
    }
    return true;
}

bool uploadVehicleNodeRecursive(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::size_t nodeIndex,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error
) {
    const auto& asset = vehicle.asset();
    if (nodeIndex >= asset.nodes.size()) {
        return true;
    }
    const auto& node = asset.nodes[nodeIndex];
    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        for (const auto& primitive : mesh.primitives) {
            const std::size_t beforeCount = outPrimitives.size();
            if (!uploadPrimitive(
                    device,
                    commandPool,
                    asset,
                    primitive,
                    vehicle.nodeWorldMatrix(nodeIndex),
                    outPrimitives,
                    error,
                    nodeIndex)) {
                return false;
            }
            outUploadedCount += (outPrimitives.size() - beforeCount);
        }
    }
    for (std::size_t childIdx : node.children) {
        if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, childIdx, outPrimitives, outUploadedCount, error)) {
            return false;
        }
    }
    return true;
}

bool uploadVehicleToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error
) {
    outUploadedCount = 0;
    const auto& asset = vehicle.asset();
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, rootIdx, outPrimitives, outUploadedCount, error)) {
                return false;
            }
        }
    } else if (!asset.nodes.empty()) {
        if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, 0, outPrimitives, outUploadedCount, error)) {
            return false;
        }
    }
    if (outUploadedCount == 0) {
        error = "Vehicle asset contains no renderable triangle primitives.";
        return false;
    }
    return true;
}

std::filesystem::path resolveUserConfigPath(std::string& error) {
    const auto dir = offroad::core::getUserConfigDirectory(&error);
    if (dir.empty()) {
        return {};
    }
    return dir / "settings.json";
}

void printConfig(const offroad::core::AppConfig& config) {
    std::cout << "Project Offroad Configuration:\n"
              << "  schema_version: " << config.schema_version << '\n'
              << "  graphics.gpu_selection: " << offroad::core::toString(config.graphics.gpu_selection) << '\n'
              << "  graphics.preferred_gpu_uuid: "
              << (config.graphics.preferred_gpu_uuid.empty() ? "<none>" : config.graphics.preferred_gpu_uuid) << '\n'
              << "  graphics.vsync: " << (config.graphics.vsync ? "true" : "false") << '\n'
              << "  graphics.validation_layers: " << (config.graphics.validation_layers ? "true" : "false") << '\n'
              << "  display.width: " << config.display.width << '\n'
              << "  display.height: " << config.display.height << '\n'
              << "  display.fullscreen: " << (config.display.fullscreen ? "true" : "false") << '\n'
              << "  display.borderless: " << (config.display.borderless ? "true" : "false") << '\n'
              << "  display.monitor: " << config.display.monitor << '\n'
              << "  performance.max_fps: " << config.performance.max_fps << '\n'
              << "  audio.master_volume: " << config.audio.master_volume << '\n'
              << "  audio.music_volume: " << config.audio.music_volume << '\n'
              << "  audio.effects_volume: " << config.audio.effects_volume << '\n';
}

void printWindowDiagnostics(const offroad::platform::WindowDiagnostics& diag) {
    std::cout << "Window Diagnostics:\n"
              << "  title: " << diag.title << '\n'
              << "  video_driver: " << (diag.video_driver.empty() ? "<unknown>" : diag.video_driver) << '\n'
              << "  mode: " << offroad::platform::toString(diag.mode) << '\n'
              << "  requested_resolution: " << diag.requested_width << "x" << diag.requested_height << '\n'
              << "  actual_size: " << diag.actual_width << "x" << diag.actual_height << '\n'
              << "  pixel_size: " << diag.pixel_width << "x" << diag.pixel_height << '\n'
              << "  requested_monitor: " << diag.requested_monitor << '\n'
              << "  selected_display: " << diag.display_id;
    if (!diag.display_name.empty()) {
        std::cout << " (" << diag.display_name << ")";
    }
    std::cout << '\n';
}

void printVulkanDiagnostics(const offroad::renderer::VulkanInstanceDiagnostics& diag) {
    std::cout << "Vulkan Instance Diagnostics:\n"
              << "  loader_version: " << offroad::renderer::formatVulkanVersion(diag.loader_version) << '\n'
              << "  requested_api_version: " << offroad::renderer::formatVulkanVersion(diag.requested_api_version) << '\n'
              << "  selected_api_version: " << offroad::renderer::formatVulkanVersion(diag.selected_api_version) << '\n'
              << "  validation_requested: " << (diag.validation_requested ? "true" : "false") << '\n'
              << "  validation_enabled: " << (diag.validation_enabled ? "true" : "false") << '\n'
              << "  sync_validation_enabled: " << (diag.sync_validation_enabled ? "true" : "false") << '\n'
              << "  debug_messenger_created: " << (diag.debug_messenger_created ? "true" : "false") << '\n'
              << "  enabled_extensions (" << diag.enabled_extensions.size() << "):";
    for (const auto& ext : diag.enabled_extensions) {
        std::cout << ' ' << ext;
    }
    std::cout << "\n  enabled_layers (" << diag.enabled_layers.size() << "):";
    if (diag.enabled_layers.empty()) {
        std::cout << " <none>";
    } else {
        for (const auto& layer : diag.enabled_layers) {
            std::cout << ' ' << layer;
        }
    }
    std::cout << '\n';
}

void printPhysicalDeviceDiagnostics(const offroad::renderer::VulkanPhysicalDevices& inventory) {
    std::cout << "Vulkan Physical Devices (" << inventory.size() << "):\n";
    if (inventory.empty()) {
        std::cout << "  <none>\n";
        return;
    }

    const auto& devices = inventory.devices();
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& dev = devices[i];
        std::cout << "  [" << i << "] " << dev.device_name
                  << " (" << offroad::renderer::toString(dev.device_type) << ")\n"
                  << "      vendor_id: 0x" << std::hex << std::setw(4) << std::setfill('0')
                  << dev.vendor_id
                  << "  device_id: 0x" << std::setw(4) << std::setfill('0')
                  << dev.device_id << std::dec << '\n'
                  << "      api_version: " << offroad::renderer::formatVulkanVersion(dev.api_version)
                  << "  driver_version: 0x" << std::hex << dev.driver_version << std::dec << '\n'
                  << "      device_uuid: " << dev.device_uuid_str
                  << (dev.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
                  << "      driver_uuid: " << dev.driver_uuid_str << '\n'
                  << "      queue_families (" << dev.queue_families.size() << "):\n";

        for (const auto& qf : dev.queue_families) {
            std::cout << "        [" << qf.index << "] count=" << qf.queue_count
                      << " flags=[" << offroad::renderer::formatQueueFlags(qf.flags) << "]"
                      << " timestamp_bits=" << qf.timestamp_valid_bits
                      << " min_transfer=("
                      << qf.min_image_transfer_granularity.width << ", "
                      << qf.min_image_transfer_granularity.height << ", "
                      << qf.min_image_transfer_granularity.depth << ")\n";
        }
    }
}

void printSurfaceDiagnostics(const std::vector<offroad::renderer::DeviceSurfaceDiagnostics>& surfaceDiags) {
    std::cout << "Vulkan Surface Diagnostics:\n"
              << "  surface_created: true\n\n"
              << "Presentation Support:\n";

    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        for (const auto& qf : dev.queue_families) {
            std::cout << "    queue_family[" << qf.queue_family_index << "]:"
                      << " graphics=" << (qf.supports_graphics ? "true" : "false")
                      << " compute=" << (qf.supports_compute ? "true" : "false")
                      << " transfer=" << (qf.supports_transfer ? "true" : "false")
                      << " present=";
            if (!qf.query_succeeded) {
                std::cout << "error(VkResult " << static_cast<int>(qf.query_result) << ")";
            } else {
                std::cout << (qf.supports_present ? "true" : "false");
            }
            std::cout << '\n';
        }
    }

    std::cout << "\nSurface Capabilities:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            if (dev.any_present_query_failed) {
                std::cout << "    unknown (presentation support query failed)\n";
            } else {
                std::cout << "    not supported (no queue family supports presentation to this surface)\n";
            }
            continue;
        }
        if (!dev.capabilities_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.capabilities_result) << ")\n";
            continue;
        }
        const auto& cap = dev.capabilities;
        std::cout << "    min_image_count: " << cap.minImageCount << '\n'
                  << "    max_image_count: " << offroad::renderer::formatMaxImageCount(cap.maxImageCount) << '\n'
                  << "    current_extent: " << offroad::renderer::formatCurrentExtent(cap.currentExtent) << '\n'
                  << "    min_image_extent: " << offroad::renderer::formatExtent2D(cap.minImageExtent) << '\n'
                  << "    max_image_extent: " << offroad::renderer::formatExtent2D(cap.maxImageExtent) << '\n'
                  << "    current_transform: " << offroad::renderer::formatSurfaceTransform(cap.currentTransform) << '\n'
                  << "    supported_transforms: " << offroad::renderer::formatSurfaceTransforms(cap.supportedTransforms) << '\n'
                  << "    supported_composite_alpha: " << offroad::renderer::formatCompositeAlphaFlags(cap.supportedCompositeAlpha) << '\n'
                  << "    supported_usage_flags: " << offroad::renderer::formatImageUsageFlags(cap.supportedUsageFlags) << '\n';
    }

    std::cout << "\nSurface Formats:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            std::cout << (dev.any_present_query_failed
                              ? "    unknown (presentation support query failed)\n"
                              : "    not supported\n");
            continue;
        }
        if (!dev.formats_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.formats_result) << ")\n";
            continue;
        }
        if (dev.formats.empty()) {
            std::cout << "    <none>\n";
            continue;
        }
        if (dev.formats.size() == 1 && dev.formats[0].format == VK_FORMAT_UNDEFINED) {
            std::cout << "    any format (VK_FORMAT_UNDEFINED), color_space="
                      << offroad::renderer::formatColorSpace(dev.formats[0].colorSpace) << '\n';
            continue;
        }
        for (const auto& fmt : dev.formats) {
            std::cout << "    " << offroad::renderer::formatVkFormat(fmt.format)
                      << " (" << offroad::renderer::formatColorSpace(fmt.colorSpace) << ")\n";
        }
    }

    std::cout << "\nPresent Modes:\n";
    for (const auto& dev : surfaceDiags) {
        std::cout << "  " << dev.device_name << ":\n";
        if (!dev.any_queue_supports_present) {
            std::cout << (dev.any_present_query_failed
                              ? "    unknown (presentation support query failed)\n"
                              : "    not supported\n");
            continue;
        }
        if (!dev.present_modes_queried) {
            std::cout << "    query failed (VkResult " << static_cast<int>(dev.present_modes_result) << ")\n";
            continue;
        }
        if (dev.present_modes.empty()) {
            std::cout << "    <none>\n";
            continue;
        }
        for (VkPresentModeKHR mode : dev.present_modes) {
            std::cout << "    " << offroad::renderer::formatPresentMode(mode) << '\n';
        }
    }
}

void printGpuSelectionDiagnostics(const offroad::renderer::GpuSelectionResult& sel) {
    std::cout << "\nGPU Selection:\n"
              << "  selection_source: " << offroad::renderer::toString(sel.selection_source) << '\n'
              << "  requested_mode: " << offroad::core::toString(sel.requested_mode) << '\n';
    if (!sel.requested_uuid.empty()) {
        std::cout << "  requested_uuid: " << sel.requested_uuid << '\n';
    }
    std::cout << "  fallback_occurred: " << (sel.fallback_occurred ? "true" : "false") << '\n';
    if (sel.fallback_occurred && !sel.fallback_reason.empty()) {
        std::cout << "  fallback_reason: " << sel.fallback_reason << '\n';
    }
    std::cout << "  selected_gpu: " << sel.device_name
              << " (" << offroad::renderer::toString(sel.device_type) << ")\n"
              << "  selected_uuid: " << sel.device_uuid
              << (sel.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
              << "  swapchain_extension: " << (sel.supports_swapchain_extension ? "supported" : "unsupported") << '\n'
              << "  graphics_queue_family: " << sel.graphics_queue_family << '\n'
              << "  present_queue_family: " << sel.present_queue_family << '\n'
              << "  reason: " << sel.selection_reason << '\n';
}

void printLogicalDeviceDiagnostics(const offroad::renderer::VulkanDevice& device) {
    std::cout << "\nVulkan Logical Device:\n"
              << "  device_created: true\n"
              << "  graphics_queue_family: " << device.graphicsQueueFamily()
              << " (valid=" << (device.graphicsQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n"
              << "  present_queue_family: " << device.presentQueueFamily()
              << " (valid=" << (device.presentQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n"
              << "  graphics_and_present_shared: "
              << (device.graphicsAndPresentShared() ? "true" : "false") << '\n';
    if (device.computeQueueFamily().has_value()) {
        std::cout << "  compute_queue_family: " << *device.computeQueueFamily()
                  << " (valid=" << (device.computeQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n";
    }
    if (device.transferQueueFamily().has_value()) {
        std::cout << "  transfer_queue_family: " << *device.transferQueueFamily()
                  << " (valid=" << (device.transferQueue() != VK_NULL_HANDLE ? "true" : "false") << ")\n";
    }
}

void printSwapchainDiagnostics(const offroad::renderer::VulkanSwapchain& swapchain) {
    const auto& s = swapchain.settings();
    std::cout << "\nVulkan Swapchain:\n"
              << "  created: true\n"
              << "  image_count: " << swapchain.images().size() << '\n'
              << "  image_format: " << offroad::renderer::formatVkFormat(s.surface_format.format) << '\n'
              << "  color_space: " << offroad::renderer::formatColorSpace(s.surface_format.colorSpace) << '\n'
              << "  extent: " << offroad::renderer::formatExtent2D(s.extent) << '\n'
              << "  present_mode: " << offroad::renderer::formatPresentMode(s.present_mode) << '\n'
              << "  image_usage: " << offroad::renderer::formatImageUsageFlags(s.image_usage) << '\n'
              << "  sharing_mode: " << offroad::renderer::formatSharingMode(s.sharing_mode) << '\n'
              << "  graphics_queue_family: " << s.graphics_queue_family << '\n'
              << "  present_queue_family: " << s.present_queue_family << '\n'
              << "  composite_alpha: " << offroad::renderer::formatCompositeAlphaFlags(s.composite_alpha) << '\n';
}

void printSwapchainImageViewsDiagnostics(const offroad::renderer::VulkanSwapchainImageViews& imageViews) {
    std::cout << "\nVulkan Swapchain Image Views:\n"
              << "  created: true\n"
              << "  count: " << imageViews.count() << '\n'
              << "  format: " << offroad::renderer::formatVkFormat(imageViews.format()) << '\n';
}

void printFrameSyncDiagnostics(const offroad::renderer::VulkanFrameSync& frameSync) {
    std::cout << "\nVulkan Frame Sync:\n"
              << "  created: true\n"
              << "  frames_in_flight: " << frameSync.framesInFlight() << '\n'
              << "  image_available_semaphores: " << frameSync.imageAvailableSemaphores().size() << '\n'
              << "  in_flight_fences: " << frameSync.inFlightFences().size() << '\n'
              << "  render_finished_semaphores: " << frameSync.renderFinishedSemaphores().size() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    const auto cli = offroad::core::parseCliOptions(argc, argv);
    if (!cli.succeeded) {
        std::cerr << "Argument error: " << cli.error_message << '\n';
        return 1;
    }
    if (cli.help_requested) {
        std::cout << offroad::core::formatCliUsage(argc > 0 ? argv[0] : "project_offroad");
        return 0;
    }
    const bool configOnly = cli.config_only;

    const auto defaultConfigPath = resolveDefaultConfigPath();
    std::string userConfigDirError;
    const auto userConfigPath = resolveUserConfigPath(userConfigDirError);
    if (userConfigPath.empty()) {
        std::cerr << "Error: " << userConfigDirError << '\n';
        return 1;
    }

    std::cout << "Default config path: " << defaultConfigPath << '\n'
              << "User config path:    " << userConfigPath << '\n';

    auto result = offroad::core::Config::load(defaultConfigPath, userConfigPath);

    if (result.user_config_created) {
        std::cout << "Created new user configuration at: " << userConfigPath << '\n';
    }

    for (const auto& warning : result.warnings) {
        std::cerr << "Config warning: " << warning << '\n';
    }

    printConfig(result.config);

    if (configOnly) {
        return 0;
    }

#if defined(__linux__)
    // Prefer X11/XWayland by default on Linux so hybrid NVIDIA/Wayland setups
    // can present Vulkan surfaces, falling back to Wayland when X11 is unavailable.
    // An explicit SDL_VIDEO_DRIVER environment variable still takes precedence.
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "x11,wayland");
#endif

    std::string windowError;
    std::vector<std::string> windowWarnings;
    auto window = offroad::platform::Window::create(
        result.config.display,
        windowError,
        windowWarnings
    );

    for (const auto& warning : windowWarnings) {
        std::cerr << "Window warning: " << warning << '\n';
    }

    if (!window) {
        std::cerr << "Error: " << windowError << '\n';
        return 1;
    }

    printWindowDiagnostics(window->diagnostics());

    std::string vkError;
    std::vector<std::string> vkWarnings;
    auto vulkanInstance = offroad::renderer::VulkanInstance::create(
        window->nativeHandle(),
        result.config.graphics,
        vkError,
        vkWarnings
    );

    for (const auto& warning : vkWarnings) {
        std::cerr << "Vulkan warning: " << warning << '\n';
    }

    if (!vulkanInstance) {
        std::cerr << "Error: " << vkError << '\n';
        return 1;
    }

    printVulkanDiagnostics(vulkanInstance->diagnostics());

    std::string pdError;
    std::vector<std::string> pdWarnings;
    auto physicalDevices = offroad::renderer::VulkanPhysicalDevices::enumerate(
        vulkanInstance->handle(),
        pdError,
        pdWarnings
    );

    for (const auto& warning : pdWarnings) {
        std::cerr << "Vulkan physical device warning: " << warning << '\n';
    }

    if (!physicalDevices) {
        std::cerr << "Error: " << pdError << '\n';
        return 1;
    }

    printPhysicalDeviceDiagnostics(*physicalDevices);

    std::string surfaceError;
    std::vector<std::string> surfaceWarnings;
    auto surface = offroad::renderer::VulkanSurface::create(
        *vulkanInstance,
        window->nativeHandle(),
        surfaceError,
        surfaceWarnings
    );

    for (const auto& warning : surfaceWarnings) {
        std::cerr << "Vulkan surface warning: " << warning << '\n';
    }

    if (!surface) {
        std::cerr << "Error: " << surfaceError << '\n';
        return 1;
    }

    struct ScopedSceneDescriptors {
        VkDevice device = VK_NULL_HANDLE;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;

        ~ScopedSceneDescriptors() {
            if (device != VK_NULL_HANDLE) {
                if (pool != VK_NULL_HANDLE) {
                    vkDestroyDescriptorPool(device, pool, nullptr);
                }
                if (layout != VK_NULL_HANDLE) {
                    vkDestroyDescriptorSetLayout(device, layout, nullptr);
                }
            }
        }
    };

    std::optional<offroad::renderer::VulkanDevice> logicalDevice;
    ScopedSceneDescriptors sceneDescriptors;
    std::optional<offroad::renderer::VulkanSwapchain> swapchain;
    std::optional<offroad::renderer::VulkanSwapchainImageViews> swapchainImageViews;
    std::optional<offroad::renderer::VulkanFrameSync> frameSync;
    std::optional<offroad::renderer::VulkanCommandPool> commandPool;
    std::optional<offroad::renderer::VulkanFrameExecutor> frameExecutor;
    std::optional<offroad::renderer::VulkanDepthImage> depthImage;
    std::optional<offroad::renderer::VulkanShadowMap> shadowMap;
    std::optional<offroad::renderer::VulkanShadowPipeline> shadowPipeline;
    std::optional<offroad::renderer::VulkanShadowPipeline> doubleSidedShadowPipeline;
    std::vector<offroad::renderer::VulkanBuffer> sceneUniformBuffers;
    std::vector<VkDescriptorSet> sceneDescriptorSets;
    std::optional<offroad::renderer::VulkanMeshPipeline> meshPipeline;
    std::optional<offroad::renderer::VulkanMeshPipeline> doubleSidedMeshPipeline;
    std::optional<offroad::renderer::VulkanOverlayPipeline> overlayPipeline;
    std::vector<offroad::renderer::VulkanBuffer> overlayVertexBuffers;
    std::vector<UploadedPrimitive> uploadedPrimitives;
    std::optional<offroad::vehicle::VehicleHierarchy> vehicle;
    std::string selectedGpuName;
    const auto vertShaderPath = resolveShaderPath("static_mesh.vert.spv");
    const auto fragShaderPath = resolveShaderPath("static_mesh.frag.spv");
    const auto shadowVertShaderPath = resolveShaderPath("shadow_depth.vert.spv");
    const auto overlayVertShaderPath = resolveShaderPath("overlay.vert.spv");
    const auto overlayFragShaderPath = resolveShaderPath("overlay.frag.spv");
    std::size_t selectedDeviceIndex = 0;
    {
        std::vector<std::string> presentWarnings;
        const auto surfaceDiags = surface->queryDeviceDiagnostics(*physicalDevices, presentWarnings);
        for (const auto& warning : presentWarnings) {
            std::cerr << "Vulkan presentation warning: " << warning << '\n';
        }
        printSurfaceDiagnostics(surfaceDiags);

        const auto configSource = result.user_config_created
            ? offroad::renderer::GpuSelectionSource::DefaultConfig
            : offroad::renderer::GpuSelectionSource::UserConfig;

        const auto gpuSelection = offroad::renderer::selectPhysicalGpu(
            physicalDevices->devices(),
            surfaceDiags,
            result.config.graphics,
            cli.gpu_override,
            configSource
        );
        if (!gpuSelection.succeeded) {
            std::cerr << "Error: " << gpuSelection.error_message << '\n';
            return 1;
        }
        if (gpuSelection.manual_recovery_triggered) {
            const auto recovery = offroad::renderer::applyManualGpuRecovery(
                gpuSelection,
                result.config,
                userConfigPath
            );
            std::cerr << "GPU Selection Warning:\n"
                      << "  configured_mode: manual\n"
                      << "  configured_uuid: "
                      << (gpuSelection.requested_uuid.empty() ? "<none>" : gpuSelection.requested_uuid) << '\n'
                      << "  result: " << gpuSelection.manual_recovery_reason << '\n'
                      << "  recovery: switched to automatic\n"
                      << "  selected_gpu: " << gpuSelection.device_name << '\n'
                      << "  selected_uuid: " << gpuSelection.device_uuid
                      << (gpuSelection.has_valid_device_uuid ? "" : " (all-zero / non-unique)") << '\n'
                      << "  configuration_updated: " << (recovery.config_saved ? "true" : "false") << '\n';
            if (!recovery.config_saved && !recovery.save_error.empty()) {
                std::cerr << "  configuration_error: " << recovery.save_error << '\n';
            }
            for (const auto& warning : recovery.warnings) {
                std::cerr << "Config warning: " << warning << '\n';
            }
        }
        printGpuSelectionDiagnostics(gpuSelection);

        selectedGpuName = gpuSelection.device_name;
        selectedDeviceIndex = gpuSelection.selected_device_index;
        const auto& selectedPhysicalDevice =
            physicalDevices->devices()[selectedDeviceIndex];
        const auto& selectedSurfaceDiag =
            surfaceDiags[selectedDeviceIndex];

        const auto queueSelection = offroad::renderer::selectQueueFamilies(selectedSurfaceDiag);
        if (!queueSelection.succeeded) {
            std::cerr << "Error: " << queueSelection.error_message << '\n';
            return 1;
        }

        const auto devicePlan = offroad::renderer::buildVulkanDevicePlan(
            gpuSelection,
            selectedPhysicalDevice,
            selectedSurfaceDiag,
            queueSelection
        );
        if (!devicePlan.succeeded) {
            std::cerr << "Error: " << devicePlan.error_message << '\n';
            return 1;
        }

        std::string deviceError;
        logicalDevice = offroad::renderer::VulkanDevice::create(devicePlan, deviceError);
        if (!logicalDevice) {
            std::cerr << "Error: " << deviceError << '\n';
            return 1;
        }
        printLogicalDeviceDiagnostics(*logicalDevice);

        const auto windowDiag = window->diagnostics();
        offroad::renderer::SwapchainConfigRequest swapRequest;
        swapRequest.capabilities = selectedSurfaceDiag.capabilities;
        swapRequest.formats = selectedSurfaceDiag.formats;
        swapRequest.present_modes = selectedSurfaceDiag.present_modes;
        swapRequest.graphics_queue_family = logicalDevice->graphicsQueueFamily();
        swapRequest.present_queue_family = logicalDevice->presentQueueFamily();
        swapRequest.drawable_width = windowDiag.pixel_width;
        swapRequest.drawable_height = windowDiag.pixel_height;
        swapRequest.vsync = result.config.graphics.vsync;

        std::string swapError;
        std::vector<std::string> swapWarnings;
        swapchain = offroad::renderer::VulkanSwapchain::create(
            logicalDevice->handle(),
            surface->handle(),
            swapRequest,
            swapError,
            swapWarnings
        );

        for (const auto& warning : swapWarnings) {
            std::cerr << "Vulkan swapchain warning: " << warning << '\n';
        }

        if (!swapchain) {
            std::cerr << "Error: " << swapError << '\n';
            return 1;
        }
        printSwapchainDiagnostics(*swapchain);

        std::string viewsError;
        swapchainImageViews = offroad::renderer::VulkanSwapchainImageViews::create(
            logicalDevice->handle(),
            *swapchain,
            viewsError
        );
        if (!swapchainImageViews) {
            std::cerr << "Error: " << viewsError << '\n';
            return 1;
        }
        printSwapchainImageViewsDiagnostics(*swapchainImageViews);

        std::string syncError;
        frameSync = offroad::renderer::VulkanFrameSync::create(
            logicalDevice->handle(),
            offroad::renderer::kDefaultFramesInFlight,
            swapchain->images().size(),
            syncError
        );
        if (!frameSync) {
            std::cerr << "Error: " << syncError << '\n';
            return 1;
        }
        printFrameSyncDiagnostics(*frameSync);

        std::string cmdError;
        commandPool = offroad::renderer::VulkanCommandPool::create(
            *logicalDevice,
            *frameSync,
            cmdError
        );
        if (!commandPool) {
            std::cerr << "Error: " << cmdError << '\n';
            return 1;
        }
        std::cout << "Vulkan Command Pool:\n"
                  << "  queue_family:    " << commandPool->queueFamilyIndex() << '\n'
                  << "  command_buffers: " << commandPool->commandBufferCount() << '\n';

        std::string execError;
        frameExecutor = offroad::renderer::VulkanFrameExecutor::create(
            *logicalDevice,
            execError
        );
        if (!frameExecutor) {
            std::cerr << "Error: " << execError << '\n';
            return 1;
        }

        std::string depthError;
        depthImage = offroad::renderer::VulkanDepthImage::create(
            *logicalDevice,
            *swapchain,
            depthError
        );
        if (!depthImage) {
            std::cerr << "Error: " << depthError << '\n';
            return 1;
        }

        std::string shadowError;
        shadowMap = offroad::renderer::VulkanShadowMap::create(
            *logicalDevice,
            offroad::renderer::VulkanShadowMap::kDefaultResolution,
            shadowError
        );
        if (!shadowMap) {
            std::cerr << "Error: " << shadowError << '\n';
            return 1;
        }
        std::cout << "Shadow Map: " << shadowMap->extent().width << "x"
                  << shadowMap->extent().height << " format=" << shadowMap->format()
                  << " linear_filter=" << (shadowMap->supportsLinearFiltering() ? "true" : "false")
                  << " mem=" << (shadowMap->memorySize() / 1024) << "KiB\n";

        offroad::renderer::ShadowPipelineConfig shadowConfig;
        shadowConfig.depth_format = shadowMap->format();
        shadowConfig.cull_mode = VK_CULL_MODE_BACK_BIT;
        shadowPipeline = offroad::renderer::VulkanShadowPipeline::createFromFile(
            logicalDevice->handle(),
            shadowVertShaderPath,
            shadowConfig,
            shadowError
        );
        if (!shadowPipeline) {
            std::cerr << "Error: " << shadowError << '\n';
            return 1;
        }

        shadowConfig.cull_mode = VK_CULL_MODE_NONE;
        doubleSidedShadowPipeline = offroad::renderer::VulkanShadowPipeline::createFromFile(
            logicalDevice->handle(),
            shadowVertShaderPath,
            shadowConfig,
            shadowError
        );
        if (!doubleSidedShadowPipeline) {
            std::cerr << "Error: " << shadowError << '\n';
            return 1;
        }

        sceneDescriptors.device = logicalDevice->handle();
        std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        VkDescriptorSetLayoutCreateInfo dslInfo{};
        dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslInfo.bindingCount = static_cast<std::uint32_t>(bindings.size());
        dslInfo.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(logicalDevice->handle(), &dslInfo, nullptr, &sceneDescriptors.layout) != VK_SUCCESS) {
            std::cerr << "Error: vkCreateDescriptorSetLayout failed.\n";
            return 1;
        }

        const std::uint32_t framesInFlight = frameSync->framesInFlight();
        std::array<VkDescriptorPoolSize, 2> poolSizes{};
        poolSizes[0] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, framesInFlight};
        poolSizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, framesInFlight};

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = framesInFlight;
        poolInfo.poolSizeCount = static_cast<std::uint32_t>(poolSizes.size());
        poolInfo.pPoolSizes = poolSizes.data();
        if (vkCreateDescriptorPool(logicalDevice->handle(), &poolInfo, nullptr, &sceneDescriptors.pool) != VK_SUCCESS) {
            std::cerr << "Error: vkCreateDescriptorPool failed.\n";
            return 1;
        }

        std::vector<VkDescriptorSetLayout> setLayouts(framesInFlight, sceneDescriptors.layout);
        VkDescriptorSetAllocateInfo allocSetInfo{};
        allocSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocSetInfo.descriptorPool = sceneDescriptors.pool;
        allocSetInfo.descriptorSetCount = framesInFlight;
        allocSetInfo.pSetLayouts = setLayouts.data();
        sceneDescriptorSets.resize(framesInFlight, VK_NULL_HANDLE);
        if (vkAllocateDescriptorSets(logicalDevice->handle(), &allocSetInfo, sceneDescriptorSets.data()) != VK_SUCCESS) {
            std::cerr << "Error: vkAllocateDescriptorSets failed.\n";
            return 1;
        }

        sceneUniformBuffers.reserve(framesInFlight);
        for (std::uint32_t i = 0; i < framesInFlight; ++i) {
            std::string uboError;
            auto ubo = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                sizeof(offroad::renderer::SceneUniforms),
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                uboError
            );
            if (!ubo) {
                std::cerr << "Error creating scene uniform buffer: " << uboError << '\n';
                return 1;
            }
            sceneUniformBuffers.push_back(std::move(*ubo));

            VkDescriptorImageInfo shadowImgInfo{};
            shadowImgInfo.sampler = shadowMap->sampler();
            shadowImgInfo.imageView = shadowMap->imageView();
            shadowImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = sceneUniformBuffers.back().handle();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(offroad::renderer::SceneUniforms);

            std::array<VkWriteDescriptorSet, 2> writes{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = sceneDescriptorSets[i];
            writes[0].dstBinding = 0;
            writes[0].descriptorCount = 1;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[0].pImageInfo = &shadowImgInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = sceneDescriptorSets[i];
            writes[1].dstBinding = 1;
            writes[1].descriptorCount = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[1].pBufferInfo = &uboInfo;

            vkUpdateDescriptorSets(
                logicalDevice->handle(),
                static_cast<std::uint32_t>(writes.size()),
                writes.data(),
                0,
                nullptr
            );
        }

        offroad::renderer::StaticMeshPipelineConfig pipelineConfig;
        pipelineConfig.color_format = swapchain->imageFormat();
        pipelineConfig.depth_format = depthImage->format();
        pipelineConfig.enable_depth_test = true;
        pipelineConfig.descriptor_set_layout = sceneDescriptors.layout;

        std::string pipelineError;
        meshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
            logicalDevice->handle(),
            vertShaderPath,
            fragShaderPath,
            pipelineConfig,
            pipelineError
        );
        if (!meshPipeline) {
            std::cerr << "Error: " << pipelineError << '\n';
            return 1;
        }

        pipelineConfig.cull_mode = VK_CULL_MODE_NONE;
        doubleSidedMeshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
            logicalDevice->handle(),
            vertShaderPath,
            fragShaderPath,
            pipelineConfig,
            pipelineError
        );
        if (!doubleSidedMeshPipeline) {
            std::cerr << "Error: " << pipelineError << '\n';
            return 1;
        }

        offroad::renderer::OverlayPipelineConfig overlayConfig;
        overlayConfig.color_format = swapchain->imageFormat();
        overlayConfig.depth_format = depthImage->format();
        overlayPipeline = offroad::renderer::VulkanOverlayPipeline::createFromFiles(
            logicalDevice->handle(),
            overlayVertShaderPath,
            overlayFragShaderPath,
            overlayConfig,
            pipelineError
        );
        if (!overlayPipeline) {
            std::cerr << "Error: " << pipelineError << '\n';
            return 1;
        }

        constexpr std::size_t kMaxOverlayVertices = 16384;
        const VkDeviceSize overlayBufferBytes =
            static_cast<VkDeviceSize>(kMaxOverlayVertices * sizeof(offroad::renderer::OverlayVertex));
        overlayVertexBuffers.reserve(frameSync->framesInFlight());
        for (std::uint32_t i = 0; i < frameSync->framesInFlight(); ++i) {
            std::string overlayBufError;
            auto vb = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                overlayBufferBytes,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                overlayBufError
            );
            if (!vb) {
                std::cerr << "Error creating overlay vertex buffer: " << overlayBufError << '\n';
                return 1;
            }
            overlayVertexBuffers.push_back(std::move(*vb));
        }

        const auto assetPath = cli.asset_path.has_value()
            ? *cli.asset_path
            : resolveDefaultAssetPath();
        std::cout << "Loading asset: " << assetPath << '\n';

        std::string assetError;
        const auto loadedAsset = offroad::assets::loadAssetFromFile(assetPath, assetError);
        if (!loadedAsset) {
            std::cerr << "Error loading asset '" << assetPath << "': " << assetError << '\n';
            return 1;
        }

        std::string uploadError;
        if (!uploadAssetToGpu(
                *logicalDevice,
                *commandPool,
                *loadedAsset,
                uploadedPrimitives,
                uploadError)) {
            std::cerr << "Error uploading asset '" << assetPath << "': " << uploadError << '\n';
            return 1;
        }
        std::cout << "Uploaded " << uploadedPrimitives.size() << " asset primitive(s) to GPU.\n";

        offroad::world::TerrainConfig terrainConfig{};
        terrainConfig.seed = 1337;
        std::string terrainError;
        const auto terrainData = offroad::world::generateTestTerrain(terrainConfig, terrainError);
        if (!terrainData) {
            std::cerr << "Error generating procedural terrain: " << terrainError << '\n';
            return 1;
        }

        std::string terrainMeshError;
        const auto terrainMesh = offroad::world::buildTerrainMesh(*terrainData, terrainMeshError);
        if (!terrainMesh) {
            std::cerr << "Error building procedural terrain mesh: " << terrainMeshError << '\n';
            return 1;
        }

        const std::array<float, 16> terrainIdentity{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
        const std::array<float, 4> terrainBaseColor{0.21f, 0.25f, 0.13f, 1.0f};
        std::string terrainUploadError;
        if (!uploadIndexedMeshToGpu(
                *logicalDevice,
                *commandPool,
                terrainMesh->vertices,
                terrainMesh->indices,
                terrainBaseColor,
                terrainIdentity,
                uploadedPrimitives,
                terrainUploadError)) {
            std::cerr << "Error uploading procedural terrain: " << terrainUploadError << '\n';
            return 1;
        }
        std::cout << "Uploaded procedural terrain ("
                  << terrainMesh->vertices.size() << " vertices, "
                  << terrainMesh->indices.size() << " indices) as 1 mesh.\n";

        const auto vehicleAssetPath = resolveDefaultVehicleAssetPath();
        std::string vehicleAssetError;
        auto loadedVehicleAsset = offroad::assets::loadAssetFromFile(
            vehicleAssetPath,
            vehicleAssetError
        );
        if (!loadedVehicleAsset) {
            std::cerr << "Error loading vehicle asset '" << vehicleAssetPath << "': "
                      << vehicleAssetError << '\n';
            return 1;
        }

        const std::size_t vehicleNodeCount = loadedVehicleAsset->nodes.size();
        const std::size_t vehicleMeshCount = loadedVehicleAsset->meshes.size();
        const std::size_t vehicleMaterialCount = loadedVehicleAsset->materials.size();

        vehicle.emplace(std::move(*loadedVehicleAsset));

        constexpr float kVehicleStartX = 6.0f;
        constexpr float kVehicleStartZ = 4.0f;
        const float terrainHeightAtVehicle = terrainData->sampleHeight(kVehicleStartX, kVehicleStartZ);
        const float wheelMinLocalY = vehicle->computeMainWheelsMinY().value_or(0.0f);
        const std::array<float, 3> vehicleRootPos{
            kVehicleStartX,
            terrainHeightAtVehicle - wheelMinLocalY,
            kVehicleStartZ
        };
        vehicle->setRootPosition(vehicleRootPos);
        vehicle->updateWorldTransforms();

        std::size_t vehiclePrimitiveCount = 0;
        std::string vehicleUploadError;
        if (!uploadVehicleToGpu(
                *logicalDevice,
                *commandPool,
                *vehicle,
                uploadedPrimitives,
                vehiclePrimitiveCount,
                vehicleUploadError)) {
            std::cerr << "Error uploading vehicle asset '" << vehicleAssetPath << "': "
                      << vehicleUploadError << '\n';
            return 1;
        }

        std::cout << "Vehicle Diagnostics:\n"
                  << "  asset_path:     " << vehicleAssetPath << '\n'
                  << "  nodes:          " << vehicleNodeCount << '\n'
                  << "  meshes:         " << vehicleMeshCount << '\n'
                  << "  materials:      " << vehicleMaterialCount << '\n'
                  << "  primitives:     " << vehiclePrimitiveCount << '\n'
                  << "  world_position: [" << vehicleRootPos[0] << ", "
                  << vehicleRootPos[1] << ", " << vehicleRootPos[2] << "]\n"
                  << "  forward:        [0, 0, -1] (engine -Z)\n"
                  << "Render State Diagnostics:\n"
                  << "  depth_format:   " << offroad::renderer::formatVkFormat(depthImage->format()) << '\n'
                  << "  depth_extent:   " << offroad::renderer::formatExtent2D(depthImage->extent()) << '\n'
                  << "  depth_aspect:   0x" << std::hex << depthImage->aspectMask() << std::dec << '\n'
                  << "  color_format:   " << offroad::renderer::formatVkFormat(swapchain->imageFormat()) << '\n'
                  << "  cull_mode:      VK_CULL_MODE_BACK_BIT\n"
                  << "  front_face:     VK_FRONT_FACE_COUNTER_CLOCKWISE\n";
    }

    auto recreateSwapchain = [&]() -> bool {
        auto [drawableWidth, drawableHeight] = window->drawableSize();
        while (!window->shouldClose() &&
               (window->isMinimized() || drawableWidth <= 0 || drawableHeight <= 0)) {
            window->waitAndProcessEvents();
            std::tie(drawableWidth, drawableHeight) = window->drawableSize();
        }
        if (window->shouldClose()) {
            return true;
        }

        const VkFormat oldColorFormat = swapchain->imageFormat();
        const VkFormat oldDepthFormat = depthImage->format();

        const VkResult idleRes = vkDeviceWaitIdle(logicalDevice->handle());
        if (idleRes != VK_SUCCESS) {
            std::cerr << "Error: vkDeviceWaitIdle failed during swapchain recreation (VkResult "
                      << static_cast<int>(idleRes) << ").\n";
            return false;
        }

        depthImage.reset();
        swapchainImageViews.reset();
        swapchain.reset();

        std::vector<std::string> presentWarnings;
        const auto surfaceDiags = surface->queryDeviceDiagnostics(*physicalDevices, presentWarnings);
        for (const auto& warning : presentWarnings) {
            std::cerr << "Vulkan presentation warning: " << warning << '\n';
        }
        if (selectedDeviceIndex >= surfaceDiags.size()) {
            std::cerr << "Error: selected GPU index out of range during swapchain recreation.\n";
            return false;
        }
        const auto& surfDiag = surfaceDiags[selectedDeviceIndex];

        offroad::renderer::SwapchainConfigRequest swapRequest;
        swapRequest.capabilities = surfDiag.capabilities;
        swapRequest.formats = surfDiag.formats;
        swapRequest.present_modes = surfDiag.present_modes;
        swapRequest.graphics_queue_family = logicalDevice->graphicsQueueFamily();
        swapRequest.present_queue_family = logicalDevice->presentQueueFamily();
        swapRequest.drawable_width = drawableWidth;
        swapRequest.drawable_height = drawableHeight;
        swapRequest.vsync = result.config.graphics.vsync;

        std::string swapError;
        std::vector<std::string> swapWarnings;
        swapchain = offroad::renderer::VulkanSwapchain::create(
            logicalDevice->handle(),
            surface->handle(),
            swapRequest,
            swapError,
            swapWarnings
        );
        for (const auto& warning : swapWarnings) {
            std::cerr << "Vulkan swapchain warning: " << warning << '\n';
        }
        if (!swapchain) {
            std::cerr << "Error: " << swapError << '\n';
            return false;
        }

        std::string viewsError;
        swapchainImageViews = offroad::renderer::VulkanSwapchainImageViews::create(
            logicalDevice->handle(),
            *swapchain,
            viewsError
        );
        if (!swapchainImageViews) {
            std::cerr << "Error: " << viewsError << '\n';
            return false;
        }

        std::string depthError;
        depthImage = offroad::renderer::VulkanDepthImage::create(
            *logicalDevice,
            *swapchain,
            depthError
        );
        if (!depthImage) {
            std::cerr << "Error: " << depthError << '\n';
            return false;
        }

        if (swapchain->imageFormat() != oldColorFormat || depthImage->format() != oldDepthFormat) {
            meshPipeline.reset();
            doubleSidedMeshPipeline.reset();
            overlayPipeline.reset();

            offroad::renderer::StaticMeshPipelineConfig pipelineConfig;
            pipelineConfig.color_format = swapchain->imageFormat();
            pipelineConfig.depth_format = depthImage->format();
            pipelineConfig.enable_depth_test = true;
            pipelineConfig.descriptor_set_layout = sceneDescriptors.layout;

            std::string pipelineError;
            meshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
                logicalDevice->handle(),
                vertShaderPath,
                fragShaderPath,
                pipelineConfig,
                pipelineError
            );
            if (!meshPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            pipelineConfig.cull_mode = VK_CULL_MODE_NONE;
            doubleSidedMeshPipeline = offroad::renderer::VulkanMeshPipeline::createFromFiles(
                logicalDevice->handle(),
                vertShaderPath,
                fragShaderPath,
                pipelineConfig,
                pipelineError
            );
            if (!doubleSidedMeshPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            offroad::renderer::OverlayPipelineConfig overlayConfig;
            overlayConfig.color_format = swapchain->imageFormat();
            overlayConfig.depth_format = depthImage->format();
            overlayPipeline = offroad::renderer::VulkanOverlayPipeline::createFromFiles(
                logicalDevice->handle(),
                overlayVertShaderPath,
                overlayFragShaderPath,
                overlayConfig,
                pipelineError
            );
            if (!overlayPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }
        }

        if (swapchain->images().size() == frameSync->swapchainImageCount()) {
            frameSync->clearImageTracking();
        } else {
            std::string syncError;
            auto replacementSync = offroad::renderer::VulkanFrameSync::create(
                logicalDevice->handle(),
                offroad::renderer::kDefaultFramesInFlight,
                swapchain->images().size(),
                syncError
            );
            if (!replacementSync) {
                std::cerr << "Error: " << syncError << '\n';
                return false;
            }
            *frameSync = std::move(*replacementSync);
        }

        std::cout << "Swapchain recreated: "
                  << swapchain->extent().width << "x" << swapchain->extent().height
                  << ", images=" << swapchain->images().size() << '\n';
        return true;
    };

    constexpr auto kResizeDebounceDelay = std::chrono::milliseconds(150);
    constexpr int kDebounceWaitTimeoutMs = 16;
    bool recreatePending = false;
    bool swapchainUsable = true;
    auto lastObservedSize = window->drawableSize();
    auto lastResizeEventTime = std::chrono::steady_clock::now() - kResizeDebounceDelay;

    // Drain any initial window-creation events that match the initial swapchain extent.
    window->pollEvents();
    if (window->consumeFramebufferResized()) {
        const auto currentSize = window->drawableSize();
        if (currentSize != lastObservedSize) {
            lastObservedSize = currentSize;
            lastResizeEventTime = std::chrono::steady_clock::now();
            recreatePending = true;
        }
    }

    auto camera = offroad::renderer::FreeFlyCamera::fromLookAt(
        {-18.0f, 38.0f, 95.0f},
        {12.0f, 1.5f, 0.0f},
        {0.0f, 1.0f, 0.0f}
    );
    auto lastFrameTime = std::chrono::steady_clock::now();
    offroad::renderer::FpsCounter fpsCounter;
    constexpr std::size_t kMaxOverlayVertices = 16384;
    std::array<offroad::renderer::OverlayVertex, kMaxOverlayVertices> overlayVertices{};
    std::array<char, 256> overlayTextBuf{};
    std::size_t overlayVertexCount = 0;
    std::uint32_t lastOverlayFps = std::numeric_limits<std::uint32_t>::max();
    bool lastOverlayHasSample = false;

    auto rebuildOverlayVertices = [&](bool hasSample, std::uint32_t fpsValue) {
        const int written = hasSample
            ? std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "GPU: %s\nFPS: %u",
                selectedGpuName.c_str(),
                fpsValue
            )
            : std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "GPU: %s\nFPS: --",
                selectedGpuName.c_str()
            );
        const std::size_t textLen = (written > 0)
            ? std::min(static_cast<std::size_t>(written), overlayTextBuf.size() - 1)
            : 0;
        const offroad::renderer::OverlayTextStyle overlayStyle{};
        overlayVertexCount = offroad::renderer::buildOverlayTextVertices(
            std::string_view(overlayTextBuf.data(), textLen),
            overlayStyle,
            overlayVertices
        );
        lastOverlayHasSample = hasSample;
        lastOverlayFps = fpsValue;
    };
    rebuildOverlayVertices(false, 0);
    bool loggedInitialVehicleDraws = false;
    std::uint32_t tracedFrames = 0;

    const VkClearColorValue clearColor{{0.08f, 0.12f, 0.18f, 1.0f}};
    while (!window->shouldClose()) {
        if (window->isMinimized()) {
            window->waitAndProcessEvents();
            continue;
        }

        if (!swapchainUsable) {
            window->waitEventsTimeout(kDebounceWaitTimeoutMs);
        } else {
            window->pollEvents();
        }
        if (window->shouldClose()) {
            break;
        }

        const bool resizeEvent = window->consumeFramebufferResized();
        const auto currentSize = window->drawableSize();
        if (currentSize.first <= 0 || currentSize.second <= 0) {
            continue;
        }

        if (resizeEvent || currentSize != lastObservedSize) {
            lastObservedSize = currentSize;
            lastResizeEventTime = std::chrono::steady_clock::now();
            recreatePending = true;
        }

        const auto now = std::chrono::steady_clock::now();
        const bool debounceSettled = (now - lastResizeEventTime) >= kResizeDebounceDelay;
        if (recreatePending && debounceSettled) {
            recreatePending = false;
            if (!recreateSwapchain()) {
                return 1;
            }
            swapchainUsable = true;
            lastObservedSize = window->drawableSize();
            if (window->shouldClose()) {
                break;
            }
        }

        if (!swapchainUsable) {
            continue;
        }

        const auto frameNow = std::chrono::steady_clock::now();
        const float deltaSeconds = std::chrono::duration<float>(frameNow - lastFrameTime).count();
        lastFrameTime = frameNow;

        offroad::renderer::FreeFlyCameraInput cameraInput;
        const auto [mouseDeltaX, mouseDeltaY] = window->consumeMouseDelta();
        if (window->isFocused()) {
            const bool* keys = SDL_GetKeyboardState(nullptr);
            if (keys) {
                cameraInput.move_forward = keys[SDL_SCANCODE_UP];
                cameraInput.move_backward = keys[SDL_SCANCODE_DOWN];
                cameraInput.strafe_left = keys[SDL_SCANCODE_LEFT];
                cameraInput.strafe_right = keys[SDL_SCANCODE_RIGHT];
                cameraInput.speed_boost = keys[SDL_SCANCODE_LSHIFT];
            }
            if (window->isMouseLookActive()) {
                cameraInput.look_delta_x = mouseDeltaX;
                cameraInput.look_delta_y = mouseDeltaY;
            }
        }
        camera.update(cameraInput, deltaSeconds);

        const auto extent = swapchain->extent();
        const float aspect = (extent.height > 0)
            ? (static_cast<float>(extent.width) / static_cast<float>(extent.height))
            : 1.0f;
        constexpr float kFov45Radians = 45.0f * (3.14159265358979323846f / 180.0f);
        const auto view = camera.viewMatrix();
        const auto proj = offroad::renderer::perspectiveVulkan(kFov45Radians, aspect, 0.5f, 400.0f);
        const auto viewProj = offroad::renderer::mulMat4(proj, view);

        // Directional sun shadow frustum centered around Defender 90 + nearby trees/terrain.
        constexpr float kLightDirLen = 0.99644368f; // length of (-0.75, 0.40, 0.52)
        const std::array<float, 3> sunDir{
            -0.75f / kLightDirLen,
            0.40f / kLightDirLen,
            0.52f / kLightDirLen
        };
        const std::array<float, 3> shadowTarget{3.0f, 0.0f, 2.0f};
        constexpr float kSunDistance = 80.0f;
        const std::array<float, 3> shadowEye{
            shadowTarget[0] + sunDir[0] * kSunDistance,
            shadowTarget[1] + sunDir[1] * kSunDistance,
            shadowTarget[2] + sunDir[2] * kSunDistance
        };
        const auto lightView = offroad::renderer::lookAt(shadowEye, shadowTarget, {0.0f, 1.0f, 0.0f});
        const auto lightProj = offroad::renderer::orthographicVulkan(-36.0f, 36.0f, -36.0f, 36.0f, 1.0f, 180.0f);
        const auto lightViewProj = offroad::renderer::mulMat4(lightProj, lightView);

        if (vehicle) {
            vehicle->updateWorldTransforms();
        }

        const std::uint32_t frameIdx = frameSync->currentFrameIndex();
        {
            std::string waitError;
            if (frameSync->waitForFrame(frameIdx, waitError) != offroad::renderer::FenceWaitStatus::Signaled) {
                std::cerr << "Frame sync wait error: " << waitError << '\n';
                return 1;
            }
            offroad::renderer::SceneUniforms sceneUniforms{};
            std::memcpy(sceneUniforms.view_proj, viewProj.data(), sizeof(sceneUniforms.view_proj));
            std::memcpy(sceneUniforms.light_view_proj, lightViewProj.data(), sizeof(sceneUniforms.light_view_proj));
            const auto uboBytes = std::as_bytes(std::span<const offroad::renderer::SceneUniforms>(&sceneUniforms, 1));
            std::string uboErr;
            if (!sceneUniformBuffers[frameIdx].uploadHostData(
                    std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(uboBytes.data()), uboBytes.size()),
                    uboErr)) {
                std::cerr << "Scene UBO upload error: " << uboErr << '\n';
                return 1;
            }
        }

        std::vector<offroad::renderer::StaticMeshDrawCommand> drawCommands;
        drawCommands.reserve(uploadedPrimitives.size());
        for (const auto& prim : uploadedPrimitives) {
            const auto& modelMatrix = (prim.vehicle_node_index.has_value() && vehicle)
                ? vehicle->nodeWorldMatrix(*prim.vehicle_node_index)
                : prim.model_matrix;
            const auto lightMvp = offroad::renderer::mulMat4(lightViewProj, modelMatrix);
            offroad::renderer::StaticMeshDrawCommand cmd;
            cmd.vertex_buffer = prim.vertex_buffer.handle();
            cmd.index_buffer = prim.index_buffer.handle();
            cmd.index_count = prim.index_count;
            cmd.pipeline = prim.double_sided
                ? doubleSidedMeshPipeline->handle()
                : meshPipeline->handle();
            std::memcpy(cmd.push_constants.model, modelMatrix.data(), sizeof(cmd.push_constants.model));
            std::memcpy(cmd.push_constants.base_color, prim.base_color.data(), sizeof(cmd.push_constants.base_color));
            cmd.push_constants.flags[0] = prim.double_sided ? 1u : 0u;
            std::memcpy(cmd.shadow_push_constants.light_mvp, lightMvp.data(), sizeof(cmd.shadow_push_constants.light_mvp));
            cmd.shadow_pipeline = prim.double_sided
                ? doubleSidedShadowPipeline->handle()
                : shadowPipeline->handle();
            drawCommands.push_back(cmd);
        }

        const offroad::renderer::StaticMeshDrawBatch drawBatch{
            meshPipeline->handle(),
            meshPipeline->layout(),
            drawCommands,
            sceneDescriptorSets[frameIdx]
        };

        const offroad::renderer::ShadowPassData shadowPassData{
            shadowMap->image(),
            shadowMap->imageView(),
            shadowMap->extent(),
            shadowPipeline->handle(),
            shadowPipeline->layout()
        };

        if (!loggedInitialVehicleDraws && vehicle) {
            loggedInitialVehicleDraws = true;
            std::cout << "Initial Vehicle Draw Commands (pipeline="
                      << reinterpret_cast<std::uintptr_t>(drawBatch.pipeline) << "):\n";
            std::size_t drawOrdinal = 0;
            std::size_t currentNode = std::numeric_limits<std::size_t>::max();
            std::size_t primInNode = 0;
            for (std::size_t i = 0; i < uploadedPrimitives.size(); ++i) {
                const auto& prim = uploadedPrimitives[i];
                if (!prim.vehicle_node_index.has_value()) {
                    continue;
                }
                const std::size_t ni = *prim.vehicle_node_index;
                if (ni != currentNode) {
                    currentNode = ni;
                    primInNode = 0;
                } else {
                    ++primInNode;
                }
                const auto& cmd = drawCommands[i];
                const auto& model = vehicle->nodeWorldMatrix(ni);
                const std::string& nodeName = (ni < vehicle->asset().nodes.size())
                    ? vehicle->asset().nodes[ni].name
                    : std::string("<invalid>");
                std::cout << "  [" << drawOrdinal++ << "] node='" << nodeName
                          << "' ni=" << ni
                          << " pi=" << primInNode
                          << " vb=0x" << std::hex << reinterpret_cast<std::uintptr_t>(cmd.vertex_buffer)
                          << " (" << std::dec << prim.vertex_buffer.size() << "B, h=0x"
                          << std::hex << prim.vertex_hash << ")"
                          << " ib=0x" << reinterpret_cast<std::uintptr_t>(cmd.index_buffer)
                          << " (" << std::dec << prim.index_buffer.size() << "B, h=0x"
                          << std::hex << prim.index_hash << ")"
                          << std::dec
                          << " idx=" << cmd.index_count
                          << " color=[" << cmd.push_constants.base_color[0] << ","
                          << cmd.push_constants.base_color[1] << ","
                          << cmd.push_constants.base_color[2] << ","
                          << cmd.push_constants.base_color[3] << "]"
                          << " modelT=[" << model[12] << "," << model[13] << "," << model[14] << "]\n";
            }
        }

        if (fpsCounter.hasSample() != lastOverlayHasSample ||
            (fpsCounter.hasSample() && fpsCounter.fps() != lastOverlayFps)) {
            rebuildOverlayVertices(fpsCounter.hasSample(), fpsCounter.fps());
        }

        const offroad::renderer::OverlayDrawData overlayDrawData{
            overlayPipeline->handle(),
            overlayPipeline->layout(),
            overlayVertexBuffers,
            std::span<const offroad::renderer::OverlayVertex>(
                overlayVertices.data(),
                overlayVertexCount
            )
        };

        std::string frameError;
        const std::uint32_t frameIdxBefore = frameSync->currentFrameIndex();
        const auto status = frameExecutor->renderFrame(
            *swapchain,
            *swapchainImageViews,
            &*depthImage,
            &drawBatch,
            *frameSync,
            *commandPool,
            clearColor,
            frameError,
            &overlayDrawData,
            &shadowPassData
        );
        if (tracedFrames < 3) {
            std::cout << "Frame[" << tracedFrames << "] sync_slot=" << frameIdxBefore
                      << " status=" << static_cast<int>(status)
                      << " draws=" << drawBatch.commands.size() << '\n';
            ++tracedFrames;
        }

        switch (status) {
            case offroad::renderer::FrameStatus::Rendered:
                fpsCounter.recordFrame(std::chrono::steady_clock::now());
                break;
            case offroad::renderer::FrameStatus::SwapchainSuboptimal:
                fpsCounter.recordFrame(std::chrono::steady_clock::now());
                recreatePending = true;
                break;
            case offroad::renderer::FrameStatus::SwapchainOutOfDate:
                swapchainUsable = false;
                recreatePending = true;
                if (currentSize.first != static_cast<int>(swapchain->extent().width) ||
                    currentSize.second != static_cast<int>(swapchain->extent().height)) {
                    lastObservedSize = currentSize;
                    lastResizeEventTime = std::chrono::steady_clock::now();
                }
                break;
            case offroad::renderer::FrameStatus::DeviceLost:
            case offroad::renderer::FrameStatus::Error:
                std::cerr << "Frame render error: " << frameError << '\n';
                return 1;
        }
    }

    const VkResult shutdownIdleRes = vkDeviceWaitIdle(logicalDevice->handle());
    if (shutdownIdleRes != VK_SUCCESS) {
        std::cerr << "Warning: vkDeviceWaitIdle on shutdown failed (VkResult "
                  << static_cast<int>(shutdownIdleRes) << ").\n";
    }

    if (!window->lastError().empty()) {
        std::cerr << "Window event loop error: " << window->lastError() << '\n';
        return 1;
    }

    return 0;
}
