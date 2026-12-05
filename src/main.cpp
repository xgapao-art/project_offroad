#include "assets/AssetModel.hpp"
#include "assets/GlbLoader.hpp"
#include "audio/AudioSystem.hpp"
#include "core/CliOptions.hpp"
#include "core/Config.hpp"
#include "physics/PhysicsWorld.hpp"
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
#include "renderer/VulkanGrassDeformMask.hpp"
#include "renderer/VulkanGrassPipeline.hpp"
#include "renderer/VulkanMeshPipeline.hpp"
#include "renderer/VulkanOverlayPipeline.hpp"
#include "renderer/VulkanShadowMap.hpp"
#include "renderer/VulkanShadowPipeline.hpp"
#include "renderer/VulkanSmokePipeline.hpp"
#include "renderer/VulkanPhysicalDevices.hpp"
#include "renderer/VulkanQueueSelector.hpp"
#include "renderer/VulkanSurface.hpp"
#include "renderer/VulkanSwapchain.hpp"
#include "renderer/VulkanSwapchainImageViews.hpp"
#include "renderer/VulkanTrackMask.hpp"
#include "renderer/VulkanWaterPipeline.hpp"
#include "renderer/VulkanWaterSim.hpp"
#include "vehicle/VehicleHierarchy.hpp"
#include "world/ExhaustSmokeSystem.hpp"
#include "world/GrassSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/TerrainGenerator.hpp"
#include "world/TerrainMeshBuilder.hpp"
#include "world/WaterMeshBuilder.hpp"
#include "world/TireTrackSystem.hpp"
#include "world/WindSystem.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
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

struct FramePacingTracker {
    static constexpr std::size_t kMaxSamples = 256;
    static constexpr double kWindowSeconds = 1.0;

    std::array<double, kMaxSamples> delta_ms_samples{};
    std::size_t sample_count = 0;
    double window_elapsed_sec = 0.0;
    double delta_min_ms = 0.0;
    double delta_max_ms = 0.0;
    double delta_sum_ms = 0.0;
    std::uint32_t out_of_band_frames = 0;

    std::array<std::uint32_t, 4> substep_hist{}; // 0, 1, 2, >=3
    std::uint32_t sim_frames = 0;
    float alpha_min = 1.0f;
    float alpha_max = 0.0f;
    float prev_alpha = 0.0f;
    float max_alpha_jump = 0.0f;
    bool has_prev_alpha = false;

    std::uint32_t timed_render_frames = 0;
    double wait_fence_sum = 0.0, wait_fence_max = 0.0;
    double acquire_sum = 0.0, acquire_max = 0.0;
    double wait_image_sum = 0.0, wait_image_max = 0.0;
    double record_sum = 0.0, record_max = 0.0;
    double submit_sum = 0.0, submit_max = 0.0;
    double present_sum = 0.0, present_max = 0.0;

    void reset() noexcept {
        sample_count = 0;
        window_elapsed_sec = 0.0;
        delta_min_ms = 0.0;
        delta_max_ms = 0.0;
        delta_sum_ms = 0.0;
        out_of_band_frames = 0;
        substep_hist.fill(0);
        sim_frames = 0;
        alpha_min = 1.0f;
        alpha_max = 0.0f;
        prev_alpha = 0.0f;
        max_alpha_jump = 0.0f;
        has_prev_alpha = false;
        timed_render_frames = 0;
        wait_fence_sum = 0.0; wait_fence_max = 0.0;
        acquire_sum = 0.0; acquire_max = 0.0;
        wait_image_sum = 0.0; wait_image_max = 0.0;
        record_sum = 0.0; record_max = 0.0;
        submit_sum = 0.0; submit_max = 0.0;
        present_sum = 0.0; present_max = 0.0;
    }

    void recordLoopSample(
        double deltaSeconds,
        bool simActive,
        std::uint32_t substepsExecuted,
        float interpAlpha
    ) noexcept {
        const double deltaMs = deltaSeconds * 1000.0;
        if (sample_count == 0) {
            delta_min_ms = deltaMs;
            delta_max_ms = deltaMs;
        } else {
            delta_min_ms = std::min(delta_min_ms, deltaMs);
            delta_max_ms = std::max(delta_max_ms, deltaMs);
        }
        delta_sum_ms += deltaMs;
        window_elapsed_sec += deltaSeconds;
        if (deltaMs < 14.0 || deltaMs > 19.0) {
            ++out_of_band_frames;
        }
        if (sample_count < kMaxSamples) {
            delta_ms_samples[sample_count++] = deltaMs;
        }

        if (simActive) {
            const std::size_t bin = std::min<std::size_t>(substepsExecuted, 3);
            ++substep_hist[bin];
            if (sim_frames == 0) {
                alpha_min = interpAlpha;
                alpha_max = interpAlpha;
            } else {
                alpha_min = std::min(alpha_min, interpAlpha);
                alpha_max = std::max(alpha_max, interpAlpha);
            }
            if (has_prev_alpha) {
                max_alpha_jump = std::max(max_alpha_jump, std::abs(interpAlpha - prev_alpha));
            }
            prev_alpha = interpAlpha;
            has_prev_alpha = true;
            ++sim_frames;
        }
    }

    void recordRenderTimings(const offroad::renderer::FramePhaseTimingsMs& t) noexcept {
        if (!t.valid) {
            return;
        }
        ++timed_render_frames;
        wait_fence_sum += t.wait_fence_ms;
        wait_fence_max = std::max(wait_fence_max, t.wait_fence_ms);
        acquire_sum += t.acquire_image_ms;
        acquire_max = std::max(acquire_max, t.acquire_image_ms);
        wait_image_sum += t.wait_image_ms;
        wait_image_max = std::max(wait_image_max, t.wait_image_ms);
        record_sum += t.record_commands_ms;
        record_max = std::max(record_max, t.record_commands_ms);
        submit_sum += t.queue_submit_ms;
        submit_max = std::max(submit_max, t.queue_submit_ms);
        present_sum += t.queue_present_ms;
        present_max = std::max(present_max, t.queue_present_ms);
    }

    void maybeFlushAndPrint(std::uint32_t fpsDisplayed, const char* camLabel) {
        if (sample_count == 0 || (window_elapsed_sec < kWindowSeconds && sample_count < kMaxSamples)) {
            return;
        }

        std::sort(delta_ms_samples.begin(), delta_ms_samples.begin() + static_cast<std::ptrdiff_t>(sample_count));
        const std::size_t p95Idx = std::min(
            sample_count - 1,
            static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(sample_count))) - 1
        );
        const double p95Ms = delta_ms_samples[p95Idx];
        const double avgMs = delta_sum_ms / static_cast<double>(sample_count);

        std::cout << std::fixed << std::setprecision(2)
                  << "[FramePacing] n=" << sample_count
                  << " fps=" << fpsDisplayed
                  << " cam=" << (camLabel ? camLabel : "?")
                  << " dt_ms(min/avg/p95/max)=" << delta_min_ms << "/" << avgMs << "/" << p95Ms << "/" << delta_max_ms
                  << " out_[14,19]=" << out_of_band_frames
                  << " substeps(0/1/2/3+)=" << substep_hist[0] << "/" << substep_hist[1] << "/" << substep_hist[2] << "/" << substep_hist[3];

        if (sim_frames > 0) {
            std::cout << std::setprecision(3)
                      << " alpha(min/max/maxJump)=" << alpha_min << "/" << alpha_max << "/" << max_alpha_jump;
        } else {
            std::cout << " alpha=paused";
        }

        if (timed_render_frames > 0) {
            const double invN = 1.0 / static_cast<double>(timed_render_frames);
            std::cout << std::setprecision(2)
                      << " | vk_ms(avg/max) waitFence=" << (wait_fence_sum * invN) << "/" << wait_fence_max
                      << " acq=" << (acquire_sum * invN) << "/" << acquire_max
                      << " waitImg=" << (wait_image_sum * invN) << "/" << wait_image_max
                      << " rec=" << (record_sum * invN) << "/" << record_max
                      << " sub=" << (submit_sum * invN) << "/" << submit_max
                      << " pres=" << (present_sum * invN) << "/" << present_max;
        }
        std::cout << '\n';
        reset();
    }
};

struct UploadedPrimitive {
    offroad::renderer::VulkanBuffer vertex_buffer;
    offroad::renderer::VulkanBuffer index_buffer;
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
};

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
    bool doubleSided = false,
    bool hostVisibleDirect = false,
    bool allowReadback = false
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
        ? offroad::renderer::VulkanBuffer::createHostVisibleWithData(
              device,
              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
              vertexSpan
          )
        : offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
              device,
              commandPool,
              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
              vertexSpan
          );
    if (vertexUpload.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(vertexUpload.error);
    }
    if (vertexUpload.status != offroad::renderer::BufferUploadStatus::Succeeded || !vertexUpload.buffer) {
        error = "Vertex buffer upload failed: " + vertexUpload.error;
        return false;
    }

    const auto indexBytes = std::as_bytes(indices);
    const auto indexSpan = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(indexBytes.data()),
        indexBytes.size()
    );
    auto indexUpload = hostVisibleDirect
        ? offroad::renderer::VulkanBuffer::createHostVisibleWithData(
              device,
              VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
              indexSpan
          )
        : offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
              device,
              commandPool,
              VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
              indexSpan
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
        hostVisibleDirect,
        false,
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
    std::optional<std::size_t> vehicleNodeIndex = std::nullopt,
    bool hostVisibleDirect = false,
    bool allowReadback = false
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
        doubleSided,
        hostVisibleDirect,
        allowReadback
    );
}

struct PendingMeshUpload {
    std::span<const offroad::assets::AssetVertex> vertices;
    std::span<const std::uint32_t> indices;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::optional<std::size_t> vehicle_node_index;
    bool double_sided = false;
};

bool uploadPendingMeshesBatched(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    std::span<const PendingMeshUpload> pending,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback = false
) {
    if (pending.empty()) {
        return true;
    }

    const VkBufferUsageFlags extraUsage = allowReadback
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
        : 0u;
    std::vector<offroad::renderer::BatchedBufferUploadRequest> requests;
    requests.reserve(pending.size() * 2);
    for (const auto& item : pending) {
        if (item.vertices.empty() || item.indices.empty()) {
            continue;
        }
        const auto vBytes = std::as_bytes(item.vertices);
        const auto iBytes = std::as_bytes(item.indices);
        requests.push_back(offroad::renderer::BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(vBytes.data()), vBytes.size())
        });
        requests.push_back(offroad::renderer::BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(iBytes.data()), iBytes.size())
        });
    }

    if (requests.empty()) {
        return true;
    }

    auto batchResult = offroad::renderer::VulkanBuffer::createBatchedDeviceLocalWithData(
        device,
        commandPool,
        requests
    );
    if (batchResult.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(batchResult.error);
    }
    if (batchResult.status != offroad::renderer::BufferUploadStatus::Succeeded ||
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
            fnv1a64(iBytes)
        });
        ++bufPairIndex;
    }
    return true;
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
    const auto worldModel = offroad::renderer::mulMat4(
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
            }
            outPending.push_back(item);
        }
    }

    for (std::size_t childIdx : node.children) {
        collectAssetPrimitivesRecursive(asset, childIdx, worldModel, outPending);
    }
}

bool uploadAssetToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::assets::Asset& asset,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback = false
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

bool uploadVehicleNodeRecursive(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::size_t nodeIndex,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool hostVisibleDirect,
    bool allowReadback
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
                    nodeIndex,
                    hostVisibleDirect,
                    allowReadback)) {
                return false;
            }
            outUploadedCount += (outPrimitives.size() - beforeCount);
        }
    }
    for (std::size_t childIdx : node.children) {
        if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, childIdx, outPrimitives, outUploadedCount, error, hostVisibleDirect, allowReadback)) {
            return false;
        }
    }
    return true;
}

struct PendingVehiclePrimitive {
    const offroad::assets::AssetPrimitive* primitive = nullptr;
    std::array<float, 4> base_color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 16> model_matrix{};
    std::size_t node_index = 0;
    bool double_sided = false;
};

void collectVehiclePrimitivesRecursive(
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::size_t nodeIndex,
    std::vector<PendingVehiclePrimitive>& outPending
) {
    const auto& asset = vehicle.asset();
    if (nodeIndex >= asset.nodes.size()) {
        return;
    }
    const auto& node = asset.nodes[nodeIndex];
    if (node.mesh_index.has_value() && *node.mesh_index < asset.meshes.size()) {
        const auto& mesh = asset.meshes[*node.mesh_index];
        for (const auto& primitive : mesh.primitives) {
            if (primitive.topology != offroad::assets::PrimitiveTopology::Triangles ||
                primitive.vertices.empty() || primitive.indices.empty()) {
                continue;
            }
            PendingVehiclePrimitive item;
            item.primitive = &primitive;
            item.model_matrix = vehicle.nodeWorldMatrix(nodeIndex);
            item.node_index = nodeIndex;
            if (primitive.material_index.has_value() && *primitive.material_index < asset.materials.size()) {
                const auto& mat = asset.materials[*primitive.material_index];
                std::copy(std::begin(mat.base_color_factor), std::end(mat.base_color_factor), item.base_color.begin());
                item.double_sided = mat.double_sided;
            }
            outPending.push_back(item);
        }
    }
    for (std::size_t childIdx : node.children) {
        collectVehiclePrimitivesRecursive(vehicle, childIdx, outPending);
    }
}

bool uploadVehicleBatchedToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool allowReadback
) {
    outUploadedCount = 0;
    std::vector<PendingVehiclePrimitive> pending;
    const auto& asset = vehicle.asset();
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            collectVehiclePrimitivesRecursive(vehicle, rootIdx, pending);
        }
    } else if (!asset.nodes.empty()) {
        collectVehiclePrimitivesRecursive(vehicle, 0, pending);
    }
    if (pending.empty()) {
        error = "Vehicle asset contains no renderable triangle primitives.";
        return false;
    }

    const VkBufferUsageFlags extraUsage = allowReadback
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
        : 0u;
    std::vector<offroad::renderer::BatchedBufferUploadRequest> requests;
    requests.reserve(pending.size() * 2);
    for (const auto& item : pending) {
        const auto vBytes = std::as_bytes(std::span<const offroad::assets::AssetVertex>(item.primitive->vertices));
        const auto iBytes = std::as_bytes(std::span<const std::uint32_t>(item.primitive->indices));
        requests.push_back(offroad::renderer::BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(vBytes.data()), vBytes.size())
        });
        requests.push_back(offroad::renderer::BatchedBufferUploadRequest{
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage,
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(iBytes.data()), iBytes.size())
        });
    }

    auto batchResult = offroad::renderer::VulkanBuffer::createBatchedDeviceLocalWithData(
        device,
        commandPool,
        requests
    );
    if (batchResult.status == offroad::renderer::BufferUploadStatus::SessionFatalInFlight) {
        terminateFatalInFlight(batchResult.error);
    }
    if (batchResult.status != offroad::renderer::BufferUploadStatus::Succeeded ||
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
            fnv1a64(iBytes)
        });
    }
    outUploadedCount = pending.size();
    return true;
}

bool uploadVehicleToGpu(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::size_t& outUploadedCount,
    std::string& error,
    bool hostVisibleDirect,
    bool allowReadback
) {
    if (!hostVisibleDirect) {
        return uploadVehicleBatchedToGpu(
            device,
            commandPool,
            vehicle,
            outPrimitives,
            outUploadedCount,
            error,
            allowReadback
        );
    }

    outUploadedCount = 0;
    const auto& asset = vehicle.asset();
    if (!asset.root_nodes.empty()) {
        for (std::size_t rootIdx : asset.root_nodes) {
            if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, rootIdx, outPrimitives, outUploadedCount, error, true, allowReadback)) {
                return false;
            }
        }
    } else if (!asset.nodes.empty()) {
        if (!uploadVehicleNodeRecursive(device, commandPool, vehicle, 0, outPrimitives, outUploadedCount, error, true, allowReadback)) {
            return false;
        }
    }
    if (outUploadedCount == 0) {
        error = "Vehicle asset contains no renderable triangle primitives.";
        return false;
    }
    return true;
}

bool uploadExhaustPipePrimitives(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const offroad::vehicle::VehicleHierarchy& vehicle,
    const offroad::world::ExhaustSmokeConfig& smokeConfig,
    std::vector<UploadedPrimitive>& outPrimitives,
    std::string& error,
    bool allowReadback
) {
    const auto chassisNodeOpt = vehicle.findNodeIndex("Chassis_Body");
    const std::size_t chassisNodeIdx = chassisNodeOpt.value_or(0);
    if (chassisNodeIdx >= vehicle.asset().nodes.size()) {
        error = "Cannot attach exhaust pipe: missing Chassis_Body node.";
        return false;
    }

    auto normalize3 = [](const std::array<float, 3>& v) {
        const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        const float inv = (len > 1e-5f) ? (1.0f / len) : 1.0f;
        return std::array<float, 3>{v[0] * inv, v[1] * inv, v[2] * inv};
    };
    auto cross3 = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return std::array<float, 3>{
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    };

    const std::array<float, 3> outlet = smokeConfig.exhaust_local_pos;
    const std::array<float, 3> dir = normalize3(smokeConfig.exhaust_local_dir);
    const std::array<float, 3> upRef{0.0f, 1.0f, 0.0f};
    const std::array<float, 3> right = normalize3(cross3(upRef, dir));
    const std::array<float, 3> orthoUp = normalize3(cross3(dir, right));

    constexpr float kPipeLength = 0.52f;
    constexpr float kBoreDepth = 0.18f;
    constexpr float kOuterRadius = 0.036f;
    constexpr float kInnerRadius = 0.028f;
    constexpr std::uint32_t kSegments = 16;
    constexpr float kTwoPi = 6.28318530717958647692f;

    const std::array<float, 3> inlet{
        outlet[0] - dir[0] * kPipeLength,
        outlet[1] - dir[1] * kPipeLength,
        outlet[2] - dir[2] * kPipeLength
    };
    const std::array<float, 3> boreBack{
        outlet[0] - dir[0] * kBoreDepth,
        outlet[1] - dir[1] * kBoreDepth,
        outlet[2] - dir[2] * kBoreDepth
    };

    auto makeVertex = [](const std::array<float, 3>& p, const std::array<float, 3>& n) {
        offroad::assets::AssetVertex v{};
        v.position[0] = p[0];
        v.position[1] = p[1];
        v.position[2] = p[2];
        v.normal[0] = n[0];
        v.normal[1] = n[1];
        v.normal[2] = n[2];
        return v;
    };

    std::vector<offroad::assets::AssetVertex> steelVerts;
    std::vector<std::uint32_t> steelIndices;
    std::vector<offroad::assets::AssetVertex> boreVerts;
    std::vector<std::uint32_t> boreIndices;

    for (std::uint32_t i = 0; i <= kSegments; ++i) {
        const float angle = kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        const float ca = std::cos(angle);
        const float sa = std::sin(angle);
        const std::array<float, 3> radial{
            right[0] * ca + orthoUp[0] * sa,
            right[1] * ca + orthoUp[1] * sa,
            right[2] * ca + orthoUp[2] * sa
        };
        const std::array<float, 3> pIn{
            inlet[0] + radial[0] * kOuterRadius,
            inlet[1] + radial[1] * kOuterRadius,
            inlet[2] + radial[2] * kOuterRadius
        };
        const std::array<float, 3> pOut{
            outlet[0] + radial[0] * kOuterRadius,
            outlet[1] + radial[1] * kOuterRadius,
            outlet[2] + radial[2] * kOuterRadius
        };
        const std::array<float, 3> pRimInner{
            outlet[0] + radial[0] * kInnerRadius,
            outlet[1] + radial[1] * kInnerRadius,
            outlet[2] + radial[2] * kInnerRadius
        };
        const std::array<float, 3> pBoreBack{
            boreBack[0] + radial[0] * kInnerRadius,
            boreBack[1] + radial[1] * kInnerRadius,
            boreBack[2] + radial[2] * kInnerRadius
        };

        // Steel pipe outer cylinder + thick outlet lip
        steelVerts.push_back(makeVertex(pIn, radial));
        steelVerts.push_back(makeVertex(pOut, radial));
        steelVerts.push_back(makeVertex(pOut, dir));
        steelVerts.push_back(makeVertex(pRimInner, dir));

        // Inner dark soot bore
        const std::array<float, 3> negRadial{-radial[0], -radial[1], -radial[2]};
        boreVerts.push_back(makeVertex(pRimInner, negRadial));
        boreVerts.push_back(makeVertex(pBoreBack, negRadial));
    }

    for (std::uint32_t i = 0; i < kSegments; ++i) {
        const std::uint32_t s0 = i * 4;
        const std::uint32_t s1 = (i + 1) * 4;
        steelIndices.insert(steelIndices.end(), {s0, s1, s1 + 1, s0, s1 + 1, s0 + 1});
        steelIndices.insert(steelIndices.end(), {s0 + 2, s1 + 2, s1 + 3, s0 + 2, s1 + 3, s0 + 3});

        const std::uint32_t b0 = i * 2;
        const std::uint32_t b1 = (i + 1) * 2;
        boreIndices.insert(boreIndices.end(), {b0, b0 + 1, b1 + 1, b0, b1 + 1, b1});
    }

    // Inner back cap at boreBack so outlet never shows through
    const std::uint32_t capCenterIdx = static_cast<std::uint32_t>(boreVerts.size());
    boreVerts.push_back(makeVertex(boreBack, dir));
    for (std::uint32_t i = 0; i < kSegments; ++i) {
        boreIndices.insert(boreIndices.end(), {capCenterIdx, i * 2 + 1, (i + 1) * 2 + 1});
    }

    PendingMeshUpload steelPipe{};
    steelPipe.vertices = steelVerts;
    steelPipe.indices = steelIndices;
    steelPipe.base_color = {0.14f, 0.145f, 0.155f, 1.0f};
    steelPipe.double_sided = true;
    steelPipe.vehicle_node_index = chassisNodeIdx;
    steelPipe.model_matrix = vehicle.nodeWorldMatrix(chassisNodeIdx);

    PendingMeshUpload sootBore{};
    sootBore.vertices = boreVerts;
    sootBore.indices = boreIndices;
    sootBore.base_color = {0.015f, 0.015f, 0.018f, 1.0f};
    sootBore.double_sided = true;
    sootBore.vehicle_node_index = chassisNodeIdx;
    sootBore.model_matrix = vehicle.nodeWorldMatrix(chassisNodeIdx);

    std::vector<PendingMeshUpload> pending;
    pending.push_back(std::move(steelPipe));
    pending.push_back(std::move(sootBore));
    return uploadPendingMeshesBatched(device, commandPool, pending, outPrimitives, error, allowReadback);
}

bool verifyBufferReadback(
    offroad::renderer::VulkanDevice& device,
    offroad::renderer::VulkanCommandPool& commandPool,
    const char* label,
    const offroad::renderer::VulkanBuffer& gpuBuffer,
    std::span<const std::byte> expectedBytes
) {
    auto readback = offroad::renderer::VulkanBuffer::readbackBufferData(device, commandPool, gpuBuffer);
    if (readback.status != offroad::renderer::BufferUploadStatus::Succeeded) {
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
    ScopedSceneDescriptors waterDescriptors;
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
    std::optional<offroad::renderer::VulkanSmokePipeline> smokePipeline;
    std::vector<offroad::renderer::VulkanBuffer> smokeVertexBuffers;
    std::optional<offroad::renderer::VulkanGrassPipeline> grassPipeline;
    std::optional<offroad::renderer::VulkanGrassDeformMask> grassDeformMask;
    std::optional<offroad::renderer::VulkanWaterSim> waterSim;
    std::optional<offroad::renderer::VulkanWaterPipeline> waterPipeline;
    std::vector<VkDescriptorSet> waterDescriptorSets;
    std::optional<offroad::renderer::VulkanBuffer> waterVertexBuffer;
    std::optional<offroad::renderer::VulkanBuffer> waterIndexBuffer;
    std::uint32_t waterIndexCount = 0;
    offroad::world::WaterLagoonConfig waterLagoonConfig{};
    double waterVisualTimeSec = 0.0;
    std::optional<offroad::renderer::VulkanBuffer> grassVertexBuffer;
    std::optional<offroad::renderer::VulkanBuffer> grassIndexBuffer;
    std::optional<offroad::renderer::VulkanBuffer> grassInstanceBuffer;
    offroad::world::GrassTuftMeshData grassTuftMesh = offroad::world::buildGrassTuftMeshes();
    offroad::world::GrassField grassField{};
    std::vector<offroad::world::GrassChunkDraw> grassChunkDraws;
    offroad::world::GrassCullStats grassCullStats{};
    std::optional<offroad::renderer::VulkanTrackMask> trackMask;
    offroad::world::TireTrackSystem tireTrackSystem;
    offroad::world::ExhaustSmokeSystem exhaustSmokeSystem;
    offroad::world::WindSystem windSystem;
    std::vector<UploadedPrimitive> uploadedPrimitives;
    std::optional<offroad::vehicle::VehicleHierarchy> vehicle;
    std::optional<offroad::physics::PhysicsWorld> physicsWorld;
    std::optional<offroad::audio::AudioSystem> audioSystem;
    std::array<std::optional<std::size_t>, 4> vehicleWheelNodeIndices{};
    std::string selectedGpuName;
    const auto vertShaderPath = resolveShaderPath("static_mesh.vert.spv");
    const auto fragShaderPath = resolveShaderPath("static_mesh.frag.spv");
    const auto shadowVertShaderPath = resolveShaderPath("shadow_depth.vert.spv");
    const auto overlayVertShaderPath = resolveShaderPath("overlay.vert.spv");
    const auto overlayFragShaderPath = resolveShaderPath("overlay.frag.spv");
    const auto smokeVertShaderPath = resolveShaderPath("smoke.vert.spv");
    const auto smokeFragShaderPath = resolveShaderPath("smoke.frag.spv");
    const auto grassVertShaderPath = resolveShaderPath("grass.vert.spv");
    const auto grassFragShaderPath = resolveShaderPath("grass.frag.spv");
    const auto grassWheelVertShaderPath = resolveShaderPath("grass_wheel_dir.vert.spv");
    const auto grassWheelFragShaderPath = resolveShaderPath("grass_wheel_dir.frag.spv");
    const auto grassBodyVertShaderPath = resolveShaderPath("grass_body_deform.vert.spv");
    const auto grassBodyFragShaderPath = resolveShaderPath("grass_body_deform.frag.spv");
    const auto waterSimVertShaderPath = resolveShaderPath("water_sim.vert.spv");
    const auto waterSimFragShaderPath = resolveShaderPath("water_sim.frag.spv");
    const auto waterVertShaderPath = resolveShaderPath("water.vert.spv");
    const auto waterFragShaderPath = resolveShaderPath("water.frag.spv");
    const auto trackMaskVertShaderPath = resolveShaderPath("track_mask.vert.spv");
    const auto trackMaskFragShaderPath = resolveShaderPath("track_mask.frag.spv");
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

        {
            offroad::renderer::TrackMaskConfig trackMaskConfig;
            trackMaskConfig.frames_in_flight = frameSync->framesInFlight();
            std::string trackMaskError;
            trackMask = offroad::renderer::VulkanTrackMask::createFromFiles(
                *logicalDevice,
                trackMaskVertShaderPath,
                trackMaskFragShaderPath,
                trackMaskConfig,
                trackMaskError
            );
            if (!trackMask) {
                std::cerr << "Error creating track mask: " << trackMaskError << '\n';
                return 1;
            }
            std::cout << "Track Mask: " << trackMask->extent().width << "x"
                      << trackMask->extent().height << " "
                      << trackMask->capabilityReport() << '\n';
        }

        {
            offroad::renderer::GrassDeformMaskConfig deformCfg;
            deformCfg.frames_in_flight = frameSync->framesInFlight();
            std::string deformError;
            grassDeformMask = offroad::renderer::VulkanGrassDeformMask::createFromFiles(
                *logicalDevice,
                grassWheelVertShaderPath,
                grassWheelFragShaderPath,
                grassBodyVertShaderPath,
                grassBodyFragShaderPath,
                deformCfg,
                deformError
            );
            if (!grassDeformMask) {
                std::cerr << "Error creating grass deformation mask: " << deformError << '\n';
                return 1;
            }
        }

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
        std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        bindings[4].binding = 4;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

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
        poolSizes[0] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, framesInFlight * 4};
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

            VkDescriptorImageInfo trackMaskImgInfo{};
            trackMaskImgInfo.sampler = trackMask->sampler();
            trackMaskImgInfo.imageView = trackMask->imageView();
            trackMaskImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo wheelDirImgInfo{};
            wheelDirImgInfo.sampler = grassDeformMask->wheelDirSampler();
            wheelDirImgInfo.imageView = grassDeformMask->wheelDirImageView();
            wheelDirImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo bodyDeformImgInfo{};
            bodyDeformImgInfo.sampler = grassDeformMask->bodySampler();
            bodyDeformImgInfo.imageView = grassDeformMask->bodyImageView();
            bodyDeformImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = sceneUniformBuffers.back().handle();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(offroad::renderer::SceneUniforms);

            std::array<VkWriteDescriptorSet, 5> writes{};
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

            writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[2].dstSet = sceneDescriptorSets[i];
            writes[2].dstBinding = 2;
            writes[2].descriptorCount = 1;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[2].pImageInfo = &trackMaskImgInfo;

            writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3].dstSet = sceneDescriptorSets[i];
            writes[3].dstBinding = 3;
            writes[3].descriptorCount = 1;
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[3].pImageInfo = &wheelDirImgInfo;

            writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[4].dstSet = sceneDescriptorSets[i];
            writes[4].dstBinding = 4;
            writes[4].descriptorCount = 1;
            writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[4].pImageInfo = &bodyDeformImgInfo;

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

        constexpr std::size_t kMaxOverlayVertices = 262144;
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

        offroad::renderer::SmokePipelineConfig smokeConfig;
        smokeConfig.color_format = swapchain->imageFormat();
        smokeConfig.depth_format = depthImage->format();
        smokePipeline = offroad::renderer::VulkanSmokePipeline::createFromFiles(
            logicalDevice->handle(),
            smokeVertShaderPath,
            smokeFragShaderPath,
            smokeConfig,
            pipelineError
        );
        if (!smokePipeline) {
            std::cerr << "Error creating smoke pipeline: " << pipelineError << '\n';
            return 1;
        }

        offroad::renderer::GrassPipelineConfig grassConfig;
        grassConfig.color_format = swapchain->imageFormat();
        grassConfig.depth_format = depthImage->format();
        grassConfig.descriptor_set_layout = sceneDescriptors.layout;
        grassPipeline = offroad::renderer::VulkanGrassPipeline::createFromFiles(
            logicalDevice->handle(),
            grassVertShaderPath,
            grassFragShaderPath,
            grassConfig,
            pipelineError
        );
        if (!grassPipeline) {
            std::cerr << "Error creating grass pipeline: " << pipelineError << '\n';
            return 1;
        }

        std::string waterSimError;
        waterSim = offroad::renderer::VulkanWaterSim::createFromFiles(
            *logicalDevice,
            waterSimVertShaderPath,
            waterSimFragShaderPath,
            offroad::renderer::makeWaterSimConfig(waterLagoonConfig),
            waterSimError
        );
        if (!waterSim) {
            std::cerr << "Error creating water sim: " << waterSimError << '\n';
            return 1;
        }

        waterDescriptors.device = logicalDevice->handle();
        std::array<VkDescriptorSetLayoutBinding, 3> waterBindings{};
        waterBindings[0].binding = 0;
        waterBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[0].descriptorCount = 1;
        waterBindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        waterBindings[1].binding = 1;
        waterBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        waterBindings[1].descriptorCount = 1;
        waterBindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        waterBindings[2].binding = 2;
        waterBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        waterBindings[2].descriptorCount = 1;
        waterBindings[2].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo waterDslInfo{};
        waterDslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        waterDslInfo.bindingCount = static_cast<std::uint32_t>(waterBindings.size());
        waterDslInfo.pBindings = waterBindings.data();
        if (vkCreateDescriptorSetLayout(logicalDevice->handle(), &waterDslInfo, nullptr, &waterDescriptors.layout) != VK_SUCCESS) {
            std::cerr << "Error: vkCreateDescriptorSetLayout failed for water.\n";
            return 1;
        }

        std::array<VkDescriptorPoolSize, 2> waterPoolSizes{};
        waterPoolSizes[0] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, framesInFlight * 2};
        waterPoolSizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, framesInFlight};

        VkDescriptorPoolCreateInfo waterPoolInfo{};
        waterPoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        waterPoolInfo.maxSets = framesInFlight;
        waterPoolInfo.poolSizeCount = static_cast<std::uint32_t>(waterPoolSizes.size());
        waterPoolInfo.pPoolSizes = waterPoolSizes.data();
        if (vkCreateDescriptorPool(logicalDevice->handle(), &waterPoolInfo, nullptr, &waterDescriptors.pool) != VK_SUCCESS) {
            std::cerr << "Error: vkCreateDescriptorPool failed for water.\n";
            return 1;
        }

        std::vector<VkDescriptorSetLayout> waterSetLayouts(framesInFlight, waterDescriptors.layout);
        VkDescriptorSetAllocateInfo waterAllocInfo{};
        waterAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        waterAllocInfo.descriptorPool = waterDescriptors.pool;
        waterAllocInfo.descriptorSetCount = framesInFlight;
        waterAllocInfo.pSetLayouts = waterSetLayouts.data();
        waterDescriptorSets.resize(framesInFlight, VK_NULL_HANDLE);
        if (vkAllocateDescriptorSets(logicalDevice->handle(), &waterAllocInfo, waterDescriptorSets.data()) != VK_SUCCESS) {
            std::cerr << "Error: vkAllocateDescriptorSets failed for water.\n";
            return 1;
        }

        for (std::uint32_t i = 0; i < framesInFlight; ++i) {
            VkDescriptorImageInfo shadowImgInfo{shadowMap->sampler(), shadowMap->imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo uboInfo{sceneUniformBuffers[i].handle(), 0, sizeof(offroad::renderer::SceneUniforms)};
            VkDescriptorImageInfo waveImgInfo{waterSim->waveSampler(), waterSim->waveImageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

            std::array<VkWriteDescriptorSet, 3> wWrites{};
            wWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shadowImgInfo, nullptr, nullptr};
            wWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
            wWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, waterDescriptorSets[i], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &waveImgInfo, nullptr, nullptr};
            vkUpdateDescriptorSets(logicalDevice->handle(), static_cast<std::uint32_t>(wWrites.size()), wWrites.data(), 0, nullptr);
        }

        offroad::renderer::WaterPipelineConfig waterConfig;
        waterConfig.color_format = swapchain->imageFormat();
        waterConfig.depth_format = depthImage->format();
        waterConfig.descriptor_set_layout = waterDescriptors.layout;
        waterPipeline = offroad::renderer::VulkanWaterPipeline::createFromFiles(
            logicalDevice->handle(),
            waterVertShaderPath,
            waterFragShaderPath,
            waterConfig,
            pipelineError
        );
        if (!waterPipeline) {
            std::cerr << "Error creating water pipeline: " << pipelineError << '\n';
            return 1;
        }

        const VkDeviceSize smokeBufferBytes = static_cast<VkDeviceSize>(
            offroad::renderer::VulkanSmokePipeline::kMaxSmokeVertices *
            sizeof(offroad::renderer::SmokeVertex)
        );
        smokeVertexBuffers.reserve(frameSync->framesInFlight());
        for (std::uint32_t i = 0; i < frameSync->framesInFlight(); ++i) {
            std::string smokeBufError;
            auto vb = offroad::renderer::VulkanBuffer::create(
                *logicalDevice,
                smokeBufferBytes,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                smokeBufError
            );
            if (!vb) {
                std::cerr << "Error creating smoke vertex buffer: " << smokeBufError << '\n';
                return 1;
            }
            smokeVertexBuffers.push_back(std::move(*vb));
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
                uploadError,
                cli.verify_buffer_readback)) {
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
        const std::size_t terrainPrimIdx = uploadedPrimitives.size();
        if (!uploadIndexedMeshToGpu(
                *logicalDevice,
                *commandPool,
                terrainMesh->vertices,
                terrainMesh->indices,
                terrainBaseColor,
                terrainIdentity,
                uploadedPrimitives,
                terrainUploadError,
                std::nullopt,
                false,
                false,
                cli.verify_buffer_readback)) {
            std::cerr << "Error uploading procedural terrain: " << terrainUploadError << '\n';
            return 1;
        }
        uploadedPrimitives[terrainPrimIdx].is_terrain = true;

        grassField = offroad::world::generateGrassField(*terrainData);
        if (!grassField.instances.empty() &&
            !grassTuftMesh.vertices.empty() &&
            !grassTuftMesh.indices.empty()) {
            auto toBytes = [](auto spanData) {
                const auto raw = std::as_bytes(spanData);
                return std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t*>(raw.data()),
                    raw.size()
                );
            };
            auto vbUpload = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                toBytes(std::span<const offroad::world::GrassVertex>(grassTuftMesh.vertices))
            );
            auto ibUpload = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                toBytes(std::span<const std::uint32_t>(grassTuftMesh.indices))
            );
            auto instUpload = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                toBytes(std::span<const offroad::world::GrassInstance>(grassField.instances))
            );
            if (vbUpload.status == offroad::renderer::BufferUploadStatus::Succeeded &&
                ibUpload.status == offroad::renderer::BufferUploadStatus::Succeeded &&
                instUpload.status == offroad::renderer::BufferUploadStatus::Succeeded &&
                vbUpload.buffer && ibUpload.buffer && instUpload.buffer) {
                grassVertexBuffer = std::move(*vbUpload.buffer);
                grassIndexBuffer = std::move(*ibUpload.buffer);
                grassInstanceBuffer = std::move(*instUpload.buffer);
                std::cout << "Grass Field: " << grassField.instances.size()
                          << " tufts across " << grassField.chunks.size() << " chunks\n";
            } else {
                std::cerr << "Warning: Grass GPU buffer upload failed; continuing without 3D grass.\n";
            }
        }
        std::cout << "Uploaded procedural terrain ("
                  << terrainMesh->vertices.size() << " vertices, "
                  << terrainMesh->indices.size() << " indices) as 1 mesh.\n";

        waterLagoonConfig = terrainData->config.lagoon;
        if (waterLagoonConfig.enabled) {
            std::string waterMeshError;
            const auto waterMesh = offroad::world::buildWaterMesh(*terrainData, waterLagoonConfig, 128, waterMeshError);
            if (!waterMesh) {
                std::cerr << "Error building water mesh: " << waterMeshError << '\n';
                return 1;
            }
            const auto wVbBytes = std::as_bytes(std::span<const offroad::world::WaterVertex>(waterMesh->vertices));
            auto wVbRes = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(wVbBytes.data()), wVbBytes.size())
            );
            if (wVbRes.status != offroad::renderer::BufferUploadStatus::Succeeded || !wVbRes.buffer) {
                std::cerr << "Error uploading water vertex buffer: " << wVbRes.error << '\n';
                return 1;
            }
            const auto wIbBytes = std::as_bytes(std::span<const std::uint32_t>(waterMesh->indices));
            auto wIbRes = offroad::renderer::VulkanBuffer::createDeviceLocalWithData(
                *logicalDevice,
                *commandPool,
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(wIbBytes.data()), wIbBytes.size())
            );
            if (wIbRes.status != offroad::renderer::BufferUploadStatus::Succeeded || !wIbRes.buffer) {
                std::cerr << "Error uploading water index buffer: " << wIbRes.error << '\n';
                return 1;
            }
            waterVertexBuffer = std::move(*wVbRes.buffer);
            waterIndexBuffer = std::move(*wIbRes.buffer);
            waterIndexCount = static_cast<std::uint32_t>(waterMesh->indices.size());
        }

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
        constexpr float kInitialDropHeight = 1.5f;
        const float terrainHeightAtVehicle = terrainData->sampleHeight(kVehicleStartX, kVehicleStartZ);
        const float wheelMinLocalY = vehicle->computeMainWheelsMinY().value_or(0.0f);
        const std::array<float, 3> vehicleRootPos{
            kVehicleStartX,
            terrainHeightAtVehicle - wheelMinLocalY + kInitialDropHeight,
            kVehicleStartZ
        };
        vehicle->setRootPosition(vehicleRootPos);
        vehicle->updateWorldTransforms();

        std::string physicsError;
        offroad::physics::PhysicsConfig physicsConfig{};
        physicsWorld = offroad::physics::PhysicsWorld::create(physicsConfig, physicsError);
        if (!physicsWorld) {
            std::cerr << "Error initializing physics world: " << physicsError << '\n';
            return 1;
        }
        if (!physicsWorld->createTerrainCollider(*terrainData, physicsError)) {
            std::cerr << "Error creating physics terrain collider: " << physicsError << '\n';
            return 1;
        }
        offroad::physics::VehicleSuspensionConfig vehiclePhysConfig{};
        vehiclePhysConfig.chassis.initial_position = vehicleRootPos;

        vehicleWheelNodeIndices = {
            vehicle->findNodeIndex("Wheel_FL"),
            vehicle->findNodeIndex("Wheel_FR"),
            vehicle->findNodeIndex("Wheel_RL"),
            vehicle->findNodeIndex("Wheel_RR")
        };
        for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
            if (vehicleWheelNodeIndices[w].has_value()) {
                const auto& node = vehicle->asset().nodes[*vehicleWheelNodeIndices[w]];
                const auto localMat = offroad::assets::toLocalMatrix(node.transform);
                // Attach suspension 0.29 m above the GLB wheel hub so equilibrium sag aligns with GLB ride height.
                vehiclePhysConfig.wheels[w].attachment_position = {
                    localMat[12],
                    localMat[13] + 0.29f,
                    localMat[14]
                };
            }
        }

        if (!physicsWorld->createSuspendedVehicle(vehiclePhysConfig, physicsError)) {
            std::cerr << "Error creating physics suspended vehicle: " << physicsError << '\n';
            return 1;
        }
        vehicle->setRootMatrix(physicsWorld->chassisWorldMatrix());
        for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
            if (vehicleWheelNodeIndices[w].has_value()) {
                vehicle->setNodeWorldMatrixOverride(
                    *vehicleWheelNodeIndices[w],
                    physicsWorld->wheelWorldMatrix(w)
                );
            }
        }
        vehicle->updateWorldTransforms();
        physicsWorld->setTireTrackSystem(&tireTrackSystem);
        if (waterLagoonConfig.enabled) {
            offroad::physics::WaterPhysicsConfig wpCfg{};
            wpCfg.enabled = true;
            wpCfg.water_level_y = waterLagoonConfig.water_level_y;
            wpCfg.world_min_x = waterLagoonConfig.world_min_x;
            wpCfg.world_min_z = waterLagoonConfig.world_min_z;
            wpCfg.world_size_x = waterLagoonConfig.world_size_x;
            wpCfg.world_size_z = waterLagoonConfig.world_size_z;
            physicsWorld->setWaterPhysicsConfig(wpCfg);
        }

        {
            offroad::audio::AudioSystemConfig audioConfig{};
            audioConfig.mode = offroad::audio::EngineAudioMode::SampledWithSynthFallback;
            audioConfig.clip_paths.idle_main_wav = resolveBaseRelativePath(
                std::filesystem::path("assets") / "audio" / "diesel_candidate03_loop_81p5-87s.wav"
            );
            audioConfig.clip_paths.idle_alt_wav = resolveBaseRelativePath(
                std::filesystem::path("assets") / "audio" / "drive2_01_idle_0-6s.wav"
            );
            audioConfig.clip_paths.accel_wav = resolveBaseRelativePath(
                std::filesystem::path("assets") / "audio" / "drive2_acceleration_candidate_09-16s.wav"
            );
            audioConfig.clip_paths.sustained_load_wav = resolveBaseRelativePath(
                std::filesystem::path("assets") / "audio" / "diesel_sustained_load_loop.wav"
            );

            std::string audioError;
            audioSystem = offroad::audio::AudioSystem::create(audioConfig, audioError);
            if (!audioSystem) {
                std::cerr << "Warning: audio initialization failed (" << audioError
                          << "); continuing without audio.\n";
            } else {
                std::cout << "Audio: source="
                          << (audioSystem->isUsingSampledEngine() ? "Sampled" : "SynthFallback")
                          << " backend=" << audioSystem->backendName()
                          << " rate=" << audioSystem->sampleRate() << " Hz"
                          << " channels=" << audioSystem->channels()
                          << " detail=[" << audioSystem->audioSourceSummary() << "]\n";
            }
        }

        std::size_t vehiclePrimitiveCount = 0;
        std::string vehicleUploadError;
        const std::size_t vehicleFirstPrimIdx = uploadedPrimitives.size();
        if (!uploadVehicleToGpu(
                *logicalDevice,
                *commandPool,
                *vehicle,
                uploadedPrimitives,
                vehiclePrimitiveCount,
                vehicleUploadError,
                cli.vehicle_host_visible,
                cli.verify_buffer_readback)) {
            std::cerr << "Error uploading vehicle asset '" << vehicleAssetPath << "': "
                      << vehicleUploadError << '\n';
            return 1;
        }
        if (!uploadExhaustPipePrimitives(
                *logicalDevice,
                *commandPool,
                *vehicle,
                exhaustSmokeSystem.config(),
                uploadedPrimitives,
                vehicleUploadError,
                cli.verify_buffer_readback)) {
            std::cerr << "Error uploading exhaust pipe geometry: " << vehicleUploadError << '\n';
            return 1;
        }

        const char* uploadModeLabel = cli.vehicle_host_visible
            ? "host_visible_direct (--vehicle-host-visible)"
            : "device_local_batched (default)";

        std::cout << "Vehicle Diagnostics:\n"
                  << "  asset_path:     " << vehicleAssetPath << '\n'
                  << "  nodes:          " << vehicleNodeCount << '\n'
                  << "  meshes:         " << vehicleMeshCount << '\n'
                  << "  materials:      " << vehicleMaterialCount << '\n'
                  << "  primitives:     " << vehiclePrimitiveCount << '\n'
                  << "  upload_mode:    " << uploadModeLabel << '\n'
                  << "  world_position: [" << vehicleRootPos[0] << ", "
                  << vehicleRootPos[1] << ", " << vehicleRootPos[2] << "]\n"
                  << "  forward:        [0, 0, -1] (engine -Z)\n"
                  << "Physics Diagnostics:\n"
                  << "  fixed_dt:       " << physicsConfig.fixed_timestep_seconds << " s\n"
                  << "  max_substeps:   " << physicsConfig.max_substeps_per_frame << '\n'
                  << "  chassis_mass:   " << vehiclePhysConfig.chassis.mass_kg << " kg\n"
                  << "  chassis_box:    [" << (vehiclePhysConfig.chassis.half_extents[0] * 2.0f) << ", "
                  << (vehiclePhysConfig.chassis.half_extents[1] * 2.0f) << ", "
                  << (vehiclePhysConfig.chassis.half_extents[2] * 2.0f) << "] m\n"
                  << "  wheels:         " << physicsWorld->wheelCount()
                  << " (r=" << vehiclePhysConfig.wheels[0].radius
                  << " m, w=" << vehiclePhysConfig.wheels[0].width
                  << " m, travel=[" << vehiclePhysConfig.wheels[0].suspension_min_length
                  << ", " << vehiclePhysConfig.wheels[0].suspension_max_length << "] m)\n"
                  << "Render State Diagnostics:\n"
                  << "  depth_format:   " << offroad::renderer::formatVkFormat(depthImage->format()) << '\n'
                  << "  depth_extent:   " << offroad::renderer::formatExtent2D(depthImage->extent()) << '\n'
                  << "  depth_aspect:   0x" << std::hex << depthImage->aspectMask() << std::dec << '\n'
                  << "  color_format:   " << offroad::renderer::formatVkFormat(swapchain->imageFormat()) << '\n'
                  << "  cull_mode:      VK_CULL_MODE_BACK_BIT\n"
                  << "  front_face:     VK_FRONT_FACE_COUNTER_CLOCKWISE\n";

        if (cli.verify_buffer_readback) {
            std::cout << "Buffer Readback Verification:\n";
            bool allMatched = true;
            allMatched &= verifyBufferReadback(
                *logicalDevice,
                *commandPool,
                "Terrain.VB",
                uploadedPrimitives[terrainPrimIdx].vertex_buffer,
                std::as_bytes(std::span<const offroad::assets::AssetVertex>(terrainMesh->vertices))
            );
            allMatched &= verifyBufferReadback(
                *logicalDevice,
                *commandPool,
                "Terrain.IB",
                uploadedPrimitives[terrainPrimIdx].index_buffer,
                std::as_bytes(std::span<const std::uint32_t>(terrainMesh->indices))
            );

            std::vector<PendingVehiclePrimitive> expectedVehiclePrims;
            if (!vehicle->asset().root_nodes.empty()) {
                for (std::size_t rootIdx : vehicle->asset().root_nodes) {
                    collectVehiclePrimitivesRecursive(*vehicle, rootIdx, expectedVehiclePrims);
                }
            } else if (!vehicle->asset().nodes.empty()) {
                collectVehiclePrimitivesRecursive(*vehicle, 0, expectedVehiclePrims);
            }

            std::size_t smallIdx = 0;
            std::size_t largeIdx = 0;
            std::optional<std::size_t> wheelFlIdx;
            for (std::size_t i = 0; i < expectedVehiclePrims.size(); ++i) {
                const auto vSize = expectedVehiclePrims[i].primitive->vertices.size();
                if (vSize < expectedVehiclePrims[smallIdx].primitive->vertices.size()) {
                    smallIdx = i;
                }
                if (vSize > expectedVehiclePrims[largeIdx].primitive->vertices.size()) {
                    largeIdx = i;
                }
                const auto ni = expectedVehiclePrims[i].node_index;
                if (!wheelFlIdx.has_value() && ni < vehicle->asset().nodes.size() &&
                    vehicle->asset().nodes[ni].name == "Wheel_FL") {
                    wheelFlIdx = i;
                }
            }

            auto checkVehiclePrim = [&](const char* tag, std::size_t idx) {
                if (idx >= expectedVehiclePrims.size() ||
                    vehicleFirstPrimIdx + idx >= uploadedPrimitives.size()) {
                    return;
                }
                const auto& exp = expectedVehiclePrims[idx];
                const auto& gpu = uploadedPrimitives[vehicleFirstPrimIdx + idx];
                const std::string nodeName = (exp.node_index < vehicle->asset().nodes.size())
                    ? vehicle->asset().nodes[exp.node_index].name
                    : std::string("<unknown>");
                const std::string vbLabel = std::string(tag) + "(" + nodeName + ").VB";
                const std::string ibLabel = std::string(tag) + "(" + nodeName + ").IB";
                allMatched &= verifyBufferReadback(
                    *logicalDevice,
                    *commandPool,
                    vbLabel.c_str(),
                    gpu.vertex_buffer,
                    std::as_bytes(std::span<const offroad::assets::AssetVertex>(exp.primitive->vertices))
                );
                allMatched &= verifyBufferReadback(
                    *logicalDevice,
                    *commandPool,
                    ibLabel.c_str(),
                    gpu.index_buffer,
                    std::as_bytes(std::span<const std::uint32_t>(exp.primitive->indices))
                );
            };

            checkVehiclePrim("DefenderSmall", smallIdx);
            checkVehiclePrim("DefenderLarge", largeIdx);
            if (wheelFlIdx.has_value()) {
                checkVehiclePrim("DefenderWheel", *wheelFlIdx);
            }
            std::cout << "  readback_summary: " << (allMatched ? "ALL_MATCH" : "MISMATCH_DETECTED") << '\n';
        }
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
            grassPipeline.reset();
            waterPipeline.reset();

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

            offroad::renderer::GrassPipelineConfig grassConfig;
            grassConfig.color_format = swapchain->imageFormat();
            grassConfig.depth_format = depthImage->format();
            grassConfig.descriptor_set_layout = sceneDescriptors.layout;
            grassPipeline = offroad::renderer::VulkanGrassPipeline::createFromFiles(
                logicalDevice->handle(),
                grassVertShaderPath,
                grassFragShaderPath,
                grassConfig,
                pipelineError
            );
            if (!grassPipeline) {
                std::cerr << "Error: " << pipelineError << '\n';
                return false;
            }

            offroad::renderer::WaterPipelineConfig waterConfig;
            waterConfig.color_format = swapchain->imageFormat();
            waterConfig.depth_format = depthImage->format();
            waterConfig.descriptor_set_layout = waterDescriptors.layout;
            waterPipeline = offroad::renderer::VulkanWaterPipeline::createFromFiles(
                logicalDevice->handle(),
                waterVertShaderPath,
                waterFragShaderPath,
                waterConfig,
                pipelineError
            );
            if (!waterPipeline) {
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

    const auto initialFreeFlyCamera = offroad::renderer::FreeFlyCamera::fromLookAt(
        {4.44f, 2.898f, 8.94f},
        {6.0f, 1.0f, 4.0f},
        {0.0f, 1.0f, 0.0f}
    );
    offroad::renderer::SceneCameraController camera(initialFreeFlyCamera);
    auto lastFrameTime = std::chrono::steady_clock::now();
    offroad::renderer::FpsCounter fpsCounter;
    constexpr std::size_t kMaxOverlayVertices = 262144;
    std::vector<offroad::renderer::OverlayVertex> overlayVertices(kMaxOverlayVertices);
    std::array<char, 2048> overlayTextBuf{};
    std::size_t overlayVertexCount = 0;
    std::uint32_t lastOverlayFps = std::numeric_limits<std::uint32_t>::max();
    bool lastOverlayHasSample = false;
    bool lastOverlayPaused = true;
    constexpr bool kDefaultShowSuspensionDiagnostics = true;
    bool showSuspensionDiagnostics = kDefaultShowSuspensionDiagnostics;
    bool lastOverlayDiag = showSuspensionDiagnostics;
    bool lastOverlayPlacement = physicsWorld ? physicsWorld->isPlacementModeActive() : false;
    auto lastOverlayCamMode = camera.mode();
    auto lastDiagRefreshTime = std::chrono::steady_clock::now();
    constexpr auto kDiagRefreshInterval = std::chrono::milliseconds(125);
    int lastHudGear = 0;
    std::uint32_t lastHudSpeedKmh = 0;
    bool lastHudParkingBrake = false;
    std::uint32_t lastHudViewportW = 0;
    std::uint32_t lastHudViewportH = 0;

    auto rebuildOverlayVertices = [&](bool hasSample, std::uint32_t fpsValue, bool isPaused, bool showDiag, bool showPlacement) {
        const char* simStatus = isPaused ? "SIMULATION PAUSED" : "SIMULATION RUNNING";
        int written = hasSample
            ? std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "GPU: %s\nFPS: %u\n%s | CAM: %s (C)",
                selectedGpuName.c_str(),
                fpsValue,
                simStatus,
                camera.modeLabel()
            )
            : std::snprintf(
                overlayTextBuf.data(),
                overlayTextBuf.size(),
                "GPU: %s\nFPS: --\n%s | CAM: %s (C)",
                selectedGpuName.c_str(),
                simStatus,
                camera.modeLabel()
            );
        std::size_t textLen = (written > 0)
            ? std::min(static_cast<std::size_t>(written), overlayTextBuf.size() - 1)
            : 0;

        if (showPlacement && physicsWorld && textLen + 1 < overlayTextBuf.size()) {
            const auto pos = physicsWorld->chassisPosition();
            const int placeWritten = std::snprintf(
                overlayTextBuf.data() + textLen,
                overlayTextBuf.size() - textLen,
                "\n\nVEHICLE PLACEMENT MODE (F4)\n"
                "KP4/KP6: X | KP8/KP2: Z | KP7/KP9: Y | KP1/KP3: Yaw\n"
                "POS X=%.2fm Y=%.2fm Z=%.2fm",
                pos[0], pos[1], pos[2]
            );
            if (placeWritten > 0) {
                textLen = std::min(
                    textLen + static_cast<std::size_t>(placeWritten),
                    overlayTextBuf.size() - 1
                );
            }
        }

        if (showDiag && physicsWorld) {
            const auto t = physicsWorld->vehicleTelemetry();
            if (t.valid && textLen + 1 < overlayTextBuf.size()) {
                std::array<char, 24> longSlopeBuf{};
                std::array<char, 24> latSlopeBuf{};
                if (t.terrain_slope.longitudinal_valid) {
                    std::snprintf(longSlopeBuf.data(), longSlopeBuf.size(), "%+.1fdeg", t.terrain_slope.longitudinal_deg);
                } else {
                    std::snprintf(longSlopeBuf.data(), longSlopeBuf.size(), "N/A");
                }
                if (t.terrain_slope.lateral_valid) {
                    std::snprintf(latSlopeBuf.data(), latSlopeBuf.size(), "%+.1fdeg", t.terrain_slope.lateral_deg);
                } else {
                    std::snprintf(latSlopeBuf.data(), latSlopeBuf.size(), "N/A");
                }
                std::array<char, 8> gearBuf{};
                if (t.current_gear < 0) {
                    std::snprintf(gearBuf.data(), gearBuf.size(), "R");
                } else if (t.current_gear == 0) {
                    std::snprintf(gearBuf.data(), gearBuf.size(), "N");
                } else {
                    std::snprintf(gearBuf.data(), gearBuf.size(), "D%d", t.current_gear);
                }
                std::array<char, 16> comHeightBuf{};
                if (t.com_height_valid) {
                    std::snprintf(comHeightBuf.data(), comHeightBuf.size(), "%.2fm", t.com_height_above_ground_m);
                } else {
                    std::snprintf(comHeightBuf.data(), comHeightBuf.size(), "N/A");
                }

                const int diagWritten = std::snprintf(
                    overlayTextBuf.data() + textLen,
                    overlayTextBuf.size() - textLen,
                    "\n\nSUSPENSION DIAGNOSTICS (F3)\n"
                    "%s len=%.3fm comp=%.0f%% vel=%+.2fm/s F=%6.0fN w=%+5.1fr/s %s\n"
                    "%s len=%.3fm comp=%.0f%% vel=%+.2fm/s F=%6.0fN w=%+5.1fr/s %s\n"
                    "%s len=%.3fm comp=%.0f%% vel=%+.2fm/s F=%6.0fN w=%+5.1fr/s %s\n"
                    "%s len=%.3fm comp=%.0f%% vel=%+.2fm/s F=%6.0fN w=%+5.1fr/s %s\n"
                    "SLIP FL(%.2f,%.1fd) FR(%.2f,%.1fd) RL(%.2f,%.1fd) RR(%.2f,%.1fd)\n"
                    "CHASSIS v=%.2fm/s vy=%+.2fm/s\n"
                    "ATTITUDE: pitch=%+.1fdeg roll=%+.1fdeg rollRate=%+.1fdeg/s\n"
                    "DYN: comH=%s latA=%+.2fm/s2 (%+.2fg)\n"
                    "TERRAIN: longitudinal=%s lateral=%s\n"
                    "DRIVE thr=%.2f brk=%.2f hb=%.0f gear=%s rpm=%.0f\n"
                    "STEER in=%+.2f FL=%+.1fdeg FR=%+.1fdeg\n"
                    "GRASS chunks=%u tufts=%u tris=%u LOD(%u/%u/%u)\n"
                    "WIND dir=(%+.2f,%+.2f) base=%.2fm/s gust=%.2fm/s eff=%.2fm/s",
                    t.wheels[0].label, t.wheels[0].suspension_length_m, t.wheels[0].compression_norm * 100.0f,
                    t.wheels[0].suspension_velocity_mps, t.wheels[0].spring_force_n, t.wheels[0].angular_velocity_rad_s, t.wheels[0].has_contact ? "HIT" : "AIR",
                    t.wheels[1].label, t.wheels[1].suspension_length_m, t.wheels[1].compression_norm * 100.0f,
                    t.wheels[1].suspension_velocity_mps, t.wheels[1].spring_force_n, t.wheels[1].angular_velocity_rad_s, t.wheels[1].has_contact ? "HIT" : "AIR",
                    t.wheels[2].label, t.wheels[2].suspension_length_m, t.wheels[2].compression_norm * 100.0f,
                    t.wheels[2].suspension_velocity_mps, t.wheels[2].spring_force_n, t.wheels[2].angular_velocity_rad_s, t.wheels[2].has_contact ? "HIT" : "AIR",
                    t.wheels[3].label, t.wheels[3].suspension_length_m, t.wheels[3].compression_norm * 100.0f,
                    t.wheels[3].suspension_velocity_mps, t.wheels[3].spring_force_n, t.wheels[3].angular_velocity_rad_s, t.wheels[3].has_contact ? "HIT" : "AIR",
                    t.wheels[0].longitudinal_slip, t.wheels[0].lateral_slip_deg,
                    t.wheels[1].longitudinal_slip, t.wheels[1].lateral_slip_deg,
                    t.wheels[2].longitudinal_slip, t.wheels[2].lateral_slip_deg,
                    t.wheels[3].longitudinal_slip, t.wheels[3].lateral_slip_deg,
                    t.chassis_speed_mps, t.chassis_vertical_velocity_mps,
                    t.chassis_pitch_deg, t.chassis_roll_deg, t.roll_angular_velocity_deg_s,
                    comHeightBuf.data(), t.lateral_acceleration_mps2, t.lateral_acceleration_g,
                    longSlopeBuf.data(), latSlopeBuf.data(),
                    t.throttle_input, t.brake_input, t.hand_brake_input, gearBuf.data(), t.engine_rpm,
                    t.steering_input, t.wheels[0].steer_angle_deg, t.wheels[1].steer_angle_deg,
                    grassCullStats.visible_chunks, grassCullStats.visible_tufts, grassCullStats.visible_triangles,
                    grassCullStats.lod0_chunks, grassCullStats.lod1_chunks, grassCullStats.lod2_chunks,
                    windSystem.state().direction_xz[0], windSystem.state().direction_xz[1],
                    windSystem.state().base_speed_mps, windSystem.state().gust_strength_mps,
                    windSystem.state().effective_speed_mps
                );
                if (diagWritten > 0) {
                    textLen = std::min(
                        textLen + static_cast<std::size_t>(diagWritten),
                        overlayTextBuf.size() - 1
                    );
                }
            }
        }

        const offroad::renderer::OverlayTextStyle overlayStyle{};
        overlayVertexCount = offroad::renderer::buildOverlayTextVertices(
            std::string_view(overlayTextBuf.data(), textLen),
            overlayStyle,
            overlayVertices
        );
        int hudGear = 0;
        float hudSpeedMps = 0.0f;
        bool hudParkingBrake = false;
        if (physicsWorld) {
            hudParkingBrake = physicsWorld->handBrakeInput() >= 0.5f;
            const auto vtHud = physicsWorld->vehicleTelemetry();
            if (vtHud.valid) {
                hudGear = vtHud.current_gear;
                hudSpeedMps = vtHud.chassis_speed_mps;
            }
        }
        const auto hudExtent = swapchain->extent();
        offroad::renderer::appendVehicleInstrumentHudVertices(
            hudGear,
            hudSpeedMps,
            static_cast<float>(hudExtent.width),
            static_cast<float>(hudExtent.height),
            overlayVertices,
            overlayVertexCount,
            hudParkingBrake
        );
        lastHudGear = hudGear;
        lastHudSpeedKmh = offroad::renderer::speedMpsToKmhRounded(hudSpeedMps);
        lastHudParkingBrake = hudParkingBrake;
        lastHudViewportW = hudExtent.width;
        lastHudViewportH = hudExtent.height;
        lastOverlayHasSample = hasSample;
        lastOverlayFps = fpsValue;
        lastOverlayPaused = isPaused;
        lastOverlayDiag = showDiag;
        lastOverlayPlacement = showPlacement;
        lastOverlayCamMode = camera.mode();
    };
    rebuildOverlayVertices(
        false,
        0,
        physicsWorld ? physicsWorld->isPaused() : true,
        showSuspensionDiagnostics,
        lastOverlayPlacement
    );
    bool loggedInitialVehicleDraws = false;
    std::uint32_t tracedFrames = 0;
    bool framePacingDiagEnabled = cli.frame_pacing_diag;
    FramePacingTracker framePacingTracker{};
    frameExecutor->setTimingEnabled(framePacingDiagEnabled);
    if (framePacingDiagEnabled) {
        std::cout << "[FramePacing] diagnostics ENABLED (press F8 to toggle)\n";
    }
    std::vector<offroad::renderer::StaticMeshDrawCommand> drawCommands;
    drawCommands.reserve(uploadedPrimitives.size());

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

        if (window->consumePauseToggleRequested() && physicsWorld) {
            physicsWorld->togglePaused();
        }
        if (window->consumeDiagnosticOverlayToggleRequested()) {
            showSuspensionDiagnostics = !showSuspensionDiagnostics;
        }
        if (window->consumePlacementModeToggleRequested() && physicsWorld) {
            physicsWorld->togglePlacementMode();
        }
        if (window->consumeCameraModeToggleRequested()) {
            camera.toggleMode();
        }
        if (window->consumeFramePacingDiagToggleRequested()) {
            framePacingDiagEnabled = !framePacingDiagEnabled;
            framePacingTracker.reset();
            frameExecutor->setTimingEnabled(framePacingDiagEnabled);
            std::cout << "[FramePacing] diagnostics "
                      << (framePacingDiagEnabled ? "ENABLED" : "DISABLED")
                      << " (press F8 to toggle)\n";
        }
        if (window->consumeHandbrakeToggleRequested() && physicsWorld) {
            if (!physicsWorld->hasStartedSimulation()) {
                physicsWorld->setPaused(false);
            } else if (!physicsWorld->isPaused()) {
                physicsWorld->toggleHandBrake();
            }
        }
        bool sceneReset = false;
        if (window->consumeSceneResetRequested() && physicsWorld) {
            std::string resetError;
            if (!physicsWorld->resetScene(resetError)) {
                std::cerr << "Scene reset failed: " << resetError << '\n';
                return 1;
            }
            if (trackMask) {
                trackMask->requestClear();
            }
            if (grassDeformMask) {
                grassDeformMask->requestClear();
            }
            if (waterSim) {
                waterSim->requestClear();
            }
            waterVisualTimeSec = 0.0;
            exhaustSmokeSystem.reset();
            camera.reset();
            showSuspensionDiagnostics = kDefaultShowSuspensionDiagnostics;
            if (vehicle && physicsWorld->hasChassisBody()) {
                vehicle->clearNodeWorldMatrixOverrides();
                vehicle->setRootMatrix(physicsWorld->chassisWorldMatrix());
                if (physicsWorld->hasVehicleConstraint()) {
                    for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
                        if (vehicleWheelNodeIndices[w].has_value() && w < physicsWorld->wheelCount()) {
                            vehicle->setNodeWorldMatrixOverride(
                                *vehicleWheelNodeIndices[w],
                                physicsWorld->wheelWorldMatrix(w)
                            );
                        }
                    }
                }
                vehicle->updateWorldTransforms();
        physicsWorld->setTireTrackSystem(&tireTrackSystem);
        if (waterLagoonConfig.enabled) {
            offroad::physics::WaterPhysicsConfig wpCfg{};
            wpCfg.enabled = true;
            wpCfg.water_level_y = waterLagoonConfig.water_level_y;
            wpCfg.world_min_x = waterLagoonConfig.world_min_x;
            wpCfg.world_min_z = waterLagoonConfig.world_min_z;
            wpCfg.world_size_x = waterLagoonConfig.world_size_x;
            wpCfg.world_size_z = waterLagoonConfig.world_size_z;
            physicsWorld->setWaterPhysicsConfig(wpCfg);
        }
            }
            sceneReset = true;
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
        if (!physicsWorld || !physicsWorld->isPaused()) {
            windSystem.update(deltaSeconds);
        }

        offroad::renderer::FreeFlyCameraInput cameraInput;
        float steeringTarget = 0.0f;
        float driveTarget = 0.0f;
        bool placementMoved = false;
        const auto [mouseDeltaX, mouseDeltaY] = window->consumeMouseDelta();
        if (window->isFocused()) {
            const bool* keys = SDL_GetKeyboardState(nullptr);
            if (keys) {
                if (camera.mode() == offroad::renderer::CameraMode::FreeFly) {
                    cameraInput.move_forward = keys[SDL_SCANCODE_UP];
                    cameraInput.move_backward = keys[SDL_SCANCODE_DOWN];
                    cameraInput.strafe_left = keys[SDL_SCANCODE_LEFT];
                    cameraInput.strafe_right = keys[SDL_SCANCODE_RIGHT];
                    cameraInput.speed_boost = keys[SDL_SCANCODE_LSHIFT];
                }

                const bool steerLeft = keys[SDL_SCANCODE_A];
                const bool steerRight = keys[SDL_SCANCODE_D];
                steeringTarget = (steerRight ? 1.0f : 0.0f) - (steerLeft ? 1.0f : 0.0f);

                const bool driveForward = keys[SDL_SCANCODE_W];
                const bool driveReverseOrBrake = keys[SDL_SCANCODE_S];
                driveTarget = (driveForward ? 1.0f : 0.0f) - (driveReverseOrBrake ? 1.0f : 0.0f);

                if (physicsWorld && physicsWorld->isPlacementModeActive() && deltaSeconds > 0.0f) {
                    const float moveX =
                        (keys[SDL_SCANCODE_KP_6] ? 1.0f : 0.0f) -
                        (keys[SDL_SCANCODE_KP_4] ? 1.0f : 0.0f);
                    const float moveY =
                        (keys[SDL_SCANCODE_KP_7] ? 1.0f : 0.0f) -
                        (keys[SDL_SCANCODE_KP_9] ? 1.0f : 0.0f);
                    const float moveZ =
                        (keys[SDL_SCANCODE_KP_2] ? 1.0f : 0.0f) -
                        (keys[SDL_SCANCODE_KP_8] ? 1.0f : 0.0f);
                    const float lenSq = moveX * moveX + moveY * moveY + moveZ * moveZ;
                    if (lenSq > 0.0f) {
                        const float scale =
                            (physicsWorld->preSimulationMoveSpeedMps() * deltaSeconds) /
                            std::sqrt(lenSq);
                        placementMoved = physicsWorld->translateVehiclePreSimulation({
                            moveX * scale,
                            moveY * scale,
                            moveZ * scale
                        });
                    }
                    const float yawDir =
                        (keys[SDL_SCANCODE_KP_1] ? 1.0f : 0.0f) -
                        (keys[SDL_SCANCODE_KP_3] ? 1.0f : 0.0f);
                    if (yawDir != 0.0f) {
                        constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
                        const float deltaYawRad =
                            yawDir * physicsWorld->preSimulationYawSpeedDegPerSec() * kDegToRad * deltaSeconds;
                        placementMoved = physicsWorld->rotateVehicleYawPreSimulation(deltaYawRad) || placementMoved;
                    }
                }
            }
            if (camera.mode() == offroad::renderer::CameraMode::FreeFly &&
                window->isMouseLookActive()) {
                cameraInput.look_delta_x = mouseDeltaX;
                cameraInput.look_delta_y = mouseDeltaY;
            }
        }

        bool simSteppedThisFrame = false;
        std::uint32_t substepsThisFrame = 0;
        float interpAlphaThisFrame = 1.0f;
        if (physicsWorld && !physicsWorld->isPaused()) {
            physicsWorld->setSteeringTarget(steeringTarget);
            physicsWorld->setDriveTarget(driveTarget);
            const auto stepRes = physicsWorld->stepFrame(deltaSeconds);
            if (!stepRes.step_succeeded) {
                std::cerr << "Physics simulation step failed.\n";
                return 1;
            }
            simSteppedThisFrame = true;
            substepsThisFrame = stepRes.substeps_executed;
            interpAlphaThisFrame = physicsWorld->interpolationAlpha();
        }

        if (physicsWorld) {
            const auto vt = physicsWorld->vehicleTelemetry();
            const float rpmNorm = std::clamp((vt.engine_rpm - 900.0f) / (4500.0f - 900.0f), 0.0f, 1.0f);
            const float inGearFactor = (vt.current_gear != 0) ? 1.0f : 0.35f;
            const float acousticLoad = std::clamp(
                vt.throttle_input * (0.65f + 0.35f * inGearFactor) + rpmNorm * 0.20f,
                0.0f,
                1.0f
            );

            if (audioSystem) {
                offroad::audio::AudioTelemetry at{};
                at.valid = vt.valid;
                at.paused = physicsWorld->isPaused();
                at.engine_running = vt.valid;
                at.engine_rpm = vt.engine_rpm;
                at.throttle = vt.throttle_input;
                at.gear = vt.current_gear;
                // Initial acoustic-load approximation from throttle, gear engagement,
                // and normalized RPM (not actual Jolt engine torque).
                at.acoustic_load = acousticLoad;
                at.master_gain = 1.0f;
                (void)audioSystem->publishTelemetry(at);
            }

            offroad::world::ExhaustSmokeInput smokeIn{};
            smokeIn.throttle = vt.throttle_input;
            smokeIn.engine_rpm = vt.engine_rpm;
            smokeIn.acoustic_load = acousticLoad;
            smokeIn.engine_running = vt.valid;
            smokeIn.paused = physicsWorld->isPaused();
            smokeIn.valid = vt.valid;
            smokeIn.chassis_world_matrix = physicsWorld->interpolatedChassisWorldMatrix();
            smokeIn.vehicle_velocity_mps = physicsWorld->chassisLinearVelocity();
            smokeIn.wind = windSystem.state();
            exhaustSmokeSystem.update(smokeIn, deltaSeconds);
        }

        if ((placementMoved || (physicsWorld && !physicsWorld->isPaused())) &&
            vehicle && physicsWorld && physicsWorld->hasChassisBody()) {
            vehicle->setRootMatrix(physicsWorld->interpolatedChassisWorldMatrix());
            if (physicsWorld->hasVehicleConstraint()) {
                for (std::size_t w = 0; w < vehicleWheelNodeIndices.size(); ++w) {
                    if (vehicleWheelNodeIndices[w].has_value() && w < physicsWorld->wheelCount()) {
                        vehicle->setNodeWorldMatrixOverride(
                            *vehicleWheelNodeIndices[w],
                            physicsWorld->interpolatedWheelWorldMatrix(w)
                        );
                    }
                }
            }
            vehicle->updateWorldTransforms();
        }

        {
            std::array<float, 3> vehPos{6.0f, 1.0f, 4.0f};
            std::array<float, 3> vehFwd{0.0f, 0.0f, -1.0f};
            if (physicsWorld && physicsWorld->hasChassisBody()) {
                vehPos = physicsWorld->interpolatedChassisPosition();
                vehFwd = physicsWorld->interpolatedChassisForward();
            }
            camera.update(cameraInput, vehPos, vehFwd, deltaSeconds);
        }

        const auto extent = swapchain->extent();
        const float aspect = (extent.height > 0)
            ? (static_cast<float>(extent.width) / static_cast<float>(extent.height))
            : 1.0f;
        constexpr float kFov45Radians = 45.0f * (3.14159265358979323846f / 180.0f);
        const auto view = camera.viewMatrix();
        const auto proj = offroad::renderer::perspectiveVulkan(kFov45Radians, aspect, 0.5f, 400.0f);
        const auto viewProj = offroad::renderer::mulMat4(proj, view);

        // Directional sun shadow frustum follows the Defender 90 so both the vehicle and its
        // cast shadow stay within the 2048x2048 shadow map across placement and driving.
        constexpr float kLightDirLen = 0.99644368f; // length of (-0.75, 0.40, 0.52)
        const std::array<float, 3> sunDir{
            -0.75f / kLightDirLen,
            0.40f / kLightDirLen,
            0.52f / kLightDirLen
        };
        const std::array<float, 3> shadowTarget = (physicsWorld && physicsWorld->hasChassisBody())
            ? physicsWorld->interpolatedChassisPosition()
            : std::array<float, 3>{3.0f, 0.0f, 2.0f};
        const auto lightViewProj = offroad::renderer::computeDirectionalShadowViewProj(
            shadowTarget,
            sunDir
        );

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

        drawCommands.clear();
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
            cmd.push_constants.flags[1] = prim.is_terrain ? 1u : 0u;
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
                          << std::hex << prim.vertex_hash << ", mem=["
                          << formatMemoryPropertyFlags(prim.vertex_buffer.memoryProperties()) << "])"
                          << " ib=0x" << reinterpret_cast<std::uintptr_t>(cmd.index_buffer)
                          << " (" << std::dec << prim.index_buffer.size() << "B, h=0x"
                          << std::hex << prim.index_hash << ", mem=["
                          << formatMemoryPropertyFlags(prim.index_buffer.memoryProperties()) << "])"
                          << std::dec
                          << " mode=" << (prim.host_visible_direct
                                            ? "host_visible_direct"
                                            : (prim.batched_device_local
                                                   ? "device_local_batched"
                                                   : "device_local_staging"))
                          << " idx=" << cmd.index_count
                          << " color=[" << cmd.push_constants.base_color[0] << ","
                          << cmd.push_constants.base_color[1] << ","
                          << cmd.push_constants.base_color[2] << ","
                          << cmd.push_constants.base_color[3] << "]"
                          << " modelT=[" << model[12] << "," << model[13] << "," << model[14] << "]\n";
            }
        }

        const bool physicsPaused = physicsWorld ? physicsWorld->isPaused() : true;
        const bool placementModeActive = physicsWorld ? physicsWorld->isPlacementModeActive() : false;
        const bool diagIntervalElapsed = showSuspensionDiagnostics &&
            ((now - lastDiagRefreshTime) >= kDiagRefreshInterval);
        int curHudGear = 0;
        std::uint32_t curHudSpeedKmh = 0;
        bool curHudParkingBrake = false;
        if (physicsWorld) {
            curHudParkingBrake = physicsWorld->handBrakeInput() >= 0.5f;
            const auto vtHud = physicsWorld->vehicleTelemetry();
            if (vtHud.valid) {
                curHudGear = vtHud.current_gear;
                curHudSpeedKmh = offroad::renderer::speedMpsToKmhRounded(vtHud.chassis_speed_mps);
            }
        }
        const auto curHudExtent = swapchain->extent();
        const bool hudChanged =
            curHudGear != lastHudGear ||
            curHudSpeedKmh != lastHudSpeedKmh ||
            curHudParkingBrake != lastHudParkingBrake ||
            curHudExtent.width != lastHudViewportW ||
            curHudExtent.height != lastHudViewportH;
        if (fpsCounter.hasSample() != lastOverlayHasSample ||
            (fpsCounter.hasSample() && fpsCounter.fps() != lastOverlayFps) ||
            physicsPaused != lastOverlayPaused ||
            showSuspensionDiagnostics != lastOverlayDiag ||
            placementModeActive != lastOverlayPlacement ||
            camera.mode() != lastOverlayCamMode ||
            placementMoved ||
            sceneReset ||
            hudChanged ||
            diagIntervalElapsed) {
            rebuildOverlayVertices(
                fpsCounter.hasSample(),
                fpsCounter.fps(),
                physicsPaused,
                showSuspensionDiagnostics,
                placementModeActive
            );
            lastDiagRefreshTime = now;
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

        if (trackMask) {
            const auto newTrackSegments = tireTrackSystem.consumePendingSegments();
            if (!newTrackSegments.empty()) {
                trackMask->enqueueSegments(newTrackSegments);
                if (grassDeformMask) {
                    grassDeformMask->enqueueWheelSegments(newTrackSegments);
                }
            }
        }
        if (grassDeformMask && physicsWorld && physicsWorld->hasChassisBody()) {
            const auto m = physicsWorld->interpolatedChassisWorldMatrix();
            const auto vel = physicsWorld->chassisLinearVelocity();
            const float speed = std::sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
            offroad::renderer::GrassBodyDeformInput bodyIn{};
            bodyIn.chassis_center_xz = {m[12], m[14]};
            bodyIn.chassis_forward_xz = {-m[8], -m[10]};
            bodyIn.chassis_right_xz = {m[0], m[2]};
            bodyIn.chassis_half_extents = {0.935f, 2.020f};
            bodyIn.vehicle_speed_mps = speed;
            bodyIn.delta_seconds = deltaSeconds;
            bodyIn.paused = physicsWorld->isPaused();
            bodyIn.valid = true;
            grassDeformMask->setBodyDeformInput(bodyIn);

            VkDescriptorImageInfo bodyImgInfo{
                grassDeformMask->bodySampler(),
                grassDeformMask->nextBodyImageView(),
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            VkWriteDescriptorSet bodyWrite{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                sceneDescriptorSets[frameIdx], 4, 0, 1,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bodyImgInfo, nullptr, nullptr
            };
            vkUpdateDescriptorSets(logicalDevice->handle(), 1, &bodyWrite, 0, nullptr);
        }

        static thread_local std::vector<std::pair<float, std::size_t>> smokeSortScratch;
        static thread_local std::vector<offroad::renderer::SmokeVertex> smokeVertices;
        if (smokeSortScratch.capacity() < offroad::world::ExhaustSmokeSystem::kMaxParticles) {
            smokeSortScratch.reserve(offroad::world::ExhaustSmokeSystem::kMaxParticles);
        }
        if (smokeVertices.capacity() < offroad::renderer::VulkanSmokePipeline::kMaxSmokeVertices) {
            smokeVertices.reserve(offroad::renderer::VulkanSmokePipeline::kMaxSmokeVertices);
        }
        offroad::renderer::buildSortedSmokeBillboardVertices(
            exhaustSmokeSystem.particles(),
            camera.position(),
            smokeSortScratch,
            smokeVertices
        );
        offroad::renderer::SmokePushConstants smokePc{};
        std::copy(viewProj.begin(), viewProj.end(), smokePc.view_proj);
        smokePc.camera_right[0] = view[0];
        smokePc.camera_right[1] = view[4];
        smokePc.camera_right[2] = view[8];
        smokePc.camera_up[0] = view[1];
        smokePc.camera_up[1] = view[5];
        smokePc.camera_up[2] = view[9];

        const offroad::renderer::SmokeDrawData smokeDrawData{
            smokePipeline->handle(),
            smokePipeline->layout(),
            smokeVertexBuffers,
            smokeVertices,
            smokePc
        };

        offroad::renderer::GrassDrawData grassDrawData{};
        if (grassPipeline && grassVertexBuffer && grassIndexBuffer && grassInstanceBuffer &&
            !grassField.instances.empty()) {
            const auto camPos = camera.position();
            offroad::world::cullAndSelectGrassChunks(
                grassField,
                grassTuftMesh,
                viewProj,
                camPos,
                grassChunkDraws,
                grassCullStats
            );
            grassDrawData.pipeline = grassPipeline->handle();
            grassDrawData.pipeline_layout = grassPipeline->layout();
            grassDrawData.descriptor_set = sceneDescriptorSets[frameIdx];
            grassDrawData.vertex_buffer = grassVertexBuffer->handle();
            grassDrawData.index_buffer = grassIndexBuffer->handle();
            grassDrawData.instance_buffer = grassInstanceBuffer->handle();
            grassDrawData.archetype_lods = grassTuftMesh.archetype_lods;
            grassDrawData.chunk_draws = grassChunkDraws;
            grassDrawData.push_constants.camera_pos[0] = camPos[0];
            grassDrawData.push_constants.camera_pos[1] = camPos[1];
            grassDrawData.push_constants.camera_pos[2] = camPos[2];
            grassDrawData.push_constants.camera_pos[3] = grassField.config.lod2_max_dist_m;
            const auto& ws = windSystem.state();
            grassDrawData.push_constants.wind_vel_time[0] = ws.plant_velocity_xz[0];
            grassDrawData.push_constants.wind_vel_time[1] = ws.plant_velocity_xz[1];
            grassDrawData.push_constants.wind_vel_time[2] = ws.accumulated_time_sec;
            grassDrawData.push_constants.wind_vel_time[3] = ws.turbulence;
            grassDrawData.push_constants.wind_params[0] = ws.base_speed_mps;
            grassDrawData.push_constants.wind_params[1] = ws.gust_strength_mps;
        }

        offroad::renderer::WaterDrawData waterDrawData{};
        if (waterLagoonConfig.enabled && waterSim && waterPipeline && waterVertexBuffer && waterIndexBuffer && waterIndexCount > 0) {
            const bool simPaused = !physicsWorld || physicsWorld->isPaused();
            if (!simPaused) {
                waterVisualTimeSec += static_cast<double>(std::clamp(deltaSeconds, 0.0f, 0.10f));
            }
            offroad::renderer::WaterSimInput waterIn{};
            if (physicsWorld) {
                const auto wsSample = physicsWorld->waterInteractionSample();
                waterIn.valid = wsSample.valid;
                if (wsSample.valid) {
                    const auto interpChassis = physicsWorld->interpolatedChassisPosition();
                    waterIn.chassis_center_xz = {interpChassis[0], interpChassis[2]};
                    waterIn.chassis_submersion = wsSample.chassis_submersion;
                    waterIn.chassis_speed_mps = wsSample.chassis_speed_mps;
                    for (std::size_t wi = 0; wi < 4; ++wi) {
                        const auto wMat = physicsWorld->interpolatedWheelWorldMatrix(wi);
                        waterIn.wheels[wi].pos_xz = {wMat[12], wMat[14]};
                        waterIn.wheels[wi].submersion = wsSample.wheels[wi].submersion;
                        waterIn.wheels[wi].speed_mps = wsSample.wheels[wi].speed_mps;
                    }
                }
            }
            waterSim->setInteractionInput(waterIn);

            VkDescriptorImageInfo waveImgInfo{
                waterSim->waveSampler(),
                waterSim->previewNextWaveImageView(deltaSeconds, simPaused),
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            VkWriteDescriptorSet waveWrite{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                waterDescriptorSets[frameIdx], 2, 0, 1,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &waveImgInfo, nullptr, nullptr
            };
            vkUpdateDescriptorSets(logicalDevice->handle(), 1, &waveWrite, 0, nullptr);

            waterDrawData.pipeline = waterPipeline->handle();
            waterDrawData.pipeline_layout = waterPipeline->layout();
            waterDrawData.descriptor_set = waterDescriptorSets[frameIdx];
            waterDrawData.vertex_buffer = waterVertexBuffer->handle();
            waterDrawData.index_buffer = waterIndexBuffer->handle();
            waterDrawData.index_count = waterIndexCount;
            waterDrawData.sim_delta_seconds = deltaSeconds;
            waterDrawData.sim_paused = simPaused;
            waterDrawData.push_constants.water_params[0] = waterLagoonConfig.water_level_y;
            waterDrawData.push_constants.water_params[1] = waterLagoonConfig.world_min_x;
            waterDrawData.push_constants.water_params[2] = waterLagoonConfig.world_min_z;
            waterDrawData.push_constants.water_params[3] = 1.0f / std::max(1.0e-3f, waterLagoonConfig.world_size_x);
            waterDrawData.push_constants.domain_and_time[0] = 1.0f / std::max(1.0e-3f, waterLagoonConfig.world_size_z);
            waterDrawData.push_constants.domain_and_time[1] = static_cast<float>(waterVisualTimeSec);
            waterDrawData.push_constants.domain_and_time[2] = 1.0f;
            const auto camPos = camera.position();
            waterDrawData.push_constants.camera_pos[0] = camPos[0];
            waterDrawData.push_constants.camera_pos[1] = camPos[1];
            waterDrawData.push_constants.camera_pos[2] = camPos[2];
            waterDrawData.push_constants.sun_dir[0] = sunDir[0];
            waterDrawData.push_constants.sun_dir[1] = sunDir[1];
            waterDrawData.push_constants.sun_dir[2] = sunDir[2];
        }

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
            &shadowPassData,
            trackMask ? &*trackMask : nullptr,
            &smokeDrawData,
            grassDrawData.pipeline != VK_NULL_HANDLE ? &grassDrawData : nullptr,
            grassDeformMask ? &*grassDeformMask : nullptr,
            waterDrawData.pipeline != VK_NULL_HANDLE ? &waterDrawData : nullptr,
            waterSim ? &*waterSim : nullptr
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
                if (framePacingDiagEnabled) {
                    framePacingTracker.recordLoopSample(
                        static_cast<double>(deltaSeconds),
                        simSteppedThisFrame,
                        substepsThisFrame,
                        interpAlphaThisFrame
                    );
                    framePacingTracker.recordRenderTimings(frameExecutor->lastFrameTimings());
                    framePacingTracker.maybeFlushAndPrint(fpsCounter.fps(), camera.modeLabel());
                }
                break;
            case offroad::renderer::FrameStatus::SwapchainSuboptimal:
                fpsCounter.recordFrame(std::chrono::steady_clock::now());
                if (framePacingDiagEnabled) {
                    framePacingTracker.recordLoopSample(
                        static_cast<double>(deltaSeconds),
                        simSteppedThisFrame,
                        substepsThisFrame,
                        interpAlphaThisFrame
                    );
                    framePacingTracker.recordRenderTimings(frameExecutor->lastFrameTimings());
                    framePacingTracker.maybeFlushAndPrint(fpsCounter.fps(), camera.modeLabel());
                }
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

    if (audioSystem) {
        const std::size_t droppedAudio = audioSystem->droppedTelemetryCount();
        if (droppedAudio > 0) {
            std::cout << "Audio: dropped_telemetry_snapshots=" << droppedAudio << '\n';
        }
        audioSystem.reset();
    }

    if (!window->lastError().empty()) {
        std::cerr << "Window event loop error: " << window->lastError() << '\n';
        return 1;
    }

    return 0;
}
