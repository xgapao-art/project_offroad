#pragma once

#include "world/TerrainData.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace offroad::renderer {

class VulkanCommandPool;
class VulkanDevice;

struct WaterSimPushConstants {
    float world_bounds[4]{};           // min_x, min_z, size_x, size_z
    float sim_params[4]{};             // dt_sec, wave_c, damping, water_level_y
    float chassis_params[4]{};         // center_x, center_z, submersion, speed_mps
    float wheel_pos_sub_speed[4][4]{}; // 4x (x, z, submersion, speed_mps)
    float bubble_params[4]{};          // bubble_surface_x, bubble_surface_z, intensity, unused
};

static_assert(sizeof(WaterSimPushConstants) == 128);

struct WaterSimConfig {
    std::uint32_t resolution = 512;
    float world_min_x = -50.0f;
    float world_min_z = -12.0f;
    float world_size_x = 64.0f;
    float world_size_z = 64.0f;
    float water_level_y = -0.25f;
    float wave_speed_mps = 1.95f;
    float damping = 0.060f;
    float fixed_timestep_sec = 1.0f / 120.0f;
    std::uint32_t max_substeps_per_frame = 8;
};

[[nodiscard]]
inline WaterSimConfig makeWaterSimConfig(const offroad::world::WaterLagoonConfig& lagoon) noexcept {
    WaterSimConfig cfg{};
    cfg.world_min_x = lagoon.world_min_x;
    cfg.world_min_z = lagoon.world_min_z;
    cfg.world_size_x = lagoon.world_size_x;
    cfg.world_size_z = lagoon.world_size_z;
    cfg.water_level_y = lagoon.water_level_y;
    return cfg;
}

struct WaterSimWheelInput {
    std::array<float, 2> pos_xz{0.0f, 0.0f};
    float submersion = 0.0f;
    float speed_mps = 0.0f;
};

struct WaterSimInput {
    bool valid = false;
    std::array<float, 2> chassis_center_xz{0.0f, 0.0f};
    float chassis_submersion = 0.0f;
    float chassis_speed_mps = 0.0f;
    std::array<WaterSimWheelInput, 4> wheels{};
    std::array<float, 2> bubble_surface_xz{0.0f, 0.0f};
    float bubble_surface_intensity = 0.0f;
};

class VulkanWaterSim {
public:
    [[nodiscard]]
    static std::optional<VulkanWaterSim> createFromFiles(
        const VulkanDevice& device,
        const std::filesystem::path& vertSpirvPath,
        const std::filesystem::path& fragSpirvPath,
        const WaterSimConfig& config,
        std::string& error
    );

    [[nodiscard]]
    static std::optional<VulkanWaterSim> create(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        std::span<const std::uint8_t> vertSpirv,
        std::span<const std::uint8_t> fragSpirv,
        const WaterSimConfig& config,
        std::string& error
    );

    ~VulkanWaterSim();

    VulkanWaterSim(const VulkanWaterSim&) = delete;
    VulkanWaterSim& operator=(const VulkanWaterSim&) = delete;

    VulkanWaterSim(VulkanWaterSim&& other) noexcept;
    VulkanWaterSim& operator=(VulkanWaterSim&& other) noexcept;

    void setInteractionInput(const WaterSimInput& input) noexcept;
    void requestClear() noexcept;

    [[nodiscard]]
    bool uploadTerrainDepthMap(
        const VulkanDevice& device,
        VulkanCommandPool& commandPool,
        const offroad::world::TerrainData& terrain,
        std::string& error
    );

    [[nodiscard]]
    bool recordUpdate(
        VkCommandBuffer cmd,
        float deltaSeconds,
        bool paused,
        std::string& error
    );

    [[nodiscard]] VkImageView waveImageView() const noexcept;
    [[nodiscard]] VkImageView previewNextWaveImageView(float deltaSeconds, bool paused) const noexcept;
    [[nodiscard]] VkSampler waveSampler() const noexcept;
    [[nodiscard]] VkFormat format() const noexcept;
    [[nodiscard]] const WaterSimConfig& config() const noexcept;
    [[nodiscard]] bool isInitialized() const noexcept;

private:
    VulkanWaterSim() = default;
    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    WaterSimConfig config_{};
    VkFormat format_ = VK_FORMAT_UNDEFINED;

    std::array<VkImage, 2> wave_images_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkDeviceMemory, 2> wave_memories_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkImageView, 2> wave_views_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImage depth_image_ = VK_NULL_HANDLE;
    VkDeviceMemory depth_memory_ = VK_NULL_HANDLE;
    VkImageView depth_view_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> desc_sets_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;

    std::size_t read_index_ = 0;
    bool initialized_ = false;
    bool depth_initialized_ = false;
    bool pending_clear_ = true;
    float accumulator_sec_ = 0.0f;
    WaterSimInput input_{};
};

} // namespace offroad::renderer
