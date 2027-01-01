#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace offroad::renderer {

struct StaticMeshVertexLayout {
    std::uint32_t stride = 64; // Matches offroad::assets::AssetVertex
    std::uint32_t position_offset = 0;
    std::uint32_t normal_offset = 12;
    std::uint32_t tangent_offset = 24;
    std::uint32_t texcoord0_offset = 40;
    std::uint32_t color0_offset = 48;
};

struct SceneUniforms {
    float view_proj[16]{};
    float light_view_proj[16]{};
    float camera_pos[4]{0.0f, 0.0f, 0.0f, 1.0f};
    float view[16]{};
    float proj[16]{};
    float inv_proj[16]{};
    float vehicle_inv_world[16]{};
    float vehicle_bounds_min[4]{-1.05f, -0.05f, -2.15f, 0.0f};
    float vehicle_bounds_max[4]{ 1.05f,  2.15f,  2.15f, 0.0f};
    float wheel_inner_mud[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float wheel_outer_mud[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float wheel_wetness[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float wheel_clean_inner_r[4]{1.0f, 1.0f, 1.0f, 1.0f};
    float wheel_center_local[4][4]{};
    float sand_dust[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float snow_params[4]{0.0f, 0.0f, 1.0f, -0.25f}; // x=depth_m, y=wetness, z=vehicle_snow_scale, w=water_level_y
    float snow_coat[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float lagoon_bounds[4]{-50.0f, -12.0f, 14.0f, 52.0f}; // min_x, min_z, max_x, max_z
    float tread_params[3][4]{
        {1.0f / 2.44416f, 0.260f, 0.389f, 0.0f},
        {1.0f / 5.02655f, 0.580f, 0.800f, 0.0f},
        {1.0f / 0.43565f, 0.350f, 0.000f, 0.0f}
    };
    float track_uv_scroll[4]{0.0f, 0.0f, 0.0f, 0.0f}; // x=left_v_offset, y=right_v_offset, z=sprocket_r, w=idler_r
    float damage_impact_pos_rad[8][4]{}; // xyz=chassis-local pos, w=radius_m
    float damage_impact_dir_str[8][4]{}; // xyz=chassis-local inward dir, w=strength [0..1]
    float damage_wheel_deflation[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float tree_wind_params[4]{1.0f, 0.0f, 0.0f, 0.0f}; // x=dir_x, y=dir_z, z=smoothed_speed_mps, w=continuous_phase
    float tree_frost_params[4]{0.0f, 0.0f, 0.0f, 0.0f}; // x=cold_frost_factor [0..1] (matches grass)
    float walker_leg_water[4][4]{}; // walker-only: x=live_sub_h_m, y=wet_h_m, z=exposed_wetness, w=rain_wetness
    float walker_leg_upper_water[4][4]{}; // walker-only: x=u_live_start_y, y=u_wet_start_y, z=u_exposed_wet, w=u_wash_start_y
    float walker_leg_snow[4][4]{}; // walker-only: x=snow_pack, y=snow_h_m, z=u_snow_start_y_m, w=travel_sign
    float walker_hull_snow[4]{};   // walker-only: x=splash, y=height_m, z=fall_coat, w=travel_sign
};

static_assert(sizeof(SceneUniforms) == 1200);

struct StaticMeshPushConstants {
    float model[16]{};
    float base_color[4]{1.0f, 1.0f, 1.0f, 1.0f};
    std::uint32_t flags[4]{};
    float emissive_color[4]{0.0f, 0.0f, 0.0f, 0.0f};
};

static_assert(sizeof(StaticMeshPushConstants) == 112);

struct StaticMeshPipelineConfig {
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    StaticMeshVertexLayout vertex_layout{};
    bool enable_depth_test = true;
    VkCullModeFlags cull_mode = VK_CULL_MODE_BACK_BIT;
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout material_descriptor_set_layout = VK_NULL_HANDLE;
};

struct MeshPipelineOps {
    using CreateShaderModuleFn = VkResult (*)(
        VkDevice,
        const VkShaderModuleCreateInfo*,
        const VkAllocationCallbacks*,
        VkShaderModule*
    );
    using DestroyShaderModuleFn = void (*)(
        VkDevice,
        VkShaderModule,
        const VkAllocationCallbacks*
    );
    using CreatePipelineLayoutFn = VkResult (*)(
        VkDevice,
        const VkPipelineLayoutCreateInfo*,
        const VkAllocationCallbacks*,
        VkPipelineLayout*
    );
    using DestroyPipelineLayoutFn = void (*)(
        VkDevice,
        VkPipelineLayout,
        const VkAllocationCallbacks*
    );
    using CreateGraphicsPipelinesFn = VkResult (*)(
        VkDevice,
        VkPipelineCache,
        std::uint32_t,
        const VkGraphicsPipelineCreateInfo*,
        const VkAllocationCallbacks*,
        VkPipeline*
    );
    using DestroyPipelineFn = void (*)(
        VkDevice,
        VkPipeline,
        const VkAllocationCallbacks*
    );

    CreateShaderModuleFn create_shader_module = vkCreateShaderModule;
    DestroyShaderModuleFn destroy_shader_module = vkDestroyShaderModule;
    CreatePipelineLayoutFn create_pipeline_layout = vkCreatePipelineLayout;
    DestroyPipelineLayoutFn destroy_pipeline_layout = vkDestroyPipelineLayout;
    CreateGraphicsPipelinesFn create_graphics_pipelines = vkCreateGraphicsPipelines;
    DestroyPipelineFn destroy_pipeline = vkDestroyPipeline;
};

class VulkanMeshPipeline {
public:
    [[nodiscard]]
    static std::optional<VulkanMeshPipeline> create(
        VkDevice device,
        std::span<const std::uint8_t> vertexSpirv,
        std::span<const std::uint8_t> fragmentSpirv,
        const StaticMeshPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    [[nodiscard]]
    static std::optional<VulkanMeshPipeline> createFromFiles(
        VkDevice device,
        const std::filesystem::path& vertexSpirvPath,
        const std::filesystem::path& fragmentSpirvPath,
        const StaticMeshPipelineConfig& config,
        std::string& error,
        MeshPipelineOps ops = {}
    );

    ~VulkanMeshPipeline();

    VulkanMeshPipeline(const VulkanMeshPipeline&) = delete;
    VulkanMeshPipeline& operator=(const VulkanMeshPipeline&) = delete;

    VulkanMeshPipeline(VulkanMeshPipeline&& other) noexcept;
    VulkanMeshPipeline& operator=(VulkanMeshPipeline&& other) noexcept;

    [[nodiscard]]
    VkPipeline handle() const noexcept;

    [[nodiscard]]
    VkPipelineLayout layout() const noexcept;

    [[nodiscard]]
    VkDevice device() const noexcept;

private:
    VulkanMeshPipeline(
        VkDevice device,
        VkPipelineLayout layout,
        VkPipeline pipeline,
        MeshPipelineOps ops
    ) noexcept;

    void release() noexcept;

    VkDevice device_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    MeshPipelineOps ops_{};
};

} // namespace offroad::renderer
