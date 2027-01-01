add_executable(config_tests
    config_smoke_test.cpp
)

target_link_libraries(config_tests
    PRIVATE
        project_offroad_core
        project_offroad_warnings
)

set(PROJECT_OFFROAD_TEST_CASES
    first_run
    save_reload
    missing_keys
    invalid_types
    out_of_range
    invalid_gpu
    malformed_backup
    missing_default
    filesystem_failures
    user_config_dir
)

foreach(test_case IN LISTS PROJECT_OFFROAD_TEST_CASES)
    add_test(
        NAME "Config.${test_case}"
        COMMAND config_tests
            --default-config "${CMAKE_SOURCE_DIR}/config/default_settings.json"
            "${test_case}"
    )
endforeach()

add_executable(vulkan_formatting_tests
    vulkan_formatting_test.cpp
)

target_link_libraries(vulkan_formatting_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanFormatting"
    COMMAND vulkan_formatting_tests
)

add_executable(vulkan_surface_formatting_tests
    vulkan_surface_formatting_test.cpp
)

target_link_libraries(vulkan_surface_formatting_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanSurfaceFormatting"
    COMMAND vulkan_surface_formatting_tests
)

add_executable(gpu_selector_tests
    gpu_selector_test.cpp
)

target_link_libraries(gpu_selector_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.GpuSelector"
    COMMAND gpu_selector_tests
)

add_executable(vulkan_queue_selector_tests
    vulkan_queue_selector_test.cpp
)

target_link_libraries(vulkan_queue_selector_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanQueueSelector"
    COMMAND vulkan_queue_selector_tests
)

add_executable(vulkan_device_plan_tests
    vulkan_device_plan_test.cpp
)

target_link_libraries(vulkan_device_plan_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanDevicePlan"
    COMMAND vulkan_device_plan_tests
)

add_executable(vulkan_device_tests
    vulkan_device_test.cpp
)

target_link_libraries(vulkan_device_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanDevice"
    COMMAND vulkan_device_tests
)

add_executable(cli_gpu_override_tests
    cli_gpu_override_test.cpp
)

target_link_libraries(cli_gpu_override_tests
    PRIVATE
        project_offroad_core
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.CliGpuOverride"
    COMMAND cli_gpu_override_tests
)

add_executable(vulkan_swapchain_tests
    vulkan_swapchain_test.cpp
)

target_link_libraries(vulkan_swapchain_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanSwapchain"
    COMMAND vulkan_swapchain_tests
)

add_executable(vulkan_swapchain_image_views_tests
    vulkan_swapchain_image_views_test.cpp
)

target_link_libraries(vulkan_swapchain_image_views_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanSwapchainImageViews"
    COMMAND vulkan_swapchain_image_views_tests
)

add_executable(vulkan_frame_sync_tests
    vulkan_frame_sync_test.cpp
)

target_link_libraries(vulkan_frame_sync_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanFrameSync"
    COMMAND vulkan_frame_sync_tests
)

add_executable(vulkan_command_pool_tests
    vulkan_command_pool_test.cpp
)

target_link_libraries(vulkan_command_pool_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanCommandPool"
    COMMAND vulkan_command_pool_tests
)

add_executable(vulkan_frame_executor_tests
    vulkan_frame_executor_test.cpp
)

target_link_libraries(vulkan_frame_executor_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanFrameExecutor"
    COMMAND vulkan_frame_executor_tests
)

add_executable(glb_loader_tests
    glb_loader_test.cpp
)

target_link_libraries(glb_loader_tests
    PRIVATE
        project_offroad_assets
        project_offroad_warnings
)

add_test(
    NAME "Assets.GlbLoader"
    COMMAND glb_loader_tests
)

add_executable(asset_report_tests
    asset_report_test.cpp
)

target_link_libraries(asset_report_tests
    PRIVATE
        project_offroad_assets
        project_offroad_warnings
)

add_test(
    NAME "Assets.AssetReport"
    COMMAND asset_report_tests
)

add_executable(vulkan_buffer_tests
    vulkan_buffer_test.cpp
)

target_link_libraries(vulkan_buffer_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanBuffer"
    COMMAND vulkan_buffer_tests
)

add_executable(vulkan_depth_image_tests
    vulkan_depth_image_test.cpp
)

target_link_libraries(vulkan_depth_image_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanDepthImage"
    COMMAND vulkan_depth_image_tests
)

add_executable(vulkan_mesh_pipeline_tests
    vulkan_mesh_pipeline_test.cpp
)

target_link_libraries(vulkan_mesh_pipeline_tests
    PRIVATE
        project_offroad_assets
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanMeshPipeline"
    COMMAND vulkan_mesh_pipeline_tests
)

add_executable(static_mesh_math_tests
    static_mesh_math_test.cpp
)

target_link_libraries(static_mesh_math_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.StaticMeshMath"
    COMMAND static_mesh_math_tests
)

add_executable(terrain_generator_tests
    terrain_generator_test.cpp
)

target_link_libraries(terrain_generator_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.TerrainGenerator"
    COMMAND terrain_generator_tests
)

add_executable(terrain_mesh_builder_tests
    terrain_mesh_builder_test.cpp
)

target_link_libraries(terrain_mesh_builder_tests
    PRIVATE
        project_offroad_world
        project_offroad_assets
        project_offroad_warnings
)

add_test(
    NAME "World.TerrainMeshBuilder"
    COMMAND terrain_mesh_builder_tests
)

add_executable(free_fly_camera_tests
    free_fly_camera_test.cpp
)

target_link_libraries(free_fly_camera_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.FreeFlyCamera"
    COMMAND free_fly_camera_tests
)

add_executable(vehicle_hierarchy_tests
    vehicle_hierarchy_test.cpp
)

target_compile_definitions(vehicle_hierarchy_tests
    PRIVATE
        OFFROAD_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(vehicle_hierarchy_tests
    PRIVATE
        project_offroad_vehicle
        project_offroad_assets
        project_offroad_warnings
)

add_test(
    NAME "Vehicle.Hierarchy"
    COMMAND vehicle_hierarchy_tests
)

add_executable(fps_counter_tests
    fps_counter_test.cpp
)

target_link_libraries(fps_counter_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.FpsCounter"
    COMMAND fps_counter_tests
)

add_executable(vulkan_overlay_pipeline_tests
    vulkan_overlay_pipeline_test.cpp
)

target_link_libraries(vulkan_overlay_pipeline_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanOverlayPipeline"
    COMMAND vulkan_overlay_pipeline_tests
)

add_executable(vulkan_shadow_tests
    vulkan_shadow_test.cpp
)

target_link_libraries(vulkan_shadow_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanShadow"
    COMMAND vulkan_shadow_tests
)

add_executable(physics_world_tests
    physics_world_test.cpp
)

target_link_libraries(physics_world_tests
    PRIVATE
        project_offroad_physics
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Physics.World"
    COMMAND physics_world_tests
)

add_executable(tire_track_system_tests
    tire_track_system_test.cpp
)

target_link_libraries(tire_track_system_tests
    PRIVATE
        project_offroad_physics
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.TireTrackSystem"
    COMMAND tire_track_system_tests
)

add_executable(vulkan_track_mask_tests
    vulkan_track_mask_test.cpp
)

target_link_libraries(vulkan_track_mask_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_world
        project_offroad_warnings
)

add_dependencies(vulkan_track_mask_tests project_offroad_shaders)

add_test(
    NAME "Renderer.VulkanTrackMask"
    COMMAND vulkan_track_mask_tests "${CMAKE_BINARY_DIR}/shaders"
)
set_tests_properties("Renderer.VulkanTrackMask" PROPERTIES RUN_SERIAL TRUE)

add_executable(diesel_engine_synth_tests
    diesel_engine_synth_test.cpp
)

target_link_libraries(diesel_engine_synth_tests
    PRIVATE
        project_offroad_audio
        project_offroad_warnings
)

add_test(
    NAME "Audio.DieselEngineSynth"
    COMMAND diesel_engine_synth_tests
)

add_executable(audio_system_tests
    audio_system_test.cpp
)

target_link_libraries(audio_system_tests
    PRIVATE
        project_offroad_audio
        project_offroad_warnings
)

add_test(
    NAME "Audio.AudioSystem"
    COMMAND audio_system_tests "${CMAKE_SOURCE_DIR}/assets/audio"
)

add_executable(sampled_diesel_engine_tests
    sampled_diesel_engine_test.cpp
)

target_link_libraries(sampled_diesel_engine_tests
    PRIVATE
        project_offroad_audio
        project_offroad_warnings
)

add_test(
    NAME "Audio.SampledDieselEngine"
    COMMAND sampled_diesel_engine_tests "${CMAKE_SOURCE_DIR}/assets/audio"
)

add_executable(quad_walker_audio_tests
    quad_walker_audio_test.cpp
)

target_link_libraries(quad_walker_audio_tests
    PRIVATE
        project_offroad_audio
        project_offroad_warnings
)

add_test(
    NAME "Audio.QuadWalkerAudio"
    COMMAND quad_walker_audio_tests
)

add_executable(exhaust_smoke_tests
    exhaust_smoke_test.cpp
)

target_link_libraries(exhaust_smoke_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.ExhaustSmoke"
    COMMAND exhaust_smoke_tests
)

add_executable(vulkan_smoke_tests
    vulkan_smoke_test.cpp
)

target_link_libraries(vulkan_smoke_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanSmoke"
    COMMAND vulkan_smoke_tests
)

add_executable(grass_system_tests
    grass_system_test.cpp
)

target_link_libraries(grass_system_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.GrassSystem"
    COMMAND grass_system_tests
)

add_executable(vulkan_grass_tests
    vulkan_grass_test.cpp
)

target_link_libraries(vulkan_grass_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanGrass"
    COMMAND vulkan_grass_tests
)

add_executable(wind_system_tests
    wind_system_test.cpp
)

target_link_libraries(wind_system_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.WindSystem"
    COMMAND wind_system_tests
)

add_executable(water_mesh_builder_tests
    water_mesh_builder_test.cpp
)

target_link_libraries(water_mesh_builder_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.WaterMeshBuilder"
    COMMAND water_mesh_builder_tests
)

add_executable(vulkan_water_tests
    vulkan_water_test.cpp
)

target_link_libraries(vulkan_water_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Renderer.VulkanWater"
    COMMAND vulkan_water_tests
)

add_executable(tire_mud_tests
    tire_mud_test.cpp
)

target_link_libraries(tire_mud_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.TireMud"
    COMMAND tire_mud_tests
)

add_executable(dirt_clod_tests
    dirt_clod_test.cpp
)

target_link_libraries(dirt_clod_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.DirtClod"
    COMMAND dirt_clod_tests
)

add_executable(sand_physics_tests
    sand_physics_test.cpp
)

target_link_libraries(sand_physics_tests
    PRIVATE
        project_offroad_physics
        project_offroad_renderer
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.SandPhysics"
    COMMAND sand_physics_tests
)

add_executable(glb_collision_tests
    glb_collision_test.cpp
)

target_compile_definitions(glb_collision_tests
    PRIVATE
        OFFROAD_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(glb_collision_tests
    PRIVATE
        project_offroad_assets
        project_offroad_physics
        project_offroad_warnings
)

add_test(
    NAME "Physics.GlbCollision"
    COMMAND glb_collision_tests
)

add_executable(lagoon_ice_tests
    lagoon_ice_test.cpp
)

target_link_libraries(lagoon_ice_tests
    PRIVATE
        project_offroad_physics
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.LagoonIce"
    COMMAND lagoon_ice_tests
)

add_executable(precipitation_tests
    precipitation_test.cpp
)

target_link_libraries(precipitation_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.Precipitation"
    COMMAND precipitation_tests
)

add_executable(snow_accumulation_tests
    snow_accumulation_test.cpp
)

target_link_libraries(snow_accumulation_tests
    PRIVATE
        project_offroad_physics
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.SnowAccumulation"
    COMMAND snow_accumulation_tests
)

add_executable(destructible_tree_tests
    destructible_tree_test.cpp
)

target_compile_definitions(destructible_tree_tests
    PRIVATE
        OFFROAD_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(destructible_tree_tests
    PRIVATE
        project_offroad_assets
        project_offroad_physics
        project_offroad_vehicle
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Physics.DestructibleTree"
    COMMAND destructible_tree_tests
)

add_executable(kirovets_k700_tests
    kirovets_k700_test.cpp
)

target_compile_definitions(kirovets_k700_tests
    PRIVATE
        OFFROAD_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(kirovets_k700_tests
    PRIVATE
        project_offroad_assets
        project_offroad_physics
        project_offroad_vehicle
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Vehicle.KirovetsK700"
    COMMAND kirovets_k700_tests
)

add_executable(mt_lb_tests
    mt_lb_test.cpp
)

target_compile_definitions(mt_lb_tests
    PRIVATE
        OFFROAD_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(mt_lb_tests
    PRIVATE
        project_offroad_assets
        project_offroad_physics
        project_offroad_vehicle
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Vehicle.MtLb"
    COMMAND mt_lb_tests
)

add_executable(wheel_tread_baker_tests
    wheel_tread_baker_test.cpp
)

target_compile_definitions(wheel_tread_baker_tests
    PRIVATE
        OFFROAD_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(wheel_tread_baker_tests
    PRIVATE
        project_offroad_assets
        project_offroad_vehicle
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Vehicle.WheelTreadBaker"
    COMMAND wheel_tread_baker_tests
)

add_executable(benchmark_runner_tests
    benchmark_runner_test.cpp
)

target_link_libraries(benchmark_runner_tests
    PRIVATE
        project_offroad_app
        project_offroad_core
        nlohmann_json::nlohmann_json
        project_offroad_warnings
)

add_test(
    NAME "App.BenchmarkRunner"
    COMMAND benchmark_runner_tests
)

add_executable(vehicle_surface_coat_tests
    vehicle_surface_coat_test.cpp
)

target_link_libraries(vehicle_surface_coat_tests
    PRIVATE
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "World.VehicleSurfaceCoat"
    COMMAND vehicle_surface_coat_tests
)

add_executable(hud_controller_tests
    hud_controller_test.cpp
)

target_link_libraries(hud_controller_tests
    PRIVATE
        project_offroad_app
        project_offroad_warnings
)

add_test(
    NAME "App.HudController"
    COMMAND hud_controller_tests
)

add_executable(input_controller_tests
    input_controller_test.cpp
)

target_link_libraries(input_controller_tests
    PRIVATE
        project_offroad_app
        project_offroad_warnings
)

add_test(
    NAME "App.InputController"
    COMMAND input_controller_tests
)

add_executable(vehicle_roster_tests
    vehicle_roster_test.cpp
)

target_link_libraries(vehicle_roster_tests
    PRIVATE
        project_offroad_vehicle
        project_offroad_warnings
)

add_test(
    NAME "Vehicle.VehicleRoster"
    COMMAND vehicle_roster_tests
)

add_executable(gpu_upload_helpers_tests
    gpu_upload_helpers_test.cpp
)

target_link_libraries(gpu_upload_helpers_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.GpuUploadHelpers"
    COMMAND gpu_upload_helpers_tests
)

add_executable(render_context_targets_tests
    render_context_targets_test.cpp
)

target_link_libraries(render_context_targets_tests
    PRIVATE
        project_offroad_renderer
        project_offroad_warnings
)

add_test(
    NAME "Renderer.RenderContextTargets"
    COMMAND render_context_targets_tests
)

add_executable(quad_walker_tests
    quad_walker_test.cpp
)

target_link_libraries(quad_walker_tests
    PRIVATE
        project_offroad_vehicle
        project_offroad_physics
        project_offroad_world
        project_offroad_warnings
)

add_test(
    NAME "Vehicle.QuadWalker"
    COMMAND quad_walker_tests
)

add_executable(localization_tests
    localization_test.cpp
)

target_link_libraries(localization_tests
    PRIVATE
        project_offroad_core
        project_offroad_warnings
)

add_test(
    NAME "Core.Localization"
    COMMAND localization_tests
)

get_property(_all_tests DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY TESTS)
foreach(_test_name IN LISTS _all_tests)
    if(_test_name STREQUAL "Renderer.VulkanTrackMask")
        set_tests_properties("${_test_name}" PROPERTIES LABELS "slow")
    else()
        set_tests_properties("${_test_name}" PROPERTIES LABELS "fast")
    endif()
endforeach()
